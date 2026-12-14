# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Thin compatibility forwarding checks for the programmatic plan entry."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    ExecutionCompleteness,
    ImplementationDirective,
    InvocationResult,
    PlanOutcome,
    PlanPolicy,
    ProjectContext,
    Rubric,
    Slice,
    Spec,
    Tier,
    TierDAG,
    Usage,
)
from assay.corpus.store import Corpus
from assay.types.findings import ReviewCoverage, Verdict

from crucible.constraints import LanguagesConstraint
from crucible.rubrics import load as load_rubric
from crucible.workflows import plan as plan_workflow
from crucible.workflows._plan_validation import (
    build_pre_review_candidate_validator,
)
from tests.test_plan_review_response_retry import _Backend
from tests.test_workflows_plan_candidate_import import _candidate_payload, _spec


def _forwarding_outcome(spec: Spec) -> PlanOutcome:
    """Honor Assay's return contract without introducing source references."""
    candidate = _candidate_with_languages()
    return PlanOutcome(
        spec=spec.with_appended_refs(tier_dag=candidate),
        candidate_dag=candidate,
        candidate_ref=None,
        decision="accepted",
        status="accepted",
        rounds_used=1,
        final_critic_decision="pass",
        final_judge_decision=None,
        reason="Typed fixture for forwarding-only assertions",
    )


def _diagnostic_verdict(
    kind: str,
    decision: str,
    *findings: SimpleNamespace,
) -> SimpleNamespace:
    return SimpleNamespace(
        kind=kind,
        decision=decision,
        findings=findings,
    )


def _diagnostic_finding(
    *,
    severity: str = "High",
    disposition: str = "confirmed",
    criterion_id: str = "intent_coverage",
) -> SimpleNamespace:
    return SimpleNamespace(
        severity=severity,
        disposition=disposition,
        criterion_id=criterion_id,
    )


def test_plan_review_diagnostics_measure_judge_blockers_after_critic_pass():
    diagnostics = plan_workflow._plan_review_diagnostics((
        _diagnostic_verdict("critic", "pass"),
        _diagnostic_verdict(
            "judge",
            "revise",
            _diagnostic_finding(),
            _diagnostic_finding(criterion_id="contradiction"),
            _diagnostic_finding(disposition="addressed"),
            _diagnostic_finding(severity="Low"),
            _diagnostic_finding(criterion_id="executability"),
        ),
        _diagnostic_verdict("critic", "pass"),
        _diagnostic_verdict("judge", "pass"),
    ))

    assert diagnostics == {
        "schema_version": "crucible.plan-review-diagnostics.v1",
        "complete": True,
        "critic_passed_judged_rounds": 2,
        "judge_blocked_after_critic_pass_rounds": 1,
        "novel_high_critical_judge_blockers": 2,
        "judge_block_after_critic_pass_rate": 0.5,
        "unreadable_verdict_refs": 0,
    }


def test_plan_review_diagnostics_ignore_nonpassing_critic_and_unpaired_judge():
    diagnostics = plan_workflow._plan_review_diagnostics((
        _diagnostic_verdict("judge", "revise", _diagnostic_finding()),
        _diagnostic_verdict("critic", "revise", _diagnostic_finding()),
        _diagnostic_verdict("inflation", "revise", _diagnostic_finding()),
        _diagnostic_verdict("judge", "revise", _diagnostic_finding()),
    ))

    assert diagnostics["critic_passed_judged_rounds"] == 0
    assert diagnostics["judge_blocked_after_critic_pass_rounds"] == 0
    assert diagnostics["novel_high_critical_judge_blockers"] == 0
    assert diagnostics["judge_block_after_critic_pass_rate"] is None


def test_run_plan_composes_candidate_transform_before_product_policy(monkeypatch):
    captured = {}
    spec = _language_spec("python")
    expected_outcome = _forwarding_outcome(spec)

    def fake_plan(received_spec, **kwargs):
        captured.update(kwargs)
        assert received_spec is spec
        return expected_outcome

    monkeypatch.setattr(plan_workflow, "plan", fake_plan)
    transform = lambda _dag: _candidate_with_languages(["cpp"])  # noqa: E731

    outcome = plan_workflow.run_plan(
        spec,
        planner_backend=SimpleNamespace(),
        critic_backend=SimpleNamespace(),
        judge_backend=None,
        corpus=SimpleNamespace(),
        critic_rubric=SimpleNamespace(),
        candidate_transform=transform,
    )

    assert outcome is expected_outcome
    assert outcome.accepted
    effective = captured["candidate_transform"]
    assert callable(effective)
    candidate = _candidate_with_languages()
    transformed = effective(candidate)
    assert transformed.tiers[0].slices[0].directive.blast_radius == {
        "max_files": 1,
        "languages": ("cpp",),
    }


def _language_spec(*languages: str) -> Spec:
    return Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="polyglot",
            repo_url="https://example.invalid/polyglot.git",
            base_commit="0" * 40,
            branch=None,
            submodule_path=None,
            runners={},
        ),
        execution=None,
        intent="plan a polyglot change",
        constraints=(LanguagesConstraint(languages=languages),),
        done_criteria=(),
        plan_policy=None,
    )


_LANGUAGES_ABSENT = object()


def _candidate_with_languages(languages: object = _LANGUAGES_ABSENT) -> TierDAG:
    blast_radius: dict[str, object] = {"max_files": 1}
    if languages is not _LANGUAGES_ABSENT:
        blast_radius["languages"] = languages
    directive = ImplementationDirective(
        slice_id="s0",
        intent="implement",
        files_in_scope=("src/x.cpp",),
        creates_paths=(),
        verify_mode="tests",
        blast_radius=blast_radius,
    )
    return TierDAG(
        tiers=(
            Tier(
                tier_id="t0",
                depends_on=(),
                slices=(Slice(id="s0", directive=directive),),
            ),
        )
    )


def test_run_plan_projects_missing_spec_languages_before_assay_gates(monkeypatch):
    captured = {}
    spec = _language_spec("python", "cpp")
    expected_outcome = _forwarding_outcome(spec)

    def fake_plan(_spec, **kwargs):
        captured.update(kwargs)
        return expected_outcome

    monkeypatch.setattr(plan_workflow, "plan", fake_plan)
    candidate = _candidate_with_languages()

    outcome = plan_workflow.run_plan(
        spec,
        planner_backend=SimpleNamespace(),
        critic_backend=SimpleNamespace(),
        judge_backend=None,
        corpus=SimpleNamespace(),
        critic_rubric=SimpleNamespace(),
    )

    assert outcome is expected_outcome
    assert outcome.accepted
    transform = captured["candidate_transform"]
    assert callable(transform)
    transformed = transform(candidate)
    assert transformed is not candidate
    assert "languages" not in candidate.tiers[0].slices[0].directive.blast_radius
    assert transformed.tiers[0].slices[0].directive.blast_radius == {
        "max_files": 1,
        "languages": ("python", "cpp"),
    }


@pytest.mark.parametrize("inheritance_marker", [[], ()])
def test_run_plan_projects_explicit_language_inheritance_before_assay_gates(
    monkeypatch,
    inheritance_marker: object,
):
    """Accept the empty marker required by Assay's strict Planner schema."""

    captured = {}

    def fake_plan(_spec, **kwargs):
        captured.update(kwargs)
        return _forwarding_outcome(_spec)

    monkeypatch.setattr(plan_workflow, "plan", fake_plan)
    plan_workflow.run_plan(
        _language_spec("python", "cpp"),
        planner_backend=SimpleNamespace(),
        critic_backend=SimpleNamespace(),
        judge_backend=None,
        corpus=SimpleNamespace(),
        critic_rubric=SimpleNamespace(),
    )

    candidate = _candidate_with_languages(inheritance_marker)
    transformed = captured["candidate_transform"](candidate)
    assert transformed.tiers[0].slices[0].directive.blast_radius == {
        "max_files": 1,
        "languages": ("python", "cpp"),
    }


@pytest.mark.parametrize("inheritance_marker", [[], ()])
def test_run_plan_accepts_explicit_language_inheritance_without_spec_default(
    monkeypatch,
    inheritance_marker: object,
):
    captured = {}

    def fake_plan(_spec, **kwargs):
        captured.update(kwargs)
        return _forwarding_outcome(_spec)

    monkeypatch.setattr(plan_workflow, "plan", fake_plan)
    plan_workflow.run_plan(
        _language_spec(),
        planner_backend=SimpleNamespace(),
        critic_backend=SimpleNamespace(),
        judge_backend=None,
        corpus=SimpleNamespace(),
        critic_rubric=SimpleNamespace(),
    )

    candidate = _candidate_with_languages(inheritance_marker)
    transformed = captured["candidate_transform"](candidate)
    assert transformed.tiers[0].slices[0].directive.blast_radius == {
        "max_files": 1,
        "languages": (),
    }


def test_run_plan_rejects_duplicate_spec_language_declarations(monkeypatch):
    spec = replace(
        _language_spec("python"),
        constraints=(
            LanguagesConstraint(languages=("python",)),
            LanguagesConstraint(languages=("cpp",)),
        ),
    )

    with pytest.raises(ValueError, match="at most one LanguagesConstraint"):
        plan_workflow.run_plan(
            spec,
            planner_backend=SimpleNamespace(),
            critic_backend=SimpleNamespace(),
            judge_backend=None,
            corpus=SimpleNamespace(),
            critic_rubric=SimpleNamespace(),
        )


def test_run_plan_preserves_valid_explicit_slice_language_override(monkeypatch):
    captured = {}

    def fake_plan(_spec, **kwargs):
        captured.update(kwargs)
        return _forwarding_outcome(_spec)

    monkeypatch.setattr(plan_workflow, "plan", fake_plan)
    plan_workflow.run_plan(
        _language_spec("python", "cpp"),
        planner_backend=SimpleNamespace(),
        critic_backend=SimpleNamespace(),
        judge_backend=None,
        corpus=SimpleNamespace(),
        critic_rubric=SimpleNamespace(),
    )

    candidate = _candidate_with_languages(("cpp",))
    assert captured["candidate_transform"](candidate) is candidate


def test_run_plan_preserves_explicit_override_without_spec_language_default(monkeypatch):
    captured = {}

    def fake_plan(_spec, **kwargs):
        captured.update(kwargs)
        return _forwarding_outcome(_spec)

    monkeypatch.setattr(plan_workflow, "plan", fake_plan)
    plan_workflow.run_plan(
        _language_spec(),
        planner_backend=SimpleNamespace(),
        critic_backend=SimpleNamespace(),
        judge_backend=None,
        corpus=SimpleNamespace(),
        critic_rubric=SimpleNamespace(),
    )

    assert callable(captured["candidate_transform"])
    candidate = _candidate_with_languages(["cpp"])
    transformed = captured["candidate_transform"](candidate)
    assert transformed.tiers[0].slices[0].directive.blast_radius == {
        "max_files": 1,
        "languages": ("cpp",),
    }


@pytest.mark.parametrize(
    "languages",
    [None, "cpp", ("cpp", "cpp"), ("cpp", "")],
)
def test_run_plan_rejects_malformed_slice_language_override(
    monkeypatch,
    languages: object,
):
    captured = {}

    def fake_plan(_spec, **kwargs):
        captured.update(kwargs)
        return _forwarding_outcome(_spec)

    monkeypatch.setattr(plan_workflow, "plan", fake_plan)
    plan_workflow.run_plan(
        _language_spec("python", "cpp"),
        planner_backend=SimpleNamespace(),
        critic_backend=SimpleNamespace(),
        judge_backend=None,
        corpus=SimpleNamespace(),
        critic_rubric=SimpleNamespace(),
    )

    with pytest.raises(ValueError, match="blast_radius.languages"):
        captured["candidate_transform"](_candidate_with_languages(languages))


def test_run_plan_rejects_malformed_override_without_spec_default(monkeypatch):
    captured = {}

    def fake_plan(_spec, **kwargs):
        captured.update(kwargs)
        return _forwarding_outcome(_spec)

    monkeypatch.setattr(plan_workflow, "plan", fake_plan)
    plan_workflow.run_plan(
        _language_spec(),
        planner_backend=SimpleNamespace(),
        critic_backend=SimpleNamespace(),
        judge_backend=None,
        corpus=SimpleNamespace(),
        critic_rubric=SimpleNamespace(),
    )

    with pytest.raises(ValueError, match="blast_radius.languages"):
        captured["candidate_transform"](_candidate_with_languages("cpp"))


# Runner reference repair. The intent and every reference below are written
# for these tests; each reference reproduces one class of copying slip.
_REPAIR_INTENT = (
    'Read settings with `load_settings()` and store the `"region"` key as '
    '`"auto"` when it is absent. Store the `"zone"` key as `"auto"` too. '
    'The plain "draft" marker stays as written.'
)
_REPAIRED = {
    # a dropped backtick pair
    "Read settings with load_settings() and":
        "Read settings with `load_settings()` and",
    # a dropped double-quote pair inside a code span
    "store the `region` key": 'store the `"region"` key',
    # both
    "store the region key as auto when it is absent":
        'store the `"region"` key as `"auto"` when it is absent',
}
_NOT_REPAIRED = (
    "key as auto",  # ambiguous: two places in the intent
    "Read settings with load_settings() quickly and",  # an addition
    "read settings with load_settings() and",  # a case change
    "The plain draft marker stays",  # a dropped quote pair in prose
    'store the `\\"region\\"` key',  # a backslash escape
    'The plain "draft" marker stays as written.',  # already exact
)


def _repair_spec(intent: str = _REPAIR_INTENT) -> Spec:
    return replace(_language_spec(), constraints=(), intent=intent)


def _candidate_with_refs(*refs: str) -> TierDAG:
    candidate = _candidate_with_languages()
    slice_ = candidate.tiers[0].slices[0]
    directive = replace(slice_.directive, requirement_refs=refs)
    return replace(
        candidate,
        tiers=(
            replace(
                candidate.tiers[0],
                slices=(replace(slice_, directive=directive),),
            ),
        ),
    )


def _captured_transform(monkeypatch, spec, corpus, **kwargs):
    captured = {}

    def fake_plan(_spec, **plan_kwargs):
        captured.update(plan_kwargs)
        return _forwarding_outcome(_spec)

    monkeypatch.setattr(plan_workflow, "plan", fake_plan)
    plan_workflow.run_plan(
        spec,
        planner_backend=SimpleNamespace(),
        critic_backend=SimpleNamespace(),
        judge_backend=None,
        corpus=corpus,
        critic_rubric=SimpleNamespace(),
        **kwargs,
    )
    return captured["candidate_transform"]


def test_run_plan_repairs_markup_only_references_and_records_each(
    monkeypatch, tmp_path,
):
    from assay.canonical import hash_record, serialize

    corpus = Corpus(tmp_path / "corpus")
    repairs: list[dict] = []
    transform = _captured_transform(
        monkeypatch, _repair_spec(), corpus, reference_repairs=repairs,
    )
    refs = (*_REPAIRED, *_NOT_REPAIRED)
    candidate = _candidate_with_refs(*refs)

    transformed = transform(candidate)

    assert transformed.tiers[0].slices[0].directive.requirement_refs == (
        *_REPAIRED.values(), *_NOT_REPAIRED,
    )
    (entry,) = repairs
    assert entry["candidate"] == "candidate_1"
    assert entry["substitutions"] == 3
    record = json.loads(
        (
            corpus.spec_dir / "artifacts" / "plan_reference_repairs"
            / (entry["record_ref"].split(":", 1)[1] + ".bin")
        ).read_text()
    )
    assert record["policy"] == "runner_markup_only_reference_repair_v2"
    assert record["candidate"] == "candidate_1"
    raw_ref = record["raw_candidate_ref"]
    raw = (
        corpus.spec_dir / "artifacts" / "plan_candidates"
        / (raw_ref.split(":", 1)[1] + ".bin")
    ).read_bytes()
    assert raw == serialize(candidate)
    assert record["raw_candidate_digest"] == str(hash_record(candidate))
    assert record["transformed_candidate_digest"] == str(hash_record(transformed))
    source = " ".join(_REPAIR_INTENT.split())
    assert [
        (
            row["tier_index"], row["tier_id"], row["slice_index"],
            row["slice_id"], row["reference_index"], row["original"],
            row["span"], row["source_id"],
        )
        for row in record["substitutions"]
    ] == [
        (0, "t0", 0, "s0", index, original, span, "intent")
        for index, (original, span) in enumerate(_REPAIRED.items())
    ]
    for row in record["substitutions"]:
        assert source[row["start"]:row["end"]] == row["span"]


def test_run_plan_reference_repair_leaves_clean_candidate_identical(monkeypatch):
    repairs: list[dict] = []
    # The corpus must not be touched when nothing is repaired.
    transform = _captured_transform(
        monkeypatch, _repair_spec(), SimpleNamespace(), reference_repairs=repairs,
    )
    candidate = _candidate_with_refs(*_NOT_REPAIRED)

    assert transform(candidate) is candidate
    assert repairs == []


def test_run_plan_reference_repair_follows_caller_transform(monkeypatch, tmp_path):
    """The caller transform runs first; repair sees what the gates will see."""

    repairs: list[dict] = []
    transform = _captured_transform(
        monkeypatch,
        _repair_spec(),
        Corpus(tmp_path / "corpus"),
        reference_repairs=repairs,
        candidate_transform=lambda _dag: _candidate_with_refs(
            "store the `region` key"
        ),
    )

    transformed = transform(_candidate_with_refs('store the `"region"` key'))

    assert transformed.tiers[0].slices[0].directive.requirement_refs == (
        'store the `"region"` key',
    )
    assert [entry["substitutions"] for entry in repairs] == [1]


def test_reference_repair_without_an_inner_transform_repairs_the_candidate(
    tmp_path,
):
    repairs: list[dict] = []
    transform = plan_workflow._compose_reference_repair(
        _repair_spec(),
        None,
        corpus=Corpus(tmp_path / "corpus"),
        records=repairs,
        label="bare",
    )

    transformed = transform(_candidate_with_refs("store the `region` key"))

    assert transformed.tiers[0].slices[0].directive.requirement_refs == (
        'store the `"region"` key',
    )
    assert [(e["candidate"], e["substitutions"]) for e in repairs] == [("bare", 1)]


def _review_fixed_or_planned(
    monkeypatch, tmp_path, *refs, planner=False, label=None, corrections=0,
    intent=_REPAIR_INTENT,
):
    corpus = Corpus(tmp_path / "corpus")
    reviews: list[str] = []

    def passing_review(artifact, rubric, **kwargs):
        reviews.append(kwargs["kind"])
        return Verdict(
            rubric=rubric.name, decision="pass", findings=(),
            artifact_ref=corpus.put_artifact(artifact, kind="reviewed_artifacts"),
            artifact_commit=None, reasoning="fixture review",
            coverage=ReviewCoverage(
                complete=True, sources_reviewed=("artifact",), omissions=(),
                artifact_chars_total=len(artifact),
                artifact_chars_reviewed=len(artifact),
            ),
            backend_name="fixture", transcript_ref=None, cost_usd=0,
            execution=None, kind=kwargs["kind"],
            cache_creation_tokens=0, cache_read_tokens=0,
            execution_completeness=ExecutionCompleteness(
                token_usage_complete=True, cost_complete=True,
                terminal_complete=True, trace_complete=True,
            ),
        )

    monkeypatch.setattr(plan_workflow, "strict_review", passing_review)
    spec = replace(_spec(), intent=intent)
    payload = _candidate_payload()
    payload["tiers"][0]["slices"][0]["directive"]["requirement_refs"] = list(refs)
    planner_backend = _Backend(json.dumps(payload)) if planner else None
    repairs: list[dict] = []
    outcome = plan_workflow.run_plan(
        spec,
        corpus=corpus,
        planner_backend=planner_backend,
        candidate_dag=(
            None
            if planner
            else plan_workflow._decode_review_candidate(json.dumps(payload).encode())
        ),
        critic_backend=_Backend(),
        judge_backend=_Backend(),
        critic_rubric=load_rubric("spec_clarity"),
        judge_rubric=load_rubric("spec_clarity"),
        candidate_validator=lambda _dag: (),
        max_candidate_validation_repairs=corrections,
        reference_repairs=repairs,
        **({"candidate_label": label} if label is not None else {}),
    )
    return outcome, repairs, reviews, planner_backend


@pytest.mark.parametrize(
    "planner,corrections", [(False, 0), (True, 0), (True, 1)],
)
def test_run_plan_markup_slip_reaches_review_without_a_correction(
    monkeypatch, tmp_path, planner, corrections,
):
    """Fixed candidates and planner rounds pass the exact check.

    With one correction allowed (the single-track default) the slip is
    repaired instead of spending that correction on a hinted re-plan.
    """

    outcome, repairs, reviews, backend = _review_fixed_or_planned(
        monkeypatch, tmp_path, *_REPAIRED, planner=planner, label="draft_a",
        corrections=corrections,
    )

    assert outcome.accepted, (outcome.status, outcome.reason)
    assert outcome.spec.tier_dag.tiers[0].slices[0].directive.requirement_refs == (
        tuple(_REPAIRED.values())
    )
    assert reviews == ["critic", "judge"]
    assert [(e["candidate"], e["substitutions"]) for e in repairs] == [
        ("draft_a", 3)
    ]
    if planner:
        assert len(backend.invocations) == 1


_FENCED_INTENT = (
    "Configure the tool as shown:\n\n"
    "```\ntool --mode `fast`\n```\n\n"
    "Then call `start()` before `stop()` runs."
)
_FENCED_SPAN = "Then call `start()` before `stop()` runs."


def test_run_plan_repairs_a_reference_after_a_fenced_block(
    monkeypatch, tmp_path,
):
    """Pairing resumes after a fence: the slip is repaired to the root span."""

    outcome, repairs, reviews, _ = _review_fixed_or_planned(
        monkeypatch, tmp_path, "Then call start() before stop() runs.",
        label="draft_f", intent=_FENCED_INTENT,
    )

    assert outcome.accepted, (outcome.status, outcome.reason)
    assert outcome.spec.tier_dag.tiers[0].slices[0].directive.requirement_refs == (
        _FENCED_SPAN,
    )
    assert reviews == ["critic", "judge"]
    (entry,) = repairs
    assert (entry["candidate"], entry["substitutions"]) == ("draft_f", 1)
    (record_path,) = (tmp_path / "corpus").rglob(
        entry["record_ref"].split(":", 1)[1] + ".bin"
    )
    assert record_path.parent.name == "plan_reference_repairs"
    record = json.loads(record_path.read_text())
    assert record["policy"] == "runner_markup_only_reference_repair_v2"
    (row,) = record["substitutions"]
    source = " ".join(_FENCED_INTENT.split())
    assert (row["source_id"], row["span"]) == ("intent", _FENCED_SPAN)
    assert source[row["start"]:row["end"]] == _FENCED_SPAN
    assert row["end"] == len(source)


@pytest.mark.parametrize("reference", _NOT_REPAIRED[:-1])
def test_run_plan_unrepaired_reference_still_fails_exact_check(
    monkeypatch, tmp_path, caplog, reference,
):
    outcome, repairs, reviews, _ = _review_fixed_or_planned(
        monkeypatch, tmp_path, *_REPAIRED, reference,
    )

    assert not outcome.accepted
    assert reviews == []
    assert "1 deterministic candidate check(s) at requirement_ref_source_gate" in (
        caplog.text
    )
    assert [e["substitutions"] for e in repairs] == [3]


# The quote-class repair. The intent and every reference below are written for
# these tests; each reference reproduces one class of quote slip.
_QUOTE_INTENT = (
    'Save the summary to "notes.txt" before the tool exits. '
    'Keep the `"fast"` flag as it is.'
)
_QUOTE_REPAIRED = {
    # typographic quotes in place of straight ones
    "Save the summary to “notes.txt” before":
        'Save the summary to "notes.txt" before',
    # a double low-9 mark opening, a typographic mark closing
    "to „notes.txt“ before the tool exits":
        'to "notes.txt" before the tool exits',
}
# Markup-only maps this one (a double-quote pair dropped inside a code span);
# the quote class would map it too, and must not be asked.
_QUOTE_MARKUP = ("Keep the `fast` flag", 'Keep the `"fast"` flag')
_QUOTE_NOT_REPAIRED = (
    "Save the summary to notes.txt before",  # a dropped quote run
    "Save the summary to “notes.txt” after",  # a changed word
    "Save the summary to “notes.txt”\\ before",  # a backslash
    "“”",  # quote characters alone
)


def _records(corpus_dir: Path, kind: str) -> list[dict]:
    folder = corpus_dir / "artifacts" / kind
    return [
        json.loads(path.read_text()) for path in sorted(folder.glob("*.bin"))
    ] if folder.exists() else []


def _record(corpus_dir: Path, entry: dict) -> tuple[str, dict]:
    (path,) = corpus_dir.rglob(entry["record_ref"].split(":", 1)[1] + ".bin")
    return path.parent.name, json.loads(path.read_text())


def test_run_plan_records_quote_class_repairs_under_their_own_kind(
    monkeypatch, tmp_path,
):
    from assay.canonical import hash_record, serialize

    corpus = Corpus(tmp_path / "corpus")
    repairs: list[dict] = []
    transform = _captured_transform(
        monkeypatch, _repair_spec(_QUOTE_INTENT), corpus,
        reference_repairs=repairs,
    )
    refs = (_QUOTE_MARKUP[0], *_QUOTE_REPAIRED, *_QUOTE_NOT_REPAIRED)
    candidate = _candidate_with_refs(*refs)

    transformed = transform(candidate)

    assert transformed.tiers[0].slices[0].directive.requirement_refs == (
        _QUOTE_MARKUP[1], *_QUOTE_REPAIRED.values(), *_QUOTE_NOT_REPAIRED,
    )
    markup_entry, quote_entry = repairs
    assert markup_entry == {
        "candidate": "candidate_1",
        "record_ref": markup_entry["record_ref"],
        "substitutions": 1,
    }
    assert quote_entry == {
        "candidate": "candidate_1",
        "record_ref": quote_entry["record_ref"],
        "substitutions": 2,
        "kind": "quote_class",
    }
    markup_kind, markup = _record(corpus.spec_dir, markup_entry)
    quote_kind, quoted = _record(corpus.spec_dir, quote_entry)
    assert markup_kind == "plan_reference_repairs"
    assert quote_kind == "plan_quote_class_reference_repairs"
    assert markup["policy"] == "runner_markup_only_reference_repair_v2"
    assert quoted["policy"] == "runner_quote_class_reference_repair_v1"
    # The markup-mapped reference is in the markup record only.
    assert [row["original"] for row in markup["substitutions"]] == [
        _QUOTE_MARKUP[0]
    ]
    assert [row["original"] for row in quoted["substitutions"]] == list(
        _QUOTE_REPAIRED
    )
    source = " ".join(_QUOTE_INTENT.split())
    for row, index in zip(quoted["substitutions"], (1, 2)):
        assert (row["reference_index"], row["source_id"]) == (index, "intent")
        assert source[row["start"]:row["end"]] == row["span"]
        assert row["span"] == _QUOTE_REPAIRED[row["original"]]
    # Markup first: its record ends where the quote-class record begins.
    staged = _candidate_with_refs(
        _QUOTE_MARKUP[1], *_QUOTE_REPAIRED, *_QUOTE_NOT_REPAIRED,
    )
    assert markup["raw_candidate_digest"] == str(hash_record(candidate))
    assert markup["transformed_candidate_digest"] == str(hash_record(staged))
    assert quoted["raw_candidate_digest"] == str(hash_record(staged))
    assert quoted["transformed_candidate_digest"] == str(
        hash_record(transformed)
    )
    stored = (
        corpus.spec_dir / "artifacts" / "plan_candidates"
        / (quoted["raw_candidate_ref"].split(":", 1)[1] + ".bin")
    ).read_bytes()
    assert stored == serialize(staged)


def test_a_quote_class_only_candidate_records_its_raw_candidate(
    monkeypatch, tmp_path,
):
    from assay.canonical import serialize

    corpus = Corpus(tmp_path / "corpus")
    repairs: list[dict] = []
    transform = _captured_transform(
        monkeypatch, _repair_spec(_QUOTE_INTENT), corpus,
        reference_repairs=repairs,
    )
    candidate = _candidate_with_refs(*_QUOTE_REPAIRED)

    transform(candidate)

    (entry,) = repairs
    assert entry["kind"] == "quote_class"
    assert _records(corpus.spec_dir, "plan_reference_repairs") == []
    (record,) = _records(corpus.spec_dir, "plan_quote_class_reference_repairs")
    stored = (
        corpus.spec_dir / "artifacts" / "plan_candidates"
        / (record["raw_candidate_ref"].split(":", 1)[1] + ".bin")
    ).read_bytes()
    assert stored == serialize(candidate)


def test_a_reference_the_quote_class_refuses_is_left_as_written(monkeypatch):
    repairs: list[dict] = []
    # Nothing is recorded, so the corpus must not be touched.
    transform = _captured_transform(
        monkeypatch, _repair_spec(_QUOTE_INTENT), SimpleNamespace(),
        reference_repairs=repairs,
    )
    candidate = _candidate_with_refs(*_QUOTE_NOT_REPAIRED)

    assert transform(candidate) is candidate
    assert repairs == []


@pytest.mark.parametrize(
    "planner,corrections", [(False, 0), (True, 0), (True, 1)],
)
def test_run_plan_quote_class_slip_passes_the_unchanged_gate_and_reaches_review(
    monkeypatch, tmp_path, planner, corrections,
):
    outcome, repairs, reviews, backend = _review_fixed_or_planned(
        monkeypatch, tmp_path, *_QUOTE_REPAIRED, planner=planner,
        label="draft_q", corrections=corrections, intent=_QUOTE_INTENT,
    )

    assert outcome.accepted, (outcome.status, outcome.reason)
    assert outcome.spec.tier_dag.tiers[0].slices[0].directive.requirement_refs == (
        tuple(_QUOTE_REPAIRED.values())
    )
    assert reviews == ["critic", "judge"]
    assert [
        (e["candidate"], e["substitutions"], e.get("kind")) for e in repairs
    ] == [("draft_q", 2, "quote_class")]
    if planner:
        assert len(backend.invocations) == 1


def _gate_excerpts(tmp_path, outcome):
    corpus = Corpus(tmp_path / "corpus")
    # One finding per reference, also if more than one verdict repeats it.
    return {
        finding.evidence[0].excerpt
        for ref in outcome.spec.verdict_refs
        for finding in corpus.get_record(ref, as_type=Verdict).findings
        if finding.evidence
        and finding.evidence[0].kind == "non_root_requirement_ref"
    }


@pytest.mark.parametrize("reference", _QUOTE_NOT_REPAIRED)
def test_a_reference_no_rule_maps_reaches_the_gate_unchanged(
    monkeypatch, tmp_path, caplog, reference,
):
    outcome, repairs, reviews, _ = _review_fixed_or_planned(
        monkeypatch, tmp_path, *_QUOTE_REPAIRED, reference,
        intent=_QUOTE_INTENT,
    )

    assert not outcome.accepted
    assert reviews == []
    assert "1 deterministic candidate check(s) at requirement_ref_source_gate" in (
        caplog.text
    )
    (excerpt,) = _gate_excerpts(tmp_path, outcome)
    assert excerpt.startswith(repr(reference))
    # The other references were repaired and recorded; this one was not.
    assert [(e["substitutions"], e.get("kind")) for e in repairs] == [
        (2, "quote_class")
    ]


def test_the_exact_gate_still_refuses_a_repair_that_is_not_an_excerpt(
    monkeypatch, tmp_path, caplog,
):
    """The gate runs after the repair and trusts no record."""

    from assay.primitives.plan import RequirementRefRepair

    monkeypatch.setattr(
        plan_workflow,
        "quote_class_requirement_repair",
        lambda _ref, *, root_spec: RequirementRefRepair(
            "intent", "a span the intent lacks", 0, 3,
        ),
    )
    outcome, repairs, reviews, _ = _review_fixed_or_planned(
        monkeypatch, tmp_path, "Save the summary to “notes.txt” before",
        intent=_QUOTE_INTENT,
    )

    assert not outcome.accepted
    assert reviews == []
    assert "1 deterministic candidate check(s) at requirement_ref_source_gate" in (
        caplog.text
    )
    (excerpt,) = _gate_excerpts(tmp_path, outcome)
    assert excerpt.startswith(repr("a span the intent lacks"))
    assert [(e["substitutions"], e.get("kind")) for e in repairs] == [
        (1, "quote_class")
    ]


def test_run_summary_counts_each_repair_class_and_the_unmapped_apart():
    entries = [
        {"candidate": "a", "record_ref": "sha256:1", "substitutions": 2},
        {
            "candidate": "a", "record_ref": "sha256:2", "substitutions": 3,
            "kind": "quote_class",
        },
        {
            "kind": "unmapped_reference_findings", "candidate": "a",
            "path": "forced", "findings": 4,
        },
        {
            "kind": "unmapped_reference_findings", "candidate": "a_corrected",
            "path": "correction", "findings": 1,
        },
    ]

    summary = plan_workflow._reference_repair_summaries(entries)

    assert summary == {
        "reference_repairs": {"count": 2, "records": [entries[0]]},
        "quote_class_reference_repairs": {"count": 3, "records": [entries[1]]},
        "unmapped_reference_findings": {
            "forced": 4, "correction": 1, "revision": 0,
            "records": entries[2:],
        },
    }
    assert plan_workflow._reference_repair_summaries([]) == {
        "reference_repairs": {"count": 0, "records": []},
        "quote_class_reference_repairs": {"count": 0, "records": []},
        "unmapped_reference_findings": {
            "forced": 0, "correction": 0, "revision": 0, "records": [],
        },
    }


def test_both_repair_classes_are_bound_into_plan_reuse_identity():
    """A plan accepted before a change to either repair class is not reused.

    The plan contract and the benchmark planning recipe digest the files that
    hold the runner's repair policy and both library predicates, so a cached
    plan or checkpoint made under other rules no longer matches.
    """

    import hashlib
    import importlib
    import inspect

    from crucible.workflows import _benchmark_planning, _plan_provenance

    # The module, not the ``plan`` function the package re-exports.
    assay_plan = importlib.import_module("assay.primitives.plan")

    def digest(path):
        return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()

    components = _plan_provenance.plan_contract_component_digests(
        _repair_spec(),
        critic_rubric=load_rubric("plan_critic"),
        judge_rubric=load_rubric("plan_judge"),
        candidate_transform=None,
    )
    adapter = Path(plan_workflow.__file__)
    assert components["planner.crucible_adapter"] == digest(adapter)
    assert components["planner.plan_competition"] == digest(
        adapter.with_name("_plan_competition.py")
    )
    library = inspect.getsourcefile(assay_plan.quote_class_requirement_repair)
    assert library == inspect.getsourcefile(
        assay_plan.markup_only_requirement_repair
    )
    assert components["planner.assay_module"] == digest(library)
    assert {"workflows/plan.py", "workflows/_plan_competition.py"} <= set(
        _benchmark_planning._RECIPE_PATHS
    )
    # The policy names live in the digested adapter.
    text = adapter.read_text()
    assert plan_workflow._QUOTE_CLASS_REPAIR_POLICY in text
    assert plan_workflow._REFERENCE_REPAIR_POLICY in text


def test_run_plan_forwards_prompt_toolset_as_metadata(monkeypatch):
    captured = {}
    toolset = object()

    def fake_plan(_spec, **kwargs):
        captured.update(kwargs)
        return _forwarding_outcome(_spec)

    monkeypatch.setattr(plan_workflow, "plan", fake_plan)

    plan_workflow.run_plan(
        _language_spec(),
        planner_backend=SimpleNamespace(),
        critic_backend=SimpleNamespace(),
        judge_backend=None,
        corpus=SimpleNamespace(),
        critic_rubric=SimpleNamespace(),
        prompt_toolset=toolset,
    )

    assert captured["prompt_toolset"] is toolset


def test_run_plan_forwards_cwd_as_assay_project_root(monkeypatch, tmp_path):
    captured: dict[str, object] = {}

    def fake_plan(_spec, **kwargs):
        captured.clear()
        captured.update(kwargs)
        return _forwarding_outcome(_spec)

    monkeypatch.setattr(plan_workflow, "plan", fake_plan)
    project = tmp_path / "project"
    project.mkdir()

    def run(**kwargs):
        plan_workflow.run_plan(
            _language_spec(),
            critic_backend=SimpleNamespace(),
            judge_backend=None,
            corpus=SimpleNamespace(),
            critic_rubric=SimpleNamespace(),
            **kwargs,
        )

    run(planner_backend=SimpleNamespace(), cwd=str(project))
    assert captured["project_root"] == project.resolve()

    monkeypatch.chdir(tmp_path)
    run(planner_backend=SimpleNamespace(), cwd="project")
    assert captured["project_root"] == project.resolve()

    run(planner_backend=SimpleNamespace())
    assert captured["project_root"] is None

    # A fixed candidate is reviewed, not parsed: no root is forwarded for it.
    run(candidate_dag=_candidate_with_languages(), cwd=str(project))
    assert captured["project_root"] is None


def test_run_plan_cwd_that_is_no_directory_raises_before_any_planner_call(
    tmp_path,
):
    """A ``cwd`` that is not an existing directory raises from Assay.

    The raise comes before the first Planner call.
    """

    planner = _Backend(json.dumps(_candidate_payload()))

    with pytest.raises(ValueError, match="not an existing directory"):
        plan_workflow.run_plan(
            _spec(),
            corpus=Corpus(tmp_path / "corpus"),
            cwd=str(tmp_path / "missing"),
            planner_backend=planner,
            critic_backend=_Backend(),
            judge_backend=_Backend(),
            critic_rubric=load_rubric("spec_clarity"),
            judge_rubric=load_rubric("spec_clarity"),
        )

    assert planner.invocations == []


def _plan_same_named_project(monkeypatch, tmp_path, *scopes, repairs=0):
    """Plan project ``demo`` whose root holds a real ``demo`` directory.

    Each ``(files_in_scope, creates_paths)`` pair is one Planner reply. The
    release pre-review gate is rooted at the same directory as ``cwd`` while
    the process runs elsewhere. Returns ``(outcome, planner)``.
    """

    repo = tmp_path / "repo"
    (repo / "demo" / "src").mkdir(parents=True)
    (repo / "demo" / "src" / "thing.py").write_text("x = 1\n")
    (repo / "src").mkdir()
    (repo / "src" / "other.py").write_text("y = 1\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    replies = []
    for files_in_scope, creates_paths in scopes:
        payload = _candidate_payload()
        directive = payload["tiers"][0]["slices"][0]["directive"]
        directive["files_in_scope"] = files_in_scope
        directive["creates_paths"] = creates_paths
        directive["blast_radius"]["max_files"] = 3
        replies.append(json.dumps(payload))
    corpus = Corpus(tmp_path / "corpus")

    def passing_review(artifact, rubric, **kwargs):
        return Verdict(
            rubric=rubric.name, decision="pass", findings=(),
            artifact_ref=corpus.put_artifact(artifact, kind="reviewed_artifacts"),
            artifact_commit=None, reasoning="fixture review",
            coverage=ReviewCoverage(
                complete=True,
                sources_reviewed=("artifact",),
                omissions=(), artifact_chars_total=len(artifact),
                artifact_chars_reviewed=len(artifact),
            ),
            backend_name="fixture", transcript_ref=None, cost_usd=0,
            execution=None, kind=kwargs["kind"],
            cache_creation_tokens=0, cache_read_tokens=0,
            execution_completeness=ExecutionCompleteness(
                token_usage_complete=True, cost_complete=True,
                terminal_complete=True, trace_complete=True,
            ),
        )

    monkeypatch.setattr(plan_workflow, "strict_review", passing_review)
    planner = _Backend(*replies)
    spec = _spec()

    outcome = plan_workflow.run_plan(
        spec,
        corpus=corpus,
        cwd=str(repo),
        planner_backend=planner,
        critic_backend=_Backend(),
        judge_backend=_Backend(),
        critic_rubric=load_rubric("spec_clarity"),
        judge_rubric=load_rubric("spec_clarity"),
        candidate_validator=build_pre_review_candidate_validator(
            spec=spec, project_root=repo
        ),
        max_candidate_validation_repairs=repairs,
    )
    return outcome, planner


def test_run_plan_keeps_real_same_named_directory_from_any_process_cwd(
    monkeypatch,
    tmp_path,
):
    """Planner scope canonicalization follows ``cwd``, not the process cwd.

    The existing file and the file created beside it both keep the real
    ``demo/`` directory, so the candidate passes the pre-review gate as
    written and the new file is not moved to the project root.
    """

    outcome, planner = _plan_same_named_project(
        monkeypatch,
        tmp_path,
        (["demo/src/thing.py"], ["demo/src/new_mod.py"]),
    )

    assert outcome.accepted
    assert len(planner.invocations) == 1
    assert outcome.spec.tier_dag is not None
    scoped = outcome.spec.tier_dag.tiers[0].slices[0].directive
    assert scoped.files_in_scope == ("demo/src/thing.py",)
    assert scoped.creates_paths == ("demo/src/new_mod.py",)


def test_run_plan_reports_repeated_project_name_under_real_same_named_directory(
    monkeypatch,
    tmp_path,
):
    """A path that only repeats the project name is reported, not rewritten.

    ``demo/src/other.py`` names nothing (the file is ``src/other.py``). With a
    real ``demo/`` directory Assay keeps the spelling, the pre-review gate
    reports the missing path, and the Planner's one correction is admitted.
    """

    outcome, planner = _plan_same_named_project(
        monkeypatch,
        tmp_path,
        (["demo/src/thing.py", "demo/src/other.py"], []),
        (["demo/src/thing.py", "src/other.py"], []),
        repairs=1,
    )

    assert len(planner.invocations) == 2
    assert (
        "missing_files_in_scope__s0__demo/src/other.py"
        in planner.invocations[1].user
    )
    assert "missing_files_in_scope__s0__demo/src/thing.py" not in (
        planner.invocations[1].user
    )
    assert outcome.accepted
    assert outcome.spec.tier_dag is not None
    scoped = outcome.spec.tier_dag.tiers[0].slices[0].directive
    assert scoped.files_in_scope == ("demo/src/thing.py", "src/other.py")


def test_run_plan_stops_on_planner_accounting_debt_before_critic(
    tmp_path: Path,
):
    dag = {
        "tiers": [{
            "tier_id": "t0",
            "depends_on": [],
            "slices": [{
                "id": "s0",
                "directive": {
                    "slice_id": "s0",
                    "intent": "implement",
                    "requirement_refs": ["implement"],
                    "files_in_scope": ["src/x.py"],
                    "creates_paths": [],
                    "verify_mode": "tests",
                    "blast_radius": {"max_files": 1},
                },
            }],
        }],
    }

    class _DebtPlanner:
        name = "planner"
        model = "planner-model"

        def __init__(self):
            self.calls = 0

        def invoke(self, _invocation):
            self.calls += 1
            return InvocationResult(
                final_message=json.dumps(dag),
                transcript=(),
                usage=Usage(
                    input_tokens=3,
                    output_tokens=4,
                    cost_usd=0.25,
                ),
                stop_reason="end_turn",
                completeness=ExecutionCompleteness(
                    token_usage_complete=False,
                    cost_complete=False,
                    terminal_complete=True,
                    trace_complete=True,
                ),
                execution_trace=BackendExecutionTrace(
                    backend=self.name,
                    requested_model=self.model,
                    events=(
                        BackendExecutionEvent(
                            sequence=0,
                            kind="terminal",
                            name="end_turn",
                        ),
                    ),
                ),
            )

    class _NoCritic:
        name = "critic"
        model = "critic-model"

        def __init__(self):
            self.calls = 0

        def invoke(self, _invocation):
            self.calls += 1
            raise AssertionError(
                "critic must not run after planner accounting debt"
            )

    planner = _DebtPlanner()
    critic = _NoCritic()
    spec = Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="demo",
            repo_url="https://example.invalid/demo.git",
            base_commit="0" * 40,
            branch=None,
            submodule_path=None,
            runners={},
        ),
        execution=None,
        intent="implement",
        constraints=(),
        done_criteria=(),
        plan_policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=False,
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
        depends_on=(),
        tier_dag=None,
        implementation_refs=(),
        verdict_refs=(),
        measurement_refs=(),
        lifecycle_event_refs=(),
    )

    outcome = plan_workflow.run_plan(
        spec,
        planner_backend=planner,
        critic_backend=critic,
        judge_backend=None,
        corpus=Corpus(tmp_path / "corpus"),
        critic_rubric=Rubric(
            name="critic",
            system_prompt="review",
            user_template="{artifact}",
        ),
    )

    assert outcome.status == "incomplete_accounting"
    assert outcome.decision == "inconclusive"
    assert outcome.cost_usd == 0.25
    assert planner.calls == 1
    assert critic.calls == 0
    assert outcome.spec.tier_dag is None


@pytest.mark.parametrize("debt_role", ["critic", "judge"])
def test_run_plan_stops_on_review_accounting_debt(
    tmp_path: Path,
    monkeypatch,
    debt_role: str,
):
    corpus = Corpus(tmp_path / "corpus")
    spec = Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="demo",
            repo_url="https://example.invalid/demo.git",
            base_commit="0" * 40,
            branch=None,
            submodule_path=None,
            runners={},
        ),
        execution=None,
        intent="implement",
        constraints=(),
        done_criteria=(),
        plan_policy=PlanPolicy(
            max_critique_rounds=1,
            judge_required=debt_role == "judge",
            breaker_required=False,
            persistence_veto_threshold=10,
        ),
        depends_on=(),
        tier_dag=None,
        implementation_refs=(),
        verdict_refs=(),
        measurement_refs=(),
        lifecycle_event_refs=(),
    )
    artifact = json.dumps({
        "tiers": [{
            "tier_id": "t0",
            "depends_on": [],
            "slices": [{
                "id": "s0",
                "directive": {
                    "slice_id": "s0",
                    "intent": "implement",
                    "requirement_refs": ["implement"],
                    "files_in_scope": ["src/x.py"],
                    "creates_paths": [],
                    "verify_mode": "tests",
                    "blast_radius": {"max_files": 1},
                },
            }],
        }],
    }).encode()
    artifact_ref = corpus.put_artifact(
        artifact,
        kind="reviewed_artifacts",
        name_hint="candidate.json",
    )
    transcript_ref = corpus.put_artifact(
        b"[]",
        kind="transcripts",
        name_hint="review.json",
    )

    def _verdict(role: str) -> Verdict:
        debt = role == debt_role
        return Verdict(
            rubric=role,
            decision="pass",
            findings=(),
            artifact_ref=artifact_ref,
            artifact_commit=None,
            reasoning=f"{role} pass diagnostic",
            coverage=ReviewCoverage(
                complete=True,
                sources_reviewed=("artifact",),
                omissions=(),
                artifact_chars_total=len(artifact),
                artifact_chars_reviewed=len(artifact),
            ),
            backend_name="stub",
            transcript_ref=transcript_ref,
            cost_usd=0.2 if role == "judge" else 0.1,
            execution=None,
            kind=role,
            execution_completeness=ExecutionCompleteness(
                token_usage_complete=not debt,
                cost_complete=not debt,
                terminal_complete=True,
                trace_complete=True,
            ),
            cache_creation_tokens=0,
            cache_read_tokens=0,
        )

    review_calls: list[str] = []

    def _strict_review(_artifact, *args, **kwargs):
        role = kwargs["kind"]
        review_calls.append(role)
        return _verdict(role)

    def _fake_plan(_spec, **kwargs):
        review_fn = kwargs["review_fn"]
        review_fn(
            artifact,
            backend=kwargs["critic_backend"],
            corpus=corpus,
            rubric=kwargs["critic_rubric"],
            kind="critic",
        )
        if debt_role == "critic":
            raise AssertionError("critic debt should have terminated")
        review_fn(
            artifact,
            backend=kwargs["judge_backend"],
            corpus=corpus,
            rubric=kwargs["judge_rubric"],
            kind="judge",
        )
        raise AssertionError("judge debt should have terminated")

    monkeypatch.setattr(plan_workflow, "strict_review", _strict_review)
    monkeypatch.setattr(plan_workflow, "plan", _fake_plan)

    planner_backend = SimpleNamespace()
    critic_backend = SimpleNamespace()
    judge_backend = (
        SimpleNamespace() if debt_role == "judge" else None
    )
    outcome = plan_workflow.run_plan(
        spec,
        planner_backend=planner_backend,
        critic_backend=critic_backend,
        judge_backend=judge_backend,
        corpus=corpus,
        critic_rubric=Rubric(
            name="critic",
            system_prompt="review",
            user_template="{artifact}",
        ),
        judge_rubric=(
            Rubric(
                name="judge",
                system_prompt="judge",
                user_template="{artifact}",
            )
            if debt_role == "judge"
            else None
        ),
    )

    assert outcome.status == "incomplete_accounting"
    assert outcome.decision == "inconclusive"
    assert outcome.cost_usd == pytest.approx(
        0.1 if debt_role == "critic" else 0.3
    )
    assert review_calls == (
        ["critic"] if debt_role == "critic" else ["critic", "judge"]
    )
    assert outcome.spec.tier_dag is None
    assert len(outcome.spec.verdict_refs) == (
        1 if debt_role == "critic" else 2
    )
    persisted = corpus.get_record(
        outcome.spec.verdict_refs[-1],
        as_type=Verdict,
    )
    assert persisted.kind == debt_role
    assert persisted.accounting_debt == (
        "token_usage_complete",
        "cost_complete",
    )
    assert f"{debt_role} returned incomplete aggregate accounting" in (
        outcome.reason
    )
