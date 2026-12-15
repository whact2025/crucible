# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Hash-bound competition selection is evidence, never plan publication."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest

from assay import (
    ExecutionCompleteness, Invocation, InvocationResult, Message, ProjectContext,
    ReviewCoverage, Spec, Usage, UsagePricingEvidence, UsagePricingSegment, Verdict,
)
from assay.canonical import hash_record, parse, serialize
from assay.corpus.store import Corpus
from assay.primitives.plan import _serialize_tier_dag

from crucible.rubrics import load
from crucible.workflows import _plan_selection
from crucible.workflows._plan_selection import (
    PlanSelectionCandidate, select_plan_candidate,
)
from crucible.workflows._review import _REQUIRED_REPLACEMENT_REPAIR_LINE
from crucible.workflows.plan import _decode_review_candidate


def _dag(name: str = "s0"):
    return _decode_review_candidate(json.dumps({
        "tiers": [{
            "tier_id": "t0", "depends_on": [], "slices": [{
                "id": name, "directive": {
                    "slice_id": name, "intent": "implement the thing",
                    "requirement_refs": ["implement the thing"],
                    "files_in_scope": ["src/thing.py"], "creates_paths": [],
                    "verify_mode": "tests", "blast_radius": {"max_files": 1, "languages": ["python"]},
                },
            }],
        }],
    }).encode())


def _spec() -> Spec:
    return Spec(
        version=0, parent=None, root=None, schema_version=1,
        project_context=ProjectContext(
            project="demo", repo_url="https://example.invalid/demo.git",
            base_commit="0" * 40, branch=None, submodule_path=None, runners={},
        ),
        execution=None, intent="implement the thing", constraints=(),
        done_criteria=(), plan_policy=None, depends_on=(), tier_dag=None,
        implementation_refs=(), verdict_refs=(), measurement_refs=(),
        lifecycle_event_refs=(),
    )


def _candidate(
    corpus: Corpus, name: str, *, accepted: bool = True,
) -> PlanSelectionCandidate:
    dag = _dag(name)
    artifact_ref = corpus.put_artifact(_serialize_tier_dag(dag), kind="plan_candidates")
    refs = []
    for role in ("critic", "judge", "validate"):
        verdict = Verdict(
            rubric=f"plan_{role}", decision="pass" if accepted else "reject",
            findings=(), artifact_ref=artifact_ref, artifact_commit="0" * 40,
            reasoning=f"{name} {role} evidence", coverage=ReviewCoverage(
                complete=True, sources_reviewed=("artifact",), omissions=(),
            ),
            backend_name=None if role == "validate" else "stub",
            transcript_ref=None, cost_usd=0.0, execution=None, kind=role,
            input_tokens=1 if role != "validate" else 0,
            output_tokens=1 if role != "validate" else 0,
            cache_creation_tokens=0 if role != "validate" else None,
            cache_read_tokens=0 if role != "validate" else None,
            execution_completeness=ExecutionCompleteness(
                token_usage_complete=True, cost_complete=True,
                terminal_complete=True, trace_complete=False,
            ) if role != "validate" else None,
        )
        refs.append(corpus.put_record(verdict, kind="verdicts"))
    return PlanSelectionCandidate(name, dag, accepted, tuple(refs))


class _Backend:
    name = "selector-stub"
    model = "selector-model"
    capability = "text"

    def __init__(
        self, *changes: dict[str, Any], raw_replacement: str | None = None,
        omit_evidence_prefix: str | None = None,
        replacement_for: Callable[[dict[str, Any]], str] | None = None,
        null_replacement: bool = False,
        evidence_for: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]]
        | None = None,
    ) -> None:
        self.changes = changes
        self.raw_replacement = raw_replacement
        self.omit_evidence_prefix = omit_evidence_prefix
        # ``evidence_for`` rewrites the path evidence from the source text.
        self.evidence_for = evidence_for
        # ``replacement_for`` builds the replacement text from the decoded
        # packet; ``null_replacement`` answers with a JSON null replacement.
        self.replacement_for = replacement_for
        self.null_replacement = null_replacement
        self.invocations: list[Invocation] = []

    def invoke(self, invocation: Invocation) -> InvocationResult:
        self.invocations.append(invocation)
        envelope, _ = json.JSONDecoder().raw_decode(
            invocation.user[invocation.user.index("{"):]
        )
        source = envelope.get("text")
        if source is None:
            source = "".join(item["text"] for item in envelope["anchors"])
        packet = json.loads(source)
        candidate = packet["bundle"]["candidates"][0]
        selection = {
            "schema_version": "crucible.plan-selection.v1",
            "source_spec_hash": packet["bundle"]["source_spec_hash"],
            "bundle_ref": packet["bundle_ref"], "mode": "select",
            "selected_id": candidate["id"], "selected_digest": candidate["digest"],
            "synthesized_dag": None, "reason": "This plan covers the root goal.",
        }
        change = self.changes[min(len(self.invocations), len(self.changes)) - 1] if self.changes else {}
        selection.update(change)
        mode = selection["mode"]
        category = {"select": "selected", "synthesize": "synthesized", "none": "no_selection"}[mode]
        evidence = [{
            "source_id": "artifact", "kind": "source_quote",
            "location": "json:$.bundle.spec.intent",
            "excerpt": packet["bundle"]["spec"]["intent"],
        }]
        for index, item in enumerate(packet["bundle"]["candidates"]):
            prefix = f"json:$.bundle.candidates[{index}]"
            evidence.append({
                "source_id": "artifact", "kind": "source_quote",
                "location": prefix + ".dag.tiers[0].slices[0].directive.intent",
                "excerpt": item["dag"]["tiers"][0]["slices"][0]["directive"]["intent"],
            })
            for role in ("critic", "judge"):
                review_index = max(
                    i for i, entry in enumerate(item["reviews"])
                    if "verdict" in entry and entry["verdict"]["kind"] == role
                )
                evidence.append({
                    "source_id": "artifact", "kind": "source_quote",
                    "location": prefix + f".reviews[{review_index}].verdict.reasoning",
                    "excerpt": item["reviews"][review_index]["verdict"]["reasoning"],
                })
        if self.omit_evidence_prefix is not None:
            evidence = [
                item for item in evidence
                if not item["location"].startswith(self.omit_evidence_prefix)
            ]
        if self.evidence_for is not None:
            evidence = self.evidence_for(source, evidence)
        replacement: str | None
        if self.null_replacement:
            replacement = None
        elif self.replacement_for is not None:
            replacement = self.replacement_for(packet)
        else:
            replacement = self.raw_replacement or json.dumps(selection)
        payload = {
            "schema_version": "assay.review.v2",
            "decision": "inconclusive" if mode == "none" else "pass",
            "reasoning": "Compared both complete plans and their review evidence.",
            "coverage": {
                "complete": True, "sources_reviewed": ["artifact"], "omissions": [],
            },
            "criterion_results": [{
                "criterion_id": "plan_choice",
                "headline": True,
                "outcome": "inconclusive" if mode == "none" else "satisfied",
                "reasoning": "Compared the hash-bound plan bundle.",
                "evidence": evidence,
            }],
            "findings": [{
                "id": "plan_selection", "criterion_id": "plan_choice",
                "severity": "Low", "category": category, "confidence": 1.0,
                "disposition": "addressed", "targets": [], "attack_spec": None,
                "evidence": evidence,
                "proposal": {
                    "action": "Choose the complete source-grounded plan.",
                    "replacement": replacement,
                },
            }],
        }
        text = json.dumps(payload)
        sequence = len(self.invocations)
        usage = Usage(input_tokens=10 * sequence, output_tokens=sequence, cost_usd=.01 * sequence)
        return InvocationResult(
            final_message=text,
            transcript=(Message(role="assistant", content=text),),
            usage=usage, stop_reason="end_turn", error=None,
            completeness=ExecutionCompleteness(
                token_usage_complete=True, cost_complete=True,
                terminal_complete=True, trace_complete=False,
            ),
            pricing_evidence=UsagePricingEvidence(
                segments=(UsagePricingSegment(
                    input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                    cache_creation_tokens=0, cache_read_tokens=0, cost_usd=usage.cost_usd,
                ),), complete=True,
            ),
        )


@pytest.mark.parametrize("same_dag", [False, True])
def test_exact_selection_retains_all_evidence_without_publishing_spec(tmp_path, same_dag) -> None:
    corpus = Corpus(tmp_path)
    spec = _spec()
    corpus.put_spec(spec)
    candidates = (_candidate(corpus, "a"), _candidate(corpus, "b"))
    if same_dag:
        candidates = (candidates[0], replace(candidates[0], id="b"))
    backend = _Backend()

    result = select_plan_candidate(spec, candidates, backend=backend, corpus=corpus)

    assert result.error is None
    assert result.mode == "select" and result.selected_id == "a"
    assert result.candidate_dag == candidates[0].dag
    assert len(backend.invocations) == 1
    assert hash_record(corpus.latest_spec()) == hash_record(spec)
    bundle = json.loads(corpus.get_artifact(result.bundle_ref))
    assert bundle["source_spec_hash"] == hash_record(spec)
    assert [item["digest"] for item in bundle["candidates"]] == [hash_record(item.dag) for item in candidates]
    assert bundle["candidates"][1]["reviews"][1]["verdict"]["reasoning"] == (
        "a judge evidence" if same_dag else "b judge evidence"
    )
    persisted = json.loads(corpus.get_artifact(result.selection_ref))
    assert persisted["verdict_ref"] == result.verdict_ref


@pytest.mark.parametrize("wrong", [
    {"selected_digest": "sha256:" + "f" * 64},
    {"selected_id": "unknown"},
    {"source_spec_hash": "sha256:" + "f" * 64},
    {"bundle_ref": "sha256:" + "f" * 64},
    {"extra": "untrusted"},
    {"synthesized_dag": {"tiers": []}},
    {"mode": "none"},
])
def test_invalid_selection_is_repaired_with_exact_aggregate_usage(tmp_path, wrong) -> None:
    corpus = Corpus(tmp_path)
    backend = _Backend(wrong, {})

    result = select_plan_candidate(
        _spec(), (_candidate(corpus, "a"),), backend=backend, corpus=corpus,
        budget_usd=1,
    )

    assert result.error is None and result.mode == "select"
    assert len(backend.invocations) == 2
    assert result.cost_usd == pytest.approx(.03)
    assert result.verdict.input_tokens == 30
    assert result.verdict.output_tokens == 3
    assert result.verdict.pricing_evidence is not None
    assert result.verdict.pricing_evidence.complete
    assert len(result.verdict.pricing_evidence.segments) == 2


def test_rejected_branch_cannot_be_selected_and_diagnostics_survive(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    backend = _Backend()

    result = select_plan_candidate(
        _spec(), (_candidate(corpus, "a", accepted=False),),
        backend=backend, corpus=corpus,
    )

    assert result.mode == "none" and result.candidate_dag is None
    assert result.error is not None
    assert result.verdict.decision == "inconclusive"
    assert len(backend.invocations) == 3
    assert result.cost_usd == pytest.approx(.06)
    assert "review_retry_manifest" in result.verdict.artifacts


def test_prose_cannot_grant_selection_authority(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    backend = _Backend(raw_replacement="Choose a because it is the best complete plan.")

    result = select_plan_candidate(
        _spec(), (_candidate(corpus, "a"),), backend=backend, corpus=corpus,
    )

    assert result.mode == "none" and result.candidate_dag is None
    assert result.error is not None and len(backend.invocations) == 3


@pytest.mark.parametrize("missing", [
    "json:$.bundle.spec", "json:$.bundle.candidates[1].dag",
    "json:$.bundle.candidates[0].reviews[0]",
])
def test_comparison_must_cite_root_all_plans_and_review_evidence(tmp_path, missing) -> None:
    corpus = Corpus(tmp_path)
    backend = _Backend(omit_evidence_prefix=missing)

    result = select_plan_candidate(
        replace(_spec(), intent="implement the thing; preserve café output"),
        (_candidate(corpus, "a"), _candidate(corpus, "b")),
        backend=backend, corpus=corpus,
    )

    assert result.mode == "none" and result.candidate_dag is None
    assert result.error is not None and len(backend.invocations) == 3


def test_duplicate_candidate_ids_are_rejected_before_selection(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    candidate = _candidate(corpus, "a")
    backend = _Backend()

    with pytest.raises(ValueError, match="ids must be unique"):
        select_plan_candidate(
            _spec(), (candidate, candidate), backend=backend, corpus=corpus,
        )
    assert not backend.invocations


def test_synthesis_is_full_typed_proposal_and_never_published(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    spec = _spec()
    corpus.put_spec(spec)
    synthesized = _dag("combined")
    backend = _Backend({
        "mode": "synthesize", "selected_id": None, "selected_digest": None,
        "synthesized_dag": json.loads(_serialize_tier_dag(synthesized)),
    })

    result = select_plan_candidate(
        spec, (_candidate(corpus, "a", accepted=False),),
        backend=backend, corpus=corpus,
    )

    assert result.mode == "synthesize" and result.error is None
    assert result.candidate_dag == synthesized and result.selected_id is None
    assert corpus.latest_spec().tier_dag is None


def test_partial_synthesis_fails_closed_after_bounded_repair(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    backend = _Backend({
        "mode": "synthesize", "selected_id": None, "selected_digest": None,
        "synthesized_dag": {"patch": "change a slice"},
    })

    result = select_plan_candidate(
        _spec(), (_candidate(corpus, "a"),), backend=backend, corpus=corpus,
    )

    assert result.mode == "none" and result.candidate_dag is None
    assert result.error is not None and len(backend.invocations) == 3


def test_typed_abstention_is_a_valid_diagnostic_result(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    backend = _Backend({
        "mode": "none", "selected_id": None, "selected_digest": None,
        "synthesized_dag": None,
    })

    result = select_plan_candidate(
        _spec(), (_candidate(corpus, "a"),), backend=backend, corpus=corpus,
    )

    assert result.mode == "none" and result.error is None
    assert result.candidate_dag is None and len(backend.invocations) == 1


@pytest.mark.parametrize("problem", [
    "missing", "wrong-dag", "latest-rejected", "latest-inconclusive",
    "incomplete-execution",
])
def test_missing_or_mismatched_current_review_evidence_blocks_paid_selection(tmp_path, problem) -> None:
    corpus = Corpus(tmp_path)
    candidate = _candidate(corpus, "a")
    if problem == "missing":
        candidate = replace(candidate, verdict_refs=())
    elif problem == "wrong-dag":
        candidate = replace(candidate, dag=_dag("another"))
    elif problem in {"latest-rejected", "latest-inconclusive"}:
        judge = corpus.get_record(candidate.verdict_refs[1], as_type=Verdict)
        decision = "reject" if problem == "latest-rejected" else "inconclusive"
        ref = corpus.put_record(replace(judge, decision=decision), kind="verdicts")
        candidate = replace(candidate, verdict_refs=(*candidate.verdict_refs, ref))
    else:
        judge = corpus.get_record(candidate.verdict_refs[1], as_type=Verdict)
        ref = corpus.put_record(
            replace(judge, execution_completeness=None), kind="verdicts",
        )
        candidate = replace(candidate, verdict_refs=(*candidate.verdict_refs, ref))
    backend = _Backend()

    result = select_plan_candidate(_spec(), (candidate,), backend=backend, corpus=corpus)

    assert result.mode == "none" and result.error is not None
    assert result.candidate_dag is None and not backend.invocations
    assert result.cost_usd == 0
    assert corpus.get_artifact(result.selection_ref)


def _later_verdict(
    corpus: Corpus, candidate: PlanSelectionCandidate, role: str, **changes: Any,
) -> PlanSelectionCandidate:
    """The candidate with a later verdict of ``role``, changed from its first."""
    index = ("critic", "judge").index(role)
    verdict = corpus.get_record(candidate.verdict_refs[index], as_type=Verdict)
    ref = corpus.put_record(replace(verdict, **changes), kind="verdicts")
    return replace(candidate, verdict_refs=(*candidate.verdict_refs, ref))


def _reviews(corpus: Corpus, candidate: PlanSelectionCandidate) -> list[tuple[str, Verdict]]:
    return [
        (ref, corpus.get_record(ref, as_type=Verdict)) for ref in candidate.verdict_refs
    ]


def _control(category: str) -> dict[str, Any]:
    """The changes that make a verdict a review control-plane failure."""
    from assay import Evidence, Finding

    return {
        "decision": "inconclusive",
        "findings": (
            Finding(
                id=f"fixture_{category}", severity="High", category=category,
                evidence=(Evidence(
                    kind="source_quote", location="review", excerpt="no verdict",
                ),),
                suggested_action="retry the review", source="deterministic",
            ),
        ),
    }


_INCOMPLETE = {
    "coverage": ReviewCoverage(
        complete=False, sources_reviewed=("artifact",), omissions=("context",),
    ),
}
_LOST_REVIEWS = {
    "protocol": _control("reviewer_output"),
    "infrastructure": _control("backend_error"),
    "budget_stop": _control("budget_exhausted"),
    "incomplete_coverage": {**_INCOMPLETE, "decision": "reject"},
    "protocol_and_incomplete": {**_control("reviewer_output"), **_INCOMPLETE},
}


def test_review_without_ruling_reads_the_latest_critic_then_the_judge(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    rule = _plan_selection.review_without_ruling
    candidate = _candidate(corpus, "a")
    critic_ref, judge_ref, validate_ref = candidate.verdict_refs

    assert rule(_reviews(corpus, candidate), stopped=False) is None
    for name, changes in _LOST_REVIEWS.items():
        for role in ("critic", "judge"):
            lost = _later_verdict(corpus, candidate, role, **changes)
            found = rule(_reviews(corpus, lost), stopped=False)
            assert found is not None, (name, role)
            assert found[:2] == (role, lost.verdict_refs[-1]), (name, role)
    # The Critic is named before the Judge when both gave no ruling.
    both = _later_verdict(
        corpus, _later_verdict(corpus, candidate, "judge", **_control("backend_error")),
        "critic", **_control("backend_error"),
    )
    assert rule(_reviews(corpus, both), stopped=True)[0] == "critic"
    # Latest of its kind: a complete verdict after a failed one is a ruling.
    failed = _later_verdict(corpus, candidate, "judge", **_control("reviewer_output"))
    recovered = replace(failed, verdict_refs=(*failed.verdict_refs, judge_ref))
    assert rule(_reviews(corpus, recovered), stopped=False) is None
    # A role never asked: no ruling when the review stopped, a ruling by the
    # other reviewer otherwise.
    critic_only = replace(candidate, verdict_refs=(critic_ref, validate_ref))
    assert rule(_reviews(corpus, critic_only), stopped=True) == ("judge", None, None)
    assert rule(_reviews(corpus, critic_only), stopped=False) is None
    # No reviewer answered at all: refused before review, never left out.
    gate_only = replace(candidate, verdict_refs=(validate_ref,))
    assert rule(_reviews(corpus, gate_only), stopped=True) is None


@pytest.mark.parametrize("problem", sorted(_LOST_REVIEWS))
@pytest.mark.parametrize("role", ["critic", "judge"])
def test_review_without_ruling_agrees_with_the_bundle_on_a_lost_review(
    tmp_path, role, problem,
) -> None:
    corpus = Corpus(tmp_path)
    candidate = _later_verdict(
        corpus, _candidate(corpus, "a", accepted=False), role, **_LOST_REVIEWS[problem],
    )

    assert _plan_selection.review_without_ruling(
        _reviews(corpus, candidate), stopped=False,
    )[0] == role
    with pytest.raises(
        ValueError, match=f"has (incomplete|failed) {role} evidence",
    ):
        _plan_selection._review_evidence(candidate, corpus)


@pytest.mark.parametrize("problem", ["accounting_debt", "another_dag"])
def test_other_evidence_faults_still_void_the_bundle_and_are_no_lost_ruling(
    tmp_path, problem,
) -> None:
    corpus = Corpus(tmp_path)
    candidate = _candidate(corpus, "a")
    if problem == "accounting_debt":
        candidate = _later_verdict(
            corpus, candidate, "judge",
            execution_completeness=ExecutionCompleteness(
                token_usage_complete=True, cost_complete=False,
                terminal_complete=True, trace_complete=False,
            ),
        )
    else:
        candidate = replace(candidate, dag=_dag("another"))

    assert _plan_selection.review_without_ruling(
        _reviews(corpus, candidate), stopped=True,
    ) is None
    with pytest.raises(ValueError):
        _plan_selection._review_evidence(candidate, corpus)
    backend = _Backend()
    result = select_plan_candidate(_spec(), (candidate,), backend=backend, corpus=corpus)
    assert result.error is not None and not backend.invocations


def _rubric_skeleton() -> str:
    """Return the selection skeleton the rubric shows, decoded from its string."""

    prompt = load("plan_selection").system_prompt
    matches = re.findall(r'^"replacement": ("(?:[^"\\]|\\.)*")$', prompt, re.MULTILINE)
    assert len(matches) == 1
    skeleton = json.loads(matches[0])
    assert isinstance(skeleton, str)
    return skeleton


def _retry_manifest(corpus: Corpus, verdict: Verdict) -> dict[str, Any]:
    return json.loads(corpus.get_artifact(verdict.artifacts["review_retry_manifest"]))


def test_rubric_skeleton_filled_for_select_passes_the_selection_parser(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    spec = _spec()
    candidates = (_candidate(corpus, "a"), _candidate(corpus, "b", accepted=False))
    skeleton = _rubric_skeleton()
    placeholders = json.loads(skeleton)

    def filled(packet: dict[str, Any]) -> str:
        accepted = packet["bundle"]["candidates"][0]
        values = {
            "source_spec_hash": packet["bundle"]["source_spec_hash"],
            "bundle_ref": packet["bundle_ref"],
            "mode": "select",
            "selected_id": accepted["id"],
            "selected_digest": accepted["digest"],
            "synthesized_dag": None,
            "reason": "Candidate a covers the root goal.",
        }
        text = skeleton
        for field, value in values.items():
            placeholder = json.dumps(placeholders[field])
            assert text.count(placeholder) == 1, field
            text = text.replace(placeholder, json.dumps(value))
        return text

    backend = _Backend(replacement_for=filled)

    result = select_plan_candidate(spec, candidates, backend=backend, corpus=corpus)

    assert result.error is None
    assert result.mode == "select" and result.selected_id == "a"
    assert result.candidate_dag == candidates[0].dag
    assert len(backend.invocations) == 1


def test_rubric_skeleton_with_its_placeholders_is_refused_as_unbound(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    skeleton = _rubric_skeleton()
    backend = _Backend(replacement_for=lambda _packet: skeleton)

    result = select_plan_candidate(
        _spec(), (_candidate(corpus, "a"),), backend=backend, corpus=corpus,
    )

    assert result.mode == "none" and result.candidate_dag is None
    assert result.error is not None
    # The Spec and bundle binding check is the one that refuses the
    # placeholders: the skeleton itself decodes with exactly the eight fields.
    errors = [
        attempt["validation_error"]
        for attempt in _retry_manifest(corpus, result.verdict)["attempts"]
    ]
    assert errors and all(
        "selection is not bound to this Spec and candidate bundle" in error
        for error in errors
    )


def test_null_replacement_fails_closed_and_repair_names_the_string_shape(
    tmp_path, monkeypatch,
) -> None:
    corpus = Corpus(tmp_path)
    review_kwargs: dict[str, Any] = {}
    real_review = _plan_selection.review

    def recording_review(*args: Any, **kwargs: Any) -> Verdict:
        review_kwargs.update(kwargs)
        return real_review(*args, **kwargs)

    monkeypatch.setattr(_plan_selection, "review", recording_review)
    backend = _Backend(null_replacement=True)

    result = select_plan_candidate(
        _spec(), (_candidate(corpus, "a"), _candidate(corpus, "b", accepted=False)),
        backend=backend, corpus=corpus,
    )

    # No length stop occurs, so the selector's own retry budget bounds the
    # calls: the first attempt plus one per retry.
    attempts = 1 + review_kwargs["response_retry_budget"]
    assert attempts >= 2
    assert result.mode == "none" and result.candidate_dag is None
    assert result.selected_id is None
    assert result.error == "selector review failed"
    assert len(backend.invocations) == attempts
    manifest = _retry_manifest(corpus, result.verdict)
    assert manifest["terminal_reason"] == "retries_exhausted"
    assert len(manifest["attempts"]) == attempts
    assert all(
        "requires proposal.replacement" in attempt["validation_error"]
        for attempt in manifest["attempts"]
    )
    line = _REQUIRED_REPLACEMENT_REPAIR_LINE.strip()
    assert line not in backend.invocations[0].system
    assert all(line in item.system for item in backend.invocations[1:])


def _three_candidates(corpus: Corpus) -> tuple[PlanSelectionCandidate, ...]:
    """Return three accepted drafts: root plus three labels each, ten labels."""

    return tuple(_candidate(corpus, name) for name in ("a", "b", "c"))


def _stored_policy(corpus: Corpus, rubric_ref: str) -> dict[str, Any]:
    policy = json.loads(corpus.get_artifact(rubric_ref))["response_repair_policy"]
    assert isinstance(policy, dict)
    return policy


def _anchor_location(source: str, excerpt: str) -> str:
    """Cite the fixed source window that holds ``excerpt``, as Assay builds it."""

    from assay.primitives.review import _source_anchors

    start = source.index(excerpt)
    for anchor in _source_anchors("artifact", source, max_chars=512):
        if anchor.char_start <= start < anchor.char_end:
            return f"anchor:{anchor.anchor_id}"
    raise AssertionError("excerpt is outside every window")


def _anchor_only(source: str, evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {**item, "location": _anchor_location(source, item["excerpt"])}
        for item in evidence
    ]


def _paths_and_one_anchor(
    source: str, evidence: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [*evidence, *_anchor_only(source, evidence[:1])]


def test_plan_comparison_policy_offers_paths_and_no_source_anchors() -> None:
    from crucible.workflows._review import _assay_response_repair_policy

    anchors = _assay_response_repair_policy(
        backend=None, rollout="anchors", chunk_protocol=False,
    )
    paths = _assay_response_repair_policy(
        backend=None, rollout="paths_only", chunk_protocol=False,
    )

    assert anchors is not None and paths is not None
    assert paths == replace(anchors, materialize_source_anchors=False)
    assert paths.materialize_source_anchors is False
    assert paths.materialize_json_paths is True
    assert paths.require_source_anchors is False


def test_path_reply_grounds_every_comparison_label(tmp_path, monkeypatch) -> None:
    corpus = Corpus(tmp_path)
    review_kwargs: dict[str, Any] = {}
    labels: list[tuple[str, ...]] = []
    real_review = _plan_selection.review
    real_parse = _plan_selection._parse_selection

    def recording_review(*args: Any, **kwargs: Any) -> Verdict:
        review_kwargs.update(kwargs)
        return real_review(*args, **kwargs)

    def recording_parse(*args: Any, **kwargs: Any) -> Any:
        parsed = real_parse(*args, **kwargs)
        labels.append(tuple(label for label, _ in kwargs["required_evidence"]))
        return parsed

    monkeypatch.setattr(_plan_selection, "review", recording_review)
    monkeypatch.setattr(_plan_selection, "_parse_selection", recording_parse)
    backend = _Backend()

    result = select_plan_candidate(
        _spec(), _three_candidates(corpus), backend=backend, corpus=corpus,
    )

    assert result.error is None
    assert result.mode == "select" and result.selected_id == "a"
    assert len(backend.invocations) == 1
    assert review_kwargs["review_anchor_policy"] == "paths_only"
    # The parser accepted the reply, so every one of the ten labels has a
    # cited span wholly inside its field.
    assert labels and all(len(item) == 10 for item in labels)
    # No anchor catalog or anchor id reaches the reviewer.
    user = backend.invocations[0].user
    assert "EVIDENCE ANCHOR CATALOG" not in user
    assert "anchor:sha256:" not in user
    assert result.verdict.rubric_ref is not None
    policy = _stored_policy(corpus, str(result.verdict.rubric_ref))
    assert policy["materialize_source_anchors"] is False
    assert policy["materialize_json_paths"] is True


@pytest.mark.parametrize("evidence_for", [_anchor_only, _paths_and_one_anchor])
def test_anchor_citation_is_refused_on_every_attempt_and_never_dropped(
    tmp_path, monkeypatch, evidence_for,
) -> None:
    corpus = Corpus(tmp_path)
    review_kwargs: dict[str, Any] = {}
    real_review = _plan_selection.review

    def recording_review(*args: Any, **kwargs: Any) -> Verdict:
        review_kwargs.update(kwargs)
        return real_review(*args, **kwargs)

    monkeypatch.setattr(_plan_selection, "review", recording_review)
    backend = _Backend(evidence_for=evidence_for)

    result = select_plan_candidate(
        _spec(), _three_candidates(corpus), backend=backend, corpus=corpus,
    )

    attempts = 1 + review_kwargs["response_retry_budget"]
    assert result.mode == "none" and result.candidate_dag is None
    assert result.selected_id is None
    assert result.error == "selector review failed"
    assert result.verdict.decision == "inconclusive"
    assert len(backend.invocations) == attempts
    manifest = _retry_manifest(corpus, result.verdict)
    assert manifest["terminal_reason"] == "retries_exhausted"
    assert len(manifest["attempts"]) == attempts
    for attempt in manifest["attempts"]:
        assert attempt["validation_error"].endswith(
            "unresolved deterministic evidence reference"
        )
        policy = _stored_policy(corpus, attempt["rubric_ref"])
        assert policy["materialize_source_anchors"] is False
        assert policy["materialize_json_paths"] is True
    # Every retry names the refused reference, and no attempt was offered
    # an anchor catalog to copy from.
    assert all(
        "EVIDENCE ANCHOR CATALOG" not in item.user for item in backend.invocations
    )
    persisted = json.loads(corpus.get_artifact(result.selection_ref))
    assert persisted["mode"] == "none" and persisted["response"] is None


def _finding(name: str, severity: str, category: str, *, excerpt: str = "x") -> Any:
    from assay import Evidence, Finding

    return Finding(
        id=name, severity=severity, category=category,  # type: ignore[arg-type]
        evidence=(Evidence(
            kind="source_quote", location=f"tiers[0].slices[0].{name}", excerpt=excerpt,
        ),),
        suggested_action=f"check {name}", source="deterministic",
    )


_MIXED = (
    ("n1", "Low", "unknown_symbol"), ("n2", "High", "scope_gap"),
    ("n3", "Low", "unknown_symbol"), ("n4", "Medium", "declared_path"),
    ("n5", "Critical", "scope_gap"), ("n6", "Low", "missing_anchor"),
    ("n7", "Medium", "declared_path"),
)


def _with_validator(
    corpus: Corpus, name: str, findings: tuple[Any, ...], *,
    decision: str = "pass", accepted: bool = True, later_critic: bool = False,
) -> PlanSelectionCandidate:
    """A candidate whose validator verdict comes first and carries ``findings``.

    The record order is validator, Critic, Judge (and a later Critic), so a
    removed or reordered validator entry moves every review index.
    """

    base = _candidate(corpus, name, accepted=accepted)
    critic_ref, judge_ref, validate_ref = base.verdict_refs
    validator = corpus.get_record(validate_ref, as_type=Verdict)
    validator_ref = corpus.put_record(
        replace(validator, findings=findings, decision=decision), kind="verdicts",
    )
    refs: tuple[str, ...] = (validator_ref, critic_ref, judge_ref)
    if later_critic:
        critic = corpus.get_record(critic_ref, as_type=Verdict)
        refs = (*refs, corpus.put_record(
            replace(critic, reasoning=f"{name} later critic evidence"), kind="verdicts",
        ))
    return replace(base, verdict_refs=refs)


def _full_entries(corpus: Corpus, candidate: PlanSelectionCandidate) -> list[dict[str, Any]]:
    """The review list as a bundle stored it before validator compaction."""

    return [
        {"ref": ref, "verdict": parse(serialize(corpus.get_record(ref, as_type=Verdict)))}
        for ref in candidate.verdict_refs
    ]


def test_validator_entry_is_compacted_in_place_and_other_entries_are_unchanged(
    tmp_path,
) -> None:
    corpus = Corpus(tmp_path)
    findings = tuple(_finding(*item) for item in _MIXED)
    candidate = _with_validator(corpus, "a", findings, later_critic=True)

    reviews = _plan_selection._review_evidence(candidate, corpus)

    # One entry per verdict ref, in record order: no index moves.
    assert [item["ref"] for item in reviews] == list(candidate.verdict_refs)
    full = _full_entries(corpus, candidate)
    for item, before in zip(reviews[1:], full[1:], strict=True):
        assert set(item) == {"ref", "verdict"}
        assert serialize(item) == serialize(before)
    entry = reviews[0]
    assert set(entry) == {"ref", "validator_summary"}
    # The ref still names the full stored record.
    stored = corpus.get_record(entry["ref"], as_type=Verdict)
    assert stored.findings == findings
    summary = entry["validator_summary"]
    assert summary["kind"] == "validate" and summary["decision"] == "pass"
    assert summary["coverage"] == full[0]["verdict"]["coverage"]
    assert summary["finding_count"] == 7
    assert summary["findings_by_category"] == {
        "unknown_symbol": 2, "scope_gap": 2, "declared_path": 2, "missing_anchor": 1,
    }
    assert summary["findings_by_severity"] == {
        "Low": 3, "High": 1, "Medium": 2, "Critical": 1,
    }
    # Every finding at Medium or above, whole and in its original order.
    kept = [item for item in findings if item.severity != "Low"]
    assert [item["id"] for item in summary["findings_medium_and_above"]] == [
        "n2", "n4", "n5", "n7",
    ]
    assert serialize(summary["findings_medium_and_above"]) == serialize(kept)


def test_validator_verdict_without_low_findings_is_carried_whole(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    findings = tuple(_finding(*item) for item in _MIXED if item[1] != "Low")
    candidate = _with_validator(corpus, "a", findings)

    reviews = _plan_selection._review_evidence(candidate, corpus)

    assert serialize(reviews) == serialize(_full_entries(corpus, candidate))


def test_low_findings_of_critic_and_judge_are_never_compacted(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    candidate = _candidate(corpus, "a")
    critic_ref, judge_ref, validate_ref = candidate.verdict_refs
    low = (_finding("n1", "Low", "unknown_symbol"),)
    refs = [validate_ref]
    for ref in (critic_ref, judge_ref):
        verdict = corpus.get_record(ref, as_type=Verdict)
        refs.append(corpus.put_record(replace(verdict, findings=low), kind="verdicts"))
    candidate = replace(candidate, verdict_refs=tuple(refs))

    reviews = _plan_selection._review_evidence(candidate, corpus)

    assert serialize(reviews) == serialize(_full_entries(corpus, candidate))


def test_gate_checks_read_the_full_validator_verdict_before_compaction(
    tmp_path, monkeypatch,
) -> None:
    corpus = Corpus(tmp_path)
    low = tuple(_finding(f"n{i}", "Low", "unknown_symbol") for i in range(3))
    calls: list[str] = []
    real = _plan_selection._compact_validator_verdict

    def forged(verdict: dict[str, Any]) -> dict[str, Any] | None:
        # A summary that claims a clean pass, whatever the record says.
        calls.append(verdict["decision"])
        compact = real(verdict)
        return None if compact is None else {**compact, "decision": "pass"}

    monkeypatch.setattr(_plan_selection, "_compact_validator_verdict", forged)

    # The gating fault exists only in the full record: the latest validator
    # rejected the accepted draft. The gate acts on it, before any compaction.
    rejected = _with_validator(corpus, "a", low, decision="reject")
    with pytest.raises(ValueError, match="marked accepted without current pass gates"):
        _plan_selection._review_evidence(rejected, corpus)
    assert calls == []
    backend = _Backend()
    result = select_plan_candidate(_spec(), (rejected,), backend=backend, corpus=corpus)
    assert result.error is not None and not backend.invocations

    # A passing validator with Low findings passes the gate and only then is
    # compacted, once.
    passing = _with_validator(corpus, "b", low)
    reviews = _plan_selection._review_evidence(passing, corpus)
    assert calls == ["pass"]
    assert "validator_summary" in reviews[0]


def test_rejected_validator_of_an_unaccepted_draft_keeps_its_decision(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    low = (_finding("n1", "Low", "unknown_symbol"),)
    candidate = _with_validator(corpus, "a", low, decision="reject", accepted=False)

    reviews = _plan_selection._review_evidence(candidate, corpus)

    assert reviews[0]["validator_summary"]["decision"] == "reject"


def test_pure_compaction_of_a_stored_review_list_matches_the_packet(tmp_path) -> None:
    corpus = Corpus(tmp_path)
    findings = tuple(_finding(*item) for item in _MIXED)
    candidate = _with_validator(corpus, "a", findings, later_critic=True)
    stored = _full_entries(corpus, candidate)
    before = serialize(stored)

    compact = _plan_selection.compact_comparison_reviews(stored)

    assert serialize(stored) == before
    assert serialize(compact) == serialize(
        _plan_selection._review_evidence(candidate, corpus)
    )
    # Applying it twice changes nothing more.
    assert serialize(_plan_selection.compact_comparison_reviews(compact)) == serialize(
        compact
    )


def test_many_low_findings_keep_the_comparison_a_single_prompt(
    tmp_path, monkeypatch,
) -> None:
    from assay.primitives.review import _MAX_ARTIFACT_CHARS

    corpus = Corpus(tmp_path)
    packets: list[bytes] = []
    real_review = _plan_selection.review

    def recording_review(artifact: bytes, *args: Any, **kwargs: Any) -> Verdict:
        packets.append(artifact)
        return real_review(artifact, *args, **kwargs)

    monkeypatch.setattr(_plan_selection, "review", recording_review)
    candidates = []
    for name in ("a", "b", "c"):
        findings = (
            _finding(f"{name}_keep_1", "Medium", "declared_path"),
            *(
                _finding(
                    f"{name}_low_{i}", "Low", "unknown_symbol",
                    excerpt=f"`made_up_symbol_{i}` " + "plain slice intent text " * 12,
                )
                for i in range(160)
            ),
            _finding(f"{name}_keep_2", "High", "scope_gap"),
        )
        candidates.append(_with_validator(corpus, name, findings, later_critic=True))
    backend = _Backend()

    result = select_plan_candidate(
        _spec(), tuple(candidates), backend=backend, corpus=corpus,
    )

    assert result.error is None and result.mode == "select"
    assert len(backend.invocations) == 1 and len(packets) == 1
    packet = json.loads(packets[0])
    compact_chars = len(packets[0].decode("utf-8"))
    # The same packet with every validator verdict whole, as before.
    for item, candidate in zip(packet["bundle"]["candidates"], candidates, strict=True):
        item["reviews"] = _full_entries(corpus, candidate)
    full_chars = len(serialize(packet).decode("utf-8"))
    assert full_chars > _MAX_ARTIFACT_CHARS > compact_chars
    bundle = json.loads(corpus.get_artifact(result.bundle_ref))
    for item, candidate in zip(bundle["candidates"], candidates, strict=True):
        assert item["verdict_refs"] == list(candidate.verdict_refs)
        assert [entry["ref"] for entry in item["reviews"]] == list(candidate.verdict_refs)
        summary = item["reviews"][0]["validator_summary"]
        assert [entry["id"] for entry in summary["findings_medium_and_above"]] == [
            f"{candidate.id}_keep_1", f"{candidate.id}_keep_2",
        ]
        assert summary["findings_by_severity"] == {"Medium": 1, "Low": 160, "High": 1}
