# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Source evidence stays bounded, grounded and outside mutation authority."""

from dataclasses import asdict, replace
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from assay import ImplementationDirective, ReadOnlySourceReference, RuleContext, Slice, Tier, TierDAG
from assay.corpus.store import Corpus

from crucible.common import read_only_sources as sources
from crucible.rules.read_only_references import read_only_references
from crucible.rules.scope_covers_intent import scope_covers_intent
from crucible.workflows import plan as plan_workflow
from tests.test_workflows_plan_candidate_replacement import replacement  # noqa: F401


def _reference(path="src/evidence.py", blob=b"first\r\nsecond\nlast"):
    return ReadOnlySourceReference(
        reference_id="evidence", path=path,
        sha256="sha256:" + hashlib.sha256(blob).hexdigest(),
        start_line=2, end_line=3,
    )


def _dag(*references, writes=(), intent="Use evidence for the existing behavior"):
    return TierDAG(tiers=(Tier(tier_id="t0", depends_on=(), slices=(Slice(
        id="s0", directive=ImplementationDirective(
            slice_id="s0", intent=intent, files_in_scope=writes,
            creates_paths=(), verify_mode="tests", blast_radius={},
            read_only_references=references,
        ),
    ),)),))


def _write(tmp_path, blob=b"first\r\nsecond\nlast"):
    source = tmp_path / "src/evidence.py"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_bytes(blob)
    return source


def test_capture_binds_whole_file_preserves_lines_and_retains_exact_context(tmp_path):
    _write(tmp_path)
    dag = _dag(_reference())
    captured = sources.capture_read_only_sources(dag, workspace_root=tmp_path)
    entry = json.loads(captured)["references"][0]
    assert entry == {**asdict(_reference()), "tier_id": "t0", "slice_id": "s0", "excerpt": "second\nlast"}
    corpus = Corpus(tmp_path / "corpus")
    context = sources.source_context_provider(corpus=corpus, workspace_root=tmp_path)(dag)
    digest = hashlib.sha256(captured).hexdigest()
    assert context["read_only_sources"] == f"Captured context sha256:{digest}\n{captured.decode()}"
    assert (corpus.spec_dir / "artifacts/plan-source-context" / f"{digest}.bin").read_bytes() == captured
    assert dag.tiers[0].slices[0].directive.files_in_scope == ()


def test_source_change_after_capture_fails_final_rule(tmp_path):
    source = _write(tmp_path)
    spec = SimpleNamespace(tier_dag=_dag(_reference()))
    ctx = RuleContext(workspace_root=tmp_path)
    assert read_only_references(spec, ctx) == ()
    source.write_text("changed\nsecond\nlast")
    findings = read_only_references(spec, ctx)
    assert len(findings) == 1 and findings[0].severity == "High"
    assert "digest" in findings[0].evidence[0].excerpt


@pytest.mark.parametrize("alias", ["src", "src/evidence.py", "src/", "./src", "src//evidence.py", "src\\evidence.py", "../src"])
def test_read_evidence_never_masks_same_slice_write_authority(tmp_path, alias):
    _write(tmp_path)
    with pytest.raises(sources.SourceReferenceError):
        sources.capture_read_only_sources(_dag(_reference(), writes=(alias,)), workspace_root=tmp_path)


def test_redundant_project_prefix_scope_is_rejected(tmp_path):
    _write(tmp_path)
    with pytest.raises(sources.SourceReferenceError, match="canonical"):
        sources.capture_read_only_sources(
            _dag(_reference(), writes=(tmp_path.name + "/src/evidence.py",)), workspace_root=tmp_path,
        )


@pytest.mark.parametrize("checkout", ["logistics", "checkout-b"])
def test_literal_package_scope_and_disjoint_evidence_work_in_both_checkouts(tmp_path, checkout):
    from crucible.tools._context import ToolContext
    from crucible.tools.write import build_write_tools

    project = tmp_path / checkout
    evidence = _write(project)
    package = project / "logistics"
    package.mkdir()
    literal_file = package / "actor.py"
    literal_file.write_text("before\n")
    twin = project / "actor.py"
    twin.write_text("twin\n")
    writes = ("logistics/actor.py",)
    captured = sources.capture_read_only_sources(_dag(_reference(), writes=writes), workspace_root=project)
    assert json.loads(captured)["references"][0]["path"] == "src/evidence.py"
    ctx = ToolContext(workspace_root=project, repo_root=project, write_scope=writes)
    result = build_write_tools(ctx).dispatch("write_source", {
        "file_path": writes[0], "content": "after\n",
        "expected_sha256": hashlib.sha256(literal_file.read_bytes()).hexdigest(),
    })
    assert result.startswith("OK:")
    assert literal_file.read_text() == "after\n"
    assert twin.read_text() == "twin\n"
    assert evidence.read_bytes() == b"first\r\nsecond\nlast"

    literal_ref = replace(
        _reference(), path=writes[0], start_line=1, end_line=1,
        sha256="sha256:" + hashlib.sha256(literal_file.read_bytes()).hexdigest(),
    )
    with pytest.raises(sources.SourceReferenceError, match="overlap"):
        sources.capture_read_only_sources(
            _dag(literal_ref, writes=("logistics",)), workspace_root=project,
        )


def test_readonly_field_does_not_waive_mutation_intent_scan(tmp_path):
    _write(tmp_path)
    spec = SimpleNamespace(tier_dag=_dag(_reference(), intent="Modify src/evidence.py"))
    assert scope_covers_intent(spec, RuleContext(workspace_root=tmp_path))[0].severity == "Critical"


@pytest.mark.parametrize("kind", ["file_symlink", "directory_symlink", "submodule_symlink", "hardlink", "fifo"])
def test_aliased_and_nonregular_sources_are_rejected_without_reads(tmp_path, kind):
    source = _write(tmp_path / "real")
    project = tmp_path / "project"
    project.mkdir()
    (project / "src").mkdir()
    target = project / "src/evidence.py"
    submodule = None
    if kind == "file_symlink":
        target.symlink_to(source)
    elif kind == "directory_symlink":
        (project / "src").rmdir()
        (project / "src").symlink_to(source.parent, target_is_directory=True)
    elif kind == "submodule_symlink":
        (project / "nested").symlink_to(tmp_path / "real", target_is_directory=True)
        submodule = "nested"
    elif kind == "hardlink":
        os.link(source, target)
    else:
        os.mkfifo(target)
    with pytest.raises(sources.SourceReferenceError):
        sources.capture_read_only_sources(_dag(_reference()), workspace_root=project, submodule_path=submodule)


def test_nested_real_submodule_is_composed_once(tmp_path):
    _write(tmp_path / "nested/project")
    captured = sources.capture_read_only_sources(_dag(_reference()), workspace_root=tmp_path, submodule_path="nested/project")
    assert json.loads(captured)["references"][0]["path"] == "src/evidence.py"


@pytest.mark.parametrize("path", [".git/config", "AGENTS.md", "nested/CLAUDE.md", ".env.local", ".ssh/id_rsa"])
def test_governed_metadata_and_instruction_files_are_unavailable(tmp_path, path):
    ref = replace(_reference(), path=path)
    with pytest.raises(sources.SourceReferenceError):
        sources.capture_read_only_sources(_dag(ref), workspace_root=tmp_path)


@pytest.mark.parametrize("blob", [b"\xff\nsecond\nlast", b"\x00\nsecond\nlast"])
def test_binary_source_is_not_reviewer_context(tmp_path, blob):
    _write(tmp_path, blob)
    with pytest.raises(sources.SourceReferenceError):
        sources.capture_read_only_sources(_dag(_reference(blob=blob)), workspace_root=tmp_path)


@pytest.mark.parametrize("limit", ["MAX_FILE_BYTES", "MAX_EXCERPT_BYTES", "MAX_CONTEXT_BYTES", "MAX_REFERENCES"])
def test_byte_and_count_limits_fail_closed(tmp_path, monkeypatch, limit):
    _write(tmp_path)
    monkeypatch.setattr(sources, limit, 0)
    with pytest.raises(sources.SourceReferenceError, match="limit"):
        sources.capture_read_only_sources(_dag(_reference()), workspace_root=tmp_path)


def test_out_of_range_excerpt_is_rejected(tmp_path):
    _write(tmp_path)
    with pytest.raises(sources.SourceReferenceError, match="line range"):
        sources.capture_read_only_sources(_dag(replace(_reference(), end_line=4)), workspace_root=tmp_path)


def test_missing_workspace_fails_only_when_source_evidence_is_declared():
    assert json.loads(sources.capture_read_only_sources(_dag(), workspace_root=None))["references"] == []
    with pytest.raises(sources.SourceReferenceError, match="explicit workspace"):
        sources.capture_read_only_sources(_dag(_reference()), workspace_root=None)


def _slice(slice_id, *references, writes=()):
    return Slice(id=slice_id, directive=ImplementationDirective(
        slice_id=slice_id, intent="Use evidence for the existing behavior",
        files_in_scope=writes, creates_paths=(), verify_mode="tests", blast_radius={},
        read_only_references=references,
    ))


def _several_errors_dag():
    good = _reference()
    return TierDAG(tiers=(
        Tier(tier_id="t0", depends_on=(), slices=(
            _slice("s0", replace(good, reference_id="edited"), writes=("src/evidence.py",)),
            _slice(
                "s1",
                replace(good, reference_id="stale", sha256="sha256:" + "0" * 64),
                replace(good, reference_id="secret", path=".env.local"),
                good,
            ),
        )),
        Tier(tier_id="t1", depends_on=("t0",), slices=(
            _slice("s2", replace(good, reference_id="too-long", end_line=9)),
        )),
    ))


def test_every_declaration_error_is_located_while_capture_still_fails_closed(tmp_path):
    _write(tmp_path)
    dag = _several_errors_dag()
    with pytest.raises(sources.SourceReferenceError, match="overlaps"):
        sources.capture_read_only_sources(dag, workspace_root=tmp_path)
    findings = read_only_references(SimpleNamespace(tier_dag=dag), RuleContext(workspace_root=tmp_path))
    located = {
        finding.id: (finding.evidence[0].location, finding.evidence[0].excerpt)
        for finding in findings
    }
    assert set(located) == {
        "read_only_source_invalid__s0__edited",
        "read_only_source_invalid__s1__stale",
        "read_only_source_invalid__s1__secret",
        "read_only_source_invalid__s2__too-long",
    }
    assert located["read_only_source_invalid__s0__edited"][0] == "t0.s0.read_only_references"
    assert located["read_only_source_invalid__s1__stale"][0] == "t0.s1.read_only_references"
    assert located["read_only_source_invalid__s2__too-long"][0] == "t1.s2.read_only_references"
    assert located["read_only_source_invalid__s0__edited"][1].startswith("src/evidence.py: ")
    assert "overlaps" in located["read_only_source_invalid__s0__edited"][1]
    assert "digest" in located["read_only_source_invalid__s1__stale"][1]
    assert located["read_only_source_invalid__s1__secret"][1].startswith(".env.local: ")
    assert "line range" in located["read_only_source_invalid__s2__too-long"][1]
    assert {finding.severity for finding in findings} == {"High"}
    assert {finding.category for finding in findings} == {"read_only_source_invalid"}


def test_collecting_check_never_reads_a_declaration_that_fails_path_policy(tmp_path, monkeypatch):
    _write(tmp_path)
    (tmp_path / ".env.local").write_text("first\r\nsecond\nlast")
    opened = []
    original = os.open

    def recording(path, *args, **kwargs):
        opened.append(os.fspath(path))
        return original(path, *args, **kwargs)

    # Every file the check opens goes through os.open; record what reaches it.
    monkeypatch.setattr(sources.os, "open", recording)
    problems = sources.collect_read_only_source_errors(_several_errors_dag(), workspace_root=tmp_path)
    assert "evidence.py" in opened
    assert ".env.local" not in opened
    assert ("s1", "secret", ".env.local") in {
        (problem.slice_id, problem.reference_id, problem.path) for problem in problems
    }


def test_the_same_slice_and_reference_ids_in_two_tiers_are_both_located(tmp_path):
    _write(tmp_path)
    stale = replace(_reference(), reference_id="r", sha256="sha256:" + "0" * 64)
    dag = TierDAG(tiers=(
        Tier(tier_id="t0", depends_on=(), slices=(_slice("s", stale),)),
        Tier(tier_id="t1", depends_on=("t0",), slices=(_slice("s", stale),)),
    ))
    problems = sources.collect_read_only_source_errors(dag, workspace_root=tmp_path)
    assert [(problem.tier_id, problem.slice_id, problem.reference_id) for problem in problems] == [
        ("t0", "s", "r"), ("t1", "s", "r"),
    ]
    # The rule repeats the id; the two declarations differ by location.
    findings = read_only_references(SimpleNamespace(tier_dag=dag), RuleContext(workspace_root=tmp_path))
    assert [(finding.id, finding.evidence[0].location) for finding in findings] == [
        ("read_only_source_invalid__s__r", "t0.s.read_only_references"),
        ("read_only_source_invalid__s__r", "t1.s.read_only_references"),
    ]


@pytest.mark.parametrize("case", ["count", "conflict", "workspace"])
def test_dag_level_reference_errors_stay_single_and_unlocated(tmp_path, monkeypatch, case):
    _write(tmp_path)
    dag = _several_errors_dag()
    root = tmp_path
    if case == "count":
        monkeypatch.setattr(sources, "MAX_REFERENCES", 1)
    elif case == "conflict":
        dag = TierDAG(tiers=(Tier(tier_id="t0", depends_on=(), slices=(
            _slice("s0", _reference()),
            _slice("s1", replace(_reference(), end_line=2)),
        )),))
    else:
        root = None
    findings = read_only_references(SimpleNamespace(tier_dag=dag), RuleContext(workspace_root=root))
    single = [finding for finding in findings if finding.id == "read_only_source_invalid"]
    assert len(single) == 1
    assert single[0].evidence[0].location == "tier_dag.read_only_references"
    if case != "conflict":
        assert findings == tuple(single)


def _planner_feedback(findings):
    # The findings the correction prompt keeps after Assay merges repeats.
    from assay.primitives.plan import _active_planner_feedback

    return _active_planner_feedback(tuple(findings), ())[0]


def test_two_reference_errors_of_one_slice_stay_two_findings_for_a_correction(tmp_path):
    from assay.primitives.plan import CandidateCorrectionGrant, candidate_correction_grants

    _write(tmp_path)
    # The slice edits the file and cites it under two ids.
    dag = _dag(
        replace(_reference(), reference_id="first"),
        replace(_reference(), reference_id="second"),
        writes=("src/evidence.py",),
    )
    findings = read_only_references(SimpleNamespace(tier_dag=dag), RuleContext(workspace_root=tmp_path))
    assert [(finding.id, finding.evidence[0].location) for finding in findings] == [
        ("read_only_source_invalid__s0__first", "t0.s0.read_only_references"),
        ("read_only_source_invalid__s0__second", "t0.s0.read_only_references"),
    ]
    for finding, reference_id in zip(findings, ("first", "second"), strict=True):
        assert f"'{reference_id}'" in finding.suggested_action
        assert "'src/evidence.py'" in finding.suggested_action
    # Both reach the correction prompt; neither repeats the other.
    assert _planner_feedback(findings) == findings
    # The located form and the grant are those of one such finding.
    assert candidate_correction_grants(dag, findings) == candidate_correction_grants(
        dag, findings[:1]
    ) == (
        CandidateCorrectionGrant(
            tier_id="t0", slice_id="s0",
            fields=frozenset({"read_only_references", "intent"}), scope_paths=frozenset(),
        ),
    )


def test_two_candidate_wide_reference_errors_both_reach_a_correction(tmp_path, monkeypatch):
    _write(tmp_path)
    # One reference id names two pieces of evidence, and the record is too big.
    monkeypatch.setattr(sources, "MAX_CONTEXT_BYTES", 16)
    dag = TierDAG(tiers=(Tier(tier_id="t0", depends_on=(), slices=(
        _slice("s0", _reference()),
        _slice("s1", replace(_reference(), end_line=2)),
    )),))
    findings = read_only_references(SimpleNamespace(tier_dag=dag), RuleContext(workspace_root=tmp_path))
    assert [(finding.id, finding.evidence[0].location) for finding in findings] == [
        ("read_only_source_invalid", "tier_dag.read_only_references"),
    ] * 2
    assert findings[0].suggested_action != findings[1].suggested_action
    assert _planner_feedback(findings) == findings


def test_fixed_candidate_closed_import_preserves_reference_and_legacy_hash():
    from assay.canonical import hash_record
    from assay.primitives.plan import _serialize_tier_dag

    dag = _dag(_reference())
    payload = json.loads(_serialize_tier_dag(dag))
    payload["tiers"][0]["slices"][0]["directive"]["blast_radius"] = {"max_files": 0, "languages": []}
    parsed = plan_workflow._strict_review_candidate_dag(payload)
    assert parsed.tiers[0].slices[0].directive.read_only_references == (_reference(),)
    directive = payload["tiers"][0]["slices"][0]["directive"]
    directive["read_only_references"][0]["extra"] = True
    with pytest.raises(ValueError, match="unknown"):
        plan_workflow._strict_review_candidate_dag(payload)
    del directive["read_only_references"]
    legacy = plan_workflow._strict_review_candidate_dag(payload)
    directive["read_only_references"] = []
    assert hash_record(legacy) == hash_record(plan_workflow._strict_review_candidate_dag(payload))


@pytest.mark.parametrize("stage,expected_rc", [("stable", 0), ("before_review", 3), ("during_review", 1)])
def test_source_snapshot_is_retained_and_revalidated_before_publication(
    replacement, monkeypatch, stage, expected_rc,
):
    from assay import ExecutionCompleteness, ReviewCoverage, Verdict

    corpus, base, candidate, args = replacement
    workspace = Path(args[3])
    source = _write(workspace)
    payload = json.loads(candidate.read_text())
    payload["tiers"][0]["slices"][0]["directive"]["read_only_references"] = [asdict(_reference())]
    candidate.write_text(json.dumps(payload))
    contexts = []

    class Backend:
        name = "fixture"
        model = "fixture"

    class Pool:
        def get(self, role, **_kwargs):
            assert role in {"plan_critic", "plan_judge"}
            return Backend()

    @contextmanager
    def pool(*_args, **_kwargs):
        yield Pool()

    def review(artifact, rubric, **kwargs):
        contexts.append(kwargs["context"]["read_only_sources"])
        assert "{read_only_sources}" in rubric.user_template
        assert "never root requirements" in rubric.system_prompt
        if stage == "during_review" and kwargs["kind"] == "critic":
            source.write_text("changed\nsecond\nlast")
        return Verdict(
            rubric=rubric.name, decision="pass", findings=(),
            artifact_ref=corpus.put_artifact(artifact, kind="reviewed_artifacts"),
            artifact_commit=None, reasoning="fixture review",
            coverage=ReviewCoverage(
                complete=True, sources_reviewed=("artifact", "context:read_only_sources"),
                omissions=(), artifact_chars_total=len(artifact), artifact_chars_reviewed=len(artifact),
            ),
            backend_name="fixture", transcript_ref=None, cost_usd=0,
            execution=None, kind=kwargs["kind"], cache_creation_tokens=0, cache_read_tokens=0,
            execution_completeness=ExecutionCompleteness(
                token_usage_complete=True, cost_complete=True,
                terminal_complete=True, trace_complete=True,
            ),
        )

    monkeypatch.setattr(plan_workflow, "backend_pool", pool)
    monkeypatch.setattr(plan_workflow, "strict_review", review)
    monkeypatch.setattr(plan_workflow, "plan_contract_fingerprint", lambda *_a, **_k: "sha256:" + "a" * 64)
    monkeypatch.setattr(plan_workflow, "bind_plan_contract", lambda _corpus, staged, **_kwargs: staged)
    if stage == "before_review":
        original = plan_workflow.build_pre_review_candidate_validator

        def changing_validator(**kwargs):
            validate = original(**kwargs)

            def validate_then_change(dag):
                findings = validate(dag)
                assert not findings
                source.write_text("changed\nsecond\nlast")
                return findings

            return validate_then_change

        monkeypatch.setattr(plan_workflow, "build_pre_review_candidate_validator", changing_validator)

    assert plan_workflow.main(["--planner-count", "1", *args]) == expected_rc
    latest = corpus.latest_spec()
    assert latest.implementation_refs == base.implementation_refs
    assert corpus.get_spec(base.version) == base
    if stage == "stable":
        assert latest.tier_dag != base.tier_dag
    else:
        assert latest.tier_dag == base.tier_dag
    if stage == "before_review":
        assert contexts == []
        (run,) = (corpus.spec_dir / "runs").iterdir()
        assert json.loads((run / "summary.json").read_text())["status"] == "candidate_context_failed"
    else:
        assert len(contexts) == 2 and contexts[0] == contexts[1]
        retained = [corpus.get_record(ref, as_type=Verdict) for ref in latest.verdict_refs]
        reviewed = [verdict for verdict in retained if "plan_source_context" in verdict.artifacts]
        assert len(reviewed) == 2
        assert reviewed[0].artifacts["plan_source_context"] == reviewed[1].artifacts["plan_source_context"]
        blob = corpus.get_artifact(reviewed[0].artifacts["plan_source_context"])
        assert json.loads(blob)["references"][0]["sha256"] == _reference().sha256


def test_real_review_adapter_renders_the_same_captured_evidence_for_both_roles(tmp_path):
    from assay import Verdict
    from crucible.rubrics import load
    from tests.test_plan_review_response_retry import _Backend, _pass_response
    from tests.test_workflows_plan_candidate_import import _candidate_payload, _spec

    _write(tmp_path)
    payload = _candidate_payload()
    payload["tiers"][0]["slices"][0]["directive"]["read_only_references"] = [asdict(_reference())]
    dag = plan_workflow._strict_review_candidate_dag(payload)
    critic, judge = _Backend(_pass_response()), _Backend(_pass_response())
    corpus = Corpus(tmp_path / "corpus")
    spec = _spec()
    corpus.put_spec(spec)
    outcome = plan_workflow.run_plan(
        spec, candidate_dag=dag, critic_backend=critic, judge_backend=judge,
        corpus=corpus, critic_rubric=load("spec_clarity"), judge_rubric=load("spec_clarity"),
        cwd=str(tmp_path),
    )
    assert outcome.accepted
    for backend in (critic, judge):
        assert len(backend.invocations) == 1
        prompt = backend.invocations[0].user
        assert "context:read_only_sources" in prompt
        assert _reference().sha256 in prompt
        assert "src/evidence.py" in prompt
        assert "second" in prompt and "last" in prompt
    verdicts = [corpus.get_record(ref, as_type=Verdict) for ref in outcome.spec.verdict_refs]
    assert len(verdicts) == 2
    assert verdicts[0].artifacts["plan_source_context"] == verdicts[1].artifacts["plan_source_context"]
