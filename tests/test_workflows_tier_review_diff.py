# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Gating reviews see a tier's change against its accepted predecessors.

Hermetic chained-tier runs on a real throwaway Git repository: the first tier
lands, the second runs with the scope and completeness reviews recorded.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import subprocess
from pathlib import Path

import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    Evidence,
    ExecutionCompleteness,
    Finding,
    InvocationResult,
    ProjectContext,
    ReviewCoverage,
    Spec,
    Usage,
    Verdict,
)
from assay.corpus.store import Corpus
from assay.types.dag import ImplementationDirective, Slice, Tier, TierDAG

from crucible.common.policies import BreachPolicy, ReviewPolicy
from crucible.workflows import _review_diff


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


_PLUGIN = "pkg/plugin.py"
_COMPLETE = ExecutionCompleteness(
    token_usage_complete=True,
    cost_complete=True,
    terminal_complete=True,
    trace_complete=True,
)
_TRACE = BackendExecutionTrace(
    backend="stub",
    requested_model="stub-model",
    events=(BackendExecutionEvent(sequence=0, kind="terminal"),),
)


class _ScriptedWriter:
    """Apply one scripted set of file writes per implementer call."""

    name = "stub-scripted-writer"
    model = "stub-model"

    def __init__(self, repo: Path, writes: list[dict[str, str | None]]):
        self.repo = repo
        self.writes = list(writes)
        self.invocations = 0

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        pass

    def close(self) -> None:
        pass

    def invoke(self, invocation):
        files = self.writes[min(self.invocations, len(self.writes) - 1)]
        self.invocations += 1
        for relative, text in files.items():
            path = self.repo / relative
            if text is None:
                path.unlink()
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return InvocationResult(
            final_message="DONE",
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
            stop_reason="end_turn",
            completeness=_COMPLETE,
            execution_trace=_TRACE,
        )


def _chain_repo(tmp_path: Path, base_files: dict[str, str]) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "review-diff@example.invalid")
    _git(repo, "config", "user.name", "Review Diff")
    for relative, text in base_files.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return repo, head


def _chain_spec(
    base_commit: str,
    *,
    first_scope: tuple[str, ...],
    second_scope: tuple[str, ...],
    second_creates: tuple[str, ...] = (),
) -> Spec:
    def slice_(slice_id, files, creates=()):
        return Slice(
            id=slice_id,
            directive=ImplementationDirective(
                slice_id=slice_id,
                intent=f"{slice_id}: extend the shared plugin",
                files_in_scope=files,
                creates_paths=creates,
                verify_mode="skip",
                blast_radius={"max_files": max(1, len(files) + len(creates))},
            ),
        )

    return Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="tier_review_diff_test",
            repo_url="https://example.invalid/review-diff.git",
            base_commit=base_commit,
            branch=None,
            submodule_path=None,
            runners={},
        ),
        execution=None,
        intent="extend one shared plugin over chained tiers",
        constraints=(),
        done_criteria=(),
        plan_policy=None,
        depends_on=(),
        tier_dag=TierDAG(tiers=(
            Tier(
                tier_id="t0",
                slices=(slice_("first_part", first_scope),),
                depends_on=(),
            ),
            Tier(
                tier_id="t1",
                slices=(slice_("second_part", second_scope, second_creates),),
                depends_on=("t0",),
            ),
        )),
        implementation_refs=(),
        verdict_refs=(),
        measurement_refs=(),
        lifecycle_event_refs=(),
    )


def _review_verdict(rubric, artifact: bytes, corpus, *, decision: str):
    findings: tuple[Finding, ...] = ()
    if decision == "revise":
        findings = (Finding(
            id="incidental-lines",
            severity="Medium",
            category="incidental_change",
            evidence=(Evidence(
                source_id="artifact",
                kind="diff_change",
                location=_PLUGIN,
                excerpt=_PLUGIN,
            ),),
            suggested_action="Remove the incidental lines.",
            source="llm",
            criterion_id="incidental_changes",
            confidence=0.9,
            disposition="confirmed",
        ),)
    text = artifact.decode("utf-8", errors="replace")
    return Verdict(
        rubric=rubric.name,
        decision=decision,
        findings=findings,
        artifact_ref=corpus.put_artifact(artifact, kind="reviewed_artifacts"),
        artifact_commit=None,
        reasoning="scripted review",
        coverage=ReviewCoverage(
            complete=True,
            sources_reviewed=("artifact",),
            omissions=(),
            artifact_chars_total=len(text),
            artifact_chars_reviewed=len(text),
        ),
        backend_name="stub",
        transcript_ref=corpus.put_artifact(b"[]", kind="transcripts"),
        cost_usd=0.0,
        execution=None,
    )


def _record_reviews(monkeypatch, decide=None) -> list[tuple[str, bytes, object]]:
    from crucible.workflows import tier as tier_workflow

    seen: list[tuple[str, bytes, object]] = []

    def scripted_review(artifact, rubric, *, corpus, **kwargs):
        rendered = bytes(artifact)
        seen.append((rubric.name, rendered, kwargs.get("context")))
        decision = decide(rubric.name, len(seen)) if decide else "pass"
        return _review_verdict(rubric, rendered, corpus, decision=decision)

    monkeypatch.setattr(tier_workflow, "review", scripted_review)
    return seen


def _run_chain(
    tmp_path: Path,
    monkeypatch,
    *,
    base_files: dict[str, str],
    first_writes: dict[str, str | None],
    second_writes: list[dict[str, str | None]],
    first_scope: tuple[str, ...] = (_PLUGIN,),
    second_scope: tuple[str, ...] = (_PLUGIN,),
    second_creates: tuple[str, ...] = (),
    switch: bool = True,
    persistent: bool = True,
    rubrics: tuple[str, ...] = (
        "diff_scope",
        "tier_completeness",
        "api_contract_fidelity",
    ),
    retry_budget: int = 0,
    gate=None,
    decide=None,
):
    """Land t0, then run t1 with the gating reviews recorded."""

    from crucible.workflows import tier as tier_workflow

    repo, base = _chain_repo(tmp_path, base_files)
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    Corpus(corpus_dir).put_spec(_chain_spec(
        base,
        first_scope=first_scope,
        second_scope=second_scope,
        second_creates=second_creates,
    ))
    first = _ScriptedWriter(repo, [first_writes])
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: first,
    )
    assert tier_workflow.run_tier(
        spec=corpus_dir,
        tier_id="t0",
        cwd=str(repo),
        max_turns=24,
        skip_build_verify=True,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        skip_review=True,
        breach_policy=BreachPolicy(enabled=False),
    ) == 0

    second = _ScriptedWriter(repo, second_writes)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: second,
    )
    reviews = _record_reviews(monkeypatch, decide)
    if gate is not None:
        monkeypatch.setattr(tier_workflow._build_verify, "build_and_verify", gate)
    rc = tier_workflow.run_tier(
        spec=corpus_dir,
        tier_id="t1",
        cwd=str(repo),
        max_turns=24,
        persistent_workspace=persistent,
        skip_build_verify=gate is None,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        skip_review=False,
        breach_policy=BreachPolicy(enabled=False),
        review_policy=ReviewPolicy(
            rubrics=rubrics,
            advisory_rubrics=tuple(
                name for name in rubrics if name == "api_contract_fidelity"
            ),
            retry_budget=retry_budget,
            # Off is the default: the switch-off runs use exactly the
            # policy every other product builds today.
            **({"predecessor_relative_review": True} if switch else {}),
        ),
    )
    runs = [
        run_dir
        for run_dir in sorted((corpus_dir / "runs").iterdir())
        if (run_dir / "summary.json").exists()
        and json.loads((run_dir / "summary.json").read_text()).get("tier_id")
        == "t1"
    ]
    run_dir = runs[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text().splitlines()
        if line.strip()
    ] if (run_dir / "events.jsonl").exists() else []
    return rc, summary, events, reviews, run_dir, second, repo


def _artifact(reviews, rubric: str, index: int = 0) -> bytes:
    return [artifact for name, artifact, _ctx in reviews if name == rubric][index]


def _own_and_background(artifact: bytes) -> tuple[str, str]:
    text = artifact.decode("utf-8")
    own, background = text.split(
        "## BACKGROUND: CUMULATIVE CHANGE VERSUS THE PROJECT BASE", 1,
    )
    return own, background


_NEW_SUMMARY_KEYS = {
    "review_diff_base",
    "phase_4_review_inputs",
    "phase_4_review_retry_gates",
}


def test_accepted_predecessor_lines_are_not_this_tiers_additions(
    tmp_path,
    monkeypatch,
):
    rc, summary, events, reviews, run_dir, _writer, _repo = _run_chain(
        tmp_path,
        monkeypatch,
        base_files={"README.md": "seed\n", _PLUGIN: "base = 0\n"},
        first_writes={_PLUGIN: "base = 0\naccepted_a0 = 1\n"},
        second_writes=[{_PLUGIN: "base = 0\naccepted_a0 = 1\nnew_b1 = 2\n"}],
    )

    assert rc == 0, summary
    union = (run_dir / "tier_union.diff").read_bytes()
    own, background = _own_and_background(_artifact(reviews, "diff_scope"))
    assert "+new_b1 = 2" in own
    # Accepted content is at most unchanged context in the tier's section.
    assert "+accepted_a0 = 1" not in own
    assert " accepted_a0 = 1" in own
    assert "+accepted_a0 = 1" in background
    assert "+new_b1 = 2" in background

    completeness = _artifact(reviews, "tier_completeness").decode("utf-8")
    section = completeness.index("## THIS TIER'S CHANGE")
    union_heading = completeness.index("## UNION DIFF")
    assert section < union_heading
    assert "+accepted_a0 = 1" not in completeness[section:union_heading]
    union_digest = "sha256:" + hashlib.sha256(union).hexdigest()
    assert f"candidate_diff_sha256: {union_digest}" in completeness

    # api_contract_fidelity keeps the base-relative union diff.
    assert _artifact(reviews, "api_contract_fidelity") == union

    base_record = summary["review_diff_base"]
    assert base_record["status"] == "proven"
    assert base_record["workspace_mode"] == "persistent"
    assert base_record["overlap_paths"] == [_PLUGIN]
    assert base_record["dependency_tier_ids"] == ["t0"]
    (record,) = summary["phase_4_review_inputs"]
    assert record["candidate"] == "review"
    assert record["review_diff_reproduces_candidate"] is True
    # Candidate identity stays the base-relative capture.
    assert record["candidate_diff_sha256"] == hashlib.sha256(union).hexdigest()
    assert record["rubrics"] == {
        "diff_scope": {
            "artifact_chars": len(_artifact(reviews, "diff_scope").decode()),
            "view": "predecessor_relative",
        },
        "tier_completeness": {
            "artifact_chars": len(completeness),
            "view": "predecessor_relative",
        },
    }
    rows = {row["rubric"]: row for row in summary["phase_4_reviews"]}
    assert rows["diff_scope"]["review_diff_sha256"] == record["review_diff_sha256"]
    assert "review_diff_sha256" not in rows["api_contract_fidelity"]
    assert (run_dir / "tier_review.diff").read_bytes() != union
    assert any("review_input" in event for event in events)


def test_deleting_accepted_lines_is_shown_as_this_tiers_removal(
    tmp_path,
    monkeypatch,
):
    rc, summary, _events, reviews, _run_dir, _writer, _repo = _run_chain(
        tmp_path,
        monkeypatch,
        base_files={"README.md": "seed\n", _PLUGIN: "base = 0\n"},
        first_writes={_PLUGIN: "base = 0\ndef test_a0():\n    pass\n"},
        second_writes=[{_PLUGIN: "base = 0\nnew_b1 = 2\n"}],
    )

    assert rc == 0, summary
    own, background = _own_and_background(_artifact(reviews, "diff_scope"))
    assert "-def test_a0():" in own
    assert "+new_b1 = 2" in own
    # The base-relative view alone never shows the deleted accepted test.
    assert "test_a0" not in background


@pytest.mark.parametrize("persistent", [True, False])
def test_switch_off_keeps_todays_review_input_and_records(
    tmp_path,
    monkeypatch,
    persistent,
):
    from crucible.workflows import tier as tier_workflow

    def unexpected(*_args, **_kwargs):
        raise AssertionError("the predecessor view must not be computed")

    monkeypatch.setattr(_review_diff, "compute_review_diff", unexpected)
    if not persistent:
        # A fresh worktree runs no admission proof unless the switch is on.
        monkeypatch.setattr(
            tier_workflow._workspace_evidence,
            "reconstruct_plan_workspace_evidence",
            unexpected,
        )
    rc, summary, events, reviews, run_dir, _writer, _repo = _run_chain(
        tmp_path,
        monkeypatch,
        base_files={"README.md": "seed\n", _PLUGIN: "base = 0\n"},
        first_writes={_PLUGIN: "base = 0\naccepted_a0 = 1\n"},
        second_writes=[{_PLUGIN: "base = 0\naccepted_a0 = 1\nnew_b1 = 2\n"}],
        switch=False,
        persistent=persistent,
    )

    assert rc == 0, summary
    union = (run_dir / "tier_union.diff").read_bytes()
    spec = Corpus(tmp_path / "corpus").latest_spec()
    tier = next(item for item in spec.tier_dag.tiers if item.tier_id == "t1")
    # Exactly today's inputs: the union diff and today's completeness render.
    assert _artifact(reviews, "diff_scope") == union
    assert _artifact(reviews, "api_contract_fidelity") == union
    assert _artifact(reviews, "tier_completeness") == (
        tier_workflow._render_tier_completeness_artifact(
            tier,
            union,
            verification_evidence=tuple(summary["phase_1_slices"]),
        )
    )
    assert b"crucible.review-diff-base" not in b"".join(
        artifact for _name, artifact, _ctx in reviews
    )
    assert not _NEW_SUMMARY_KEYS & set(summary)
    for row in summary["phase_4_reviews"]:
        assert set(row) == {
            "rubric",
            "passed",
            "infrastructure_failure",
            "finding_count",
            "cost_usd",
            "review_attempt",
        }
    assert not any("review_input" in event for event in events)
    assert not (run_dir / "tier_review.diff").exists()


def test_switch_on_without_overlap_keeps_todays_review_input(
    tmp_path,
    monkeypatch,
):
    rc, summary, events, reviews, run_dir, _writer, _repo = _run_chain(
        tmp_path,
        monkeypatch,
        base_files={"README.md": "seed\n", _PLUGIN: "base = 0\n"},
        first_writes={_PLUGIN: "base = 0\naccepted_a0 = 1\n"},
        second_writes=[{"pkg/own.py": "own = True\n"}],
        second_scope=(),
        second_creates=("pkg/own.py",),
    )

    assert rc == 0, summary
    union = (run_dir / "tier_union.diff").read_bytes()
    assert _artifact(reviews, "diff_scope") == union
    assert not _NEW_SUMMARY_KEYS & set(summary)
    assert not any("review_input" in event for event in events)


def test_overlap_is_found_for_paths_the_header_parser_misreads(
    tmp_path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow

    spaced = "dir with space/mod.py"
    tricky = "odd b/mod.py"
    scope = (spaced, tricky)
    rc, summary, _events, reviews, _run_dir, _writer, _repo = _run_chain(
        tmp_path,
        monkeypatch,
        base_files={"README.md": "seed\n", spaced: "s = 0\n", tricky: "t = 0\n"},
        first_writes={spaced: "s = 0\ns1 = 1\n", tricky: "t = 0\nt1 = 1\n"},
        second_writes=[{spaced: "s = 0\ns1 = 1\ns2 = 2\n", tricky: "t = 0\nt1 = 1\n"}],
        first_scope=scope,
        second_scope=scope,
    )

    assert rc == 0, summary
    # The header parser that feeds the dependency context misses or garbles
    # these paths; the trigger reads the admission proof instead.
    dependency_diff = (
        f"diff --git \"a/{spaced}\" \"b/{spaced}\"\n"
        f"diff --git a/{tricky} b/{tricky}\n"
    ).encode()
    assert spaced not in tier_workflow._diff_file_paths(dependency_diff)
    assert tricky not in tier_workflow._diff_file_paths(dependency_diff)
    assert summary["review_diff_base"]["overlap_paths"] == sorted(scope)
    own, _background = _own_and_background(_artifact(reviews, "diff_scope"))
    assert "+s2 = 2" in own
    assert "+s1 = 1" not in own


def test_review_that_would_need_chunking_falls_back_to_todays_input(
    tmp_path,
    monkeypatch,
):
    bulk = "".join(f"accepted_{index:06d} = {index}\n" for index in range(6000))
    rc, summary, _events, reviews, run_dir, _writer, _repo = _run_chain(
        tmp_path,
        monkeypatch,
        base_files={"README.md": "seed\n", _PLUGIN: "base = 0\n"},
        first_writes={_PLUGIN: "base = 0\n" + bulk},
        second_writes=[{_PLUGIN: "base = 0\n" + bulk + "new_b1 = 2\n"}],
        rubrics=("diff_scope",),
    )

    assert rc == 0, summary
    union = (run_dir / "tier_union.diff").read_bytes()
    two_sections = len(union) * 2
    assert two_sections > 140_000
    assert _artifact(reviews, "diff_scope") == union
    (record,) = summary["phase_4_review_inputs"]
    assert record["rubrics"]["diff_scope"]["view"] == "base_relative_fallback"
    assert record["rubrics"]["diff_scope"]["artifact_chars"] == len(union)
    (row,) = summary["phase_4_reviews"]
    assert "review_diff_sha256" not in row
    assert "phase_4_review_conflict_authority" not in summary


def test_view_that_cannot_be_computed_fails_review_without_a_reviewer(
    tmp_path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow

    def head_moved(**_kwargs):
        raise _review_diff.ReviewDiffError(
            "checkout HEAD is not the proven project base"
        )

    monkeypatch.setattr(
        tier_workflow._review_diff,
        "compute_review_diff",
        head_moved,
    )
    rc, summary, _events, reviews, _run_dir, _writer, _repo = _run_chain(
        tmp_path,
        monkeypatch,
        base_files={"README.md": "seed\n", _PLUGIN: "base = 0\n"},
        first_writes={_PLUGIN: "base = 0\naccepted_a0 = 1\n"},
        second_writes=[{_PLUGIN: "base = 0\naccepted_a0 = 1\nnew_b1 = 2\n"}],
    )

    assert rc != 0
    assert summary["status"] == "review_failed"
    assert summary["error_kind"] == "review_diff_unavailable"
    assert reviews == []


def test_unprovable_predecessor_state_fails_before_paid_work(
    tmp_path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow

    real = tier_workflow._workspace_evidence.reconstruct_plan_workspace_evidence

    def unprovable(**kwargs):
        evidence = real(**kwargs)
        return dataclasses.replace(
            evidence,
            predecessor_errors=(f"{_PLUGIN}: accepted predecessor postimage unavailable",),
        )

    monkeypatch.setattr(
        tier_workflow._workspace_evidence,
        "reconstruct_plan_workspace_evidence",
        unprovable,
    )
    rc, summary, _events, reviews, _run_dir, writer, _repo = _run_chain(
        tmp_path,
        monkeypatch,
        base_files={"README.md": "seed\n", _PLUGIN: "base = 0\n"},
        first_writes={_PLUGIN: "base = 0\naccepted_a0 = 1\n"},
        second_writes=[{_PLUGIN: "base = 0\naccepted_a0 = 1\nnew_b1 = 2\n"}],
    )

    assert rc == 2
    assert summary["status"] == "setup_error"
    assert summary["error_kind"] == "review_predecessor_state_unproven"
    assert summary["review_diff_base"]["status"] == "unproven"
    assert writer.invocations == 0
    assert reviews == []


def _retry_gate_rejects(calls: list[dict]):
    from crucible.workflows import _build_verify
    from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult

    def gate(*_args, **kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            outcome = BuildVerifyOutcome(
                "verify_failed",
                build=None,
                verify=RunnerResult(
                    role="verify",
                    runner="tests.runner",
                    returncode=1,
                    values={},
                    raw_output=b"accepted test test_a0 no longer exists",
                    stderr=b"",
                    duration_s=0.1,
                ),
            )
        else:
            outcome = BuildVerifyOutcome("success", build=None, verify=None)
        _build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="test_review_diff_gate_stub",
            succeeded=outcome.classification.startswith("success"),
        )
        return outcome

    return gate


def _conflict_chain(tmp_path, monkeypatch, *, switch: bool = True):
    calls: list[dict] = []
    return _run_chain(
        tmp_path,
        monkeypatch,
        switch=switch,
        base_files={"README.md": "seed\n", _PLUGIN: "base = 0\n"},
        first_writes={_PLUGIN: "base = 0\ndef test_a0():\n    pass\n"},
        second_writes=[
            {_PLUGIN: "base = 0\ndef test_a0():\n    pass\nnew_b1 = 2\n"},
            {_PLUGIN: "base = 0\nnew_b1 = 2\n"},
        ],
        rubrics=("diff_scope",),
        retry_budget=1,
        gate=_retry_gate_rejects(calls),
        decide=lambda name, index: "revise" if index == 1 else "pass",
    )


@pytest.mark.timeout(300)
def test_conflict_authority_packet_carries_the_reviewed_view(
    tmp_path,
    monkeypatch,
):
    _rc, summary, _events, reviews, _run_dir, _writer, _repo = (
        _conflict_chain(tmp_path, monkeypatch)
    )

    (record,) = summary["phase_4_review_inputs"]
    authority = summary["phase_4_review_conflict_authority"]
    assert authority["review_diff_sha256"] == record["review_diff_sha256"]
    packet_artifact = _artifact(reviews, "review_conflict_authority")
    packet = json.loads(packet_artifact)["packet"]
    view = packet["candidate"]["review_diff"]
    assert view["sha256"] == record["review_diff_sha256"]
    assert view["predecessor_state_sha256"] == record["predecessor_state_sha256"]
    assert view["cite_as"] == "candidate.review_diff"
    assert "+new_b1 = 2" in view["diff"]
    assert "+def test_a0" not in view["diff"]
    # The base-relative candidate stays the packet's identity.
    assert packet["candidate"]["sha256"] == authority["candidate_sha256"]


def _reviewed_candidate_sha256(artifact: bytes) -> str:
    """Return the base-relative digest of the bytes a scope review judged."""

    text = artifact.decode("utf-8")
    if "## BACKGROUND: CUMULATIVE CHANGE VERSUS THE PROJECT BASE" not in text:
        return hashlib.sha256(artifact).hexdigest()
    _own, background = _own_and_background(artifact)
    (line,) = [
        item for item in background.splitlines()
        if item.startswith("candidate_diff_sha256: sha256:")
    ]
    return line.removeprefix("candidate_diff_sha256: sha256:")


@pytest.mark.timeout(300)
def test_conflict_candidate_identity_is_the_base_relative_capture(
    tmp_path,
    monkeypatch,
):
    """The view changes what reviewers read, never which bytes are judged.

    The rejected candidate, the retry preimage and the authority's
    candidate digest are the base-relative capture of the restored
    workspace, and equal to the same run with the switch off.
    """

    from crucible.workflows import tier as tier_workflow

    real_build = tier_workflow._build_review_conflict_authority_artifact
    current_repo: list[Path] = []
    live_at_authority: list[bytes] = []

    def recording_build(**kwargs):
        live_at_authority.append(tier_workflow._capture_current_tier_diff(
            str(current_repo[-1]),
            kwargs["tier"],
        ))
        return real_build(**kwargs)

    monkeypatch.setattr(
        tier_workflow,
        "_build_review_conflict_authority_artifact",
        recording_build,
    )
    identities = {}
    for switch in (True, False):
        root = tmp_path / ("on" if switch else "off")
        root.mkdir()
        current_repo.append(root / "repo")
        _rc, summary, events, reviews, _run_dir, _writer, _repo = (
            _conflict_chain(root, monkeypatch, switch=switch)
        )
        (conflict_event,) = [
            event for event in events
            if event.get("review_conflict") == "exact_retry_rollback"
        ]
        authority = summary["phase_4_review_conflict_authority"]
        restored = hashlib.sha256(live_at_authority[-1]).hexdigest()
        rejected = _reviewed_candidate_sha256(_artifact(reviews, "diff_scope"))
        assert authority["candidate_sha256"] == restored
        assert conflict_event["candidate_sha256"] == restored
        assert rejected == restored
        if switch:
            (record,) = summary["phase_4_review_inputs"]
            assert record["candidate_diff_sha256"] == restored
            packet = json.loads(
                _artifact(reviews, "review_conflict_authority")
            )["packet"]
            assert packet["candidate"]["sha256"] == restored
            assert "review_diff" in packet["candidate"]
        else:
            assert not _NEW_SUMMARY_KEYS & set(summary)
        identities[switch] = (
            authority["candidate_sha256"],
            conflict_event["candidate_sha256"],
            rejected,
            live_at_authority[-1],
        )
    assert identities[True] == identities[False]


@pytest.mark.timeout(300)
def test_conflict_authority_refuses_a_view_that_differs_from_the_reviewed_one(
    tmp_path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow

    real = tier_workflow._review_diff.compute_review_diff
    computed = 0

    def drifting(**kwargs):
        nonlocal computed
        computed += 1
        view = real(**kwargs)
        if computed == 1:
            return view
        return dataclasses.replace(view, review_diff_sha256="0" * 64)

    monkeypatch.setattr(tier_workflow._review_diff, "compute_review_diff", drifting)
    _rc, summary, _events, reviews, _run_dir, _writer, _repo = (
        _conflict_chain(tmp_path, monkeypatch)
    )

    authority = summary["phase_4_review_conflict_authority"]
    assert "review_diff_sha256" not in authority
    assert summary["status"] == "review_failed"
    # A deterministic input error starts no paid authority call.
    assert not [name for name, *_ in reviews if name == "review_conflict_authority"]


def test_fresh_worktree_view_rests_on_the_same_admission_proof(
    tmp_path,
    monkeypatch,
):
    rc, summary, _events, reviews, _run_dir, _writer, _repo = _run_chain(
        tmp_path,
        monkeypatch,
        base_files={"README.md": "seed\n", _PLUGIN: "base = 0\n"},
        first_writes={_PLUGIN: "base = 0\naccepted_a0 = 1\n"},
        second_writes=[{_PLUGIN: "base = 0\naccepted_a0 = 1\nnew_b1 = 2\n"}],
        persistent=False,
    )

    assert rc == 0, summary
    assert summary["review_diff_base"]["status"] == "proven"
    assert summary["review_diff_base"]["workspace_mode"] == "fresh"
    own, _background = _own_and_background(_artifact(reviews, "diff_scope"))
    assert "+new_b1 = 2" in own
    assert "+accepted_a0 = 1" not in own


def test_fresh_worktree_unproven_state_fails_before_paid_work(
    tmp_path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow

    real = tier_workflow.run_tier

    def run_with_unrecorded_create(*args, **kwargs):
        if kwargs.get("tier_id") == "t1":
            # An unrecorded file at the tier's own create path: the composed
            # worktree is not the accepted dependency state.
            repo = Path(kwargs["cwd"])
            (repo / "pkg" / "own.py").write_text(
                "unrecorded = True\n",
                encoding="utf-8",
            )
        return real(*args, **kwargs)

    monkeypatch.setattr(tier_workflow, "run_tier", run_with_unrecorded_create)
    rc, summary, _events, reviews, _run_dir, writer, _repo = _run_chain(
        tmp_path,
        monkeypatch,
        base_files={"README.md": "seed\n", _PLUGIN: "base = 0\n"},
        first_writes={_PLUGIN: "base = 0\naccepted_a0 = 1\n"},
        second_writes=[{
            _PLUGIN: "base = 0\naccepted_a0 = 1\nnew_b1 = 2\n",
            "pkg/own.py": "own = True\n",
        }],
        second_creates=("pkg/own.py",),
        persistent=False,
    )

    assert rc == 2, summary
    assert summary["status"] == "setup_error"
    assert summary["error_kind"] == "review_predecessor_state_unproven"
    assert summary["review_diff_base"]["status"] == "unproven"
    assert summary["review_diff_base"]["workspace_mode"] == "fresh"
    assert writer.invocations == 0
    assert reviews == []


def _inject_predecessor_state(monkeypatch, postimages: dict[str, str]) -> None:
    """Give a single-tier run a proven predecessor state on its surface.

    The admission proof that normally supplies this state is covered by the
    chained runs above; these runs reach the reconciliation and fallback
    review sites, which only single-tier fixtures drive.
    """

    from crucible.workflows import tier as tier_workflow

    def setup(**kwargs):
        cwd = Path(kwargs["cwd"])
        tier = kwargs["tier"]
        base = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd, check=True, capture_output=True, text=True,
        ).stdout.strip()
        entries = []
        for path, text in sorted(postimages.items()):
            content = text.encode("utf-8")
            object_id = subprocess.run(
                ["git", "hash-object", "--stdin"],
                cwd=cwd, input=content, check=True, capture_output=True,
            ).stdout.decode().strip()
            entries.append((path, "100644", object_id, content))
        state = _review_diff.ReviewPredecessorState(
            tier_id=tier.tier_id,
            project_base=base,
            scope=tier_workflow._tier_capture_scope(tier),
            dependency_tier_ids=("accepted_dependency",),
            binding_hashes=(("accepted_dependency", "dep_slice", "h0"),),
            postimages=tuple(entries),
            overlap_paths=tuple(path for path, *_ in entries),
            state_sha256="sha256:" + "1" * 64,
        )
        return state, {
            "schema_version": _review_diff.REVIEW_DIFF_BASE_SCHEMA,
            "status": "proven",
            "workspace_mode": kwargs["workspace_mode"],
            "overlap_paths": list(state.overlap_paths),
            "dependency_tier_ids": list(state.dependency_tier_ids),
            "binding_hashes": [list(item) for item in state.binding_hashes],
            "project_base": base,
            "predecessor_state_sha256": state.state_sha256,
            "errors": [],
        }

    monkeypatch.setattr(tier_workflow, "_review_predecessor_setup", setup)


def _recording_strict_review(monkeypatch) -> list[tuple[str, bytes]]:
    from crucible.workflows import tier as tier_workflow

    strict_review = tier_workflow.review
    seen: list[tuple[str, bytes]] = []

    def recording(*args, **kwargs):
        seen.append((args[1].name, bytes(args[0])))
        return strict_review(*args, **kwargs)

    monkeypatch.setattr(tier_workflow, "review", recording)
    return seen


def _assert_view_reviewed(summary, seen, *, label: str, rubrics) -> dict:
    records = [
        record for record in summary["phase_4_review_inputs"]
        if record["candidate"] == label
    ]
    assert len(records) == 1, summary["phase_4_review_inputs"]
    (record,) = records
    assert record["review_diff_reproduces_candidate"] is True
    assert set(record["rubrics"]) == set(rubrics)
    for item in record["rubrics"].values():
        assert item["view"] == "predecessor_relative"
    rows = [
        row for row in summary["phase_4_reviews"]
        if row.get("candidate") == label and row["rubric"] in rubrics
    ]
    assert sorted(row["rubric"] for row in rows) == sorted(rubrics)
    for row in rows:
        assert row["review_diff_sha256"] == record["review_diff_sha256"]
    for name in rubrics:
        text = [item for rubric, item in seen if rubric == name][-1].decode(
            "utf-8"
        )
        assert "## THIS TIER'S CHANGE" in text
        assert (
            f"review_diff_sha256: sha256:{record['review_diff_sha256']}"
            in text
        )
        assert (
            f"candidate_diff_sha256: sha256:{record['candidate_diff_sha256']}"
            in text
        )
    return record


@pytest.mark.timeout(300)
def test_reconciliation_rereview_sees_the_predecessor_relative_view(
    tmp_path,
    monkeypatch,
):
    from tests.test_workflows_tier_review_retry import (
        _run_public_export_conflict,
    )

    _inject_predecessor_state(
        monkeypatch, {"file_0.py": "# accepted predecessor\n"},
    )
    seen = _recording_strict_review(monkeypatch)
    rc, summary, _backend, _gate_calls, _repo, _corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            predecessor_relative_review=True,
        )
    )

    assert rc == 0, summary
    assert summary["phase_4_review_conflict_authority"]["status"] == "landed"
    labels = [item["candidate"] for item in summary["phase_4_review_inputs"]]
    assert labels[0] == "review"
    assert labels[-1] == "review_conflict_reconciliation"
    _assert_view_reviewed(
        summary,
        seen,
        label="review_conflict_reconciliation",
        rubrics=("diff_scope", "tier_completeness"),
    )
    # The reconciled bytes are reviewed against the accepted predecessor:
    # its line is this tier's removal, not background.
    reconciled = [item for rubric, item in seen if rubric == "diff_scope"][-1]
    own, _background = _own_and_background(reconciled)
    assert "-# accepted predecessor" in own


@pytest.mark.timeout(300)
def test_pre_breach_fallback_review_sees_the_predecessor_relative_view(
    tmp_path,
    monkeypatch,
):
    from tests.test_workflows_tier_final_binding import (
        _FallbackReviewBackend,
        _install_accepted_breach,
        _install_successful_final_gate,
        _run_tier,
        _setup,
    )

    repo, corpus, tier, _slice = _setup(tmp_path)
    backend = _FallbackReviewBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _inject_predecessor_state(
        monkeypatch, {"a.py": "value = 'accepted predecessor'\n"},
    )
    seen = _recording_strict_review(monkeypatch)
    _install_accepted_breach(monkeypatch, repo, corpus)
    _install_successful_final_gate(monkeypatch)

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
            predecessor_relative_review=True,
        ),
    ) == 0

    run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((run / "summary.json").read_text())
    fallback = summary["phase_4_pre_breach_fallback"]
    assert fallback["status"] == "landed"
    record = _assert_view_reviewed(
        summary,
        seen,
        label="pre_breach_fallback",
        rubrics=("tier_completeness",),
    )
    # The fallback candidate is the exact recorded pre-breach capture.
    assert record["candidate_diff_sha256"] == fallback["restored_sha256"]
    completeness = [
        item for rubric, item in seen if rubric == "tier_completeness"
    ][-1].decode("utf-8")
    own = completeness[
        completeness.index("## THIS TIER'S CHANGE"):
        completeness.index("## UNION DIFF")
    ]
    assert "-value = 'accepted predecessor'" in own
    assert "+value = 'initial implementation'" in own
