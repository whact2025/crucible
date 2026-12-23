# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Which slices a tier's review-feedback retry re-implements.

A retry re-implements only the writable slices whose scope holds a path the
gating findings name. A finding that names no path, a path outside every
slice's scope, or malformed data falls back to every writable slice. A slice
left out keeps its bytes and gate evidence, so a rejected and restored repair
of the named slice leaves the union identical to the reviewed candidate and
the review-conflict authority rules on the standing disagreement.

Backends are scripted; every name is made up.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    Evidence,
    ExecutionCompleteness,
    Finding,
    Implementation,
    InvocationResult,
    LifecycleEvent,
    ProjectContext,
    Spec,
    Usage,
    Verdict,
)
from assay.corpus.store import Corpus
from assay.types.dag import ImplementationDirective, Slice, Tier, TierDAG

from crucible.common.policies import BreachPolicy, ReviewPolicy
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult


_COMPLETE_EXECUTION = ExecutionCompleteness(
    token_usage_complete=True,
    cost_complete=True,
    terminal_complete=True,
    trace_complete=True,
)
_COMPLETE_TRACE = BackendExecutionTrace(
    backend="stub",
    requested_model="stub-model",
    events=(
        BackendExecutionEvent(sequence=0, kind="terminal", name="end_turn"),
    ),
)

# Slice id -> (intent marker, files it writes, files in its scope). A slice
# writes "# unit-<name> v<n>" into its files; the intent marker never appears
# in file content, so a prompt quoting review evidence names no other slice.
_SLICES = {
    "s0": ("intent-token-alpha", ("pkg/alpha.py",), ("pkg/alpha.py",)),
    "s1": ("intent-token-beta", ("pkg/beta.py",), ("pkg/beta.py",)),
    "s2": ("intent-token-gamma", ("pkg/gamma.py",), ("pkg/gamma.py",)),
}
_SHARED_SLICES = {
    "s0": ("intent-token-alpha", ("pkg/alpha.py",), ("pkg/alpha.py",)),
    "s1": (
        "intent-token-beta",
        ("pkg/beta.py", "pkg/common.py"),
        ("pkg/beta.py", "pkg/common.py"),
    ),
    "s2": (
        "intent-token-gamma",
        ("pkg/gamma.py",),
        ("pkg/gamma.py", "pkg/common.py"),
    ),
}


def _result(message: object, cost_usd: float = 0.0) -> InvocationResult:
    return InvocationResult(
        final_message=(
            json.dumps(message) if isinstance(message, dict) else str(message)
        ),
        transcript=(),
        usage=Usage(input_tokens=1, output_tokens=1, cost_usd=cost_usd),
        stop_reason="end_turn",
        completeness=_COMPLETE_EXECUTION,
        execution_trace=_COMPLETE_TRACE,
    )


_SCOPE_SOURCES = [
    "artifact",
    "context:files_in_scope",
    "context:creates_paths",
    "context:dependency_provided_files",
]


def _scope_finding(
    finding_id: str,
    *,
    locations: tuple[str, ...],
    targets: tuple[str, ...] = (),
    excerpt: str = "# unit-beta v1",
) -> dict:
    return {
        "id": finding_id,
        "criterion_id": "incidental_changes",
        "severity": "Medium",
        "confidence": 0.99,
        "disposition": "confirmed",
        "category": "incidental_change",
        "targets": list(targets),
        "evidence": [
            {
                "source_id": "artifact",
                "kind": "diff_change",
                "location": location,
                "excerpt": excerpt,
            }
            for location in locations
        ],
        "proposal": {"action": "Remove the incidental edit.", "replacement": None},
        "attack_spec": None,
    }


class _TierBackend:
    """Implements slices by intent marker, reviews scope, rules conflicts."""

    name = "stub-selection"
    model = "stub-model"

    def __init__(
        self,
        repo: Path,
        slices: dict,
        findings: list[dict],
        *,
        authority_relation: str = "actionable",
        call_cost_usd: float = 0.0,
    ):
        self.call_cost_usd = call_cost_usd
        self.repo = repo
        self.slices = slices
        self.findings = findings
        self.authority_relation = authority_relation
        self.implement_by_slice: dict[str, int] = {sid: 0 for sid in slices}
        self.implement_order: list[str] = []
        self.diff_scope_calls = 0
        self.authority_calls = 0
        self.files_at_authority: list[dict[str, str]] = []

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        pass

    def close(self) -> None:
        pass

    def _snapshot(self) -> dict[str, str]:
        out = {}
        for _marker, writes, _scope in self.slices.values():
            for rel in writes:
                path = self.repo / rel
                out[rel] = path.read_text() if path.exists() else ""
        return out

    def _authority_ruling(self) -> dict:
        excerpt = self.findings[0]["evidence"][0]["excerpt"]
        evidence = [{
            "source_id": "artifact",
            "kind": "review_finding",
            "location": "finding:review_conflict_000",
            "excerpt": excerpt,
        }]
        if self.authority_relation == "verification_conflict":
            evidence.append({
                "source_id": "artifact",
                "kind": "gate_diagnostic",
                "location": "gate:0",
                "excerpt": "AssertionError: beta contract",
            })
        return {
            "schema_version": "assay.review.v2",
            "decision": "pass",
            "reasoning": "Bounded classification of the standing finding.",
            "coverage": {
                "complete": True,
                "sources_reviewed": ["artifact"],
                "omissions": [],
            },
            "findings": [{
                "id": "review_conflict_000",
                "criterion_id": "review_conflict_authority",
                "severity": "Low",
                "confidence": 0.99,
                "disposition": (
                    "dismissed"
                    if self.authority_relation == "verification_conflict"
                    else "addressed"
                ),
                "category": self.authority_relation,
                "targets": [],
                "evidence": evidence,
                "proposal": None,
                "attack_spec": None,
            }],
        }

    def invoke(self, invocation) -> InvocationResult:
        system = " ".join((getattr(invocation, "system", "") or "").split())
        if "independent authority adjudicator" in system:
            self.authority_calls += 1
            self.files_at_authority.append(self._snapshot())
            return _result(self._authority_ruling())
        if "adversarial reviewer of implementer diffs" in system:
            self.diff_scope_calls += 1
            if self.diff_scope_calls > 1:
                return _result({
                    "schema_version": "assay.review.v2",
                    "decision": "pass",
                    "reasoning": "No drift remains.",
                    "coverage": {
                        "complete": True,
                        "sources_reviewed": _SCOPE_SOURCES,
                        "omissions": [],
                    },
                    "findings": [],
                })
            return _result({
                "schema_version": "assay.review.v2",
                "decision": "revise",
                "reasoning": "The candidate carries incidental edits.",
                "coverage": {
                    "complete": True,
                    "sources_reviewed": _SCOPE_SOURCES,
                    "omissions": [],
                },
                "findings": self.findings,
            }, self.call_cost_usd)
        if "assay.review.v2" in system:
            raise AssertionError("unexpected reviewer role")
        user = getattr(invocation, "user", "") or ""
        # The slice's own intent leads its prompt; later text (an authority
        # block) may quote other slices.
        found = sorted(
            (user.find(marker), sid)
            for sid, (marker, _w, _s) in self.slices.items()
            if marker in user
        )
        assert found, "implementer prompt names no slice"
        sid = found[0][1]
        self.implement_by_slice[sid] += 1
        self.implement_order.append(sid)
        marker, writes, _scope = self.slices[sid]
        label = marker.replace("intent-token-", "unit-")
        version = self.implement_by_slice[sid]
        for rel in writes:
            path = self.repo / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f"# {label} v{version}\n")
        return _result("implemented", self.call_cost_usd)


def _init_repo(path: Path) -> str:
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=path, check=True)
    (path / "README.md").write_text("seed\n")
    subprocess.run(["git", "add", "README.md"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=path, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=path, check=True,
        capture_output=True, text=True,
    ).stdout.strip()


def _spec(base_commit: str, slices: dict) -> Spec:
    tier_slices = tuple(
        Slice(
            id=sid,
            directive=ImplementationDirective(
                slice_id=sid,
                intent=f"Carry the value through {marker}.",
                files_in_scope=scope,
                creates_paths=writes,
                verify_mode="tests",
                blast_radius={"max_files": len(scope)},
            ),
        )
        for sid, (marker, writes, scope) in slices.items()
    )
    return Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="tier-review-retry-selection",
            repo_url="https://example.invalid/selection.git",
            base_commit=base_commit,
            branch=None,
            submodule_path=None,
            runners={"verify": "tests.runner"},
        ),
        execution=None,
        intent="Carry a value through three units.",
        constraints=(),
        done_criteria=(),
        plan_policy=None,
        depends_on=(),
        tier_dag=TierDAG(tiers=(
            Tier(tier_id="t0", slices=tier_slices, depends_on=()),
        )),
    )


def _run(
    tmp_path: Path,
    monkeypatch,
    *,
    findings: list[dict],
    slices: dict = _SLICES,
    reject_retry_of: frozenset[str] = frozenset(),
    authority_relation: str = "actionable",
    call_cost_usd: float = 0.0,
    budget_usd: float | None = None,
    backend_cls: type | None = None,
):
    """Run one tier; the gate rejects only the first retry play of a slice."""

    repo = tmp_path / "repo"
    repo.mkdir()
    base = _init_repo(repo)
    corpus_dir = tmp_path / "corpus" / "spec1"
    corpus_dir.mkdir(parents=True)
    Corpus(corpus_dir).put_spec(_spec(base, slices))
    backend = (backend_cls or _TierBackend)(
        repo,
        slices,
        findings,
        authority_relation=authority_relation,
        call_cost_usd=call_cost_usd,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *a, routing=None, log_dir=None, cwd=None,
        config_path=None, spec_dir=None, **kw: backend,
    )
    gate_slice_ids: list[str] = []

    def gate(*args, **kwargs):  # noqa: ARG001
        slice_id = str(kwargs.get("slice_id"))
        gate_slice_ids.append(slice_id)
        if slice_id in reject_retry_of and gate_slice_ids.count(slice_id) == 2:
            outcome = BuildVerifyOutcome(
                "verify_failed",
                build=None,
                verify=RunnerResult(
                    role="verify",
                    runner="tests.runner",
                    returncode=1,
                    values={},
                    raw_output=b"AssertionError: beta contract",
                    stderr=b"",
                    duration_s=0.1,
                ),
            )
        else:
            outcome = BuildVerifyOutcome("success", build=None, verify=None)
        from crucible.workflows import _build_verify

        _build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="test_review_retry_selection_gate_stub",
            succeeded=outcome.classification.startswith("success"),
        )
        return outcome

    monkeypatch.setattr(
        "crucible.workflows.tier._build_verify.build_and_verify", gate,
    )
    from crucible.workflows import tier as tier_mod

    strict_review = tier_mod.review
    reviewed: list[tuple[str, bytes]] = []

    def recording_review(*args, **kwargs):
        artifact = args[0]
        rubric = args[1]
        reviewed.append((
            rubric.name,
            artifact if isinstance(artifact, bytes) else str(artifact).encode(),
        ))
        return strict_review(*args, **kwargs)

    monkeypatch.setattr(tier_mod, "review", recording_review)
    rc = tier_mod.run_tier(
        spec=corpus_dir,
        tier_id="t0",
        cwd=str(repo),
        budget_usd=budget_usd,
        max_concurrent_slices=1,
        skip_build_verify=False,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        breach_policy=BreachPolicy(enabled=False),
        review_policy=ReviewPolicy(rubrics=("diff_scope",), retry_budget=1),
    )
    run_dir = sorted((corpus_dir / "runs").glob("*tier*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text().splitlines()
    ]
    return SimpleRun(
        rc=rc,
        summary=summary,
        events=events,
        backend=backend,
        gate_slice_ids=gate_slice_ids,
        reviewed=reviewed,
        repo=repo,
        corpus=Corpus(corpus_dir),
        run_dir=run_dir,
    )


class SimpleRun:
    def __init__(self, **fields):
        self.__dict__.update(fields)


def _rollbacks(run: SimpleRun) -> list[dict]:
    return [
        event for event in run.events
        if event.get("review_conflict") == "exact_retry_rollback"
    ]


def _implementation_refs_by_slice(corpus: Corpus) -> dict[str, list]:
    """Every Implementation record the corpus holds, grouped by slice id."""

    by_slice: dict[str, list] = {}
    for ref in sorted(corpus.list_artifacts(kind="implementations")):
        impl = corpus.get_record(ref, as_type=Implementation)
        by_slice.setdefault(impl.slice_id, []).append(ref)
    return by_slice


def _retry_order(run: SimpleRun) -> list[str]:
    # Three initial implements, then the review-feedback retry.
    return run.backend.implement_order[3:]


# ---------------------------------------------------------------------------
# (a) a rejected repair of the one named slice reaches the authority
# ---------------------------------------------------------------------------


@pytest.mark.timeout(300)
def test_rejected_named_repair_restores_reviewed_union_and_reaches_authority(
    tmp_path,
    monkeypatch,
):
    run = _run(
        tmp_path,
        monkeypatch,
        findings=[_scope_finding("scope-1", locations=("pkg/beta.py",))],
        reject_retry_of=frozenset({"s1"}),
    )

    rollbacks = _rollbacks(run)
    assert len(rollbacks) == 1
    assert rollbacks[0]["gate_rejection_count"] == 1
    assert run.backend.authority_calls == 1
    # Only the named slice was retried, so the restored union is the one the
    # reviewer saw: every unit still holds its first version.
    assert _retry_order(run)[:1] == ["s1"]
    assert run.backend.files_at_authority == [{
        "pkg/alpha.py": "# unit-alpha v1\n",
        "pkg/beta.py": "# unit-beta v1\n",
        "pkg/gamma.py": "# unit-gamma v1\n",
    }]
    conflict = run.summary["phase_4_review_conflict_authority"]
    assert conflict["candidate_sha256"] == rollbacks[0]["candidate_sha256"]
    first_review = [art for name, art in run.reviewed if name == "diff_scope"][0]
    assert b"unit-beta v1" in first_review
    retry_events = [e for e in run.events if "review_retry" in e]
    assert retry_events[0]["review_retry_selected_slices"] == ["s1"]


# ---------------------------------------------------------------------------
# (b) an accepted repair changes only the named slice
# ---------------------------------------------------------------------------


@pytest.mark.timeout(300)
def test_accepted_named_repair_leaves_sibling_bytes_and_gate_evidence(
    tmp_path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_mod

    selections = []
    # The gate records each slice held when the retry began, by slice id.
    records_before_retry: list[dict[str, list]] = []
    real_selection = getattr(tier_mod, "_review_retry_slice_selection", None)
    if real_selection is not None:
        def recording_selection(tier, gating):
            records_before_retry.append(_implementation_refs_by_slice(
                Corpus(tmp_path / "corpus" / "spec1"),
            ))
            result = real_selection(tier, gating)
            selections.append(result)
            return result

        monkeypatch.setattr(
            tier_mod, "_review_retry_slice_selection", recording_selection,
        )
    run = _run(
        tmp_path,
        monkeypatch,
        findings=[_scope_finding("scope-1", locations=("pkg/beta.py:3",))],
    )

    assert run.rc == 0, run.summary.get("status")
    assert run.summary["status"] == "complete"
    assert _retry_order(run) == ["s1"]
    # Siblings: no new implementer call, no new gate play.
    assert run.gate_slice_ids[:3] == ["s0", "s1", "s2"]
    assert run.gate_slice_ids[3:4] == ["s1"]
    assert run.gate_slice_ids[4:].count("s0") == 0
    assert run.gate_slice_ids[4:].count("s2") == 0
    assert (run.repo / "pkg/alpha.py").read_text() == "# unit-alpha v1\n"
    assert (run.repo / "pkg/beta.py").read_text() == "# unit-beta v2\n"
    assert (run.repo / "pkg/gamma.py").read_text() == "# unit-gamma v1\n"
    # The siblings' gate records are the ones the first build wrote: the
    # corpus holds exactly one Implementation per sibling, it is the record
    # that sibling held when the retry began, and the committed spec binds
    # that same record. The named slice gained exactly one new record.
    assert len(records_before_retry) == 1
    before = records_before_retry[0]
    after = _implementation_refs_by_slice(run.corpus)
    latest_impls = {
        ref: run.corpus.get_record(ref, as_type=Implementation)
        for ref in run.corpus.latest_spec().implementation_refs
    }
    for sid in ("s0", "s2"):
        assert len(before[sid]) == 1, sid
        assert after[sid] == before[sid], sid
        bound = [
            ref for ref, impl in latest_impls.items() if impl.slice_id == sid
        ]
        assert bound == before[sid], sid
        assert run.corpus.get_record(
            bound[0], as_type=Implementation,
        ) == run.corpus.get_record(before[sid][0], as_type=Implementation)
    assert len(before["s1"]) == 1
    assert len(after["s1"]) == 2
    assert before["s1"][0] in after["s1"]
    # The fresh review ran on the new union.
    scope_inputs = [art for name, art in run.reviewed if name == "diff_scope"]
    assert len(scope_inputs) == 2
    assert b"unit-beta v1" in scope_inputs[0]
    assert b"unit-beta v2" in scope_inputs[1]
    assert b"unit-alpha v1" in scope_inputs[1]
    assert b"unit-gamma v1" in scope_inputs[1]
    assert selections == [frozenset({"s1"})]
    assert run.backend.authority_calls == 0


# ---------------------------------------------------------------------------
# (c) a shared path selects every slice holding it
# ---------------------------------------------------------------------------


@pytest.mark.timeout(300)
def test_shared_path_selects_every_slice_holding_it(tmp_path, monkeypatch):
    run = _run(
        tmp_path,
        monkeypatch,
        slices=_SHARED_SLICES,
        findings=[_scope_finding(
            "scope-1",
            locations=("pkg/common.py",),
            excerpt="# unit-beta v1",
        )],
    )

    assert run.rc == 0, run.summary.get("status")
    assert _retry_order(run) == ["s1", "s2"]
    assert (run.repo / "pkg/alpha.py").read_text() == "# unit-alpha v1\n"
    retry_events = [e for e in run.events if "review_retry" in e]
    assert retry_events[0]["review_retry_selected_slices"] == ["s1", "s2"]


# ---------------------------------------------------------------------------
# (d) path-less, unmappable and malformed findings fall back to every slice
# ---------------------------------------------------------------------------


def _assert_every_slice_retried(run: SimpleRun) -> None:
    assert _retry_order(run) == ["s0", "s1", "s2"]
    retry_events = [e for e in run.events if "review_retry" in e]
    assert retry_events
    assert all(
        "review_retry_selected_slices" not in event for event in retry_events
    )


@pytest.mark.timeout(300)
def test_pathless_finding_falls_back_to_every_slice(tmp_path, monkeypatch):
    run = _run(
        tmp_path,
        monkeypatch,
        findings=[
            _scope_finding("scope-1", locations=("pkg/beta.py",)),
            _scope_finding("scope-2", locations=("hunk 2",)),
        ],
    )
    _assert_every_slice_retried(run)


@pytest.mark.timeout(300)
def test_path_outside_every_scope_falls_back_to_every_slice(
    tmp_path,
    monkeypatch,
):
    run = _run(
        tmp_path,
        monkeypatch,
        findings=[_scope_finding(
            "scope-1",
            locations=("pkg/beta.py", "docs/elsewhere.md"),
        )],
    )
    _assert_every_slice_retried(run)


@pytest.mark.timeout(300)
def test_malformed_finding_falls_back_to_every_slice(tmp_path, monkeypatch):
    # The verdict codec refuses a malformed finding before it is persisted,
    # so the fault is injected where the mapping reads the finding; the
    # malformed fields themselves are covered by the selection unit test.
    from crucible.workflows import tier as tier_mod

    def unreadable(text):
        raise TypeError(f"unreadable finding location: {text!r}")

    monkeypatch.setattr(tier_mod._attack_deferral, "path_tokens", unreadable)
    run = _run(
        tmp_path,
        monkeypatch,
        findings=[_scope_finding("scope-1", locations=("pkg/beta.py",))],
    )
    _assert_every_slice_retried(run)


@pytest.mark.timeout(300)
def test_fallback_retry_stops_at_the_cap_between_slices(tmp_path, monkeypatch):
    # Three builds, one failing review and one retry spend the budget; the
    # second slice of an every-slice retry must not start.
    run = _run(
        tmp_path,
        monkeypatch,
        findings=[_scope_finding("scope-1", locations=("hunk 1",))],
        call_cost_usd=0.01,
        budget_usd=0.05,
    )

    assert run.rc == 1
    assert run.summary["status"] == "budget_exhausted"
    assert _retry_order(run) == ["s0"]
    assert run.backend.diff_scope_calls == 1


# ---------------------------------------------------------------------------
# (e) two findings naming different slices select exactly those two
# ---------------------------------------------------------------------------


@pytest.mark.timeout(300)
def test_two_findings_select_exactly_their_two_slices(tmp_path, monkeypatch):
    run = _run(
        tmp_path,
        monkeypatch,
        findings=[
            _scope_finding("scope-1", locations=("pkg/beta.py",)),
            _scope_finding(
                "scope-2",
                locations=("pkg/alpha.py",),
                excerpt="# unit-alpha v1",
            ),
        ],
    )

    assert run.rc == 0, run.summary.get("status")
    assert _retry_order(run) == ["s0", "s1"]
    assert (run.repo / "pkg/gamma.py").read_text() == "# unit-gamma v1\n"
    retry_events = [e for e in run.events if "review_retry" in e]
    assert retry_events[0]["review_retry_selected_slices"] == ["s0", "s1"]


# ---------------------------------------------------------------------------
# (h) a cut reply in a selected slice's retry call ends that call at the cut
# ---------------------------------------------------------------------------


class _CutRetryBackend(_TierBackend):
    """The named slice's retry call runs the real adapter and is cut once.

    Its script is a write, a reply cut at the output limit, then a closing
    reply. Without the output-limit continuation the call ends at the cut
    after two requests; with it, the call would go on to the third.
    """

    cut_slice = "s1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.continuation_seen: list[tuple[str, bool]] = []
        self.cut_requests: list[int] = []

    def invoke(self, invocation) -> InvocationResult:
        from crucible.backends import openai_compat

        from tests.test_backends_openai_compat import (
            _CutToolSet,
            _cut_reply,
            _patch_reply,
            _scripted_cut_backend,
            _stub_response,
        )

        system = getattr(invocation, "system", "") or ""
        if "assay.review.v2" in " ".join(system.split()):
            return super().invoke(invocation)
        user = getattr(invocation, "user", "") or ""
        sid = sorted(
            (user.find(marker), slice_id)
            for slice_id, (marker, _w, _s) in self.slices.items()
            if marker in user
        )[0][1]
        self.continuation_seen.append(
            (sid, openai_compat._OUTPUT_LIMIT_CONTINUATION.get()),
        )
        if sid != self.cut_slice or self.implement_by_slice[sid] == 0:
            return super().invoke(invocation)
        self.implement_by_slice[sid] += 1
        self.implement_order.append(sid)
        target = self.repo / self.slices[sid][1][0]

        class _RepoToolSet(_CutToolSet):
            def dispatch(self, name, args):
                if name == "apply_patch":
                    target.write_text("# unit-beta cut\n")
                return super().dispatch(name, args)

        adapter, _toolset, requests = _scripted_cut_backend([
            _patch_reply("w1"), _cut_reply(), _stub_response("DONE"),
        ])
        adapter.attach_toolset(_RepoToolSet())
        loop = adapter.invoke(replace(invocation, system="s", tools=None))
        self.cut_requests.append(len(requests))
        return InvocationResult(
            final_message=loop.final_message or "",
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
            stop_reason=loop.stop_reason,
            error=loop.error,
            completeness=_COMPLETE_EXECUTION,
            execution_trace=BackendExecutionTrace(
                backend=self.name,
                requested_model=self.model,
                served_model=self.model,
                events=(
                    BackendExecutionEvent(sequence=0, kind="request"),
                    BackendExecutionEvent(
                        sequence=1, kind="terminal", name=loop.stop_reason,
                    ),
                ),
            ),
        )


@pytest.mark.timeout(300)
def test_cut_reply_in_named_retry_keeps_selection_and_sibling_records(
    tmp_path,
    monkeypatch,
):
    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n", encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))
    from crucible.workflows import tier as tier_mod

    selections = []
    records_before_retry: list[dict[str, list]] = []
    real_selection = tier_mod._review_retry_slice_selection

    def recording_selection(tier, gating):
        records_before_retry.append(_implementation_refs_by_slice(
            Corpus(tmp_path / "corpus" / "spec1"),
        ))
        result = real_selection(tier, gating)
        selections.append(result)
        return result

    monkeypatch.setattr(
        tier_mod, "_review_retry_slice_selection", recording_selection,
    )
    run = _run(
        tmp_path,
        monkeypatch,
        findings=[_scope_finding("scope-1", locations=("pkg/beta.py:3",))],
        backend_cls=_CutRetryBackend,
    )

    # The selection reads the findings and the slices only: a cut reply in
    # the selected slice's call does not change it.
    assert selections == [frozenset({"s1"})]
    retry_events = [e for e in run.events if "review_retry" in e]
    assert retry_events[0]["review_retry_selected_slices"] == ["s1"]
    assert _retry_order(run) == ["s1"]
    # First calls go on after a cut; the review-feedback retry call does not,
    # so it ended at the cut after two requests.
    assert run.backend.continuation_seen == [
        ("s0", True), ("s1", True), ("s2", True), ("s1", False),
    ]
    assert run.backend.cut_requests == [2]
    # Unselected siblings: no call, no play, bytes and records as before.
    assert run.gate_slice_ids[:3] == ["s0", "s1", "s2"]
    assert run.gate_slice_ids[3:].count("s0") == 0
    assert run.gate_slice_ids[3:].count("s2") == 0
    assert (run.repo / "pkg/alpha.py").read_text() == "# unit-alpha v1\n"
    assert (run.repo / "pkg/gamma.py").read_text() == "# unit-gamma v1\n"
    assert len(records_before_retry) == 1
    before = records_before_retry[0]
    after = _implementation_refs_by_slice(run.corpus)
    for sid in ("s0", "s2"):
        assert len(before[sid]) == 1, sid
        assert after[sid] == before[sid], sid
    # The cut call's write is not kept.
    assert (run.repo / "pkg/beta.py").read_text() == "# unit-beta v1\n"


# ---------------------------------------------------------------------------
# (f) findings that select every slice: identical records and events
# ---------------------------------------------------------------------------


# Wall-clock stamps and clock-named run ids of record execution context.
_CLOCK = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
    r"(?:[.][0-9]+)?(?:Z|[+-][0-9]{2}:[0-9]{2})?"
    r"|[0-9]{8}T[0-9]{6}Z[A-Za-z0-9_]*"
)
# Content refs, and the seed commit id (each run commits its own seed).
_REF = re.compile(r"sha256:[0-9a-f]{64}|(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])")


def _canonical_refs(fingerprint: dict) -> str:
    """Number content refs and commit ids by first appearance, clocks aside.

    A record that holds the temporary root or the seed commit gets a
    different ref in each run, and so does every record that refers to it;
    equal fingerprints up to a consistent renaming mean equal records and
    events.
    """

    text = _CLOCK.sub("<clock>", json.dumps(fingerprint, sort_keys=True))
    names: dict[str, str] = {}
    return _REF.sub(
        lambda match: names.setdefault(match.group(0), f"<ref {len(names)}>"),
        text,
    )


def _records(run: SimpleRun, refs, record_type, root: Path) -> list[str]:
    return [
        json.dumps(
            dataclasses.asdict(run.corpus.get_record(ref, as_type=record_type)),
            sort_keys=True,
            default=str,
        ).replace(str(root), "<root>")
        for ref in refs
    ]


def _fingerprint(run: SimpleRun, root: Path) -> dict:
    """Every event and the summary byte for byte (the temporary root aside),
    the corpus record refs, the workspace and the reviewed inputs."""

    latest = run.corpus.latest_spec()
    return {
        "rc": run.rc,
        "events": json.dumps(run.events, sort_keys=True).replace(
            str(root), "<root>"
        ),
        "summary": json.dumps(run.summary, sort_keys=True).replace(
            str(root), "<root>"
        ),
        # Records carry the temporary root, so their refs differ between the
        # two runs; their decoded content must not.
        "implementations": _records(
            run, latest.implementation_refs, Implementation, root,
        ),
        "verdicts": _records(run, latest.verdict_refs, Verdict, root),
        "lifecycle_events": _records(
            run, latest.lifecycle_event_refs, LifecycleEvent, root,
        ),
        "implement_order": run.backend.implement_order,
        "gate_slice_ids": run.gate_slice_ids,
        "files": {
            rel: (run.repo / rel).read_text()
            for rel in ("pkg/alpha.py", "pkg/beta.py", "pkg/gamma.py")
        },
        "review_inputs": [
            (name, hashlib.sha256(art).hexdigest()) for name, art in run.reviewed
        ],
        "union": hashlib.sha256(
            (run.run_dir / "tier_union.diff").read_bytes()
        ).hexdigest(),
    }


@pytest.mark.timeout(300)
def test_findings_selecting_every_slice_match_the_every_slice_retry(
    tmp_path,
    monkeypatch,
):
    """Same scenario twice in one commit: with the selection, and with the
    selection forced to every slice (the behaviour before it existed)."""

    from crucible.workflows import tier as tier_mod

    findings = [
        _scope_finding("scope-1", locations=("pkg/beta.py",)),
        _scope_finding(
            "scope-2", locations=("pkg/alpha.py",), excerpt="# unit-alpha v1",
        ),
        _scope_finding(
            "scope-3", locations=("pkg/gamma.py",), excerpt="# unit-gamma v1",
        ),
    ]
    selected = tmp_path / "selected"
    selected.mkdir()
    with monkeypatch.context() as patch:
        real = _run(
            selected, patch, findings=findings,
            reject_retry_of=frozenset({"s1"}),
        )

    forced = tmp_path / "forced"
    forced.mkdir()
    with monkeypatch.context() as patch:
        if hasattr(tier_mod, "_review_retry_slice_selection"):
            patch.setattr(
                tier_mod,
                "_review_retry_slice_selection",
                lambda tier, gating: None,
            )
        every = _run(
            forced, patch, findings=findings,
            reject_retry_of=frozenset({"s1"}),
        )

    left = _canonical_refs(_fingerprint(real, selected))
    right = _canonical_refs(_fingerprint(every, forced))
    assert left == right
    # Today's shape: s0 is rewritten before s1's rejected repair, so the
    # union changed and no authority call is made.
    assert real.backend.implement_order[3:5] == ["s0", "s1"]
    assert real.backend.authority_calls == 0
    assert _rollbacks(real) == []
    retry_events = [e for e in real.events if "review_retry" in e]
    assert set(retry_events[0]) == {"phase", "review_retry", "union_diff_bytes"}


# ---------------------------------------------------------------------------
# (g) the scope-safety guard holds on this route
# ---------------------------------------------------------------------------


@pytest.mark.timeout(300)
def test_authority_cannot_dismiss_scope_finding_reached_by_named_retry(
    tmp_path,
    monkeypatch,
):
    run = _run(
        tmp_path,
        monkeypatch,
        findings=[_scope_finding("scope-1", locations=("pkg/beta.py",))],
        reject_retry_of=frozenset({"s1"}),
        authority_relation="verification_conflict",
    )

    assert len(_rollbacks(run)) == 1
    # The refused reply is asked again until the authority's allowance of
    # two repairs is spent; every reply makes the same dismissal.
    assert run.backend.authority_calls == 3
    assert run.rc == 3
    assert run.summary["status"] == "review_failed"
    conflict = run.summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "inconclusive"
    assert conflict["infrastructure_failure"] is False
    assert conflict["errors"]
    assert any(
        "cannot dismiss scope-safety" in item
        for item in conflict["authority_contract_errors"]
    )
    assert (run.repo / "pkg/alpha.py").read_text() == "# unit-alpha v1\n"
    assert (run.repo / "pkg/beta.py").read_text() == "# unit-beta v1\n"
    assert (run.repo / "pkg/gamma.py").read_text() == "# unit-gamma v1\n"


# ---------------------------------------------------------------------------
# The selection itself
# ---------------------------------------------------------------------------


def _tier(slices: dict) -> Tier:
    return _spec("0" * 40, slices).tier_dag.tiers[0]


def _finding(*, locations=(), targets=()) -> Finding:
    return Finding(
        id="f",
        severity="Medium",
        category="incidental_change",
        evidence=tuple(
            Evidence(kind="diff_change", location=loc, excerpt="x")
            for loc in locations
        ),
        suggested_action=None,
        source="llm",
        targets=tuple(targets),
    )


def test_selection_maps_paths_and_falls_back_closed():
    from crucible.workflows.tier import _review_retry_slice_selection as select

    tier = _tier(_SLICES)
    named = [("diff_scope", (_finding(locations=("pkg/beta.py:12",)),))]
    assert select(tier, named) == frozenset({"s1"})
    by_target = [("diff_scope", (_finding(targets=("./pkg/gamma.py",)),))]
    assert select(tier, by_target) == frozenset({"s2"})
    # Every slice named: the same as no selection.
    every = [("diff_scope", tuple(
        _finding(locations=(rel,))
        for rel in ("pkg/alpha.py", "pkg/beta.py", "pkg/gamma.py")
    ))]
    assert select(tier, every) is None
    # Fallbacks: no finding, no path, a path outside every scope, malformed
    # finding, malformed scope.
    assert select(tier, []) is None
    assert select(tier, [("diff_scope", (_finding(locations=("s1",)),))]) is None
    assert select(tier, [("diff_scope", (_finding(),))]) is None
    assert select(
        tier, [("diff_scope", (_finding(locations=("pkg/other.py",)),))],
    ) is None
    assert select(
        tier, [("diff_scope", (replace(
            _finding(locations=("pkg/beta.py",)), targets=None,
        ),))],
    ) is None
    assert select(
        tier, [("diff_scope", (replace(
            _finding(locations=("pkg/beta.py",)), targets=(7,),
        ),))],
    ) is None
    assert select(object(), named) is None


def test_selection_widens_to_slices_sharing_write_scope():
    from crucible.workflows.tier import _review_retry_slice_selection as select

    tier = _tier(_SHARED_SLICES)
    # beta.py is held by s1 only, but s1 may write common.py, which s2 holds.
    named = [("diff_scope", (_finding(locations=("pkg/beta.py",)),))]
    assert select(tier, named) == frozenset({"s1", "s2"})
    shared = [("diff_scope", (_finding(locations=("pkg/common.py",)),))]
    assert select(tier, shared) == frozenset({"s1", "s2"})
    alpha = [("diff_scope", (_finding(locations=("pkg/alpha.py",)),))]
    assert select(tier, alpha) == frozenset({"s0"})
