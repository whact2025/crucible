# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Final plan bindings after an accepted mutating breach."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import stat
import subprocess
from pathlib import Path

import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    ContentHash,
    Evidence,
    ExecutionCompleteness,
    Finding,
    Implementation,
    InvocationResult,
    LifecycleEvent,
    ProjectContext,
    ReviewCoverage,
    Spec,
    Usage,
    UsagePricingEvidence,
    Verdict,
)
from assay.corpus.runs import RunResult
from assay.corpus.store import Corpus
from assay.primitives.implement import capture_workspace_delta
from assay.types.dag import ImplementationDirective, Slice, Tier, TierDAG

from crucible.common.policies import BreachPolicy, ReviewPolicy
from crucible.tools._context import ToolContext
from crucible.tools.profiles import build_autonomous_implementer_profile
from crucible.workflows import _partition
from crucible.workflows._run import exec_ctx_now, open_run_with_capture
from crucible.workflows.tier import (
    _DEFAULT_TIER_RESPONSE_RETRY_BUDGET,
    _single_tier_execution_binding,
    _tier_tool_authority_digests,
)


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
        BackendExecutionEvent(
            sequence=0,
            kind="terminal",
            name="end_turn",
        ),
    ),
)


_DEEPSWE_DEV_VERIFY_RUNNER = (
    "crucible.products.deepswe.runners.deepswe_dev_verify"
)
_SWEBENCH_DEV_VERIFY_RUNNER = (
    "crucible.products.swebench.runners.swebench_pytest"
)


def _contract_aware_build_verify_stub(callback):
    """Give deterministic gate fakes their exact synchronous boundary."""

    def settled(*args, **kwargs):
        outcome = callback(*args, **kwargs)
        from crucible.workflows import _build_verify

        _build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="test_final_binding_gate_stub",
            succeeded=outcome.classification.startswith("success"),
        )
        return outcome

    return settled


def _settle_fake_breach_writer_epoch(argv) -> None:
    """Give the synchronous accepted-Breach fake its parent-family proof."""

    from crucible.workflows import _build_verify, _mutation_journal

    parent_id = argv[
        argv.index("--parent-mutation-transaction-id") + 1
    ]
    parent = _mutation_journal._require_live_parent_transaction(  # noqa: SLF001
        parent_id
    )
    _build_verify._settle_no_process_writer_epoch(
        _mutation_journal.live_writer_epoch_family(parent),
        phase="test_final_binding_breach_child",
        succeeded=True,
    )


def test_aggregate_gate_preserves_only_unambiguous_canonical_slice_routing():
    first = Slice(
        id="python_slice",
        directive=ImplementationDirective(
            slice_id="python_slice",
            intent="qualify Python dispatch",
            files_in_scope=("release.py",),
            creates_paths=(),
            verify_mode="build_only",
            blast_radius={"max_files": 1, "languages": ["python"]},
        ),
    )
    single = Tier(tier_id="t4", slices=(first,), depends_on=())

    slice_id, directive = _single_tier_execution_binding(
        single,
        fallback_slice_id="t4__final",
    )

    assert slice_id == first.id
    assert directive is not None
    assert directive.slice_id == first.id
    assert directive.blast_radius == first.directive.blast_radius
    assert directive.verify_mode == "tests"

    bench_slice = Slice(
        id="bench_slice",
        directive=ImplementationDirective(
            slice_id="bench_slice",
            intent="retain benchmark dispatch",
            files_in_scope=("bench.rs",),
            creates_paths=(),
            verify_mode="bench",
            blast_radius={"max_files": 1, "languages": ["rust"]},
        ),
    )
    bench_id, bench_directive = _single_tier_execution_binding(
        Tier(tier_id="bench", slices=(bench_slice,), depends_on=()),
        fallback_slice_id="bench__final",
    )
    assert bench_id == "bench_slice"
    assert bench_directive is bench_slice.directive
    assert bench_directive.verify_mode == "bench"

    second = Slice(
        id="rust_slice",
        directive=ImplementationDirective(
            slice_id="rust_slice",
            intent="qualify Rust runtime",
            files_in_scope=("runtime.rs",),
            creates_paths=(),
            verify_mode="tests",
            blast_radius={"max_files": 1, "languages": ["rust"]},
        ),
    )
    aggregate = Tier(tier_id="t4", slices=(first, second), depends_on=())

    assert _single_tier_execution_binding(
        aggregate,
        fallback_slice_id="t4__final",
    ) == ("t4__final", None)

def _tool_authority_for(repo: Path, tier: Tier, slice_id: str) -> str:
    context = ToolContext(workspace_root=repo, repo_root=repo)
    profile = build_autonomous_implementer_profile(context)
    return _tier_tool_authority_digests(
        context,
        tier,
        profile,
    )[slice_id]


class _UnusedBackend:
    name = "unused"
    model = "unused"

    def attach_toolset(self, toolset, *, context_budget=None):  # noqa: ARG002
        return None

    def close(self):
        return None


class _WritePlanBackend(_UnusedBackend):
    def __init__(self, repo: Path):
        self.repo = repo

    def invoke(self, _invocation):
        (self.repo / "a.py").write_text(
            "value = 'failed phase-one seed'\n",
            encoding="utf-8",
        )
        return InvocationResult(
            final_message="implemented a seed for deterministic verification",
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )


class _ReviewRetryBackend(_UnusedBackend):
    def __init__(self, repo: Path):
        self.repo = repo
        self.review_calls = 0
        self.implement_calls = 0

    def _write_review_retry(self) -> None:
        (self.repo / "a.py").write_text(
            "value = 'successful review retry'\n",
            encoding="utf-8",
        )

    def invoke(self, invocation):
        if "assay.review.v2" in (getattr(invocation, "system", "") or ""):
            self.review_calls += 1
            revise = self.review_calls == 1
            message = {
                "schema_version": "assay.review.v2",
                "decision": "revise" if revise else "pass",
                "reasoning": (
                    "The first reviewed postimage is incomplete."
                    if revise else "The retry completes the tier."
                ),
                "coverage": {
                    "complete": True,
                    "sources_reviewed": ["artifact"],
                    "omissions": [],
                },
                "findings": ([{
                    "id": "retry_required",
                    "criterion_id": "slice_delivery",
                    "severity": "High",
                    "confidence": 0.95,
                    "disposition": "confirmed",
                    "category": "partial_delivery",
                    "targets": [],
                    "evidence": [{
                        "source_id": "artifact",
                        "kind": "diff",
                        "location": "a.py",
                        "excerpt": "defender final",
                    }],
                    "proposal": {
                        "action": "Complete the reviewed implementation.",
                        "replacement": None,
                    },
                    "attack_spec": None,
                }] if revise else []),
            }
        else:
            self.implement_calls += 1
            self._write_review_retry()
            message = "implemented review feedback"
        return InvocationResult(
            final_message=(
                json.dumps(message) if isinstance(message, dict) else message
            ),
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )


class _AtomicReviewRetryBackend(_ReviewRetryBackend):
    """Publish the retry through the same inode-replacing shape as write_source."""

    def _write_review_retry(self) -> None:
        target = self.repo / "a.py"
        stage = self.repo / ".a.py.review-retry-stage"
        stage.write_text(
            "value = 'successful review retry'\n",
            encoding="utf-8",
        )
        stage.chmod(target.stat().st_mode)
        os.replace(stage, target)


class _FallbackReviewBackend(_ReviewRetryBackend):
    """Reject Defender and retry candidates, then accept restored preimage."""

    def invoke(self, invocation):
        if "assay.review.v2" in (getattr(invocation, "system", "") or ""):
            self.review_calls += 1
            revise = self.review_calls < 3
            message = {
                "schema_version": "assay.review.v2",
                "decision": "revise" if revise else "pass",
                "reasoning": (
                    "The amended candidate is rejected."
                    if revise else "The exact restored candidate is acceptable."
                ),
                "coverage": {
                    "complete": True,
                    "sources_reviewed": ["artifact"],
                    "omissions": [],
                },
                "findings": ([{
                    "id": "amendment_rejected",
                    "criterion_id": "slice_delivery",
                    "severity": "High",
                    "confidence": 0.99,
                    "disposition": "confirmed",
                    "category": "partial_delivery",
                    "targets": [],
                    "evidence": [{
                        "source_id": "artifact",
                        "kind": "diff",
                        "location": "a.py",
                        "excerpt": "a.py",
                    }],
                    "proposal": {
                        "action": "Use the original plan candidate.",
                        "replacement": None,
                    },
                    "attack_spec": None,
                }] if revise else []),
            }
            return InvocationResult(
                final_message=json.dumps(message),
                transcript=(),
                usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
                stop_reason="end_turn",
                completeness=_COMPLETE_EXECUTION,
                execution_trace=_COMPLETE_TRACE,
            )
        self.implement_calls += 1
        (self.repo / "a.py").write_text(
            "value = 'rejected review amendment'\n",
            encoding="utf-8",
        )
        return InvocationResult(
            final_message="implemented rejected review amendment",
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )


class _AlwaysRejectReviewBackend(_FallbackReviewBackend):
    def invoke(self, invocation):
        if "assay.review.v2" not in (getattr(invocation, "system", "") or ""):
            return super().invoke(invocation)
        self.review_calls += 1
        message = {
            "schema_version": "assay.review.v2",
            "decision": "revise",
            "reasoning": "Every candidate remains incomplete.",
            "coverage": {
                "complete": True,
                "sources_reviewed": ["artifact"],
                "omissions": [],
            },
            "findings": [{
                "id": "still_rejected",
                "criterion_id": "slice_delivery",
                "severity": "High",
                "confidence": 0.99,
                "disposition": "confirmed",
                "category": "partial_delivery",
                "targets": [],
                "evidence": [{
                    "source_id": "artifact",
                    "kind": "diff",
                    "location": "a.py",
                    "excerpt": "a.py",
                }],
                "proposal": {
                    "action": "Do not accept this candidate.",
                    "replacement": None,
                },
                "attack_spec": None,
            }],
        }
        return InvocationResult(
            final_message=json.dumps(message),
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )


class _FallbackInfrastructureFailureBackend(_FallbackReviewBackend):
    """Semantic rejection first; malformed responses on fallback review."""

    def invoke(self, invocation):
        is_review = "assay.review.v2" in (
            getattr(invocation, "system", "") or ""
        )
        if is_review and self.review_calls >= 2:
            self.review_calls += 1
            return InvocationResult(
                final_message="{}",
                transcript=(),
                usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
                stop_reason="end_turn",
                completeness=_COMPLETE_EXECUTION,
                execution_trace=_COMPLETE_TRACE,
            )
        return super().invoke(invocation)


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True,
    ).stdout.strip()


def _setup(
    tmp_path: Path,
    *,
    verify_mode: str = "skip",
    runners: dict[str, str] | None = None,
    plan_owns_breach_test: bool = False,
    creates_only: bool = False,
    intent: str | None = None,
    include_successor: bool = False,
    seed_initial: bool = True,
    seed_initial_delete: bool = False,
    extra_creates_paths: tuple[str, ...] = (),
    seed_files: dict[str, str] | None = None,
    runner_parameters: dict | None = None,
    base_files: dict[str, bytes] | None = None,
) -> tuple[Path, Corpus, Tier, Slice]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "tier-binding@example.invalid")
    _git(repo, "config", "user.name", "Tier Binding")
    (repo / "a.py").write_text("value = 'base'\n")
    _git(repo, "add", "a.py")
    for relative, data in (base_files or {}).items():
        (repo / relative).parent.mkdir(parents=True, exist_ok=True)
        (repo / relative).write_bytes(data)
        _git(repo, "add", relative)
    _git(repo, "commit", "-qm", "base")
    base = _git(repo, "rev-parse", "HEAD")

    slice_ = Slice(
        id="plan_slice",
        directive=ImplementationDirective(
            slice_id="plan_slice",
            intent=(
                intent
                if intent is not None
                else ("create new.py" if creates_only else "update a.py")
            ),
            files_in_scope=(() if creates_only else ("a.py",)),
            creates_paths=tuple(dict.fromkeys((
                *(("new.py",) if creates_only else ()),
                *(("tests/test_breach.py",) if plan_owns_breach_test else ()),
                *extra_creates_paths,
            ))),
            verify_mode=verify_mode,
            blast_radius={
                "max_files": max(1, 1 + len(extra_creates_paths)),
                "languages": ["python"],
            },
        ),
    )
    tier = Tier(tier_id="t0", slices=(slice_,), depends_on=())
    successor = Tier(
        tier_id="t1",
        slices=(Slice(
            id="successor_slice",
            directive=ImplementationDirective(
                slice_id="successor_slice",
                intent="consume the accepted predecessor",
                files_in_scope=("successor.py",),
                creates_paths=(),
                verify_mode="tests",
                blast_radius={"max_files": 1, "languages": ["python"]},
            ),
        ),),
        depends_on=("t0",),
    )
    spec = Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="tier-final-binding",
            repo_url="https://example.invalid/tier-final-binding.git",
            base_commit=base,
            branch=None,
            submodule_path=None,
            runners=(
                runners
                if runners is not None
                else {"verify": "crucible.common.runners.polyglot"}
            ),
            **(
                {"runner_parameters": runner_parameters}
                if runner_parameters is not None
                else {}
            ),
        ),
        execution=None,
        intent="bind accepted breach postimage",
        constraints=(),
        done_criteria=(),
        plan_policy=None,
        tier_dag=TierDAG(
            tiers=(tier, successor) if include_successor else (tier,)
        ),
    )
    spec_dir = tmp_path / "corpus" / "spec"
    spec_dir.mkdir(parents=True)
    corpus = Corpus(spec_dir)
    corpus.put_spec(spec)

    if seed_initial:
        # Seed the normal plan-bound implementation that tier will resume.
        plan_path = repo / ("new.py" if creates_only else "a.py")
        if seed_initial_delete:
            plan_path.unlink()
        else:
            plan_path.write_text("value = 'initial implementation'\n")
        for relative, text in (seed_files or {}).items():
            (repo / relative).parent.mkdir(parents=True, exist_ok=True)
            (repo / relative).write_text(text, encoding="utf-8")
        diff, files, captured_base = capture_workspace_delta(
            cwd=str(repo),
            path_scope=tuple(dict.fromkeys((
                *slice_.directive.files_in_scope,
                *slice_.directive.creates_paths,
            ))),
        )
        initial = Implementation(
            slice_id=slice_.id,
            base_commit=captured_base,
            result_commit=None,
            diff_ref=corpus.put_artifact(
                diff, kind="diffs", name_hint="initial.diff",
            ),
            transcript_ref=corpus.put_artifact(
                b"[]", kind="transcripts", name_hint="initial.json",
            ),
            files_modified=files,
            classification="success",
            execution=exec_ctx_now("test"),
            scope_escapes=(),
            artifacts={},
        )
        initial = _partition.attach_resume_identity(
            corpus,
            spec,
            tier,
            slice_,
            initial,
            tool_authority_digest=_tool_authority_for(
                repo,
                tier,
                slice_.id,
            ),
        )
        corpus.commit(implementations=(initial,))
    return repo, corpus, tier, slice_


def _install_accepted_breach(
    monkeypatch,
    repo: Path,
    corpus: Corpus,
    *,
    final_value: str = "defender final",
    status: str = "proceed",
    remove_plan_path: str | None = None,
    candidate_mutation=None,
    candidate_scope: tuple[str, ...] | None = None,
    admitted_attack_ids: tuple[str, ...] = (),
    argv_sink: list[tuple[str, ...]] | None = None,
    breach_test_relative: str = "tests/test_breach.py",
) -> None:
    def _accepted_breach(
        argv,
        *,
        fresh_lineage: bool,
        development_budget_ledger,
    ):
        assert fresh_lineage is False
        assert development_budget_ledger is None
        if argv_sink is not None:
            argv_sink.append(tuple(argv))
        with open_run_with_capture(corpus, "breach") as handle:
            if candidate_mutation is not None:
                candidate_mutation()
            elif remove_plan_path is not None:
                (repo / remove_plan_path).unlink()
            else:
                (repo / "a.py").write_text(f"value = '{final_value}'\n")
            breach_test = repo / breach_test_relative
            breach_test.parent.mkdir(parents=True, exist_ok=True)
            breach_test.write_text(
                "def test_defender_regression():\n"
                "    assert 'adversarial test survives final gate'\n",
                encoding="utf-8",
            )
            _settle_fake_breach_writer_epoch(argv)
            plan_scope = (
                candidate_scope
                if candidate_scope is not None
                else (remove_plan_path or "a.py",)
            )
            diff, files, base = capture_workspace_delta(
                cwd=str(repo), path_scope=plan_scope,
            )
            non_plan = Implementation(
                slice_id="breach_defender_r0",
                base_commit=base,
                result_commit=None,
                diff_ref=corpus.put_artifact(
                    diff, kind="diffs", name_hint="breach-final.diff",
                ),
                transcript_ref=corpus.put_artifact(
                    b"[]", kind="transcripts", name_hint="breach-final.json",
                ),
                files_modified=files,
                classification="success",
                execution=exec_ctx_now("test_breach"),
                scope_escapes=(),
                artifacts={},
            )
            committed = corpus.commit(implementations=(non_plan,))
            owned_implementation_ref = (
                committed.refs.implementation_refs[0]
            )
            handle.write_summary({
                "status": status,
                "spent_usd": 0.0,
                "costs": {"total_usd": 0.0},
                "implementation_refs": [str(owned_implementation_ref)],
                "rounds": ([{
                    "attack_ledger": [
                        {
                            "attack_id": attack_id,
                            "post_fix": {"status": "passed"},
                        }
                        for attack_id in admitted_attack_ids
                    ],
                }] if admitted_attack_ids else []),
                "test_file": str(breach_test),
            })
            handle.finalize(RunResult(status=status, cost_usd=0.0))
        return 0

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main",
        _accepted_breach,
    )


def _install_successful_final_gate(monkeypatch, *, on_gate=None, shape=None):
    from crucible.workflows import tier as tier_workflow
    from crucible.common.runners.declared_verification import (
        accepted_verification_reference_payload,
        surface_from_directives,
    )
    from crucible.products.deepswe.runners import (
        deepswe_dev_verify as dev_runner,
    )
    from crucible.products.deepswe.runners.dev_verify_outcome import (
        parse_test_outcome,
    )
    from crucible.workflows._build_verify import (
        BuildVerifyOutcome,
        RunnerResult,
    )

    calls = []

    def _successful_final_gate(*args, **kwargs):
        outcome = _successful_final_gate_outcome(*args, **kwargs)
        if shape is not None:
            # Lets a test turn the n-th play (0-based) into another outcome.
            return shape(len(calls) - 1, kwargs, outcome)
        return outcome

    def _successful_final_gate_outcome(*args, **kwargs):  # noqa: ARG001
        calls.append(kwargs)
        if on_gate is not None:
            on_gate(kwargs)
        directives = tuple(kwargs.get("verification_directives") or ())
        if not directives:
            return BuildVerifyOutcome("success", build=None, verify=None)
        surface = surface_from_directives(directives)
        paths = tuple(dict.fromkeys(
            path
            for directive in directives
            for path in (
                *directive.files_in_scope,
                *directive.creates_paths,
            )
            if dev_runner._is_declared_native_test_path(path, "python")
        ))
        entries = []
        for path in paths:
            command = dev_runner._declared_test_probe_command(
                "candidate",
                path,
                language="python",
                parser_kind="pytest",
                metadata={},
                parameters={},
            )
            parsed = parse_test_outcome(
                language="python",
                command=command,
                actual_returncode=0,
                stdout="1 passed in 0.01s",
                stderr="",
                parser_hint="pytest",
            )
            entries.append((
                path,
                hashlib.sha256(command.encode()).hexdigest(),
                parsed.to_payload(),
            ))
        reference = accepted_verification_reference_payload(
            predecessor_surface=surface,
            language="python",
            parser_kind="pytest",
            outcomes=entries,
        )
        values = {
            "dev_verify_declared_test_files_required": float(len(entries)),
            "dev_verify_declared_test_files_executed": float(len(entries)),
            "dev_verify_declared_test_files_passed": float(len(entries)),
            "dev_verify_declared_test_files_failed": 0.0,
        }
        result = RunnerResult(
            role="dev_verify",
            runner=_DEEPSWE_DEV_VERIFY_RUNNER,
            returncode=0,
            values=values,
            raw_output=json.dumps({
                "values": values,
                "declared_verification_reference": reference,
            }).encode(),
            stderr=b"",
            duration_s=0.0,
        )
        return BuildVerifyOutcome(
            "success", build=None, verify=None, dev_verify=result
        )

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_successful_final_gate),
    )
    return calls


def _run_tier(
    repo: Path,
    corpus: Corpus,
    tier: Tier,
    *,
    skip_build: bool,
    skip_review: bool = True,
    review_policy: ReviewPolicy | None = None,
    breach_policy: BreachPolicy | None = None,
    extra_parameters: dict | None = None,
    build_retries: int = 2,
) -> int:
    from crucible.workflows.tier import run_tier

    return run_tier(
        spec=corpus.spec_dir,
        tier_id=tier.tier_id,
        cwd=str(repo),
        skip_build_verify=skip_build,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        skip_review=skip_review,
        breach_policy=(
            breach_policy or BreachPolicy(enabled=True, max_rounds=1)
        ),
        review_policy=review_policy or ReviewPolicy(rubrics=()),
        extra_parameters=extra_parameters,
        build_retries=build_retries,
    )


def test_swebench_breach_binds_exact_tier_authority(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.products.swebench.spec_synthesis import (
        SWEBENCH_BREACH_POLICY,
    )
    from crucible.workflows.breach import breach_authority_digest

    repo, corpus, tier, slice_ = _setup(tmp_path)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    captured_argv: list[tuple[str, ...]] = []
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        argv_sink=captured_argv,
    )
    _install_successful_final_gate(monkeypatch)

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        breach_policy=SWEBENCH_BREACH_POLICY,
    )

    assert rc == 0
    assert len(captured_argv) == 1
    argv = captured_argv[0]
    authority_path = Path(argv[argv.index("--authority-file") + 1])
    authority_digest = argv[argv.index("--authority-digest") + 1]
    encoded = authority_path.read_bytes()
    assert breach_authority_digest(encoded) == authority_digest
    payload = json.loads(encoded)
    assert payload["schema_version"] == "crucible.breach-authority.v2"
    assert payload["tier_id"] == tier.tier_id
    assert payload["issue_text"] == "bind accepted breach postimage"
    assert payload["slices"] == [{
        "slice_id": slice_.id,
        "directive": {
            "slice_id": slice_.directive.slice_id,
            "intent": slice_.directive.intent,
            "files_in_scope": list(slice_.directive.files_in_scope),
            "creates_paths": list(slice_.directive.creates_paths),
            "verify_mode": slice_.directive.verify_mode,
                "blast_radius": {
                    "max_files": 1,
                    "languages": ["python"],
                },
                "mutation_regions": [],
                "requirement_refs": list(
                    slice_.directive.requirement_refs
                ),
            },
        }]


def test_deepswe_generic_breaker_binds_exact_tier_authority(
    tmp_path: Path,
    monkeypatch,
):
    """Authority is a policy capability, not a SWE-specific rubric check."""
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows.breach import breach_authority_digest

    repo, corpus, tier, _slice = _setup(tmp_path)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    captured_argv: list[tuple[str, ...]] = []
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        argv_sink=captured_argv,
    )
    _install_successful_final_gate(monkeypatch)

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        breach_policy=DEEPSWE_BREACH_POLICY,
    )

    assert rc == 0
    argv = captured_argv[0]
    assert argv[argv.index("--breaker-rubric") + 1] == "impl_breaker"
    authority_path = Path(argv[argv.index("--authority-file") + 1])
    authority_digest = argv[argv.index("--authority-digest") + 1]
    encoded = authority_path.read_bytes()
    assert breach_authority_digest(encoded) == authority_digest
    payload = json.loads(encoded)
    assert payload["schema_version"] == "crucible.breach-authority.v2"
    assert payload["tier_id"] == tier.tier_id
    assert payload["issue_text"] == "bind accepted breach postimage"


def test_deepswe_rust_breach_prediction_asks_the_authoring_container(
    tmp_path: Path,
    monkeypatch,
):
    """Tier's Rust breach-target proof uses the task's Cargo, not the host's.

    A benchmark host has no Cargo; the toolchain lives in the task image.
    """
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows import breach as breach_workflow

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
    )
    (repo / "Cargo.toml").write_text(
        '[package]\nname = "tier-crate"\nversion = "0.1.0"\n'
        'edition = "2021"\n',
        encoding="utf-8",
    )
    # A host Cargo, if asked, fails loudly; Git stays on PATH for the tier.
    host_programs = tmp_path / "host-programs"
    host_programs.mkdir()
    host_cargo = host_programs / "cargo"
    host_cargo.write_text("#!/bin/sh\necho host cargo >&2\nexit 97\n")
    host_cargo.chmod(0o755)
    monkeypatch.setenv(
        "PATH", f"{host_programs}{os.pathsep}{os.environ['PATH']}",
    )
    container_id = "c" * 64
    contained: list[tuple[str, str]] = []

    def _contained(container: str, command: str, *, timeout: float):
        assert timeout > 0
        contained.append((container, command))
        package_id = "path+file:///app#tier-crate@0.1.0"
        return 0, json.dumps({
            "workspace_members": [package_id],
            "packages": [{
                "id": package_id,
                "name": "tier-crate",
                "manifest_path": "/app/Cargo.toml",
            }],
        }), ""

    monkeypatch.setattr(
        breach_workflow, "run_contained_docker_exec", _contained,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    _install_successful_final_gate(monkeypatch)

    try:
        _run_tier(
            repo,
            corpus,
            tier,
            skip_build=True,
            breach_policy=DEEPSWE_BREACH_POLICY,
            extra_parameters={
                "deepswe_metadata": {
                    "container_id": container_id,
                    "language": "rust",
                },
            },
        )
    except ValueError as exc:
        # Without the container the proof asks the failing host Cargo.
        pytest.fail(f"tier's Rust breach proof failed: {exc}")

    assert contained
    assert {container for container, _command in contained} == {container_id}


_TIER_CRATE_MANIFEST = (
    '[package]\nname = "tier-crate"\nversion = "0.1.0"\nedition = "2021"\n'
)


def _contained_cargo_metadata(returncode: int, stderr: str = ""):
    def _contained(container: str, command: str, *, timeout: float):
        assert timeout > 0
        if returncode != 0:
            return returncode, "", stderr
        package_id = "path+file:///app#tier-crate@0.1.0"
        return 0, json.dumps({
            "workspace_members": [package_id],
            "packages": [{
                "id": package_id,
                "name": "tier-crate",
                "manifest_path": "/app/Cargo.toml",
            }],
        }), ""

    return _contained


@pytest.mark.parametrize(
    "case",
    (
        "two_packages_one_unlisted",
        "unprovable_package",
        "metadata_failed",
        "metadata_timeout",
    ),
)
def test_deepswe_unprovable_rust_crate_ends_breach_inconclusive(
    tmp_path: Path,
    monkeypatch,
    case: str,
):
    """An unprovable crate is an adversarial phase that could not judge.

    It is neither a passed tier nor a failed adversarial phase, and the bytes
    the slices wrote stay in the checkout the hidden verification captures.
    """
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows import breach as breach_workflow

    two_packages = case == "two_packages_one_unlisted"
    repo, corpus, tier, _slice = _setup(
        tmp_path,
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
        extra_creates_paths=(
            ("inner/src/lib.rs",) if two_packages else ()
        ),
        seed_files=(
            {"inner/src/lib.rs": "pub fn inner() {}\n"}
            if two_packages else None
        ),
    )
    container_id = "c" * 64
    if two_packages:
        (repo / "Cargo.toml").write_text(
            _TIER_CRATE_MANIFEST + '\n[workspace]\nmembers = ["inner"]\n',
            encoding="utf-8",
        )
        (repo / "inner" / "Cargo.toml").write_text(
            '[package]\nname = "inner-crate"\nversion = "0.1.0"\n'
            'edition = "2021"\n',
            encoding="utf-8",
        )
        # Each touched package is proven in name order; the member the
        # locked workspace does not list is refused first.
        expected = (
            "generated breach test package is not an exact member of the "
            "locked Cargo workspace: "
            f"{(repo / 'inner' / 'Cargo.toml').resolve()}"
        )
        contained = _contained_cargo_metadata(0)
    elif case == "unprovable_package":
        # A virtual workspace manifest owns no package for a.py.
        (repo / "Cargo.toml").write_text(
            "[workspace]\nmembers = []\n",
            encoding="utf-8",
        )
        expected = (
            "cannot prove which Cargo package contains the generated breach "
            f"test {repo / 'tests' / 'breach_round.rs'}"
        )
        contained = _contained_cargo_metadata(0)
    else:
        (repo / "Cargo.toml").write_text(
            _TIER_CRATE_MANIFEST, encoding="utf-8",
        )
        # The contained exec reports a closed execution window as rc 124;
        # it does not raise.
        returncode, stderr = (
            (101, "error: failed to parse manifest")
            if case == "metadata_failed"
            else (124, "contained command exceeded its execution window")
        )
        expected = (
            "cargo metadata in the task container could not prove "
            f"workspace membership (rc={returncode}): {stderr}"
        )
        contained = _contained_cargo_metadata(returncode, stderr)
    monkeypatch.setattr(
        breach_workflow, "run_contained_docker_exec", contained,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )

    def _no_breach_child(*_args, **_kwargs):
        pytest.fail("no adversarial model call may follow an unprovable crate")

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main",
        _no_breach_child,
    )
    _install_successful_final_gate(monkeypatch)

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        breach_policy=DEEPSWE_BREACH_POLICY,
        extra_parameters={
            "deepswe_metadata": {
                "container_id": container_id,
                "language": "rust",
            },
        },
    )

    assert rc == 1
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["status"] == "breach_inconclusive"
    assert summary["phase_3_breach"] == {
        "status": "not_started",
        "reason": "crate_unprovable",
        "message": expected,
    }
    result = json.loads((tier_run / "result.json").read_text())
    assert result["status"] == "breach_inconclusive"
    # The slices' bytes stay in the checkout: DeepSWE renders the candidate
    # patch from this workspace with Git after Architect stops, once the
    # capture attestation below proves no tier journal is left to restore.
    assert (repo / "a.py").read_text() == "value = 'initial implementation'\n"
    assert "+value = 'initial implementation'" in _git(repo, "diff", "--", "a.py")
    from crucible.workflows.tier import attest_mutation_journal_settlement

    capture = attest_mutation_journal_settlement(
        corpus=corpus,
        cwd=repo,
        tier_id="__deepswe_capture__",
        operation_id="deepswe-capture",
        tier_run_dir=tier_run,
    )
    assert capture["settled"] is True
    assert "a.py" in capture["workspace_files_modified"]
    if two_packages:
        assert (repo / "inner" / "src" / "lib.rs").read_text() == (
            "pub fn inner() {}\n"
        )


def test_deepswe_breach_target_value_error_of_another_language_propagates(
    tmp_path: Path,
    monkeypatch,
):
    """Only the Rust crate proof is turned into breach_inconclusive.

    In the guarded region ``_resolve_test_file`` also serves the other
    languages; a ValueError it raises there is not the crate proof's.
    """
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows import breach as breach_workflow

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
    )

    def _unrelated(*_args, **_kwargs):
        raise ValueError("unrelated breach target failure")

    monkeypatch.setattr(breach_workflow, "_resolve_test_file", _unrelated)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_successful_final_gate(monkeypatch)

    with pytest.raises(ValueError, match="unrelated breach target failure"):
        _run_tier(
            repo,
            corpus,
            tier,
            skip_build=True,
            breach_policy=DEEPSWE_BREACH_POLICY,
            extra_parameters={
                "deepswe_metadata": {
                    "container_id": "c" * 64,
                    "language": "go",
                },
            },
        )


@pytest.mark.parametrize(
    "error",
    (
        ValueError("the clean base's lib0 suite entry cannot be resolved"),
        RuntimeError("Docker exec did not start"),
        OSError("helper cache"),
    ),
)
def test_deepswe_lib0_placement_failure_is_breach_inconclusive(
    tmp_path: Path,
    monkeypatch,
    error: Exception,
):
    """A lib0 attack file that cannot be placed ends the tier typed."""
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows import breach as breach_workflow
    from crucible.workflows import tier as tier_mod

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
    )

    def _placement_fails(*_args, **_kwargs):
        raise error

    monkeypatch.setattr(breach_workflow, "_resolve_test_file", _placement_fails)
    monkeypatch.setattr(
        tier_mod, "_tier_breach_admission", lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )

    def _no_breach_child(*_args, **_kwargs):
        pytest.fail("no adversarial model call may follow a placement failure")

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main",
        _no_breach_child,
    )
    _install_successful_final_gate(monkeypatch)

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        breach_policy=DEEPSWE_BREACH_POLICY,
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "c" * 64,
                "baseline_container_id": "b" * 64,
                "language": "javascript",
                breach_workflow.DEEPSWE_CLEAN_PARSER_KIND_KEY: "lib0",
            },
        },
    )

    assert rc == 1
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["status"] == "breach_inconclusive"
    assert summary["phase_3_breach"] == {
        "status": "not_started",
        "reason": "lib0_placement_unavailable",
        "message": f"{type(error).__name__}: {error}",
    }


class _BreachChildReached(BaseException):
    """Raised by a stub breach child; the tier does not keep it."""


@pytest.mark.parametrize(
    "case",
    ("excluded_package", "kept_package", "go_without_form", "other_language"),
)
def test_deepswe_go_attack_in_an_excluded_package_is_breach_inconclusive(
    tmp_path: Path,
    monkeypatch,
    case: str,
):
    """A Go attack file the form's gate leaves out ends the tier typed.

    The prediction refuses it before any adversarial call, as for an
    unprovable crate; a kept package, a Go task without a form and another
    language reach the breach child as before.
    """
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_dev_verify_command,
    )
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows import breach as breach_workflow
    from crucible.workflows import tier as tier_mod

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
    )
    # rhysd/actionlint's form leaves out the package directory scripts.
    form_gate = resolve_dev_verify_command(
        task_id="go-task", repo="rhysd/actionlint",
    )
    assert "scripts" in form_gate
    attack = (
        "breach_test.go" if case == "kept_package"
        else "scripts/breach_test.go"
    )
    metadata = {
        "container_id": "c" * 64,
        "language": "javascript" if case == "other_language" else "go",
    }
    if case != "go_without_form":
        metadata["dev_verify_command"] = form_gate
    monkeypatch.setattr(
        breach_workflow,
        "_resolve_test_file",
        lambda *args, **kwargs: repo / attack,
    )
    monkeypatch.setattr(
        tier_mod, "_tier_breach_admission", lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    breach_children: list[object] = []

    def _breach_child(*args, **_kwargs):
        breach_children.append(args)
        raise _BreachChildReached

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main", _breach_child,
    )
    _install_successful_final_gate(monkeypatch)

    def _run():
        return _run_tier(
            repo,
            corpus,
            tier,
            skip_build=True,
            breach_policy=DEEPSWE_BREACH_POLICY,
            extra_parameters={"deepswe_metadata": metadata},
        )

    if case != "excluded_package":
        with pytest.raises(_BreachChildReached):
            _run()
        assert len(breach_children) == 1
        return

    rc = _run()

    assert rc == 1
    assert breach_children == []
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["status"] == "breach_inconclusive"
    assert summary["phase_3_breach"] == {
        "status": "not_started",
        "reason": "go_excluded_package",
        "message": (
            "Go breach test file is in a package excluded by the Go form "
            "of the gate: 'scripts/breach_test.go'"
        ),
    }
    result = json.loads((tier_run / "result.json").read_text())
    assert result["status"] == "breach_inconclusive"
    # The slices' bytes stay in the checkout for hidden verification.
    assert (repo / "a.py").read_text() == "value = 'initial implementation'\n"
    assert "+value = 'initial implementation'" in _git(repo, "diff", "--", "a.py")


def test_deepswe_rust_refusal_outside_the_crate_proof_propagates(
    tmp_path: Path,
    monkeypatch,
):
    """A Rust test-target refusal is not an unprovable crate.

    The package is proven; its manifest only forbids the generated target.
    The refusal leaves the tier as it did before the typed terminal.
    """
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows import breach as breach_workflow

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
    )
    (repo / "Cargo.toml").write_text(
        _TIER_CRATE_MANIFEST + "autotests = false\n", encoding="utf-8",
    )
    monkeypatch.setattr(
        breach_workflow, "run_contained_docker_exec", _contained_cargo_metadata(0),
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )

    def _no_breach_child(*_args, **_kwargs):
        pytest.fail("no adversarial model call may follow a target refusal")

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main",
        _no_breach_child,
    )
    _install_successful_final_gate(monkeypatch)

    with pytest.raises(ValueError, match="autotests=false") as refused:
        _run_tier(
            repo,
            corpus,
            tier,
            skip_build=True,
            breach_policy=DEEPSWE_BREACH_POLICY,
            extra_parameters={
                "deepswe_metadata": {
                    "container_id": "c" * 64,
                    "language": "rust",
                },
            },
        )
    assert not isinstance(
        refused.value, breach_workflow.RustCrateUnprovableError,
    )


def test_native_rust_unprovable_crate_propagates_without_a_container(
    tmp_path: Path,
    monkeypatch,
):
    """The typed crate terminal is a benchmark tier's only.

    A native Rust tier, with no authoring container, keeps the decision it
    had before: the crate proof's refusal leaves the tier.
    """
    from crucible.workflows import breach as breach_workflow
    from crucible.workflows import tier as tier_mod

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        extra_creates_paths=("inner/src/lib.rs",),
        seed_files={"inner/src/lib.rs": "pub fn inner() {}\n"},
    )
    (repo / "Cargo.toml").write_text(
        _TIER_CRATE_MANIFEST + '\n[workspace]\nmembers = ["inner"]\n',
        encoding="utf-8",
    )
    (repo / "inner" / "Cargo.toml").write_text(
        '[package]\nname = "inner-crate"\nversion = "0.1.0"\n'
        'edition = "2021"\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        tier_mod, "_tier_breach_language", lambda *args, **kwargs: "rust",
    )
    monkeypatch.setattr(
        tier_mod, "_tier_breach_admission", lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )

    def _no_breach_child(*_args, **_kwargs):
        pytest.fail("no adversarial model call may follow a crate refusal")

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main",
        _no_breach_child,
    )
    _install_successful_final_gate(monkeypatch)

    with pytest.raises(
        breach_workflow.RustCrateUnprovableError,
        match="spans multiple Cargo packages",
    ):
        _run_tier(repo, corpus, tier, skip_build=True)


def _sealed_rust_gate_parameters(calls) -> list[dict]:
    """The runner envelopes of the gates that ran with a sealed selection."""
    return [
        dict(call["extra_parameters"])
        for call in calls
        if isinstance(call.get("extra_parameters"), dict)
        and "rust" in (call["extra_parameters"].get("per_language") or {})
    ]


def _rendered_rust_gate(parameters: dict) -> str:
    """The Cargo command the DeepSWE runner renders from a sealed envelope."""
    from crucible.common.runners.parameters import for_language
    from crucible.products.deepswe.runners.deepswe_dev_verify import (
        _rust_breach_command,
    )

    assert "dev_verify_command" not in parameters.get("deepswe_metadata", {})
    return _rust_breach_command(for_language(parameters, "rust"))


@pytest.mark.parametrize("attacks", ("no_attacks", "admitted"))
def test_deepswe_rust_final_and_shipping_gates_seal_the_proven_package(
    tmp_path: Path,
    monkeypatch,
    attacks: str,
):
    """The tier's final gates keep the package its crate proof returned.

    Sealing drops the task's own gate command and a benchmark Spec names no
    crate, so without the proven package these gates would build the whole
    workspace while every earlier gate was scoped to one package.
    """
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows import breach as breach_workflow

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
    )
    (repo / "Cargo.toml").write_text(_TIER_CRATE_MANIFEST, encoding="utf-8")
    monkeypatch.setattr(
        breach_workflow, "run_contained_docker_exec", _contained_cargo_metadata(0),
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        status="no_attacks" if attacks == "no_attacks" else "proceed",
        admitted_attack_ids=(
            ("defender_regression",) if attacks == "admitted" else ()
        ),
        breach_test_relative="tests/breach_round.rs",
    )
    calls = _install_successful_final_gate(monkeypatch)

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        breach_policy=DEEPSWE_BREACH_POLICY,
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "c" * 64,
                "language": "rust",
                "dev_verify_command": "cd /app && cargo test -p tier-crate",
            },
        },
    )

    assert rc == 0
    sealed = _sealed_rust_gate_parameters(calls)
    # The final gate, then the shipping gate after the test cleanup.
    assert len(sealed) == 2
    for parameters in sealed:
        assert parameters["working_dir"] == str(repo.resolve())
        assert parameters["per_language"] == {"rust": {"crate": "tier-crate"}}
        assert _rendered_rust_gate(parameters) == (
            "cd /app && cargo build --quiet -p tier-crate && "
            "cargo test -p tier-crate --no-fail-fast"
        )


def test_final_binding_seals_the_proven_package_with_breach_observations():
    """A reproof of admitted attacks runs in the proven package too."""
    from crucible.workflows.tier import _final_binding_runner_parameters

    repo_spec = Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="tier-final-binding",
            repo_url="https://example.invalid/tier-final-binding.git",
            base_commit="0" * 40,
            branch=None,
            submodule_path=None,
            runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
        ),
        execution=None,
        intent="bind accepted breach postimage",
        constraints=(),
        done_criteria=(),
        plan_policy=None,
    )

    final = _final_binding_runner_parameters(
        repo_spec,
        {
            "deepswe_metadata": {
                "container_id": "c" * 64,
                "language": "rust",
                "dev_verify_command": "cd /app && cargo test -p tier-crate",
            },
        },
        cwd="/workspace",
        breach_language="rust",
        breach_executed=True,
        breach_test_file="tests/breach_round.rs",
        breach_attack_ids=("defender_regression",),
        proven_rust_crate="tier-crate",
    )

    assert final == {
        "deepswe_metadata": {"container_id": "c" * 64, "language": "rust"},
        "working_dir": "/workspace",
        "per_language": {"rust": {"crate": "tier-crate"}},
        "breach_observations": True,
        "breach_test_file": "tests/breach_round.rs",
        "breach_attack_ids": ["defender_regression"],
    }
    assert _rendered_rust_gate(final) == (
        "cd /app && cargo build --quiet -p tier-crate && "
        "cargo test -p tier-crate --no-fail-fast -- --test-threads=1"
    )


def test_deepswe_rust_review_amendment_reproves_attacks_in_the_proven_package(
    tmp_path: Path,
    monkeypatch,
):
    """A review retry after Breach reproves its attacks in the proven package.

    Only an amended postimage sends the admitted attack ids to the final
    gate, so this is the tier path that seals the package and the exact
    breach observations together.
    """
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows import breach as breach_workflow
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows._build_verify import (
        BuildVerifyOutcome,
        RunnerResult,
    )

    repo, corpus, tier, slice_ = _setup(
        tmp_path,
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
    )
    (repo / "Cargo.toml").write_text(_TIER_CRATE_MANIFEST, encoding="utf-8")
    monkeypatch.setattr(
        breach_workflow, "run_contained_docker_exec", _contained_cargo_metadata(0),
    )
    backend = _ReviewRetryBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        admitted_attack_ids=("defender_regression",),
        breach_test_relative="tests/breach_round.rs",
    )
    calls = _install_successful_final_gate(monkeypatch)
    successful_gate = tier_workflow._build_verify.build_and_verify

    def _gate(*args, **kwargs):
        outcome = successful_gate(*args, **kwargs)
        parameters = kwargs.get("extra_parameters") or {}
        if parameters.get("breach_observations") is not True:
            return outcome
        # The runner's per-test record of the reproved attack.
        result = outcome.dev_verify
        payload = json.loads(result.raw_output)
        payload["test_observations"] = [{
            "language": "rust",
            "id": "breach_round::test_defender_regression",
            "status": "passed",
            "line": "test test_defender_regression ... ok",
        }]
        return BuildVerifyOutcome(
            outcome.classification,
            build=None,
            verify=None,
            dev_verify=RunnerResult(
                role=result.role,
                runner=result.runner,
                returncode=result.returncode,
                values=result.values,
                raw_output=json.dumps(payload).encode(),
                stderr=result.stderr,
                duration_s=result.duration_s,
            ),
        )

    monkeypatch.setattr(tier_workflow._build_verify, "build_and_verify", _gate)

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
        breach_policy=DEEPSWE_BREACH_POLICY,
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "c" * 64,
                "language": "rust",
                "dev_verify_command": "cd /app && cargo test -p tier-crate",
            },
        },
    ) == 0
    observed = [
        dict(call["extra_parameters"])
        for call in calls
        if (call.get("extra_parameters") or {}).get("breach_observations")
    ]
    assert len(observed) == 1
    assert observed[0]["per_language"] == {"rust": {"crate": "tier-crate"}}
    assert observed[0]["breach_test_file"] == "tests/breach_round.rs"
    assert observed[0]["breach_attack_ids"] == ["defender_regression"]
    assert _rendered_rust_gate(observed[0]) == (
        "cd /app && cargo build --quiet -p tier-crate && "
        "cargo test -p tier-crate --no-fail-fast -- --test-threads=1"
    )
    run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((run / "summary.json").read_text())
    reproof = summary["phase_5_breach_obligation_reproof"]
    assert reproof["required"] is True
    assert reproof["passed"] is True
    landed, pending = _partition.partition_for_resume(
        corpus,
        tier,
        spec=corpus.latest_spec(),
    )
    assert pending == ()
    assert b"successful review retry" in corpus.get_artifact(
        landed[slice_.id].diff_ref
    )


def test_deepswe_rust_spec_crate_keeps_its_sealed_final_selection(
    tmp_path: Path,
    monkeypatch,
):
    """A Spec that names the crate keeps today's sealed selection.

    The crate proof already requires the proven package to equal it.
    """
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows import breach as breach_workflow

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
        runner_parameters={
            "per_language": {
                "rust": {
                    "crate": "tier-crate",
                    "cargo_test_args": ["--", "--test-threads=1"],
                },
            },
        },
    )
    (repo / "Cargo.toml").write_text(_TIER_CRATE_MANIFEST, encoding="utf-8")
    monkeypatch.setattr(
        breach_workflow, "run_contained_docker_exec", _contained_cargo_metadata(0),
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        status="no_attacks",
        breach_test_relative="tests/breach_round.rs",
    )
    calls = _install_successful_final_gate(monkeypatch)

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        breach_policy=DEEPSWE_BREACH_POLICY,
        extra_parameters={
            "deepswe_metadata": {"container_id": "c" * 64, "language": "rust"},
        },
    ) == 0
    sealed = _sealed_rust_gate_parameters(calls)
    assert len(sealed) == 2
    for parameters in sealed:
        assert parameters == {
            "deepswe_metadata": {"container_id": "c" * 64, "language": "rust"},
            "working_dir": str(repo.resolve()),
            "per_language": {
                "rust": {
                    "crate": "tier-crate",
                    "cargo_test_args": ["--", "--test-threads=1"],
                },
            },
        }


def test_native_rust_final_gates_keep_the_spec_bound_selection(
    tmp_path: Path,
    monkeypatch,
):
    """A native Rust tier seals what it sealed before the proven package.

    Its crate proof runs and proves a package; without an authoring container
    the final gates keep the Spec-bound selection, which names no crate here.
    """
    from crucible.workflows import breach as breach_workflow
    from crucible.workflows import tier as tier_mod

    repo, corpus, tier, _slice = _setup(tmp_path)
    (repo / "Cargo.toml").write_text(_TIER_CRATE_MANIFEST, encoding="utf-8")
    monkeypatch.setattr(
        tier_mod, "_tier_breach_language", lambda *args, **kwargs: "rust",
    )
    monkeypatch.setattr(
        tier_mod, "_tier_breach_admission", lambda *args, **kwargs: None,
    )
    # The host Cargo's answer, without running Cargo.
    monkeypatch.setattr(
        breach_workflow,
        "_cargo_workspace_members",
        lambda cwd, *, container_id=None: {
            (Path(cwd) / "Cargo.toml").resolve(): (
                "tier-crate", "path+file:///repo#tier-crate@0.1.0",
            ),
        },
    )
    proven: list[str] = []
    resolve_crate = breach_workflow._resolve_rust_breach_crate

    def _recording_proof(**kwargs):
        proven.append(resolve_crate(**kwargs))
        return proven[-1]

    monkeypatch.setattr(
        breach_workflow, "_resolve_rust_breach_crate", _recording_proof,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        status="no_attacks",
        breach_test_relative="tests/breach_round.rs",
    )
    calls = _install_successful_final_gate(monkeypatch)

    assert _run_tier(repo, corpus, tier, skip_build=True) == 0
    assert proven == ["tier-crate"]
    sealed = _sealed_rust_gate_parameters(calls)
    assert len(sealed) == 2
    for parameters in sealed:
        assert parameters == {
            "working_dir": str(repo.resolve()),
            "per_language": {"rust": {}},
        }


def test_deepswe_other_language_final_gates_are_untouched(
    tmp_path: Path,
    monkeypatch,
):
    """Only a Rust tier seals; another language keeps its envelope as is."""
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows import breach as breach_workflow
    from crucible.workflows import tier as tier_mod

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
    )
    metadata = {
        "container_id": "c" * 64,
        "language": "javascript",
        "dev_verify_command": "cd /app && npm test",
    }
    monkeypatch.setattr(
        breach_workflow,
        "_resolve_test_file",
        lambda *args, **kwargs: repo / "tests" / "test_breach.py",
    )
    monkeypatch.setattr(
        tier_mod, "_tier_breach_admission", lambda *args, **kwargs: None,
    )

    def _no_crate_proof(**_kwargs):
        pytest.fail("only a Rust tier proves a Cargo package")

    monkeypatch.setattr(
        breach_workflow, "_resolve_rust_breach_crate", _no_crate_proof,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus, status="no_attacks")
    calls = _install_successful_final_gate(monkeypatch)

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        breach_policy=DEEPSWE_BREACH_POLICY,
        extra_parameters={"deepswe_metadata": dict(metadata)},
    ) == 0
    gates = [call["extra_parameters"] for call in calls]
    assert len(gates) == 2
    for parameters in gates:
        assert parameters == {"deepswe_metadata": metadata}


def test_explicit_legacy_breach_opt_out_omits_authority_packet(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, _slice = _setup(tmp_path)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    captured_argv: list[tuple[str, ...]] = []
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        argv_sink=captured_argv,
    )
    _install_successful_final_gate(monkeypatch)

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        breach_policy=BreachPolicy(
            enabled=True,
            breaker_rubric="impl_breaker",
            judge_rubric="breach_judge",
            require_attack_authority=False,
        ),
    )

    assert rc == 0
    argv = captured_argv[0]
    assert "--authority-file" not in argv
    assert "--authority-digest" not in argv


def test_breach_disabled_container_tier_runs_cumulative_final_gate(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, slice_ = _setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    calls = _install_successful_final_gate(monkeypatch)

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        breach_policy=BreachPolicy(enabled=False),
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "authoring-container",
                "language": "python",
            },
        },
    )

    assert rc == 0
    assert [call["slice_id"] for call in calls] == [slice_.id]
    assert calls[0]["gate"] == "dev_verify"
    assert calls[0]["slice_directive"].slice_id == slice_.id
    assert calls[0]["slice_directive"].verify_mode == "tests"
    assert calls[0]["verification_directives"] == (slice_.directive,)

    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["phase_5_cumulative_verification"] == {
        "classification": "success",
        "directive_count": 1,
        "scope_escapes": [],
        "integrity_error": None,
        "status": "passed",
    }


def test_swebench_container_without_checkpoint_capability_lands_cleanly(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import _build_verify
    from crucible.workflows import tier as tier_workflow

    repo, corpus, tier, slice_ = _setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _SWEBENCH_DEV_VERIFY_RUNNER},
        include_successor=True,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    calls = []

    def swebench_gate(*_args, **kwargs):
        calls.append(kwargs)
        values = {"tests_passed": 1.0, "tests_failed": 0.0}
        result = _build_verify.RunnerResult(
            role="dev_verify",
            runner=_SWEBENCH_DEV_VERIFY_RUNNER,
            returncode=0,
            values=values,
            raw_output=json.dumps({
                "values": values,
                "raw_output": "1 passed",
            }).encode(),
            stderr=b"",
            duration_s=0.0,
        )
        return _build_verify.BuildVerifyOutcome(
            "success",
            build=None,
            verify=None,
            dev_verify=result,
        )

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(swebench_gate),
    )

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        breach_policy=BreachPolicy(enabled=False),
        extra_parameters={
            "swebench_metadata": {
                "container_id": "authoring-container",
                "repo": "example/project",
                "version": "1.0",
            },
        },
    )

    assert rc == 0
    assert [call["slice_id"] for call in calls] == [slice_.id]
    assert calls[0]["gate"] == "dev_verify"
    assert calls[0]["slice_directive"].slice_id == slice_.id
    assert calls[0]["verification_directives"] == ()
    assert calls[0]["accepted_verification_reference"] is None
    latest = corpus.latest_spec()
    landed, pending = _partition.partition_for_resume(
        corpus,
        tier,
        spec=latest,
    )
    assert not pending
    assert all(
        _build_verify.ACCEPTED_VERIFICATION_CHECKPOINT_ARTIFACT
        not in implementation.artifacts
        for implementation in landed.values()
    )
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["phase_5_cumulative_verification"]["directive_count"] == 0
    assert summary["status"] == "complete"


def test_deepswe_checkpoint_capability_requires_complete_runner_reference(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import _build_verify
    from crucible.workflows import tier as tier_workflow

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )

    def incomplete_gate(*_args, **_kwargs):
        values = {
            "dev_verify_declared_test_files_required": 0.0,
            "dev_verify_declared_test_files_executed": 0.0,
            "dev_verify_declared_test_files_passed": 0.0,
            "dev_verify_declared_test_files_failed": 0.0,
        }
        result = _build_verify.RunnerResult(
            role="dev_verify",
            runner=_DEEPSWE_DEV_VERIFY_RUNNER,
            returncode=0,
            values=values,
            raw_output=json.dumps({"values": values}).encode(),
            stderr=b"",
            duration_s=0.0,
        )
        return _build_verify.BuildVerifyOutcome(
            "success",
            build=None,
            verify=None,
            dev_verify=result,
        )

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(incomplete_gate),
    )

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        breach_policy=BreachPolicy(enabled=False),
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "authoring-container",
                "language": "python",
            },
        },
    )

    assert rc == 1
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["error_kind"] == (
        "accepted_verification_checkpoint_invalid"
    )
    assert "accepted verification reference" in summary["error_message"]


def test_clean_container_tier_publishes_resume_stable_predecessor_checkpoint(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import _build_verify

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
        include_successor=True,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_successful_final_gate(monkeypatch)
    kwargs = {
        "skip_build": False,
        "breach_policy": BreachPolicy(enabled=False),
        "extra_parameters": {
            "deepswe_metadata": {
                "container_id": "authoring-container",
                "language": "python",
            },
        },
    }

    assert _run_tier(repo, corpus, tier, **kwargs) == 0
    after_first = corpus.latest_spec()
    reference = _build_verify.accepted_predecessor_verification_reference(
        corpus,
        after_first,
        current_tier_id="t1",
    )

    assert reference is not None
    assert reference["predecessor_surface"]["slices"][0][
        "slice_id"
    ] == "plan_slice"
    assert reference["outcomes"] == []

    implementation_count = len(after_first.implementation_refs)

    # A clean resume reuses the content-addressed checkpoint rather than
    # growing an unbounded chain of otherwise identical reference bindings.
    assert _run_tier(repo, corpus, tier, **kwargs) == 0
    assert len(corpus.latest_spec().implementation_refs) == implementation_count


def test_explicit_skipped_container_gate_lands_without_test_checkpoint(
    tmp_path: Path,
    monkeypatch,
):
    """An operator skip is not silently promoted to accepted test proof."""

    from crucible.workflows import _build_verify

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        verify_mode="tests",
        runners={},
        include_successor=True,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        breach_policy=BreachPolicy(enabled=False),
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "authoring-container",
                "language": "python",
            },
        },
    ) == 0

    latest = corpus.latest_spec()
    landed, pending = _partition.partition_for_resume(
        corpus, tier, spec=latest,
    )
    assert not pending
    assert all(
        _build_verify.ACCEPTED_VERIFICATION_CHECKPOINT_ARTIFACT
        not in implementation.artifacts
        for implementation in landed.values()
    )
    with pytest.raises(ValueError, match="lifecycle checkpoint"):
        _build_verify.accepted_predecessor_verification_reference(
            corpus,
            latest,
            current_tier_id="t1",
        )

    # The same explicit bypass remains usable across multiple tiers even
    # though no test authority is published. Switching a later tier back to
    # verified mode would hit the missing-checkpoint rejection above.
    successor_tier = next(
        candidate
        for candidate in latest.tier_dag.tiers
        if candidate.tier_id == "t1"
    )
    successor_slice = successor_tier.slices[0]
    (repo / "successor.py").write_text(
        "value = 'explicitly unverified'\n", encoding="utf-8",
    )
    diff, files, base = capture_workspace_delta(
        cwd=str(repo), path_scope=("successor.py",),
    )
    successor = Implementation(
        slice_id=successor_slice.id,
        base_commit=base,
        result_commit=None,
        diff_ref=corpus.put_artifact(diff, kind="diffs"),
        transcript_ref=corpus.put_artifact(b"[]", kind="transcripts"),
        files_modified=files,
        classification="success",
        execution=exec_ctx_now("explicit_skip"),
        scope_escapes=(),
        artifacts={},
    )
    successor = _partition.attach_resume_identity(
        corpus,
        latest,
        successor_tier,
        successor_slice,
        successor,
        tool_authority_digest=_tool_authority_for(
            repo,
            successor_tier,
            successor_slice.id,
        ),
    )
    corpus.commit(implementations=(successor,))
    assert _run_tier(
        repo,
        corpus,
        successor_tier,
        skip_build=True,
        breach_policy=BreachPolicy(enabled=False),
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "authoring-container",
                "language": "python",
            },
        },
    ) == 0

    # Neither tier gained test authority from the explicitly skipped run.
    latest = corpus.latest_spec()
    for skipped_tier in (tier, successor_tier):
        partition = _partition.partition_for_required_verification(
            corpus, skipped_tier, spec=latest, gate="dev_verify",
        )
        assert set(partition.verification_pending) == {
            slice_.id for slice_ in skipped_tier.slices
        }
        assert all(
            _build_verify.ACCEPTED_VERIFICATION_CHECKPOINT_ARTIFACT
            not in implementation.artifacts
            for implementation in partition.verification_pending.values()
        )

    # At a required host gate the same unverified predecessor cannot compose.
    runs = corpus.spec_dir / "runs"
    existing = set(runs.glob("*tier*/summary.json"))
    assert _run_tier(
        repo, corpus, successor_tier, skip_build=False,
        breach_policy=BreachPolicy(enabled=False),
    ) == 2
    failure_path, = set(runs.glob("*tier*/summary.json")) - existing
    failure = json.loads(failure_path.read_text())
    assert failure["error_kind"] == "dependency_implementation_closure_invalid"


def test_explicit_skipped_cumulative_gate_settles_implementation_epoch(
    tmp_path: Path,
    monkeypatch,
):
    """A skipped final runner still closes its new checkpoint family."""

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
        seed_initial=False,
    )
    backend = _WritePlanBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        breach_policy=BreachPolicy(enabled=False),
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "authoring-container",
                "language": "python",
            },
        },
    ) == 0

    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["phase_5_cumulative_verification"] == {
        "classification": "success_skipped_by_policy",
        "directive_count": 1,
        "scope_escapes": [],
        "integrity_error": None,
        "status": "passed",
    }


def test_ordinary_restart_rejects_old_later_tier_before_backend(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows.tier import run_tier

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
        include_successor=True,
    )
    spec = corpus.latest_spec()
    successor_tier = next(
        candidate
        for candidate in spec.tier_dag.tiers
        if candidate.tier_id == "t1"
    )
    successor_slice = successor_tier.slices[0]
    (repo / "successor.py").write_text("old attempt\n", encoding="utf-8")
    diff, files, base = capture_workspace_delta(
        cwd=str(repo),
        path_scope=("successor.py",),
    )
    successor = Implementation(
        slice_id=successor_slice.id,
        base_commit=base,
        result_commit=None,
        diff_ref=corpus.put_artifact(diff, kind="diffs"),
        transcript_ref=corpus.put_artifact(b"[]", kind="transcripts"),
        files_modified=files,
        classification="success",
        execution=exec_ctx_now("old_attempt"),
        scope_escapes=(),
        artifacts={},
    )
    successor = _partition.attach_resume_identity(
        corpus,
        spec,
        successor_tier,
        successor_slice,
        successor,
        tool_authority_digest=_tool_authority_for(
            repo,
            successor_tier,
            successor_slice.id,
        ),
    )
    corpus.commit(implementations=(successor,))

    def unexpected_backend(*_args, **_kwargs):
        raise AssertionError("ordinary restart must reject before backend")

    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        unexpected_backend,
    )

    common = dict(
        spec=corpus.spec_dir,
        tier_id=tier.tier_id,
        cwd=str(repo),
        restart=True,
        persistent_workspace=True,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_review=True,
        breach_policy=BreachPolicy(enabled=False),
        review_policy=ReviewPolicy(rubrics=()),
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "authoring-container",
                "language": "python",
            },
        },
    )
    assert run_tier(**common) == 2

    # Only the programmatic DeepSWE fresh-workspace capability may ignore the
    # old later-tier lineage. Reaching the locked body proves preflight accepts
    # it; the restart-lineage checkpoint regression in test_build_verify then
    # proves the next tier selects the newly replayed t0 checkpoint.
    entered = []

    def fresh_locked(*_args, **kwargs):
        entered.append(kwargs["accepted_predecessor_reference"])
        return 0

    monkeypatch.setattr(
        "crucible.workflows.tier._run_tier_locked_body",
        fresh_locked,
    )
    assert run_tier(**common, fresh_lineage=True) == 0
    assert entered == [None]


def test_container_tier_without_dev_verify_fails_before_backend_or_landing(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, _slice = _setup(
        tmp_path,
        verify_mode="tests",
        runners={},
    )

    def unexpected_backend(*_args, **_kwargs):
        raise AssertionError("missing runner must fail before backend acquisition")

    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        unexpected_backend,
    )

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        breach_policy=BreachPolicy(enabled=False),
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "authoring-container",
                "language": "python",
            },
        },
    )

    assert rc == 2
    latest = corpus.latest_spec()
    events = [
        corpus.get_record(ref, as_type=LifecycleEvent)
        for ref in latest.lifecycle_event_refs
    ]
    assert not any(event.kind == "landed" for event in events)


def test_accepted_breach_publishes_superseding_plan_bound_postimage(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, slice_ = _setup(tmp_path)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus)

    observed_gate_tests = []

    def _observe_gate_test(call) -> None:
        breach_test = repo / "tests" / "test_breach.py"
        observed_gate_tests.append((call["slice_id"], breach_test.exists()))
        if breach_test.exists():
            assert b"adversarial test survives final gate" in breach_test.read_bytes()
        else:
            assert not breach_test.exists()

    final_gate_calls = _install_successful_final_gate(
        monkeypatch,
        on_gate=_observe_gate_test,
    )

    rc = _run_tier(repo, corpus, tier, skip_build=True)

    assert rc == 0
    assert [call["slice_id"] for call in final_gate_calls] == [
        slice_.id, slice_.id,
    ]
    assert all(
        call["slice_directive"].slice_id == slice_.id
        for call in final_gate_calls
    )
    assert all(
        call["verification_directives"] == ()
        for call in final_gate_calls
    )
    assert observed_gate_tests == [
        (slice_.id, True),
        (slice_.id, False),
    ]
    assert not (repo / "tests" / "test_breach.py").exists()
    latest = corpus.latest_spec()
    landed, pending = _partition.partition_for_resume(
        corpus, tier, spec=latest,
    )
    assert pending == ()
    final = landed[slice_.id]
    assert final.classification == "success"
    assert "tier_final_workspace_binding" in final.artifacts
    final_binding = json.loads(corpus.get_artifact(
        final.artifacts["tier_final_workspace_binding"],
    ))
    assert final_binding["verification"] == "success"
    assert final.execution_completeness == _COMPLETE_EXECUTION
    assert final.pricing_evidence == UsagePricingEvidence(
        segments=(),
        complete=True,
    )
    assert final.cost_usd == 0.0
    assert final.input_tokens == 0
    assert final.output_tokens == 0
    assert final.cache_creation_tokens == 0
    assert final.cache_read_tokens == 0
    final_diff = corpus.get_artifact(final.diff_ref).decode("utf-8")
    assert "defender final" in final_diff
    assert "initial implementation" not in final_diff

    # Exercise reconcile's isolated-index postimage reconstruction, not only
    # resume partition selection. The bound diff must reconstruct the exact
    # Defender bytes and match the live workspace under mode+content checks.
    from crucible.workflows.reconcile import (
        _implementation_postimages,
        _workspace_matches_postimage,
    )

    postimage_result = _implementation_postimages(
        repo,
        final.base_commit,
        corpus.get_artifact(final.diff_ref),
        {"a.py"},
    )
    assert postimage_result is not None
    postimages, touched_paths, rename_pairs = postimage_result
    assert touched_paths == frozenset({"a.py"})
    assert rename_pairs == frozenset()
    assert postimages["a.py"].content == b"value = 'defender final'\n"
    assert _workspace_matches_postimage(repo, "a.py", postimages["a.py"])

    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["phase_5_final_bindings"] == [{
        "slice_id": slice_.id,
        "classification": "success",
        "verification": "success",
        "diff_ref": str(final.diff_ref),
        "files_modified": ["a.py"],
        "attached": True,
    }]


@pytest.mark.parametrize(
    "transition",
    ("delete", "rename", "executable", "symlink", "byte_identical_replace"),
)
def test_accepted_breach_retains_exact_reviewed_path_transition(
    tmp_path: Path,
    monkeypatch,
    transition: str,
):
    extra_creates_paths = ("renamed.py",) if transition == "rename" else ()
    repo, corpus, tier, slice_ = _setup(
        tmp_path,
        extra_creates_paths=extra_creates_paths,
    )
    baseline_mode = stat.S_IMODE((repo / "a.py").stat().st_mode)
    accepted_identity: list[tuple[int, int]] = []

    def mutate_candidate() -> None:
        target = repo / "a.py"
        if transition == "delete":
            target.unlink()
        elif transition == "rename":
            os.replace(target, repo / "renamed.py")
        elif transition == "executable":
            target.chmod(baseline_mode | 0o111)
        elif transition == "symlink":
            target.unlink()
            target.symlink_to("renamed.py")
        else:
            stage = repo / ".a.py.byte-identical-stage"
            stage.write_bytes(target.read_bytes())
            stage.chmod(target.stat().st_mode)
            os.replace(stage, target)
            current = target.stat()
            accepted_identity.append((current.st_dev, current.st_ino))

    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    candidate_scope = (
        ("a.py", "renamed.py")
        if transition == "rename"
        else ("a.py",)
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        candidate_mutation=mutate_candidate,
        candidate_scope=candidate_scope,
    )
    gate_calls = _install_successful_final_gate(monkeypatch)

    assert _run_tier(repo, corpus, tier, skip_build=True) == 0
    assert [call["slice_id"] for call in gate_calls] == [
        slice_.id,
        slice_.id,
    ]
    assert not (repo / "tests" / "test_breach.py").exists()
    if transition == "delete":
        assert not (repo / "a.py").exists()
    elif transition == "rename":
        assert not (repo / "a.py").exists()
        assert (repo / "renamed.py").read_text() == (
            "value = 'initial implementation'\n"
        )
    elif transition == "executable":
        assert stat.S_IMODE((repo / "a.py").stat().st_mode) == (
            baseline_mode | 0o111
        )
    elif transition == "symlink":
        assert (repo / "a.py").is_symlink()
        assert os.readlink(repo / "a.py") == "renamed.py"
    else:
        current = (repo / "a.py").stat()
        assert (current.st_dev, current.st_ino) == accepted_identity[0]
        assert (repo / "a.py").read_text() == (
            "value = 'initial implementation'\n"
        )

    landed, pending = _partition.partition_for_resume(
        corpus,
        tier,
        spec=corpus.latest_spec(),
    )
    assert pending == ()
    if transition == "byte_identical_replace":
        tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
        summary = json.loads((tier_run / "summary.json").read_text())
        assert summary["phase_5_final_bindings"] == [{
            "slice_id": slice_.id,
            "classification": "unchanged_plan_postimage",
            "attached": False,
        }]
    else:
        assert "tier_final_workspace_binding" in landed[slice_.id].artifacts


def test_accepted_breach_retains_preexisting_plan_deletion(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, slice_ = _setup(
        tmp_path,
        seed_initial_delete=True,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        candidate_mutation=lambda: None,
        candidate_scope=("a.py",),
    )
    gate_calls = _install_successful_final_gate(monkeypatch)

    assert _run_tier(repo, corpus, tier, skip_build=True) == 0
    assert [call["slice_id"] for call in gate_calls] == [
        slice_.id,
        slice_.id,
    ]
    assert not (repo / "a.py").exists()
    assert not (repo / "tests" / "test_breach.py").exists()
    landed, pending = _partition.partition_for_resume(
        corpus,
        tier,
        spec=corpus.latest_spec(),
    )
    assert pending == ()
    assert "tier_final_workspace_binding" not in landed[slice_.id].artifacts
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["phase_5_final_bindings"] == [{
        "slice_id": slice_.id,
        "classification": "unchanged_plan_postimage",
        "attached": False,
    }]


def test_shipping_preflight_rolls_writer_epoch_before_normal_gate(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import _build_verify

    repo, corpus, tier, slice_ = _setup(tmp_path)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    gate_calls = _install_successful_final_gate(monkeypatch)
    original_settle = _build_verify._settle_no_process_writer_epoch
    epoch_phases: list[tuple[str, tuple[str, ...], bool]] = []

    def record_settlement(members, *, phase: str, succeeded: bool):
        epoch_phases.append((
            phase,
            tuple(member.slice_id for member in members or ()),
            succeeded,
        ))
        return original_settle(
            members,
            phase=phase,
            succeeded=succeeded,
        )

    monkeypatch.setattr(
        _build_verify,
        "_settle_no_process_writer_epoch",
        record_settlement,
    )

    assert _run_tier(repo, corpus, tier, skip_build=True) == 0
    assert [call["slice_id"] for call in gate_calls] == [
        slice_.id,
        slice_.id,
    ]
    shipping_preflights = [
        (members, succeeded)
        for phase, members, succeeded in epoch_phases
        if phase == "shipping_gate_preflight"
    ]
    assert len(shipping_preflights) == 1
    members, succeeded = shipping_preflights[0]
    assert succeeded is True
    assert "t0__shipping_gate" in members


@pytest.mark.timeout(300)
def test_deferred_failed_seed_lands_one_exact_family_settlement(
    tmp_path: Path,
    monkeypatch,
):
    """Tier acceptance settles both mutation owners before returning success."""

    from assay.canonical import hash_record
    from crucible.workflows import _mutation_journal
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows._build_verify import (
        BuildVerifyOutcome,
        RunnerResult,
    )
    from crucible.workflows._reaper import reap_orphaned_dirt

    repo, corpus, tier, slice_ = _setup(
        tmp_path,
        verify_mode="tests",
        seed_initial=False,
    )
    backend = _WritePlanBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    final_gate_calls = _install_successful_final_gate(monkeypatch)
    successful_gate = tier_workflow._build_verify.build_and_verify
    phase_one_calls: list[str] = []

    def fail_phase_one_then_pass(*args, **kwargs):
        if not phase_one_calls:
            assert kwargs["slice_id"] == slice_.id
            phase_one_calls.append(kwargs["slice_id"])
            return BuildVerifyOutcome(
                "verify_failed",
                build=RunnerResult(
                    role="build",
                    runner="tests.family_build",
                    returncode=0,
                    values={},
                    raw_output=b"build passed",
                    stderr=b"",
                    duration_s=0.01,
                ),
                verify=RunnerResult(
                    role="verify",
                    runner="tests.family_verify",
                    returncode=1,
                    values={"tests_failed": 1.0},
                    raw_output=b"one failing test",
                    stderr=b"verification failed",
                    duration_s=0.01,
                ),
            )
        return successful_gate(*args, **kwargs)

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(fail_phase_one_then_pass),
    )

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        extra_parameters={"swebench_metadata": {}},
        build_retries=0,
    )

    assert rc == 0
    assert phase_one_calls == [slice_.id]
    assert [call["slice_id"] for call in final_gate_calls] == [
        slice_.id,
        slice_.id,
    ]
    assert (repo / "a.py").read_text(encoding="utf-8") == (
        "value = 'defender final'\n"
    )

    latest = corpus.latest_spec()
    assert latest is not None
    landed, pending = _partition.partition_for_resume(
        corpus,
        tier,
        spec=latest,
    )
    assert pending == ()
    final = landed[slice_.id]
    final_ref = str(hash_record(final))
    lifecycle_matches = []
    for ref in latest.lifecycle_event_refs:
        event = corpus.get_record(ref, as_type=LifecycleEvent)
        if (
            _mutation_journal.mutation_lifecycle_reason_base(event.reason)
            == "tier t0: complete"
        ):
            lifecycle_matches.append((str(ref), event))
    assert len(lifecycle_matches) == 1
    lifecycle_ref, lifecycle = lifecycle_matches[0]
    _settlement_ref, payload, operations = (
        _mutation_journal._validate_mutation_lifecycle_event(
            corpus,
            latest,
            lifecycle_ref,
            lifecycle,
        )
    )
    assert payload["implementation_refs"] == [final_ref]
    assert len(operations) == 2
    by_slice = {
        str(operation["slice_id"]): operation
        for operation in operations.values()
    }
    assert set(by_slice) == {slice_.id, "t0__post_breach"}
    assert by_slice[slice_.id]["implementation_refs"] == []
    assert by_slice["t0__post_breach"]["implementation_refs"] == [
        final_ref
    ]
    deferred_transaction = str(by_slice[slice_.id]["transaction_id"])
    post_breach_transaction = str(
        by_slice["t0__post_breach"]["transaction_id"]
    )
    assert payload["family_parents"] == {
        deferred_transaction: None,
        post_breach_transaction: deferred_transaction,
    }
    assert _mutation_journal.discover_mutation_journals(
        corpus,
        workspace=repo,
    ) == ()

    before_reap = (repo / "a.py").read_bytes()
    report = reap_orphaned_dirt(corpus, repo)
    assert report.failures == ()
    assert report.mutation_journals_recovered == ()
    assert report.mutation_journals_preserved == ()
    assert (repo / "a.py").read_bytes() == before_reap


def test_build_only_slice_runs_verify_for_final_post_breach_binding(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import breach as breach_workflow

    runner = tmp_path / "final_gate_runner.py"
    marker = tmp_path / "final_gate_roles.txt"
    runner.write_text(
        "import json, os, sys\n"
        "cfg = json.loads(sys.stdin.read())\n"
        "role = (cfg.get('parameters') or {}).get('role')\n"
        "with open(os.environ['FINAL_GATE_MARKER'], 'a') as stream:\n"
        "    stream.write(str(role) + '\\n')\n"
        "sys.stdout.write(json.dumps({'values': {'returncode': 0.0}}))\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("FINAL_GATE_MARKER", str(marker))
    pythonpath = str(tmp_path)
    if os.environ.get("PYTHONPATH"):
        pythonpath += os.pathsep + os.environ["PYTHONPATH"]
    monkeypatch.setenv("PYTHONPATH", pythonpath)
    trusted_runner_has_capability = (
        breach_workflow.trusted_runner_has_capability
    )
    monkeypatch.setattr(
        breach_workflow,
        "trusted_runner_has_capability",
        lambda candidate, capability: (
            candidate == "final_gate_runner"
            or trusted_runner_has_capability(candidate, capability)
        ),
    )

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        verify_mode="build_only",
        runners={
            "build": "final_gate_runner",
            "verify": "final_gate_runner",
        },
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus)

    assert _run_tier(repo, corpus, tier, skip_build=True) == 0
    assert marker.read_text(encoding="utf-8").splitlines() == [
        "build", "verify", "build", "verify",
    ]


def test_failed_final_gate_does_not_supersede_prior_plan_success(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows._build_verify import BuildVerifyOutcome

    repo, corpus, tier, slice_ = _setup(tmp_path)
    initial_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(
            lambda *args, **kwargs: BuildVerifyOutcome(
                "verify_failed", build=None, verify=None,
            )
        ),
    )

    assert _run_tier(repo, corpus, tier, skip_build=True) == 1
    assert (repo / "a.py").read_text() == "value = 'initial implementation'\n"
    assert not (repo / "tests" / "test_breach.py").exists()
    latest = corpus.latest_spec()
    final_plan_refs = tuple(
        ref for ref in latest.implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    assert final_plan_refs == initial_plan_refs


def test_failed_shipping_gate_does_not_publish_adversarial_postimage(
    tmp_path: Path,
    monkeypatch,
):
    """The restored workspace must pass after the adversarial test is gone."""

    from crucible.workflows import tier as tier_workflow
    from crucible.workflows._build_verify import BuildVerifyOutcome

    repo, corpus, tier, slice_ = _setup(tmp_path)
    initial_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    gate_calls = []

    def _gate(*args, **kwargs):  # noqa: ARG001
        gate_calls.append(kwargs["slice_id"])
        classification = "success" if len(gate_calls) == 1 else "verify_failed"
        return BuildVerifyOutcome(classification, build=None, verify=None)

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_gate),
    )

    assert _run_tier(repo, corpus, tier, skip_build=True) == 1
    assert gate_calls == [slice_.id, slice_.id]
    assert (repo / "a.py").read_text() == "value = 'initial implementation'\n"
    assert not (repo / "tests" / "test_breach.py").exists()
    final_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    assert final_plan_refs == initial_plan_refs


@pytest.mark.parametrize("candidate_kind", ("tracked_same_inode", "new_file"))
def test_post_cleanup_candidate_substitution_is_rejected_before_shipping(
    tmp_path: Path,
    monkeypatch,
    candidate_kind: str,
):
    from crucible.workflows import _mutation_journal

    creates_only = candidate_kind == "new_file"
    repo, corpus, tier, slice_ = _setup(tmp_path, creates_only=creates_only)
    target = repo / ("new.py" if creates_only else "a.py")
    initial_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    initial_bytes = target.read_bytes()
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    if creates_only:
        _install_accepted_breach(
            monkeypatch,
            repo,
            corpus,
            candidate_mutation=lambda: target.write_text(
                "value = 'reviewed new candidate'\n",
                encoding="utf-8",
            ),
            candidate_scope=("new.py",),
        )
    else:
        _install_accepted_breach(monkeypatch, repo, corpus)
    gate_calls = _install_successful_final_gate(monkeypatch)
    original_restore = _mutation_journal.WorkspaceMutationJournal.restore

    def restore_then_substitute(self, *args, **kwargs):
        restored = original_restore(self, *args, **kwargs)
        if (
            restored
            and self.slice_id == "t0__breach_test"
            and kwargs.get("full") is False
        ):
            before = target.stat()
            target.write_text(
                "value = 'substituted after cleanup'\n",
                encoding="utf-8",
            )
            after = target.stat()
            assert (after.st_dev, after.st_ino) == (
                before.st_dev,
                before.st_ino,
            )
        return restored

    monkeypatch.setattr(
        _mutation_journal.WorkspaceMutationJournal,
        "restore",
        restore_then_substitute,
    )

    assert _run_tier(repo, corpus, tier, skip_build=True) == 1
    assert [call["slice_id"] for call in gate_calls] == [slice_.id]
    assert target.read_bytes() == initial_bytes
    assert not (repo / "tests" / "test_breach.py").exists()
    final_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    assert final_plan_refs == initial_plan_refs
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["error_kind"] == (
        "breach_test_cleanup_changed_candidate"
    )


def test_shipping_journal_registration_substitution_is_rejected_before_gate(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import _mutation_journal

    repo, corpus, tier, slice_ = _setup(tmp_path)
    initial_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    initial_bytes = (repo / "a.py").read_bytes()
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    gate_calls = _install_successful_final_gate(monkeypatch)
    original_begin = _mutation_journal.WorkspaceMutationJournal.begin

    def begin_then_substitute(cls, **kwargs):  # noqa: ARG001
        journal = original_begin(**kwargs)
        if kwargs["slice_id"] == "t0__shipping_gate":
            target = repo / "a.py"
            before = target.stat()
            target.write_text(
                "value = 'substituted during shipping setup'\n",
                encoding="utf-8",
            )
            after = target.stat()
            assert (after.st_dev, after.st_ino) == (
                before.st_dev,
                before.st_ino,
            )
        return journal

    monkeypatch.setattr(
        _mutation_journal.WorkspaceMutationJournal,
        "begin",
        classmethod(begin_then_substitute),
    )

    assert _run_tier(repo, corpus, tier, skip_build=True) == 1
    assert [call["slice_id"] for call in gate_calls] == [slice_.id]
    assert (repo / "a.py").read_bytes() == initial_bytes
    assert not (repo / "tests" / "test_breach.py").exists()
    final_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    assert final_plan_refs == initial_plan_refs
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["error_kind"] == (
        "breach_test_cleanup_changed_candidate"
    )


def test_post_reproof_xattr_substitution_is_rejected_before_shipping_gate(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import _mutation_journal

    repo, corpus, tier, slice_ = _setup(tmp_path)
    target = repo / "a.py"
    try:
        os.setxattr(target, "user.crucible_probe", b"probe")
        os.removexattr(target, "user.crucible_probe")
    except OSError as exc:
        if exc.errno in {errno.ENOTSUP, errno.EOPNOTSUPP}:
            pytest.skip("filesystem does not support user xattrs")
        raise
    initial_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    initial_bytes = target.read_bytes()
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    gate_calls = _install_successful_final_gate(monkeypatch)
    journal_type = _mutation_journal.WorkspaceMutationJournal
    original_reprove = (
        journal_type.reprove_consumed_active_parent_postimage_handoff
    )

    def reprove_then_substitute(self, handoff):
        original_reprove(self, handoff)
        os.setxattr(target, "user.crucible_probe", b"post-reproof")

    monkeypatch.setattr(
        journal_type,
        "reprove_consumed_active_parent_postimage_handoff",
        reprove_then_substitute,
    )

    assert _run_tier(repo, corpus, tier, skip_build=True) == 1
    assert [call["slice_id"] for call in gate_calls] == [slice_.id]
    assert target.read_bytes() == initial_bytes
    assert "user.crucible_probe" not in os.listxattr(target)
    assert not (repo / "tests" / "test_breach.py").exists()
    final_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    assert final_plan_refs == initial_plan_refs
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["error_kind"] == (
        "breach_test_cleanup_changed_candidate"
    )


@pytest.mark.parametrize("metadata_drift", ("xattr", "nonexec_mode"))
def test_post_first_reproof_new_path_metadata_drift_is_rejected_before_shipping(
    tmp_path: Path,
    monkeypatch,
    metadata_drift: str,
):
    from crucible.workflows import _mutation_journal

    repo, corpus, tier, slice_ = _setup(tmp_path, creates_only=True)
    target = repo / "new.py"
    if metadata_drift == "xattr":
        try:
            os.setxattr(target, "user.crucible_probe", b"probe")
            os.removexattr(target, "user.crucible_probe")
        except OSError as exc:
            if exc.errno in {errno.ENOTSUP, errno.EOPNOTSUPP}:
                pytest.skip("filesystem does not support user xattrs")
            raise
    initial_bytes = target.read_bytes()
    initial_mode = stat.S_IMODE(target.stat().st_mode)
    initial_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        candidate_mutation=lambda: target.write_text(
            "value = 'reviewed new candidate'\n",
            encoding="utf-8",
        ),
        candidate_scope=("new.py",),
    )
    gate_calls = _install_successful_final_gate(monkeypatch)
    journal_type = _mutation_journal.WorkspaceMutationJournal
    original_reprove = (
        journal_type.reprove_consumed_active_parent_postimage_handoff
    )
    reproof_attempts = 0

    def first_reproof_then_drift(self, handoff):
        nonlocal reproof_attempts
        reproof_attempts += 1
        original_reprove(self, handoff)
        if reproof_attempts != 1:
            return
        if metadata_drift == "xattr":
            os.setxattr(target, "user.crucible_probe", b"post-first-proof")
        else:
            changed_mode = 0o600 if initial_mode != 0o600 else 0o644
            target.chmod(changed_mode)

    monkeypatch.setattr(
        journal_type,
        "reprove_consumed_active_parent_postimage_handoff",
        first_reproof_then_drift,
    )

    assert _run_tier(repo, corpus, tier, skip_build=True) == 1
    assert reproof_attempts == 2
    assert [call["slice_id"] for call in gate_calls] == [slice_.id]
    assert target.read_bytes() == initial_bytes
    assert stat.S_IMODE(target.stat().st_mode) == initial_mode
    if metadata_drift == "xattr":
        assert "user.crucible_probe" not in os.listxattr(target)
    assert not (repo / "tests" / "test_breach.py").exists()
    final_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    assert final_plan_refs == initial_plan_refs
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["error_kind"] == (
        "breach_test_cleanup_changed_candidate"
    )


def test_empty_scoped_shipping_postimage_is_rejected_and_rolled_back(
    tmp_path: Path,
    monkeypatch,
):
    """A final binding cannot turn a promised edit into resumable no-op."""

    repo, corpus, tier, slice_ = _setup(tmp_path, creates_only=True)
    initial_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        remove_plan_path="new.py",
    )
    gate_calls = _install_successful_final_gate(monkeypatch)

    assert _run_tier(repo, corpus, tier, skip_build=True) == 1
    assert [call["slice_id"] for call in gate_calls] == [
        slice_.id, slice_.id,
    ]
    assert (repo / "new.py").read_text() == "value = 'initial implementation'\n"
    assert not (repo / "tests" / "test_breach.py").exists()

    latest = corpus.latest_spec()
    final_plan_refs = tuple(
        ref for ref in latest.implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    assert final_plan_refs == initial_plan_refs
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["status"] == "final_binding_failed"
    assert summary["phase_5_final_bindings"] == []


def test_review_retry_success_is_not_published_when_final_gate_later_fails(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows._build_verify import BuildVerifyOutcome

    repo, corpus, tier, slice_ = _setup(tmp_path)
    initial_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    backend = _ReviewRetryBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(
            lambda *args, **kwargs: BuildVerifyOutcome(
                "verify_failed", build=None, verify=None,
            )
        ),
    )

    with (repo / "a.py").open("rb") as pinned_preimage:
        pinned_identity = (
            os.fstat(pinned_preimage.fileno()).st_dev,
            os.fstat(pinned_preimage.fileno()).st_ino,
        )
        assert (
            _run_tier(
                repo,
                corpus,
                tier,
                skip_build=True,
                skip_review=False,
                review_policy=ReviewPolicy(
                    rubrics=("tier_completeness",),
                    retry_budget=1,
                ),
            )
            == 1
        )
        live = (repo / "a.py").stat()
        assert (live.st_dev, live.st_ino) != pinned_identity
        assert backend.review_calls == 2
        assert backend.implement_calls == 1
        assert (repo / "a.py").read_text() == (
            "value = 'initial implementation'\n"
        )
        assert not (repo / "tests" / "test_breach.py").exists()

    latest = corpus.latest_spec()
    final_plan_refs = tuple(
        ref for ref in latest.implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    assert final_plan_refs == initial_plan_refs


def test_review_retry_success_is_bound_only_by_final_atomic_acceptance(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, slice_ = _setup(tmp_path)
    initial_identity = (repo / "a.py").stat().st_ino
    backend = _AtomicReviewRetryBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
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
        ),
    ) == 0
    assert backend.review_calls == 2
    assert backend.implement_calls == 1
    assert (repo / "a.py").stat().st_ino != initial_identity
    landed, pending = _partition.partition_for_resume(
        corpus,
        tier,
        spec=corpus.latest_spec(),
    )
    assert pending == ()
    final = landed[slice_.id]
    assert "tier_final_workspace_binding" in final.artifacts
    assert b"successful review retry" in corpus.get_artifact(final.diff_ref)


def test_rejected_post_breach_retry_can_land_exact_reviewed_preimage(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, slice_ = _setup(tmp_path)
    initial_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    backend = _FallbackReviewBackend(repo)
    from crucible.workflows import tier as tier_mod

    strict_review = tier_mod.review
    review_chunk_chars = []

    def recording_review(*args, **kwargs):
        review_chunk_chars.append(kwargs.get("chunk_chars"))
        return strict_review(*args, **kwargs)

    monkeypatch.setattr(tier_mod, "review", recording_review)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    gate_calls = _install_successful_final_gate(
        monkeypatch,
        on_gate=lambda call: (
            (repo / "a.py").read_text(encoding="utf-8"),
            (repo / "tests" / "test_breach.py").exists(),
        ),
    )

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
    ) == 0

    assert backend.review_calls == 3
    assert review_chunk_chars == [80_000] * 3
    assert backend.implement_calls == 1
    assert [call["slice_id"] for call in gate_calls] == [slice_.id]
    assert (repo / "a.py").read_text(encoding="utf-8") == (
        "value = 'initial implementation'\n"
    )
    assert not (repo / "tests" / "test_breach.py").exists()
    latest = corpus.latest_spec()
    final_plan_refs = tuple(
        ref for ref in latest.implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    assert final_plan_refs == initial_plan_refs
    run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((run / "summary.json").read_text())
    fallback = summary["phase_4_pre_breach_fallback"]
    assert fallback["status"] == "landed"
    assert fallback["digest_verified"] is True
    assert fallback["recorded_sha256"] == fallback["restored_sha256"]
    fallback_reviews = [
        item for item in summary["phase_4_reviews"]
        if item.get("candidate") == "pre_breach_fallback"
    ]
    assert len(fallback_reviews) == 1
    assert fallback_reviews[0]["passed"] is True
    assert not list(run.glob("**/manifest.json"))


def test_rejected_pre_breach_fallback_review_remains_fail_closed(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, _slice = _setup(tmp_path)
    backend = _AlwaysRejectReviewBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    gate_calls = _install_successful_final_gate(monkeypatch)

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
    ) == 3

    assert backend.review_calls == 3
    assert backend.implement_calls == 1
    assert gate_calls == []
    assert (repo / "a.py").read_text(encoding="utf-8") == (
        "value = 'initial implementation'\n"
    )
    assert not (repo / "tests" / "test_breach.py").exists()
    run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((run / "summary.json").read_text())
    assert summary["status"] == "review_failed"
    fallback = summary["phase_4_pre_breach_fallback"]
    assert fallback["status"] == "review_failed"
    assert fallback["digest_verified"] is True


def test_pre_breach_fallback_is_ineligible_with_admitted_attack(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, _slice = _setup(tmp_path)
    backend = _FallbackReviewBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        admitted_attack_ids=("defender_regression",),
    )
    gate_calls = _install_successful_final_gate(monkeypatch)

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
    ) == 3

    assert backend.review_calls == 2
    assert backend.implement_calls == 1
    assert gate_calls == []
    assert (repo / "a.py").read_text(encoding="utf-8") == (
        "value = 'initial implementation'\n"
    )
    assert not (repo / "tests" / "test_breach.py").exists()
    run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((run / "summary.json").read_text())
    assert summary["status"] == "review_failed"
    assert "phase_4_pre_breach_fallback" not in summary


def test_pre_breach_fallback_digest_mismatch_is_terminal(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow

    repo, corpus, tier, _slice = _setup(tmp_path)
    backend = _FallbackReviewBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    digests = iter(("a" * 64, "b" * 64))
    monkeypatch.setattr(
        tier_workflow,
        "_diff_sha256",
        lambda _diff: next(digests),
    )
    gate_calls = _install_successful_final_gate(monkeypatch)

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
    ) == 1

    assert backend.review_calls == 2
    assert backend.implement_calls == 1
    assert gate_calls == []
    assert (repo / "a.py").read_text(encoding="utf-8") == (
        "value = 'initial implementation'\n"
    )
    run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((run / "summary.json").read_text())
    assert summary["status"] == "final_binding_failed"
    fallback = summary["phase_4_pre_breach_fallback"]
    assert fallback["status"] == "digest_mismatch"
    assert fallback["digest_verified"] is False


def test_pre_breach_fallback_review_infrastructure_failure_is_terminal(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, _slice = _setup(tmp_path)
    backend = _FallbackInfrastructureFailureBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    gate_calls = _install_successful_final_gate(monkeypatch)

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
    ) == 3

    # Two semantic reviews plus the initial malformed fallback response and
    # the configured default number of strict-response recovery calls.
    assert backend.review_calls == (
        3 + _DEFAULT_TIER_RESPONSE_RETRY_BUDGET
    )
    assert backend.implement_calls == 1
    assert gate_calls == []
    assert (repo / "a.py").read_text(encoding="utf-8") == (
        "value = 'initial implementation'\n"
    )
    run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((run / "summary.json").read_text())
    fallback = summary["phase_4_pre_breach_fallback"]
    assert fallback["status"] == "review_failed"
    assert fallback["infrastructure_failure"] is True
    # A lost fallback reviewer keeps the tier status of the review it
    # replaced, and the summary does not name a review without a verdict.
    assert summary["status"] == "review_failed"
    assert "phase_4_review_inconclusive" not in summary


def test_post_breach_review_amendment_reproves_admitted_attacks(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows._build_verify import (
        BuildVerifyOutcome,
        RunnerResult,
    )

    repo, corpus, tier, slice_ = _setup(tmp_path)
    backend = _ReviewRetryBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        admitted_attack_ids=("defender_regression",),
    )
    calls: list[tuple[str, dict | None]] = []

    def _gate(*args, **kwargs):  # noqa: ARG001
        parameters = kwargs.get("extra_parameters")
        calls.append((kwargs["slice_id"], parameters))
        if parameters and parameters.get("breach_observations") is True:
            assert parameters["breach_observations"] is True
            assert parameters["breach_test_file"] == "tests/test_breach.py"
            assert parameters["breach_attack_ids"] == [
                "defender_regression"
            ]
            result = RunnerResult(
                role="verify",
                runner="test.runner",
                returncode=0,
                values={"returncode": 0.0},
                raw_output=json.dumps({
                    "test_observations": [{
                        "language": "python",
                        "id": (
                            "tests/test_breach.py::"
                            "test_defender_regression"
                        ),
                        "status": "passed",
                        "line": (
                            "tests/test_breach.py::"
                            "test_defender_regression"
                        ),
                    }],
                }).encode(),
                stderr=b"",
                duration_s=0.0,
            )
            return BuildVerifyOutcome(
                "success", build=None, verify=result
            )
        assert not parameters or "breach_observations" not in parameters
        return BuildVerifyOutcome("success", build=None, verify=None)

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_gate),
    )

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
    ) == 0
    assert [slice_id for slice_id, _parameters in calls] == [
        slice_.id, slice_.id,
    ]
    run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((run / "summary.json").read_text())
    reproof = summary["phase_5_breach_obligation_reproof"]
    assert reproof["required"] is True
    assert reproof["passed"] is True
    assert reproof["attack_ids"] == ["defender_regression"]
    landed, pending = _partition.partition_for_resume(
        corpus,
        tier,
        spec=corpus.latest_spec(),
    )
    assert pending == ()
    assert b"successful review retry" in corpus.get_artifact(
        landed[slice_.id].diff_ref
    )


def test_conflict_reconciliation_at_prebreach_digest_still_reproves_attacks(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows._build_verify import (
        BuildVerifyOutcome,
        RunnerResult,
    )

    clause = "Remove PublicSymbol from the public export."
    repo, corpus, tier, _slice = _setup(
        tmp_path,
        intent=f"Change conversion behavior. {clause} Preserve behavior.",
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        admitted_attack_ids=("defender_regression",),
    )

    class Backend(_UnusedBackend):
        name = "conflict-reproof"
        model = "stub"

        def __init__(self):
            self.calls = 0

        def invoke(self, invocation):  # noqa: ARG002
            self.calls += 1
            (repo / "a.py").write_text(
                (
                    "value = 'retry removed PublicSymbol'\n"
                    if self.calls == 1
                    else "value = 'initial implementation'\n"
                ),
                encoding="utf-8",
            )
            return InvocationResult(
                final_message="implemented",
                transcript=(),
                usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
                stop_reason="end_turn",
                completeness=_COMPLETE_EXECUTION,
                execution_trace=_COMPLETE_TRACE,
            )

    backend = Backend()
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    rubric_calls = {"diff_scope": 0, "tier_completeness": 0}

    def _verdict(rubric, artifact, decision, findings):
        artifact_bytes = (
            artifact if isinstance(artifact, bytes)
            else corpus.get_artifact(ContentHash(str(artifact)))
        )
        return Verdict(
            rubric=rubric,
            decision=decision,
            findings=tuple(findings),
            artifact_ref=corpus.put_artifact(
                artifact_bytes,
                kind="analysis_inputs",
                name_hint=f"{rubric}.json",
            ),
            artifact_commit=None,
            reasoning="deterministic conflict test",
            coverage=ReviewCoverage(
                complete=True,
                sources_reviewed=("artifact",),
                omissions=(),
            ),
            backend_name="stub",
            transcript_ref=None,
            cost_usd=0.0,
            execution=None,
        )

    def _review(artifact, rubric, **kwargs):  # noqa: ARG001
        if rubric.name == "review_conflict_authority":
            packet = json.loads(artifact.decode("utf-8"))["packet"]
            gate_excerpt = "ImportError: PublicSymbol is required"
            authority_findings = (
                Finding(
                    id="review_conflict_000",
                    severity="Low",
                    category="actionable",
                    evidence=(Evidence(
                        source_id="artifact",
                        kind="review_finding",
                        location="finding:review_conflict_000",
                        excerpt="defender final",
                    ),),
                    suggested_action=None,
                    source="llm",
                    criterion_id="review_conflict_authority",
                    confidence=0.99,
                    disposition="addressed",
                ),
                Finding(
                    id="review_conflict_001",
                    severity="Low",
                    category="verification_conflict",
                    evidence=(
                        Evidence(
                            source_id="artifact",
                            kind="review_finding",
                            location="finding:review_conflict_001",
                            excerpt=clause,
                        ),
                        Evidence(
                            source_id="artifact",
                            kind="slice_directive",
                            location="slice:plan_slice",
                            excerpt=clause,
                        ),
                        Evidence(
                            source_id="artifact",
                            kind="gate_diagnostic",
                            location="gate:0",
                            excerpt=gate_excerpt,
                        ),
                    ),
                    suggested_action=None,
                    source="llm",
                    criterion_id="review_conflict_authority",
                    confidence=0.99,
                    disposition="dismissed",
                ),
            )
            assert packet["gate_rejections"][0]["diagnostic"][
                "stdout"
            ] == gate_excerpt
            return _verdict(
                rubric.name, artifact, "pass", authority_findings
            )
        rubric_calls[rubric.name] += 1
        if rubric_calls[rubric.name] > 1:
            return _verdict(rubric.name, artifact, "pass", ())
        if rubric.name == "diff_scope":
            finding = Finding(
                id="defender-drift",
                severity="Medium",
                category="incidental_change",
                evidence=(Evidence(
                    source_id="artifact",
                    kind="diff_change",
                    location="a.py",
                    excerpt="defender final",
                ),),
                suggested_action="restore the plan candidate",
                source="llm",
                criterion_id="incidental_changes",
                confidence=0.99,
                disposition="confirmed",
            )
        else:
            finding = Finding(
                id="remove-public-symbol",
                severity="Medium",
                category="partial_delivery",
                evidence=(Evidence(
                    source_id="artifact",
                    kind="slice_directive",
                    location="plan_slice",
                    excerpt=clause,
                ),),
                suggested_action="remove PublicSymbol",
                source="llm",
                criterion_id="slice_delivery",
                confidence=0.99,
                disposition="confirmed",
            )
        return _verdict(rubric.name, artifact, "revise", (finding,))

    monkeypatch.setattr(tier_workflow, "review", _review)
    gate_calls = []

    def _gate(*args, **kwargs):  # noqa: ARG001
        gate_calls.append(kwargs)
        if len(gate_calls) == 1:
            failed = RunnerResult(
                role="verify",
                runner="test.runner",
                returncode=1,
                values={},
                raw_output=b"ImportError: PublicSymbol is required",
                stderr=b"",
                duration_s=0.0,
            )
            return BuildVerifyOutcome(
                "verify_failed", build=None, verify=failed
            )
        if len(gate_calls) == 3:
            assert (repo / "tests" / "test_breach.py").is_file()
        return BuildVerifyOutcome("success", build=None, verify=None)

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_gate),
    )

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("diff_scope", "tier_completeness"),
            retry_budget=1,
        ),
    ) == 1

    assert backend.calls == 2
    assert [call["slice_id"] for call in gate_calls] == [
        "plan_slice", "plan_slice", "plan_slice",
    ]
    final_parameters = gate_calls[-1]["extra_parameters"]
    assert final_parameters["breach_test_file"] == "tests/test_breach.py"
    assert final_parameters["breach_attack_ids"] == [
        "defender_regression"
    ]
    run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((run / "summary.json").read_text())
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["reconciliation_sha256"] == (
        summary["phase_3_pre_breach_candidate"]["sha256"]
    )
    reproof = summary["phase_5_breach_obligation_reproof"]
    assert reproof["required"] is True
    assert reproof["passed"] is False
    assert summary["status"] == "final_binding_failed"
    assert (repo / "a.py").read_text(encoding="utf-8") == (
        "value = 'initial implementation'\n"
    )


def test_failed_post_review_breach_reproof_is_terminal_and_restores(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows._build_verify import (
        BuildVerifyOutcome,
        RunnerResult,
    )

    repo, corpus, tier, _slice = _setup(tmp_path)
    backend = _ReviewRetryBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        admitted_attack_ids=("defender_regression",),
    )

    def _gate(*args, **kwargs):  # noqa: ARG001
        result = RunnerResult(
            role="verify",
            runner="test.runner",
            returncode=0,
            values={"returncode": 0.0},
            raw_output=json.dumps({
                "test_observations": [{
                    "language": "python",
                    "id": "tests/test_breach.py::test_defender_regression",
                    "status": "failed",
                    "line": "tests/test_breach.py::test_defender_regression",
                }],
            }).encode(),
            stderr=b"",
            duration_s=0.0,
        )
        return BuildVerifyOutcome("success", build=None, verify=result)

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(_gate),
    )

    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
    ) == 1
    assert (repo / "a.py").read_text(encoding="utf-8") == (
        "value = 'initial implementation'\n"
    )
    assert not (repo / "tests" / "test_breach.py").exists()
    run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((run / "summary.json").read_text())
    assert summary["status"] == "final_binding_failed"
    reproof = summary["phase_5_breach_obligation_reproof"]
    assert reproof["required"] is True
    assert reproof["passed"] is False
    assert reproof["status"] == "conflict"


def test_unchanged_plan_postimage_is_still_gated_but_not_superseded(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, slice_ = _setup(tmp_path)
    initial_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        final_value="initial implementation",
    )

    gate_calls = _install_successful_final_gate(
        monkeypatch,
        on_gate=lambda call: (
            (repo / "tests" / "test_breach.py").read_bytes()
            if (repo / "tests" / "test_breach.py").exists()
            else None
        ),
    )

    assert _run_tier(repo, corpus, tier, skip_build=True) == 0
    assert [call["slice_id"] for call in gate_calls] == [
        slice_.id, slice_.id,
    ]
    assert all(
        call["slice_directive"].slice_id == slice_.id for call in gate_calls
    )
    assert not (repo / "tests" / "test_breach.py").exists()
    latest = corpus.latest_spec()
    final_plan_refs = tuple(
        ref for ref in latest.implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    assert final_plan_refs == initial_plan_refs
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert summary["phase_5_final_bindings"] == [{
        "slice_id": slice_.id,
        "classification": "unchanged_plan_postimage",
        "attached": False,
    }]


def test_no_attacks_status_after_mutation_still_runs_final_gate_and_binds(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, slice_ = _setup(tmp_path)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        final_value="mutation before no attacks",
        status="no_attacks",
    )
    gate_calls = _install_successful_final_gate(
        monkeypatch,
        on_gate=lambda call: (
            (repo / "tests" / "test_breach.py").read_bytes()
            if (repo / "tests" / "test_breach.py").exists()
            else None
        ),
    )

    assert _run_tier(repo, corpus, tier, skip_build=True) == 0
    assert [call["slice_id"] for call in gate_calls] == [
        slice_.id, slice_.id,
    ]
    assert not (repo / "tests" / "test_breach.py").exists()
    landed, pending = _partition.partition_for_resume(
        corpus,
        tier,
        spec=corpus.latest_spec(),
    )
    assert pending == ()
    final_diff = corpus.get_artifact(landed[slice_.id].diff_ref)
    assert b"mutation before no attacks" in final_diff


def test_preexisting_breach_test_is_restored_exactly_after_final_gate(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, slice_ = _setup(tmp_path)
    breach_test = repo / "tests" / "test_breach.py"
    breach_test.parent.mkdir(parents=True)
    original = b"# local user test\ndef test_local():\n    assert True\n"
    breach_test.write_bytes(original)
    breach_test.chmod(0o640)
    original_mode = breach_test.stat().st_mode
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus)

    observed = []

    def _assert_correct_test_reaches_each_gate(call) -> None:
        observed.append((call["slice_id"], breach_test.read_bytes()))
        if len(observed) == 1:
            assert b"adversarial test survives final gate" in observed[-1][1]
        else:
            assert observed[-1][1] == original

    _install_successful_final_gate(
        monkeypatch,
        on_gate=_assert_correct_test_reaches_each_gate,
    )

    assert _run_tier(repo, corpus, tier, skip_build=True) == 0
    assert [slice_id for slice_id, _contents in observed] == [
        slice_.id, slice_.id,
    ]
    assert observed == [
        (
            slice_.id,
            b"def test_defender_regression():\n"
            b"    assert 'adversarial test survives final gate'\n",
        ),
        (slice_.id, original),
    ]
    assert breach_test.read_bytes() == original
    assert breach_test.stat().st_mode == original_mode


def test_plan_owned_breach_test_remains_and_is_bound_after_final_gate(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, slice_ = _setup(
        tmp_path,
        plan_owns_breach_test=True,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    _install_successful_final_gate(
        monkeypatch,
        on_gate=lambda call: (repo / "tests/test_breach.py").read_bytes(),
    )

    assert _run_tier(repo, corpus, tier, skip_build=True) == 0
    breach_test = repo / "tests/test_breach.py"
    assert breach_test.is_file()
    landed, pending = _partition.partition_for_resume(
        corpus,
        tier,
        spec=corpus.latest_spec(),
    )
    assert pending == ()
    final = landed[slice_.id]
    assert "tests/test_breach.py" in final.files_modified
    assert b"test_defender_regression" in corpus.get_artifact(final.diff_ref)


def test_concurrent_spec_change_rejects_atomic_binding_and_restores_workspace(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, tier, slice_ = _setup(tmp_path)
    initial_plan_refs = tuple(
        ref for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    _install_successful_final_gate(monkeypatch)

    original_commit = Corpus.commit
    race_injected = False

    def _racing_commit(self, **kwargs):
        nonlocal race_injected
        if (
            not race_injected
            and kwargs.get("transform") is not None
            and kwargs.get("lifecycle_event_factory") is not None
        ):
            race_injected = True
            original_commit(
                self,
                lifecycle_event_factory=lambda affected_version: (
                    LifecycleEvent(
                        kind="abandoned",
                        reason="concurrent writer",
                        affected_versions=(affected_version,),
                        execution=exec_ctx_now("concurrent_test"),
                    )
                ),
            )
        return original_commit(self, **kwargs)

    monkeypatch.setattr(Corpus, "commit", _racing_commit)

    assert _run_tier(repo, corpus, tier, skip_build=True) == 1
    assert race_injected
    assert (repo / "a.py").read_text() == "value = 'initial implementation'\n"
    assert not (repo / "tests" / "test_breach.py").exists()

    latest = corpus.latest_spec()
    final_plan_refs = tuple(
        ref for ref in latest.implementation_refs
        if corpus.get_record(ref, as_type=Implementation).slice_id == slice_.id
    )
    assert final_plan_refs == initial_plan_refs
    lifecycle_reasons = {
        corpus.get_record(ref, as_type=LifecycleEvent).reason
        for ref in latest.lifecycle_event_refs
    }
    assert "concurrent writer" in lifecycle_reasons
    assert "tier t0: complete" not in lifecycle_reasons


def test_final_and_shipping_gates_accept_recorded_rewrites_after_breach(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import _mutation_journal as journals

    fixture = "data/fixture.txt"
    repo, corpus, tier, slice_ = _setup(
        tmp_path,
        base_files={fixture: b"fixture baseline\n"},
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )

    def _rewrite_fixture() -> None:
        # What a test suite that regenerates its fixtures does: the same
        # bytes and mode on a new inode.
        path = repo / fixture
        stage = path.with_name(".fixture.txt.stage")
        stage.write_bytes(path.read_bytes())
        stage.chmod(stat.S_IMODE(path.stat().st_mode))
        os.replace(stage, path)

    def _breach_writes() -> None:
        (repo / "a.py").write_text("value = 'defender final'\n")
        _rewrite_fixture()

    _install_accepted_breach(
        monkeypatch,
        repo,
        corpus,
        candidate_mutation=_breach_writes,
    )
    final_gate_calls = _install_successful_final_gate(
        monkeypatch,
        on_gate=lambda _call: _rewrite_fixture(),
    )
    begin = journals.WorkspaceMutationJournal.begin
    records: list[tuple[str, frozenset[str]]] = []

    def _spy(*args, **kwargs):
        journal = begin(*args, **kwargs)
        records.append(
            (journal.slice_id, journal._recorded_tracked_rewrite_set())
        )
        return journal

    monkeypatch.setattr(
        journals.WorkspaceMutationJournal,
        "begin",
        staticmethod(_spy),
    )

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        extra_parameters={
            "deepswe_metadata": {
                "language": "python",
                journals.GATE_REWRITTEN_PATHS_KEY: (
                    journals.gate_rewritten_paths_evidence(
                        (fixture,),
                        file_bytes=17,
                    )
                ),
            },
        },
    )

    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert rc == 0, summary
    # The final gate and the shipping gate both rewrote the fixture.
    assert [call["slice_id"] for call in final_gate_calls] == [
        slice_.id,
        slice_.id,
    ]
    slice_ids = [slice_id for slice_id, _record in records]
    assert any(slice_id.endswith("__post_breach") for slice_id in slice_ids)
    assert any(slice_id.endswith("__final_gate") for slice_id in slice_ids)
    assert any(slice_id.endswith("__shipping_gate") for slice_id in slice_ids)
    assert {record for _slice_id, record in records} == {frozenset({fixture})}
    assert (repo / fixture).read_bytes() == b"fixture baseline\n"
    assert (repo / "a.py").read_text() == "value = 'defender final'\n"
    landed, pending = _partition.partition_for_resume(
        corpus, tier, spec=corpus.latest_spec(),
    )
    assert pending == ()
    assert landed[slice_.id].classification == "success"


def test_cumulative_gate_accepts_recorded_rewrites(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import _mutation_journal as journals

    fixture = "data/fixture.txt"
    repo, corpus, tier, slice_ = _setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
        base_files={fixture: b"fixture baseline\n"},
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )

    def _rewrite_fixture(_call) -> None:
        path = repo / fixture
        stage = path.with_name(".fixture.txt.stage")
        stage.write_bytes(path.read_bytes())
        stage.chmod(stat.S_IMODE(path.stat().st_mode))
        os.replace(stage, path)

    calls = _install_successful_final_gate(monkeypatch, on_gate=_rewrite_fixture)
    begin = journals.WorkspaceMutationJournal.begin
    records: list[tuple[str, frozenset[str]]] = []

    def _spy(*args, **kwargs):
        journal = begin(*args, **kwargs)
        records.append(
            (journal.slice_id, journal._recorded_tracked_rewrite_set())
        )
        return journal

    monkeypatch.setattr(
        journals.WorkspaceMutationJournal,
        "begin",
        staticmethod(_spy),
    )

    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        breach_policy=BreachPolicy(enabled=False),
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "authoring-container",
                "language": "python",
                journals.GATE_REWRITTEN_PATHS_KEY: (
                    journals.gate_rewritten_paths_evidence(
                        (fixture,),
                        file_bytes=17,
                    )
                ),
            },
        },
    )

    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    assert rc == 0, summary
    assert [call["slice_id"] for call in calls] == [slice_.id]
    assert summary["phase_5_cumulative_verification"]["status"] == "passed"
    assert summary["phase_5_cumulative_verification"]["scope_escapes"] == []
    assert any(
        slice_id.endswith("__cumulative_gate") for slice_id, _record in records
    )
    assert {record for _slice_id, record in records} == {frozenset({fixture})}
    assert (repo / fixture).read_bytes() == b"fixture baseline\n"


# ---------------------------------------------------------------------------
# Review-feedback retry slice gate: the final gate's accepted reference
# ---------------------------------------------------------------------------


_CONTAINER_PARAMETERS = {
    "deepswe_metadata": {
        "container_id": "authoring-container",
        "language": "python",
    },
}


class _SuccessorReviewRetryBackend(_UnusedBackend):
    """Write the successor file; reject the first review and pass the rest."""

    def __init__(self, repo: Path):
        self.repo = repo
        self.review_calls = 0
        self.implement_calls = 0

    def invoke(self, invocation):
        message: object
        if "assay.review.v2" in (getattr(invocation, "system", "") or ""):
            self.review_calls += 1
            revise = self.review_calls == 1
            message = {
                "schema_version": "assay.review.v2",
                "decision": "revise" if revise else "pass",
                "reasoning": (
                    "The first successor candidate is incomplete."
                    if revise else "The successor candidate is complete."
                ),
                "coverage": {
                    "complete": True,
                    "sources_reviewed": ["artifact"],
                    "omissions": [],
                },
                "findings": ([{
                    "id": "successor_incomplete",
                    "criterion_id": "slice_delivery",
                    "severity": "High",
                    "confidence": 0.95,
                    "disposition": "confirmed",
                    "category": "partial_delivery",
                    "targets": [],
                    "evidence": [{
                        "source_id": "artifact",
                        "kind": "diff",
                        "location": "successor.py",
                        "excerpt": "successor attempt 1",
                    }],
                    "proposal": {
                        "action": "Complete the successor value.",
                        "replacement": None,
                    },
                    "attack_spec": None,
                }] if revise else []),
            }
        else:
            self.implement_calls += 1
            (self.repo / "successor.py").write_text(
                f"value = 'successor attempt {self.implement_calls}'\n",
                encoding="utf-8",
            )
            message = "implemented the successor"
        return InvocationResult(
            final_message=(
                json.dumps(message) if isinstance(message, dict) else str(message)
            ),
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )


def _accepted_container_predecessor(tmp_path: Path, monkeypatch):
    """Land t0 in a container tier so t1 receives an accepted reference."""

    repo, corpus, tier, _slice = _setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
        include_successor=True,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_successful_final_gate(monkeypatch)
    assert _run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        breach_policy=BreachPolicy(enabled=False),
        extra_parameters=_CONTAINER_PARAMETERS,
    ) == 0
    successor = next(
        candidate
        for candidate in corpus.latest_spec().tier_dag.tiers
        if candidate.tier_id == "t1"
    )
    return repo, corpus, successor


def _install_retry_gate(monkeypatch, *, retry_outcome=None):
    """Pass every gate, or return ``retry_outcome`` at the second gate.

    The second gate of the successor tier is its review-retry slice gate.
    """

    from crucible.workflows import tier as tier_workflow

    calls = _install_successful_final_gate(monkeypatch)
    succeed = tier_workflow._build_verify.build_and_verify
    failing = _contract_aware_build_verify_stub(
        lambda *_args, **_kwargs: retry_outcome
    )

    def gate(*args, **kwargs):
        if retry_outcome is not None and len(calls) == 1:
            calls.append(kwargs)
            return failing(*args, **kwargs)
        return succeed(*args, **kwargs)

    monkeypatch.setattr(tier_workflow._build_verify, "build_and_verify", gate)
    return calls


def _run_successor_review_retry(repo, corpus, successor, monkeypatch):
    backend = _SuccessorReviewRetryBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    rc = _run_tier(
        repo,
        corpus,
        successor,
        skip_build=False,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
        breach_policy=BreachPolicy(enabled=False),
        extra_parameters=_CONTAINER_PARAMETERS,
    )
    tier_run = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((tier_run / "summary.json").read_text())
    return rc, summary, backend


def _successor_candidate(repo: Path) -> bytes:
    diff, _files, _base = capture_workspace_delta(
        cwd=str(repo),
        path_scope=("successor.py",),
    )
    return diff


def _dev_verify_failure(
    *,
    stdout: bytes,
    values: dict[str, float] | None = None,
    classification: str = "dev_verify_failed",
):
    from crucible.workflows._build_verify import (
        BuildVerifyOutcome,
        RunnerResult,
    )

    result = RunnerResult(
        role="dev_verify",
        runner=_DEEPSWE_DEV_VERIFY_RUNNER,
        returncode=2,
        values=dict(values or {}),
        raw_output=stdout,
        stderr=b"",
        duration_s=0.0,
    )
    return BuildVerifyOutcome(
        classification,
        build=None,
        verify=None,
        dev_verify=result,
    )


@pytest.mark.timeout(300)
def test_review_retry_gate_applies_the_final_gates_accepted_reference(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import _build_verify

    repo, corpus, successor = _accepted_container_predecessor(
        tmp_path,
        monkeypatch,
    )
    spec = corpus.latest_spec()
    reference = _build_verify.accepted_predecessor_verification_reference(
        corpus,
        spec,
        current_tier_id="t1",
    )
    directives = _build_verify.accepted_plan_verification_directives(
        corpus,
        spec,
        current_tier_id="t1",
    )
    assert reference is not None
    calls = _install_retry_gate(monkeypatch)

    rc, summary, backend = _run_successor_review_retry(
        repo, corpus, successor, monkeypatch,
    )

    assert rc == 0, summary
    assert backend.implement_calls == 2
    assert [call["slice_id"] for call in calls[:2]] == [
        "successor_slice",
        "successor_slice",
    ]
    # The Phase-1 slice gate keeps its own surface; the review-retry slice
    # gate receives exactly the final gate's pair.
    assert "accepted_verification_reference" not in calls[0]
    retry_gate = calls[1]
    assert retry_gate["accepted_verification_reference"] == reference
    assert retry_gate["verification_directives"] == directives
    assert calls[2]["accepted_verification_reference"] == reference
    assert calls[2]["verification_directives"] == directives
    assert summary["phase_4_review_retry_gates"] == [{
        "review_attempt": 1,
        "slice_id": "successor_slice",
        "accepted_reference_applied": True,
        "declared_slice_count": len(directives),
        "classification": "success",
    }]


def test_review_retry_gate_rejection_restores_and_reaches_conflict_path(
    tmp_path: Path,
    monkeypatch,
):
    repo, corpus, successor = _accepted_container_predecessor(
        tmp_path,
        monkeypatch,
    )
    calls = _install_retry_gate(
        monkeypatch,
        retry_outcome=_dev_verify_failure(
            stdout=(
                b"declared test file structural failure: 2 tests where 5 "
                b"were accepted"
            ),
        ),
    )

    rc, summary, backend = _run_successor_review_retry(
        repo, corpus, successor, monkeypatch,
    )

    assert rc != 0
    assert backend.implement_calls == 2
    assert calls[1]["accepted_verification_reference"] is not None
    assert summary["phase_4_review_retry_gates"][0]["classification"] == (
        "dev_verify_failed"
    )
    # The rejected retry is restored byte for byte and the exact reviewed
    # candidate reaches the review-conflict authority.
    assert (repo / "successor.py").read_text() == (
        "value = 'successor attempt 1'\n"
    )
    authority = summary["phase_4_review_conflict_authority"]
    assert authority["gate_rejection_count"] == 1
    assert authority["candidate_sha256"] == hashlib.sha256(
        _successor_candidate(repo)
    ).hexdigest()


@pytest.mark.parametrize(
    ("stdout", "values", "classification"),
    [
        # No diagnostic record: nothing executable to bind.
        (b"", {}, "dev_verify_failed"),
        # The runner could not run the declared probes.
        (
            b"declared probe command changed",
            {"dev_verify_infrastructure_unavailable": 1.0},
            "dev_verify_unavailable",
        ),
    ],
)
@pytest.mark.timeout(300)
def test_review_retry_gate_without_bindable_rejection_restores_the_retry(
    tmp_path: Path,
    monkeypatch,
    stdout: bytes,
    values: dict[str, float],
    classification: str,
):
    repo, corpus, successor = _accepted_container_predecessor(
        tmp_path,
        monkeypatch,
    )
    _install_retry_gate(
        monkeypatch,
        retry_outcome=_dev_verify_failure(
            stdout=stdout,
            values=values,
            classification=classification,
        ),
    )

    _rc, summary, backend = _run_successor_review_retry(
        repo, corpus, successor, monkeypatch,
    )

    # Nothing is bound for the authority: the failed retry is restored and
    # today's loop re-reviews the restored candidate.
    assert backend.implement_calls == 2
    assert backend.review_calls == 2
    assert summary["phase_4_review_retry_gates"][0]["classification"] == (
        classification
    )
    assert "phase_4_review_conflict_authority" not in summary
    assert (repo / "successor.py").read_text() == (
        "value = 'successor attempt 1'\n"
    )


def test_review_retry_gate_invalid_authority_ends_before_the_retry(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow

    repo, corpus, successor = _accepted_container_predecessor(
        tmp_path,
        monkeypatch,
    )
    _install_retry_gate(monkeypatch)
    real = tier_workflow._build_verify.accepted_plan_verification_directives

    def directives_then_raise(*args, **kwargs):
        # Setup resolves the authority before the first implementation; the
        # retry gate resolves it again after the successor file exists.
        if (repo / "successor.py").exists():
            raise ValueError("predecessor became partly landed")
        return real(*args, **kwargs)

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "accepted_plan_verification_directives",
        directives_then_raise,
    )

    rc, summary, backend = _run_successor_review_retry(
        repo, corpus, successor, monkeypatch,
    )

    assert rc == 2
    assert summary["error_kind"] == "invalid_cumulative_verification_authority"
    assert backend.implement_calls == 1
    assert backend.review_calls == 1
    assert "phase_4_review_retry_gates" not in summary


def test_review_retry_gate_keywords_follow_the_final_gate_capability(
    monkeypatch,
):
    from types import SimpleNamespace

    from crucible.workflows import tier as tier_workflow

    reference = {"predecessor_surface": {"slices": []}}
    tier = SimpleNamespace(tier_id="t1")
    capable = {"value": True}
    monkeypatch.setattr(
        tier_workflow._build_verify,
        "supports_declared_verification_checkpoints",
        lambda _spec: capable["value"],
    )
    monkeypatch.setattr(
        tier_workflow._build_verify,
        "accepted_plan_verification_directives",
        lambda *_args, **kwargs: ("cumulative", kwargs["current_tier_id"]),
    )

    def keywords(**overrides):
        arguments = {
            "corpus": object(),
            "spec": object(),
            "tier": tier,
            "bv_gate": "dev_verify",
            "accepted_predecessor_reference": reference,
            "ignore_landed_later": False,
        }
        arguments.update(overrides)
        return tier_workflow._review_retry_gate_verification(**arguments)

    assert keywords() == {
        "verification_directives": ("cumulative", "t1"),
        "accepted_verification_reference": reference,
    }
    # Without a reference, on the ordinary verify gate, or with a runner that
    # lacks the checkpoint capability, today's call is unchanged.
    assert keywords(accepted_predecessor_reference=None) == {}
    assert keywords(bv_gate="verify") == {}
    capable["value"] = False
    assert keywords() == {}


# ----------------------------------------------------------------------
# The shipping gate's narrow flaky replay
# ----------------------------------------------------------------------

_FLAKY_METADATA = {
    "container_id": "c" * 64,
    "language": "javascript",
    "dev_verify_command": "cd /app && npm test",
}


def _shaped_play(kind, outcome):
    """Turn a green gate outcome of the stub into the play a test asks for.

    ``kind`` is ``"green"``, ``"green_fewer"`` (green, fewer tests run),
    ``"red"`` (one new failure of the flaky id), a tuple of failing ids, or
    a dict ``{"form": "green" | "red", "ids": ..., "new": ..., "values":
    {...}}`` for a play with other runner values.
    """

    import dataclasses

    from tests._flaky_replay_fixtures import FLAKY_ID, GREEN_VALUES, red_values
    from crucible.workflows._build_verify import BuildVerifyOutcome

    result = outcome.dev_verify
    assert result is not None
    spec = (
        kind if isinstance(kind, dict)
        else {"form": "green"} if kind == "green"
        else {"form": "green", "values": {"dev_verify_tests_run": 12.0}}
        if kind == "green_fewer"
        else {"form": "red", "ids": (FLAKY_ID,) if kind == "red" else kind}
    )
    if spec["form"] == "green":
        payload = json.loads(result.raw_output.decode())
        values = {**result.values, **GREEN_VALUES, **spec.get("values", {})}
        payload["values"] = values
        return dataclasses.replace(
            outcome,
            dev_verify=dataclasses.replace(
                result,
                values=values,
                raw_output=json.dumps(payload).encode(),
            ),
        )
    ids = tuple(spec["ids"])
    values = {
        **red_values(spec.get("new", len(ids))),
        **spec.get("values", {}),
    }
    return BuildVerifyOutcome(
        "dev_verify_failed",
        build=None,
        verify=None,
        dev_verify=dataclasses.replace(
            result,
            returncode=spec.get("returncode", 1),
            values=values,
            raw_output=json.dumps({
                "values": values,
                "failing_test_ids": list(ids),
            }).encode(),
        ),
    )


def _flaky_test_files() -> dict[str, bytes]:
    """The base's test files that declare the made-up failing ids."""

    from tests._flaky_replay_fixtures import FLAKY_ID, OTHER_ID

    files: dict[str, bytes] = {}
    for test_id in (FLAKY_ID, OTHER_ID):
        path, _sep, title = test_id.partition("::")
        files[path] = f"it('{title}', () => {{}});\n".encode()
    return files


def _flaky_tier(tmp_path, monkeypatch, *, plays, evidence_for=None,
                enabled=None, test_files=True):
    """A container tier whose final, shipping and replay plays are scripted.

    ``plays`` lists, per ``build_and_verify`` call in order, a kind for
    ``_shaped_play`` or a callable taking the gate keywords and returning one.
    With ``test_files`` the base holds the test files that declare the
    made-up failing ids (the replay's content verification reads them).
    ``enabled=None`` leaves the replay switch as it ships; a test of the off
    path passes ``False``.
    """

    from crucible.workflows import _build_verify, _flaky_gate_replay
    from crucible.workflows import breach as breach_workflow
    from crucible.workflows import tier as tier_mod

    repo, corpus, tier, slice_ = _setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER},
        base_files=_flaky_test_files() if test_files else None,
    )
    monkeypatch.setattr(
        breach_workflow,
        "_resolve_test_file",
        lambda *args, **kwargs: repo / "tests" / "test_breach.py",
    )
    monkeypatch.setattr(
        tier_mod, "_tier_breach_admission", lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_accepted_breach(monkeypatch, repo, corpus, status="no_attacks")
    if enabled is not None:
        monkeypatch.setattr(
            _flaky_gate_replay, "FLAKY_GATE_REPLAY_ENABLED", enabled,
        )

    def _shape(index, kwargs, outcome):
        kind = plays[index] if index < len(plays) else "green"
        if callable(kind):
            kind = kind(kwargs)
        return _shaped_play(kind, outcome)

    gate_calls = _install_successful_final_gate(monkeypatch, shape=_shape)
    evidence_calls: list[dict] = []

    def _evidence(spec, **kwargs):  # noqa: ARG001
        evidence_calls.append(kwargs)
        _build_verify._settle_no_process_writer_epoch(
            kwargs["writer_epoch_members"],
            phase="test_flaky_base_evidence",
            succeeded=True,
        )
        if evidence_for is None:
            pytest.fail("no base evidence call was expected")
        return evidence_for(kwargs)

    monkeypatch.setattr(
        tier_mod._build_verify, "dev_verify_flaky_base_evidence", _evidence,
    )
    return repo, corpus, tier, slice_, gate_calls, evidence_calls


def _run_flaky_tier(repo, corpus, tier, **kwargs) -> int:
    from crucible.products.deepswe.spec_synthesis import (
        DEEPSWE_BREACH_POLICY,
    )
    from crucible.workflows.tier import run_tier

    return run_tier(
        spec=corpus.spec_dir,
        tier_id=tier.tier_id,
        cwd=str(repo),
        skip_build_verify=True,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        skip_review=True,
        breach_policy=DEEPSWE_BREACH_POLICY,
        review_policy=ReviewPolicy(rubrics=()),
        extra_parameters={"deepswe_metadata": dict(_FLAKY_METADATA)},
        **kwargs,
    )


def _latest_tier_run(corpus) -> Path:
    return sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]


def _latest_tier_summary(corpus) -> dict:
    return json.loads((_latest_tier_run(corpus) / "summary.json").read_text())


def _progress_lines(corpus) -> list[dict]:
    from crucible.workflows._flaky_gate_replay import PROGRESS_FILE_NAME

    path = _latest_tier_run(corpus) / PROGRESS_FILE_NAME
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


def _base_calls(*, found_at=(1,), observed=(), results=None):
    """Scripted one-play base calls: call k (1-based) fails every requested
    id when k is in ``found_at`` (or the ids ``found_at[k]`` names when it is
    a dict), and ``observed`` ids in every call; ``results`` maps a call to a
    callable giving its whole result."""

    from tests._flaky_replay_fixtures import evidence_record, evidence_result

    count = {"calls": 0}

    def _call(kwargs):
        count["calls"] += 1
        call = count["calls"]
        if results and call in results:
            return results[call](kwargs)
        ids = kwargs["ids"]
        if isinstance(found_at, dict):
            found = tuple(found_at.get(call, ()))
        else:
            found = ids if call in found_at else ()
        return evidence_result(evidence_record(
            ids, kwargs["budgets"], found=found, observed=observed,
        ))

    return _call


_SHORT_MIN = 5
_SHORT_MAX = 6


def _short_series(monkeypatch) -> None:
    """Shrink the series for a test of the tier's pair loop: at least 5 and
    at most 6 pairs, 6 base plays per id.  The rule's own constants and its
    judge at 15 and 20 pairs are pinned by the replay module's tests; one
    tier test plays the whole 15 pairs."""

    from crucible.workflows import _flaky_gate_replay

    monkeypatch.setattr(_flaky_gate_replay, "FLAKY_REPLAY_MIN_PAIRS", _SHORT_MIN)
    monkeypatch.setattr(_flaky_gate_replay, "FLAKY_REPLAY_MAX_PAIRS", _SHORT_MAX)
    monkeypatch.setattr(_flaky_gate_replay, "FLAKY_BASE_PLAYS_PER_ID", _SHORT_MAX)


def _series_plays(pairs=15, **replays):
    """The final play (green), the red shipping play, then ``pairs``
    candidate plays, green unless ``replays`` names one (``c<k>``)."""

    return ("green", "red", *(
        replays.get(f"c{k}", "green") for k in range(1, pairs + 1)
    ))


_TODAYS_SHIPPING_FAILURE = (
    "classification=dev_verify_failed; scope_escapes=[]; integrity_error=None"
)


def _assert_failed_as_today(repo, corpus) -> dict:
    summary = _latest_tier_summary(corpus)
    assert summary["error_kind"] == "shipping_build_verify_failed"
    assert summary["error_message"] == _TODAYS_SHIPPING_FAILURE
    assert (repo / "a.py").read_text() == "value = 'initial implementation'\n"
    return summary


@pytest.mark.timeout(420)
def test_flaky_shipping_failure_with_base_evidence_is_tolerated_after_fifteen_pairs(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows._flaky_gate_replay import STOP_NOTE_SUMMARY_KEY
    from tests._flaky_replay_fixtures import FLAKY_ID

    repo, corpus, tier, slice_, gate_calls, evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=_series_plays(),
        evidence_for=_base_calls(found_at=(2,)),
    )

    assert _run_flaky_tier(repo, corpus, tier) == 0
    assert len(gate_calls) == 17
    assert len(evidence_calls) == 15
    assert [call["slice_id"] for call in gate_calls] == [slice_.id] * 17
    shipping = gate_calls[1]
    # Every candidate play of the series is the gate's own call with its
    # exact arguments (so it reads the red play's cached clean-base entry),
    # bounded by its own window inside the series.
    for replay in gate_calls[2:]:
        assert set(replay) - {"verify_timeout"} == set(shipping) - {
            "verify_timeout"
        }
        for name in shipping:
            if name not in {"writer_epoch_members", "verify_timeout"}:
                assert replay[name] == shipping[name], name
        assert 0.0 < replay["verify_timeout"] <= 3600.0
    for call in evidence_calls:
        assert call["ids"] == (FLAKY_ID,)
        assert call["budgets"] == (1,)
        assert call["extra_parameters"] == shipping["extra_parameters"]
        assert call["slice_id"] == shipping["slice_id"]
        assert 0.0 < call["timeout"] <= 3600.0
    summary = _latest_tier_summary(corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["status"], record["reason"]) == ("tolerated", "tolerated")
    assert record["schema_version"] == "crucible.tier.flaky-gate-replay.v3"
    assert record["ids"] == [FLAKY_ID]
    assert len(record["pairs"]) == 15
    assert record["per_id"][0]["base_failures"] == 1
    assert record["per_id"][0]["candidate_failures"] == 0
    assert record["per_id"][0]["first_base_failure"]["pair"] == 2
    assert record["per_id"][0]["flag"] is False
    assert record["baseline_clean_after"] is True
    assert record["last_candidate_green"] is True
    assert record["window_s"] == 7200.0
    assert record["progress_faults"] == 0
    assert record["workspace_after_replay"] == {
        "delta_unchanged": True,
        "candidate_unchanged": True,
        "scope_escapes": [],
        "integrity_error": None,
    }
    assert record["identity"]["play_key"].startswith("sha256:")
    assert record["replay_play"]["classification"] == "success"
    note = summary[STOP_NOTE_SUMMARY_KEY]
    assert (note["admission"], note["outcome"], note["tolerated"]) == (
        "admitted", "tolerated", True,
    )
    assert note["pairs"] == 15 and note["candidate_plays_valid"] == 15
    lines = _progress_lines(corpus)
    assert [line["pair"] for line in lines] == list(range(1, 16))
    assert "error_kind" not in summary
    assert (repo / "a.py").read_text() == "value = 'defender final'\n"


def test_flaky_shipping_series_never_plays_the_base_alone(
    tmp_path: Path,
    monkeypatch,
):
    """Every base call is followed by its candidate play, and a stop
    with one more base call than candidate plays is never tolerated."""

    from crucible.workflows import tier as tier_mod

    clock = [0.0]
    monkeypatch.setattr(tier_mod, "_series_clock", lambda: clock[0])

    def _results(kwargs):
        clock[0] += 7200.0  # the window ends during the fourth base call
        return _base_calls(found_at=(1,))(kwargs)

    repo, corpus, tier, _slice, gate_calls, evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=_series_plays(),
        evidence_for=_base_calls(found_at=(1,), results={4: _results}),
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(evidence_calls) == 4
    assert len(gate_calls) == 2 + 3
    summary = _assert_failed_as_today(repo, corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["status"], record["reason"]) == (
        "replay_timeout", "window_exhausted",
    )
    assert len(record["pairs"]) == 4
    assert record["pairs"][-1]["candidate"] is None
    assert len(_progress_lines(corpus)) == 3


@pytest.mark.parametrize("timeout_kind", ["time_exhausted", "deadline"])
def test_flaky_shipping_base_call_out_of_time_gives_no_evidence(
    tmp_path: Path,
    monkeypatch,
    timeout_kind,
):
    from crucible.common.runners.flaky_replay import (
        BaseEvidenceId,
        BaseEvidenceRecord,
    )
    from tests._flaky_replay_fixtures import (
        evidence_record,
        evidence_result,
        identity,
    )

    def _out_of_time(kwargs):
        if timeout_kind == "deadline":
            return evidence_result(
                evidence_record(kwargs["ids"], kwargs["budgets"]),
                returncode=124,
            )
        record = BaseEvidenceRecord(
            status="time_exhausted",
            clean_after=True,
            base_identity=identity(),
            plays=(),
            ids=tuple(
                BaseEvidenceId(test_id, 1, 0, "time_exhausted", None)
                for test_id in kwargs["ids"]
            ),
        )
        return evidence_result(record, returncode=1)

    _short_series(monkeypatch)
    repo, corpus, tier, _slice, gate_calls, evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=_series_plays(),
        evidence_for=_base_calls(found_at=(1,), results={4: _out_of_time}),
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(evidence_calls) == 4
    assert len(gate_calls) == 2 + 3
    summary = _assert_failed_as_today(repo, corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["status"], record["reason"]) == (
        "replay_timeout", "window_exhausted",
    )


def test_flaky_shipping_candidate_play_out_of_time_gives_no_evidence(
    tmp_path: Path,
    monkeypatch,
):
    _short_series(monkeypatch)
    repo, corpus, tier, _slice, gate_calls, _evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=_series_plays(c3={"form": "red", "ids": (), "returncode": 124}),
        evidence_for=_base_calls(found_at=(1,)),
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(gate_calls) == 2 + 3
    summary = _assert_failed_as_today(repo, corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["status"], record["reason"]) == (
        "replay_timeout", "window_exhausted",
    )


def test_flaky_shipping_window_ends_the_series_after_nine_pairs(
    tmp_path: Path,
    monkeypatch,
):
    """A pair takes 700 s of a 7,200 s window: after pair 9 less than twice
    the longest pair plus 30 s is left; the id was found at pair 2."""

    from crucible.workflows import tier as tier_mod

    clock = [0.0]
    monkeypatch.setattr(tier_mod, "_series_clock", lambda: clock[0])
    base = _base_calls(found_at=(2,))

    def _slow_base(kwargs):
        clock[0] += 350.0
        return base(kwargs)

    def _slow_play(kwargs):  # noqa: ARG001
        clock[0] += 350.0
        return "green"

    repo, corpus, tier, _slice, gate_calls, evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=("green", "red", *([_slow_play] * 20)),
        evidence_for=_slow_base,
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(evidence_calls) == 9
    assert len(gate_calls) == 2 + 9
    # Each call's window is the lesser of the verify window and the time
    # left of the series' window.
    assert [call["timeout"] for call in evidence_calls] == [
        min(3600.0, 7200.0 - 700.0 * k) for k in range(9)
    ]
    assert [call["verify_timeout"] for call in gate_calls[2:]] == [
        min(3600.0, 7200.0 - 700.0 * k - 350.0) for k in range(9)
    ]
    summary = _assert_failed_as_today(repo, corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["status"], record["reason"]) == (
        "replay_timeout", "window_exhausted",
    )
    assert record["per_id"][0]["base_failures"] == 1
    assert record["longest_pair_s"] == 700.0
    assert len(_progress_lines(corpus)) == 9


def test_flaky_shipping_series_with_an_unbounded_verify_window_is_bounded(
    tmp_path: Path,
    monkeypatch,
):
    _short_series(monkeypatch)
    repo, corpus, tier, _slice, gate_calls, evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=_series_plays(),
        evidence_for=_base_calls(found_at=(1,)),
    )

    assert _run_flaky_tier(repo, corpus, tier, verify_timeout_s=0) == 0
    assert gate_calls[1]["verify_timeout"] is None
    assert len(gate_calls) == 2 + _SHORT_MIN
    for replay in gate_calls[2:]:
        assert replay["verify_timeout"] is not None
        assert 0.0 < replay["verify_timeout"] <= 3600.0
    assert all(0.0 < call["timeout"] <= 3600.0 for call in evidence_calls)
    (record,) = _latest_tier_summary(corpus)["phase_5_flaky_gate_replay"]
    assert record["window_s"] == 7200.0


def test_flaky_shipping_candidate_excess_fails_closed(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows._flaky_gate_replay import STOP_NOTE_SUMMARY_KEY

    _short_series(monkeypatch)
    repo, corpus, tier, _slice, gate_calls, _evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=_series_plays(c1="red", c2="red", c3="red", c4="red"),
        evidence_for=_base_calls(found_at=(1,)),
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(gate_calls) == 2 + _SHORT_MIN
    summary = _assert_failed_as_today(repo, corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["status"], record["reason"]) == (
        "not_tolerated", "candidate_excess",
    )
    assert record["per_id"][0]["candidate_failures"] == 4
    assert record["per_id"][0]["flag"] is True
    note = summary[STOP_NOTE_SUMMARY_KEY]
    assert note["reason"] == "candidate_excess"
    assert note["per_id"][0]["flag"] is True


def test_flaky_shipping_base_plays_failing_only_a_neighbour_are_no_evidence(
    tmp_path: Path,
    monkeypatch,
):
    from tests._flaky_replay_fixtures import OTHER_ID

    _short_series(monkeypatch)
    repo, corpus, tier, _slice, gate_calls, evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=_series_plays(_SHORT_MAX),
        evidence_for=_base_calls(found_at=(), observed=(OTHER_ID,)),
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(evidence_calls) == _SHORT_MAX
    assert len(gate_calls) == 2 + _SHORT_MAX
    summary = _assert_failed_as_today(repo, corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["status"], record["reason"]) == (
        "no_base_evidence", "no_base_evidence",
    )
    assert record["per_id"][0]["base_failures"] == 0


@pytest.mark.parametrize(
    ("play", "word"),
    [
        (
            {
                "form": "red",
                "ids": tuple(
                    f"test/other.test.js::case {n:02d}" for n in range(20)
                ),
                "new": 21,
            },
            "ids_truncated",
        ),
        ({"form": "green", "values": {"dev_verify_baseline_cache_hit": 0.0}},
         "baseline_differs"),
    ],
)
def test_flaky_shipping_invalid_earlier_candidate_play_fails_closed(
    tmp_path: Path,
    monkeypatch,
    play,
    word,
):
    """An earlier candidate play whose id list may leave out the replayed
    id (more new failures than the list holds), or that was compared with a
    fresh base play, stops the series: the red stands."""

    from crucible.workflows._flaky_gate_replay import STOP_NOTE_SUMMARY_KEY

    _short_series(monkeypatch)
    repo, corpus, tier, _slice, gate_calls, _evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=_series_plays(c3=play),
        evidence_for=_base_calls(found_at=(1,)),
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(gate_calls) == 2 + 3
    summary = _assert_failed_as_today(repo, corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["status"], record["reason"]) == (
        "not_tolerated", "candidate_play_invalid",
    )
    assert record["candidate_play_word"] == word
    assert summary[STOP_NOTE_SUMMARY_KEY]["candidate_play_word"] == word


@pytest.mark.parametrize(
    ("last", "reason"),
    [
        ("red", "replay_red"),
        ("green_fewer", "replay_test_set_differs"),
        ({"form": "green", "values": {"dev_verify_baseline_cache_hit": 0.0}},
         "replay_red"),
    ],
)
def test_flaky_shipping_last_play_that_is_not_fully_green_fails_as_today(
    tmp_path: Path,
    monkeypatch,
    last,
    reason,
):
    _short_series(monkeypatch)
    repo, corpus, tier, _slice, gate_calls, _evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=_series_plays(c5=last),
        evidence_for=_base_calls(found_at=(1,)),
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(gate_calls) == 2 + _SHORT_MIN
    summary = _assert_failed_as_today(repo, corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["status"], record["reason"]) == ("not_tolerated", reason)


@pytest.mark.timeout(300)
def test_flaky_shipping_kept_evidence_of_an_earlier_tier_call_never_tolerates(
    tmp_path: Path,
    monkeypatch,
):
    """Two tier calls of one run sharing one evidence record: the second
    has fewer plays left than the minimum of pairs and asks nothing; the
    first call's base failure is no evidence for it."""

    from crucible.workflows._flaky_gate_replay import FlakyEvidenceRecord

    _short_series(monkeypatch)
    evidence = FlakyEvidenceRecord()
    (tmp_path / "first").mkdir()
    (tmp_path / "second").mkdir()
    repo, corpus, tier, _slice, _gate_calls, first_calls = _flaky_tier(
        tmp_path / "first", monkeypatch,
        plays=_series_plays(c5="red"),
        evidence_for=_base_calls(found_at=(1,)),
    )
    assert _run_flaky_tier(repo, corpus, tier, flaky_evidence=evidence) == 1
    assert len(first_calls) == _SHORT_MIN
    repo, corpus, tier, _slice, gate_calls, second_calls = _flaky_tier(
        tmp_path / "second", monkeypatch,
        plays=_series_plays(),
        evidence_for=None,
    )
    assert _run_flaky_tier(repo, corpus, tier, flaky_evidence=evidence) == 1
    assert second_calls == []
    assert len(gate_calls) == 2
    (record,) = _latest_tier_summary(corpus)["phase_5_flaky_gate_replay"]
    assert (record["status"], record["reason"]) == (
        "no_base_evidence", "evidence_budget_used",
    )
    assert record["pairs"] == []


@pytest.mark.timeout(300)
def test_flaky_tier_calls_without_a_shared_record_each_play_afresh(
    tmp_path: Path,
    monkeypatch,
):
    _short_series(monkeypatch)
    counts = []
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
        repo, corpus, tier, _slice, _gate_calls, evidence_calls = _flaky_tier(
            tmp_path / name, monkeypatch,
            plays=_series_plays(c5="red"),
            evidence_for=_base_calls(found_at=(1,)),
        )
        assert _run_flaky_tier(repo, corpus, tier) == 1
        counts.append(len(evidence_calls))
    assert counts == [_SHORT_MIN, _SHORT_MIN]


def test_flaky_shipping_failure_on_a_base_not_left_clean_fails_as_today(
    tmp_path: Path,
    monkeypatch,
):
    from tests._flaky_replay_fixtures import evidence_record, evidence_result

    def _dirty(kwargs):
        return evidence_result(
            evidence_record(
                kwargs["ids"], kwargs["budgets"],
                status="base_unavailable", clean_after=False,
            ),
            returncode=2,
        )

    _short_series(monkeypatch)
    repo, corpus, tier, _slice, gate_calls, _evidence_calls = _flaky_tier(
        tmp_path, monkeypatch, plays=_series_plays(),
        evidence_for=_base_calls(results={3: _dirty}),
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(gate_calls) == 2 + 2
    summary = _assert_failed_as_today(repo, corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["status"], record["reason"]) == (
        "base_unavailable", "base_unavailable",
    )


def test_flaky_shipping_replay_that_writes_the_workspace_fails_and_restores(
    tmp_path: Path,
    monkeypatch,
):
    holder: dict = {}

    def _writing_replay(kwargs):  # noqa: ARG001
        (holder["repo"] / "a.py").write_text("value = 'written by a replay'\n")
        return "green"

    _short_series(monkeypatch)
    repo, corpus, tier, _slice, gate_calls, _evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=_series_plays(c3=_writing_replay),
        evidence_for=_base_calls(found_at=(1,)),
    )
    holder["repo"] = repo

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert len(gate_calls) == 2 + 3
    summary = _latest_tier_summary(corpus)
    assert summary["error_kind"] == "shipping_build_verify_failed"
    assert summary["error_message"] == _TODAYS_SHIPPING_FAILURE
    assert "written by a replay" not in (repo / "a.py").read_text()
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert record["status"] == "workspace_changed"
    assert record["workspace_after_replay"]["delta_unchanged"] is False


@pytest.mark.parametrize("raising", ("evidence", "replay"))
def test_flaky_shipping_call_that_raises_fails_as_today(
    tmp_path: Path,
    monkeypatch,
    raising,
):
    def _raise_evidence(kwargs):  # noqa: ARG001
        raise OSError("evidence runner could not start")

    def _raise_replay(kwargs):  # noqa: ARG001
        raise OSError("replay runner could not start")

    _short_series(monkeypatch)
    repo, corpus, tier, _slice, _gate_calls, evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=(
            _series_plays(c5=_raise_replay)
            if raising == "replay" else _series_plays()
        ),
        evidence_for=_base_calls(
            found_at=(1,),
            results={5: _raise_evidence} if raising == "evidence" else None,
        ),
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    summary = _assert_failed_as_today(repo, corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert record["status"] == "replay_unavailable"
    assert record["reason"] == (
        "evidence_call_raised" if raising == "evidence" else "replay_raised"
    )
    assert len(evidence_calls) == 5


def test_flaky_shipping_decision_that_raises_fails_as_today(
    tmp_path: Path,
    monkeypatch,
):
    """An unexpected exception anywhere in the replay decision ends the
    tier exactly as a red shipping gate does today."""

    from crucible.workflows import tier as tier_mod
    from crucible.workflows._flaky_gate_replay import STOP_NOTE_SUMMARY_KEY

    repo, corpus, tier, _slice, gate_calls, _evidence_calls = _flaky_tier(
        tmp_path, monkeypatch, plays=("green", "red"), evidence_for=None,
    )
    decisions: list[str] = []

    def _raising_decision(**kwargs):
        decisions.append(kwargs["gate"])
        raise RuntimeError("unexpected fault in the replay decision")

    monkeypatch.setattr(
        tier_mod, "_replay_flaky_gate_failure", _raising_decision,
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert decisions == ["shipping"]
    assert len(gate_calls) == 2
    summary = _assert_failed_as_today(repo, corpus)
    assert summary[STOP_NOTE_SUMMARY_KEY]["admission"] == "decision_raised"


def test_flaky_shipping_budget_used_up_in_the_run_asks_nothing(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows._flaky_gate_replay import FlakyEvidenceRecord
    from tests._flaky_replay_fixtures import FLAKY_ID

    evidence = FlakyEvidenceRecord()
    # 14 of the 20 base plays per id left: fewer than the 15 pairs needed.
    for _ in range(6):
        evidence.note_base_evidence(
            ids=(FLAKY_ID,), budgets=(1,), runner_record=None,
        )
    repo, corpus, tier, _slice, gate_calls, _evidence_calls = _flaky_tier(
        tmp_path, monkeypatch, plays=("green", "red"), evidence_for=None,
    )

    assert _run_flaky_tier(repo, corpus, tier, flaky_evidence=evidence) == 1
    assert len(gate_calls) == 2
    summary = _assert_failed_as_today(repo, corpus)
    (record,) = summary["phase_5_flaky_gate_replay"]
    assert (record["status"], record["reason"]) == (
        "no_base_evidence", "evidence_budget_used",
    )
    assert record["pairs"] == []


class _OutsideCut(BaseException):
    """The shape an interrupt from outside the process takes."""


def test_flaky_shipping_series_cut_from_outside_leaves_its_progress_only(
    tmp_path: Path,
    monkeypatch,
):
    from crucible.workflows._flaky_gate_replay import (
        GATE_RECORD_SUMMARY_KEY,
        STOP_NOTE_SUMMARY_KEY,
    )

    def _cut(kwargs):  # noqa: ARG001
        raise _OutsideCut()

    _short_series(monkeypatch)
    repo, corpus, tier, _slice, _gate_calls, _evidence_calls = _flaky_tier(
        tmp_path, monkeypatch,
        plays=_series_plays(c4=_cut),
        evidence_for=_base_calls(found_at=(1,)),
    )

    with pytest.raises(_OutsideCut):
        _run_flaky_tier(repo, corpus, tier)
    lines = _progress_lines(corpus)
    assert [line["pair"] for line in lines] == [1, 2, 3]
    summary_path = _latest_tier_run(corpus) / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        assert GATE_RECORD_SUMMARY_KEY not in summary
        assert STOP_NOTE_SUMMARY_KEY not in summary


def _decision_view(summary: dict) -> tuple:
    """What decides: the tier's outcome and the gate record's decision."""

    records = summary.get("phase_5_flaky_gate_replay") or []
    return (
        summary.get("status"),
        summary.get("error_kind"),
        summary.get("error_message"),
        [
            (
                record["status"],
                record["reason"],
                record["per_id"],
                record["candidate_play_word"],
                [
                    (pair["base"], (pair["candidate"] or {}).get("word"))
                    for pair in record["pairs"]
                ],
                record["last_candidate_green"],
            )
            for record in records
        ],
    )


_TOLERATED_SERIES: dict = {}
_REFUSED_SERIES = {"c1": "red", "c2": "red", "c3": "red", "c4": "red"}


@pytest.mark.parametrize(
    "replays", [_TOLERATED_SERIES, _REFUSED_SERIES], ids=["tolerated", "refused"],
)
@pytest.mark.timeout(420)
def test_flaky_shipping_progress_record_changes_no_decision(
    tmp_path: Path,
    monkeypatch,
    replays,
):
    from crucible.workflows import tier as tier_mod
    from tests._flaky_replay_fixtures import FLAKY_ID

    views = []
    for mode in ("enabled", "disabled", "raising"):
        (tmp_path / mode).mkdir()
        with monkeypatch.context() as patch:
            _short_series(patch)
            if mode == "disabled":
                patch.setattr(
                    tier_mod, "_append_series_progress", lambda *a, **k: None,
                )
            elif mode == "raising":
                real = tier_mod._append_series_progress
                raised = {"done": False}

                def _raise_once(*args, **kwargs):
                    if not raised["done"]:
                        raised["done"] = True
                        raise OSError("progress record not writable")
                    return real(*args, **kwargs)

                patch.setattr(tier_mod, "_append_series_progress", _raise_once)
            repo, corpus, tier, _slice, _calls, _evidence = _flaky_tier(
                tmp_path / mode, patch,
                plays=_series_plays(**replays),
                evidence_for=_base_calls(found_at=(1,)),
            )
            _run_flaky_tier(repo, corpus, tier)
            summary = _latest_tier_summary(corpus)
            views.append(_decision_view(summary))
            (record,) = summary["phase_5_flaky_gate_replay"]
            lines = _progress_lines(corpus)
            if mode == "enabled":
                assert record["progress_faults"] == 0
                assert len(lines) == _SHORT_MIN
                text = "\n".join(json.dumps(line) for line in lines)
                for start in range(len(FLAKY_ID) - 7):
                    assert FLAKY_ID[start:start + 8] not in text
            elif mode == "disabled":
                assert record["progress_faults"] == 0
                assert lines == []
            else:
                assert record["progress_faults"] == 1
                assert len(lines) == _SHORT_MIN - 1
    assert views[0] == views[1] == views[2]


@pytest.mark.parametrize(
    "replays", [_TOLERATED_SERIES, _REFUSED_SERIES], ids=["tolerated", "refused"],
)
@pytest.mark.timeout(420)
def test_flaky_shipping_stop_note_changes_no_outcome(
    tmp_path: Path,
    monkeypatch,
    replays,
):
    """The same faked shipping red, with the note writer disabled, enabled
    and with a note builder that raises: equal tier status, error kind and
    gate record."""

    from crucible.workflows import _flaky_gate_replay
    from crucible.workflows import tier as tier_mod
    from crucible.workflows._flaky_gate_replay import STOP_NOTE_SUMMARY_KEY

    views = []
    for mode in ("enabled", "disabled", "raising"):
        (tmp_path / mode).mkdir()
        with monkeypatch.context() as patch:
            _short_series(patch)
            if mode == "disabled":
                patch.setattr(
                    tier_mod, "_write_shipping_stop_note",
                    lambda *a, **k: None,
                )
            elif mode == "raising":
                def _raise(**kwargs):  # noqa: ARG001
                    raise RuntimeError("note builder fault")

                patch.setattr(_flaky_gate_replay, "shipping_stop_note", _raise)
            repo, corpus, tier, _slice, _calls, _evidence = _flaky_tier(
                tmp_path / mode, patch,
                plays=_series_plays(**replays),
                evidence_for=_base_calls(found_at=(1,)),
            )
            rc = _run_flaky_tier(repo, corpus, tier)
            summary = _latest_tier_summary(corpus)
            views.append((rc, _decision_view(summary)))
            if mode == "disabled":
                assert STOP_NOTE_SUMMARY_KEY not in summary
            elif mode == "raising":
                assert summary[STOP_NOTE_SUMMARY_KEY] == {
                    "schema_version": "crucible.tier.shipping-stop-note.v1",
                    "gate": "shipping",
                    "tolerated": replays is _TOLERATED_SERIES,
                    "note_fault": "note_build_failed",
                }
            else:
                note = summary[STOP_NOTE_SUMMARY_KEY]
                assert note["note_fault"] is None
                assert note["tolerated"] is (replays is _TOLERATED_SERIES)
    assert views[0] == views[1] == views[2]
    assert views[0][0] == (0 if replays is _TOLERATED_SERIES else 1)


def _shipping_summary_without_replay(tmp_path, monkeypatch, *, plays, enabled):
    repo, corpus, tier, _slice, gate_calls, _evidence_calls = _flaky_tier(
        tmp_path, monkeypatch, plays=plays, evidence_for=None,
        enabled=enabled,
    )
    rc = _run_flaky_tier(repo, corpus, tier)
    return rc, gate_calls, _latest_tier_summary(corpus)


@pytest.mark.parametrize(
    ("red", "admission"),
    [
        # Each is a red shipping play the replay never takes.
        (("test/widget.test.js::one", "test/widget.test.js::two",
          "test/widget.test.js::three", "test/widget.test.js::four"),
         "over_cap"),
        # A failing id beside a change to the file that holds its test.
        (("a.py::test_value",), "test_file_in_run_changes"),
    ],
)
@pytest.mark.parametrize("enabled", (False, True))
def test_flaky_shipping_failure_not_taken_is_todays_failure(
    tmp_path: Path,
    monkeypatch,
    red,
    admission,
    enabled,
):
    from crucible.workflows._flaky_gate_replay import STOP_NOTE_SUMMARY_KEY

    rc, gate_calls, summary = _shipping_summary_without_replay(
        tmp_path, monkeypatch, plays=("green", red), enabled=enabled,
    )

    assert rc == 1
    assert len(gate_calls) == 2
    assert summary["error_kind"] == "shipping_build_verify_failed"
    assert summary["error_message"] == _TODAYS_SHIPPING_FAILURE
    assert "phase_5_flaky_gate_replay" not in summary
    if enabled:
        note = summary[STOP_NOTE_SUMMARY_KEY]
        assert note["admission"] == admission
        assert (note["outcome"], note["pairs"], note["tolerated"]) == (
            "not_planned", 0, False,
        )
        assert note["replayed_ids"] == 0
    else:
        assert STOP_NOTE_SUMMARY_KEY not in summary


def test_flaky_switch_off_leaves_an_eligible_failure_as_today(
    tmp_path: Path,
    monkeypatch,
):
    rc, gate_calls, summary = _shipping_summary_without_replay(
        tmp_path, monkeypatch, plays=("green", "red"), enabled=False,
    )

    assert rc == 1
    assert len(gate_calls) == 2
    assert summary["error_message"] == _TODAYS_SHIPPING_FAILURE
    assert "phase_5_flaky_gate_replay" not in summary
    assert "phase_5_shipping_stop_note" not in summary


def test_flaky_switch_off_never_reads_the_checkout(
    tmp_path: Path,
    monkeypatch,
):
    """Off means off: an eligible red shipping play fails as today, the tier
    never calls the replay decision at all, the replay's checkout reader is
    never built nor called, and no stop note is written."""

    from crucible.workflows import tier as tier_mod

    def _no_reader(*args, **kwargs):  # noqa: ARG001
        pytest.fail("the checkout reader was reached with the switch off")

    decisions: list[str] = []

    def _no_decision(**kwargs):
        decisions.append(kwargs["gate"])
        raise RuntimeError("the replay decision was called with the switch off")

    def _no_note(*args, **kwargs):  # noqa: ARG001
        pytest.fail("the stop note was written with the switch off")

    monkeypatch.setattr(tier_mod, "_flaky_checkout_reader", _no_reader)
    monkeypatch.setattr(tier_mod, "_replay_flaky_gate_failure", _no_decision)
    monkeypatch.setattr(tier_mod, "_write_shipping_stop_note", _no_note)
    rc, gate_calls, summary = _shipping_summary_without_replay(
        tmp_path, monkeypatch, plays=("green", "red"), enabled=False,
    )

    # The tier swallows a raising decision into today's failure, so the
    # call itself is what is checked.
    assert decisions == []
    assert rc == 1
    assert len(gate_calls) == 2
    assert summary["error_kind"] == "shipping_build_verify_failed"
    assert summary["error_message"] == _TODAYS_SHIPPING_FAILURE
    assert "phase_5_flaky_gate_replay" not in summary
    assert "phase_5_shipping_stop_note" not in summary


def test_flaky_shipping_failure_whose_test_content_is_unverified_fails_as_today(
    tmp_path: Path,
    monkeypatch,
):
    """Switch on, the named test file absent from the checkout: the content
    verification refuses, so no evidence is asked and the gate fails as
    today; the reader was handed the tier's checkout."""

    from crucible.workflows import tier as tier_mod
    from crucible.workflows._flaky_gate_replay import STOP_NOTE_SUMMARY_KEY

    roots: list[str] = []
    real = tier_mod._flaky_checkout_reader

    def _reader(root):
        roots.append(root)
        return real(root)

    monkeypatch.setattr(tier_mod, "_flaky_checkout_reader", _reader)
    repo, corpus, tier, _slice, gate_calls, evidence_calls = _flaky_tier(
        tmp_path, monkeypatch, plays=("green", "red"), evidence_for=None,
        test_files=False,
    )

    assert _run_flaky_tier(repo, corpus, tier) == 1
    assert roots == [str(repo)]
    assert len(gate_calls) == 2
    assert evidence_calls == []
    summary = _latest_tier_summary(corpus)
    assert summary["error_kind"] == "shipping_build_verify_failed"
    assert summary["error_message"] == _TODAYS_SHIPPING_FAILURE
    assert "phase_5_flaky_gate_replay" not in summary
    assert summary[STOP_NOTE_SUMMARY_KEY]["admission"] == (
        "named_test_file_missing"
    )


def test_flaky_switch_adds_only_the_stop_note_to_a_red_tiers_summary_keys(
    tmp_path: Path,
    monkeypatch,
):
    four = tuple(f"test/widget.test.js::case {n}" for n in range(4))
    (tmp_path / "off").mkdir()
    (tmp_path / "on").mkdir()
    _rc, _calls, off = _shipping_summary_without_replay(
        tmp_path / "off", monkeypatch, plays=("green", four), enabled=False,
    )
    _rc, _calls, on = _shipping_summary_without_replay(
        tmp_path / "on", monkeypatch, plays=("green", four), enabled=True,
    )
    assert set(on) == set(off) | {"phase_5_shipping_stop_note"}
    for key in ("status", "error_kind", "error_message"):
        assert off[key] == on[key]


@pytest.mark.parametrize("enabled", (False, True))
def test_flaky_green_shipping_gate_is_unchanged(
    tmp_path: Path,
    monkeypatch,
    enabled,
):
    rc, gate_calls, summary = _shipping_summary_without_replay(
        tmp_path, monkeypatch, plays=("green", "green"), enabled=enabled,
    )

    assert rc == 0
    assert len(gate_calls) == 2
    assert "phase_5_flaky_gate_replay" not in summary
    assert "phase_5_shipping_stop_note" not in summary
    assert "error_kind" not in summary
