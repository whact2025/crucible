# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A recovered server-error bound at the review, implementer, Breach and Tier sites.

Each site admits a record whose only debt is a recovered server-error bound,
and only when the run owns a budget ledger (which replays every call against
the price row). Every other incomplete call still stops, as before.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

from assay import (
    ExecutionCompleteness,
    ExecutionContext,
    Implementation,
    InvocationResult,
    Message,
    UsageCostBoundSegment,
    UsageCostBounds,
    UsagePricingEvidence,
    UsagePricingSegment,
)
from assay.corpus.runs import RunResult
from assay.corpus.store import Corpus
from assay.types.invocation import MaxTurnsExceeded
import pytest

from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import (
    EXACT_COST_BOUND_POLICY,
    SERVER_ERROR_BOUND_POLICY,
)
from crucible.common.cost import CostAccumulator
from crucible.rubrics import load
from crucible.workflows import _partition
from crucible.workflows import _review as review_module
from crucible.workflows import tier as tier_workflow
from crucible.workflows._diagnostic_cost import server_error_summary_covered
from crucible.workflows._implementer_completion import (
    normalize_implementer_completion,
)
from crucible.workflows._run import open_run_with_capture

from tests.test_review_response_retry import (
    _ARTIFACT,
    _Reply,
    _SequenceBackend,
    _crucible_contract_failure_response,
    _pass_response,
    _retry_manifest,
)
from tests.test_server_error_bound import MODEL, ROW, srv_result
from tests.test_workflows_breach import (
    ScriptedBackend,
    _breaker_with_attacks,
    _implementation_response,
    _finding,
    _patch_backend as _patch_breach_backend,
    _patch_named_attack_runs,
    _review_v2,
    _setup_corpus as _setup_breach_corpus,
)
from tests.test_workflows_tier_budget_terminal import (
    _OneShotImplementer,
    _setup as _setup_tier,
    _tier_documents,
)
from tests.test_workflows_tier_mutation_transaction import (
    _MutationBackend,
    _patch_backend as _patch_tier_backend,
    _setup_authoring_finalization,
    _successful_authoring_gate_outcome,
)


UPPER = 0.3


@pytest.fixture(autouse=True)
def _price_row(monkeypatch):
    def lookup(model):
        if model != MODEL:
            raise ValueError("no price row")
        return ROW

    monkeypatch.setattr(seb, "pricing_for_model", lookup)


class _ReplayedLedger:
    """Stands in for a budget ledger that already replayed every call.

    Only its presence matters at these record-level sites: it is what sets a
    run's admission flag. It wraps nothing and grants any capacity asked for.
    """

    def require_role(self, role):
        pass

    def wrap(self, role, backend):
        return backend

    def role_dispatch_capacity(self, role, *, requested_cost_usd=None):
        return math.inf if requested_cost_usd is None else requested_cost_usd

    def role_protected_tail_usd(self, role):
        return 0.0


_INCOMPLETE = ExecutionCompleteness(
    token_usage_complete=False,
    cost_complete=False,
    terminal_complete=True,
    trace_complete=True,
)


def _bounded(result: InvocationResult, upper: float = UPPER) -> InvocationResult:
    """The same served reply, with one lost attempt booked at ``upper``."""

    usage = replace(result.usage, cache_creation_tokens=0, cache_read_tokens=0)
    served = UsagePricingSegment(
        usage.input_tokens, usage.output_tokens, 0, 0, usage.cost_usd,
    )
    bounds = UsageCostBounds(
        (
            UsageCostBoundSegment(0, 0, 0, 0, 0.0, upper, SERVER_ERROR_BOUND_POLICY),
            UsageCostBoundSegment(
                usage.input_tokens, usage.output_tokens, 0, 0,
                usage.cost_usd, usage.cost_usd, EXACT_COST_BOUND_POLICY,
            ),
        ),
        True,
    )
    return replace(
        result,
        usage=replace(usage, cost_bounds=bounds),
        completeness=_INCOMPLETE,
        pricing_evidence=UsagePricingEvidence((served,), complete=False),
    )


def _unbounded(result: InvocationResult) -> InvocationResult:
    """The same served reply with an unknown attempt that has no bound."""

    evidence = result.pricing_evidence
    return replace(
        result,
        completeness=_INCOMPLETE,
        pricing_evidence=(
            None if evidence is None else replace(evidence, complete=False)
        ),
    )


# --- the review module ----------------------------------------------------


class _ReviewBackend(_SequenceBackend):
    def __init__(self, *replies, bounded=(), unbounded=()):
        super().__init__(*replies)
        self.bounded = frozenset(bounded)
        self.unbounded = frozenset(unbounded)

    def invoke(self, invocation):
        result = super().invoke(invocation)
        call = len(self.invocations)
        if call in self.bounded:
            return _bounded(result)
        if call in self.unbounded:
            return _unbounded(result)
        return result


def _review(backend, tmp_path, *, admission, budget=1.0, retries=1):
    return review_module.review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=Corpus(tmp_path / "corpus"),
        budget_usd=budget,
        response_retry_budget=retries,
        **({"server_error_admission": True} if admission else {}),
    )


def test_review_repairs_after_a_bounded_verdict_and_debits_its_worst_case(tmp_path):
    backend = _ReviewBackend(
        _Reply(_crucible_contract_failure_response(), 0.25),
        _Reply(json.dumps(_pass_response()), 0.1),
        bounded={1},
    )

    verdict = _review(backend, tmp_path, admission=True)

    assert len(backend.invocations) == 2
    # The repair call's budget is what is left after the worst case of the
    # first call (served cost plus the lost attempt's bound).
    assert backend.invocations[1].budget_usd == pytest.approx(1.0 - 0.25 - UPPER)
    assert verdict.decision == "pass"


def test_review_without_admission_still_stops_on_a_bounded_verdict(tmp_path):
    backend = _ReviewBackend(
        _Reply(_crucible_contract_failure_response(), 0.25),
        _Reply(json.dumps(_pass_response()), 0.1),
        bounded={1},
    )

    verdict = _review(backend, tmp_path, admission=False)

    assert len(backend.invocations) == 1
    manifest = _retry_manifest(Corpus(tmp_path / "corpus"), verdict)
    assert manifest["terminal_reason"] == "accounting_debt_before_retry"


def test_review_an_unbounded_verdict_after_a_bounded_one_still_stops(tmp_path):
    backend = _ReviewBackend(
        _Reply(_crucible_contract_failure_response(), 0.25),
        _Reply(_crucible_contract_failure_response(), 0.1),
        _Reply(json.dumps(_pass_response()), 0.1),
        bounded={1},
        unbounded={2},
    )

    verdict = _review(backend, tmp_path, admission=True, retries=2)

    assert len(backend.invocations) == 2
    manifest = _retry_manifest(Corpus(tmp_path / "corpus"), verdict)
    assert manifest["terminal_reason"] == "accounting_debt_before_retry"


@pytest.mark.parametrize("admission", [True, False])
def test_review_output_length_retry_admits_a_bounded_verdict_only_under_admission(
    tmp_path, monkeypatch, admission,
):
    monkeypatch.setattr(
        review_module,
        "_retryable_output_length_error",
        lambda *, backend, verdict, planning_review: (
            "the reply reached its output limit"
        ),
    )
    backend = _ReviewBackend(
        _Reply(
            "truncated",
            0.1,
            MaxTurnsExceeded(
                turns_used=1,
                turns_limit=1,
                message="server returned finish_reason=length",
            ),
        ),
        _Reply(json.dumps(_pass_response()), 0.2),
        bounded={1},
    )

    verdict = _review(backend, tmp_path, admission=admission)

    if admission:
        assert len(backend.invocations) == 2
        assert verdict.decision == "pass"
    else:
        assert len(backend.invocations) == 1
        manifest = _retry_manifest(Corpus(tmp_path / "corpus"), verdict)
        assert manifest["terminal_reason"] == "accounting_debt_before_retry"


# --- implementer completion and resume partition ---------------------------


def _implementation(corpus: Corpus, *, bounded: bool, complete: bool = False):
    result = srv_result()
    transcript_ref = corpus.put_artifact(
        json.dumps([{"role": "assistant", "content": "DONE"}]).encode("utf-8"),
        kind="transcripts",
        name_hint="slice_transcript.json",
    )
    diff_ref = corpus.put_artifact(b"diff", kind="diffs", name_hint="slice.diff")
    return Implementation(
        slice_id="s0",
        base_commit="0" * 40,
        result_commit=None,
        diff_ref=diff_ref,
        transcript_ref=transcript_ref,
        files_modified=("a.py",),
        scope_escapes=(),
        classification="success",
        execution=ExecutionContext(
            timestamp="2026-01-01T00:00:00Z", machine="test", cwd="/work",
            toolchain={}, backend="openai_compat", model=MODEL, recipe="tier",
            recipe_commit=None, gpu_model=None, run_id=None,
        ),
        cost_usd=result.usage.cost_usd,
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        cache_creation_tokens=0,
        cache_read_tokens=0,
        execution_completeness=(
            ExecutionCompleteness(True, True, True, True) if complete else _INCOMPLETE
        ),
        pricing_evidence=result.pricing_evidence,
        cost_bounds=result.usage.cost_bounds if bounded else None,
    )


@pytest.mark.parametrize("admission", [True, False])
def test_implementer_completion_keeps_a_bounded_success_only_under_admission(
    tmp_path, admission,
):
    corpus = Corpus(tmp_path / "corpus")
    impl = _implementation(corpus, bounded=True)

    normalized, disposition = normalize_implementer_completion(
        corpus, impl, server_error_admission=admission,
    )

    assert disposition == "clear"
    assert normalized.classification == (
        "success" if admission else "hard_fail_incomplete_evidence"
    )


def test_implementer_completion_still_reclassifies_unbounded_debt(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    impl = _implementation(corpus, bounded=False)

    normalized, _ = normalize_implementer_completion(
        corpus, impl, server_error_admission=True,
    )

    assert normalized.classification == "hard_fail_incomplete_evidence"


def test_a_bounded_success_is_never_resume_authority(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    exact = _implementation(corpus, bounded=False, complete=True)
    bounded = _implementation(corpus, bounded=True)

    assert _partition._is_skip_worthy("success", None, exact) is True
    assert _partition._is_skip_worthy("success", None, bounded) is False


# --- Breach ------------------------------------------------------------------


class _BreachBackend(ScriptedBackend):
    def __init__(self, responses, *, bounded=(), unbounded=(), **kwargs):
        super().__init__(responses, **kwargs)
        self.bounded = frozenset(bounded)
        self.unbounded = frozenset(unbounded)

    def invoke(self, invocation):
        result = super().invoke(invocation)
        call = len(self.calls)
        if call in self.bounded:
            return _bounded(result, upper=0.001)
        # Every reply of the adapter carries its pricing segments.
        usage = result.usage
        result = replace(result, pricing_evidence=UsagePricingEvidence(
            (UsagePricingSegment(
                usage.input_tokens, usage.output_tokens, 0, 0, usage.cost_usd,
            ),),
            complete=True,
        ))
        if call in self.unbounded:
            return _unbounded(result)
        return result


def _breach_round(tmp_path, monkeypatch, *, bounded=(), unbounded=(), ledger=True):
    corpus, diff = _setup_breach_corpus(tmp_path)
    source_before = (tmp_path / "file").read_bytes()
    # The Judge cites the Defender's accepted production bytes.
    judge = _review_v2(
        "pass",
        "The accepted production mutation closes the named attack.",
        [_finding(
            finding_id="race_a_closed",
            criterion_id="attack_execution",
            severity="High",
            disposition="dismissed",
            category="dismissed_attack",
            excerpt="defender-mutated",
            targets=["race_a"],
        )],
        sources_reviewed=["artifact", "prior:breaker:race_a"],
    )
    scripted = _BreachBackend(
        [
            _breaker_with_attacks("race_a"),
            _implementation_response(),
            _implementation_response(),
            judge,
        ],
        mutate_production=True,
        bounded=bounded,
        unbounded=unbounded,
    )
    _patch_breach_backend(monkeypatch, scripted)
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    from crucible.workflows.breach import main

    rc = main(
        ["--spec", str(corpus.spec_dir), "--diff", str(diff), "--max-rounds", "1"],
        development_budget_ledger=_ReplayedLedger() if ledger else None,
    )
    run_dir = sorted((corpus.spec_dir / "runs").glob("*breach*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    return rc, scripted, summary, source_before


_DEFENDER_BYTES = b"defender-mutated\n"


def test_breach_exact_round_proceeds_with_the_defender_bytes(tmp_path, monkeypatch):
    """The baseline the bounded rounds below are compared with."""

    rc, scripted, summary, source_before = _breach_round(tmp_path, monkeypatch)

    assert rc == 0
    assert len(scripted.calls) == 4
    assert summary["status"] == "proceed"
    assert summary["rounds"][0]["skip_reason"] is None
    assert (tmp_path / "file").read_bytes() == _DEFENDER_BYTES != source_before
    assert "server_error_cost_bound" not in summary["costs"]


@pytest.mark.parametrize("bounded_call", [1, 2, 3, 4])
def test_breach_goes_on_past_a_bounded_role_call(tmp_path, monkeypatch, bounded_call):
    rc, scripted, summary, _ = _breach_round(
        tmp_path, monkeypatch, bounded=(bounded_call,),
    )

    # The same outcome as the exact round above.
    assert rc == 0
    assert len(scripted.calls) == 4
    assert summary["status"] == "proceed"
    assert summary["rounds"][0]["skip_reason"] is None
    # The Defender's accepted bytes are kept (a bounded Test Author or
    # Defender call is not an incomplete-accounting mutation).
    assert (tmp_path / "file").read_bytes() == _DEFENDER_BYTES
    costs = summary["costs"]
    # Raw debt stays visible; the bound explains it.
    assert costs["accounting_debt"] is True
    assert costs["server_error_cost_bound"]["covered"] is True
    assert costs["server_error_cost_bound"]["lost_attempts"] == 1
    assert server_error_summary_covered(costs) is not None


def test_breach_without_a_ledger_still_stops_on_a_bounded_call(tmp_path, monkeypatch):
    rc, scripted, summary, _ = _breach_round(
        tmp_path, monkeypatch, bounded=(1,), ledger=False,
    )

    assert rc == 3
    assert len(scripted.calls) == 1
    assert summary["status"] == "incomplete_accounting"
    assert summary["rounds"][0]["skip_reason"] == "breaker_accounting_debt"


def test_breach_an_unbounded_call_beside_a_bounded_one_still_stops(
    tmp_path, monkeypatch,
):
    rc, scripted, summary, source_before = _breach_round(
        tmp_path, monkeypatch, bounded=(1,), unbounded=(3,),
    )

    assert rc == 3
    assert len(scripted.calls) == 3
    assert summary["status"] == "incomplete_accounting"
    assert summary["rounds"][0]["skip_reason"] == "defender_accounting_debt"
    assert (tmp_path / "file").read_bytes() == source_before
    assert summary["costs"]["server_error_cost_bound"]["covered"] is False


# --- Tier ----------------------------------------------------------------


class _Handle:
    def __init__(self):
        self.summaries = []

    def write_summary(self, summary):
        self.summaries.append(json.loads(json.dumps(summary)))


def _bounded_record():
    result = srv_result()
    return SimpleNamespace(
        cost_usd=result.usage.cost_usd,
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        cache_creation_tokens=0,
        cache_read_tokens=0,
        cost_bounds=result.usage.cost_bounds,
        execution_completeness=result.completeness,
        pricing_evidence=result.pricing_evidence,
        accounting_debt=("token_usage_complete", "cost_complete"),
    )


@pytest.mark.parametrize("admission", [True, False])
def test_tier_completed_call_notes_no_debt_for_an_admitted_bound(admission):
    costs = CostAccumulator(max_cost_usd=10.0, server_error_admission=admission)
    record = _bounded_record()

    tier_workflow._record_completed_call(
        _Handle(), {}, costs,
        role="tier_completeness", usage=record, backend_name="openai_compat",
        model=MODEL, accounting_debt=record.accounting_debt,
    )

    assert costs.server_error_budget_covered is admission
    assert costs.to_dict()["accounting_debt"] is True


@pytest.mark.parametrize("admission", [True, False])
def test_tier_record_admission_follows_the_accumulator_flag_alone(admission):
    costs = CostAccumulator(max_cost_usd=10.0, server_error_admission=admission)

    assert tier_workflow._server_error_record_admitted(costs, _bounded_record()) is admission


def _deferred_handle(costs_summary: dict):
    handle = tier_workflow._DeferredTierRunHandle(SimpleNamespace(finalized=False))
    handle._latest_summary = {"costs": costs_summary}
    return handle


def test_tier_cleanup_failure_keeps_no_debt_terminal_for_an_admitted_bound():
    costs = CostAccumulator(max_cost_usd=10.0, server_error_admission=True)
    costs.record(
        role="tier_completeness", usage=_bounded_record(),
        backend_name="openai_compat", model=MODEL,
    )
    assert costs.server_error_budget_covered is True

    handle = _deferred_handle(costs.to_dict())

    assert handle.cleanup_failure_terminal(RuntimeError("cleanup")) is None


def test_tier_cleanup_failure_still_keeps_other_debt_beside_a_bound():
    costs = CostAccumulator(max_cost_usd=10.0, server_error_admission=True)
    costs.record(
        role="tier_completeness", usage=_bounded_record(),
        backend_name="openai_compat", model=MODEL,
    )
    costs.note_accounting_debt(role="implementer", missing=("cost_complete",))

    handle = _deferred_handle(costs.to_dict())

    assert handle.cleanup_failure_terminal(RuntimeError("cleanup")) is not None


def _bounded_implementer_result() -> InvocationResult:
    """A served implementer reply after one recovered 503, replayable."""

    result = srv_result()
    return replace(
        result,
        final_message="DONE",
        transcript=(Message(role="assistant", content="DONE"),),
    )


def _run_finalization(tmp_path, monkeypatch, *, ledger, result_factory):
    from crucible.workflows import _build_verify
    from crucible.workflows.tier import run_tier

    repo, corpus = _setup_authoring_finalization(tmp_path)

    class Backend(_MutationBackend):
        def invoke(self, invocation):
            self.calls.append("s0")
            (self.repo / "a.py").write_text("# bounded source\n", encoding="utf-8")
            return result_factory()

    backend = Backend(repo, raise_s0=False)
    _patch_tier_backend(monkeypatch, backend)
    gate_calls = 0

    def _gate(*args, **kwargs):
        nonlocal gate_calls
        gate_calls += 1
        if gate_calls == 1:
            (repo / "qualification.json").write_text(
                '{"qualified":true}\n', encoding="utf-8",
            )
        _build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="test_authoring_finalizer",
            succeeded=True,
        )
        return _successful_authoring_gate_outcome()

    monkeypatch.setattr(
        "crucible.workflows.tier._build_verify.build_and_verify", _gate,
    )
    rc = run_tier(
        spec=corpus.spec_dir,
        tier_id="t0",
        cwd=str(repo),
        max_concurrent_slices=2,
        build_retries=0,
        skip_build_verify=False,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        skip_review=True,
        development_budget_ledger=_ReplayedLedger() if ledger else None,
    )
    latest = corpus.latest_spec()
    implementation = corpus.get_record(
        latest.implementation_refs[-1], as_type=Implementation,
    )
    evidence = json.loads(
        corpus.get_artifact(
            implementation.artifacts["authoring_finalization_evidence"]
        ).decode("utf-8")
    )
    run_dir = max((corpus.spec_dir / "runs").iterdir())
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    return rc, implementation, evidence, summary


def test_tier_finalization_admits_a_replayed_bound_under_a_ledger(
    tmp_path, monkeypatch,
):
    rc, implementation, evidence, summary = _run_finalization(
        tmp_path, monkeypatch, ledger=True,
        result_factory=_bounded_implementer_result,
    )

    assert evidence["status"] == "succeeded"
    assert rc == 0
    assert summary["status"] == "complete"
    assert summary["costs"]["accounting_debt"] is True
    assert summary["costs"]["server_error_cost_bound"]["covered"] is True
    assert implementation.accounting_debt == ("token_usage_complete", "cost_complete")


def test_tier_finalization_without_a_ledger_still_skips_a_bounded_result(
    tmp_path, monkeypatch,
):
    rc, _, evidence, summary = _run_finalization(
        tmp_path, monkeypatch, ledger=False,
        result_factory=_bounded_implementer_result,
    )

    assert rc == 1
    assert evidence["status"] == "skipped"
    assert evidence["skip_reason"] == "accounting_incomplete"
    assert "server_error_cost_bound" not in summary["costs"]


def test_tier_finalization_skips_a_bound_that_does_not_replay(tmp_path, monkeypatch):
    def _foreign_trace():
        result = _bounded_implementer_result()
        return replace(
            result,
            execution_trace=replace(result.execution_trace, backend="another_adapter"),
        )

    rc, _, evidence, _ = _run_finalization(
        tmp_path, monkeypatch, ledger=True, result_factory=_foreign_trace,
    )

    assert rc == 1
    assert evidence["status"] == "skipped"
    assert evidence["skip_reason"] == "accounting_incomplete"


class _PricedImplementer(_OneShotImplementer):
    def invoke(self, invocation):
        result = super().invoke(invocation)
        usage = result.usage
        return replace(
            result,
            pricing_evidence=UsagePricingEvidence(
                (UsagePricingSegment(
                    usage.input_tokens, usage.output_tokens, 0, 0, usage.cost_usd,
                ),),
                complete=True,
            ),
        )


def _child_costs(*, extra_unbounded: bool = False, exact: bool = False) -> dict:
    child = CostAccumulator(server_error_admission=True)
    record = _bounded_record()
    if exact:
        record = SimpleNamespace(
            cost_usd=record.cost_usd, input_tokens=record.input_tokens,
            output_tokens=record.output_tokens, cache_creation_tokens=0,
            cache_read_tokens=0,
            pricing_evidence=replace(record.pricing_evidence, complete=True),
        )
    child.record(
        role="impl_breaker", usage=record,
        backend_name="openai_compat", model=MODEL,
    )
    if extra_unbounded:
        child.record(
            role="breach_judge",
            usage=SimpleNamespace(
                cost_usd=0.001, input_tokens=5, output_tokens=1,
                cache_creation_tokens=0, cache_read_tokens=0,
                accounting_debt=("token_usage_complete", "cost_complete"),
            ),
            backend_name="openai_compat", model=MODEL,
            pricing_evidence=UsagePricingEvidence(
                (UsagePricingSegment(5, 1, 0, 0, 0.001),), complete=False,
            ),
        )
    return child.to_dict()


def _run_tier_with_child(tmp_path, monkeypatch, *, child_costs, ledger=True):
    from crucible.common.policies import BreachPolicy, ReviewPolicy
    from crucible.workflows.tier import run_tier

    repo, spec_dir, _ = _setup_tier(tmp_path, monkeypatch)
    backend = _PricedImplementer(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *args, routing=None, log_dir=None, cwd=None,
        config_path=None, spec_dir=None, **kwargs: backend,
    )

    def _breach(argv, *, fresh_lineage, development_budget_ledger):
        child_corpus = Corpus(Path(argv[argv.index("--spec") + 1]))
        with open_run_with_capture(child_corpus, "breach") as child:
            child.write_summary({
                "status": "no_attacks",
                "spent_usd": child_costs["total_usd"],
                "costs": child_costs,
                "rounds": [],
            })
            child.finalize(RunResult(
                status="no_attacks", cost_usd=child_costs["total_usd"],
            ))
        return 0

    monkeypatch.setattr("crucible.workflows.tier.breach_workflow.main", _breach)
    rc = run_tier(
        spec=spec_dir,
        tier_id="t0",
        cwd=str(repo),
        budget_usd=5.0,
        skip_build_verify=True,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        breach_policy=BreachPolicy(enabled=True, max_rounds=1),
        review_policy=ReviewPolicy(rubrics=()),
        build_retries=2,
        development_budget_ledger=_ReplayedLedger() if ledger else None,
    )
    summary, _ = _tier_documents(spec_dir)
    return rc, summary


@pytest.mark.timeout(300)
def test_tier_folds_a_bounded_breach_child_with_its_bounds(tmp_path, monkeypatch):
    child_costs = _child_costs()
    assert server_error_summary_covered(child_costs) is not None

    (tmp_path / "exact").mkdir()
    (tmp_path / "bounded").mkdir()
    exact_rc, exact_summary = _run_tier_with_child(
        tmp_path / "exact", monkeypatch, child_costs=_child_costs(exact=True),
    )
    rc, summary = _run_tier_with_child(
        tmp_path / "bounded", monkeypatch, child_costs=child_costs,
    )

    assert exact_summary["status"] != "incomplete_accounting"
    assert summary["status"] == exact_summary["status"]
    assert rc == exact_rc
    reconciliation = summary["phase_3_breach"]["cost_reconciliation"]
    assert reconciliation["pricing_source"] == "child_call_ledger"
    assert reconciliation["server_error_bound_calls"] == 1
    # Raw debt stays on the child's evidence.
    assert reconciliation["accounting_debt"] == ["cost_complete", "token_usage_complete"]
    assert reconciliation["pricing_evidence_complete"] is False
    assert summary["token_rollup_incomplete"] is False
    costs = summary["costs"]
    assert costs["accounting_debt"] is True
    assert costs["server_error_cost_bound"]["covered"] is True
    assert costs["server_error_cost_bound"]["lost_attempts"] == 1
    covered = server_error_summary_covered(costs)
    assert covered is not None
    assert [item["role"] for item in costs["server_error_bounds_by_call"]] == [
        "impl_breaker",
    ]
    assert costs["remaining_usd"] == pytest.approx(
        5.0 - costs["total_usd"] - costs["server_error_cost_bound"]["server_error_excess_usd"]
    )


def test_tier_without_a_ledger_does_not_fold_a_bounded_child(tmp_path, monkeypatch):
    rc, summary = _run_tier_with_child(
        tmp_path, monkeypatch, child_costs=_child_costs(), ledger=False,
    )

    assert rc == 1
    assert summary["status"] == "incomplete_accounting"
    assert "server_error_bound_calls" not in (
        summary["phase_3_breach"]["cost_reconciliation"]
    )


def test_tier_an_unbounded_child_call_beside_a_bounded_one_still_stops(
    tmp_path, monkeypatch,
):
    child_costs = _child_costs(extra_unbounded=True)
    assert server_error_summary_covered(child_costs) is None

    rc, summary = _run_tier_with_child(
        tmp_path, monkeypatch, child_costs=child_costs,
    )

    assert rc == 1
    assert summary["status"] == "incomplete_accounting"
    assert summary["token_rollup_incomplete"] is True
    assert "server_error_bound_calls" not in (
        summary["phase_3_breach"]["cost_reconciliation"]
    )


# --- planning callers hand the flag to the review module -------------------


@pytest.mark.parametrize("admission", [True, False])
def test_plan_review_hands_its_admission_to_the_review_module(monkeypatch, admission):
    from crucible.workflows import plan as plan_workflow

    seen = {}
    verdict = SimpleNamespace(artifacts={}, accounting_debt=())

    def _strict_review(*args, **kwargs):
        seen.update(kwargs)
        return verdict

    monkeypatch.setattr(plan_workflow, "strict_review", _strict_review)
    monkeypatch.setattr(plan_workflow, "is_review_infrastructure_failure", lambda v: False)

    assert plan_workflow._plan_review(
        [], b"artifact", kind="critic", server_error_admission=admission,
    ) is verdict
    assert seen.get("server_error_admission", False) is admission


@pytest.mark.parametrize("admission", [True, False])
def test_plan_selection_hands_its_admission_to_the_review_module(
    tmp_path, monkeypatch, admission,
):
    from crucible.workflows import _plan_selection
    from tests.test_plan_selection import _Backend, _candidate, _spec

    seen = {}
    original = _plan_selection.review

    def _review_spy(*args, **kwargs):
        seen.update(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(_plan_selection, "review", _review_spy)
    corpus = Corpus(tmp_path)
    spec = _spec()
    corpus.put_spec(spec)
    candidates = (_candidate(corpus, "a"), _candidate(corpus, "b"))

    result = _plan_selection.select_plan_candidate(
        spec, candidates, backend=_Backend(), corpus=corpus,
        server_error_admission=admission,
    )

    assert result.error is None
    assert seen.get("server_error_admission", False) is admission


# --- the run's admission reaches every review and completion call ----------


def test_breach_hands_its_admission_to_review_and_completion(tmp_path, monkeypatch):
    from crucible.workflows import breach as breach_module

    seen: list[tuple[str, object]] = []
    review = breach_module.review
    normalize = breach_module.normalize_implementer_completion

    def _review_spy(*args, **kwargs):
        seen.append(("review", kwargs.get("server_error_admission")))
        return review(*args, **kwargs)

    def _normalize_spy(*args, **kwargs):
        seen.append(("completion", kwargs.get("server_error_admission")))
        return normalize(*args, **kwargs)

    monkeypatch.setattr(breach_module, "review", _review_spy)
    monkeypatch.setattr(
        breach_module, "normalize_implementer_completion", _normalize_spy,
    )
    (tmp_path / "ledger").mkdir()
    (tmp_path / "none").mkdir()
    _breach_round(tmp_path / "ledger", monkeypatch)
    with_ledger = list(seen)
    seen.clear()
    _breach_round(tmp_path / "none", monkeypatch, ledger=False)

    assert {kind for kind, _ in with_ledger} == {"review", "completion"}
    assert all(flag is True for _, flag in with_ledger)
    assert seen and all(flag is False for _, flag in seen)


def _bounded_verdict(rubric_name: str, artifact_ref, *, bounded: bool = True):
    from assay import ReviewCoverage, Verdict

    result = srv_result()
    return Verdict(
        rubric=rubric_name,
        decision="pass",
        findings=(),
        artifact_ref=artifact_ref,
        artifact_commit=None,
        reasoning="complete review",
        coverage=ReviewCoverage(complete=True, sources_reviewed=("artifact",), omissions=()),
        backend_name="openai_compat",
        transcript_ref=None,
        cost_usd=result.usage.cost_usd,
        execution=None,
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        cache_creation_tokens=0,
        cache_read_tokens=0,
        execution_completeness=_INCOMPLETE,
        pricing_evidence=result.pricing_evidence,
        cost_bounds=result.usage.cost_bounds if bounded else None,
    )


def _run_tier_reviews(tmp_path, monkeypatch, *, ledger=True, unbounded=()):
    from crucible.common.policies import BreachPolicy, ReviewPolicy
    from crucible.workflows.tier import run_tier

    repo, spec_dir, _ = _setup_tier(tmp_path, monkeypatch)
    backend = _PricedImplementer(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *args, routing=None, log_dir=None, cwd=None,
        config_path=None, spec_dir=None, **kwargs: backend,
    )
    calls: list[tuple[str, object]] = []

    def _review(artifact, rubric, *, corpus, **kwargs):
        calls.append((rubric.name, kwargs.get("server_error_admission")))
        artifact_ref = corpus.put_artifact(
            artifact if isinstance(artifact, bytes) else str(artifact).encode(),
            kind="analysis_inputs",
            name_hint=f"{rubric.name}.bin",
        )
        return _bounded_verdict(
            rubric.name, artifact_ref, bounded=rubric.name not in unbounded,
        )

    completions: list[object] = []
    normalize = tier_workflow._normalize_implementer_completion

    def _normalize_spy(*args, **kwargs):
        completions.append(kwargs.get("server_error_admission"))
        return normalize(*args, **kwargs)

    monkeypatch.setattr("crucible.workflows.tier.review", _review)
    monkeypatch.setattr(
        tier_workflow, "_normalize_implementer_completion", _normalize_spy,
    )
    rc = run_tier(
        spec=spec_dir,
        tier_id="t0",
        cwd=str(repo),
        budget_usd=5.0,
        skip_build_verify=True,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        breach_policy=BreachPolicy(enabled=False),
        review_policy=ReviewPolicy(rubrics=("diff_scope", "tier_completeness")),
        build_retries=2,
        development_budget_ledger=_ReplayedLedger() if ledger else None,
    )
    summary, _ = _tier_documents(spec_dir)
    return rc, summary, calls, completions


def test_tier_reviews_go_on_past_a_bounded_verdict_under_a_ledger(
    tmp_path, monkeypatch,
):
    rc, summary, calls, completions = _run_tier_reviews(tmp_path, monkeypatch)

    assert [name for name, _ in calls] == ["diff_scope", "tier_completeness"]
    assert all(flag is True for _, flag in calls)
    assert completions and all(flag is True for flag in completions)
    assert summary["status"] == "complete"
    assert rc == 0
    assert summary["costs"]["server_error_cost_bound"]["covered"] is True
    assert summary["costs"]["server_error_cost_bound"]["lost_attempts"] == 2


def test_tier_reviews_without_a_ledger_still_stop_on_a_bounded_verdict(
    tmp_path, monkeypatch,
):
    rc, summary, calls, completions = _run_tier_reviews(
        tmp_path, monkeypatch, ledger=False,
    )

    assert rc == 1
    assert [name for name, _ in calls] == ["diff_scope"]
    assert all(flag is False for _, flag in calls)
    assert all(flag is False for flag in completions)
    assert summary["status"] == "incomplete_accounting"


def test_tier_an_unbounded_verdict_beside_a_bounded_one_still_stops(
    tmp_path, monkeypatch,
):
    rc, summary, calls, _ = _run_tier_reviews(
        tmp_path, monkeypatch, unbounded=("tier_completeness",),
    )

    assert rc == 1
    assert [name for name, _ in calls] == ["diff_scope", "tier_completeness"]
    assert summary["status"] == "incomplete_accounting"
    assert summary["costs"]["server_error_cost_bound"]["covered"] is False
