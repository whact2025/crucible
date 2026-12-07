# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A recovered server-error bound in the planning path and the Architect walk.

Each admission is by the exact recovered server-error policy only, and only
in a run whose budget ledger replayed the call (the accumulator's admission
flag). Raw debt and incompleteness flags stay on the records; the worst case
counts against the budget.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import math
from pathlib import Path
from types import SimpleNamespace

from assay import (
    ExecutionCompleteness,
    Invocation,
    PlanOutcome,
    Usage,
    UsageCostBounds,
    UsagePricingEvidence,
)
from assay.corpus.runs import RunResult
from assay.corpus.store import Corpus
from assay.types.findings import ReviewCoverage, Verdict
import pytest

from crucible.backends import server_error_bound as seb
from crucible.common.cost import CostAccumulator
from crucible.workflows import architect as arch
from crucible.workflows import plan as plan_workflow
from crucible.workflows._development_budget import (
    DevelopmentBudgetPolicy,
    RoleAllocation,
)
from crucible.workflows._diagnostic_cost import server_error_summary_covered
from crucible.workflows._run import open_run_with_capture

from tests.test_plan_selection import _spec
from tests.test_server_error_bound import MODEL, ROW, _cost, srv_result
from tests.test_workflows_architect_costs import (
    _architect_summary,
    _make_corpus,
    _make_impl,
    _three_tier_dag,
)


UPPER = seb.request_upper_bound_usd(ROW, input_bound_tokens=5000, output_limit_tokens=1000)
SERVED = _cost(100, 20)


@pytest.fixture(autouse=True)
def _price_row(monkeypatch):
    def lookup(model):
        if model != MODEL:
            raise ValueError("no price row")
        return ROW

    monkeypatch.setattr(seb, "pricing_for_model", lookup)


@pytest.fixture(autouse=True)
def _no_plan_provenance(monkeypatch):
    monkeypatch.setattr(
        arch, "plan_contract_fingerprint", lambda *args, **kwargs: "sha256:" + "a" * 64,
    )
    monkeypatch.setattr(
        arch, "bind_plan_contract",
        lambda corpus, staged_spec, *, fingerprint: staged_spec,
    )


class _Backend:
    name = "openai_compat"
    model = MODEL
    features = SimpleNamespace(usd_limit="post_hoc")

    def __init__(self, *results):
        self.results = list(results)

    def invoke(self, invocation):
        return self.results.pop(0)


def _invocation() -> Invocation:
    return Invocation(system="s", user="u", tools=None, max_turns=1, budget_usd=1.0)


def _record(acc: CostAccumulator, result, role: str = "architect_critic") -> None:
    acc.record(
        role=role, usage=result.usage, backend_name="openai_compat", model=MODEL,
        pricing_evidence=result.pricing_evidence,
    )


def _unbounded_incomplete():
    """A served reply after an unknown attempt with no bound."""

    result = srv_result()
    return replace(result, usage=replace(result.usage, cost_bounds=None))


# --- the planning wrapper -------------------------------------------------


@pytest.mark.parametrize("admission", [True, False])
def test_planning_wrapper_admits_a_recovered_server_error_only_under_admission(admission):
    usage = CostAccumulator(server_error_admission=admission)
    backend = arch._PlanningUsageBackend(
        _Backend(srv_result()), role="architect_critic", usage=usage,
    )
    if admission:
        result = backend.invoke(_invocation())
        assert result.usage.cost_bounds is not None
        summary = usage.to_dict()
        assert summary["accounting_debt"] is False
        assert summary["server_error_cost_bound"]["covered"] is True
        # The raw evidence stays incomplete.
        assert summary["pricing_evidence"]["complete"] is False
    else:
        with pytest.raises(arch._PlanningAccountingIncomplete):
            backend.invoke(_invocation())
        assert usage.to_dict()["accounting_debt"] is True


def test_planning_wrapper_still_stops_an_unbounded_unknown_attempt():
    usage = CostAccumulator(server_error_admission=True)
    backend = arch._PlanningUsageBackend(
        _Backend(_unbounded_incomplete()), role="architect_critic", usage=usage,
    )
    with pytest.raises(arch._PlanningAccountingIncomplete):
        backend.invoke(_invocation())


def test_planning_wrapper_stops_a_bound_that_does_not_replay():
    usage = CostAccumulator(server_error_admission=True)
    backend = arch._PlanningUsageBackend(
        _Backend(srv_result(upper_scale=1.5)), role="architect_critic", usage=usage,
    )
    with pytest.raises(arch._PlanningAccountingIncomplete):
        backend.invoke(_invocation())


# --- the pricing summary projection ----------------------------------------


def test_projection_is_valid_only_when_every_incomplete_call_is_an_admitted_bound():
    admitted = CostAccumulator(server_error_admission=True)
    _record(admitted, srv_result(served=((7, 3),)), role="architect_planner")
    _record(admitted, srv_result())
    projection = arch._pricing_summary_projection(admitted.to_dict(), label="t")
    assert projection.valid, projection.error
    assert [entry["call_index"] for entry in projection.server_error_bounds_by_call] == [0, 1]
    assert projection.server_error_lost_attempts == 2
    assert projection.server_error_excess_usd == pytest.approx(2 * UPPER)

    not_admitted = CostAccumulator()
    _record(not_admitted, srv_result())
    assert not arch._pricing_summary_projection(not_admitted.to_dict(), label="t").valid

    # A noted debt beside the bound leaves the summary unexplained.
    mixed = CostAccumulator(server_error_admission=True)
    _record(mixed, srv_result())
    mixed.note_accounting_debt(role="architect_judge", missing=("cost_complete",))
    assert not arch._pricing_summary_projection(mixed.to_dict(), label="t").valid


# --- the plan-outcome pricing reconciliation ---------------------------------


def _outcome_from(result, *, completeness=None) -> PlanOutcome:
    usage = result.usage
    return PlanOutcome(
        spec=None, candidate_dag=None, candidate_ref=None, decision="accepted",
        status="accepted", rounds_used=1, final_critic_decision="pass",
        final_judge_decision="pass", reason="t", cost_usd=usage.cost_usd,
        input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
        cache_creation_tokens=0, cache_read_tokens=0,
        pricing_evidence=result.pricing_evidence,
        execution_completeness=completeness or result.completeness,
    )


def test_plan_outcome_reconciliation_admits_a_delta_of_admitted_bounds_only():
    planning = CostAccumulator(server_error_admission=True)
    before = planning.to_dict()
    result = srv_result()
    _record(planning, result, role="architect_planner")
    arch._require_plan_outcome_pricing_reconciliation(
        outcome=_outcome_from(result), usage_before=before,
        planning_usage=planning, role="architect_planning",
    )

    # The same delta without admission stays incomplete accounting.
    closed = CostAccumulator()
    before = closed.to_dict()
    _record(closed, result, role="architect_planner")
    with pytest.raises(arch._PlanningAccountingIncomplete):
        arch._require_plan_outcome_pricing_reconciliation(
            outcome=_outcome_from(result), usage_before=before,
            planning_usage=closed, role="architect_planning",
        )


def test_plan_outcome_reconciliation_rejects_an_unexplained_call_in_the_delta():
    planning = CostAccumulator(server_error_admission=True)
    before = planning.to_dict()
    bounded = srv_result()
    other = _unbounded_incomplete()
    _record(planning, bounded, role="architect_planner")
    _record(planning, other)
    combined = replace(
        bounded,
        usage=Usage(
            input_tokens=200, output_tokens=40, cost_usd=2 * SERVED,
            cache_creation_tokens=0, cache_read_tokens=0,
        ),
        pricing_evidence=UsagePricingEvidence(
            bounded.pricing_evidence.segments + other.pricing_evidence.segments,
            complete=False,
        ),
    )
    with pytest.raises(arch._PlanningAccountingIncomplete):
        arch._require_plan_outcome_pricing_reconciliation(
            outcome=_outcome_from(combined), usage_before=before,
            planning_usage=planning, role="architect_planning",
        )


# --- the authoritative cost summary ------------------------------------------


def test_authoritative_summary_keeps_raw_flags_and_debits_the_worst_case():
    planning = CostAccumulator(server_error_admission=True)
    _record(planning, srv_result(), role="architect_planner")
    summary = arch._authoritative_cost_summary(
        CostAccumulator(server_error_admission=True), budget_usd=1.0,
        spent_usd=SERVED, planning_usage=planning,
    )
    assert summary["pricing_rollup_incomplete"] is True
    assert summary["accounting_debt"] is True
    assert summary["pricing_evidence"]["complete"] is False
    assert summary["remaining_usd"] == pytest.approx(round(1.0 - SERVED - UPPER, 6))
    block = summary["server_error_cost_bound"]
    assert block["covered"] is True and block["lost_attempts"] == 1
    assert block["cost_upper_usd"] == pytest.approx(SERVED + UPPER)
    assert server_error_summary_covered(summary) is not None

    # Any other cause keeps the fail-closed zero.
    blocked = arch._authoritative_cost_summary(
        CostAccumulator(server_error_admission=True), budget_usd=1.0,
        spent_usd=SERVED, planning_usage=planning, accounting_incomplete=True,
    )
    assert blocked["remaining_usd"] == 0.0
    assert blocked["server_error_cost_bound"]["covered"] is False
    assert server_error_summary_covered(blocked) is None


def test_authoritative_summary_offsets_tier_bounds_into_the_whole_ledger():
    planning = CostAccumulator(server_error_admission=True)
    _record(planning, srv_result(served=((7, 3),)), role="architect_planner")
    tier = CostAccumulator(server_error_admission=True)
    _record(tier, srv_result(), role="implementer")
    projection = arch._pricing_summary_projection(tier.to_dict(), label="tier")
    summary = arch._authoritative_cost_summary(
        CostAccumulator(server_error_admission=True), budget_usd=1.0,
        spent_usd=_cost(7, 3) + SERVED, planning_usage=planning,
        tier_pricing_evidence_by_call=projection.calls,
        tier_pricing_evidence_active=True,
        tier_input_tokens=100, tier_output_tokens=20,
        tier_server_error_bounds_by_call=projection.server_error_bounds_by_call,
    )
    assert [e["call_index"] for e in summary["server_error_bounds_by_call"]] == [0, 1]
    assert summary["server_error_cost_bound"]["covered"] is True
    assert server_error_summary_covered(summary) is not None
    assert summary["remaining_usd"] == pytest.approx(
        round(1.0 - _cost(7, 3) - SERVED - 2 * UPPER, 6)
    )


# --- the Architect walk end to end (B1) -------------------------------------


def _policy() -> DevelopmentBudgetPolicy:
    return DevelopmentBudgetPolicy(
        task_budget_usd=1.0, planning_review_cap_usd=0.4,
        implementation_verifier_reserve_usd=0.5, contingency_usd=0.1,
        roles=(RoleAllocation(
            role="implementer", group="implementation_verifier", max_calls=2,
            max_output_tokens=100_000, max_wall_seconds=600.0, max_cost_usd=0.5,
        ),),
    )


def _install_walk(monkeypatch, *, tier_result):
    dag = replace(_three_tier_dag(), tiers=_three_tier_dag().tiers[:1])

    class _Pool:
        def get(self, *args, **kwargs):
            return _Backend(srv_result())

    @contextmanager
    def _pool(*args, **kwargs):
        yield _Pool()

    def _run_plan(spec, **kwargs):
        result = kwargs["planner_backend"].invoke(_invocation())
        return replace(
            _outcome_from(result), spec=spec.with_tier_dag(dag), candidate_dag=dag,
        )

    def _run_tier(**kwargs):
        corpus = Corpus(kwargs["spec"])
        current = corpus.latest_spec()
        usage = tier_result.usage
        impl = replace(
            _make_impl(corpus, slice_id=kwargs["tier_id"], cost=usage.cost_usd,
                       input_tokens=usage.input_tokens, output_tokens=usage.output_tokens),
            execution=replace(
                _make_impl(corpus, slice_id="x", cost=0.0).execution,
                backend="openai_compat", model=MODEL,
            ),
            execution_completeness=tier_result.completeness,
            pricing_evidence=tier_result.pricing_evidence,
            cache_creation_tokens=0, cache_read_tokens=0,
            cost_bounds=usage.cost_bounds,
        )
        corpus.put_record(impl, kind="implementations")
        corpus.put_spec(current.with_implementation(impl))
        child_costs = CostAccumulator(
            server_error_admission=kwargs.get("development_budget_ledger") is not None,
        )
        _record(child_costs, tier_result, role="implementer")
        with open_run_with_capture(corpus, "tier") as child:
            child.write_summary({
                "tier_id": kwargs["tier_id"], "status": "complete",
                "costs": child_costs.to_dict(),
            })
            child.finalize(RunResult(status="complete", cost_usd=usage.cost_usd))
        return 0

    monkeypatch.setattr(arch, "backend_pool", _pool)
    monkeypatch.setattr(arch, "load_rubric", lambda name: name)
    monkeypatch.setattr(arch, "run_plan", _run_plan)
    monkeypatch.setattr(arch, "run_tier", _run_tier)


def test_b1_a_recovered_server_error_in_planning_and_in_a_tier_ends_complete(
    tmp_path: Path, monkeypatch,
):
    corpus = _make_corpus(tmp_path)
    _install_walk(monkeypatch, tier_result=srv_result())

    rc = arch.run_architect(
        planner_count=1, spec=Path(corpus.spec_dir), cwd=str(tmp_path),
        budget_usd=1.0, skip_validate=True, development_budget_policy=_policy(),
    )

    summary = _architect_summary(corpus)
    assert summary["status"] == "complete", summary.get("status")
    assert rc == 0
    costs = summary["costs"]
    # The raw truth stays visible; the walk did not end on it.
    assert costs["pricing_rollup_incomplete"] is True
    assert costs["accounting_debt"] is True
    block = costs["server_error_cost_bound"]
    assert block["covered"] is True and block["lost_attempts"] == 2
    assert block["cost_upper_usd"] == pytest.approx(2 * SERVED + 2 * UPPER)
    assert costs["remaining_usd"] == pytest.approx(round(1.0 - 2 * SERVED - 2 * UPPER, 6))
    assert server_error_summary_covered(costs) is not None
    assert summary["tier_results"][0]["cost_rollup_incomplete"] is False


def test_the_summary_the_walk_writes_reaches_the_benchmark_row_as_a_range(
    tmp_path: Path, monkeypatch,
):
    # The seam between the two halves: the cost summary the real walk writes
    # (not one built by hand) is what the benchmark product rolls up and
    # turns into its row.
    from crucible.workflows import deepswe as deepswe_workflow

    corpus = _make_corpus(tmp_path)
    _install_walk(monkeypatch, tier_result=srv_result())
    assert arch.run_architect(
        planner_count=1, spec=Path(corpus.spec_dir), cwd=str(tmp_path),
        budget_usd=1.0, skip_validate=True, development_budget_policy=_policy(),
    ) == 0
    costs = _architect_summary(corpus)["costs"]

    admitting = CostAccumulator(server_error_admission=True)
    total = deepswe_workflow._rollup_architect_cost(admitting, costs, task_id="task")
    assert admitting.server_error_budget_covered is True
    assert admitting.to_dict()["unloaded_refs"] == 0
    assert admitting.budget_cost_usd == pytest.approx(total + 2 * UPPER)

    row = deepswe_workflow._server_error_row_fields(costs, total)
    assert row == {
        "cost_bound_policy": seb.SERVER_ERROR_BOUND_POLICY,
        "cost_upper_bound_usd": pytest.approx(total + 2 * UPPER),
        "server_error_lost_attempts": 2,
        "rankable": False,
    }

    # A ledger that does not admit the bound keeps the task incomplete.
    closed = CostAccumulator()
    deepswe_workflow._rollup_architect_cost(closed, costs, task_id="task")
    assert closed.to_dict()["rollup_incomplete"] is True
    assert closed.server_error_budget_covered is False


def test_b1_without_a_ledger_the_same_walk_still_ends_on_accounting(
    tmp_path: Path, monkeypatch,
):
    corpus = _make_corpus(tmp_path)
    _install_walk(monkeypatch, tier_result=srv_result())

    rc = arch.run_architect(
        planner_count=1, spec=Path(corpus.spec_dir), cwd=str(tmp_path),
        budget_usd=1.0, skip_validate=True,
    )

    assert rc != 0
    assert "accounting" in _architect_summary(corpus)["status"]


def _exact_result():
    """A served reply with complete usage and no bound."""

    result = srv_result(lost=())
    return replace(
        result,
        usage=replace(result.usage, cost_bounds=None),
        completeness=replace(
            result.completeness, token_usage_complete=True, cost_complete=True,
        ),
        pricing_evidence=replace(result.pricing_evidence, complete=True),
    )


@pytest.mark.parametrize("ledger", [True, False])
def test_b1_a_server_error_only_in_planning_needs_the_ledger(
    tmp_path: Path, monkeypatch, ledger,
):
    # The tier is exact, so only the Architect's own accumulators see the
    # recovered server error of the planning call: without a ledger they
    # must not admit it.
    corpus = _make_corpus(tmp_path)
    _install_walk(monkeypatch, tier_result=_exact_result())

    rc = arch.run_architect(
        planner_count=1, spec=Path(corpus.spec_dir), cwd=str(tmp_path),
        budget_usd=1.0, skip_validate=True,
        development_budget_policy=_policy() if ledger else None,
    )

    summary = _architect_summary(corpus)
    if ledger:
        assert summary["status"] == "complete", summary.get("status")
        assert rc == 0
        assert summary["costs"]["server_error_cost_bound"]["lost_attempts"] == 1
    else:
        assert rc != 0
        assert "accounting" in summary["status"], summary.get("status")


def test_b1_an_unexplained_tier_record_still_ends_on_accounting(
    tmp_path: Path, monkeypatch,
):
    corpus = _make_corpus(tmp_path)
    _install_walk(monkeypatch, tier_result=_unbounded_incomplete())

    rc = arch.run_architect(
        planner_count=1, spec=Path(corpus.spec_dir), cwd=str(tmp_path),
        budget_usd=1.0, skip_validate=True, development_budget_policy=_policy(),
    )

    assert rc != 0
    assert _architect_summary(corpus)["status"] == "budget_accounting_incomplete"


def test_b1_unexplained_debt_only_in_the_record_accumulator_ends_on_accounting(
    tmp_path: Path, monkeypatch,
):
    # Planning and the tier carry only admitted bounds (the walk that ends
    # complete above); the final record walk alone adds a call with no bound.
    corpus = _make_corpus(tmp_path)
    _install_walk(monkeypatch, tier_result=srv_result())
    record_delta = arch._record_spec_delta_into_costs
    run_tier = arch.run_tier
    seen: dict = {}

    def _run_tier_noted(**kwargs):
        seen["tier"] = True
        return run_tier(**kwargs)

    def _record_delta_with_unexplained_debt(costs, **kwargs):
        record_delta(costs, **kwargs)
        # After the tier, the first walk fills the tier's own accumulator; the
        # second is the final walk into the run's record accumulator.
        if seen.get("tier"):
            seen["walks_after_tier"] = seen.get("walks_after_tier", 0) + 1
            if seen["walks_after_tier"] == 2:
                seen["injected"] = seen.get("injected", 0) + 1
                _record(costs, _unbounded_incomplete(), role="implementer")

    monkeypatch.setattr(arch, "run_tier", _run_tier_noted)
    monkeypatch.setattr(
        arch, "_record_spec_delta_into_costs", _record_delta_with_unexplained_debt,
    )

    rc = arch.run_architect(
        planner_count=1, spec=Path(corpus.spec_dir), cwd=str(tmp_path),
        budget_usd=1.0, skip_validate=True, development_budget_policy=_policy(),
    )

    summary = _architect_summary(corpus)
    assert seen.get("injected") == 1 and seen["walks_after_tier"] == 2
    assert rc != 0
    assert summary["status"] == "budget_accounting_incomplete"
    # The tier itself was explained; only the record accumulator was not.
    assert summary["tier_results"][0]["cost_rollup_incomplete"] is False
    assert summary["costs"]["server_error_cost_bound"]["covered"] is False


def test_the_tier_bound_counts_against_the_cumulative_budget(
    tmp_path: Path, monkeypatch,
):
    # The observed spend fits; the worst case of the lost attempts does not.
    corpus = _make_corpus(tmp_path)
    big = srv_result(lost=((503, 5000, 100_000),))
    _install_walk(monkeypatch, tier_result=big)
    budget = 1.0
    assert 2 * SERVED + UPPER < budget < 2 * SERVED + UPPER + math.fsum(
        s.upper_bound_usd for s in seb.server_error_segments(big.usage.cost_bounds)
    )

    arch.run_architect(
        planner_count=1, spec=Path(corpus.spec_dir), cwd=str(tmp_path),
        budget_usd=budget, skip_validate=True, development_budget_policy=_policy(),
    )

    summary = _architect_summary(corpus)
    assert summary["status"] == "budget_exhausted"
    assert summary["tier_results"][0]["budget_remaining_usd"] == 0.0


# --- verdicts that made no model call in the run-wide record walk -----------


def _no_call_verdict(corpus: Corpus, rubric: str = "architect_gate", kind="validate"):
    """The shape of a deterministic verdict: no backend, usage or evidence."""

    return Verdict(
        rubric=rubric, decision="pass", findings=(),
        artifact_ref=corpus.put_artifact(b"x", kind="review_inputs", name_hint=rubric),
        artifact_commit=None, reasoning="",
        coverage=ReviewCoverage(complete=True, sources_reviewed=("spec",), omissions=()),
        backend_name=None, transcript_ref=None, cost_usd=0.0, execution=None,
        kind=kind,
    )


def _bounded_impl(corpus: Corpus, result=None):
    result = result or srv_result()
    usage = result.usage
    impl = _make_impl(corpus, slice_id="s0", cost=usage.cost_usd,
                      input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
    return replace(
        impl,
        execution=replace(impl.execution, backend="openai_compat", model=MODEL),
        execution_completeness=result.completeness,
        pricing_evidence=result.pricing_evidence,
        cache_creation_tokens=0, cache_read_tokens=0,
        cost_bounds=usage.cost_bounds,
    )


def _record_walk(corpus: Corpus, *, impls=(), verdicts=()) -> CostAccumulator:
    base = corpus.latest_spec()
    current = base.with_appended_refs(
        implementation_refs=tuple(
            corpus.put_record(impl, kind="implementations") for impl in impls
        ),
        verdict_refs=tuple(
            corpus.put_record(verdict, kind="verdicts") for verdict in verdicts
        ),
    )
    costs = CostAccumulator(server_error_admission=True)
    arch._record_spec_delta_into_costs(
        costs, corpus=corpus, prior_spec=base, current_spec=current,
        pre_verdict_ref_count=len(base.verdict_refs),
        pre_implementation_ref_count=len(base.implementation_refs),
    )
    return costs


def test_record_walk_skips_verdicts_without_a_model_call_beside_a_bound(tmp_path: Path):
    corpus = _make_corpus(tmp_path)
    costs = _record_walk(
        corpus, impls=(_bounded_impl(corpus),),
        verdicts=(
            _no_call_verdict(corpus, "architect_gate"),
            _no_call_verdict(corpus, "candidate_validation"),
            _no_call_verdict(corpus, "critic_inflation", kind="inflation"),
            _no_call_verdict(corpus, "plan_selection", kind="judge"),
        ),
    )
    summary = costs.to_dict()
    assert sorted(summary["by_role"]) == ["implementer"]
    assert [call["role"] for call in summary["pricing_evidence_by_call"]] == ["implementer"]
    assert summary["server_error_cost_bound"]["covered"] is True
    assert server_error_summary_covered(summary) is not None


_COMPLETE = ExecutionCompleteness(
    token_usage_complete=True, cost_complete=True,
    terminal_complete=True, trace_complete=True,
)
_LOST_USAGE = ExecutionCompleteness(
    token_usage_complete=False, cost_complete=False,
    terminal_complete=True, trace_complete=True,
)


@pytest.mark.parametrize("change", [
    {"backend_name": "openai_compat"},
    {"model_name": MODEL},
    {"input_tokens": 5},
    {"output_tokens": 5},
    {"cost_usd": 0.001},
    {"pricing_evidence": UsagePricingEvidence(segments=(), complete=False)},
    {"execution_completeness": _COMPLETE},
    # A call that failed before any usage was known, as review records it.
    {"backend_name": "openai_compat", "model_name": MODEL,
     "execution_completeness": _LOST_USAGE,
     "pricing_evidence": UsagePricingEvidence(segments=(), complete=False)},
], ids=["backend", "model", "input", "output", "cost", "evidence", "completeness",
        "failed_call"])
def test_record_walk_books_a_verdict_with_any_call_field_as_before(tmp_path: Path, change):
    corpus = _make_corpus(tmp_path)
    verdict = replace(_no_call_verdict(corpus, "plan_judge", kind="judge"), **change)
    costs = _record_walk(corpus, impls=(_bounded_impl(corpus),), verdicts=(verdict,))
    summary = costs.to_dict()
    assert summary["by_role"]["plan_judge"]["calls"] == 1
    # The record has no evidence a bound explains, so the coverage fails.
    assert summary["server_error_cost_bound"]["covered"] is False
    assert server_error_summary_covered(summary) is None


def test_record_walk_books_a_verdict_that_carries_only_a_cost_bound(tmp_path: Path):
    corpus = _make_corpus(tmp_path)
    verdict = replace(
        _no_call_verdict(corpus, "plan_judge", kind="judge"),
        cost_bounds=srv_result().usage.cost_bounds,
    )
    costs = _record_walk(corpus, impls=(_bounded_impl(corpus),), verdicts=(verdict,))
    assert costs.to_dict()["by_role"]["plan_judge"]["calls"] == 1


@pytest.mark.parametrize("cache", [(3, 0), (0, 3)], ids=["creation", "read"])
def test_record_walk_books_a_verdict_with_cache_counts_and_no_input(
    tmp_path: Path, cache,
):
    # The cache counts make it a record, not a verdict without a call; the
    # accumulator then refuses cache counts that exceed the input tokens.
    corpus = _make_corpus(tmp_path)
    verdict = replace(
        _no_call_verdict(corpus, "plan_judge", kind="judge"),
        cache_creation_tokens=cache[0], cache_read_tokens=cache[1],
    )
    with pytest.raises(ValueError, match="cache-token subsets"):
        _record_walk(corpus, impls=(_bounded_impl(corpus),), verdicts=(verdict,))


def _install_validated_walk(monkeypatch, tmp_path: Path, *, tier_result, planning_result):
    # The architect gate validates the plan against the checkout; the slice
    # file must exist for it to pass and write its deterministic verdict.
    (tmp_path / "s0.py").write_text("value = 1\n", encoding="utf-8")
    _install_walk(monkeypatch, tier_result=tier_result)

    class _Pool:
        def get(self, *args, **kwargs):
            return _Backend(planning_result)

    @contextmanager
    def _pool(*args, **kwargs):
        yield _Pool()

    monkeypatch.setattr(arch, "backend_pool", _pool)


def _run_validated(corpus: Corpus, tmp_path: Path, *, ledger: bool = True) -> int:
    return arch.run_architect(
        planner_count=1, spec=Path(corpus.spec_dir), cwd=str(tmp_path),
        budget_usd=1.0, skip_validate=False,
        development_budget_policy=_policy() if ledger else None,
    )


def _delta_verdicts(corpus: Corpus) -> list[Verdict]:
    return [
        corpus.get_record(ref, as_type=Verdict)
        for ref in corpus.latest_spec().verdict_refs
    ]


def test_b1_with_plan_validation_on_a_recovered_server_error_still_ends_complete(
    tmp_path: Path, monkeypatch,
):
    corpus = _make_corpus(tmp_path)
    _install_validated_walk(
        monkeypatch, tmp_path, tier_result=srv_result(), planning_result=srv_result(),
    )

    rc = _run_validated(corpus, tmp_path)

    summary = _architect_summary(corpus)
    # Validation ran and wrote a verdict that made no model call.
    gates = [v for v in _delta_verdicts(corpus) if v.rubric == "architect_gate"]
    assert gates and all(
        v.backend_name is None and v.pricing_evidence is None for v in gates
    )
    assert summary["status"] == "complete", summary.get("status")
    assert rc == 0
    costs = summary["costs"]
    assert "architect_gate" not in costs["record_rollup_by_role"]
    assert costs["pricing_rollup_incomplete"] is True
    block = costs["server_error_cost_bound"]
    assert block["covered"] is True and block["lost_attempts"] == 2
    assert server_error_summary_covered(costs) is not None


@pytest.mark.parametrize("planning", ["bound", "exact"])
def test_b1_with_plan_validation_on_an_unexplained_tier_record_still_ends_on_accounting(
    tmp_path: Path, monkeypatch, planning,
):
    corpus = _make_corpus(tmp_path)
    _install_validated_walk(
        monkeypatch, tmp_path, tier_result=_unbounded_incomplete(),
        planning_result=srv_result() if planning == "bound" else _exact_result(),
    )

    rc = _run_validated(corpus, tmp_path)

    assert any(v.rubric == "architect_gate" for v in _delta_verdicts(corpus))
    assert rc != 0
    assert _architect_summary(corpus)["status"] == "budget_accounting_incomplete"


@pytest.mark.parametrize("ledger", [True, False])
def test_b1_with_plan_validation_on_and_no_server_error_ends_complete(
    tmp_path: Path, monkeypatch, ledger,
):
    corpus = _make_corpus(tmp_path)
    _install_validated_walk(
        monkeypatch, tmp_path, tier_result=_exact_result(), planning_result=_exact_result(),
    )

    rc = _run_validated(corpus, tmp_path, ledger=ledger)

    summary = _architect_summary(corpus)
    assert any(v.rubric == "architect_gate" for v in _delta_verdicts(corpus))
    assert summary["status"] == "complete", summary.get("status")
    assert rc == 0
    assert "server_error_cost_bound" not in summary["costs"]


# --- the plan workflow -----------------------------------------------------


@pytest.mark.parametrize("admission", [True, False])
def test_plan_cost_tracking_admits_only_under_admission(admission):
    backend = plan_workflow._CostTrackingBackend(
        _Backend(srv_result()), server_error_admission=admission,
    )
    if admission:
        assert backend.invoke(_invocation()).usage.cost_bounds is not None
    else:
        with pytest.raises(plan_workflow._PlanAccountingIncomplete):
            backend.invoke(_invocation())


def test_plan_cost_tracking_never_admits_under_a_diagnostic_policy():
    from crucible.backends.cost_bounds import DIAGNOSTIC_COST_POLICY

    backend = plan_workflow._CostTrackingBackend(
        _Backend(srv_result()), server_error_admission=True,
        diagnostic_cost_policy=DIAGNOSTIC_COST_POLICY,
    )
    with pytest.raises(plan_workflow._PlanAccountingIncomplete):
        backend.invoke(_invocation())


@pytest.mark.parametrize("admission", [True, False])
def test_completed_plan_call_ledger_notes_no_debt_for_an_admitted_bound(admission):
    costs = CostAccumulator(server_error_admission=admission)
    plan_workflow._CompletedPlanCallBackend(
        _Backend(srv_result()), role="plan_critic", costs=costs,
    ).invoke(_invocation())
    summary = costs.to_dict()
    assert summary["accounting_debt"] is (not admission)
    assert costs.server_error_budget_covered is admission


def _srv_verdict():
    result = srv_result()
    return SimpleNamespace(
        usage=result.usage, cost_bounds=result.usage.cost_bounds,
        execution_completeness=result.completeness,
        accounting_debt=("token_usage_complete", "cost_complete"),
        artifacts={}, findings=(), pricing_evidence=result.pricing_evidence,
        input_tokens=result.usage.input_tokens, output_tokens=result.usage.output_tokens,
        cost_usd=result.usage.cost_usd, cache_creation_tokens=0, cache_read_tokens=0,
    )


@pytest.mark.parametrize("admission", [True, False])
def test_plan_review_admits_a_bounded_verdict_only_under_admission(monkeypatch, admission):
    verdict = _srv_verdict()
    monkeypatch.setattr(plan_workflow, "strict_review", lambda *a, **k: verdict)
    monkeypatch.setattr(plan_workflow, "is_review_infrastructure_failure", lambda v: False)
    call = lambda: plan_workflow._plan_review(  # noqa: E731
        [], b"artifact", kind="critic", server_error_admission=admission,
    )
    if admission:
        assert call() is verdict
    else:
        with pytest.raises(plan_workflow._PlanAccountingIncomplete):
            call()


@pytest.mark.parametrize("admission", [True, False])
def test_run_plan_hands_the_admission_callback_to_the_plan_step(
    tmp_path: Path, monkeypatch, admission,
):
    seen = {}

    def fake_plan(spec, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop after the call")

    monkeypatch.setattr(plan_workflow, "plan", fake_plan)
    with pytest.raises(RuntimeError, match="stop after the call"):
        plan_workflow.run_plan(
            _spec(), planner_backend=_Backend(),
            critic_backend=_Backend(), judge_backend=_Backend(),
            corpus=Corpus(tmp_path / "corpus"), critic_rubric="c",
            server_error_admission=admission,
        )
    if not admission:
        assert "cost_bound_admission" not in seen
        return
    hook = seen["cost_bound_admission"]
    result = srv_result()
    value = SimpleNamespace(usage=result.usage, completeness=result.completeness)
    assert hook(value) == pytest.approx(SERVED + UPPER)
    assert hook(SimpleNamespace(usage=_unbounded_incomplete().usage,
                                completeness=result.completeness)) is None


def test_bounds_record_round_trips_through_the_summary():
    acc = CostAccumulator(server_error_admission=True)
    _record(acc, srv_result())
    (entry,) = acc.to_dict()["server_error_bounds_by_call"]
    assert UsageCostBounds.from_record(entry["cost_bounds"]) == srv_result().usage.cost_bounds
