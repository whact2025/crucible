# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A recovered server-error attempt booked at its pre-send upper bound.

The bound is admitted only by exact match, its flags stay false, and every
other unknown attempt keeps failing closed.
"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    ExecutionCompleteness,
    Invocation,
    InvocationResult,
    Message,
    Usage,
    UsageCostBoundSegment,
    UsageCostBounds,
    UsagePricingEvidence,
    UsagePricingSegment,
)
import pytest

from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import (
    DIAGNOSTIC_COST_MODEL,
    DIAGNOSTIC_COST_POLICY,
    EXACT_COST_BOUND_POLICY,
    SERVER_ERROR_BOUND_POLICY,
)
from crucible.backends.pricing import DEFAULT_PRICING, ModelPricing
from crucible.common import cost as cost_module
from crucible.common.cost import CostAccumulator, CostLimitExceeded
from crucible.workflows import _diagnostic_cost as dc
from crucible.workflows._development_budget import (
    DevelopmentBudgetLedger,
    DevelopmentBudgetPolicy,
    RoleAllocation,
)

from .server_error_bound_golden import golden_summaries


MODEL = "example-priced-model"
ROW = ModelPricing(input_per_mtok=2.0, output_per_mtok=10.0)


@pytest.fixture(autouse=True)
def _price_row(monkeypatch):
    def lookup(model):
        if model != MODEL:
            raise ValueError("no price row")
        return ROW

    monkeypatch.setattr(seb, "pricing_for_model", lookup)


def _cost(i: int, o: int) -> float:
    return i * 2.0 / 1e6 + o * 10.0 / 1e6


def srv_result(
    *,
    lost: tuple[tuple[int, int, int], ...] = ((503, 5000, 1000),),
    served: tuple[tuple[int, int], ...] = ((100, 20),),
    backend: str = "openai_compat",
    upper_scale: float = 1.0,
) -> InvocationResult:
    """Lost attempts (status, N, L) first, then the served replies."""

    events: list[tuple[str, str | None]] = []
    segments: list[UsageCostBoundSegment] = []
    for status, n, limit in lost:
        events += [
            ("request", "single_shot"),
            ("usage", f"server_error_bound:{status}:{n}:{limit}"),
            ("retry", "transport"),
        ]
        upper = seb.request_upper_bound_usd(ROW, input_bound_tokens=n, output_limit_tokens=limit)
        segments.append(UsageCostBoundSegment(0, 0, 0, 0, 0.0, upper * upper_scale, SERVER_ERROR_BOUND_POLICY))
    pricing = []
    for i, o in served:
        events += [("request", "single_shot"), ("usage", "complete")]
        c = _cost(i, o)
        pricing.append(UsagePricingSegment(i, o, 0, 0, c))
        segments.append(UsageCostBoundSegment(i, o, 0, 0, c, c, EXACT_COST_BOUND_POLICY))
    events.append(("terminal", "end_turn"))
    total = math.fsum(s.cost_usd for s in pricing)
    bounds = UsageCostBounds(tuple(segments), True)
    return InvocationResult(
        final_message="done",
        transcript=(Message(role="assistant", content="done"),),
        usage=Usage(
            input_tokens=sum(s.input_tokens for s in pricing),
            output_tokens=sum(s.output_tokens for s in pricing),
            cost_usd=total,
            cost_bounds=bounds,
        ),
        stop_reason="end_turn",
        completeness=ExecutionCompleteness(
            token_usage_complete=False, cost_complete=False,
            terminal_complete=True, trace_complete=True,
        ),
        pricing_evidence=UsagePricingEvidence(tuple(pricing), complete=False),
        execution_trace=BackendExecutionTrace(
            backend=backend, requested_model=MODEL, served_model=MODEL,
            events=tuple(
                BackendExecutionEvent(sequence=i, kind=k, name=n)
                for i, (k, n) in enumerate(events)
            ),
        ),
    )


def _with_segments(result, segments):
    bounds = UsageCostBounds(tuple(segments), True)
    return replace(result, usage=replace(result.usage, cost_bounds=bounds))


# --- the bound ----------------------------------------------------------


def test_upper_bound_takes_the_larger_rate_set_and_needs_every_rate():
    row = ModelPricing(
        input_per_mtok=1.0, output_per_mtok=2.0, long_context_threshold_tokens=100,
        long_context_input_per_mtok=3.0, long_context_output_per_mtok=1.0,
    )
    assert seb.request_upper_bound_usd(row, input_bound_tokens=10, output_limit_tokens=1000) == pytest.approx(
        max(10 * 1 + 1000 * 2, 10 * 3 + 1000 * 1) / 1e6
    )
    # The row type refuses such a row; the bound refuses it again by itself.
    missing = SimpleNamespace(
        input_per_mtok=1.0, output_per_mtok=None, long_context_threshold_tokens=None,
    )
    with pytest.raises(ValueError):
        seb.request_upper_bound_usd(missing, input_bound_tokens=10, output_limit_tokens=10)
    with pytest.raises(ValueError):
        seb.request_upper_bound_usd(ROW, input_bound_tokens=0, output_limit_tokens=10)


def test_input_bound_counts_request_bytes_plus_allowance_and_ignores_timeout():
    kwargs = {"model": MODEL, "messages": [{"role": "user", "content": "héllo"}], "max_tokens": 9}
    body = json.dumps(kwargs, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    expected = len(body.encode("utf-8")) + seb.SERVER_ERROR_TEMPLATE_ALLOWANCE_TOKENS
    assert seb.request_input_bound_tokens(kwargs) == expected
    assert seb.request_input_bound_tokens({**kwargs, "timeout": 3.0}) == expected
    assert seb.request_input_bound_tokens({**kwargs, "extra": object()}) is None


@pytest.mark.parametrize("model,max_tokens", [("unpriced-model", 10), (MODEL, None), (MODEL, 0), (MODEL, True)])
def test_no_pending_bound_without_a_price_row_or_an_integer_limit(model, max_tokens):
    assert seb.pending_bound(model, {"model": model}, max_tokens, request_sequence=0) is None


# --- shape and replay ----------------------------------------------------


def test_a_recovered_server_error_is_covered_with_its_worst_case_debit():
    result = srv_result()
    assert seb.server_error_bound_call_covered(result)
    upper = seb.request_upper_bound_usd(ROW, input_bound_tokens=5000, output_limit_tokens=1000)
    assert seb.server_error_bound_debit(result) == pytest.approx(upper + _cost(100, 20))
    assert dc.call_accounting_covered(result, policy=None)
    assert dc.accounting_budget_debit(result, policy=None) == pytest.approx(upper + _cost(100, 20))


@pytest.mark.parametrize("change", [
    "diagnostic_segment", "nonzero_tokens", "positive_lower", "unknown_cache_read",
    "coverage_false", "foreign_policy", "no_server_error_segment",
])
def test_shape_rejects_every_other_bound(change):
    result = srv_result()
    lost, exact = result.usage.cost_bounds.segments
    segments = {
        "diagnostic_segment": (replace(lost, policy=DIAGNOSTIC_COST_POLICY), exact),
        "nonzero_tokens": (replace(lost, output_tokens=1), exact),
        "positive_lower": (replace(lost, lower_bound_usd=lost.upper_bound_usd), exact),
        "unknown_cache_read": (replace(lost, cache_read_tokens=None), exact),
        "foreign_policy": (replace(lost, policy="other-policy"), exact),
        "no_server_error_segment": (exact,),
        "coverage_false": None,
    }[change]
    if segments is None:
        result = replace(result, usage=replace(
            result.usage, cost_bounds=replace(result.usage.cost_bounds, coverage_complete=False),
        ))
    else:
        result = _with_segments(result, segments)
    assert not seb.server_error_bound_call_covered(result)
    assert not dc.call_accounting_covered(result, policy=None)


@pytest.mark.parametrize(
    "other_policy", [DIAGNOSTIC_COST_POLICY, "other-policy"], ids=["diagnostic", "unknown"],
)
def test_shape_refuses_a_segment_of_another_policy_beside_a_server_error_segment(other_policy):
    # The server-error segment is still there, so the only reason to refuse
    # is the segment of another policy sitting beside it.
    result = srv_result()
    lost, exact = result.usage.cost_bounds.segments
    other = replace(lost, policy=other_policy, upper_bound_usd=0.0)
    result = _with_segments(result, (lost, other, exact))
    bounds = result.usage.cost_bounds
    assert bounds.covers(result.usage)
    assert not seb.server_error_bounds_shape_valid(result.usage, bounds)
    assert not seb.server_error_bound_call_covered(result)
    assert not dc.call_accounting_covered(result, policy=None)
    # The same bound without the other segment is admitted.
    assert dc.call_accounting_covered(_with_segments(result, (lost, exact)), policy=None)


@pytest.mark.parametrize("change", [
    "upper_off", "no_retry_after", "event_count", "status_429", "status_409",
    "status_400", "other_backend", "unpriced_model", "complete_flags", "no_terminal",
])
def test_replay_rejects_a_bound_that_does_not_match_its_trace(change):
    result = srv_result()
    trace = result.execution_trace
    events = list(trace.events)
    if change == "upper_off":
        result = srv_result(upper_scale=1 + 1e-9)
    elif change == "no_retry_after":
        events[2] = replace(events[2], kind="request")
    elif change == "event_count":
        events.insert(2, replace(events[1]))
    elif change in {"status_429", "status_409", "status_400"}:
        events[1] = replace(events[1], name=events[1].name.replace("503", change[-3:]))
    elif change == "other_backend":
        result = replace(result, execution_trace=replace(trace, backend="other-backend"))
    elif change == "unpriced_model":
        result = replace(result, execution_trace=replace(trace, requested_model="unpriced-model"))
    elif change == "complete_flags":
        result = replace(result, completeness=replace(
            result.completeness, token_usage_complete=True, cost_complete=True,
        ))
    elif change == "no_terminal":
        result = replace(result, completeness=replace(result.completeness, terminal_complete=False))
    if change in {"no_retry_after", "event_count", "status_429", "status_409", "status_400"}:
        events = [replace(e, sequence=i) for i, e in enumerate(events)]
        result = replace(result, execution_trace=replace(trace, events=tuple(events)))
    assert not seb.server_error_bound_call_covered(result)


def test_the_bounded_statuses_are_the_five_server_errors_and_408():
    assert seb.SERVER_ERROR_BOUND_STATUSES == frozenset({408, 500, 502, 503, 504, 529})


def test_a_recovered_408_replays_and_is_debited_at_its_worst_case():
    result = srv_result(lost=((408, 5000, 1000),))
    upper = seb.request_upper_bound_usd(ROW, input_bound_tokens=5000, output_limit_tokens=1000)
    assert seb.server_error_bound_call_covered(result)
    assert seb.server_error_bound_debit(result) == pytest.approx(upper + _cost(100, 20))
    assert dc.call_accounting_covered(result, policy=None)
    assert dc.accounting_budget_debit(result, policy=None) == pytest.approx(upper + _cost(100, 20))


def test_a_503_then_408_chain_replays_and_the_ledger_debits_both_bounds():
    chain = ((503, 5000, 1000), (408, 6000, 1000))
    ledger = DevelopmentBudgetLedger(_ledger_policy())
    critic = ledger.wrap("critic", _Backend([srv_result(lost=chain)]))
    assert critic.invoke(_invocation()).error is None
    summary = ledger.to_summary()
    uppers = [
        seb.request_upper_bound_usd(ROW, input_bound_tokens=n, output_limit_tokens=limit)
        for _status, n, limit in chain
    ]
    assert summary["authority_revoked"] is False
    assert summary["server_error_lost_attempts"] == 2
    assert summary["server_error_excess_usd"] == pytest.approx(round(math.fsum(uppers), 6))


def test_a_record_without_a_trace_needs_a_replaying_ledger():
    record = SimpleNamespace(
        usage=srv_result().usage,
        cost_bounds=srv_result().usage.cost_bounds,
        execution_completeness=srv_result().completeness,
    )
    assert not seb.server_error_bound_call_covered(record)
    assert seb.server_error_bound_call_covered(record, require_replay=False)


def test_a_diagnostic_run_never_admits_a_server_error_bound():
    result = srv_result()
    assert not dc.call_accounting_covered(result, policy=DIAGNOSTIC_COST_POLICY)
    assert dc.accounting_budget_debit(result, policy=DIAGNOSTIC_COST_POLICY) == result.usage.cost_usd


# --- accumulator ----------------------------------------------------------


def _record(costs, result, role="critic"):
    costs.record(
        role=role, usage=result.usage, backend_name="openai_compat",
        model=MODEL, pricing_evidence=result.pricing_evidence,
    )


def test_accumulator_debits_the_worst_case_and_keeps_raw_debt_visible():
    costs = CostAccumulator(max_cost_usd=1.0, server_error_admission=True)
    exact = Usage(10, 2, _cost(10, 2))
    costs.record(role="planner", usage=exact, backend_name="openai_compat", model=MODEL,
                 pricing_evidence=UsagePricingEvidence((UsagePricingSegment(10, 2, 0, 0, _cost(10, 2)),), True))
    result = srv_result()
    _record(costs, result)
    excess = seb.request_upper_bound_usd(ROW, input_bound_tokens=5000, output_limit_tokens=1000)
    lower = _cost(10, 2) + _cost(100, 20)
    assert costs.server_error_budget_covered
    assert costs.budget_cost_usd == pytest.approx(lower + excess)
    assert costs.remaining() == pytest.approx(1.0 - lower - excess)
    summary = costs.to_dict()
    assert summary["server_error_cost_bound"] == {
        "policy": SERVER_ERROR_BOUND_POLICY, "lost_attempts": 1,
        "server_error_excess_usd": pytest.approx(excess),
        "cost_lower_usd": pytest.approx(lower), "cost_upper_usd": pytest.approx(lower + excess),
        "covered": True,
    }
    assert summary["server_error_bounds_by_call"][0]["call_index"] == 1
    assert summary["pricing_evidence"]["complete"] is False
    assert dc.server_error_summary_covered(summary) is not None
    assert not dc.accounting_blocks_paid_work(costs)


def test_record_level_debt_is_explained_only_with_admission():
    result = srv_result()
    record = SimpleNamespace(
        cost_usd=result.usage.cost_usd, input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens, cache_creation_tokens=0, cache_read_tokens=0,
        cost_bounds=result.usage.cost_bounds, pricing_evidence=result.pricing_evidence,
        accounting_debt=("cost_complete", "token_usage_complete"),
    )
    admitted = CostAccumulator(max_cost_usd=1.0, server_error_admission=True)
    admitted.record(role="critic", usage=record, backend_name="openai_compat", model=MODEL)
    assert admitted.server_error_budget_covered and admitted.remaining() > 0
    assert admitted.to_dict()["rollup_incomplete"] is True
    closed = CostAccumulator(max_cost_usd=1.0)
    closed.record(role="critic", usage=record, backend_name="openai_compat", model=MODEL)
    assert not closed.server_error_budget_covered
    assert closed.remaining() == 0.0
    assert "server_error_cost_bound" not in closed.to_dict()
    assert dc.accounting_blocks_paid_work(closed)


def test_any_other_debt_beside_a_bound_still_zeroes_remaining():
    costs = CostAccumulator(max_cost_usd=1.0, server_error_admission=True)
    _record(costs, srv_result())
    costs.note_accounting_debt(role="judge", missing=("cost_complete",))
    assert not costs.server_error_budget_covered
    assert costs.remaining() == 0.0
    assert costs.to_dict()["server_error_cost_bound"]["covered"] is False
    assert dc.server_error_summary_covered(costs.to_dict()) is None


def test_an_unexplained_incomplete_call_beside_a_bound_is_not_covered():
    costs = CostAccumulator(max_cost_usd=1.0, server_error_admission=True)
    _record(costs, srv_result())
    costs.record(role="judge", usage=Usage(1, 1, 0.0), backend_name="openai_compat", model=MODEL)
    assert not costs.server_error_budget_covered
    assert dc.server_error_summary_covered(costs.to_dict()) is None


def test_exact_segments_must_equal_the_served_pricing_segments():
    result = srv_result()
    result = replace(result, pricing_evidence=UsagePricingEvidence(
        (UsagePricingSegment(100, 20, 0, 0, _cost(100, 20) + 1e-6),), complete=False,
    ))
    costs = CostAccumulator(max_cost_usd=1.0, server_error_admission=True)
    _record(costs, result)
    assert costs.to_dict()["accounting_debt"] is True
    assert not costs.server_error_budget_covered
    assert costs.remaining() == 0.0


def test_a_diagnostic_accumulator_treats_a_server_error_bound_as_debt():
    costs = CostAccumulator(max_cost_usd=1.0, diagnostic_cost_policy=DIAGNOSTIC_COST_POLICY,
                            server_error_admission=True)
    _record(costs, srv_result())
    assert costs.to_dict()["accounting_debt"] is True
    assert not costs.server_error_budget_covered and not costs.diagnostic_budget_covered


def test_the_cap_trips_on_the_worst_case_not_the_observed_cost():
    excess = seb.request_upper_bound_usd(ROW, input_bound_tokens=5000, output_limit_tokens=1000)
    cap = _cost(100, 20) + excess / 2
    costs = CostAccumulator(max_cost_usd=cap, server_error_admission=True)
    with pytest.raises(CostLimitExceeded):
        _record(costs, srv_result())
    assert costs.total_cost_usd < cap < costs.budget_cost_usd


def test_summary_check_rejects_forged_or_mismatched_entries():
    costs = CostAccumulator(max_cost_usd=1.0, server_error_admission=True)
    _record(costs, srv_result())
    good = costs.to_dict()
    assert dc.server_error_summary_covered(good) is not None
    for mutate in (
        lambda s: s["server_error_bounds_by_call"][0].update(role="other"),
        lambda s: s["server_error_bounds_by_call"][0].update(call_index=5),
        lambda s: s["server_error_bounds_by_call"].append(dict(s["server_error_bounds_by_call"][0])),
        lambda s: s["server_error_bounds_by_call"][0].update(extra=1),
        lambda s: s["pricing_evidence_by_call"][0]["pricing_evidence"]["segments"][0].update(output_tokens=21),
        lambda s: s.update(unloaded_refs=1),
        lambda s: s["server_error_cost_bound"].update(covered=False),
        lambda s: s.update(diagnostic_cost_policy=DIAGNOSTIC_COST_POLICY),
    ):
        forged = json.loads(json.dumps(good))
        mutate(forged)
        assert dc.server_error_summary_covered(forged) is None


def test_a_covered_label_does_not_explain_an_incomplete_call_without_an_entry():
    # The producer's label says covered and every entry is valid, but one more
    # incomplete call has no entry: the per-call recompute must refuse it.
    costs = CostAccumulator(max_cost_usd=1.0, server_error_admission=True)
    _record(costs, srv_result())
    forged = json.loads(json.dumps(costs.to_dict()))
    extra = json.loads(json.dumps(forged["pricing_evidence_by_call"][0]))
    extra["role"] = "judge"
    forged["pricing_evidence_by_call"].append(extra)
    assert forged["server_error_cost_bound"]["covered"] is True
    assert extra["pricing_evidence"]["complete"] is False
    assert len(forged["server_error_bounds_by_call"]) == 1

    assert dc.server_error_summary_covered(forged) is None


def test_golden_projection_without_a_server_error_equals_the_base():
    """Every sequence without a recovered server error projects as before."""

    golden = json.loads(
        (Path(__file__).parent / "fixtures" / "server_error_bound_golden_base.json").read_text(encoding="utf-8")
    )
    for admission in (False, True):
        current = golden_summaries(
            cost_module, DEFAULT_PRICING[DIAGNOSTIC_COST_MODEL], server_error_admission=admission,
        )
        assert json.loads(json.dumps(current, sort_keys=True)) == golden


# --- ledger ----------------------------------------------------------------


def _ledger_policy(*, role_cap: float = 4.0) -> DevelopmentBudgetPolicy:
    return DevelopmentBudgetPolicy(
        task_budget_usd=10.0, planning_review_cap_usd=4.0,
        implementation_verifier_reserve_usd=5.0, contingency_usd=1.0,
        roles=(
            RoleAllocation(role="critic", group="planning_review", max_calls=3,
                           max_output_tokens=100_000, max_wall_seconds=600.0, max_cost_usd=role_cap),
            RoleAllocation(role="implementer", group="implementation_verifier", max_calls=2,
                           max_output_tokens=100_000, max_wall_seconds=600.0, max_cost_usd=5.0),
        ),
    )


class _Backend:
    name = "openai_compat"
    model = MODEL

    def __init__(self, results):
        self.results = list(results)
        self.invocations = []

    def invoke(self, invocation):
        self.invocations.append(invocation)
        return self.results.pop(0)


def _invocation():
    return Invocation(system="s", user="u", tools=None, max_turns=1, budget_usd=10.0)


def test_ledger_admits_a_replayed_bound_and_debits_its_worst_case():
    ledger = DevelopmentBudgetLedger(_ledger_policy())
    critic = ledger.wrap("critic", _Backend([srv_result(), srv_result()]))
    critic.invoke(_invocation())
    returned = critic.invoke(_invocation())
    assert returned.error is None
    summary = ledger.to_summary()
    upper = seb.request_upper_bound_usd(ROW, input_bound_tokens=5000, output_limit_tokens=1000)
    assert summary["authority_revoked"] is False
    assert summary["roles"]["critic"]["accounting_debt"] is True
    assert summary["server_error_lost_attempts"] == 2
    assert summary["server_error_excess_usd"] == pytest.approx(round(2 * upper, 6))


@pytest.mark.parametrize("bad", ["non_replaying", "mixed_unknown", "diagnostic_run"])
def test_ledger_revokes_any_other_incomplete_call(bad):
    result = srv_result()
    policy = None
    if bad == "non_replaying":
        result = srv_result(upper_scale=0.5)
    elif bad == "mixed_unknown":
        events = list(result.execution_trace.events)
        events.insert(0, BackendExecutionEvent(0, "retry", name="transport"))
        events = [replace(e, sequence=i) for i, e in enumerate(events)]
        result = replace(result, usage=replace(result.usage, cost_bounds=None),
                         execution_trace=replace(result.execution_trace, events=tuple(events)))
    else:
        policy = DIAGNOSTIC_COST_POLICY
    ledger = DevelopmentBudgetLedger(_ledger_policy(), diagnostic_cost_policy=policy)
    ledger.wrap("critic", _Backend([result])).invoke(_invocation())
    summary = ledger.to_summary()
    assert summary["authority_revoked"] is True
    assert "server_error_lost_attempts" not in summary


def test_ledger_ends_on_budget_when_the_worst_case_crosses_the_role_cap():
    upper = seb.request_upper_bound_usd(ROW, input_bound_tokens=5000, output_limit_tokens=1000)
    ledger = DevelopmentBudgetLedger(_ledger_policy(role_cap=_cost(100, 20) + upper / 2))
    raw = _Backend([srv_result(), srv_result()])
    critic = ledger.wrap("critic", raw)
    critic.invoke(_invocation())
    blocked = critic.invoke(_invocation())
    summary = ledger.to_summary()
    assert summary["authority_revoked"] is False
    assert summary["roles"]["critic"]["exhausted_by"] == "cost_usd"
    assert blocked.error is not None and blocked.error.kind == "budget_exhausted"
    assert len(raw.invocations) == 1


# --- invocation-limit guard --------------------------------------------------


@pytest.mark.parametrize("mode,budget", [("strict", None), ("diagnostic", 1.0)])
def test_under_a_limit_mode_a_rescued_call_still_revokes_and_the_next_call_raises(mode, budget):
    """The limit guard is not an admitting site: rescue is not offered there."""

    from crucible.backends.features import feature_profile_for_route
    from crucible.backends.limits import (
        InvocationLimitAdmissionError,
        InvocationLimitContractError,
        InvocationLimitRequest,
        bind_invocation_limit_contract,
        invocation_limit_terminal,
        resolve_invocation_limits,
    )

    from .test_backend_limits import _FakeBackend, _invocation as _limit_invocation

    request = InvocationLimitRequest(mode, 3, budget, 10)
    try:
        resolution = resolve_invocation_limits(
            feature_profile_for_route("openai_compat", model=MODEL),
            request, route=f"openai_compat/{MODEL} for role 'architect_critic'",
        )
    except InvocationLimitAdmissionError:
        # This route cannot be armed in this mode at all: nothing is sent.
        assert mode == "strict"
        return
    result = srv_result()
    fake = _FakeBackend(result, name="openai_compat", model=MODEL)
    bind_invocation_limit_contract(fake, resolution)
    returned = fake.invoke(_limit_invocation())
    assert returned.error is not None
    terminal = invocation_limit_terminal(fake)
    assert terminal.rankable is False and terminal.cost_bounds is None
    with pytest.raises(InvocationLimitContractError):
        fake.invoke(_limit_invocation())
    assert len(fake.invocations) == 1


def test_run_bound_coverage_needs_the_run_to_admit_the_policy():
    """No ledger, no admission: a bounded record stays closed (today's halt)."""

    result = srv_result()
    record = SimpleNamespace(
        usage=result.usage, cost_bounds=result.usage.cost_bounds,
        execution_completeness=result.completeness,
    )
    no_ledger = CostAccumulator()
    with_ledger = CostAccumulator(server_error_admission=True)
    diagnostic = CostAccumulator(diagnostic_cost_policy=DIAGNOSTIC_COST_POLICY, server_error_admission=True)
    assert not dc.costs_call_covered(result, no_ledger)
    assert not dc.costs_call_covered(record, no_ledger, require_replay=False)
    assert dc.costs_call_covered(result, with_ledger)
    assert not dc.costs_call_covered(record, with_ledger)
    assert dc.costs_call_covered(record, with_ledger, require_replay=False)
    assert not dc.costs_call_covered(result, diagnostic)
