# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The admission of an implementer call's call-wall bound.

A tool-loop call ended by its own wall with one request in flight carries
that request's pre-send upper bound (``backends/call_wall_bound.py``). It is
admitted only by the cascade's budget ledger, which replays the bound against
the call's trace and price row, and by the accumulators that derive their
admission from that ledger's own flag, and only for the implementer. An
admitted bound is charged against the budget at its upper end and reported
apart from known cost; it is never known usage. Every other case stays
incomplete accounting and stops as before: a bound whose replay refuses, a
wall during a rate-limit wait, an error after the wall, a call with another
unknown, a call of another role, the single call's ledger, planning. A wall
between requests with nothing unknown records no bound: the call is booked
complete, so it needs no admission.

A build-feedback retry ended by an admitted wall, in a single-slice
benchmark tier whose prior version went through its gate, keeps that prior:
the retry's writes are restored and the prior is set aside for the attack
phase with its red gate class.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    ExecutionCompleteness,
    Invocation,
    InvocationResult,
    Usage,
    UsagePricingEvidence,
    UsagePricingSegment,
)
from assay.types.invocation import TransportError
import pytest

from crucible.backends import call_wall_bound as cwb
from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import CALL_WALL_BOUND_POLICY
from crucible.common.cost import CostAccumulator, CostLimitExceeded
from crucible.common.policies import BreachPolicy, ReviewPolicy
from crucible.workflows import architect as arch
from crucible.workflows import deepswe as wf
from crucible.workflows import tier as tier_workflow
from crucible.workflows._development_budget import (
    DevelopmentBudgetLedger,
    DevelopmentBudgetPolicy,
    RoleAllocation,
)
from crucible.workflows import _diagnostic_cost as dc

from tests.test_backends_openai_compat_call_wall import (  # noqa: F401 - fixtures
    RateLimitError,
    StatusError,
    _Hang,
    _play,
    _tool_round,
    clock,
    controls,
)
from tests.test_call_wall_bound import MODEL as WALL_MODEL
from tests.test_call_wall_bound import ROW as WALL_ROW
from tests.test_call_wall_bound import _upper, wall_result
from tests.test_call_wall_rollup import _exact, _record_of, wall_summary
from tests.test_server_error_bound import MODEL as SRV_MODEL
from tests.test_server_error_bound import ROW as SRV_ROW
from tests.test_server_error_bound import srv_result


WALL_UPPER = _upper()
SRV_UPPER = seb.request_upper_bound_usd(
    SRV_ROW, input_bound_tokens=5000, output_limit_tokens=1000,
)
_DEBT = {"token_usage_complete", "cost_complete"}


@pytest.fixture(autouse=True)
def _price_rows(monkeypatch):
    rows = {WALL_MODEL: WALL_ROW, SRV_MODEL: SRV_ROW}

    def lookup(model):
        if model not in rows:
            raise ValueError("no price row")
        return rows[model]

    monkeypatch.setattr(cwb, "pricing_for_model", lookup)
    monkeypatch.setattr(seb, "pricing_for_model", lookup)


def _wall_call():
    """A wall-ended implementer call with its recorded bound, as the adapter returns it."""

    return replace(
        wall_result(),
        error=TransportError(
            message="exhausted its cumulative wall deadline", retriable=False,
        ),
    )


def _served():
    return wall_result().usage.cost_usd


def _admitting(**kwargs) -> CostAccumulator:
    """An accumulator that admits the bound (set after construction, as a reader would see it)."""

    costs = CostAccumulator(**kwargs)
    costs.call_wall_admission = True
    return costs


def _record(costs, result=None, *, role="implementer", record=None):
    result = result if result is not None else _wall_call()
    costs.record(
        role=role,
        usage=record if record is not None else _record_of(result),
        backend_name="openai_compat",
        model=result.execution_trace.requested_model,
        pricing_evidence=result.pricing_evidence,
    )


# ----------------------------------------------------------------------
# The accumulator
# ----------------------------------------------------------------------


def test_an_admitted_wall_bound_is_charged_at_its_upper_end():
    costs = _admitting(max_cost_usd=1.0)

    _record(costs)

    served = _served()
    assert costs.request_bound_budget_covered is True
    assert costs.call_wall_only_covered is True
    assert costs.server_error_budget_covered is False
    # Known cost stays the served replies; the bound is charged in full.
    assert costs.total_cost_usd == pytest.approx(served)
    assert costs.budget_cost_usd == pytest.approx(served + WALL_UPPER)
    assert costs.call_wall_excess_usd == pytest.approx(WALL_UPPER)
    assert costs.remaining() == pytest.approx(1.0 - served - WALL_UPPER)
    assert not dc.accounting_blocks_paid_work(costs)
    summary = costs.to_dict()
    # The raw truth stays on the summary.
    assert summary["accounting_debt"] is True
    assert set(summary["accounting_debt_by_role"]["implementer"]) == _DEBT
    assert summary["pricing_evidence"]["complete"] is False
    assert costs.pricing_evidence.complete is False
    assert summary["call_wall_cost_bound"] == {
        "policy": CALL_WALL_BOUND_POLICY,
        "unanswered_requests": 1,
        "call_wall_excess_usd": pytest.approx(WALL_UPPER),
        "cost_lower_usd": pytest.approx(served),
        "cost_upper_usd": pytest.approx(served + WALL_UPPER),
        "covered": True,
    }
    assert [entry["call_index"] for entry in summary["call_wall_bounds_by_call"]] == [0]
    assert "server_error_cost_bound" not in summary
    assert dc.request_bound_summary_covered(summary) is not None


def test_the_summary_an_admitting_accumulator_writes_is_the_one_the_readers_check():
    written = wall_summary(accumulator=_admitting(server_error_admission=True))
    by_hand = wall_summary()

    for key in ("call_wall_cost_bound", "call_wall_bounds_by_call", "pricing_evidence_by_call"):
        assert json.dumps(written[key], sort_keys=True) == json.dumps(by_hand[key], sort_keys=True)
    assert dc.request_bound_summary_covered(written) is not None
    projection = arch._pricing_summary_projection(written, label="tier")
    assert projection.valid, projection.error
    assert projection.call_wall_unanswered_requests == 1


def test_a_server_error_and_a_wall_bound_together_are_each_charged():
    costs = _admitting(max_cost_usd=1.0, server_error_admission=True)
    bounded = srv_result()
    costs.record(
        role="architect_critic", usage=bounded.usage, backend_name="openai_compat",
        model=SRV_MODEL, pricing_evidence=bounded.pricing_evidence,
    )
    _record(costs)

    known = bounded.usage.cost_usd + _served()
    assert costs.request_bound_budget_covered is True
    assert costs.server_error_budget_covered is True
    # A server-error bound in the tier is other debt for the call-wall rule.
    assert costs.call_wall_only_covered is False
    assert costs.budget_cost_usd == pytest.approx(known + SRV_UPPER + WALL_UPPER)
    summary = costs.to_dict()
    assert summary["server_error_cost_bound"]["cost_upper_usd"] == pytest.approx(known + SRV_UPPER)
    assert summary["call_wall_cost_bound"]["cost_upper_usd"] == pytest.approx(
        known + SRV_UPPER + WALL_UPPER,
    )
    assert dc.request_bound_summary_covered(summary) is not None


def _mixed_bounds():
    """The wall bound beside a server-error segment in the same call."""

    from assay import UsageCostBoundSegment, UsageCostBounds

    wall = _wall_call()
    segments = wall.usage.cost_bounds.segments
    mixed = UsageCostBounds(
        (
            UsageCostBoundSegment(0, 0, 0, 0, 0.0, SRV_UPPER, seb.SERVER_ERROR_BOUND_POLICY),
            *segments,
        ),
        True,
    )
    return replace(wall, usage=replace(wall.usage, cost_bounds=mixed))


@pytest.mark.parametrize(
    "case",
    ["no-admission", "planner", "reviewer", "diagnostic", "beside-a-server-error", "foreign-evidence"],
)
def test_without_its_exact_admission_the_bound_is_unbounded_debt(case):
    from crucible.backends.cost_bounds import DIAGNOSTIC_COST_POLICY

    result = _wall_call()
    role = "implementer"
    kwargs: dict = {"max_cost_usd": 1.0}
    if case == "diagnostic":
        kwargs["diagnostic_cost_policy"] = DIAGNOSTIC_COST_POLICY
    costs = CostAccumulator(**kwargs) if case == "no-admission" else _admitting(**kwargs)
    if case == "planner":
        role = "architect_planner"
    if case == "reviewer":
        role = "diff_scope"
    if case == "beside-a-server-error":
        costs.server_error_admission = True
        result = _mixed_bounds()
    if case == "foreign-evidence":
        result = replace(
            result,
            pricing_evidence=UsagePricingEvidence(
                result.pricing_evidence.segments[:1], complete=False,
            ),
        )

    _record(costs, result, role=role)

    assert costs.remaining() == 0.0
    assert dc.accounting_blocks_paid_work(costs)
    assert costs.request_bound_budget_covered is False
    assert costs.call_wall_only_covered is False
    summary = costs.to_dict()
    assert "call_wall_cost_bound" not in summary
    assert summary["accounting_debt"] is True


def test_another_unknown_in_the_run_keeps_the_fail_closed_zero():
    costs = _admitting(max_cost_usd=1.0)
    _record(costs)
    costs.note_accounting_debt(role="implementer", missing=("cost_complete",))

    assert costs.remaining() == 0.0
    assert dc.accounting_blocks_paid_work(costs)
    assert costs.to_dict()["call_wall_cost_bound"]["covered"] is False


def test_a_bound_over_the_cap_exhausts_the_budget_not_the_accounting():
    served = _served()
    costs = _admitting(max_cost_usd=served + WALL_UPPER / 2)

    with pytest.raises(CostLimitExceeded):
        _record(costs)
    # The tier's own recording swallows the raise after booking the call.
    swallowed = _admitting(max_cost_usd=served + WALL_UPPER / 2)
    tier_workflow._record_cost(
        swallowed, role="implementer", usage=_record_of(_wall_call()),
        backend_name="openai_compat", model=WALL_MODEL,
        pricing_evidence=_wall_call().pricing_evidence,
    )

    for accumulator in (costs, swallowed):
        assert accumulator.total_cost_usd == pytest.approx(served)
        assert accumulator.remaining() == 0.0
        assert tier_workflow._costs_exceeded_budget(accumulator) is True
        assert tier_workflow._paid_work_terminal_status(accumulator) == (
            tier_workflow.STATUS_BUDGET_EXHAUSTED
        )


def _scenarios():
    exact = _exact(srv_result(lost=()))
    bounded = srv_result()
    unbounded = replace(srv_result(), usage=replace(srv_result().usage, cost_bounds=None))
    return {
        "exact": [(exact, "planner")],
        "server-error": [(exact, "planner"), (bounded, "architect_critic")],
        "unbounded": [(exact, "planner"), (unbounded, "implementer")],
    }


@pytest.mark.parametrize("name", ["exact", "server-error", "unbounded"])
@pytest.mark.parametrize("cap", [None, 1.0])
def test_without_a_wall_bound_the_flag_changes_no_byte(name, cap):
    summaries = []
    for admission in (False, True):
        costs = CostAccumulator(max_cost_usd=cap, server_error_admission=True)
        costs.call_wall_admission = admission
        for result, role in _scenarios()[name]:
            costs.record(
                role=role, usage=result.usage, backend_name="openai_compat",
                model=SRV_MODEL, pricing_evidence=result.pricing_evidence,
            )
        summaries.append((
            json.dumps(costs.to_dict(), sort_keys=True),
            costs.remaining(),
            costs.budget_cost_usd,
            costs.request_bound_budget_covered,
            costs.server_error_budget_covered,
            dc.accounting_blocks_paid_work(costs),
        ))
    assert summaries[0] == summaries[1]
    assert "call_wall" not in summaries[0][0]
    # The request-bound reading is exactly the server-error reading.
    assert summaries[0][3] == summaries[0][4]


def test_the_server_error_only_summary_is_pinned():
    costs = CostAccumulator(max_cost_usd=1.0, server_error_admission=True)
    costs.call_wall_admission = True
    for result, role in _scenarios()["server-error"]:
        costs.record(
            role=role, usage=result.usage, backend_name="openai_compat",
            model=SRV_MODEL, pricing_evidence=result.pricing_evidence,
        )
    summary = costs.to_dict()
    served = 2 * (100 * 2.0 + 20 * 10.0) / 1e6

    assert summary["remaining_usd"] == round(1.0 - (served + SRV_UPPER), 6)
    assert summary["server_error_cost_bound"] == {
        "policy": seb.SERVER_ERROR_BOUND_POLICY,
        "lost_attempts": 1,
        "server_error_excess_usd": SRV_UPPER,
        "cost_lower_usd": served,
        "cost_upper_usd": served + SRV_UPPER,
        "covered": True,
    }
    assert sorted(summary) == sorted([
        "total_usd", "total_input_tokens", "total_output_tokens", "max_cost_usd",
        "remaining_usd", "by_role", "by_backend", "by_model", "unloaded_refs",
        "accounting_debt", "accounting_debt_by_role", "rollup_incomplete",
        "server_error_cost_bound", "server_error_bounds_by_call",
        "pricing_evidence_schema", "total_cache_creation_tokens",
        "total_cache_read_tokens", "pricing_evidence", "pricing_evidence_by_call",
    ])


# ----------------------------------------------------------------------
# The coverage readers
# ----------------------------------------------------------------------


def test_a_covered_call_is_covered_only_under_an_admitting_accumulator():
    result = _wall_call()

    assert dc.costs_call_covered(result, _admitting()) is True
    assert dc.costs_call_covered(result, CostAccumulator(server_error_admission=True)) is False
    # A record without its trace needs the caller's word that the ledger replayed it.
    record = SimpleNamespace(
        usage=result.usage, completeness=result.completeness, execution_trace=None,
    )
    assert dc.costs_call_covered(record, _admitting()) is False
    assert dc.costs_call_covered(record, _admitting(), require_replay=False) is True
    assert dc.call_wall_debit(result) == pytest.approx(_served() + WALL_UPPER)
    # The readers that have no accumulator are not widened.
    assert dc.call_accounting_covered(result, policy=None) is False
    assert dc.accounting_budget_debit(result, policy=None) == result.usage.cost_usd


def test_a_bound_that_does_not_replay_is_not_covered():
    refused = replace(
        wall_result(upper_scale=0.5),
        error=TransportError(message="wall", retriable=False),
    )

    assert dc.costs_call_covered(refused, _admitting()) is False
    assert dc.call_wall_debit(refused) is None


@pytest.mark.parametrize("role", ["implementer", "diff_scope"])
def test_the_tier_record_admission_needs_the_flag_and_the_implementer(role):
    record = _record_of(_wall_call())
    record.pricing_evidence = _wall_call().pricing_evidence
    closed = CostAccumulator(server_error_admission=True)

    admitted = tier_workflow._server_error_record_admitted(_admitting(), record, role=role)

    assert admitted is (role == "implementer")
    assert tier_workflow._server_error_record_admitted(closed, record, role=role) is False
    # Without a role, as the server-error callers ask, it is not admitted.
    assert tier_workflow._server_error_record_admitted(_admitting(), record) is False


def test_the_tier_cleanup_keeps_no_debt_terminal_for_an_admitted_bound():
    costs = _admitting(max_cost_usd=1.0)
    _record(costs)
    handle = tier_workflow._DeferredTierRunHandle(SimpleNamespace(finalized=False))
    handle._latest_summary = {"costs": costs.to_dict()}

    assert handle.cleanup_failure_terminal(RuntimeError("cleanup")) is None

    costs.note_accounting_debt(role="implementer", missing=("cost_complete",))
    handle._latest_summary = {"costs": costs.to_dict()}
    assert handle.cleanup_failure_terminal(RuntimeError("cleanup")) is not None


# ----------------------------------------------------------------------
# The budget ledger
# ----------------------------------------------------------------------


def _ledger_policy() -> DevelopmentBudgetPolicy:
    return DevelopmentBudgetPolicy(
        task_budget_usd=1.0, planning_review_cap_usd=0.4,
        implementation_verifier_reserve_usd=0.5, contingency_usd=0.1,
        roles=(
            RoleAllocation(
                role="implementer", group="implementation_verifier", max_calls=4,
                max_output_tokens=100_000, max_wall_seconds=36_000.0, max_cost_usd=0.5,
            ),
            RoleAllocation(
                role="architect_planner", group="planning_review", max_calls=2,
                max_output_tokens=100_000, max_wall_seconds=36_000.0, max_cost_usd=0.4,
            ),
        ),
    )


def _ledger(admission: bool) -> DevelopmentBudgetLedger:
    ledger = DevelopmentBudgetLedger(_ledger_policy())
    ledger.call_wall_admission = admission
    return ledger


def _settle(ledger, result, role="implementer"):
    backend = SimpleNamespace(
        name="openai_compat", model=WALL_MODEL, invoke=lambda _invocation: result,
    )
    ledger.wrap(role, backend).invoke(
        Invocation(system="s", user="u", tools=None, max_turns=1, budget_usd=0.01),
    )
    return ledger.to_summary()


def test_the_cascade_ledger_settles_an_implementer_wall_call_at_its_bound():
    summary = _settle(_ledger(True), _wall_call())

    assert summary["authority_revoked"] is False
    assert summary["call_wall_unanswered_requests"] == 1
    assert summary["call_wall_excess_usd"] == pytest.approx(round(WALL_UPPER, 6))
    usage = summary["roles"]["implementer"]["usage"]
    assert usage["cost_usd"] == pytest.approx(round(_served() + WALL_UPPER, 6))
    assert summary["roles"]["implementer"]["accounting_debt"] is True
    # The bound above the reservation is reported, as for a server error.
    assert usage["request_bound_overshoot_usd"] == pytest.approx(
        round(_served() + WALL_UPPER - 0.01, 6),
    )


def test_the_ledger_flag_is_a_constructor_argument():
    from crucible.workflows._development_budget import (
        call_wall_admission_of,
        call_wall_admitted_by,
    )

    assert DevelopmentBudgetLedger(_ledger_policy()).call_wall_admission is False
    assert DevelopmentBudgetLedger(
        _ledger_policy(), call_wall_admission=True,
    ).call_wall_admission is True
    with pytest.raises(TypeError):
        DevelopmentBudgetLedger(_ledger_policy(), call_wall_admission=1)
    assert call_wall_admitted_by(None) is False
    assert call_wall_admitted_by(_ledger(False)) is False
    assert call_wall_admitted_by(_ledger(True)) is True
    assert call_wall_admitted_by(SimpleNamespace(call_wall_admission="yes")) is False
    assert call_wall_admission_of(None) is False
    assert call_wall_admission_of(_ledger(False)) is False
    assert callable(call_wall_admission_of(_ledger(True)))


def test_an_admission_the_ledger_withdraws_is_withdrawn_from_the_accumulator():
    from crucible.workflows._development_budget import call_wall_admission_of

    ledger = _ledger(True)
    costs = CostAccumulator(max_cost_usd=1.0, call_wall_admission=call_wall_admission_of(ledger))
    _settle(ledger, _wall_call())
    _record(costs)
    assert costs.request_bound_budget_covered is True
    assert costs.remaining() > 0.0

    # Any later revocation of the ledger (here a call whose replay refuses)
    # withdraws the admission: the bound is no longer covered.
    _settle(ledger, replace(
        wall_result(upper_scale=0.5),
        error=TransportError(message="wall", retriable=False),
    ))
    assert ledger.authority_revoked is True
    assert costs.call_wall_admitted is False
    assert costs.request_bound_budget_covered is False
    assert costs.remaining() == 0.0
    assert dc.accounting_blocks_paid_work(costs)
    # A bound recorded after the revocation is unbounded debt.
    later = CostAccumulator(max_cost_usd=1.0, call_wall_admission=call_wall_admission_of(ledger))
    _record(later)
    assert "call_wall_cost_bound" not in later.to_dict()
    assert later.remaining() == 0.0


def _revoked(summary):
    assert summary["authority_revoked"] is True
    assert "call_wall_unanswered_requests" not in summary
    assert summary["revocation_reason"].endswith("returned incomplete accounting")


@pytest.mark.parametrize(
    ("admission", "role"),
    [(False, "implementer"), (True, "architect_planner")],
    ids=["single-call-ledger", "planner"],
)
def test_the_ledger_revokes_without_its_flag_or_for_another_role(admission, role):
    _revoked(_settle(_ledger(admission), _wall_call(), role=role))


def test_the_ledger_revokes_on_a_bound_that_does_not_replay():
    refused = replace(
        wall_result(upper_scale=0.5),
        error=TransportError(message="wall", retriable=False),
    )
    _revoked(_settle(_ledger(True), refused))


# --- real adapter endings that carry no bound: incomplete, as before ---------


def _adapter_endings(clock, controls):
    yield "in-flight", _play(clock, controls, [_tool_round(), _Hang()])
    yield "between-requests", _between_requests(clock, controls)
    yield "rate-limit-wait", _play(
        clock, controls, [_tool_round(), RateLimitError({"retry-after": "30"})], wall=10.0,
    )
    yield "another-unknown", _play(
        clock, controls, [_tool_round(), ConnectionError("reset"), _Hang()],
    )
    yield "error-after-the-wall", _play(
        clock, controls, [_tool_round(), _Hang(StatusError(503))],
    )


def _between_requests(clock, controls):
    from tests.test_backends_openai_compat import _StubToolSet

    class _SlowToolSet(_StubToolSet):
        def dispatch(self, name, args):
            clock["now"] += 6000.0
            return super().dispatch(name, args)

    return _play(clock, controls, [_tool_round()], toolset=_SlowToolSet())


@pytest.fixture
def _adapter_pricing(monkeypatch, tmp_path):
    """The adapter's own price row for the scripted plays (as the adapter tests set it)."""

    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        f"{WALL_MODEL}:\n  input_per_mtok: 2.0\n  output_per_mtok: 10.0\n"
        "  cache_write_per_mtok: 2.5\n  cache_read_per_mtok: 0.2\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


def test_only_the_request_in_flight_is_admitted_every_other_wall_stops(
    clock, controls, _adapter_pricing,
):
    outcomes = {}
    for name, result in _adapter_endings(clock, controls):
        # A wall between requests with nothing unknown is booked complete;
        # every other ending is incomplete.
        assert result.completeness.token_usage_complete is (name == "between-requests")
        ledger = _ledger(True)
        settled = _settle(ledger, result)
        costs = _admitting(max_cost_usd=1.0)
        record = _record_of(result)
        if name == "between-requests":
            record.accounting_debt = ()
        _record(costs, result, record=record)
        outcomes[name] = (
            settled["authority_revoked"],
            costs.remaining() == 0.0,
            dc.accounting_blocks_paid_work(costs),
            "call_wall_cost_bound" in costs.to_dict(),
        )
    assert outcomes.pop("in-flight") == (False, False, False, True)
    # Complete accounting: nothing to admit, nothing revoked, nothing blocked.
    assert outcomes.pop("between-requests") == (False, False, False, False)
    for name, outcome in outcomes.items():
        assert outcome == (True, True, True, False), name


# ----------------------------------------------------------------------
# Who admits: the cascade's ledger, the accumulators that derive from it
# ----------------------------------------------------------------------


def test_the_architect_gives_its_ledger_the_flag_and_planning_none(tmp_path, monkeypatch):
    import inspect

    source = inspect.getsource(arch.run_architect)
    # Planning's accumulator is built without the flag; the cascade ledger
    # and the two record accumulators derive it.
    planning = source[source.index("planning_usage = CostAccumulator("):]
    planning = planning[:planning.index(")\n")]
    assert "call_wall_admission" not in planning
    assert source.count("call_wall_admission=call_wall_admission_of(") == 2
    assert source.count("development_budget_ledger.call_wall_admission = True") == 1
    assert source.count("call_wall_admission") - source.count("call_wall_admission_of") == 3


def test_the_single_call_ledger_does_not_admit(monkeypatch):
    import inspect

    source = inspect.getsource(wf)
    site = source[source.index("    ledger = DevelopmentBudgetLedger(\n        _single_call_"):]
    assert "call_wall_admission" not in site[:site.index(")\n")]


def test_planning_never_admits_the_bound():
    usage = CostAccumulator(server_error_admission=True)
    backend = arch._PlanningUsageBackend(
        SimpleNamespace(
            name="openai_compat", model=WALL_MODEL,
            features=SimpleNamespace(usd_limit="post_hoc"),
            invoke=lambda _invocation: _wall_call(),
        ),
        role="architect_planner", usage=usage,
    )

    with pytest.raises(arch._PlanningAccountingIncomplete):
        backend.invoke(Invocation(system="s", user="u", tools=None, max_turns=1, budget_usd=1.0))
    assert usage.call_wall_admission is False
    assert "call_wall_cost_bound" not in usage.to_dict()


# ----------------------------------------------------------------------
# The tier: a main implementer call ended by an admitted wall
# ----------------------------------------------------------------------


def _wall_ending(base: InvocationResult, wall: InvocationResult) -> InvocationResult:
    return replace(
        base,
        final_message="",
        transcript=(),
        stop_reason=wall.stop_reason,
        error=wall.error,
        usage=wall.usage,
        completeness=wall.completeness,
        pricing_evidence=wall.pricing_evidence,
        execution_trace=wall.execution_trace,
    )


def _main_call_backend(wall):
    from tests.test_workflows_tier_empty_diff_retry import _IncompleteTerminalTwiceBackend

    class _WallTwiceBackend(_IncompleteTerminalTwiceBackend):
        name = "stub-wall-twice"

        def __init__(self):
            super().__init__(terminal_kind="transport")

        def invoke(self, invocation):
            return _wall_ending(super().invoke(invocation), wall)

    return _WallTwiceBackend()


@pytest.mark.parametrize("admission", [True, False])
def test_a_main_call_on_an_admitted_wall_gets_its_one_recovery(
    tmp_path, monkeypatch, admission,
):
    from tests.test_workflows_tier_empty_diff_retry import _run as _run_tier

    backend = _main_call_backend(_wall_call())
    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main",
        lambda argv: pytest.fail("no attack phase after a failed step"),
    )

    rc, summary, repo = _run_tier(
        tmp_path,
        monkeypatch,
        backend,
        inherited_dirty=True,
        files_in_scope=("target.py", "failed_only.py"),
        extra_parameters={"swebench_metadata": {}},
        development_budget_ledger=_ledger(admission),
        budget_usd=1.0,
    )

    assert rc == 1
    assert repo.joinpath("target.py").read_text(encoding="utf-8") == "value = inherited\n"
    assert not repo.joinpath("failed_only.py").exists()
    if not admission:
        # Today's ending: no recovery, an accounting stop.
        assert len(backend.invocations) == 1
        assert summary["status"] == "incomplete_accounting"
        assert "call_wall_cost_bound" not in summary["costs"]
        return
    assert len(backend.invocations) == 2
    assert backend.invocations[1].max_turns == 24
    assert "INCOMPLETE-TERMINAL RECOVERY" in backend.invocations[1].user
    phase = summary["phase_1_slices"][0]
    assert phase["classification"] == "hard_fail_transport"
    assert phase["incomplete_terminal_recovery"]["retry_attempted"] is True
    assert summary["status"] != "incomplete_accounting"
    costs = summary["costs"]
    assert costs["accounting_debt"] is True
    assert costs["call_wall_cost_bound"]["covered"] is True
    assert costs["call_wall_cost_bound"]["unanswered_requests"] == 2
    assert costs["remaining_usd"] == pytest.approx(
        round(1.0 - 2 * (_served() + WALL_UPPER), 6),
    )


# ----------------------------------------------------------------------
# The tier: a build-feedback retry ended by an admitted wall (not kept)
# ----------------------------------------------------------------------


class _RetryOnTheWall:
    """The first call writes and is priced; the build retry ends on the wall."""

    name = "stub-build-retry-wall"
    model = WALL_MODEL

    def __init__(self, repo: Path, wall: InvocationResult):
        self.repo = repo
        self.wall = wall
        self.calls = 0

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        pass

    def close(self) -> None:
        pass

    def invoke(self, invocation) -> InvocationResult:
        self.calls += 1
        index = 0 if self.calls <= 2 else 1
        self.repo.joinpath(f"file_{index}.py").write_text(f"# implementation {self.calls}\n")
        exact = InvocationResult(
            final_message="done",
            transcript=(),
            usage=Usage(input_tokens=10, output_tokens=2, cost_usd=0.001),
            stop_reason="end_turn",
            completeness=ExecutionCompleteness(
                token_usage_complete=True, cost_complete=True,
                terminal_complete=True, trace_complete=True,
            ),
            execution_trace=BackendExecutionTrace(
                backend="openai_compat", requested_model=WALL_MODEL,
                events=(BackendExecutionEvent(sequence=0, kind="terminal", name="end_turn"),),
            ),
            pricing_evidence=UsagePricingEvidence(
                (UsagePricingSegment(10, 2, 0, 0, 0.001),), complete=True,
            ),
        )
        if self.calls == 2:
            return _wall_ending(exact, self.wall)
        return exact


def _gate_red_once(monkeypatch):
    calls = {"n": 0}

    from tests.test_workflows_tier_empty_diff_retry import (
        _failed_gate_outcome,
        _successful_gate_outcome,
    )

    def _gate(*args, **kwargs):  # noqa: ARG001
        calls["n"] += 1
        red = calls["n"] == 1
        outcome = (
            _failed_gate_outcome("verify_failed") if red else _successful_gate_outcome()
        )
        tier_workflow._build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="test_call_wall_gate_stub",
            succeeded=not red,
        )
        return outcome

    monkeypatch.setattr(tier_workflow._build_verify, "build_and_verify", _gate)
    return calls


def _run_build_retry(
    tmp_path, monkeypatch, *, slice_count, admission, wall=None, breach=None,
):
    from tests.test_workflows_tier_budget_terminal import _setup, _tier_documents

    repo, spec_dir, _ = _setup(tmp_path, monkeypatch, slice_count=slice_count)
    backend = _RetryOnTheWall(repo, wall if wall is not None else _wall_call())
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *args, **kwargs: backend,
    )
    gate = _gate_red_once(monkeypatch)
    monkeypatch.setattr(
        tier_workflow.breach_workflow,
        "main",
        breach if breach is not None else (
            lambda argv, **kwargs: pytest.fail("no attack phase: nothing was kept")
        ),
    )
    from crucible.workflows.tier import run_tier

    rc = run_tier(
        spec=spec_dir,
        tier_id="t0",
        cwd=str(repo),
        budget_usd=1.0,
        skip_build_verify=False,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        breach_policy=BreachPolicy(enabled=True, max_rounds=1),
        review_policy=ReviewPolicy(rubrics=()),
        build_retries=2,
        extra_parameters={"deepswe_metadata": {}},
        development_budget_ledger=_ledger(admission),
    )
    summary, result = _tier_documents(spec_dir)
    return rc, summary, result, backend, gate, repo


def test_a_build_retry_on_an_admitted_wall_keeps_the_gated_prior(tmp_path, monkeypatch):
    seeds = []

    def _observe_seed(argv, **kwargs):  # noqa: ARG001
        seeds.append(repo_dir.joinpath("file_0.py").read_text())
        from crucible.workflows import _mutation_journal

        parent = _mutation_journal._require_live_parent_transaction(  # noqa: SLF001
            argv[argv.index("--parent-mutation-transaction-id") + 1]
        )
        tier_workflow._build_verify._settle_no_process_writer_epoch(
            _mutation_journal.live_writer_epoch_family(parent),
            phase="test_call_wall_keep_breach_observation",
            succeeded=False,
        )
        raise RuntimeError("stop after observing the kept seed")

    repo_dir = tmp_path / "repo"
    rc, summary, result, backend, gate, repo = _run_build_retry(
        tmp_path, monkeypatch, slice_count=1, admission=True, breach=_observe_seed,
    )

    assert rc != 0
    assert backend.calls == 2
    assert gate["n"] == 1
    # The gated first version is kept and set aside for the attack phase; the
    # retry's own writes are restored; the remaining retry is not run.
    assert seeds == ["# implementation 1\n"]
    assert "build_retry_budget_terminal_restorations" not in summary
    (record,) = summary["build_retry_limit_terminal_restorations"]
    assert record["limit_cause"] == "call_wall"
    assert record["terminal_classification"] == "hard_fail_transport"
    assert summary["phase_1_slices"][0]["classification"] == "verify_failed"
    assert result["status"] == summary["status"] == "breach_exception"
    costs = summary["costs"]
    assert costs["call_wall_cost_bound"]["covered"] is True
    assert costs["accounting_debt"] is True


def test_without_the_flag_the_same_build_retry_stops_on_accounting(tmp_path, monkeypatch):
    rc, summary, result, backend, _gate, repo = _run_build_retry(
        tmp_path, monkeypatch, slice_count=1, admission=False,
    )

    assert rc != 0
    assert backend.calls == 2
    assert not repo.joinpath("file_0.py").exists()
    assert result["status"] == summary["status"] == "incomplete_accounting"
    assert "call_wall_cost_bound" not in summary["costs"]


def test_a_refused_replay_stops_the_build_retry_on_accounting(tmp_path, monkeypatch):
    refused = replace(
        wall_result(upper_scale=0.5),
        error=TransportError(message="wall", retriable=False),
    )
    rc, summary, result, _backend, _gate, _repo = _run_build_retry(
        tmp_path, monkeypatch, slice_count=1, admission=True, wall=refused,
    )

    assert rc != 0
    assert result["status"] == summary["status"] == "incomplete_accounting"


def test_in_a_two_step_tier_the_next_step_runs_and_the_tier_is_a_transport_failure(
    tmp_path, monkeypatch,
):
    rc, summary, result, backend, gate, repo = _run_build_retry(
        tmp_path, monkeypatch, slice_count=2, admission=True,
    )

    assert rc != 0
    assert backend.calls == 3
    assert gate["n"] == 2
    assert not repo.joinpath("file_0.py").exists()
    assert repo.joinpath("file_1.py").exists()
    assert result["status"] == summary["status"] == "incomplete_transport_failed"


# ----------------------------------------------------------------------
# The single call: unchanged
# ----------------------------------------------------------------------


def test_the_single_call_ending_on_the_wall_is_unchanged(tmp_path, monkeypatch):
    from tests.test_server_error_bound_benchmark import _BoundedSingleCallBackend
    from tests.test_workflows_deepswe import _prepare_parent_run, _real_writer_single_call

    summaries = []
    for name, bounded in (("bound", True), ("no-bound", False)):
        wall = _wall_call()
        if not bounded:
            wall = replace(wall, usage=replace(wall.usage, cost_bounds=None))

        class _WallSingleCall(_BoundedSingleCallBackend):
            def invoke(self, invocation, _wall=wall):
                super().invoke(invocation)
                return _wall

        root = tmp_path / name
        root.mkdir()
        backend = _WallSingleCall()
        ns, inst, _fixture = _real_writer_single_call(root, monkeypatch, backend)
        run_dir = _prepare_parent_run(root / "s" / "runs" / "rd")
        cost = CostAccumulator(server_error_admission=True, call_wall_admission=True)
        summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=cost)
        summaries.append({
            key: summary.get(key)
            for key in (
                "status", "cost_incomplete", "single_call_classification",
                "call_wall_bound_policy", "cost_bound_policy", "rankable",
            )
        })
    # The single call's ledger and accumulator do not admit the bound: the
    # task ends exactly as the same ending without it.
    assert summaries[0] == summaries[1]
    assert summaries[0]["single_call_classification"] is not None
    assert summaries[0]["call_wall_bound_policy"] is None
    assert summaries[0]["cost_bound_policy"] is None


# ----------------------------------------------------------------------
# The sweep: the fold admits only a summary's covered entries
# ----------------------------------------------------------------------


def _architect_wall_costs():
    costs = wall_summary(accumulator=_admitting(server_error_admission=True))
    costs["rollup_incomplete"] = True
    costs["pricing_rollup_incomplete"] = True
    return costs


def test_the_sweep_fold_books_the_bound_and_a_plain_one_refuses():
    costs = _architect_wall_costs()
    fold = CostAccumulator(server_error_admission=True, call_wall_admission=True)
    closed = CostAccumulator(server_error_admission=True)

    total = wf._rollup_architect_cost(fold, costs, task_id="task")
    wf._rollup_architect_cost(closed, costs, task_id="task")

    assert total == pytest.approx(costs["total_usd"])
    assert fold.budget_cost_usd == pytest.approx(total + WALL_UPPER)
    assert fold.to_dict()["unloaded_refs"] == 0
    assert fold.request_bound_budget_covered is True
    assert closed.to_dict()["rollup_incomplete"] is True
    assert closed.remaining() == 0.0


def test_a_reused_wall_row_restores_its_worst_case():
    from tests.test_workflows_deepswe import _lifecycle_summary

    costs = _architect_wall_costs()
    summary = _lifecycle_summary("task", "ext")
    summary["cost_usd"] = costs["total_usd"]
    summary["cost_incomplete"] = False
    summary["architect_costs"] = costs
    summary.update(wf._server_error_row_fields(costs, summary["cost_usd"]))
    record = wf._validate_lifecycle_record(wf._lifecycle_record(summary), line_number=1)

    assert wf._checkpoint_is_reusable(
        record, args=SimpleNamespace(rerun=False, rerun_status=[]),
    ) is True
    sweep = CostAccumulator(server_error_admission=True, call_wall_admission=True)
    wf._restore_checkpoint_cost(sweep, record, task_id="task")
    assert sweep.total_cost_usd == pytest.approx(record["cost_usd"])
    assert sweep.budget_cost_usd == pytest.approx(record["cost_upper_bound_usd"])


def test_the_sweep_counts_the_worst_case_and_reports_the_range(tmp_path, monkeypatch):
    from tests import test_workflows_deepswe as deepswe_tests

    costs = _architect_wall_costs()
    lower = costs["total_usd"]
    budget = lower + WALL_UPPER / 2
    manifest = deepswe_tests._build_corpus(tmp_path)
    ns = wf._parse_args([
        "--spec", str(tmp_path / "s"),
        "--dataset", str(manifest),
        "--implement",
        "--budget-usd", repr(budget),
        "--budget-usd-per-instance", repr(budget),
    ])

    def _task(inst, *, cost, child_budget_usd, **kwargs):
        total = wf._rollup_architect_cost(cost, costs, task_id=inst.task_id)
        return {
            "task_id": inst.task_id,
            "ext_id": inst.ext_id,
            "status": "resolved",
            "cost_usd": total,
            "cost_incomplete": False,
            **wf._server_error_row_fields(costs, total),
        }

    monkeypatch.setattr(wf, "_run_task_cascade", _task)
    rc = wf._implement_serial(wf._load_and_filter(ns), args=ns)
    run_dir = next((tmp_path / "s" / "runs").iterdir())
    summary = json.loads((run_dir / "summary.json").read_text())

    assert rc == 1
    assert summary["halt_reason"] == "aggregate_budget_exceeded"
    assert summary["cost_total_usd"] == pytest.approx(lower)
    assert summary["cost_upper_bound_usd"] == pytest.approx(lower + WALL_UPPER)
    assert summary["call_wall_unanswered_requests"] == 1
    assert "server_error_lost_attempts" not in summary
    assert summary["budget_remaining_usd"] == 0.0


def test_a_graded_wall_row_is_not_rankable(tmp_path, monkeypatch):
    from assay.corpus.runs import RunResult
    from assay.corpus.store import Corpus

    from crucible.workflows._run import open_run_with_capture
    from tests import test_workflows_deepswe as deepswe_tests
    from tests.test_workflows_deepswe import (
        _FIXTURE_WHITELIST,
        _run_cascade_with_reward_artifact,
        _v11_reward,
    )

    costs = _architect_wall_costs()

    def _publish(spec_dir: Path, *, cost_usd: float, **_kwargs) -> int:
        del cost_usd
        corpus = Corpus(spec_dir)
        with open_run_with_capture(corpus, "architect") as handle:
            handle.write_summary({
                "status": "complete",
                "authoritative_spent_usd": costs["total_usd"],
                "costs": costs,
            })
            handle.finalize(RunResult(status="complete", cost_usd=costs["total_usd"]))
        return 0

    monkeypatch.setattr(deepswe_tests, "_publish_architect_child", _publish)
    summary, corpus = _run_cascade_with_reward_artifact(
        tmp_path,
        monkeypatch,
        whitelist=_FIXTURE_WHITELIST,
        artifact="reward.json",
        payload=json.dumps(
            _v11_reward(f2p_passed=2, f2p_total=2, p2p_passed=3, p2p_total=3)
        ),
    )

    assert summary["status"] == "resolved"
    assert summary["cost_incomplete"] is False
    assert summary["rankable"] is False
    assert summary["call_wall_unanswered_requests"] == 1
    assert summary["cost_upper_bound_usd"] == pytest.approx(summary["cost_usd"] + WALL_UPPER)
    measurement = corpus.get_measurement(summary["hidden_verifier_measurement_ref"])
    assert measurement.values["rankable"] == 0.0
    record = wf._validate_lifecycle_record(wf._lifecycle_record(summary), line_number=1)
    assert record["status_policy"] == "reusable"



# ----------------------------------------------------------------------
# The Architect walk: a covered wall bound does not stop it
# ----------------------------------------------------------------------


def _walk_policy() -> DevelopmentBudgetPolicy:
    return DevelopmentBudgetPolicy(
        task_budget_usd=1.0, planning_review_cap_usd=0.4,
        implementation_verifier_reserve_usd=0.5, contingency_usd=0.1,
        roles=(RoleAllocation(
            role="implementer", group="implementation_verifier", max_calls=2,
            max_output_tokens=100_000, max_wall_seconds=600.0, max_cost_usd=0.5,
        ),),
    )


def _install_wall_walk(monkeypatch, *, tier_result):
    from contextlib import contextmanager

    from assay import PlanOutcome
    from assay.corpus.runs import RunResult
    from assay.corpus.store import Corpus

    from crucible.workflows._development_budget import call_wall_admission_of
    from crucible.workflows._run import open_run_with_capture
    from tests.test_workflows_architect_costs import _make_impl, _three_tier_dag

    dag = replace(_three_tier_dag(), tiers=_three_tier_dag().tiers[:1])
    planner = _exact(srv_result(lost=()))

    class _Backend:
        name = "openai_compat"
        model = SRV_MODEL
        features = SimpleNamespace(usd_limit="post_hoc")

        def invoke(self, invocation):
            return planner

    class _Pool:
        def get(self, *args, **kwargs):
            return _Backend()

    @contextmanager
    def _pool(*args, **kwargs):
        yield _Pool()

    def _run_plan(spec, **kwargs):
        result = kwargs["planner_backend"].invoke(None)
        usage = result.usage
        return PlanOutcome(
            spec=spec.with_tier_dag(dag), candidate_dag=dag, candidate_ref=None,
            decision="accepted", status="accepted", rounds_used=1,
            final_critic_decision="pass", final_judge_decision="pass", reason="t",
            cost_usd=usage.cost_usd, input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens, cache_creation_tokens=0,
            cache_read_tokens=0, pricing_evidence=result.pricing_evidence,
            execution_completeness=result.completeness,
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
                backend="openai_compat", model=WALL_MODEL,
            ),
            execution_completeness=tier_result.completeness,
            pricing_evidence=tier_result.pricing_evidence,
            cache_creation_tokens=0, cache_read_tokens=0,
            cost_bounds=usage.cost_bounds,
        )
        corpus.put_record(impl, kind="implementations")
        corpus.put_spec(current.with_implementation(impl))
        ledger = kwargs.get("development_budget_ledger")
        child_costs = CostAccumulator(
            server_error_admission=ledger is not None,
            call_wall_admission=call_wall_admission_of(ledger),
        )
        child_costs.record(
            role="implementer", usage=_record_of(tier_result),
            backend_name="openai_compat", model=WALL_MODEL,
            pricing_evidence=tier_result.pricing_evidence,
        )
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
    monkeypatch.setattr(
        arch, "plan_contract_fingerprint", lambda *args, **kwargs: "sha256:" + "a" * 64,
    )
    monkeypatch.setattr(
        arch, "bind_plan_contract",
        lambda corpus, staged_spec, *, fingerprint: staged_spec,
    )
    return planner


@pytest.mark.parametrize("ledger", [True, False])
def test_the_architect_walk_goes_on_past_a_covered_wall_bound(tmp_path, monkeypatch, ledger):
    from tests.test_workflows_architect_costs import _architect_summary, _make_corpus

    corpus = _make_corpus(tmp_path)
    planner = _install_wall_walk(monkeypatch, tier_result=_wall_call())

    rc = arch.run_architect(
        planner_count=1, spec=Path(corpus.spec_dir), cwd=str(tmp_path),
        budget_usd=1.0, skip_validate=True,
        development_budget_policy=_walk_policy() if ledger else None,
    )

    summary = _architect_summary(corpus)
    if not ledger:
        assert rc != 0
        assert summary["status"] == "budget_accounting_incomplete"
        return
    assert summary["status"] == "complete", summary.get("status")
    assert rc == 0
    costs = summary["costs"]
    spent = planner.usage.cost_usd + _served()
    assert costs["accounting_debt"] is True
    assert costs["pricing_rollup_incomplete"] is True
    assert "server_error_cost_bound" not in costs
    block = costs["call_wall_cost_bound"]
    assert block["covered"] is True and block["unanswered_requests"] == 1
    assert block["cost_upper_usd"] == pytest.approx(spent + WALL_UPPER)
    assert costs["remaining_usd"] == pytest.approx(round(1.0 - spent - WALL_UPPER, 6))
    assert summary["tier_results"][0]["cost_rollup_incomplete"] is False
    assert dc.request_bound_summary_covered(costs) is not None
    # The summary the walk writes is the one the benchmark row is made from.
    row = wf._server_error_row_fields(costs, costs["total_usd"])
    assert row["call_wall_unanswered_requests"] == 1
    assert row["cost_upper_bound_usd"] == pytest.approx(costs["total_usd"] + WALL_UPPER)
