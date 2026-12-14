# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A call-wall bound in the Architect rollup and the benchmark row.

These readers explain a summary's incomplete implementer call by its
call-wall bound only when the summary's own producer admitted it (the block
says ``covered``) and its ledger entry names exactly that call. The bound is
reported apart from known cost and apart from recovered server-error
bounds; the row is a range and not rankable. A summary that holds no
call-wall key is read exactly as before.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from crucible.backends import call_wall_bound as cwb
from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import (
    CALL_WALL_BOUND_POLICY,
    SERVER_ERROR_BOUND_POLICY,
)
from crucible.common.cost import CostAccumulator
from crucible.workflows import architect as arch
from crucible.workflows import deepswe as wf
from crucible.workflows._diagnostic_cost import (
    call_wall_excess_usd,
    request_bound_excess_usd,
    request_bound_summary_covered,
    server_error_summary_covered,
)

from tests.test_call_wall_bound import MODEL as WALL_MODEL
from tests.test_call_wall_bound import ROW as WALL_ROW
from tests.test_call_wall_bound import _upper, wall_result
from tests.test_server_error_bound import MODEL as SRV_MODEL
from tests.test_server_error_bound import ROW as SRV_ROW
from tests.test_server_error_bound import srv_result
from tests.test_workflows_deepswe import _lifecycle_summary


WALL_UPPER = _upper()
SRV_UPPER = seb.request_upper_bound_usd(
    SRV_ROW, input_bound_tokens=5000, output_limit_tokens=1000,
)


@pytest.fixture(autouse=True)
def _price_rows(monkeypatch):
    rows = {WALL_MODEL: WALL_ROW, SRV_MODEL: SRV_ROW}

    def lookup(model):
        if model not in rows:
            raise ValueError("no price row")
        return rows[model]

    monkeypatch.setattr(cwb, "pricing_for_model", lookup)
    monkeypatch.setattr(seb, "pricing_for_model", lookup)


def _record_of(result):
    """The tier's view of one call (an Implementation's usage fields)."""

    return SimpleNamespace(
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        cost_usd=result.usage.cost_usd,
        cache_creation_tokens=0,
        cache_read_tokens=0,
        cost_bounds=result.usage.cost_bounds,
        accounting_debt=("cost_complete", "token_usage_complete"),
        execution_completeness=result.completeness,
    )


def _exact(result):
    """``result`` as a served reply with complete accounting and no bound."""

    from dataclasses import replace

    return replace(
        result,
        usage=replace(result.usage, cost_bounds=None),
        completeness=replace(
            result.completeness, token_usage_complete=True, cost_complete=True,
        ),
        pricing_evidence=replace(result.pricing_evidence, complete=True),
    )


def wall_summary(
    *,
    role: str = "implementer",
    covered: bool = True,
    server_error: bool = False,
    extra_unexplained: bool = False,
    accumulator: CostAccumulator | None = None,
) -> dict:
    """A cost summary as an admitting producer writes it.

    One exact call, then (optionally) a recovered server error, then the
    implementer call ended by its wall with a request in flight. Built by
    hand from a non-admitting accumulator's call ledger, with the two
    call-wall keys the admitting accumulator adds.
    """

    costs = accumulator if accumulator is not None else CostAccumulator(
        server_error_admission=server_error,
    )
    exact = _exact(srv_result(lost=()))
    costs.record(
        role="planner", usage=exact.usage, backend_name="openai_compat",
        model=SRV_MODEL, pricing_evidence=exact.pricing_evidence,
    )
    if server_error:
        bounded = srv_result()
        costs.record(
            role="architect_critic", usage=bounded.usage,
            backend_name="openai_compat", model=SRV_MODEL,
            pricing_evidence=bounded.pricing_evidence,
        )
    wall = wall_result()
    costs.record(
        role=role, usage=_record_of(wall), backend_name="openai_compat",
        model=WALL_MODEL, pricing_evidence=wall.pricing_evidence,
    )
    if extra_unexplained:
        other = srv_result(lost=())
        costs.record(
            role="implementer", usage=other.usage, backend_name="openai_compat",
            model=SRV_MODEL, pricing_evidence=other.pricing_evidence,
        )
    summary = costs.to_dict()
    if "call_wall_cost_bound" in summary:
        return summary
    wall_index = 2 if server_error else 1
    total = summary["total_usd"]
    if server_error:
        # The admitting producer has no unbounded debt beside its bounds.
        summary["server_error_cost_bound"]["covered"] = covered
    summary["call_wall_cost_bound"] = {
        "policy": CALL_WALL_BOUND_POLICY,
        "unanswered_requests": 1,
        "call_wall_excess_usd": WALL_UPPER,
        "cost_lower_usd": total,
        "cost_upper_usd": total + WALL_UPPER + (SRV_UPPER if server_error else 0.0),
        "covered": covered,
    }
    summary["call_wall_bounds_by_call"] = [{
        "call_index": wall_index,
        "role": role,
        "backend": "openai_compat",
        "model": WALL_MODEL,
        "cost_bounds": wall.usage.cost_bounds.to_record(),
    }]
    return summary


def _server_only_summary() -> dict:
    costs = CostAccumulator(server_error_admission=True)
    for result, role in ((_exact(srv_result(lost=())), "planner"), (srv_result(), "architect_critic")):
        costs.record(
            role=role, usage=result.usage, backend_name="openai_compat",
            model=SRV_MODEL, pricing_evidence=result.pricing_evidence,
        )
    return costs.to_dict()


# ----------------------------------------------------------------------
# The summary check
# ----------------------------------------------------------------------


def test_a_summary_without_a_call_wall_key_is_read_as_before():
    server_only = _server_only_summary()
    exact = CostAccumulator()
    exact.record(
        role="planner", usage=_exact(srv_result(lost=())).usage,
        backend_name="openai_compat", model=SRV_MODEL,
    )

    for summary in (server_only, exact.to_dict(), {}, {"unloaded_refs": 0}):
        assert request_bound_summary_covered(summary) == (
            server_error_summary_covered(summary)
        )
    assert request_bound_summary_covered(server_only) is not None


def test_a_covered_implementer_wall_call_explains_the_summary():
    summary = wall_summary()

    bounds = request_bound_summary_covered(summary)

    assert bounds is not None
    assert [s.policy for s in bounds.segments][-1] == CALL_WALL_BOUND_POLICY
    assert call_wall_excess_usd(bounds) == pytest.approx(WALL_UPPER)
    assert request_bound_excess_usd(bounds) == pytest.approx(WALL_UPPER)
    # The reader of recovered server errors alone does not explain it.
    assert server_error_summary_covered(summary) is None


def test_both_ledgers_together_explain_the_summary():
    summary = wall_summary(server_error=True)

    bounds = request_bound_summary_covered(summary)

    assert bounds is not None
    assert call_wall_excess_usd(bounds) == pytest.approx(WALL_UPPER)
    assert request_bound_excess_usd(bounds) == pytest.approx(WALL_UPPER + SRV_UPPER)
    assert server_error_summary_covered(summary) is None


def _duplicate_index(summary):
    summary["server_error_bounds_by_call"].append(
        {**summary["call_wall_bounds_by_call"][0]},
    )


@pytest.mark.parametrize(
    ("build", "change"),
    [
        pytest.param({"role": "architect_planner"}, None, id="not-an-implementer"),
        pytest.param({"covered": False}, None, id="block-not-covered"),
        pytest.param({"extra_unexplained": True}, None, id="unexplained-call"),
        pytest.param(
            {}, lambda s: s["call_wall_cost_bound"].update(policy="other"),
            id="foreign-policy",
        ),
        pytest.param({}, lambda s: s.update(unloaded_refs=1), id="unloaded-ref"),
        pytest.param(
            {}, lambda s: s.update(diagnostic_cost_policy="x"), id="diagnostic",
        ),
        pytest.param(
            {}, lambda s: s.pop("call_wall_cost_bound"), id="no-block",
        ),
        pytest.param(
            {}, lambda s: s.update(call_wall_bounds_by_call=[]), id="no-entry",
        ),
        pytest.param(
            {}, lambda s: s["call_wall_bounds_by_call"][0].update(call_index=0),
            id="names-a-complete-call",
        ),
        pytest.param(
            {}, lambda s: s["call_wall_bounds_by_call"][0].update(model="other"),
            id="other-model",
        ),
        pytest.param(
            {},
            lambda s: s["call_wall_bounds_by_call"][0]["cost_bounds"]["segments"][-1].update(
                policy=SERVER_ERROR_BOUND_POLICY,
            ),
            id="wrong-segment-policy",
        ),
        pytest.param(
            {"server_error": True}, _duplicate_index, id="one-call-in-both-ledgers",
        ),
        pytest.param(
            {"server_error": True},
            lambda s: s["server_error_cost_bound"].update(covered=False),
            id="server-block-not-covered",
        ),
    ],
)
def test_the_summary_check_refuses(build, change):
    summary = wall_summary(**build)
    if change is not None:
        change(summary)

    assert request_bound_summary_covered(summary) is None


# ----------------------------------------------------------------------
# The Architect projection and authoritative summary
# ----------------------------------------------------------------------


def test_the_projection_carries_the_wall_bound_apart():
    projection = arch._pricing_summary_projection(wall_summary(), label="tier")

    assert projection.valid, projection.error
    assert projection.server_error_bounds_by_call == ()
    assert projection.server_error_lost_attempts == 0
    assert projection.server_error_excess_usd == 0.0
    assert [e["call_index"] for e in projection.call_wall_bounds_by_call] == [1]
    assert projection.call_wall_unanswered_requests == 1
    assert projection.call_wall_excess_usd == pytest.approx(WALL_UPPER)


def test_a_server_error_projection_holds_no_wall_field():
    projection = arch._pricing_summary_projection(_server_only_summary(), label="t")

    assert projection.valid
    assert projection.call_wall_bounds_by_call == ()
    assert projection.call_wall_unanswered_requests == 0
    assert projection.call_wall_excess_usd == 0.0


def test_an_uncovered_wall_summary_is_not_a_valid_projection():
    projection = arch._pricing_summary_projection(
        wall_summary(covered=False), label="tier",
    )

    assert not projection.valid


def _authoritative(tier_summary, *, budget=1.0, **kwargs):
    projection = arch._pricing_summary_projection(tier_summary, label="tier")
    assert projection.valid, projection.error
    spent = tier_summary["total_usd"]
    return arch._authoritative_cost_summary(
        CostAccumulator(), budget_usd=budget, spent_usd=spent,
        planning_usage=CostAccumulator(),
        tier_pricing_evidence_by_call=projection.calls,
        tier_pricing_evidence_active=True,
        tier_input_tokens=tier_summary["total_input_tokens"],
        tier_output_tokens=tier_summary["total_output_tokens"],
        tier_server_error_bounds_by_call=projection.server_error_bounds_by_call,
        tier_call_wall_bounds_by_call=projection.call_wall_bounds_by_call,
        **kwargs,
    ), spent


def test_the_authoritative_summary_reports_the_range_and_debits_the_bound():
    summary, spent = _authoritative(wall_summary())

    # The raw truth stays visible.
    assert summary["accounting_debt"] is True
    assert summary["pricing_rollup_incomplete"] is True
    assert summary["pricing_evidence"]["complete"] is False
    assert "server_error_cost_bound" not in summary
    block = summary["call_wall_cost_bound"]
    assert block == {
        "policy": CALL_WALL_BOUND_POLICY,
        "unanswered_requests": 1,
        "call_wall_excess_usd": pytest.approx(WALL_UPPER),
        "cost_lower_usd": spent,
        "cost_upper_usd": pytest.approx(spent + WALL_UPPER),
        "covered": True,
    }
    assert summary["remaining_usd"] == pytest.approx(round(1.0 - spent - WALL_UPPER, 6))
    assert request_bound_summary_covered(summary) is not None
    assert server_error_summary_covered(summary) is None


def test_the_authoritative_summary_keeps_each_kind_apart():
    summary, spent = _authoritative(wall_summary(server_error=True))

    server = summary["server_error_cost_bound"]
    wall = summary["call_wall_cost_bound"]
    assert server["covered"] is True and wall["covered"] is True
    assert server["lost_attempts"] == 1
    assert server["cost_upper_usd"] == pytest.approx(spent + SRV_UPPER)
    assert wall["cost_upper_usd"] == pytest.approx(spent + SRV_UPPER + WALL_UPPER)
    assert summary["remaining_usd"] == pytest.approx(
        round(1.0 - spent - SRV_UPPER - WALL_UPPER, 6)
    )
    assert request_bound_summary_covered(summary) is not None


def test_any_other_cause_keeps_the_fail_closed_zero():
    summary, _spent = _authoritative(wall_summary(), accounting_incomplete=True)

    assert summary["remaining_usd"] == 0.0
    assert summary["call_wall_cost_bound"]["covered"] is False
    assert request_bound_summary_covered(summary) is None


def test_a_planning_wall_entry_is_never_carried_into_the_rollup():
    # Planning does not admit the bound: a projection of a planning summary
    # that holds one is not offered to the rollup as an explained call.
    planning_summary = wall_summary(role="implementer")
    planning = arch._pricing_summary_projection(planning_summary, label="planning")
    assert planning.valid
    summary = arch._authoritative_cost_summary(
        CostAccumulator(), budget_usd=1.0, spent_usd=planning_summary["total_usd"],
        planning_usage=SimpleNamespace(
            to_dict=lambda: planning_summary, diagnostic_cost_policy=None,
        ),
    )
    assert "call_wall_cost_bound" not in summary
    assert summary["remaining_usd"] == 0.0


def test_without_a_wall_entry_the_authoritative_summary_holds_no_wall_key():
    tier = CostAccumulator(server_error_admission=True)
    result = srv_result()
    tier.record(
        role="implementer", usage=result.usage, backend_name="openai_compat",
        model=SRV_MODEL, pricing_evidence=result.pricing_evidence,
    )
    with_keyword, spent = _authoritative(tier.to_dict())
    projection = arch._pricing_summary_projection(tier.to_dict(), label="tier")
    without_keyword = arch._authoritative_cost_summary(
        CostAccumulator(), budget_usd=1.0, spent_usd=spent,
        planning_usage=CostAccumulator(),
        tier_pricing_evidence_by_call=projection.calls,
        tier_pricing_evidence_active=True,
        tier_input_tokens=tier.to_dict()["total_input_tokens"],
        tier_output_tokens=tier.to_dict()["total_output_tokens"],
        tier_server_error_bounds_by_call=projection.server_error_bounds_by_call,
    )

    assert json.dumps(with_keyword, sort_keys=True) == json.dumps(
        without_keyword, sort_keys=True,
    )
    assert not any(key.startswith("call_wall") for key in with_keyword)
    assert with_keyword["server_error_cost_bound"]["covered"] is True
    assert with_keyword["remaining_usd"] == pytest.approx(round(1.0 - spent - SRV_UPPER, 6))


# ----------------------------------------------------------------------
# The benchmark row, its validator, the measurement and the payload
# ----------------------------------------------------------------------


def test_a_server_error_row_keeps_its_exact_fields():
    costs = _server_only_summary()

    fields = wf._server_error_row_fields(costs, costs["total_usd"])

    assert list(fields) == [
        "cost_bound_policy", "cost_upper_bound_usd",
        "server_error_lost_attempts", "rankable",
    ]
    assert fields["cost_upper_bound_usd"] == pytest.approx(costs["total_usd"] + SRV_UPPER)


def test_a_wall_row_reports_the_range_and_the_count():
    costs = wall_summary()

    fields = wf._server_error_row_fields(costs, costs["total_usd"])

    assert fields == {
        "cost_upper_bound_usd": pytest.approx(costs["total_usd"] + WALL_UPPER),
        "call_wall_bound_policy": CALL_WALL_BOUND_POLICY,
        "call_wall_unanswered_requests": 1,
        "rankable": False,
    }


def test_a_row_with_both_kinds_names_both():
    costs = wall_summary(server_error=True)

    fields = wf._server_error_row_fields(costs, costs["total_usd"])

    assert fields == {
        "cost_bound_policy": SERVER_ERROR_BOUND_POLICY,
        "server_error_lost_attempts": 1,
        "cost_upper_bound_usd": pytest.approx(
            costs["total_usd"] + WALL_UPPER + SRV_UPPER,
        ),
        "call_wall_bound_policy": CALL_WALL_BOUND_POLICY,
        "call_wall_unanswered_requests": 1,
        "rankable": False,
    }


def test_the_row_field_names_do_not_meet_the_not_attacked_keys():
    not_attacked = {
        "unattacked_tier_count", "unattacked_tiers", "unattacked_tiers_malformed",
        "attack_phase_coverage", "tasks_not_attacked", "tasks_partly_attacked",
        "tasks_resolved_not_attacked", "tasks_resolved_attacked",
    }

    assert not set(wf._CALL_WALL_ROW_FIELDS) & not_attacked
    assert not {"call_wall_unanswered_requests"} & not_attacked


def _wall_row(costs=None, **overrides):
    costs = wall_summary() if costs is None else costs
    # The flags an Architect summary carries; only the bound explains them.
    costs["rollup_incomplete"] = True
    costs["pricing_rollup_incomplete"] = True
    summary = _lifecycle_summary("task", "ext")
    summary["cost_usd"] = costs["total_usd"]
    summary["cost_incomplete"] = False
    summary["architect_costs"] = costs
    summary.update(wf._server_error_row_fields(costs, summary["cost_usd"]))
    summary.update(overrides)
    return summary


def test_a_wall_lifecycle_row_carries_the_range_and_validates():
    summary = _wall_row()

    record = wf._lifecycle_record(summary)
    validated = wf._validate_lifecycle_record(record, line_number=1)

    assert validated["call_wall_bound_policy"] == CALL_WALL_BOUND_POLICY
    assert validated["call_wall_unanswered_requests"] == 1
    assert "cost_bound_policy" not in validated
    assert "server_error_lost_attempts" not in validated
    assert validated["cost_upper_bound_usd"] == pytest.approx(
        summary["cost_usd"] + WALL_UPPER,
    )
    assert validated["rankable"] is False
    assert validated["cost_incomplete"] is False
    assert validated["status_policy"] == "reusable"


def test_a_row_with_both_kinds_validates():
    record = wf._lifecycle_record(_wall_row(wall_summary(server_error=True)))

    validated = wf._validate_lifecycle_record(record, line_number=1)

    assert validated["server_error_lost_attempts"] == 1
    assert validated["call_wall_unanswered_requests"] == 1


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"call_wall_unanswered_requests": 0}, id="no-request"),
        pytest.param({"call_wall_unanswered_requests": True}, id="bool-count"),
        pytest.param({"call_wall_unanswered_requests": 2}, id="count-mismatch"),
        pytest.param({"call_wall_bound_policy": "other-policy"}, id="other-policy"),
        pytest.param({"cost_upper_bound_usd": 0.0}, id="upper-below-cost"),
        pytest.param({"cost_upper_bound_usd": 99.0}, id="upper-mismatch"),
        pytest.param({"rankable": True}, id="rankable"),
        pytest.param({"cost_incomplete": True}, id="cost-incomplete"),
        pytest.param({"diagnostic_only": True}, id="beside-diagnostic-only"),
        pytest.param({"server_error_lost_attempts": 1}, id="lone-server-mark"),
        pytest.param({"architect_costs": None}, id="no-call-ledger"),
    ],
)
def test_the_validator_rejects_contradictory_wall_marks(change):
    record = wf._lifecycle_record(_wall_row())
    record.update(change)

    with pytest.raises(ValueError, match="call-wall cost range"):
        wf._validate_lifecycle_record(record, line_number=1)


def test_a_bare_wall_count_without_its_policy_is_refused():
    record = wf._lifecycle_record(_lifecycle_summary("task", "ext"))
    record["call_wall_unanswered_requests"] = 1

    with pytest.raises(ValueError, match="call-wall cost range"):
        wf._validate_lifecycle_record(record, line_number=1)
