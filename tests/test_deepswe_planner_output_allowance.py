"""The planner role's cumulative output allowance follows its route's limit.

The allowance is the planner's configured per-reply output limit times its
call count, never below the fixed 16,384-token figure, so a route that states
16,384 or no planner limit keeps exactly the earlier allowance.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from crucible.workflows import deepswe as wf
from crucible.workflows._development_budget import DevelopmentBudgetLedger
from tests.test_development_budget import _Backend, _invocation, _result
from tests.test_workflows_deepswe import _build_corpus


def _allocations(policy):
    return {item.role: item for item in policy.roles}


def _route(tmp_path: Path, *, planner_extra: str | None, critic_extra: str | None = None) -> Path:
    lines = [
        "schema_version: crucible.backend-routing.v1",
        "default:",
        "  backend: openai_compat",
        "  model: routed-model",
        "  base_url: https://provider.invalid/v1",
        "roles:",
        "  architect_planner:",
        "    backend: openai_compat",
        "    model: routed-model",
    ]
    if planner_extra is not None:
        lines += ["    extra:", f"      {planner_extra}"]
    if critic_extra is not None:
        lines += [
            "  architect_critic:",
            "    backend: openai_compat",
            "    model: routed-model",
            "    extra:",
            f"      {critic_extra}",
        ]
    path = tmp_path / "route.yaml"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _kwargs_policy(tmp_path: Path, route: Path):
    manifest = _build_corpus(tmp_path)
    args = wf._parse_args([
        "--spec", str(tmp_path / "s"), "--dataset", str(manifest),
        "--implement", "--budget-usd-per-instance", "12",
        "--backend-config", str(route),
    ])
    inst = wf._load_and_filter(args)[0]
    kwargs = wf._build_run_architect_kwargs(
        args=args, inst=inst, instance_spec_dir=tmp_path / "instance",
        container_id="author", instance_log_dir=tmp_path / "logs",
        host_workspace=tmp_path / "workspace", budget_usd=12.0,
    )
    return args, kwargs["development_budget_policy"]


def test_planner_limit_32768_gets_ten_full_replies() -> None:
    policy = wf._deepswe_development_budget_policy(
        12.0, planner_count=3, planner_response_max_tokens=32_768,
    )
    planner = _allocations(policy)["architect_planner"]
    assert planner.max_calls == 10
    assert planner.max_output_tokens == 327_680


@pytest.mark.parametrize("limit", [None, 16_384, 8_192])
@pytest.mark.parametrize("count,expected", [(1, 147_456), (3, 163_840), (8, 409_600)])
def test_planner_limit_at_or_below_16384_keeps_todays_allowance(limit, count, expected) -> None:
    today = wf._deepswe_development_budget_policy(12.0, planner_count=count)
    policy = wf._deepswe_development_budget_policy(
        12.0, planner_count=count, planner_response_max_tokens=limit,
    )
    assert _allocations(policy)["architect_planner"].max_output_tokens == expected
    assert policy == today
    assert policy.digest == today.digest


def test_raised_planner_limit_moves_no_other_role_or_cap() -> None:
    today = wf._deepswe_development_budget_policy(12.0, planner_count=3)
    raised = wf._deepswe_development_budget_policy(
        12.0, planner_count=3, planner_response_max_tokens=32_768,
    )
    before, after = _allocations(today), _allocations(raised)
    assert set(before) == set(after)
    for role in before:
        if role != "architect_planner":
            assert after[role] == before[role]
    planner_before, planner_after = before["architect_planner"], after["architect_planner"]
    assert (
        planner_after.group,
        planner_after.max_calls,
        planner_after.max_wall_seconds,
        planner_after.max_cost_usd,
        planner_after.protected_tail_usd,
    ) == (
        planner_before.group,
        planner_before.max_calls,
        planner_before.max_wall_seconds,
        planner_before.max_cost_usd,
        planner_before.protected_tail_usd,
    )
    assert raised.planning_review_cap_usd == today.planning_review_cap_usd
    assert raised.implementation_verifier_reserve_usd == today.implementation_verifier_reserve_usd
    assert raised.contingency_usd == today.contingency_usd


def test_call_beyond_derived_allowance_is_denied_before_dispatch_as_today() -> None:
    ledger = DevelopmentBudgetLedger(
        wf._deepswe_development_budget_policy(
            12.0, planner_count=3, planner_response_max_tokens=32_768,
        )
    )
    raw = _Backend([_result(cost=0.01, output_tokens=65_536) for _ in range(5)])
    wrapped = ledger.wrap("architect_planner", raw)

    # 196,608 tokens, beyond the fixed figure, no longer stop the planner.
    for _ in range(5):
        assert wrapped.invoke(_invocation(budget_usd=12.0)).error is None

    denied = wrapped.invoke(_invocation(budget_usd=12.0))
    assert len(raw.invocations) == 5
    assert denied.stop_reason == "budget_exhausted"
    assert denied.error is not None
    assert denied.error.kind == "budget_exhausted"
    assert type(denied.error).__name__ == "BudgetExhausted"
    assert denied.error.message == (
        "role allocation exhausted before transport: output_tokens"
    )
    assert denied.completeness.token_usage_complete is True
    summary = ledger.to_summary()["roles"]["architect_planner"]
    assert summary["limits"]["output_tokens"] == 327_680
    assert summary["usage"]["output_tokens"] == 327_680
    assert summary["exhausted_by"] == "output_tokens"


def test_route_planner_limit_reaches_the_task_policy(tmp_path: Path) -> None:
    args, policy = _kwargs_policy(
        tmp_path, _route(tmp_path, planner_extra="max_tokens: 32768"),
    )
    assert wf._configured_planner_response_max_tokens(args) == 32_768
    assert _allocations(policy)["architect_planner"].max_output_tokens == 327_680


@pytest.mark.parametrize(
    "planner_extra,critic_extra",
    [(None, None), ("max_tokens: 16384", None), (None, "max_tokens: 32768")],
)
def test_route_without_a_raised_planner_limit_keeps_todays_policy(
    tmp_path: Path, planner_extra, critic_extra,
) -> None:
    _args, policy = _kwargs_policy(
        tmp_path,
        _route(tmp_path, planner_extra=planner_extra, critic_extra=critic_extra),
    )
    today = wf._deepswe_development_budget_policy(12.0, planner_count=3)
    assert _allocations(policy)["architect_planner"].max_output_tokens == 163_840
    assert policy.digest == today.digest
