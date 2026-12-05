# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A fixed accumulator sequence with no recovered server-error call.

``golden_summaries`` takes the accumulator module and the diagnostic price row, so the
same sequence can run against the code before and after the recovered
server-error booking; ``tests/test_server_error_bound.py`` compares its result
with the projection the code produced before that change.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from assay import Usage, UsageCostBoundSegment, UsageCostBounds, UsagePricingEvidence, UsagePricingSegment


def _evidence(*segments: tuple[int, int, float], complete: bool) -> UsagePricingEvidence:
    return UsagePricingEvidence(
        segments=tuple(UsagePricingSegment(i, o, 0, 0, c) for i, o, c in segments),
        complete=complete,
    )


def golden_summaries(cost_module: Any, diagnostic_row: Any, **accumulator_kwargs: Any) -> dict[str, Any]:
    accumulator = cost_module.CostAccumulator
    limit_error = cost_module.CostLimitExceeded
    out: dict[str, Any] = {}

    strict = accumulator(max_cost_usd=5.0, **accumulator_kwargs)
    strict.record(
        role="planner", usage=Usage(100, 50, 0.01), backend_name="openai_compat",
        model="model-a", pricing_evidence=_evidence((100, 50, 0.01), complete=True),
    )
    out["strict_after_exact"] = strict.to_dict()
    out["strict_remaining_after_exact"] = strict.remaining()
    strict.record(
        role="critic", usage=Usage(200, 20, 0.02), backend_name="openai_compat",
        model="model-a", pricing_evidence=_evidence((200, 20, 0.02), complete=False),
    )
    out["strict_after_incomplete_result"] = strict.to_dict()
    out["strict_remaining_after_incomplete_result"] = strict.remaining()
    strict.record(
        role="judge",
        usage=SimpleNamespace(
            cost_usd=0.03, input_tokens=10, output_tokens=5,
            accounting_debt=("cost_complete",),
        ),
        backend_name="backend-b", model="model-b",
    )
    strict.record(
        role="planner", usage=Usage(300, 30, 0.0), backend_name="openai_compat",
        model="model-free", pricing_evidence=_evidence((300, 30, 0.0), complete=True),
    )
    out["strict_after_debt_and_zero_rate"] = strict.to_dict()
    out["strict_remaining_final"] = strict.remaining()
    out["strict_budget_cost_usd"] = strict.budget_cost_usd
    strict.note_accounting_debt(role="planner", missing=("token_usage_complete",))
    out["strict_after_note"] = strict.to_dict()

    uncapped = accumulator(**accumulator_kwargs)
    uncapped.record(
        role="implementer", usage=Usage(7, 3, 0.5), backend_name="backend-c", model="model-c",
    )
    out["uncapped"] = uncapped.to_dict()
    out["uncapped_remaining"] = uncapped.remaining()

    capped = accumulator(max_cost_usd=0.015, **accumulator_kwargs)
    capped.record(role="a", usage=Usage(1, 1, 0.01), backend_name="backend-c", model="model-c")
    try:
        capped.record(role="a", usage=Usage(1, 1, 0.01), backend_name="backend-c", model="model-c")
        out["cap_error"] = None
    except limit_error as exc:
        out["cap_error"] = str(exc)
    out["capped"] = capped.to_dict()

    policy = cost_module.DIAGNOSTIC_COST_POLICY
    row = diagnostic_row
    lower = row.compute_cost(input_tokens=1000, output_tokens=100, cache_creation_tokens=0, cache_read_tokens=1000)
    upper = row.compute_cost(input_tokens=1000, output_tokens=100, cache_creation_tokens=0, cache_read_tokens=0)
    bounds = UsageCostBounds((UsageCostBoundSegment(1000, 100, 0, None, lower, upper, policy),), True)
    diagnostic = accumulator(max_cost_usd=1.0, diagnostic_cost_policy=policy, **accumulator_kwargs)
    diagnostic.record(
        role="planner",
        usage=Usage(1000, 100, lower, cost_bounds=bounds),
        backend_name="backend-d", model="model-d",
    )
    out["diagnostic"] = diagnostic.to_dict()
    out["diagnostic_remaining"] = diagnostic.remaining()
    out["diagnostic_budget_cost_usd"] = diagnostic.budget_cost_usd
    return out
