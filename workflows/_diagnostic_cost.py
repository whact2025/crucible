# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Typed bounds on accounting debt, never exact-cost admission.

Accounting debt remains on every source record. Two typed bound policies may
cover it, each admitted only by exact match: the diagnostic policy, which
authorizes only bounded diagnostic computation under its explicit opt-in; and
the recovered server-error policy, which books an attempt the OpenAI-compatible
adapter discarded after a retriable 5xx status reply with no usage at its
pre-send upper bound, so that the run can go on with that worst case debited.
The second policy was added because such a reply to a stateless request whose
output limit was sent has a grounded upper bound, which other unknown attempts
do not. Neither replaces a promotion check; a cell carrying either is not
rankable.
"""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any

from assay import Usage, UsageCostBounds

from crucible.backends.call_wall_bound import (
    call_wall_bound_call_covered,
    call_wall_bound_debit,
    call_wall_bounds_shape_valid,
    call_wall_segments,
)
from crucible.backends.cost_bounds import (
    CALL_WALL_BOUND_POLICY,
    DIAGNOSTIC_COST_POLICY,
    SERVER_ERROR_BOUND_POLICY,
    diagnostic_accounting_covered,
    valid_diagnostic_cost_bounds,
)
from crucible.backends.server_error_bound import (
    server_error_bound_call_covered,
    server_error_bounds_shape_valid,
    server_error_segments,
)


def validate_diagnostic_cost_policy(
    policy: str | None,
    *,
    limit_mode: str | None,
    budget_usd: float | None,
) -> None:
    if policy is None:
        return
    if policy != DIAGNOSTIC_COST_POLICY:
        raise ValueError("unknown diagnostic cost policy")
    if limit_mode != "diagnostic":
        raise ValueError("diagnostic cost policy requires diagnostic backend limits")
    if (
        type(budget_usd) not in (int, float)
        or not math.isfinite(budget_usd)
        or budget_usd <= 0
    ):
        raise ValueError("diagnostic cost policy requires a finite positive USD budget")


def diagnostic_call_covered(value: Any, *, policy: str | None) -> bool:
    """A typed returned call may continue only under the exact opt-in."""

    return policy == DIAGNOSTIC_COST_POLICY and diagnostic_accounting_covered(value)


def accounting_blocks_paid_work(costs: Any) -> bool:
    """Keep raw debt visible while distinguishing covered diagnostic debt."""

    summary = costs.to_dict()
    incomplete = bool(summary.get("accounting_debt") or summary.get("unloaded_refs"))
    policy = getattr(costs, "diagnostic_cost_policy", None)
    # Every gap an admitted request bound (a recovered server error, or an
    # implementer's call-wall bound); exactly the server-error coverage while
    # no call-wall bound was admitted.
    return incomplete and not (
        (policy == DIAGNOSTIC_COST_POLICY and costs.diagnostic_budget_covered)
        or (
            policy is None
            and getattr(
                costs,
                "request_bound_budget_covered",
                getattr(costs, "server_error_budget_covered", False),
            ) is True
        )
    )


def diagnostic_budget_debit(value: Any, *, policy: str | None) -> float:
    """Return a spending debit, never a replacement for observed exact cost."""

    usage = getattr(value, "usage", value)
    bounds = getattr(value, "cost_bounds", getattr(usage, "cost_bounds", None))
    if policy == DIAGNOSTIC_COST_POLICY and valid_diagnostic_cost_bounds(usage, bounds):
        return float(bounds.upper_bound_usd)
    return usage.cost_usd


def diagnostic_summary_bounds(
    summary: Mapping[str, Any], *, policy: str | None,
) -> UsageCostBounds | None:
    """Recompute a closed child's bound ledger; report labels grant nothing.

    The caller still owns child identity, terminal, cleanup and writer proofs.
    This narrow successor requires a bound on every logical call and deliberately
    does not recover missing call records from aggregate totals.
    """

    if policy != DIAGNOSTIC_COST_POLICY or summary.get("diagnostic_cost_policy") != policy:
        return None
    if summary.get("diagnostic_budget_covered") is not True:
        return None
    if type(summary.get("unloaded_refs")) is not int or summary["unloaded_refs"] != 0:
        return None
    calls = summary.get("cost_bounds_by_call")
    roles = summary.get("by_role")
    if type(calls) is not list or not calls or type(roles) is not dict:
        return None
    expected_calls = 0
    for slot in roles.values():
        if type(slot) is not dict or type(slot.get("calls")) is not int or slot["calls"] < 0:
            return None
        expected_calls += slot["calls"]
    if len(calls) != expected_calls:
        return None
    segments = []
    for call in calls:
        if type(call) is not dict or call.get("coverage_complete") is not True:
            return None
        try:
            bounds = UsageCostBounds.from_record(call.get("cost_bounds"))
        except (TypeError, ValueError, AttributeError):
            return None
        usage = Usage(
            input_tokens=sum(segment.input_tokens for segment in bounds.segments),
            output_tokens=sum(segment.output_tokens for segment in bounds.segments),
            cache_creation_tokens=sum(segment.cache_creation_tokens for segment in bounds.segments),
            cache_read_tokens=sum(segment.cache_read_tokens or 0 for segment in bounds.segments),
            cost_usd=bounds.lower_bound_usd,
            cost_bounds=bounds,
        )
        debit = call.get("budget_debit_usd")
        if (
            not valid_diagnostic_cost_bounds(usage, bounds)
            or type(debit) not in (int, float)
            or not math.isfinite(debit)
            or not math.isclose(debit, bounds.upper_bound_usd, rel_tol=1e-12, abs_tol=1e-12)
        ):
            return None
        segments.extend(bounds.segments)
    aggregate = UsageCostBounds(segments=tuple(segments), coverage_complete=True)
    usage = Usage(
        input_tokens=summary.get("total_input_tokens"),
        output_tokens=summary.get("total_output_tokens"),
        cache_creation_tokens=summary.get("total_cache_creation_tokens", 0),
        cache_read_tokens=summary.get("total_cache_read_tokens", 0),
        cost_usd=summary.get("total_usd"),
        cost_bounds=aggregate,
    )
    return aggregate if valid_diagnostic_cost_bounds(usage, aggregate) else None


def call_accounting_covered(
    value: Any, *, policy: str | None, require_replay: bool = True,
) -> bool:
    """Diagnostic coverage under its opt-in, or an exact recovered server error.

    A recovered server-error bound is never admitted on a diagnostic run.
    """

    return diagnostic_call_covered(value, policy=policy) or (
        policy is None
        and server_error_bound_call_covered(value, require_replay=require_replay)
    )


def accounting_budget_debit(
    value: Any, *, policy: str | None, require_replay: bool = True,
) -> float:
    """The worst case of a covered recovered server error, else as before."""

    if policy is None and server_error_bound_call_covered(
        value, require_replay=require_replay,
    ):
        usage = getattr(value, "usage", value)
        bounds = getattr(value, "cost_bounds", None) or getattr(usage, "cost_bounds", None)
        return float(bounds.upper_bound_usd)
    return diagnostic_budget_debit(value, policy=policy)


_SERVER_ERROR_CALL_KEYS = frozenset({"call_index", "role", "backend", "model", "cost_bounds"})


def server_error_summary_covered(
    summary: Mapping[str, Any],
) -> UsageCostBounds | None:
    """Recompute that every incomplete call of a summary is a recovered server error.

    Report labels grant nothing: each incomplete call of
    ``pricing_evidence_by_call`` must have exactly one entry in
    ``server_error_bounds_by_call`` with the same role, backend and model,
    whose exact segments equal that call's pricing segments and whose bound
    covers that call's usage. Returns the concatenated bounds, or ``None``.
    """

    if not isinstance(summary, Mapping) or summary.get("diagnostic_cost_policy") is not None:
        return None
    if type(summary.get("unloaded_refs")) is not int or summary["unloaded_refs"] != 0:
        return None
    # Necessary, not sufficient: the producer's own verdict that no debt
    # without a bound (a raise, a noted gap) was recorded beside the bounds.
    block = summary.get("server_error_cost_bound")
    if type(block) is not dict or block.get("covered") is not True:
        return None
    entries = summary.get("server_error_bounds_by_call")
    calls = summary.get("pricing_evidence_by_call")
    if type(entries) is not list or not entries or type(calls) is not list:
        return None
    incomplete: set[int] = set()
    for index, call in enumerate(calls):
        evidence = call.get("pricing_evidence") if type(call) is dict else None
        if type(evidence) is not dict or type(evidence.get("complete")) is not bool:
            return None
        if evidence["complete"] is False:
            incomplete.add(index)
    seen: set[int] = set()
    segments = []
    for entry in entries:
        if type(entry) is not dict or set(entry) != _SERVER_ERROR_CALL_KEYS:
            return None
        index = entry["call_index"]
        if type(index) is not int or index in seen or index not in incomplete:
            return None
        seen.add(index)
        call = calls[index]
        if any(entry[key] != call.get(key) for key in ("role", "backend", "model")):
            return None
        try:
            bounds = UsageCostBounds.from_record(entry["cost_bounds"])
            raw_usage = call["usage"]
            usage = Usage(
                input_tokens=raw_usage["input_tokens"],
                output_tokens=raw_usage["output_tokens"],
                cost_usd=raw_usage["cost_usd"],
                cache_creation_tokens=raw_usage["cache_creation_tokens"],
                cache_read_tokens=raw_usage["cache_read_tokens"],
            )
            served = [
                (
                    item["input_tokens"], item["output_tokens"],
                    item["cache_creation_tokens"], item["cache_read_tokens"],
                    item["cost_usd"],
                )
                for item in call["pricing_evidence"]["segments"]
            ]
        except (KeyError, TypeError, ValueError, AttributeError):
            return None
        exact = [
            (
                s.input_tokens, s.output_tokens, s.cache_creation_tokens,
                s.cache_read_tokens, s.lower_bound_usd,
            )
            for s in bounds.segments
            if s.policy != SERVER_ERROR_BOUND_POLICY
        ]
        if exact != served or not server_error_bounds_shape_valid(usage, bounds):
            return None
        segments.extend(bounds.segments)
    if seen != incomplete:
        return None
    return UsageCostBounds(segments=tuple(segments), coverage_complete=True)


def server_error_excess_usd(bounds: UsageCostBounds | None) -> float:
    """Sum of the recovered server-error segments' upper bounds (never the served cost)."""

    return math.fsum(s.upper_bound_usd for s in server_error_segments(bounds))


_CALL_WALL_SUMMARY_KEYS = ("call_wall_cost_bound", "call_wall_bounds_by_call")
_SERVER_ERROR_SUMMARY_KEYS = ("server_error_cost_bound", "server_error_bounds_by_call")


def _ledger_entry_bounds(
    entry: Any,
    calls: list[Any],
    *,
    bound_policy: str,
    shape_valid: Any,
) -> tuple[int, UsageCostBounds] | None:
    """One ledger entry against the call it names, or ``None``.

    The entry has exactly the five keys, names a call by index with the same
    role, backend and model, its exact segments equal that call's pricing
    segments, and its bound passes ``shape_valid`` for that call's usage.
    """

    if type(entry) is not dict or set(entry) != _SERVER_ERROR_CALL_KEYS:
        return None
    index = entry["call_index"]
    if type(index) is not int or not 0 <= index < len(calls):
        return None
    call = calls[index]
    if type(call) is not dict:
        return None
    if any(entry[key] != call.get(key) for key in ("role", "backend", "model")):
        return None
    try:
        bounds = UsageCostBounds.from_record(entry["cost_bounds"])
        raw_usage = call["usage"]
        usage = Usage(
            input_tokens=raw_usage["input_tokens"],
            output_tokens=raw_usage["output_tokens"],
            cost_usd=raw_usage["cost_usd"],
            cache_creation_tokens=raw_usage["cache_creation_tokens"],
            cache_read_tokens=raw_usage["cache_read_tokens"],
        )
        served = [
            (
                item["input_tokens"], item["output_tokens"],
                item["cache_creation_tokens"], item["cache_read_tokens"],
                item["cost_usd"],
            )
            for item in call["pricing_evidence"]["segments"]
        ]
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    exact = [
        (
            s.input_tokens, s.output_tokens, s.cache_creation_tokens,
            s.cache_read_tokens, s.lower_bound_usd,
        )
        for s in bounds.segments
        if s.policy != bound_policy
    ]
    if exact != served or not shape_valid(usage, bounds):
        return None
    return index, bounds


def request_bound_summary_covered(
    summary: Mapping[str, Any],
) -> UsageCostBounds | None:
    """Recompute that every incomplete call of a summary is a request bound.

    A summary with no call-wall key is read exactly as
    ``server_error_summary_covered`` reads it. Otherwise each incomplete call
    of ``pricing_evidence_by_call`` must have exactly one entry in either
    ``server_error_bounds_by_call`` or ``call_wall_bounds_by_call`` (never
    both), each block present must say ``covered``, and a call-wall entry
    must be an implementer call. Report labels grant nothing. Returns the
    concatenated bounds (server-error entries first), or ``None``.
    """

    if not isinstance(summary, Mapping):
        return None
    if not any(key in summary for key in _CALL_WALL_SUMMARY_KEYS):
        return server_error_summary_covered(summary)
    if summary.get("diagnostic_cost_policy") is not None:
        return None
    if type(summary.get("unloaded_refs")) is not int or summary["unloaded_refs"] != 0:
        return None
    wall_block = summary.get("call_wall_cost_bound")
    if (
        type(wall_block) is not dict
        or wall_block.get("covered") is not True
        or wall_block.get("policy") != CALL_WALL_BOUND_POLICY
    ):
        return None
    wall_entries = summary.get("call_wall_bounds_by_call")
    if type(wall_entries) is not list or not wall_entries:
        return None
    server_entries: list[Any] = []
    if any(key in summary for key in _SERVER_ERROR_SUMMARY_KEYS):
        server_block = summary.get("server_error_cost_bound")
        server_entries = summary.get("server_error_bounds_by_call")  # type: ignore[assignment]
        if (
            type(server_block) is not dict
            or server_block.get("covered") is not True
            or type(server_entries) is not list
            or not server_entries
        ):
            return None
    calls = summary.get("pricing_evidence_by_call")
    if type(calls) is not list:
        return None
    incomplete: set[int] = set()
    for index, call in enumerate(calls):
        evidence = call.get("pricing_evidence") if type(call) is dict else None
        if type(evidence) is not dict or type(evidence.get("complete")) is not bool:
            return None
        if evidence["complete"] is False:
            incomplete.add(index)
    seen: set[int] = set()
    server_segments: list[Any] = []
    wall_segments: list[Any] = []
    for entries, bound_policy, shape_valid, out in (
        (
            server_entries, SERVER_ERROR_BOUND_POLICY,
            server_error_bounds_shape_valid, server_segments,
        ),
        (
            wall_entries, CALL_WALL_BOUND_POLICY,
            call_wall_bounds_shape_valid, wall_segments,
        ),
    ):
        for entry in entries:
            checked = _ledger_entry_bounds(
                entry, calls, bound_policy=bound_policy, shape_valid=shape_valid,
            )
            if checked is None:
                return None
            index, bounds = checked
            if index in seen or index not in incomplete:
                return None
            if bound_policy == CALL_WALL_BOUND_POLICY and entry["role"] != "implementer":
                return None
            seen.add(index)
            out.extend(bounds.segments)
    if seen != incomplete:
        return None
    return UsageCostBounds(
        segments=tuple(server_segments + wall_segments), coverage_complete=True,
    )


def call_wall_excess_usd(bounds: UsageCostBounds | None) -> float:
    """Sum of the call-wall segments' upper bounds (never the served cost)."""

    return math.fsum(s.upper_bound_usd for s in call_wall_segments(bounds))


def request_bound_excess_usd(bounds: UsageCostBounds | None) -> float:
    """Sum of the server-error and call-wall segments' upper bounds."""

    return math.fsum(
        s.upper_bound_usd
        for s in (*server_error_segments(bounds), *call_wall_segments(bounds))
    )


def costs_call_covered(value: Any, costs: Any, *, require_replay: bool = True) -> bool:
    """Coverage of one call under the run's own accumulator.

    The recovered server-error policy is admitted only when the run's
    accumulator admits it, which a run does only when it owns a budget ledger
    that replays every returned call against the price row. A record without a
    trace (``require_replay=False``) is admitted only under that condition.
    """

    policy = getattr(costs, "diagnostic_cost_policy", None)
    return diagnostic_call_covered(value, policy=policy) or (
        policy is None
        and getattr(costs, "server_error_admission", False) is True
        and server_error_bound_call_covered(value, require_replay=require_replay)
    ) or (
        # A call-wall bound, only under an accumulator that admits it (the
        # cascade's, whose ledger replays it); planning's never does.
        policy is None
        and getattr(costs, "call_wall_admitted", False) is True
        and call_wall_bound_call_covered(value, require_replay=require_replay)
    )


def call_wall_debit(value: Any, *, require_replay: bool = True) -> float | None:
    """The worst case of a covered call-wall bound (served plus the bound), else ``None``."""

    return call_wall_bound_debit(value, require_replay=require_replay)
