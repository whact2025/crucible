# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Pre-send upper bound of a request the call's own wall left unanswered.

The OpenAI-compatible adapter hands what is left of a call's cumulative wall
to each provider request as its timeout. When the wall runs out while a
request of the tool loop is in flight, the client gives up on it and the call
ends as a transport timeout. The request may have been billed, so the call is
incomplete accounting. Such a request has a grounded upper bound: its input is
bounded by the serialized request plus the same template allowance as a
recovered server error (``backends/server_error_bound.py``), and its output
by the ``max_tokens`` value that was sent. Unlike that policy, every input
token is priced here at the highest input-side rate of the row (uncached,
cache write or cache read), so however a provider splits the input between
those three, the bound is not exceeded.

This module computes that bound before the send and replays a recorded bound
against the call's trace and the route's price row by exact match. It is a
record only: the bound never grants exact accounting, the completeness flags
of the call stay false, and no budget, ledger, workflow or plan competition
admits :data:`CALL_WALL_BOUND_POLICY`; such a call stays incomplete accounting
everywhere, and its bound is neither complete nor admitted in the plan
competition.

Every refusal is named by one word of :data:`CALL_WALL_REFUSALS`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

from assay import UsageCostBounds

from .cost_bounds import CALL_WALL_BOUND_POLICY, EXACT_COST_BOUND_POLICY
from .pricing import ModelPricing, pricing_for_model
from .server_error_bound import (
    SERVER_ERROR_BOUND_EVENT_PREFIX,
    PendingServerErrorBound,
)


CALL_WALL_BOUND_EVENT_PREFIX = "call_wall_bound:"
_EVENT_NAME = re.compile(r"call_wall_bound:([1-9][0-9]{0,11}):([1-9][0-9]{0,11})")
_BACKEND_NAME = "openai_compat"

# Why a bound is not recorded at the wall (the adapter's booking step).
BOOKING_REFUSALS = frozenset({
    # The call is not one ``invoke()`` settles (the direct tool loop).
    "not_invoke_settled",
    # The stop is not the wall reached with a request in flight.
    "not_in_flight",
    # The call's stop is not the wall when its result is built.
    "not_at_wall",
    # The exception at the wall is not the client giving up on its timeout
    # (a reply or an error arrived after the wall).
    "not_a_client_timeout",
    # No reply of the call was served before the wall.
    "no_served_reply",
    # Something else of the call is unknown (the rule a spent 429 allowance
    # is booked on).
    "unknown_in_call",
    # No pre-send bound of the request in flight.
    "no_pending_bound",
    # The pre-send records do not belong to the same, last request.
    "pending_mismatch",
    # The call's trace already holds a ``retry`` event.
    "retry_in_trace",
    # The call's trace already holds a server-error bound.
    "server_error_bound_in_trace",
})

# Why a recorded bound does not hold (shape, call and replay checks).
BOUND_REFUSALS = frozenset({
    "not_typed_bounds",
    "coverage_incomplete",
    "usage_not_covered",
    "wall_segment_count",
    "wall_segment_not_last",
    "wall_segment_form",
    "exact_segment_form",
    "foreign_segment",
    "no_exact_segment",
    "terminal_incomplete",
    "trace_incomplete",
    "reads_complete",
    "no_trace",
    "foreign_backend",
    "no_price_row",
    "bound_event_count",
    "bound_event_form",
    "stop_not_after_bound",
    "bound_not_last",
    "no_request_before_bound",
    "request_answered",
    "retry_in_trace",
    "server_error_bound_in_trace",
    "served_usage_incomplete",
    "served_count_mismatch",
    "upper_bound_mismatch",
    "replay_error",
})

CALL_WALL_REFUSALS = BOOKING_REFUSALS | BOUND_REFUSALS


@dataclass(frozen=True)
class PendingCallWallBound:
    """The call-wall bound of one request, computed just before it is sent."""

    request_sequence: int
    input_bound_tokens: int
    output_limit_tokens: int
    upper_bound_usd: float


def _input_side_rate(*rates: float | None) -> float:
    """The highest of a rate set's input, cache-write and cache-read rates.

    The input rate must be there; a missing cache rate is billed at the
    input rate (``ModelPricing.compute_cost``), so it adds nothing.
    """

    if rates[0] is None:
        raise ValueError("a call-wall bound needs the input rate of every rate set")
    present = [rate for rate in rates if rate is not None]
    if not all(math.isfinite(rate) for rate in present):
        raise ValueError("a call-wall bound needs finite rates")
    return max(present)


def call_wall_request_upper_bound_usd(
    pricing: ModelPricing,
    *,
    input_bound_tokens: int,
    output_limit_tokens: int,
) -> float:
    """Worst case of one request on a price row, at the highest input-side rate."""

    for value in (input_bound_tokens, output_limit_tokens):
        if type(value) is not int or value < 1:
            raise ValueError("a call-wall bound needs positive integer token bounds")
    rate_sets = [(
        _input_side_rate(
            pricing.input_per_mtok,
            pricing.cache_write_per_mtok,
            pricing.cache_read_per_mtok,
        ),
        pricing.output_per_mtok,
    )]
    if pricing.long_context_threshold_tokens is not None:
        rate_sets.append((
            _input_side_rate(
                pricing.long_context_input_per_mtok,
                pricing.long_context_cache_write_per_mtok,
                pricing.long_context_cache_read_per_mtok,
            ),
            pricing.long_context_output_per_mtok,
        ))
    totals = []
    for input_rate, output_rate in rate_sets:
        if output_rate is None or not math.isfinite(output_rate):
            raise ValueError("a call-wall bound needs a finite output rate of every rate set")
        totals.append(
            input_bound_tokens * input_rate / 1_000_000
            + output_limit_tokens * output_rate / 1_000_000
        )
    upper = max(totals)
    if not math.isfinite(upper) or upper < 0:
        raise ValueError("a call-wall bound must be finite and non-negative")
    return upper


def pending_call_wall_bound(
    model: str,
    server_pending: PendingServerErrorBound | None,
) -> PendingCallWallBound | None:
    """The call-wall bound of the request whose server-error bound was armed.

    It takes the same request sequence and token bounds, computed from the
    same serialized body before the send. ``None`` where that request has no
    bound (no output limit, a body that cannot be serialized, no price row or
    rate) or this bound cannot be computed.
    """

    if server_pending is None:
        return None
    try:
        upper = call_wall_request_upper_bound_usd(
            pricing_for_model(model),
            input_bound_tokens=server_pending.input_bound_tokens,
            output_limit_tokens=server_pending.output_limit_tokens,
        )
    except Exception:  # noqa: BLE001 - no price row or no rate: no bound
        return None
    return PendingCallWallBound(
        request_sequence=server_pending.request_sequence,
        input_bound_tokens=server_pending.input_bound_tokens,
        output_limit_tokens=server_pending.output_limit_tokens,
        upper_bound_usd=upper,
    )


def call_wall_event_name(bound: PendingCallWallBound) -> str:
    return (
        f"{CALL_WALL_BOUND_EVENT_PREFIX}"
        f"{bound.input_bound_tokens}:{bound.output_limit_tokens}"
    )


def _is_call_wall_segment(segment: Any) -> bool:
    return getattr(segment, "policy", None) == CALL_WALL_BOUND_POLICY


def call_wall_segments(bounds: Any) -> tuple[Any, ...]:
    if type(bounds) is not UsageCostBounds:
        return ()
    return tuple(s for s in bounds.segments if _is_call_wall_segment(s))


def call_wall_bounds_shape_refusal(usage: Any, bounds: Any) -> str | None:
    """Why ``bounds`` is not the typed shape of a call-wall bound, or ``None``.

    The served replies as exact segments, in order, then one call-wall
    segment, last, with no tokens and a zero lower bound.
    """

    if type(bounds) is not UsageCostBounds:
        return "not_typed_bounds"
    if bounds.coverage_complete is not True:
        return "coverage_incomplete"
    if not bounds.covers(usage):
        return "usage_not_covered"
    segments = bounds.segments
    walls = [index for index, s in enumerate(segments) if _is_call_wall_segment(s)]
    if len(walls) != 1:
        return "wall_segment_count"
    if walls[0] != len(segments) - 1:
        return "wall_segment_not_last"
    wall = segments[-1]
    if (
        wall.input_tokens != 0
        or wall.output_tokens != 0
        or wall.cache_creation_tokens != 0
        or type(wall.cache_read_tokens) is not int
        or wall.cache_read_tokens != 0
        or wall.lower_bound_usd != 0.0
        or not math.isfinite(wall.upper_bound_usd)
        or wall.upper_bound_usd < 0
    ):
        return "wall_segment_form"
    exact = segments[:-1]
    for segment in exact:
        if segment.policy != EXACT_COST_BOUND_POLICY:
            return "foreign_segment"
        if (
            type(segment.cache_read_tokens) is not int
            or segment.lower_bound_usd != segment.upper_bound_usd
        ):
            return "exact_segment_form"
    if not exact:
        # A call that ends on its first request has no served reply; it is
        # never recorded at a bound.
        return "no_exact_segment"
    return None


def call_wall_bounds_shape_valid(usage: Any, bounds: Any) -> bool:
    return call_wall_bounds_shape_refusal(usage, bounds) is None


def call_wall_bounds_replay_refusal(trace: Any, bounds: Any) -> str | None:
    """Why ``bounds`` does not replay against ``trace``, or ``None``.

    The trace must end ``request``, any non-usage events, ``usage
    call_wall_bound:<input>:<output>``, ``limit deadline``, ``terminal
    timeout``; hold no ``retry`` event and no server-error bound; and every
    other usage event is a served reply with complete usage, one per exact
    segment. The wall segment's upper bound is recomputed from the event's
    token bounds and the route's price row.
    """

    try:
        if getattr(trace, "backend", None) != _BACKEND_NAME:
            return "foreign_backend"
        try:
            pricing = pricing_for_model(trace.requested_model)
        except Exception:  # noqa: BLE001 - no price row: no replay
            return "no_price_row"
        events = tuple(trace.events)
        marked = [
            index
            for index, event in enumerate(events)
            if isinstance(getattr(event, "name", None), str)
            and event.name.startswith(CALL_WALL_BOUND_EVENT_PREFIX)
        ]
        if len(marked) != 1:
            return "bound_event_count"
        (index,) = marked
        bound_event = events[index]
        match = _EVENT_NAME.fullmatch(bound_event.name)
        if bound_event.kind != "usage" or match is None:
            return "bound_event_form"
        if (
            index + 2 >= len(events)
            or (events[index + 1].kind, events[index + 1].name) != ("limit", "deadline")
            or (events[index + 2].kind, events[index + 2].name) != ("terminal", "timeout")
        ):
            return "stop_not_after_bound"
        if index + 2 != len(events) - 1:
            return "bound_not_last"
        last_request = next(
            (
                position
                for position in range(index - 1, -1, -1)
                if events[position].kind == "request"
            ),
            None,
        )
        if last_request is None:
            return "no_request_before_bound"
        if any(
            event.kind == "usage" for event in events[last_request + 1:index]
        ):
            return "request_answered"
        if any(event.kind == "retry" for event in events):
            return "retry_in_trace"
        if any(
            isinstance(event.name, str)
            and event.name.startswith(SERVER_ERROR_BOUND_EVENT_PREFIX)
            for event in events
        ):
            return "server_error_bound_in_trace"
        served = [
            event for position, event in enumerate(events)
            if event.kind == "usage" and position != index
        ]
        if any(event.name != "complete" for event in served):
            return "served_usage_incomplete"
        if type(bounds) is not UsageCostBounds:
            return "not_typed_bounds"
        segments = bounds.segments
        walls = [s for s in segments if _is_call_wall_segment(s)]
        if len(walls) != 1:
            return "wall_segment_count"
        if not segments or not _is_call_wall_segment(segments[-1]):
            return "wall_segment_not_last"
        exact = [s for s in segments if s.policy == EXACT_COST_BOUND_POLICY]
        if not served or len(served) != len(exact):
            return "served_count_mismatch"
        expected = call_wall_request_upper_bound_usd(
            pricing,
            input_bound_tokens=int(match.group(1)),
            output_limit_tokens=int(match.group(2)),
        )
        if not math.isclose(
            segments[-1].upper_bound_usd, expected, rel_tol=1e-12, abs_tol=1e-12,
        ):
            return "upper_bound_mismatch"
    except Exception:  # noqa: BLE001 - anything that does not replay fails closed
        return "replay_error"
    return None


def call_wall_bounds_replay(trace: Any, bounds: Any) -> bool:
    return call_wall_bounds_replay_refusal(trace, bounds) is None


def call_wall_bound_refusal(value: Any, *, require_replay: bool = True) -> str | None:
    """Why one call's incompleteness is not exactly a recorded call-wall bound.

    ``None`` when it is. A record without a trace is accepted only when the
    caller passes ``require_replay=False``. It never grants exact accounting:
    a value whose flags both read complete is refused.
    """

    usage = getattr(value, "usage", value)
    bounds = getattr(value, "cost_bounds", None) or getattr(usage, "cost_bounds", None)
    completeness = getattr(value, "completeness", None)
    if completeness is None:
        completeness = getattr(value, "execution_completeness", None)
    refusal = call_wall_bounds_shape_refusal(usage, bounds)
    if refusal is not None:
        return refusal
    if getattr(completeness, "terminal_complete", False) is not True:
        return "terminal_incomplete"
    if getattr(completeness, "trace_complete", False) is not True:
        return "trace_incomplete"
    if (
        getattr(completeness, "token_usage_complete", False) is True
        and getattr(completeness, "cost_complete", False) is True
    ):
        return "reads_complete"
    trace = getattr(value, "execution_trace", None)
    if trace is None:
        return None if not require_replay else "no_trace"
    return call_wall_bounds_replay_refusal(trace, bounds)


def call_wall_bound_call_covered(value: Any, *, require_replay: bool = True) -> bool:
    return call_wall_bound_refusal(value, require_replay=require_replay) is None


def call_wall_bound_debit(value: Any, *, require_replay: bool = True) -> float | None:
    """The worst-case debit of a call that holds, else ``None``."""

    if not call_wall_bound_call_covered(value, require_replay=require_replay):
        return None
    usage = getattr(value, "usage", value)
    bounds = getattr(value, "cost_bounds", None) or getattr(usage, "cost_bounds", None)
    return float(bounds.upper_bound_usd)


__all__ = [
    "BOOKING_REFUSALS",
    "BOUND_REFUSALS",
    "CALL_WALL_BOUND_EVENT_PREFIX",
    "CALL_WALL_REFUSALS",
    "PendingCallWallBound",
    "call_wall_bound_call_covered",
    "call_wall_bound_debit",
    "call_wall_bound_refusal",
    "call_wall_bounds_replay",
    "call_wall_bounds_replay_refusal",
    "call_wall_bounds_shape_refusal",
    "call_wall_bounds_shape_valid",
    "call_wall_event_name",
    "call_wall_request_upper_bound_usd",
    "call_wall_segments",
    "pending_call_wall_bound",
]
