# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Pre-send upper bound of a recovered server-error attempt.

The OpenAI-compatible adapter discards an attempt that got a retriable 5xx
status reply (500, 502, 503, 504 or 529) or a 408 request-timeout reply with
no usage and sends the same request again. The discarded attempt may have
been billed, so the served result is incomplete accounting. Such an attempt has a grounded upper bound:
its input is bounded by the serialized request plus a stated template
allowance, and its output by the ``max_tokens`` value that was sent. This
module computes that bound before the send and checks a recorded bound
against the route's price row. It never grants exact accounting: the
completeness flags of the call stay false and the bound travels as a typed
``UsageCostBounds`` segment under :data:`SERVER_ERROR_BOUND_POLICY`, admitted
only by exact match.

The same bound covers one attempt that ended on the SDK's own send failure
with no HTTP status (its connection error, or the time-out error derived from
it), when its retry is served. The client is built with no retries of its own
and the request does not stream, so such an attempt is one request that
generated at most once, within the same input bound and the sent output
limit, whether it failed before it was sent, while it was written or while
the reply was read. It is marked by its own trace event,
``transport_loss_bound:<input bound>:<output limit>``, never by a status, so
:data:`SERVER_ERROR_BOUND_STATUSES` is unchanged; and it is admitted only as
the one lost attempt of its call: the replay refuses it beside any other
bound event or any retry other than a 429 wait. The input is priced at the
uncached input rate, the adapter's own price basis for every served reply.
The policy's name says 5xx; it covers 408 replies and these lost attempts
too.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
import re
from typing import Any

from assay import UsageCostBounds

from .cost_bounds import EXACT_COST_BOUND_POLICY, SERVER_ERROR_BOUND_POLICY
from .pricing import ModelPricing, pricing_for_model


# Retriable status replies whose discarded attempt may be bounded: the five
# server errors and 408. A 408 request-timeout reply is a reply to a sent,
# stateless request, as a 504 gateway time-out is, so the same pre-send
# bound holds for it. Left out: 429, a refusal before service that the
# adapter waits on instead; 409, a conflict that says nothing of how much of
# the request was served; and status-less connection and timeout errors,
# which carry no reply from the route to read a status from. The SDK's own
# send failure among those is bounded through its own event below, never
# through this set.
SERVER_ERROR_BOUND_STATUSES = frozenset({408, 500, 502, 503, 504, 529})
# Stated allowance for chat-template and tool-preamble tokens a server adds
# that are not bytes of the request body.
SERVER_ERROR_TEMPLATE_ALLOWANCE_TOKENS = 8192
SERVER_ERROR_BOUND_EVENT_PREFIX = "server_error_bound:"
_EVENT_NAME = re.compile(
    r"server_error_bound:(408|500|502|503|504|529):([1-9][0-9]{0,11}):([1-9][0-9]{0,11})"
)
# An attempt lost on the SDK's own send failure, with no status.
TRANSPORT_LOSS_BOUND_EVENT_PREFIX = "transport_loss_bound:"
_TRANSPORT_EVENT_NAME = re.compile(
    r"transport_loss_bound:([1-9][0-9]{0,11}):([1-9][0-9]{0,11})"
)
# The name of the ``retry`` event of a 429 wait, which the adapter records
# for a refusal before service; such a wait is not a lost attempt. Kept here
# as well as in the adapter so this module imports nothing of it.
_RATE_LIMIT_RETRY_NAME = "http_429"
_BACKEND_NAME = "openai_compat"


@dataclass(frozen=True)
class PendingServerErrorBound:
    """The bound of one request, computed just before it is sent."""

    request_sequence: int
    input_bound_tokens: int
    output_limit_tokens: int
    upper_bound_usd: float


def request_input_bound_tokens(request_kwargs: Mapping[str, Any]) -> int | None:
    """Stated over-count of the input tokens of one request.

    Each text token of a byte-level tokenizer covers at least one UTF-8 byte
    of the rendered prompt; the JSON body adds keys, quotes and escapes the
    rendered prompt does not have; the allowance covers server-side template
    text. ``None`` when the body cannot be serialized exactly.
    """

    try:
        body = json.dumps(
            {key: value for key, value in request_kwargs.items() if key != "timeout"},
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    except (TypeError, ValueError):
        return None
    return len(body.encode("utf-8")) + SERVER_ERROR_TEMPLATE_ALLOWANCE_TOKENS


def request_upper_bound_usd(
    pricing: ModelPricing,
    *,
    input_bound_tokens: int,
    output_limit_tokens: int,
) -> float:
    """Worst case of one request on a price row, at the uncached input rate."""

    for value in (input_bound_tokens, output_limit_tokens):
        if type(value) is not int or value < 1:
            raise ValueError("a server-error bound needs positive integer token bounds")
    rate_sets = [(pricing.input_per_mtok, pricing.output_per_mtok)]
    if pricing.long_context_threshold_tokens is not None:
        rate_sets.append((
            pricing.long_context_input_per_mtok,
            pricing.long_context_output_per_mtok,
        ))
    totals = []
    for input_rate, output_rate in rate_sets:
        if input_rate is None or output_rate is None:
            raise ValueError("a server-error bound needs every input and output rate")
        if not (math.isfinite(input_rate) and math.isfinite(output_rate)):
            raise ValueError("a server-error bound needs finite rates")
        totals.append(
            input_bound_tokens * input_rate / 1_000_000
            + output_limit_tokens * output_rate / 1_000_000
        )
    upper = max(totals)
    if not math.isfinite(upper) or upper < 0:
        raise ValueError("a server-error bound must be finite and non-negative")
    return upper


def pending_bound(
    model: str,
    request_kwargs: Mapping[str, Any],
    max_tokens: Any,
    *,
    request_sequence: int,
) -> PendingServerErrorBound | None:
    """Bound one request before it is sent, or ``None`` when it has none.

    A request without a bound is never bounded later: a server error on it
    stays incomplete accounting.
    """

    if type(max_tokens) is not int or max_tokens < 1:
        return None
    input_bound = request_input_bound_tokens(request_kwargs)
    if input_bound is None:
        return None
    try:
        upper = request_upper_bound_usd(
            pricing_for_model(model),
            input_bound_tokens=input_bound,
            output_limit_tokens=max_tokens,
        )
    except Exception:  # noqa: BLE001 - no price row or no rate: no bound
        return None
    return PendingServerErrorBound(
        request_sequence=request_sequence,
        input_bound_tokens=input_bound,
        output_limit_tokens=max_tokens,
        upper_bound_usd=upper,
    )


def server_error_event_name(status: int, bound: PendingServerErrorBound) -> str:
    return (
        f"{SERVER_ERROR_BOUND_EVENT_PREFIX}{status}:"
        f"{bound.input_bound_tokens}:{bound.output_limit_tokens}"
    )


def transport_loss_event_name(bound: PendingServerErrorBound) -> str:
    return (
        f"{TRANSPORT_LOSS_BOUND_EVENT_PREFIX}"
        f"{bound.input_bound_tokens}:{bound.output_limit_tokens}"
    )


def _is_server_error_segment(segment: Any) -> bool:
    return getattr(segment, "policy", None) == SERVER_ERROR_BOUND_POLICY


def server_error_bounds_shape_valid(usage: Any, bounds: Any) -> bool:
    """The typed shape of a recovered server-error bound, nothing more."""

    if type(bounds) is not UsageCostBounds or bounds.coverage_complete is not True:
        return False
    if not bounds.covers(usage):
        return False
    saw_server_error = False
    for segment in bounds.segments:
        if segment.policy == SERVER_ERROR_BOUND_POLICY:
            saw_server_error = True
            if (
                segment.input_tokens != 0
                or segment.output_tokens != 0
                or segment.cache_creation_tokens != 0
                or type(segment.cache_read_tokens) is not int
                or segment.cache_read_tokens != 0
                or segment.lower_bound_usd != 0.0
                or not math.isfinite(segment.upper_bound_usd)
                or segment.upper_bound_usd < 0
            ):
                return False
        elif segment.policy == EXACT_COST_BOUND_POLICY:
            if (
                type(segment.cache_read_tokens) is not int
                or segment.lower_bound_usd != segment.upper_bound_usd
            ):
                return False
        else:
            return False
    return saw_server_error


def server_error_bounds_replay(trace: Any, bounds: UsageCostBounds) -> bool:
    """Replay each new-policy segment against its trace event and price row.

    A status-less lost attempt replays only as the one lost attempt of its
    call: its trace holds exactly one bound event and exactly one ``retry``
    event that is not a 429 wait.
    """

    try:
        if getattr(trace, "backend", None) != _BACKEND_NAME:
            return False
        events = tuple(trace.events)
        pricing = pricing_for_model(trace.requested_model)
        bases = []
        transport_losses = 0
        for index, event in enumerate(events):
            name = getattr(event, "name", None)
            if isinstance(name, str) and name.startswith(TRANSPORT_LOSS_BOUND_EVENT_PREFIX):
                transport = _TRANSPORT_EVENT_NAME.fullmatch(name)
                if event.kind != "usage" or transport is None:
                    return False
                if index + 1 >= len(events) or events[index + 1].kind != "retry":
                    return False
                bases.append((int(transport.group(1)), int(transport.group(2))))
                transport_losses += 1
                continue
            if not (isinstance(name, str) and name.startswith(SERVER_ERROR_BOUND_EVENT_PREFIX)):
                continue
            match = _EVENT_NAME.fullmatch(name)
            if event.kind != "usage" or match is None:
                return False
            if index + 1 >= len(events) or events[index + 1].kind != "retry":
                return False
            bases.append((int(match.group(2)), int(match.group(3))))
        if transport_losses and (
            len(bases) != 1
            or sum(
                1 for event in events
                if event.kind == "retry"
                and getattr(event, "name", None) != _RATE_LIMIT_RETRY_NAME
            ) != 1
        ):
            return False
        segments = [s for s in bounds.segments if _is_server_error_segment(s)]
        if not segments or len(segments) != len(bases):
            return False
        for segment, (input_bound, output_limit) in zip(segments, bases, strict=True):
            expected = request_upper_bound_usd(
                pricing,
                input_bound_tokens=input_bound,
                output_limit_tokens=output_limit,
            )
            if not math.isclose(
                segment.upper_bound_usd, expected, rel_tol=1e-12, abs_tol=1e-12,
            ):
                return False
    except Exception:  # noqa: BLE001 - anything that does not replay fails closed
        return False
    return True


def server_error_bound_call_covered(value: Any, *, require_replay: bool = True) -> bool:
    """Whether one call's incompleteness is exactly a recovered server error.

    With ``require_replay`` (the default) the value must carry its execution
    trace, and every new-policy segment must replay against it. A record
    without a trace (a Verdict or Implementation) is admitted only when the
    caller passes ``require_replay=False`` because a budget ledger already
    replayed the call.
    """

    usage = getattr(value, "usage", value)
    bounds = getattr(value, "cost_bounds", None) or getattr(usage, "cost_bounds", None)
    completeness = getattr(value, "completeness", None)
    if completeness is None:
        completeness = getattr(value, "execution_completeness", None)
    if not server_error_bounds_shape_valid(usage, bounds):
        return False
    if (
        getattr(completeness, "terminal_complete", False) is not True
        or getattr(completeness, "trace_complete", False) is not True
    ):
        return False
    if (
        getattr(completeness, "token_usage_complete", False) is True
        and getattr(completeness, "cost_complete", False) is True
    ):
        return False
    trace = getattr(value, "execution_trace", None)
    if trace is None:
        return not require_replay
    return server_error_bounds_replay(trace, bounds)


def server_error_bound_debit(value: Any, *, require_replay: bool = True) -> float | None:
    """The worst-case debit of a covered call, else ``None``."""

    if not server_error_bound_call_covered(value, require_replay=require_replay):
        return None
    usage = getattr(value, "usage", value)
    bounds = getattr(value, "cost_bounds", None) or getattr(usage, "cost_bounds", None)
    return float(bounds.upper_bound_usd)


def server_error_segments(bounds: Any) -> tuple[Any, ...]:
    if type(bounds) is not UsageCostBounds:
        return ()
    return tuple(s for s in bounds.segments if _is_server_error_segment(s))


__all__ = [
    "PendingServerErrorBound",
    "SERVER_ERROR_BOUND_EVENT_PREFIX",
    "SERVER_ERROR_BOUND_STATUSES",
    "SERVER_ERROR_TEMPLATE_ALLOWANCE_TOKENS",
    "TRANSPORT_LOSS_BOUND_EVENT_PREFIX",
    "pending_bound",
    "request_input_bound_tokens",
    "request_upper_bound_usd",
    "server_error_bound_call_covered",
    "server_error_bound_debit",
    "server_error_bounds_replay",
    "server_error_bounds_shape_valid",
    "server_error_event_name",
    "server_error_segments",
    "transport_loss_event_name",
]
