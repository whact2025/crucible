# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The pre-send upper bound of a request the call's own wall left unanswered.

A record only: the bound is computed before the send, replayed by exact match
against the call's trace and price row, never grants exact accounting, and
every refusal is named by one closed word.
"""

from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    ExecutionCompleteness,
    InvocationResult,
    Message,
    Usage,
    UsageCostBoundSegment,
    UsageCostBounds,
    UsagePricingEvidence,
    UsagePricingSegment,
)
import pytest

from crucible.backends import call_wall_bound as cwb
from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import (
    CALL_WALL_BOUND_POLICY,
    DIAGNOSTIC_COST_POLICY,
    EXACT_COST_BOUND_POLICY,
    SERVER_ERROR_BOUND_POLICY,
)
from crucible.backends.pricing import ModelPricing


MODEL = "example-wall-model"
# The cache-write rate is the highest input-side rate of the row.
ROW = ModelPricing(
    input_per_mtok=2.0, output_per_mtok=10.0,
    cache_write_per_mtok=2.5, cache_read_per_mtok=0.2,
)
N, L = 9000, 4096


@pytest.fixture(autouse=True)
def _price_row(monkeypatch):
    def lookup(model):
        if model != MODEL:
            raise ValueError("no price row")
        return ROW

    monkeypatch.setattr(cwb, "pricing_for_model", lookup)


def _cost(i: int, o: int) -> float:
    return i * 2.0 / 1e6 + o * 10.0 / 1e6


def _upper(n: int = N, limit: int = L) -> float:
    return n * 2.5 / 1e6 + limit * 10.0 / 1e6


def wall_result(
    *,
    served: tuple[tuple[int, int], ...] = ((100, 20), (300, 40)),
    n: int = N,
    limit: int = L,
    upper_scale: float = 1.0,
    backend: str = "openai_compat",
) -> InvocationResult:
    """Served tool rounds, then one request left unanswered at the wall."""

    events: list[tuple[str, str | None]] = []
    pricing: list[UsagePricingSegment] = []
    segments: list[UsageCostBoundSegment] = []
    for round_index, (i, o) in enumerate(served, start=1):
        events += [
            ("request", f"tool_round_{round_index}_attempt_1"),
            ("usage", "complete"),
            ("tool_call", "lookup"),
            ("tool_result", "lookup"),
        ]
        c = _cost(i, o)
        pricing.append(UsagePricingSegment(i, o, 0, 0, c))
        segments.append(UsageCostBoundSegment(i, o, 0, 0, c, c, EXACT_COST_BOUND_POLICY))
    events += [
        ("request", f"tool_round_{len(served) + 1}_attempt_1"),
        ("usage", f"call_wall_bound:{n}:{limit}"),
        ("limit", "deadline"),
        ("terminal", "timeout"),
    ]
    segments.append(UsageCostBoundSegment(
        0, 0, 0, 0, 0.0, _upper(n, limit) * upper_scale, CALL_WALL_BOUND_POLICY,
    ))
    total = math.fsum(s.cost_usd for s in pricing)
    return InvocationResult(
        final_message="",
        transcript=(Message(role="tool", content="result-of-lookup"),),
        usage=Usage(
            input_tokens=sum(s.input_tokens for s in pricing),
            output_tokens=sum(s.output_tokens for s in pricing),
            cost_usd=total,
            cost_bounds=UsageCostBounds(tuple(segments), True),
        ),
        stop_reason="timeout",
        completeness=ExecutionCompleteness(
            token_usage_complete=False, cost_complete=False,
            terminal_complete=True, trace_complete=True,
        ),
        pricing_evidence=UsagePricingEvidence(tuple(pricing), complete=False),
        execution_trace=BackendExecutionTrace(
            backend=backend, requested_model=MODEL, served_model=MODEL,
            events=tuple(
                BackendExecutionEvent(sequence=i, kind=k, name=name)
                for i, (k, name) in enumerate(events)
            ),
        ),
    )


def _as_record(result, **changes):
    """The call as a plain record (as an Implementation carries it)."""

    fields = {
        "usage": result.usage,
        "completeness": result.completeness,
        "execution_trace": result.execution_trace,
    }
    return SimpleNamespace(**{**fields, **changes})


def _with_events(result, events):
    """A plain record whose trace holds ``events`` (any order, unchecked)."""

    events = tuple(replace(e, sequence=i) for i, e in enumerate(events))
    trace = SimpleNamespace(
        backend=result.execution_trace.backend,
        requested_model=result.execution_trace.requested_model,
        events=events,
    )
    return _as_record(result, execution_trace=trace)


def _with_segments(result, segments):
    bounds = UsageCostBounds(tuple(segments), True)
    return replace(result, usage=replace(result.usage, cost_bounds=bounds))


# --- the bound ---------------------------------------------------------------


def test_every_input_token_is_priced_at_the_highest_input_side_rate():
    assert cwb.call_wall_request_upper_bound_usd(
        ROW, input_bound_tokens=N, output_limit_tokens=L,
    ) == pytest.approx(_upper())
    # The cache-read rate is the highest: it is the one taken.
    read_high = ModelPricing(
        input_per_mtok=1.0, output_per_mtok=3.0, cache_read_per_mtok=4.0,
    )
    assert cwb.call_wall_request_upper_bound_usd(
        read_high, input_bound_tokens=10, output_limit_tokens=20,
    ) == pytest.approx((10 * 4.0 + 20 * 3.0) / 1e6)
    # Without cache rates it equals the server-error bound of the same request.
    plain = ModelPricing(input_per_mtok=2.0, output_per_mtok=10.0)
    assert cwb.call_wall_request_upper_bound_usd(
        plain, input_bound_tokens=N, output_limit_tokens=L,
    ) == seb.request_upper_bound_usd(plain, input_bound_tokens=N, output_limit_tokens=L)


@pytest.mark.parametrize("split", [(0, 0), (N, 0), (0, N), (3000, 6000)])
def test_no_split_of_the_input_between_cache_counters_bills_above_the_bound(split):
    cache_write, cache_read = split
    for row in (ROW, replace(ROW, cache_write_per_mtok=None), replace(ROW, cache_read_per_mtok=7.0)):
        billed = row.compute_cost(
            input_tokens=N, output_tokens=L,
            cache_creation_tokens=cache_write, cache_read_tokens=cache_read,
        )
        assert billed <= cwb.call_wall_request_upper_bound_usd(
            row, input_bound_tokens=N, output_limit_tokens=L,
        ) + 1e-15


def test_the_long_context_set_is_taken_when_it_is_the_larger():
    row = ModelPricing(
        input_per_mtok=1.0, output_per_mtok=2.0, cache_write_per_mtok=1.5,
        long_context_threshold_tokens=100,
        long_context_input_per_mtok=3.0, long_context_output_per_mtok=1.0,
        long_context_cache_write_per_mtok=5.0,
    )
    assert cwb.call_wall_request_upper_bound_usd(
        row, input_bound_tokens=10, output_limit_tokens=1000,
    ) == pytest.approx(max(10 * 1.5 + 1000 * 2, 10 * 5 + 1000 * 1) / 1e6)
    assert cwb.call_wall_request_upper_bound_usd(
        row, input_bound_tokens=1000, output_limit_tokens=10,
    ) == pytest.approx(max(1000 * 1.5 + 10 * 2, 1000 * 5 + 10 * 1) / 1e6)


def test_a_zero_rate_route_bounds_at_zero():
    zero = ModelPricing(input_per_mtok=0.0, output_per_mtok=0.0)
    assert cwb.call_wall_request_upper_bound_usd(
        zero, input_bound_tokens=N, output_limit_tokens=L,
    ) == 0.0


def _raw_row(**changes):
    fields = {
        "input_per_mtok": 2.0, "output_per_mtok": 10.0,
        "cache_write_per_mtok": 2.5, "cache_read_per_mtok": 0.2,
        "long_context_threshold_tokens": None,
    }
    return SimpleNamespace(**{**fields, **changes})


@pytest.mark.parametrize("row", [
    _raw_row(input_per_mtok=None),
    _raw_row(output_per_mtok=None),
    _raw_row(cache_write_per_mtok=math.inf),
    _raw_row(
        long_context_threshold_tokens=100, long_context_input_per_mtok=None,
        long_context_output_per_mtok=1.0, long_context_cache_write_per_mtok=None,
        long_context_cache_read_per_mtok=None,
    ),
], ids=["no_input", "no_output", "infinite_cache_write", "no_long_input"])
def test_a_missing_or_infinite_rate_raises(row):
    # The row type refuses such rows; the bound refuses them again by itself.
    with pytest.raises(ValueError):
        cwb.call_wall_request_upper_bound_usd(row, input_bound_tokens=N, output_limit_tokens=L)


@pytest.mark.parametrize("tokens", [(0, L), (N, 0), (N, True), (float(N), L)])
def test_token_bounds_must_be_positive_integers(tokens):
    with pytest.raises(ValueError):
        cwb.call_wall_request_upper_bound_usd(
            ROW, input_bound_tokens=tokens[0], output_limit_tokens=tokens[1],
        )


def test_the_pending_bound_takes_the_server_error_records_request_and_tokens():
    server = seb.PendingServerErrorBound(
        request_sequence=7, input_bound_tokens=N, output_limit_tokens=L, upper_bound_usd=0.5,
    )
    pending = cwb.pending_call_wall_bound(MODEL, server)
    assert type(pending) is cwb.PendingCallWallBound
    assert (pending.request_sequence, pending.input_bound_tokens, pending.output_limit_tokens) == (
        7, N, L,
    )
    # Its own formula, not the server-error record's upper bound.
    assert pending.upper_bound_usd == pytest.approx(_upper())
    assert cwb.call_wall_event_name(pending) == f"call_wall_bound:{N}:{L}"


def test_no_pending_bound_without_a_server_error_record_or_a_price_row():
    server = seb.PendingServerErrorBound(
        request_sequence=1, input_bound_tokens=N, output_limit_tokens=L, upper_bound_usd=0.5,
    )
    assert cwb.pending_call_wall_bound(MODEL, None) is None
    assert cwb.pending_call_wall_bound("unpriced-model", server) is None


def test_no_server_error_record_where_the_request_has_no_output_limit_or_body():
    # The call-wall bound is computed from this record only: these requests
    # have none, so they never get a call-wall bound either.
    assert seb.pending_bound(MODEL, {"model": MODEL}, None, request_sequence=0) is None
    assert seb.pending_bound(MODEL, {"model": MODEL, "x": object()}, 10, request_sequence=0) is None


# --- shape, call and replay --------------------------------------------------


def test_the_exact_shape_replays_and_never_grants_exact_accounting():
    result = wall_result()
    assert cwb.call_wall_bound_refusal(result) is None
    assert cwb.call_wall_bound_call_covered(result)
    assert cwb.call_wall_bound_debit(result) == pytest.approx(
        _cost(100, 20) + _cost(300, 40) + _upper()
    )
    assert cwb.call_wall_segments(result.usage.cost_bounds) == (
        result.usage.cost_bounds.segments[-1],
    )
    complete = _as_record(result, completeness=replace(
        result.completeness, token_usage_complete=True, cost_complete=True,
    ))
    assert cwb.call_wall_bound_refusal(complete) == "reads_complete"
    assert cwb.call_wall_bound_debit(complete) is None


def _mutate_trace(result, change):
    events = list(result.execution_trace.events)
    request = len(events) - 4  # the unanswered request
    if change == "two_bound_events":
        events.insert(request + 1, events[request + 1])
    elif change == "bound_event_kind":
        events[request + 1] = replace(events[request + 1], kind="limit")
    elif change == "bound_event_name":
        events[request + 1] = replace(events[request + 1], name=f"call_wall_bound:{N}:0")
    elif change == "no_limit_after_bound":
        del events[request + 2]
    elif change == "terminal_not_timeout":
        events[-1] = replace(events[-1], name="error")
    elif change == "event_after_terminal":
        events.append(replace(events[-1], kind="usage", name="complete"))
    elif change == "usage_between_request_and_bound":
        events.insert(request + 1, replace(events[request], kind="usage", name="complete"))
    elif change == "no_request":
        events = [e for e in events if e.kind != "request"]
    elif change == "retry_event":
        events.insert(1, replace(events[0], kind="retry", name="http_429"))
    elif change == "server_error_event":
        events.insert(1, replace(events[0], kind="usage", name="server_error_bound:503:10:10"))
    elif change == "served_usage_incomplete":
        events[1] = replace(events[1], name="incomplete")
    elif change == "served_count":
        events.insert(1, replace(events[1]))
    return _with_events(result, events)


@pytest.mark.parametrize(("change", "word"), [
    ("two_bound_events", "bound_event_count"),
    ("bound_event_kind", "bound_event_form"),
    ("bound_event_name", "bound_event_form"),
    ("no_limit_after_bound", "stop_not_after_bound"),
    ("terminal_not_timeout", "stop_not_after_bound"),
    ("event_after_terminal", "bound_not_last"),
    ("usage_between_request_and_bound", "request_answered"),
    ("no_request", "no_request_before_bound"),
    ("retry_event", "retry_in_trace"),
    ("server_error_event", "server_error_bound_in_trace"),
    ("served_usage_incomplete", "served_usage_incomplete"),
    ("served_count", "served_count_mismatch"),
])
def test_the_replay_refuses_every_trace_that_is_not_the_exact_shape(change, word):
    result = _mutate_trace(wall_result(), change)
    assert cwb.call_wall_bound_refusal(result) == word
    assert word in cwb.BOUND_REFUSALS
    assert not cwb.call_wall_bound_call_covered(result)
    assert cwb.call_wall_bound_debit(result) is None


@pytest.mark.parametrize(("change", "word"), [
    ("upper_off", "upper_bound_mismatch"),
    ("other_backend", "foreign_backend"),
    ("unpriced_model", "no_price_row"),
    ("no_trace", "no_trace"),
    ("terminal_incomplete", "terminal_incomplete"),
    ("trace_incomplete", "trace_incomplete"),
])
def test_the_call_check_refuses_a_bound_that_does_not_replay(change, word):
    result = wall_result()
    trace = result.execution_trace
    if change == "upper_off":
        result = wall_result(upper_scale=1 + 1e-9)
    elif change == "other_backend":
        result = replace(result, execution_trace=replace(trace, backend="other-backend"))
    elif change == "unpriced_model":
        result = replace(result, execution_trace=replace(trace, requested_model="unpriced-model"))
    elif change == "no_trace":
        result = _as_record(result, execution_trace=None)
    elif change == "terminal_incomplete":
        result = _as_record(result, completeness=replace(
            result.completeness, terminal_complete=False,
        ))
    elif change == "trace_incomplete":
        result = _as_record(result, completeness=replace(
            result.completeness, trace_complete=False,
        ))
    assert cwb.call_wall_bound_refusal(result) == word
    assert word in cwb.BOUND_REFUSALS


def test_a_record_without_a_trace_is_accepted_only_without_replay():
    result = _as_record(wall_result(), execution_trace=None)
    assert cwb.call_wall_bound_refusal(result) == "no_trace"
    assert cwb.call_wall_bound_call_covered(result, require_replay=False)


@pytest.mark.parametrize(("change", "word"), [
    ("wall_not_last", "wall_segment_not_last"),
    ("two_walls", "wall_segment_count"),
    ("no_wall", "wall_segment_count"),
    ("wall_tokens", "usage_not_covered"),
    ("wall_lower", "usage_not_covered"),
    ("wall_unknown_cache_read", "wall_segment_form"),
    ("server_error_segment", "foreign_segment"),
    ("diagnostic_segment", "foreign_segment"),
    ("exact_not_exact", "usage_not_covered"),
    ("exact_unknown_cache_read", "exact_segment_form"),
    ("coverage_false", "coverage_incomplete"),
    ("not_typed", "not_typed_bounds"),
])
def test_the_shape_refuses_every_other_bound(change, word):
    result = wall_result()
    first, second, wall = result.usage.cost_bounds.segments
    segments = {
        "wall_not_last": (first, wall, second),
        "two_walls": (first, second, wall, wall),
        "no_wall": (first, second),
        "wall_tokens": (first, second, replace(wall, input_tokens=1)),
        "wall_lower": (first, second, replace(wall, lower_bound_usd=wall.upper_bound_usd)),
        "wall_unknown_cache_read": (first, second, replace(wall, cache_read_tokens=None)),
        "server_error_segment": (
            replace(first, policy=SERVER_ERROR_BOUND_POLICY), second, wall,
        ),
        "diagnostic_segment": (
            replace(first, policy=DIAGNOSTIC_COST_POLICY), second, wall,
        ),
        "exact_not_exact": (
            replace(first, lower_bound_usd=0.0), second, wall,
        ),
        "exact_unknown_cache_read": (replace(first, cache_read_tokens=None), second, wall),
    }.get(change)
    if change == "coverage_false":
        result = replace(result, usage=replace(
            result.usage, cost_bounds=replace(result.usage.cost_bounds, coverage_complete=False),
        ))
    elif change == "not_typed":
        result = replace(result, usage=replace(result.usage, cost_bounds=None))
    else:
        result = _with_segments(result, segments)
    assert cwb.call_wall_bound_refusal(result) == word
    assert word in cwb.BOUND_REFUSALS
    assert cwb.call_wall_bound_debit(result) is None


def test_a_call_ended_on_its_first_request_is_never_a_bound():
    # Zero served replies: the shape refuses it, so does the replay.
    result = wall_result(served=())
    assert cwb.call_wall_bounds_shape_refusal(result.usage, result.usage.cost_bounds) == (
        "no_exact_segment"
    )
    assert cwb.call_wall_bounds_replay_refusal(
        result.execution_trace, result.usage.cost_bounds,
    ) == "served_count_mismatch"
    assert not cwb.call_wall_bound_call_covered(result)


def test_a_server_error_bound_is_not_a_call_wall_bound_and_the_reverse():
    result = wall_result()
    assert not seb.server_error_bound_call_covered(result)
    assert not seb.server_error_bounds_shape_valid(result.usage, result.usage.cost_bounds)
    assert seb.server_error_segments(result.usage.cost_bounds) == ()


def test_refusal_words_are_closed():
    assert cwb.CALL_WALL_REFUSALS == cwb.BOOKING_REFUSALS | cwb.BOUND_REFUSALS
    assert all(
        word == word.strip() and word.replace("_", "").isalpha()
        for word in cwb.CALL_WALL_REFUSALS
    )
