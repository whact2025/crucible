# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A tool-loop request of ``OpenAIBackend`` left unanswered at the call's wall.

When the call's cumulative wall runs out while a request of the tool loop is
in flight and the client gives up on its timeout, the request is recorded at
the upper bound computed before it was sent: one ``usage`` event
``call_wall_bound:<input bound>:<output limit>`` before the wall's stop, and a
cost-bound entry on the result. It is a record only: the call still ends as a
non-retriable transport timeout with incomplete accounting, and every reader
treats it as it treated the call before.

Nothing is recorded when anything else of the call is unknown (the rule a
spent 429 allowance is booked on), when no reply was served, when the trace
holds a retry or a server-error bound, during a 429 wait or a retry backoff,
between requests, for a reply or an error that arrives after the wall, for a
single-shot request, the forced finalization, cancellation, the request's own
time bound, or a call of the direct tool loop.

When the wall falls between requests of the tool loop, with nothing of the
call unknown by the same rule and the last request served with its usage,
the call is booked complete: the served replies are its whole cost, and the
trace is the one it had before. Any stop after a send without a reply stays
incomplete, and so do a stop during a 429 wait, a wall before any reply, the
single-shot request and the direct tool loop.

The client is stubbed and the clock is virtual: nothing sleeps and nothing
goes out.
"""

from __future__ import annotations

from dataclasses import replace
import itertools
import math
import sys
from types import SimpleNamespace

import httpx
import openai
import pytest

from assay import (
    BackendPolicy,
    Invocation,
    TransportError,
    UsageCostBounds,
    UsagePricingEvidence,
)
from assay.types.cost_bounds import cost_bounds_cover
from crucible.backends import call_wall_bound as cwb
from crucible.backends import openai_compat
from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import (
    CALL_WALL_BOUND_POLICY,
    DIAGNOSTIC_COST_POLICY,
    EXACT_COST_BOUND_POLICY,
    SERVER_ERROR_BOUND_POLICY,
    diagnostic_accounting_covered,
    valid_diagnostic_cost_bounds,
)
from crucible.backends.openai_compat import OpenAIBackend
from crucible.backends.pricing import compute_cost
from crucible.common.cost import CostAccumulator
from crucible.workflows import _diagnostic_cost as dc
from crucible.workflows import plan as plan_workflow
from crucible.workflows import tier as tier_workflow
from crucible.workflows._development_budget import DevelopmentBudgetLedger
from crucible.workflows.implement import _observed_invocation_usage

from .test_backends_openai_compat import (
    _ANSWER_SCHEMA,
    _StubToolSet,
    _cut_then_forced,
    _reask_opt_in,
)
from .test_server_error_bound import _ledger_policy

MODEL = "example-wall-model"
_WALL = 600.0
_PREFIX = "call_wall_bound:"
_REQUEST = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
# Uncached input 2, cache write 2.5 (the highest input-side rate), cache read
# 0.2, output 10 USD per million tokens.
_INPUT_SIDE_MAX = 2.5
_OUTPUT_RATE = 10.0


@pytest.fixture(autouse=True)
def _priced_model(monkeypatch, tmp_path):
    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        f"{MODEL}:\n  input_per_mtok: 2.0\n  output_per_mtok: 10.0\n"
        "  cache_write_per_mtok: 2.5\n  cache_read_per_mtok: 0.2\n"
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


@pytest.fixture
def clock(monkeypatch):
    """A virtual clock that only the adapter's waits and the script move."""

    state = {"now": 1000.0}
    monkeypatch.setattr(
        "crucible.backends.openai_compat.time.monotonic", lambda: state["now"],
    )
    monkeypatch.setattr(
        "crucible.backends.openai_compat.time.sleep",
        lambda delay: state.__setitem__("now", state["now"] + delay),
    )
    return state


@pytest.fixture
def controls(monkeypatch):
    """Every invocation control the adapter builds, in order."""

    built: list[openai_compat._InvocationControl] = []
    original = openai_compat._InvocationControl.__init__

    def _init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(openai_compat._InvocationControl, "__init__", _init)
    return built


# --- the script ---------------------------------------------------------------


def _response(text, *, tool_calls=None, usage=(100, 20), finish_reason="stop"):
    return SimpleNamespace(
        id="request-1",
        model=MODEL,
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=text,
                tool_calls=tool_calls,
                reasoning_content=None,
                provider_specific_fields=None,
            ),
            finish_reason=finish_reason,
        )],
        usage=(
            None if usage is None
            else SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1])
        ),
    )


def _tool_round(usage=(100, 20)):
    return _response(
        "",
        usage=usage,
        finish_reason="tool_calls",
        tool_calls=[SimpleNamespace(
            id="c1",
            type="function",
            function=SimpleNamespace(name="lookup", arguments="{}"),
        )],
    )


class RateLimitError(Exception):
    """An SDK status error that carries the provider's 429 reply."""

    def __init__(self, headers=None):
        super().__init__("Error code: 429 - rate limit exceeded")
        self.status_code = 429
        self.response = SimpleNamespace(status_code=429, headers=dict(headers or {}))


class StatusError(Exception):
    """An SDK status error with its reply."""

    def __init__(self, status):
        super().__init__(f"Error code: {status}")
        self.status_code = status
        self.response = SimpleNamespace(status_code=status, headers={})


class RefusalError(Exception):
    """A content rejection: no status, the provider's refusal."""

    def __init__(self):
        super().__init__("refusal: the request was declined")


class _Hang:
    """The request in flight when the wall runs out.

    It moves the clock past the wall and raises ``raised`` (by default the
    client giving up on its timeout). ``sent`` keeps the request's keywords.
    """

    def __init__(self, raised=None, *, cancel=False):
        self.raised = raised
        self.cancel = cancel
        self.sent = None
        self.seen = None

    def __call__(self, kwargs, clock, backend, controls):
        self.sent = {key: value for key, value in kwargs.items() if key != "timeout"}
        self.seen = _pending_now(controls)
        if self.cancel:
            backend._close_event.set()
        else:
            clock["now"] += 10 * _WALL
        raise (
            self.raised if self.raised is not None
            else openai.APITimeoutError(request=_REQUEST)
        )


def _pending_now(controls):
    control = controls[-1]
    last_request = next(
        event.sequence for event in reversed(control.events) if event.kind == "request"
    )
    return {
        "last_request": last_request,
        "wall": control.pending_call_wall_bound,
        "server": control.pending_server_error_bound,
    }


def _play(
    clock,
    controls,
    script,
    *,
    tools=True,
    chat=False,
    max_turns=10,
    retry_budget=3,
    wall=_WALL,
    schema=None,
    backend=None,
    toolset=None,
    complete=True,
):
    """Play ``script`` (replies, exceptions, or a ``_Hang``); return the result."""

    backend = backend or OpenAIBackend(model=MODEL, capability="read_only")
    toolset = toolset or _StubToolSet()
    if tools and not chat:
        backend.attach_toolset(toolset)
    steps = iter(script)

    def _create(**kwargs):
        step = next(steps)
        if isinstance(step, _Hang):
            step(kwargs, clock, backend, controls)
        if isinstance(step, BaseException):
            raise step
        if callable(step):
            return step(kwargs)
        return step

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
        close=lambda: None,
    )
    invocation = Invocation(
        system="s",
        user="u",
        tools=None,
        max_turns=max_turns,
        budget_usd=None,
        response_schema=schema,
        policy=BackendPolicy(
            retry_budget=retry_budget,
            timeout_seconds=wall,
            on_cancellation="convert_to_backend_error",
            on_max_turns="raise",
        ),
    )
    if chat:
        result = backend.chat_with_tools(invocation, toolset, retry_budget=retry_budget)
    else:
        result = backend.invoke(invocation)
    if complete:
        assert next(steps, None) is None, "script not played to its end"
    return result


def _events(result):
    return [(event.kind, event.name) for event in result.execution_trace.events]


def _bound_events(result):
    return [
        (kind, name) for kind, name in _events(result)
        if isinstance(name, str) and name.startswith(_PREFIX)
    ]


def _expected_upper(sent):
    n = seb.request_input_bound_tokens(sent)
    return n, sent["max_tokens"], (
        n * _INPUT_SIDE_MAX / 1e6 + sent["max_tokens"] * _OUTPUT_RATE / 1e6
    )


def _assert_wall_stop(result):
    """The wall's terminal, exactly as without the record."""

    assert result.stop_reason == "timeout"
    assert type(result.error) is TransportError
    assert result.error.retriable is False
    assert result.error.http_status is None
    assert result.completeness.token_usage_complete is False
    assert result.completeness.cost_complete is False
    assert result.completeness.terminal_complete is True
    assert result.completeness.trace_complete is True
    assert result.pricing_evidence is not None
    assert result.pricing_evidence.complete is False
    assert _events(result)[-2:] == [("limit", "deadline"), ("terminal", "timeout")]


def _assert_nothing_recorded(result, controls=None, refusal=None):
    assert _bound_events(result) == []
    assert result.usage.cost_bounds is None
    if controls:
        assert controls[-1].call_wall_bound is None
        if refusal is not None:
            assert controls[-1].call_wall_refusal == refusal
            assert refusal in cwb.BOOKING_REFUSALS


# ----------------------------------------------------------------------
# Recorded: a request in flight at the wall
# ----------------------------------------------------------------------


def test_a_request_in_flight_at_the_wall_is_recorded_at_its_pre_send_bound(clock, controls):
    hang = _Hang()
    result = _play(clock, controls, [_tool_round((100, 20)), _tool_round((300, 40)), hang])

    _assert_wall_stop(result)
    n, limit, upper = _expected_upper(hang.sent)
    events = _events(result)
    assert events[-4:] == [
        ("request", events[-4][1]),
        ("usage", f"{_PREFIX}{n}:{limit}"),
        ("limit", "deadline"),
        ("terminal", "timeout"),
    ]
    assert events[-4][0] == "request"
    assert _bound_events(result) == [("usage", f"{_PREFIX}{n}:{limit}")]
    bounds = result.usage.cost_bounds
    assert type(bounds) is UsageCostBounds and bounds.coverage_complete is True
    served = [
        compute_cost(MODEL, input_tokens=100, output_tokens=20),
        compute_cost(MODEL, input_tokens=300, output_tokens=40),
    ]
    assert [s.policy for s in bounds.segments] == [
        EXACT_COST_BOUND_POLICY, EXACT_COST_BOUND_POLICY, CALL_WALL_BOUND_POLICY,
    ]
    assert [s.lower_bound_usd for s in bounds.segments[:2]] == pytest.approx(served)
    wall = bounds.segments[-1]
    assert (wall.input_tokens, wall.output_tokens, wall.cache_creation_tokens,
            wall.cache_read_tokens, wall.lower_bound_usd) == (0, 0, 0, 0, 0.0)
    # Computed from the keywords of the request that was sent.
    assert wall.upper_bound_usd == pytest.approx(upper, rel=1e-12)
    assert bounds.lower_bound_usd == pytest.approx(math.fsum(served))
    assert result.usage.cost_usd == pytest.approx(math.fsum(served))
    assert (result.usage.input_tokens, result.usage.output_tokens) == (400, 60)
    assert cwb.call_wall_bound_refusal(result) is None
    assert cwb.call_wall_bound_debit(result) == pytest.approx(math.fsum(served) + upper)
    assert controls[-1].call_wall_bound is not None
    assert controls[-1].call_wall_refusal is None


def test_the_bound_is_armed_before_the_request_is_sent(clock, controls):
    hang = _Hang()
    _play(clock, controls, [_tool_round(), hang])

    n, limit, upper = _expected_upper(hang.sent)
    seen = hang.seen
    assert seen["wall"] is not None
    assert seen["wall"].request_sequence == seen["last_request"]
    assert seen["server"].request_sequence == seen["last_request"]
    assert (seen["wall"].input_bound_tokens, seen["wall"].output_limit_tokens) == (n, limit)
    assert seen["wall"].upper_bound_usd == pytest.approx(upper, rel=1e-12)
    # Above the server-error bound of the same request: every input token
    # at the highest input-side rate.
    assert seen["wall"].upper_bound_usd > seen["server"].upper_bound_usd


def test_each_send_arms_the_record_of_its_own_request_and_the_wall_takes_it(clock, controls):
    hang = _Hang()
    _play(clock, controls, [_tool_round(), _tool_round(), hang])

    assert hang.seen["wall"].request_sequence == hang.seen["last_request"]
    assert controls[-1].pending_call_wall_bound is None
    assert controls[-1].pending_server_error_bound is None


# ----------------------------------------------------------------------
# Not recorded: today's ending
# ----------------------------------------------------------------------


def _assert_complete_wall_stop(result):
    """The wall's terminal, booked complete: every served reply priced."""

    assert result.stop_reason == "timeout"
    assert type(result.error) is TransportError
    assert result.error.retriable is False
    assert result.error.http_status is None
    assert result.completeness.token_usage_complete is True
    assert result.completeness.cost_complete is True
    assert result.completeness.terminal_complete is True
    assert result.completeness.trace_complete is True
    assert result.pricing_evidence is not None
    assert result.pricing_evidence.complete is True
    assert result.pricing_evidence.reconciles(result.usage)
    assert _events(result)[-2:] == [("limit", "deadline"), ("terminal", "timeout")]


def test_a_wall_between_requests_records_nothing(clock, controls):
    class _SlowToolSet(_StubToolSet):
        def dispatch(self, name, args):
            clock["now"] += 10 * _WALL
            return super().dispatch(name, args)

    result = _play(clock, controls, [_tool_round()], toolset=_SlowToolSet())

    # No bound is recorded, and the call is booked complete: nothing of it
    # is unknown, and its one served reply is its whole cost. The trace is
    # the one this ending always had.
    _assert_complete_wall_stop(result)
    _assert_nothing_recorded(result, controls, "not_in_flight")
    assert _events(result) == [
        ("request", "tool_round_1_attempt_1"),
        ("usage", "complete"),
        ("tool_call", "lookup"),
        ("tool_result", "lookup"),
        ("limit", "deadline"),
        ("terminal", "timeout"),
    ]
    assert [
        (s.input_tokens, s.output_tokens) for s in result.pricing_evidence.segments
    ] == [(100, 20)]


def test_a_request_without_a_pre_send_bound_records_nothing(clock, controls, monkeypatch):
    monkeypatch.setattr(openai_compat, "pending_bound", lambda *_args, **_kwargs: None)

    result = _play(clock, controls, [_tool_round(), _Hang()])

    _assert_wall_stop(result)
    _assert_nothing_recorded(result, controls, "no_pending_bound")


def test_a_call_ended_on_its_first_request_records_nothing(clock, controls):
    result = _play(clock, controls, [_Hang()])

    _assert_wall_stop(result)
    _assert_nothing_recorded(result, controls, "no_served_reply")


def test_two_unanswered_requests_record_nothing(clock, controls):
    # A retriable connection error, then the retry in flight at the wall.
    result = _play(clock, controls, [_tool_round(), ConnectionError("reset"), _Hang()])

    _assert_wall_stop(result)
    _assert_nothing_recorded(result, controls, "unknown_in_call")
    assert ("retry", "transport") in _events(result)


def test_a_recovered_server_error_then_the_wall_records_nothing(clock, controls):
    result = _play(
        clock, controls, [_tool_round(), StatusError(503), _tool_round(), _Hang()],
    )

    _assert_wall_stop(result)
    _assert_nothing_recorded(result, controls, "unknown_in_call")
    assert any(
        name.startswith(seb.SERVER_ERROR_BOUND_EVENT_PREFIX)
        for kind, name in _events(result) if kind == "usage"
    )


def test_a_served_reply_without_usage_then_the_wall_records_nothing(clock, controls):
    result = _play(clock, controls, [_tool_round(usage=None), _Hang()])

    _assert_wall_stop(result)
    _assert_nothing_recorded(result, controls, "unknown_in_call")


def test_a_non_limit_transport_failure_records_nothing(clock, controls):
    result = _play(clock, controls, [_tool_round(), StatusError(401)])

    assert result.stop_reason == "error"
    assert result.error.http_status == 401
    assert result.completeness.token_usage_complete is False
    _assert_nothing_recorded(result)


def test_cancellation_during_a_request_records_nothing(clock, controls):
    result = _play(clock, controls, [_tool_round(), _Hang(ConnectionError("closed"), cancel=True)])

    assert result.stop_reason == "cancelled"
    assert result.completeness.token_usage_complete is False
    _assert_nothing_recorded(result, controls)


@pytest.mark.parametrize("raised", [StatusError(400), RefusalError()], ids=["status_400", "content_rejection"])
def test_a_rejected_request_before_the_wall_records_nothing(clock, controls, raised):
    result = _play(clock, controls, [_tool_round(), raised])

    assert result.stop_reason != "timeout"
    assert result.error is not None and result.error.retriable is False
    assert result.completeness.token_usage_complete is False
    _assert_nothing_recorded(result)


@pytest.mark.parametrize(
    "raised", [StatusError(400), StatusError(503), RefusalError()],
    ids=["status_400", "server_error", "content_rejection"],
)
def test_a_reply_that_arrives_after_the_wall_records_nothing(clock, controls, raised):
    # The provider answered (an error reply), only after the wall: an error
    # after the wall is not an unanswered request.
    result = _play(clock, controls, [_tool_round(), _Hang(raised)])

    _assert_wall_stop(result)
    _assert_nothing_recorded(result, controls, "not_a_client_timeout")


def test_a_single_shot_request_at_the_wall_records_nothing(clock, controls):
    result = _play(clock, controls, [_Hang()], tools=False)

    assert result.stop_reason == "timeout"
    assert result.completeness.token_usage_complete is False
    _assert_nothing_recorded(result, controls)


def test_a_single_shot_request_at_its_own_bound_records_nothing(clock, controls, monkeypatch):
    monkeypatch.setattr(
        openai_compat._InvocationControl, "request_bound_expired", lambda _self, _exc: True,
    )

    def _own_bound(_kwargs):
        raise openai.APITimeoutError(request=_REQUEST)

    result = _play(clock, controls, [_own_bound], tools=False)

    assert result.stop_reason == "timeout"
    _assert_nothing_recorded(result, controls, "not_at_wall")


def test_the_forced_finalization_in_flight_at_the_wall_records_nothing(clock, controls):
    # One turn, then the no-tools final answer request hangs until the wall.
    result = _play(clock, controls, [_tool_round(), _Hang()], max_turns=1)

    _assert_wall_stop(result)
    _assert_nothing_recorded(result, controls, "not_in_flight")


@pytest.mark.parametrize("at_request", [3, 4], ids=["forced_in_loop", "planner_reask"])
def test_a_finalization_or_reask_in_flight_at_the_wall_records_nothing(
    clock, controls, at_request,
):
    seen = []
    script = [*_cut_then_forced(), _response('{"answer":"again"}')][: at_request - 1]
    with openai_compat.planner_draft_finalization(_reask_opt_in(seen)):
        result = _play(
            clock, controls, [*script, _Hang()], max_turns=5, schema=_ANSWER_SCHEMA,
            backend=OpenAIBackend(model=MODEL, capability="read_only"),
        )

    _assert_wall_stop(result)
    _assert_nothing_recorded(result, controls, "not_in_flight")


def test_a_wall_during_a_429_wait_records_nothing(clock, controls):
    result = _play(
        clock, controls, [_tool_round(), RateLimitError({"retry-after": "30"})], wall=10.0,
    )

    _assert_wall_stop(result)
    _assert_nothing_recorded(result, controls, "not_in_flight")
    assert _events(result)[-3] == ("retry", "http_429")


def test_a_wall_during_a_retry_backoff_records_nothing(clock, controls):
    result = _play(clock, controls, [_tool_round(), ConnectionError("reset")], wall=0.5)

    _assert_wall_stop(result)
    _assert_nothing_recorded(result, controls, "not_in_flight")
    assert _events(result)[-3] == ("retry", "transport")


def test_a_resend_after_a_recovered_429_wait_in_flight_at_the_wall_records_nothing(
    clock, controls,
):
    result = _play(
        clock, controls, [_tool_round(), RateLimitError({"retry-after": "1"}), _Hang()],
    )

    _assert_wall_stop(result)
    _assert_nothing_recorded(result, controls, "retry_in_trace")
    assert ("retry", "http_429") in _events(result)


def test_the_direct_tool_loop_records_nothing(clock, controls):
    result = _play(clock, controls, [_tool_round(), _Hang()], chat=True)

    _assert_wall_stop(result)
    _assert_nothing_recorded(result, controls, "not_invoke_settled")


def test_a_wall_at_every_boundary_but_a_request_in_flight_records_nothing(
    clock, controls, monkeypatch,
):
    """The wall reached at each check of the tool loop in turn."""

    original = openai_compat._InvocationControl.stopped

    def _script():
        return [_tool_round(), _tool_round(), _response("done")]

    total = itertools.count()
    monkeypatch.setattr(
        openai_compat._InvocationControl, "stopped",
        lambda self: (next(total), original(self))[1],
    )
    _play(clock, controls, _script())
    checks = next(total)
    assert checks >= 8

    fired: set[tuple[str, int]] = set()
    for at in range(checks):
        calls = itertools.count()

        def _stopped(self, at=at, calls=calls):
            index = next(calls)
            if index < at:
                return original(self)
            if index == at:
                frame = sys._getframe(1)
                fired.add((frame.f_code.co_name, frame.f_lineno))
            return "deadline"

        monkeypatch.setattr(openai_compat._InvocationControl, "stopped", _stopped)
        result = _play(clock, controls, _script(), complete=False)
        assert result.stop_reason == "timeout", at
        _assert_nothing_recorded(result, controls)
    # The checks at the top of a turn and of an attempt, after a served
    # reply, before each tool call and after each tool result.
    in_loop = {line for name, line in fired if name == "_invoke_with_tools"}
    assert len(in_loop) >= 5


# ----------------------------------------------------------------------
# One rule for "nothing else unknown", shared with the spent 429 booking
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("all_complete", "served_complete", "unknowns"),
    list(itertools.product([True, False], [True, False], [0, 1])),
)
def test_the_rule_is_the_three_term_conjunction(all_complete, served_complete, unknowns):
    control = openai_compat._InvocationControl(
        timeout_seconds=None, close_event=SimpleNamespace(is_set=lambda: False),
    )
    control.unbounded_unknowns = unknowns
    assert openai_compat._nothing_unknown_in_call(
        all_usage_complete=all_complete,
        served_usage_complete=served_complete,
        control=control,
    ) is (all_complete and served_complete and unknowns == 0)
    control.unbounded_unknowns = 0
    control.reported_error_usage.append((1, 1, True))
    assert openai_compat._nothing_unknown_in_call(
        all_usage_complete=True, served_usage_complete=True, control=control,
    ) is False


# ----------------------------------------------------------------------
# Booked complete: a wall between requests with nothing unknown
# ----------------------------------------------------------------------


def _served_then_wall(reply, clock):
    """A step that is served, and the wall runs out as its reply arrives."""

    def _step(_kwargs):
        clock["now"] += 10 * _WALL
        return reply

    return _step


def test_a_wall_at_each_check_between_requests_books_complete(
    clock, controls, monkeypatch,
):
    """The wall reached at each check of the tool loop in turn.

    Every check after a served reply (the top of a turn or of its first
    attempt, after the reply, before each tool call, after each tool result)
    books the call complete; a check before any reply does not.
    """

    original = openai_compat._InvocationControl.stopped

    def _script():
        return [_tool_round(), _tool_round(), _response("done")]

    total = itertools.count()
    monkeypatch.setattr(
        openai_compat._InvocationControl, "stopped",
        lambda self: (next(total), original(self))[1],
    )
    _play(clock, controls, _script())
    checks = next(total)

    complete_lines: set[int] = set()
    for at in range(checks):
        calls = itertools.count()
        fired: list[tuple[str, int]] = []

        def _stopped(self, at=at, calls=calls, fired=fired):
            index = next(calls)
            if index < at:
                return original(self)
            if index == at:
                frame = sys._getframe(1)
                fired.append((frame.f_code.co_name, frame.f_lineno))
            return "deadline"

        monkeypatch.setattr(openai_compat._InvocationControl, "stopped", _stopped)
        result = _play(clock, controls, _script(), complete=False)
        events = _events(result)
        served = ("usage", "complete") in events
        _assert_nothing_recorded(result, controls)
        if served:
            _assert_complete_wall_stop(result)
            # Nothing is added to the trace: the stop events follow the
            # last event of the loop, as without the booking.
            assert [kind for kind, _ in events].count("usage") == [
                kind for kind, _ in events
            ].count("request"), at
            complete_lines.update(
                line for name, line in fired if name == "_invoke_with_tools"
            )
        else:
            _assert_wall_stop(result)
    assert len(complete_lines) >= 5


def test_a_wall_after_a_served_finalization_reply_books_complete(clock, controls):
    # One turn, then the no-tools final answer is served as the wall runs out.
    result = _play(
        clock, controls, [_tool_round(), _served_then_wall(_response("final"), clock)],
        max_turns=1,
    )

    _assert_complete_wall_stop(result)
    _assert_nothing_recorded(result, controls, "not_in_flight")
    assert _events(result)[-4:] == [
        ("request", "forced_finalization_attempt_1"),
        ("usage", "complete"),
        ("limit", "deadline"),
        ("terminal", "timeout"),
    ]


@pytest.mark.parametrize("at_request", [3, 4], ids=["forced_in_loop", "planner_reask"])
def test_a_finalization_or_reask_served_as_the_wall_runs_out_books_complete(
    clock, controls, at_request,
):
    seen = []
    full = [*_cut_then_forced(), _response('{"answer":"again"}')]
    script = [*full[: at_request - 1], _served_then_wall(full[at_request - 1], clock)]
    with openai_compat.planner_draft_finalization(_reask_opt_in(seen)):
        result = _play(
            clock, controls, script, max_turns=5, schema=_ANSWER_SCHEMA,
            backend=OpenAIBackend(model=MODEL, capability="read_only"),
        )

    _assert_complete_wall_stop(result)
    _assert_nothing_recorded(result, controls, "not_in_flight")


# ----------------------------------------------------------------------
# Stays incomplete: any stop after a send without a reply
# ----------------------------------------------------------------------


def _slow_on(dispatch_number, clock):
    class _SlowToolSet(_StubToolSet):
        dispatches = 0

        def dispatch(self, name, args):
            type(self).dispatches += 1
            if type(self).dispatches == dispatch_number:
                clock["now"] += 10 * _WALL
            return super().dispatch(name, args)

    return _SlowToolSet()


def _lost_then_served_then_between(clock, controls):
    from .transport_loss_play import sdk_connection_error

    return _play(
        clock, controls, [_tool_round(), sdk_connection_error(), _tool_round()],
        toolset=_slow_on(2, clock),
    )


def _attempt_top_after_a_429_wait(clock, controls, monkeypatch):
    original = openai_compat._RateLimitWaits.wait

    def _wait_then_wall(self, control, delay, *, where):
        stopped = original(self, control, delay, where=where)
        clock["now"] += 10 * _WALL
        return stopped

    monkeypatch.setattr(openai_compat._RateLimitWaits, "wait", _wait_then_wall)
    return _play(
        clock, controls, [_tool_round(), RateLimitError({"retry-after": "1"})],
    )


def _wall_before_the_finalization_request(clock, controls, monkeypatch):
    original = openai_compat._InvocationControl.stopped
    fired = {"on": False}

    def _stopped(self):
        if fired["on"] or sys._getframe(1).f_code.co_name == "_force_final_answer":
            fired["on"] = True
            return "deadline"
        return original(self)

    monkeypatch.setattr(openai_compat._InvocationControl, "stopped", _stopped)
    return _play(clock, controls, [_tool_round()], max_turns=1)


def _single_shot_after_its_reply(clock, controls):
    return _play(
        clock, controls, [_served_then_wall(_response("done"), clock)], tools=False,
    )


def _direct_loop_between_requests(clock, controls):
    return _play(clock, controls, [_tool_round()], chat=True, toolset=_slow_on(1, clock))


def _finalization_or_reask_unanswered(at_request, ending, *, wall=_WALL):
    """The forced finalization in the loop (request 3) or the re-ask (request 4) unanswered.

    ``ending`` is the request's fate: held until the wall, or a failure whose
    retry backoff or rate-limit wait the wall ends.
    """

    def _run(clock, controls, _monkeypatch):
        seen = []
        script = [*_cut_then_forced(), _response('{"answer":"again"}')][: at_request - 1]
        with openai_compat.planner_draft_finalization(_reask_opt_in(seen)):
            return _play(
                clock, controls, [*script, ending()], max_turns=5,
                schema=_ANSWER_SCHEMA, wall=wall,
                backend=OpenAIBackend(model=MODEL, capability="read_only"),
            )

    return _run


_SEND_WITHOUT_A_REPLY = {
    "in-flight-recorded": lambda c, k, m: _play(c, k, [_tool_round(), _Hang()]),
    "in-flight-unknown": lambda c, k, m: _play(
        c, k, [_tool_round(usage=None), _Hang()],
    ),
    "finalization-in-flight": lambda c, k, m: _play(
        c, k, [_tool_round(), _Hang()], max_turns=1,
    ),
    "retry-backoff": lambda c, k, m: _play(
        c, k, [_tool_round(), ConnectionError("reset")], wall=0.5,
    ),
    "rate-limit-wait": lambda c, k, m: _play(
        c, k, [_tool_round(), RateLimitError({"retry-after": "30"})], wall=10.0,
    ),
    "attempt-top-after-a-rate-limit-wait": _attempt_top_after_a_429_wait,
    "after-a-lost-request": lambda c, k, m: _lost_then_served_then_between(c, k),
    "before-the-finalization-request": _wall_before_the_finalization_request,
    "before-any-reply": lambda c, k, m: _play(c, k, [_Hang()]),
    "single-shot-after-its-reply": lambda c, k, m: _single_shot_after_its_reply(c, k),
    "direct-tool-loop": lambda c, k, m: _direct_loop_between_requests(c, k),
    "in-loop-finalization-in-flight": _finalization_or_reask_unanswered(3, _Hang),
    "reask-in-flight": _finalization_or_reask_unanswered(4, _Hang),
    "in-loop-finalization-retry-backoff": _finalization_or_reask_unanswered(
        3, lambda: ConnectionError("reset"), wall=0.5,
    ),
    "reask-retry-backoff": _finalization_or_reask_unanswered(
        4, lambda: ConnectionError("reset"), wall=0.5,
    ),
    "in-loop-finalization-rate-limit-wait": _finalization_or_reask_unanswered(
        3, lambda: RateLimitError({"retry-after": "30"}), wall=10.0,
    ),
    "reask-rate-limit-wait": _finalization_or_reask_unanswered(
        4, lambda: RateLimitError({"retry-after": "30"}), wall=10.0,
    ),
}


@pytest.mark.parametrize("play", list(_SEND_WITHOUT_A_REPLY.values()), ids=list(_SEND_WITHOUT_A_REPLY))
def test_every_stop_after_a_send_without_a_reply_stays_incomplete(
    clock, controls, monkeypatch, play,
):
    result = play(clock, controls, monkeypatch)

    assert result.stop_reason == "timeout"
    assert result.completeness.token_usage_complete is False
    assert result.completeness.cost_complete is False
    assert result.pricing_evidence is not None
    assert result.pricing_evidence.complete is False


# ----------------------------------------------------------------------
# Every reader treats a recorded call as it treated it before
# ----------------------------------------------------------------------


@pytest.fixture
def recorded(clock, controls):
    """A recorded wall call, and the same call as it was before the record."""

    result = _play(clock, controls, [_tool_round((100, 20)), _tool_round((300, 40)), _Hang()])
    assert result.usage.cost_bounds is not None
    events = tuple(
        replace(event, sequence=index)
        for index, event in enumerate(
            event for event in result.execution_trace.events
            if not (isinstance(event.name, str) and event.name.startswith(_PREFIX))
        )
    )
    before = replace(
        result,
        usage=replace(result.usage, cost_bounds=None),
        execution_trace=replace(result.execution_trace, events=events),
    )
    return result, before


def _implementation_record(result):
    """The tier's view of the call (an Implementation's usage fields)."""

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


@pytest.mark.parametrize("admission", [False, True])
def test_the_accumulator_keeps_the_call_as_unbounded_debt(recorded, admission):
    summaries = []
    for value in recorded:
        costs = CostAccumulator(max_cost_usd=5.0, server_error_admission=admission)
        costs.record(
            role="implementer", usage=_implementation_record(value),
            backend_name="openai_compat", model=MODEL,
            pricing_evidence=value.pricing_evidence,
        )
        assert costs.remaining() == 0.0
        assert dc.accounting_blocks_paid_work(costs)
        assert costs.server_error_budget_covered is False
        assert not dc.costs_call_covered(value, costs)
        assert tier_workflow._server_error_record_admitted(costs, value) is False
        summaries.append(costs.to_dict())
    with_record, before = summaries
    assert with_record == before
    assert "server_error_cost_bound" not in with_record
    assert with_record["pricing_evidence"]["complete"] is False


def test_the_coverage_and_debit_helpers_refuse_the_call(recorded):
    result, before = recorded
    for policy in (None, DIAGNOSTIC_COST_POLICY):
        assert not dc.call_accounting_covered(result, policy=policy)
        assert not dc.diagnostic_call_covered(result, policy=policy)
        assert dc.accounting_budget_debit(result, policy=policy) == result.usage.cost_usd
        assert dc.accounting_budget_debit(before, policy=policy) == before.usage.cost_usd
    assert not seb.server_error_bound_call_covered(result)
    assert seb.server_error_bound_debit(result) is None
    assert not valid_diagnostic_cost_bounds(result.usage, result.usage.cost_bounds)
    assert not diagnostic_accounting_covered(result)
    for policy in (SERVER_ERROR_BOUND_POLICY, DIAGNOSTIC_COST_POLICY, None):
        assert not cost_bounds_cover(result, policy=policy)


def test_the_development_ledger_still_revokes(recorded):
    summaries = []
    for value in recorded:
        ledger = DevelopmentBudgetLedger(_ledger_policy())
        backend = SimpleNamespace(
            name="openai_compat", model=MODEL, invoke=lambda _invocation, v=value: v,
        )
        ledger.wrap("implementer", backend).invoke(
            Invocation(system="s", user="u", tools=None, max_turns=1, budget_usd=10.0),
        )
        summary = ledger.to_summary()
        assert summary["authority_revoked"] is True
        assert "server_error_lost_attempts" not in summary
        summaries.append(summary)
    assert summaries[0] == summaries[1]


@pytest.mark.parametrize("admission", [False, True])
def test_planning_still_stops_on_the_call(recorded, admission):
    for value in recorded:
        tracked = plan_workflow._CostTrackingBackend(
            SimpleNamespace(invoke=lambda _invocation, v=value: v),
            completed_calls=[],
            server_error_admission=admission,
        )
        with pytest.raises(plan_workflow._PlanAccountingIncomplete):
            tracked.invoke(Invocation(system="s", user="u", tools=None, max_turns=1, budget_usd=1.0))


def test_the_single_call_strips_the_entry(recorded):
    result, before = recorded
    assert _observed_invocation_usage(result) == _observed_invocation_usage(before)
    assert _observed_invocation_usage(result).cost_bounds is None


def test_the_invocation_limit_guard_reads_the_call_as_before(recorded):
    from crucible.backends.limits import (
        bind_invocation_limit_contract,
        invocation_limit_record_from_result,
    )

    from .test_backend_limits import _FakeBackend, _diagnostic_resolution, _invocation

    outcomes = []
    for value in recorded:
        fake = _FakeBackend(value)
        bind_invocation_limit_contract(fake, _diagnostic_resolution())
        returned = fake.invoke(_invocation())
        record = invocation_limit_record_from_result(returned)
        outcomes.append((
            returned.stop_reason,
            returned.completeness,
            record["terminal"],
        ))
    assert outcomes[0] == outcomes[1]
    assert outcomes[0][2]["rankable"] is False
    assert "cost_bounds" not in outcomes[0][2]
