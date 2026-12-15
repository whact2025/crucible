# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""HTTP 429 waits of ``OpenAIBackend``.

A reply with status 429 is a refusal before service: the adapter waits as
the reply asks (or on its own schedule) and sends the same request again,
from an allowance separate from the retry budget, without marking the usage
of the call incomplete. When the allowance is spent the 429 ends the call
as a transport error; the refused request is booked as a typed zero (see
``tests/test_backends_openai_compat_spent_429.py``). Every other retriable
fault keeps its rule. The client is stubbed and the clock is virtual:
nothing sleeps and nothing goes out.
"""

from __future__ import annotations

import datetime
import email.utils
from types import SimpleNamespace

import pytest

from assay import BackendPolicy, Invocation, MaxTurnsExceeded
from crucible.backends import openai_compat
from crucible.backends.openai_compat import OpenAIBackend

_WALL = 3600.0


@pytest.fixture(autouse=True)
def _zero_priced_model(monkeypatch, tmp_path):
    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


@pytest.fixture
def clock(monkeypatch):
    """A virtual clock that only the adapter's waits move."""

    state = {"now": 1000.0, "on_sleep": None}

    def _sleep(delay):
        state["now"] += delay
        if state["on_sleep"] is not None:
            state["on_sleep"]()

    monkeypatch.setattr(
        "crucible.backends.openai_compat.time.monotonic",
        lambda: state["now"],
    )
    monkeypatch.setattr("crucible.backends.openai_compat.time.sleep", _sleep)
    return state


class RateLimitError(Exception):
    """An SDK status error that carries the provider's 429 reply."""

    def __init__(self, headers=None):
        super().__init__("Error code: 429 - rate limit exceeded")
        self.status_code = 429
        self.response = SimpleNamespace(
            status_code=429,
            headers=dict(headers or {}),
        )


def _response(text, *, tool_calls=None):
    return SimpleNamespace(
        id="request-1",
        model="x",
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=text,
                tool_calls=tool_calls,
                reasoning_content=None,
                provider_specific_fields=None,
            ),
            finish_reason="stop",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20),
    )


def _tool_round():
    return _response(
        "",
        tool_calls=[SimpleNamespace(
            id="c1",
            type="function",
            function=SimpleNamespace(name="lookup", arguments="{}"),
        )],
    )


class _ToolSet:
    domain = "test"
    write_names: set[str] = set()

    @property
    def read_only_names(self):
        return {"lookup"}

    def to_openai_tools(self):
        return [
            {"type": "function", "function": {"name": "lookup", "parameters": {}}},
        ]

    def to_anthropic_tools(self):
        return [{"name": "lookup", "description": "", "input_schema": {}}]

    def dispatch(self, name, args):
        del args
        return f"result-of-{name}"


def _policy(retry_budget=3, *, wall=_WALL, on_cancellation="raise"):
    return BackendPolicy(
        retry_budget=retry_budget,
        timeout_seconds=wall,
        on_cancellation=on_cancellation,
        on_max_turns="raise",
    )


def _play(
    clock,
    script,
    *,
    tools=False,
    max_turns=1,
    policy=None,
    chat_retry_budget=None,
    backend=None,
):
    """Play ``script`` and return the result and the clock at each request."""

    backend = backend or OpenAIBackend(model="x", capability="read_only")
    if tools and chat_retry_budget is None:
        backend.attach_toolset(_ToolSet())
    steps = iter(script)
    sent: list[float] = []

    def _create(**_kwargs):
        sent.append(clock["now"])
        step = next(steps)
        if isinstance(step, BaseException):
            raise step
        return step

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    invocation = Invocation(
        system="s",
        user="u",
        tools=None,
        max_turns=max_turns,
        budget_usd=None,
        policy=policy or _policy(),
    )
    if chat_retry_budget is not None:
        result = backend.chat_with_tools(
            invocation, _ToolSet(), retry_budget=chat_retry_budget,
        )
    else:
        result = backend.invoke(invocation)
    assert next(steps, None) is None, "script not played to its end"
    return result, sent


def _waits(sent):
    return [later - earlier for earlier, later in zip(sent, sent[1:])]


def _refusals(result):
    return [
        event
        for event in result.execution_trace.events
        if event.kind == "retry" and event.name == "http_429"
    ]


def _assert_complete(result):
    assert result.completeness.token_usage_complete is True
    assert result.completeness.cost_complete is True
    assert result.pricing_evidence.complete is True


def _assert_incomplete(result):
    assert result.completeness.token_usage_complete is False
    assert result.completeness.cost_complete is False


# ----------------------------------------------------------------------
# A refusal then success, at each of the three request sites
# ----------------------------------------------------------------------


def test_single_shot_recovers_from_429_as_if_it_had_not_happened(clock):
    clean, _ = _play(clock, [_response("answer")])
    result, sent = _play(clock, [RateLimitError(), _response("answer")])

    assert _waits(sent) == pytest.approx([4.0])
    assert result.error is None
    assert result.final_message == clean.final_message == "answer"
    assert result.usage == clean.usage
    assert result.pricing_evidence == clean.pricing_evidence
    _assert_complete(result)
    assert len(_refusals(result)) == 1


def test_tool_loop_completion_recovers_from_429_with_complete_usage(clock):
    result, sent = _play(
        clock,
        [_tool_round(), RateLimitError(), RateLimitError(), _response("DONE")],
        tools=True,
        max_turns=5,
    )

    assert len(sent) == 4
    assert _waits(sent)[1:] == pytest.approx([4.0, 8.0])
    assert result.error is None
    assert result.final_message == "DONE"
    assert result.usage.input_tokens == 20
    _assert_complete(result)
    assert len(_refusals(result)) == 2
    requests = [
        event.name
        for event in result.execution_trace.events
        if event.kind == "request"
    ]
    assert requests[1:] == [
        "tool_round_2_attempt_1",
        "tool_round_2_attempt_2",
        "tool_round_2_attempt_3",
    ]


def test_forced_finalization_recovers_from_429_with_complete_usage(clock):
    result, sent = _play(
        clock,
        [_tool_round(), RateLimitError(), _response("forced answer")],
        tools=True,
        max_turns=1,
    )

    assert _waits(sent)[1:] == pytest.approx([4.0])
    assert result.stop_reason == "max_turns"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert result.final_message == "forced answer"
    assert result.usage.input_tokens == 20
    _assert_complete(result)
    assert len(_refusals(result)) == 1


def test_chat_with_tools_recovers_from_429_with_complete_usage(clock):
    result, sent = _play(
        clock,
        [_tool_round(), RateLimitError(), _response("DONE")],
        max_turns=5,
        chat_retry_budget=3,
    )

    assert len(sent) == 3
    assert result.final_message == "DONE"
    _assert_complete(result)


# ----------------------------------------------------------------------
# The wait a reply asks for
# ----------------------------------------------------------------------

_NOW = 1_800_000_000.0


def _http_date(offset):
    return email.utils.format_datetime(
        datetime.datetime.fromtimestamp(_NOW + offset, datetime.timezone.utc),
        usegmt=True,
    )


@pytest.mark.parametrize(
    ("headers", "wait"),
    [
        ({"retry-after-ms": "1500"}, 1.5),
        ({"retry-after": "7"}, 7.0),
        ({"Retry-After": "7"}, 7.0),
        ({"retry-after": "2.5"}, 2.5),
        ({"retry-after": _http_date(20)}, 20.0),
        ({"retry-after-ms": "-1", "retry-after": "2"}, 2.0),
        ({"retry-after-ms": "soon", "retry-after": "3"}, 3.0),
        ({"retry-after": "soon"}, 4.0),
        ({"retry-after": "-5"}, 4.0),
        ({"retry-after": "nan"}, 4.0),
        ({"retry-after": _http_date(-20)}, 4.0),
        ({"retry-after": "100000"}, 60.0),
        ({"retry-after-ms": "100000000"}, 60.0),
        ({"retry-after": "0"}, 1.0),
        ({"retry-after-ms": "0"}, 1.0),
        ({"retry-after-ms": "200"}, 1.0),
        ({}, 4.0),
    ],
    ids=[
        "ms", "seconds", "header_case", "fraction", "http_date",
        "negative_ms_then_seconds", "garbage_ms_then_seconds", "garbage",
        "negative", "not_finite", "past_date", "huge_capped",
        "huge_ms_capped", "zero_raised_to_floor", "zero_ms_raised_to_floor",
        "short_ms_raised_to_floor", "missing",
    ],
)
def test_wait_follows_the_reply_within_the_cap(clock, monkeypatch, headers, wait):
    monkeypatch.setattr(
        "crucible.backends.openai_compat.time.time",
        lambda: _NOW,
    )
    result, sent = _play(clock, [RateLimitError(headers), _response("ok")])

    assert _waits(sent) == pytest.approx([wait])
    assert result.error is None
    _assert_complete(result)


def test_a_reply_without_headers_waits_on_the_schedule(clock):
    error = RateLimitError()
    error.response = SimpleNamespace(status_code=429)
    _result, sent = _play(clock, [error, _response("ok")])

    assert _waits(sent) == pytest.approx([4.0])


# ----------------------------------------------------------------------
# The allowance runs out
# ----------------------------------------------------------------------


def _assert_429_failure(result):
    assert result.stop_reason == "error"
    assert result.error is not None
    assert result.error.kind == "transport"
    assert result.error.http_status == 429
    assert result.error.retriable is True


def _assert_spent_allowance(result):
    """The 429 ends the call; the refused request is booked as a zero."""

    _assert_429_failure(result)
    _assert_complete(result)
    assert [
        event.name
        for event in result.execution_trace.events
        if event.kind == "usage"
        and event.name.startswith("http_429_unserved:")
    ] == [f"http_429_unserved:{len(_refusals(result)) + 1}"]


def test_allowance_exhausted_by_count_ends_the_call(clock):
    refusals = openai_compat._RATE_LIMIT_MAX_WAITS + 1
    result, sent = _play(clock, [RateLimitError() for _ in range(refusals)])

    assert _waits(sent) == pytest.approx(
        [4.0, 8.0, 16.0, 32.0, 60.0, 60.0, 60.0, 60.0]
    )
    assert sum(_waits(sent)) == pytest.approx(
        openai_compat._RATE_LIMIT_TOTAL_WAIT_SECONDS
    )
    _assert_spent_allowance(result)
    assert len(_refusals(result)) == openai_compat._RATE_LIMIT_MAX_WAITS


def test_replies_asking_no_wait_are_never_sent_back_to_back(clock):
    refusals = openai_compat._RATE_LIMIT_MAX_WAITS + 1
    result, sent = _play(
        clock,
        [RateLimitError({"retry-after": "0"}) for _ in range(refusals)],
    )

    floor = openai_compat._RATE_LIMIT_MIN_WAIT_SECONDS
    assert floor > 0
    assert _waits(sent) == pytest.approx(
        [floor] * openai_compat._RATE_LIMIT_MAX_WAITS
    )
    _assert_spent_allowance(result)


def test_allowance_exhausted_by_total_time_ends_the_call(clock):
    result, sent = _play(
        clock,
        [RateLimitError({"retry-after": "60"}) for _ in range(6)],
    )

    assert _waits(sent) == pytest.approx([60.0] * 5)
    _assert_spent_allowance(result)


def test_tool_loop_allowance_exhausted_ends_the_call(clock):
    refusals = openai_compat._RATE_LIMIT_MAX_WAITS + 1
    result, sent = _play(
        clock,
        [_tool_round(), *(RateLimitError() for _ in range(refusals))],
        tools=True,
        max_turns=5,
    )

    assert len(sent) == refusals + 1
    _assert_spent_allowance(result)
    assert result.usage.input_tokens == 10


def test_each_tool_loop_request_has_its_own_allowance(clock):
    full = openai_compat._RATE_LIMIT_MAX_WAITS
    result, _sent = _play(
        clock,
        [
            *(RateLimitError({"retry-after": "1"}) for _ in range(full)),
            _tool_round(),
            *(RateLimitError({"retry-after": "1"}) for _ in range(full)),
            _response("DONE"),
        ],
        tools=True,
        max_turns=5,
    )

    assert result.final_message == "DONE"
    _assert_complete(result)


@pytest.mark.parametrize("site", ["single_shot", "tool_loop", "chat"])
def test_retry_budget_one_sends_exactly_one_request(clock, site):
    if site == "single_shot":
        result, sent = _play(clock, [RateLimitError()], policy=_policy(1))
    elif site == "tool_loop":
        result, sent = _play(
            clock, [RateLimitError()], tools=True, max_turns=3,
            policy=_policy(1),
        )
    else:
        result, sent = _play(
            clock, [RateLimitError()], max_turns=3, chat_retry_budget=1,
        )

    assert len(sent) == 1
    _assert_spent_allowance(result)
    assert _refusals(result) == []


# ----------------------------------------------------------------------
# Other faults keep today's rule
# ----------------------------------------------------------------------


def test_timeout_then_success_still_reports_incomplete_usage(clock):
    single, _ = _play(clock, [TimeoutError("read timed out"), _response("ok")])
    looped, _ = _play(
        clock,
        [_tool_round(), TimeoutError("read timed out"), _response("DONE")],
        tools=True,
        max_turns=5,
    )

    assert single.error is None
    _assert_incomplete(single)
    assert looped.error is None
    _assert_incomplete(looped)


@pytest.mark.parametrize("tools", [False, True], ids=["single_shot", "tool_loop"])
def test_429_and_timeout_in_one_call_report_incomplete_usage(clock, tools):
    result, _sent = _play(
        clock,
        [RateLimitError(), TimeoutError("read timed out"), _response("DONE")],
        tools=tools,
        max_turns=5,
    )

    assert result.error is None
    assert result.final_message == "DONE"
    _assert_incomplete(result)
    assert len(_refusals(result)) == 1


def test_forced_finalization_429_and_timeout_report_incomplete_usage(clock):
    result, _sent = _play(
        clock,
        [
            _tool_round(),
            RateLimitError(),
            ConnectionError("finalization envelope was lost"),
            _response("forced answer"),
        ],
        tools=True,
        max_turns=1,
    )

    assert result.final_message == "forced answer"
    _assert_incomplete(result)


@pytest.mark.parametrize("tools", [False, True], ids=["single_shot", "tool_loop"])
def test_429_waits_do_not_spend_the_retry_budget(clock, tools):
    # Two attempts for other faults: one timeout spends one, and the
    # refusals around it spend none.
    result, sent = _play(
        clock,
        [
            RateLimitError(),
            RateLimitError(),
            TimeoutError("read timed out"),
            RateLimitError(),
            _response("DONE"),
        ],
        tools=tools,
        max_turns=5,
        policy=_policy(2),
    )

    assert len(sent) == 5
    assert result.error is None
    _assert_incomplete(result)


def test_other_faults_do_not_spend_the_429_allowance(clock):
    full = openai_compat._RATE_LIMIT_MAX_WAITS
    result, sent = _play(
        clock,
        [
            TimeoutError("read timed out"),
            TimeoutError("read timed out"),
            *(RateLimitError({"retry-after": "1"}) for _ in range(full)),
            _response("DONE"),
        ],
        policy=_policy(3),
    )

    assert len(sent) == full + 3
    assert result.error is None


def test_other_faults_keep_their_budget_after_429_waits(clock):
    result, _sent = _play(
        clock,
        [
            RateLimitError({"retry-after": "1"}),
            TimeoutError("read timed out"),
            TimeoutError("read timed out"),
        ],
        policy=_policy(2),
    )

    assert result.stop_reason == "error"
    assert result.error.http_status is None
    _assert_incomplete(result)


def test_status_without_a_reply_is_not_a_429_refusal(clock):
    class StatusOnly(Exception):
        status_code = 429

    result, sent = _play(
        clock,
        [StatusOnly("rate limited"), StatusOnly("rate limited")],
        policy=_policy(2),
    )

    # Retried once by the retry budget, as any other transient fault.
    assert len(sent) == 2
    assert _refusals(result) == []
    _assert_429_failure(result)
    _assert_incomplete(result)


# ----------------------------------------------------------------------
# The wall and a stop request end a 429 wait at once
# ----------------------------------------------------------------------


@pytest.mark.parametrize("tools", [False, True], ids=["single_shot", "tool_loop"])
def test_wall_during_429_wait_ends_call_without_another_request(clock, tools):
    script = [RateLimitError({"retry-after": "30"})]
    result, sent = _play(
        clock,
        script,
        tools=tools,
        max_turns=5,
        policy=_policy(3, wall=10.0, on_cancellation="convert_to_backend_error"),
    )

    assert len(sent) == 1
    assert result.stop_reason == "timeout"
    assert clock["now"] == pytest.approx(1010.0)
    _assert_incomplete(result)


@pytest.mark.parametrize("tools", [False, True], ids=["single_shot", "tool_loop"])
def test_stop_during_429_wait_ends_call_without_another_request(clock, tools):
    backend = OpenAIBackend(model="x", capability="read_only")
    clock["on_sleep"] = backend._close_event.set
    result, sent = _play(
        clock,
        [RateLimitError({"retry-after": "30"})],
        tools=tools,
        max_turns=5,
        policy=_policy(3, on_cancellation="convert_to_backend_error"),
        backend=backend,
    )

    assert len(sent) == 1
    assert result.stop_reason == "cancelled"
    assert clock["now"] < 1001.0
    _assert_incomplete(result)


def test_stop_during_forced_finalization_429_wait(clock):
    backend = OpenAIBackend(model="x", capability="read_only")
    script = [_tool_round(), RateLimitError({"retry-after": "30"})]

    def _close_after_tool_round():
        backend._close_event.set()

    clock["on_sleep"] = _close_after_tool_round
    result, sent = _play(
        clock,
        script,
        tools=True,
        max_turns=1,
        policy=_policy(3, on_cancellation="convert_to_backend_error"),
        backend=backend,
    )

    assert len(sent) == 2
    assert result.stop_reason == "cancelled"
    _assert_incomplete(result)
