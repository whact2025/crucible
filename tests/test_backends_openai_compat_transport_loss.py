# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A request lost on the SDK's own send failure, with no status, then served.

When one attempt of a request ends on the SDK's connection error (or its
time-out subclass) with no HTTP status, the bound of that request was armed
before the send, nothing else of the call is unknown, and the adapter's own
retry of the same request is served and fits the bound, the lost attempt is
booked at the same pre-send worst case as a recovered server-error reply: a
``usage`` event ``transport_loss_bound:<input bound>:<output limit>`` before
the attempt's ``retry`` event, and one cost-bound segment under the
server-error policy. The completeness flags stay false and the run is not
rankable. Everything else stays a stop: two lost attempts of any kind in one
call, a retry that is not served or does not fit, no armed bound, any other
unknown, a fault that is not the SDK's send failure, another adapter.

The client is scripted and the clock is virtual: nothing sleeps and nothing
goes out.
"""

from __future__ import annotations

from dataclasses import replace
import logging
from types import SimpleNamespace

import httpx
import openai
import pytest

from assay import BackendPolicy, Invocation, MaxTurnsExceeded, UsageCostBounds
from crucible.backends import call_wall_bound as cwb
from crucible.backends import openai_compat
from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import (
    CALL_WALL_BOUND_POLICY,
    EXACT_COST_BOUND_POLICY,
    SERVER_ERROR_BOUND_POLICY,
)
from crucible.backends.openai_compat import OpenAIBackend
from crucible.backends.pricing import pricing_for_model
from crucible.common.cost import CostAccumulator, CostLimitExceeded
from crucible.workflows._development_budget import DevelopmentBudgetLedger
from crucible.workflows._diagnostic_cost import call_accounting_covered

from .test_backends_openai_compat_server_error import (
    MODEL,
    StatusError,
    _ToolSet,
    _assert_debited_range_not_rankable,
    _assert_unbounded,
    _bound_of,
    _events,
    _priced_model,  # noqa: F401 - autouse fixture: the priced test model
    _response,
    _server_error_events,
    _tool_round,
    clock,  # noqa: F401 - fixture
)
from .test_server_error_bound import (
    _Backend as _LedgerBackend,
    _invocation as _ledger_invocation,
    _ledger_policy,
)
from .transport_loss_play import sdk_connection_error, sdk_timeout_error

_WALL = 3600.0
_PREFIX = "transport_loss_bound:"

_FAULTS = {
    "APIConnectionError": sdk_connection_error,
    "APITimeoutError": sdk_timeout_error,
}

# Where the lost request is sent: (play keywords, replies before it, its
# served reply, the index of the lost request among the sent requests).
_SITES = {
    "single_shot": (dict(), lambda: [], lambda: [_response("answer")], 0),
    "tool_loop": (
        dict(tools=True, max_turns=5),
        lambda: [_tool_round()],
        lambda: [_response("DONE")],
        1,
    ),
    "finalization": (
        dict(tools=True, max_turns=1),
        lambda: [_tool_round()],
        lambda: [_response("forced answer")],
        1,
    ),
    "chat_with_tools": (
        dict(chat=True, max_turns=5),
        lambda: [_tool_round()],
        lambda: [_response("DONE")],
        1,
    ),
}
_THREE_SITES = ("single_shot", "tool_loop", "finalization")


class _RateLimited(Exception):
    """An SDK status error that carries the provider's 429 reply."""

    def __init__(self):
        super().__init__("Error code: 429")
        self.status_code = 429
        self.response = SimpleNamespace(status_code=429, headers={"retry-after": "1"})


def _play(script, *, tools=False, chat=False, max_turns=1, retry_budget=3,
          backend=None, complete=True):
    """Play ``script``; return the result and each request as it was sent."""

    backend = backend or OpenAIBackend(model=MODEL, capability="read_only")
    if tools:
        backend.attach_toolset(_ToolSet())
    steps = iter(script)
    sent = []

    def _create(**kwargs):
        sent.append({key: value for key, value in kwargs.items() if key != "timeout"})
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
        policy=BackendPolicy(
            retry_budget=retry_budget,
            timeout_seconds=_WALL,
            on_cancellation="raise",
            on_max_turns="raise",
        ),
    )
    if chat:
        result = backend.chat_with_tools(invocation, _ToolSet(), retry_budget=retry_budget)
    else:
        result = backend.invoke(invocation)
    if complete:
        assert next(steps, None) is None, "script not played to its end"
    return result, sent


def _site_play(site, *raised, **overrides):
    keywords, before, after, _lost = _SITES[site]
    return _play([*before(), *raised, *after()], **{**keywords, **overrides})


def _transport_events(result):
    return [
        name for kind, name in _events(result)
        if kind == "usage" and name.startswith(_PREFIX)
    ]


def _assert_transport_bounded(result, sent):
    """One lost attempt booked at the bound of the request that was sent."""

    n, limit, upper = _bound_of(sent)
    assert upper == seb.request_upper_bound_usd(
        pricing_for_model(MODEL), input_bound_tokens=n, output_limit_tokens=limit,
    )
    assert result.completeness.token_usage_complete is False
    assert result.completeness.cost_complete is False
    assert result.pricing_evidence.complete is False
    bounds = result.usage.cost_bounds
    assert bounds is not None and bounds.coverage_complete is True
    assert bounds.covers(result.usage)
    lost = [s for s in bounds.segments if s.policy == SERVER_ERROR_BOUND_POLICY]
    assert len(lost) == 1
    assert lost[0].upper_bound_usd == pytest.approx(upper, rel=1e-12)
    assert (lost[0].input_tokens, lost[0].output_tokens, lost[0].lower_bound_usd) == (
        0, 0, 0.0,
    )
    exact = [s for s in bounds.segments if s.policy == EXACT_COST_BOUND_POLICY]
    assert [(s.input_tokens, s.output_tokens, s.lower_bound_usd) for s in exact] == [
        (p.input_tokens, p.output_tokens, p.cost_usd)
        for p in result.pricing_evidence.segments
    ]
    assert _transport_events(result) == [f"{_PREFIX}{n}:{limit}"]
    assert _server_error_events(result) == []
    events = _events(result)
    index = events.index(("usage", f"{_PREFIX}{n}:{limit}"))
    assert events[index + 1] == ("retry", "transport")
    assert events[index - 1][0] == "request"
    assert call_accounting_covered(result, policy=None)
    return upper


# ----------------------------------------------------------------------
# Booked at the bound, at each site
# ----------------------------------------------------------------------


@pytest.mark.parametrize("fault", sorted(_FAULTS))
@pytest.mark.parametrize("site", sorted(_SITES))
def test_sdk_status_less_fault_then_served_is_bounded(clock, site, fault):
    result, sent = _site_play(site, _FAULTS[fault]())

    upper = _assert_transport_bounded(result, sent[_SITES[site][3]])
    _assert_debited_range_not_rankable(result, [upper])
    if site == "finalization":
        assert result.stop_reason == "max_turns"
        assert isinstance(result.error, MaxTurnsExceeded)
    else:
        assert result.error is None


def test_single_shot_trace_books_the_bound_before_its_retry(clock):
    result, sent = _play([sdk_connection_error(), _response("answer")])

    n, limit, _ = _bound_of(sent[0])
    assert limit == 16384
    assert _events(result) == [
        ("request", "single_shot"),
        ("usage", f"{_PREFIX}{n}:{limit}"),
        ("retry", "transport"),
        ("request", "single_shot"),
        ("usage", "complete"),
        ("terminal", "end_turn"),
    ]
    assert result.final_message == "answer"
    assert result.usage.cost_usd == pytest.approx(10 * 2e-6 + 20 * 1e-5)
    assert result.usage.cost_bounds.upper_bound_usd == pytest.approx(
        result.usage.cost_usd + _bound_of(sent[0])[2],
    )


@pytest.mark.parametrize("site", ["tool_loop", "finalization"])
def test_the_lost_attempt_sits_between_its_served_neighbours(clock, site):
    result, _ = _site_play(site, sdk_connection_error())

    assert [s.policy for s in result.usage.cost_bounds.segments] == [
        EXACT_COST_BOUND_POLICY, SERVER_ERROR_BOUND_POLICY, EXACT_COST_BOUND_POLICY,
    ]


def test_a_bound_larger_than_the_budget_left_ends_on_budget(clock):
    result, sent = _play([sdk_connection_error(), _response("answer")])
    _n, _limit, upper = _bound_of(sent[0])
    assert result.usage.cost_bounds is not None
    lower = result.usage.cost_usd

    cap = lower + upper / 2
    costs = CostAccumulator(max_cost_usd=cap, server_error_admission=True)
    with pytest.raises(CostLimitExceeded):
        costs.record(
            role="critic", usage=result.usage, backend_name="openai_compat",
            model=MODEL, pricing_evidence=result.pricing_evidence,
        )
    assert costs.total_cost_usd < cap < costs.budget_cost_usd

    ledger = DevelopmentBudgetLedger(_ledger_policy(role_cap=cap))
    raw = _LedgerBackend([result, result])
    critic = ledger.wrap("critic", raw)
    critic.invoke(_ledger_invocation())
    blocked = critic.invoke(_ledger_invocation())
    summary = ledger.to_summary()
    assert summary["authority_revoked"] is False
    assert summary["roles"]["critic"]["exhausted_by"] == "cost_usd"
    assert blocked.error is not None and blocked.error.kind == "budget_exhausted"
    assert len(raw.invocations) == 1


def test_a_zero_rate_route_books_a_zero_bound(clock, monkeypatch, tmp_path):
    pricing = tmp_path / "zero.yaml"
    pricing.write_text(f"{MODEL}:\n  input_per_mtok: 0\n  output_per_mtok: 0\n", encoding="utf-8")
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))

    result, _ = _play([sdk_connection_error(), _response("answer")])

    bounds = result.usage.cost_bounds
    assert bounds is not None
    assert [s.upper_bound_usd for s in bounds.segments] == [0.0, 0.0]
    assert call_accounting_covered(result, policy=None)


def test_429_waits_around_the_lost_attempt_are_not_lost_attempts(clock):
    for site in _THREE_SITES:
        result, sent = _site_play(site, sdk_connection_error(), _RateLimited())

        lost_request = sent[_SITES[site][3]]
        _assert_transport_bounded(result, lost_request)
        assert ("retry", "http_429") in _events(result), site


# ----------------------------------------------------------------------
# The replay of the event
# ----------------------------------------------------------------------


def _bounded_play():
    result, _ = _play([sdk_connection_error(), _response("answer")])
    assert result.usage.cost_bounds is not None
    return result


def _with_events(result, events):
    trace = result.execution_trace
    renumbered = tuple(replace(e, sequence=i) for i, e in enumerate(events))
    return replace(result, execution_trace=replace(trace, events=renumbered))


def _with_lost_segments(result, lost):
    bounds = result.usage.cost_bounds
    exact = [s for s in bounds.segments if s.policy == EXACT_COST_BOUND_POLICY]
    return replace(result, usage=replace(
        result.usage, cost_bounds=UsageCostBounds((*lost, *exact), True),
    ))


def _covered(result):
    return seb.server_error_bounds_replay(
        result.execution_trace, result.usage.cost_bounds,
    ) and call_accounting_covered(result, policy=None)


def test_the_replay_admits_the_event(clock):
    assert _covered(_bounded_play())


@pytest.mark.parametrize(
    "name",
    [
        "transport_loss_bound:0:16384",
        "transport_loss_bound:8300",
        "transport_loss_bound:8300:16384:1",
        "transport_loss_bound:x:16384",
        "transport_loss_bound:08300:16384",
        "transport_loss_bound: 8300:16384",
    ],
)
def test_the_replay_refuses_a_malformed_event(clock, name):
    result = _bounded_play()
    events = list(result.execution_trace.events)
    events[1] = replace(events[1], name=name)

    assert not _covered(_with_events(result, events))


def test_the_replay_refuses_the_event_of_another_kind(clock):
    result = _bounded_play()
    events = list(result.execution_trace.events)
    events[1] = replace(events[1], kind="request")

    assert not _covered(_with_events(result, events))


def test_the_replay_refuses_the_event_without_a_retry_after_it(clock):
    result = _bounded_play()
    events = list(result.execution_trace.events)
    events[2] = replace(events[2], kind="request", name="single_shot")

    assert not _covered(_with_events(result, events))


def test_the_replay_refuses_an_upper_bound_off_by_a_little(clock):
    result = _bounded_play()
    (lost,) = [
        s for s in result.usage.cost_bounds.segments
        if s.policy == SERVER_ERROR_BOUND_POLICY
    ]
    forged = _with_lost_segments(
        result, [replace(lost, upper_bound_usd=lost.upper_bound_usd * (1 + 1e-9))],
    )

    assert not _covered(forged)


def test_the_replay_refuses_another_adapter(clock):
    result = _bounded_play()
    forged = replace(
        result, execution_trace=replace(result.execution_trace, backend="another_adapter"),
    )

    assert not _covered(forged)


def test_the_replay_refuses_two_transport_events_even_with_two_segments(clock):
    result = _bounded_play()
    events = list(result.execution_trace.events)
    (lost,) = [
        s for s in result.usage.cost_bounds.segments
        if s.policy == SERVER_ERROR_BOUND_POLICY
    ]
    forged = _with_lost_segments(
        _with_events(result, [*events[:3], *events[:3], *events[3:]]), [lost, lost],
    )

    assert not _covered(forged)


def test_the_replay_refuses_a_transport_event_beside_a_server_error_event(clock):
    result = _bounded_play()
    events = list(result.execution_trace.events)
    (lost,) = [
        s for s in result.usage.cost_bounds.segments
        if s.policy == SERVER_ERROR_BOUND_POLICY
    ]
    n, limit = (int(part) for part in events[1].name.split(":")[1:])
    server = replace(events[1], name=f"server_error_bound:503:{n}:{limit}")
    forged = _with_lost_segments(
        _with_events(result, [*events[:3], events[0], server, events[2], *events[3:]]),
        [lost, lost],
    )

    assert not _covered(forged)
    # The same pair with the transport event dropped replays: it is the
    # transport event that adds the one-attempt rule.
    two_503 = _with_events(
        result,
        [events[0], server, events[2], events[0], server, events[2], *events[3:]],
    )
    assert _covered(_with_lost_segments(two_503, [lost, lost]))


@pytest.mark.parametrize("retry_name", ["transport", "content_rejected", None])
def test_the_replay_refuses_a_second_retry_that_is_not_a_429_wait(clock, retry_name):
    result = _bounded_play()
    events = list(result.execution_trace.events)
    extra = replace(events[2], name=retry_name)
    forged = _with_events(result, [*events[:4], extra, *events[4:]])

    assert not _covered(forged)


def test_the_replay_does_not_count_429_waits(clock):
    result = _bounded_play()
    events = list(result.execution_trace.events)
    wait = replace(events[2], name="http_429")
    forged = _with_events(result, [*events[:4], wait, events[3], *events[4:]])

    assert _covered(forged)


def test_the_replay_keeps_its_own_copy_of_the_429_wait_name():
    assert seb._RATE_LIMIT_RETRY_NAME == openai_compat._RATE_LIMIT_EVENT_NAME


def test_the_event_and_the_status_set_are_apart():
    assert seb.TRANSPORT_LOSS_BOUND_EVENT_PREFIX == _PREFIX
    assert not seb.TRANSPORT_LOSS_BOUND_EVENT_PREFIX.startswith(
        seb.SERVER_ERROR_BOUND_EVENT_PREFIX,
    )
    assert seb.SERVER_ERROR_BOUND_STATUSES == frozenset({408, 500, 502, 503, 504, 529})
    bound = seb.PendingServerErrorBound(0, 8300, 16384, 0.1)
    assert seb.transport_loss_event_name(bound) == f"{_PREFIX}8300:16384"


# ----------------------------------------------------------------------
# What stays a stop
# ----------------------------------------------------------------------


@pytest.mark.parametrize("site", _THREE_SITES)
def test_status_less_loss_unrecovered_stays_unbounded(clock, site):
    keywords, before, _after, _lost = _SITES[site]
    result, _ = _play(
        [*before(), *(sdk_connection_error() for _ in range(3))], **keywords,
    )

    _assert_unbounded(result)
    if site != "finalization":
        assert result.error is not None and result.error.http_status is None


@pytest.mark.parametrize("site", _THREE_SITES)
def test_two_status_less_losses_halt(clock, site):
    result, _ = _site_play(site, sdk_connection_error(), sdk_timeout_error())

    _assert_unbounded(result)
    assert len(_transport_events(result)) == 1


@pytest.mark.parametrize("site", _THREE_SITES)
def test_status_less_then_503_halts(clock, site):
    result, _ = _site_play(site, sdk_connection_error(), StatusError(503))

    _assert_unbounded(result)
    # Each attempt was booked where it was lost; the call holds two.
    assert len(_transport_events(result)) == 1
    assert len(_server_error_events(result)) == 1


@pytest.mark.parametrize("site", _THREE_SITES)
def test_503_then_status_less_halts(clock, site):
    result, _ = _site_play(site, StatusError(503), sdk_connection_error())

    _assert_unbounded(result)
    assert _transport_events(result) == []
    assert len(_server_error_events(result)) == 1


def test_status_less_then_empty_completion_halts(clock):
    result, _ = _play([sdk_connection_error(), _response(""), _response("answer")])

    _assert_unbounded(result)
    assert len(_transport_events(result)) == 1


def test_status_less_without_a_price_row_stays_unbounded(clock, monkeypatch):
    def _no_row(model):
        raise ValueError("no price row")

    monkeypatch.setattr(seb, "pricing_for_model", _no_row)
    result, _ = _play([sdk_connection_error(), _response("answer")])

    _assert_unbounded(result)
    assert _transport_events(result) == []


def test_status_less_without_an_integer_output_limit_stays_unbounded(clock):
    backend = OpenAIBackend(model=MODEL, capability="read_only")
    backend._max_tokens = 1.5
    result, _ = _play([sdk_connection_error(), _response("answer")], backend=backend)

    _assert_unbounded(result)
    assert _transport_events(result) == []


def test_status_less_raised_after_a_normal_return_is_not_bounded(clock):
    """The pending bound is cleared when the request returns normally."""

    class _Raising:
        id = "request-1"
        model = MODEL
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=20)

        @property
        def choices(self):
            raise sdk_connection_error()

    result, _ = _play([_Raising(), _response("answer")])

    _assert_unbounded(result)
    assert _transport_events(result) == []


@pytest.mark.parametrize("over", ["input", "output", "no_usage"])
@pytest.mark.parametrize("site", _THREE_SITES)
def test_status_less_served_retry_that_does_not_fit_is_unbounded(
    clock, caplog, site, over,
):
    probe, sent = _site_play(site, sdk_connection_error())
    n, limit, _ = _bound_of(sent[_SITES[site][3]])
    usage = {"input": (n + 1, 20), "output": (10, limit + 1), "no_usage": None}[over]
    keywords, before, after, _lost = _SITES[site]
    (served,) = after()
    served.usage = (
        None if usage is None
        else SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1])
    )

    with caplog.at_level(logging.WARNING, logger=openai_compat.__name__):
        result, _ = _play([*before(), sdk_connection_error(), served], **keywords)

    assert probe.usage.cost_bounds is not None
    _assert_unbounded(result)
    warned = [r for r in caplog.records if "does not fit the attempt's bound" in r.message]
    assert warned and all("transport loss" in r.message for r in warned)


def test_status_less_beside_a_served_reply_without_usage_halts(clock):
    result, _ = _play(
        [_tool_round(usage=None), sdk_connection_error(), _response("DONE")],
        tools=True, max_turns=5,
    )

    _assert_unbounded(result)


def test_status_less_beside_an_unbounded_call_still_revokes(clock):
    bounded, _ = _play([sdk_connection_error(), _response("answer")])
    unbounded, _ = _play([ConnectionError("refused"), _response("answer")])
    assert bounded.usage.cost_bounds is not None
    assert unbounded.usage.cost_bounds is None

    ledger = DevelopmentBudgetLedger(_ledger_policy())
    critic = ledger.wrap("critic", _LedgerBackend([bounded, unbounded]))
    critic.invoke(_ledger_invocation())
    critic.invoke(_ledger_invocation())

    assert ledger.to_summary()["authority_revoked"] is True


def test_tool_loop_builtin_fault_in_one_round_then_sdk_fault_in_a_later_round_halts(clock):
    result, _ = _play(
        [
            ConnectionError("refused"), _tool_round(),
            sdk_connection_error(), _response("DONE"),
        ],
        tools=True, max_turns=5,
    )

    _assert_unbounded(result)
    # The loss-time check cannot see the earlier round's loss, so the event
    # is recorded; the attach refuses, and so would the replay.
    assert len(_transport_events(result)) == 1
    assert sum(1 for kind, _ in _events(result) if kind == "retry") == 2


@pytest.mark.parametrize(
    "first_round",
    [
        pytest.param(lambda: ConnectionError("refused"), id="builtin_connection_error"),
        pytest.param(
            lambda: StatusError(
                503, body={"usage": {"prompt_tokens": 7, "completion_tokens": 3}},
            ),
            id="server_error_reply_with_usage",
        ),
    ],
)
def test_a_round_loss_then_a_finalization_loss_halts(clock, first_round):
    result, _ = _play(
        [first_round(), _tool_round(), sdk_connection_error(), _response("forced answer")],
        tools=True, max_turns=1,
    )

    assert result.stop_reason == "max_turns"
    assert result.final_message == "forced answer"
    _assert_unbounded(result)
    assert sum(1 for kind, _ in _events(result) if kind == "retry") == 2


def _spent_allowance(count=12):
    return [_RateLimited() for _ in range(count)]


@pytest.mark.parametrize("site", _THREE_SITES)
def test_status_less_loss_then_spent_429_allowance_halts(clock, site):
    keywords, before, _after, _lost = _SITES[site]
    result, _ = _play(
        [*before(), sdk_connection_error(), *_spent_allowance()],
        complete=False, **keywords,
    )

    _assert_unbounded(result)
    assert not any(
        name.startswith("http_429_unserved:")
        for kind, name in _events(result) if kind == "usage"
    )


def test_status_less_escaping_a_tool_loop_is_not_bounded(clock):
    class _RaisingRound:
        id = "request-1"
        model = MODEL
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=20)

        @property
        def choices(self):
            raise sdk_connection_error()

    result, _ = _play(
        [_RaisingRound(), _response("DONE")], tools=True, max_turns=5,
    )

    _assert_unbounded(result)
    assert _transport_events(result) == []


@pytest.mark.parametrize(
    "first",
    [
        pytest.param(ConnectionError("refused"), id="builtin_connection"),
        pytest.param(TimeoutError("slow"), id="builtin_timeout"),
        pytest.param(OSError("down"), id="builtin_os_error"),
        pytest.param(StatusError(409), id="409"),
        pytest.param(StatusError(503, reply=False), id="status_without_its_reply"),
    ],
)
@pytest.mark.parametrize("site", _THREE_SITES)
def test_other_status_less_or_unbounded_faults_stay_unbounded_at_each_site(
    clock, site, first,
):
    result, _ = _site_play(site, first)

    _assert_unbounded(result)
    assert _transport_events(result) == []
    assert _server_error_events(result) == []


def test_another_adapter_writes_no_event_and_is_never_replayed(clock):
    result = _bounded_play()
    for backend in ("another_adapter", "a_third_adapter", "openai_compat_other"):
        forged = replace(
            result, execution_trace=replace(result.execution_trace, backend=backend),
        )
        assert not seb.server_error_bounds_replay(
            forged.execution_trace, forged.usage.cost_bounds,
        )


# ----------------------------------------------------------------------
# One request per attempt: the client the adapter builds
# ----------------------------------------------------------------------


def test_the_client_is_built_without_retries_or_a_transport_of_its_own(monkeypatch):
    seen = {}
    real = openai.OpenAI

    def _recording(**kwargs):
        seen.update(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(openai, "OpenAI", _recording)
    backend = OpenAIBackend(
        model=MODEL, base_url="https://example.invalid/v1", api_key="placeholder",
    )
    client = backend._get_client()

    assert seen["max_retries"] == 0
    assert "http_client" not in seen
    assert client.max_retries == 0


@pytest.mark.parametrize(
    ("cause", "raised"),
    [
        (httpx.ConnectError, openai.APIConnectionError),
        (httpx.ReadError, openai.APIConnectionError),
        (httpx.RemoteProtocolError, openai.APIConnectionError),
        (httpx.ReadTimeout, openai.APITimeoutError),
        (httpx.WriteTimeout, openai.APITimeoutError),
    ],
)
def test_one_status_less_fault_inside_create_is_one_send(cause, raised):
    backend = OpenAIBackend(
        model=MODEL, base_url="https://example.invalid/v1", api_key="placeholder",
    )
    client = backend._get_client()
    sends = []

    def _handler(request):
        sends.append(request)
        raise cause("lost", request=request)

    client._client = httpx.Client(transport=httpx.MockTransport(_handler))

    with pytest.raises(raised):
        client.chat.completions.create(
            model=MODEL, messages=[{"role": "user", "content": "u"}], max_tokens=8,
        )
    assert len(sends) == 1


# ----------------------------------------------------------------------
# The call-wall record is never made beside the bound
# ----------------------------------------------------------------------


@pytest.fixture
def controls(monkeypatch):
    built: list[openai_compat._InvocationControl] = []
    original = openai_compat._InvocationControl.__init__

    def _init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(openai_compat._InvocationControl, "__init__", _init)
    return built


class _Hang:
    """Moves the clock past the wall, then raises (the client's time-out)."""

    def __init__(self, clock, raised=None):
        self.clock = clock
        self.raised = raised

    def __call__(self):
        self.clock["now"] += 10 * _WALL
        raise self.raised if self.raised is not None else sdk_timeout_error()


def _wall_play(clock, script, **keywords):
    del clock
    backend = OpenAIBackend(model=MODEL, capability="read_only")
    if keywords.pop("tools", True):
        backend.attach_toolset(_ToolSet())
    sequence = iter(script)

    def _create(**_kwargs):
        step = next(sequence)
        if isinstance(step, _Hang):
            step()
        if isinstance(step, BaseException):
            raise step
        return step

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    result = backend.invoke(Invocation(
        system="s", user="u", tools=None,
        max_turns=keywords.pop("max_turns", 10), budget_usd=None,
        policy=BackendPolicy(
            retry_budget=3,
            timeout_seconds=keywords.pop("wall", _WALL),
            on_cancellation="convert_to_backend_error",
            on_max_turns="raise",
        ),
    ))
    assert next(sequence, None) is None, "script not played to its end"
    return result


def _assert_no_call_wall_record(result, controls, refusal):
    assert not any(
        isinstance(name, str) and name.startswith(cwb.CALL_WALL_BOUND_EVENT_PREFIX)
        for _kind, name in _events(result)
    )
    assert result.usage.cost_bounds is None
    assert result.stop_reason == "timeout"
    assert controls[-1].call_wall_bound is None
    assert controls[-1].call_wall_refusal == refusal


def test_single_shot_retry_at_the_wall_after_a_loss(clock, controls):
    result = _wall_play(clock, [sdk_connection_error(), _Hang(clock)], tools=False)

    _assert_no_call_wall_record(result, controls, "not_in_flight")
    assert len(_transport_events(result)) == 1


def test_a_stop_during_the_backoff_after_a_loss(clock, controls):
    result = _wall_play(clock, [_tool_round(), sdk_connection_error()], wall=0.5)

    _assert_no_call_wall_record(result, controls, "not_in_flight")
    assert _events(result)[-3] == ("retry", "transport")
    assert _events(result)[-4][1].startswith(_PREFIX)


def test_finalization_retry_at_the_wall_after_a_loss(clock, controls):
    result = _wall_play(
        clock, [_tool_round(), sdk_connection_error(), _Hang(clock)], max_turns=1,
    )

    _assert_no_call_wall_record(result, controls, "not_in_flight")


@pytest.mark.parametrize(
    ("script", "refusal"),
    [
        (lambda clock: [_tool_round(), sdk_connection_error(), _Hang(clock)],
         "unknown_in_call"),
        (lambda clock: [_tool_round(), sdk_connection_error(),
                        _Hang(clock, StatusError(503))],
         "not_a_client_timeout"),
        (lambda clock: [sdk_connection_error(), _Hang(clock)], "no_served_reply"),
    ],
    ids=["client_timeout", "not_a_client_timeout", "no_served_reply"],
)
def test_tool_loop_retry_in_flight_at_the_wall_after_a_loss(
    clock, controls, script, refusal,
):
    result = _wall_play(clock, script(clock))

    _assert_no_call_wall_record(result, controls, refusal)
    assert len(_transport_events(result)) == 1


def test_a_single_request_stopped_at_its_own_bound_is_not_a_retry(
    clock, controls, monkeypatch,
):
    monkeypatch.setattr(
        openai_compat._InvocationControl, "request_bound_expired", lambda _self, _exc: True,
    )

    result = _wall_play(clock, [sdk_timeout_error()], tools=False)

    assert result.stop_reason == "timeout"
    assert result.usage.cost_bounds is None
    assert _transport_events(result) == []
    assert not any(kind == "retry" for kind, _ in _events(result))
    assert not call_accounting_covered(result, policy=None)


def test_the_record_is_refused_for_a_call_holding_a_transport_attempt():
    control = openai_compat._InvocationControl(
        timeout_seconds=None, close_event=__import__("threading").Event(),
    )
    control.call_wall_booking = True
    control.record("request", name="first")
    control.arm_server_error_bound(MODEL, {"model": MODEL, "max_tokens": 8}, 8)
    pending = control.pending_server_error_bound
    assert pending is not None and control.pending_call_wall_bound is not None
    control.server_error_bounds.append(openai_compat._ServerErrorAttempt(
        status=None, bound=pending, request_key="request-1", served_segments_before=0,
    ))

    assert control.book_call_wall_bound(None) == "unknown_in_call"
    assert control.call_wall_bound is None


def test_the_call_wall_replay_refuses_a_record_after_a_transport_loss(clock):
    result = _bounded_play()
    events = list(result.execution_trace.events)
    request = events[3]
    stop = [
        replace(events[2], kind="usage", name=f"{cwb.CALL_WALL_BOUND_EVENT_PREFIX}9000:16384"),
        replace(events[2], kind="limit", name="deadline"),
        replace(events[2], kind="terminal", name="timeout"),
    ]
    forged = _with_events(result, [*events[:3], request, *stop])
    wall = UsageCostBounds(
        (
            *[s for s in result.usage.cost_bounds.segments
              if s.policy == EXACT_COST_BOUND_POLICY],
            replace(
                result.usage.cost_bounds.segments[-1],
                input_tokens=0, output_tokens=0, lower_bound_usd=0.0,
                upper_bound_usd=0.1, policy=CALL_WALL_BOUND_POLICY,
            ),
        ),
        True,
    )

    assert cwb.call_wall_bounds_replay_refusal(forged.execution_trace, wall) == (
        "retry_in_trace"
    )
