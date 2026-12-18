# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The single call's one model call runs to its role's wall.

The single-call mode gives the implementer role one call for the whole
task. That call is bounded by the role's wall instead of the per-call wall
every cascade call keeps. The per-call wall becomes the bound of each
request of the call: a request that gets no answer still ends the call at
it, and near the end of the role's wall a request gets the time left. The
attempts of one request share that bound: a retry, and the wait before it,
get only what is left of it; a served reply clears it (on a session, each
message or event but the start message counts it again). The single
call's proxy enters the block from its ledger; a cascade call, with the same
role name, never does from a ledger (the tier enters it only for a slice's
first call when its caller passes a main-call wall; see
``test_cascade_main_call_role_wall.py``). Every stop still restores the
workspace.

Clients and sessions are scripted; nothing goes out.
"""

from __future__ import annotations

import ast
import asyncio
import hashlib
import os
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    BackendPolicy,
    BudgetExhausted,
    ExecutionCompleteness,
    Invocation,
    InvocationResult,
    MaxTurnsExceeded,
    TransportError,
    Usage,
    UsagePricingEvidence,
    UsagePricingSegment,
)
from crucible.backends import openai_compat
from crucible.backends.openai_compat import OpenAIBackend

from tests.test_backends_openai_compat import _CutToolSet, _patch_reply

_PER_CALL = 2700.0
_ROLE = 10_800.0
_START = 1000.0
_REQUEST = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
_MODEL = "made-up-model"


@pytest.fixture(autouse=True)
def _zero_priced_models(monkeypatch, tmp_path_factory):
    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path_factory.mktemp("pricing") / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n"
        f"{_MODEL}:\n  input_per_mtok: 0\n  output_per_mtok: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


def _rule():
    from crucible.backends import call_wall

    return call_wall


# ---------- the rule ----------


def test_outside_the_block_the_per_call_wall_stands():
    rule = _rule()
    assert rule.call_wall(_PER_CALL, invocation_policy=None) == (_PER_CALL, None)
    assert rule._ROLE_WALL.get() is None


def test_inside_the_block_the_role_wall_bounds_the_call_and_each_request():
    rule = _rule()
    with rule.role_call_wall(_ROLE):
        assert rule.call_wall(_PER_CALL, invocation_policy=None) == (
            _ROLE, _PER_CALL,
        )
        # A route's own per-call wall becomes the request bound.
        assert rule.call_wall(1000.0, invocation_policy=None) == (_ROLE, 1000.0)
        # A longer per-call wall is never shortened; no wall stays no wall.
        assert rule.call_wall(20_000.0, invocation_policy=None) == (
            20_000.0, None,
        )
        assert rule.call_wall(None, invocation_policy=None) == (None, None)
        # An Invocation's own policy (an invocation-limit clamp is one)
        # keeps deciding the wall.
        assert rule.call_wall(
            3600.0, invocation_policy=object(),
        ) == (3600.0, None)
    assert rule._ROLE_WALL.get() is None


@pytest.mark.parametrize("seconds", [0, -1.0, float("inf"), float("nan"), True])
def test_the_block_refuses_a_wall_that_is_not_finite_and_positive(seconds):
    rule = _rule()
    with pytest.raises(ValueError):
        with rule.role_call_wall(seconds):
            pass


# ---------- the OpenAI-compatible adapter ----------


def _play_openai(
    monkeypatch,
    *,
    step: float,
    silent_after: float | None = None,
    role_wall: float | None = None,
    route_wall: float | None = None,
    policy: BackendPolicy | None = None,
):
    """Play one tool-loop call on a virtual clock.

    Each answered request takes ``step`` seconds and asks for one write. A
    request sent at or after ``silent_after`` seconds is never answered: the
    client gives up at its timeout. Returns the result, the time the call
    took and each request's (send time, timeout).
    """

    clock = {"now": _START}
    sent: list[tuple[float, float]] = []
    kwargs = {} if route_wall is None else {"timeout_seconds": route_wall}
    backend = OpenAIBackend(model="x", capability="workspace_write", **kwargs)
    backend.attach_toolset(_CutToolSet())

    def _create(**request):
        timeout = request["timeout"]
        elapsed = clock["now"] - _START
        sent.append((elapsed, timeout))
        silent = silent_after is not None and elapsed >= silent_after
        if silent or step > timeout:
            clock["now"] += timeout
            raise openai.APITimeoutError(request=_REQUEST)
        clock["now"] += step
        return _patch_reply(f"c{len(sent)}")

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    invocation = Invocation(
        system="s", user="u", tools=None, max_turns=100_000, budget_usd=None,
        policy=policy,
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            "crucible.backends.openai_compat.time.monotonic",
            lambda: clock["now"],
        )
        patch.setattr(
            "crucible.backends.openai_compat.time.sleep",
            lambda delay: clock.__setitem__("now", clock["now"] + delay),
        )
        if role_wall is None:
            result = backend.invoke(invocation)
        else:
            with _rule().role_call_wall(role_wall):
                result = backend.invoke(invocation)
    return result, clock["now"] - _START, sent


def _assert_wall_stop(result) -> None:
    assert result.stop_reason == "timeout"
    assert isinstance(result.error, TransportError)
    assert result.error.retriable is False


def test_a_working_loop_outside_the_block_ends_at_the_per_call_wall(monkeypatch):
    result, elapsed, sent = _play_openai(monkeypatch, step=25.0)

    _assert_wall_stop(result)
    assert elapsed == pytest.approx(_PER_CALL)
    assert len(sent) == 108
    for at, timeout in sent:
        assert timeout == pytest.approx(_PER_CALL - at)


def test_a_working_loop_in_the_block_runs_to_the_role_wall(monkeypatch):
    result, elapsed, sent = _play_openai(monkeypatch, step=25.0, role_wall=_ROLE)

    _assert_wall_stop(result)
    # Not ended at the per-call wall: ended at the role's wall.
    assert elapsed == pytest.approx(_ROLE)
    assert len(sent) == 432
    for at, timeout in sent:
        assert timeout == pytest.approx(min(_PER_CALL, _ROLE - at))
    # Near the end of the wall a request gets the time left, not 2,700 s.
    assert sent[0][1] == pytest.approx(_PER_CALL)
    assert sent[-1][1] == pytest.approx(25.0)
    assert any(timeout < _PER_CALL - 1.0 for _at, timeout in sent)


def test_a_silent_request_in_the_block_ends_the_call_at_the_request_bound(
    monkeypatch,
):
    result, elapsed, sent = _play_openai(
        monkeypatch, step=25.0, silent_after=0.0, role_wall=_ROLE,
    )

    _assert_wall_stop(result)
    assert elapsed == pytest.approx(_PER_CALL)
    # One request, not retried: silence is not given the role's wall.
    assert sent == [(0.0, pytest.approx(_PER_CALL))]


def test_silence_after_work_ends_the_call_one_request_bound_later(monkeypatch):
    result, elapsed, sent = _play_openai(
        monkeypatch, step=25.0, silent_after=5000.0, role_wall=_ROLE,
    )

    _assert_wall_stop(result)
    assert elapsed == pytest.approx(5000.0 + _PER_CALL)
    assert sent[-1] == (pytest.approx(5000.0), pytest.approx(_PER_CALL))
    assert len(sent) == 201


def test_a_route_wall_becomes_the_request_bound_in_the_block(monkeypatch):
    result, elapsed, sent = _play_openai(
        monkeypatch, step=25.0, silent_after=100.0, role_wall=_ROLE,
        route_wall=1000.0,
    )

    _assert_wall_stop(result)
    assert sent[0][1] == pytest.approx(1000.0)
    assert elapsed == pytest.approx(100.0 + 1000.0)


def test_an_invocation_policy_keeps_its_wall_in_the_block(monkeypatch):
    policy = BackendPolicy(
        retry_budget=3,
        timeout_seconds=3600.0,
        on_cancellation="convert_to_backend_error",
        on_max_turns="raise",
    )
    result, elapsed, sent = _play_openai(
        monkeypatch, step=25.0, role_wall=_ROLE, policy=policy,
    )

    _assert_wall_stop(result)
    assert elapsed == pytest.approx(3600.0)
    assert sent[0][1] == pytest.approx(3600.0)


def test_a_single_shot_request_keeps_its_own_bound_in_the_block(monkeypatch):
    backend = OpenAIBackend(model="x")
    sent: list[float] = []

    def _create(**request):
        sent.append(request["timeout"])
        return SimpleNamespace(
            id="request-1",
            model="x",
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content="ok",
                    tool_calls=None,
                    reasoning_content=None,
                    provider_specific_fields=None,
                ),
                finish_reason="stop",
            )],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    with _rule().role_call_wall(_ROLE):
        result = backend.invoke(Invocation(
            system="s", user="u", tools=None, max_turns=1, budget_usd=None,
        ))

    assert result.error is None
    assert sent == [pytest.approx(
        openai_compat._single_shot_request_bound(backend._max_tokens)
    )]


# ---------- one request's attempts share one bound ----------


def _server_error() -> Exception:
    return openai.InternalServerError(
        "made-up server error",
        response=httpx.Response(500, request=_REQUEST),
        body=None,
    )


def _connection_lost() -> Exception:
    return openai.APIConnectionError(request=_REQUEST)


def _rate_limited() -> Exception:
    return openai.RateLimitError(
        "made-up refusal",
        response=httpx.Response(429, request=_REQUEST),
        body=None,
    )


_FAULTS = {
    "server_error": _server_error,
    "transport_loss": _connection_lost,
    "rate_limit": _rate_limited,
}


def _play_scripted(
    monkeypatch,
    answer,
    *,
    role_wall: float | None = None,
    route_wall: float | None = None,
):
    """Play one tool-loop call whose requests ``answer`` scripts.

    ``answer(number, elapsed, timeout)`` returns ``(seconds, fault)``: the
    request takes ``seconds`` and then fails with ``fault`` (an exception)
    or, when ``fault`` is None, is served. A request that would take its
    whole timeout or longer is given up by the client at its timeout.
    Returns the result, the time the call took and each request's (send
    time, timeout).
    """

    clock = {"now": _START}
    sent: list[tuple[float, float]] = []
    kwargs = {} if route_wall is None else {"timeout_seconds": route_wall}
    backend = OpenAIBackend(model="x", capability="workspace_write", **kwargs)
    backend.attach_toolset(_CutToolSet())

    def _create(**request):
        timeout = request["timeout"]
        elapsed = clock["now"] - _START
        sent.append((elapsed, timeout))
        seconds, fault = answer(len(sent), elapsed, timeout)
        if seconds >= timeout:
            clock["now"] += timeout
            raise openai.APITimeoutError(request=_REQUEST)
        clock["now"] += seconds
        if fault is not None:
            raise fault
        return _patch_reply(f"c{len(sent)}")

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    invocation = Invocation(
        system="s", user="u", tools=None, max_turns=100_000, budget_usd=None,
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            "crucible.backends.openai_compat.time.monotonic",
            lambda: clock["now"],
        )
        patch.setattr(
            "crucible.backends.openai_compat.time.sleep",
            lambda delay: clock.__setitem__("now", clock["now"] + delay),
        )
        if role_wall is None:
            result = backend.invoke(invocation)
        else:
            with _rule().role_call_wall(role_wall):
                result = backend.invoke(invocation)
    return result, clock["now"] - _START, sent


def _fails_near_its_end(fault: str, margin: float):
    """Every attempt fails ``margin`` seconds before its timeout runs out."""

    def answer(_number, _elapsed, timeout):
        if timeout <= margin:
            return timeout, None
        return timeout - margin, _FAULTS[fault]()

    return answer


def _trace(result) -> list[tuple[str, str | None]]:
    return [(event.kind, event.name) for event in result.execution_trace.events]


@pytest.mark.parametrize("fault", ["server_error", "transport_loss"])
def test_retried_errors_near_the_bound_end_the_call_one_bound_after_the_first_send(
    monkeypatch, fault,
):
    result, elapsed, sent = _play_scripted(
        monkeypatch, _fails_near_its_end(fault, 10.0), role_wall=_ROLE,
    )

    _assert_wall_stop(result)
    # Without a shared bound each retry got a fresh 2,700 s: about 8,000 s
    # with nothing served.
    assert elapsed <= _PER_CALL + 1e-6
    assert sent[0] == (0.0, pytest.approx(_PER_CALL))
    # The retry got only what was left of the first send's bound.
    assert len(sent) == 2
    assert sent[1][0] + sent[1][1] == pytest.approx(_PER_CALL)


def test_rate_limit_waits_count_against_the_request_bound(monkeypatch):
    result, elapsed, sent = _play_scripted(
        monkeypatch, _fails_near_its_end("rate_limit", 2.0), role_wall=_ROLE,
    )

    _assert_wall_stop(result)
    # The first 429 came 2 s before the bound; its wait ran into the bound.
    assert elapsed == pytest.approx(_PER_CALL)
    assert len(sent) == 1


@pytest.mark.parametrize("fault", ["server_error", "transport_loss"])
def test_a_stop_between_attempts_settles_like_the_wall_stop(monkeypatch, fault):
    # Each attempt fails half a second before its timeout; the backoff runs
    # past the end of the bound. Outside the block the per-call wall ends
    # the same call at the same moment.
    in_block, in_block_elapsed, in_block_sent = _play_scripted(
        monkeypatch, _fails_near_its_end(fault, 0.5), role_wall=_ROLE,
    )
    at_wall, at_wall_elapsed, at_wall_sent = _play_scripted(
        monkeypatch, _fails_near_its_end(fault, 0.5),
    )

    _assert_wall_stop(in_block)
    _assert_wall_stop(at_wall)
    assert in_block_elapsed == pytest.approx(_PER_CALL)
    assert at_wall_elapsed == pytest.approx(_PER_CALL)
    assert len(in_block_sent) == len(at_wall_sent) == 1
    # The same books: the discarded attempt booked at its bound, the retry
    # event, the stop; no call-wall bound record; usage incomplete.
    assert _trace(in_block) == _trace(at_wall)
    booked = [
        name for kind, name in _trace(in_block)
        if kind == "usage" and name is not None
    ]
    prefix = {
        "server_error": "server_error_bound:",
        "transport_loss": "transport_loss_bound:",
    }[fault]
    assert len(booked) == 1 and booked[0].startswith(prefix)
    assert not any(name.startswith("call_wall_bound:") for name in booked)
    assert _trace(in_block)[-2:] == [("limit", "deadline"), ("terminal", "timeout")]
    assert in_block.completeness == at_wall.completeness
    assert in_block.completeness.token_usage_complete is False
    assert in_block.usage == at_wall.usage
    assert in_block.error.message == at_wall.error.message


def test_a_fast_error_then_a_served_retry_goes_on(monkeypatch):
    def answer(number, elapsed, _timeout):
        if number == 1:
            return 5.0, _server_error()
        if elapsed >= 5000.0:
            return float("inf"), None
        return 25.0, None

    result, elapsed, sent = _play_scripted(monkeypatch, answer, role_wall=_ROLE)

    _assert_wall_stop(result)
    # The retry got what was left of the first send's bound ...
    assert sent[1][0] + sent[1][1] == pytest.approx(_PER_CALL)
    assert sent[1][1] < _PER_CALL - 5.0
    # ... and once served the next request has its whole bound again.
    assert sent[2][1] == pytest.approx(_PER_CALL)
    # The call went on until a request went unanswered, one bound later.
    assert sent[-1][0] >= 5000.0
    assert elapsed == pytest.approx(sent[-1][0] + _PER_CALL)


def test_a_working_loop_with_an_early_error_runs_to_the_role_wall(monkeypatch):
    def answer(number, _elapsed, _timeout):
        if number == 1:
            return 5.0, _server_error()
        return 25.0, None

    result, elapsed, sent = _play_scripted(monkeypatch, answer, role_wall=_ROLE)

    _assert_wall_stop(result)
    assert elapsed == pytest.approx(_ROLE)
    assert sent[1][0] + sent[1][1] == pytest.approx(_PER_CALL)
    for at, timeout in sent[2:]:
        assert timeout == pytest.approx(min(_PER_CALL, _ROLE - at))


def test_outside_the_block_each_retry_still_gets_the_remaining_wall(monkeypatch):
    result, elapsed, sent = _play_scripted(
        monkeypatch, _fails_near_its_end("server_error", 10.0),
        route_wall=9000.0,
    )

    _assert_wall_stop(result)
    assert elapsed == pytest.approx(9000.0)
    assert len(sent) == 2
    for at, timeout in sent:
        assert timeout == pytest.approx(9000.0 - at)


# ---------- the Claude session adapter ----------


def _play_claude(monkeypatch, messages, *, role_wall: float | None):
    """Run one session call whose per-call wall is 0.5 s of real time."""

    import claude_agent_sdk

    from crucible.backends import claude

    monkeypatch.setattr(
        claude,
        "_DEFAULT_POLICY",
        replace(claude._DEFAULT_POLICY, timeout_seconds=0.5),
    )
    monkeypatch.setattr(claude_agent_sdk, "query", messages)
    backend = claude.ClaudeBackend(model=_MODEL)
    invocation = Invocation(
        system="s", user="u", tools=None, max_turns=10, budget_usd=1.0,
    )
    started = time.monotonic()
    if role_wall is None:
        result = asyncio.run(backend._invoke_with_retries(invocation))
    else:
        with _rule().role_call_wall(role_wall):
            result = asyncio.run(backend._invoke_with_retries(invocation))
    return result, time.monotonic() - started


def _session_messages(*, silent_after: int | None):
    from claude_agent_sdk.types import AssistantMessage, TextBlock

    async def _query(*, prompt, options, **_kwargs):  # noqa: ARG001
        count = 0
        while True:
            if silent_after is not None and count >= silent_after:
                await asyncio.sleep(60)
            await asyncio.sleep(0.1)
            count += 1
            yield AssistantMessage(
                content=[TextBlock(text="working")], model=_MODEL,
            )

    return _query


def test_a_working_session_outside_the_block_ends_at_the_per_call_wall(
    monkeypatch,
):
    result, elapsed = _play_claude(
        monkeypatch, _session_messages(silent_after=None), role_wall=None,
    )

    assert result.stop_reason == "timeout"
    assert result.error.retriable is False
    assert elapsed < 1.5


def test_a_working_session_in_the_block_runs_to_the_role_wall(monkeypatch):
    result, elapsed = _play_claude(
        monkeypatch, _session_messages(silent_after=None), role_wall=2.0,
    )

    assert result.stop_reason == "timeout"
    assert result.error.retriable is False
    assert elapsed >= 1.9


def test_a_silent_session_in_the_block_ends_at_the_request_bound(monkeypatch):
    result, elapsed = _play_claude(
        monkeypatch, _session_messages(silent_after=2), role_wall=5.0,
    )

    assert result.stop_reason == "timeout"
    assert result.error.retriable is False
    # Two messages (0.2 s), then 0.5 s of silence: far below the role wall.
    assert elapsed < 2.0


def _session_result(backend_name: str, *, error=None) -> InvocationResult:
    return InvocationResult(
        final_message="done" if error is None else "",
        transcript=(),
        usage=Usage(input_tokens=3, output_tokens=2, cost_usd=0.0),
        stop_reason="end_turn" if error is None else "error",
        error=error,
        completeness=ExecutionCompleteness(
            token_usage_complete=True,
            cost_complete=True,
            terminal_complete=True,
            trace_complete=True,
        ),
        execution_trace=BackendExecutionTrace(
            backend=backend_name,
            requested_model=_MODEL,
            events=(
                BackendExecutionEvent(sequence=0, kind="request", name="physical"),
                BackendExecutionEvent(sequence=1, kind="usage", name="complete"),
                BackendExecutionEvent(sequence=2, kind="terminal", name="end_turn"),
            ),
        ),
        pricing_evidence=UsagePricingEvidence(
            segments=(UsagePricingSegment(
                input_tokens=3, output_tokens=2,
                cache_creation_tokens=0, cache_read_tokens=0, cost_usd=0.0,
            ),),
            complete=True,
        ),
    )


def _transient_fault() -> TransportError:
    return TransportError(message="made-up transient fault", retriable=True)


def _claude_backend(monkeypatch, per_call: float):
    from crucible.backends import claude

    monkeypatch.setattr(
        claude,
        "_DEFAULT_POLICY",
        replace(claude._DEFAULT_POLICY, timeout_seconds=per_call),
    )
    return claude.ClaudeBackend(model=_MODEL)


def test_a_session_retry_gets_only_what_is_left_of_the_message_bound(
    monkeypatch,
):
    from claude_agent_sdk.types import AssistantMessage, SystemMessage, TextBlock

    from crucible.backends import claude

    backend = _claude_backend(monkeypatch, 0.4)
    attempts: list[object] = []

    async def _script():
        yield SystemMessage(subtype="init", data={"session_id": "s-1"})
        await asyncio.sleep(0.1)
        yield AssistantMessage(content=[TextBlock(text="working")], model=_MODEL)
        await asyncio.sleep(0.2)

    async def _attempt(*_args, **kwargs):
        bound = kwargs.get("request_bound")
        attempts.append(bound)
        if len(attempts) > 1:
            return _session_result("claude")
        messages = (
            _script() if bound is None
            else claude._messages_with_idle_bound(_script(), bound)
        )
        async for _message in messages:
            pass
        return _session_result("claude", error=_transient_fault())

    backend._invoke_once = _attempt  # type: ignore[assignment]  # noqa: SLF001
    invocation = Invocation(
        system="s", user="u", tools=None, max_turns=10, budget_usd=1.0,
    )
    started = time.monotonic()
    with _rule().role_call_wall(5.0):
        result = asyncio.run(backend._invoke_with_retries(invocation))
    elapsed = time.monotonic() - started

    # The last message came at 0.1 s; its bound ran out during the backoff
    # (at least 1 s), so no second session was started.
    assert len(attempts) == 1
    assert attempts[0] is not None
    assert result.stop_reason == "timeout"
    assert result.error.retriable is False
    assert "request bound" in result.error.message
    assert elapsed < 0.9


def test_a_session_retry_waits_only_for_what_is_left_of_the_message_bound(
    monkeypatch,
):
    from claude_agent_sdk.types import AssistantMessage, SystemMessage, TextBlock

    from crucible.backends import claude

    backend = _claude_backend(monkeypatch, 3.0)
    attempts: list[object] = []

    async def _first():
        yield SystemMessage(subtype="init", data={"session_id": "s-1"})
        await asyncio.sleep(0.1)
        yield AssistantMessage(content=[TextBlock(text="working")], model=_MODEL)

    async def _silent_retry():
        yield SystemMessage(subtype="init", data={"session_id": "s-1"})
        await asyncio.sleep(30.0)
        yield AssistantMessage(content=[TextBlock(text="late")], model=_MODEL)

    async def _attempt(*_args, **kwargs):
        bound = kwargs.get("request_bound")
        attempts.append(bound)
        script = _first() if len(attempts) == 1 else _silent_retry()
        async for _message in claude._messages_with_idle_bound(script, bound):
            pass
        return _session_result("claude", error=_transient_fault())

    backend._invoke_once = _attempt  # type: ignore[assignment]  # noqa: SLF001
    invocation = Invocation(
        system="s", user="u", tools=None, max_turns=10, budget_usd=1.0,
    )
    started = time.monotonic()
    with _rule().role_call_wall(10.0):
        result = asyncio.run(backend._invoke_with_retries(invocation))
    elapsed = time.monotonic() - started

    # The retry ran (backoff 1 to 2 s), and its wait ended where the bound
    # counted from the last message (about 3.1 s) ends, not a whole bound
    # after the retry's start (4 s or later).
    assert len(attempts) == 2
    assert attempts[0] is attempts[1]
    assert result.stop_reason == "timeout"
    assert "request bound" in result.error.message
    assert elapsed < 3.8


def test_a_codex_retry_waits_only_for_what_is_left_of_the_turn_bound():
    backend = _codex_backend(3.0)
    attempts: list[object] = []

    async def _turn(*_args, **kwargs):
        bound = kwargs.get("request_bound")
        attempts.append(bound)
        if len(attempts) == 1:
            await _turn_events(bound, [("item/agentMessage/delta", 0.1)])
            return _codex_result(backend, error=_transient_fault())
        await asyncio.sleep(30.0)
        return _codex_result(backend)

    backend._invoke_once = _turn  # type: ignore[assignment]  # noqa: SLF001
    started = time.monotonic()
    with _rule().role_call_wall(10.0):
        result = backend.invoke(_codex_invocation())
    elapsed = time.monotonic() - started

    assert len(attempts) == 2
    assert attempts[0] is attempts[1]
    assert result.stop_reason == "timeout"
    assert "request bound" in result.error.message
    assert elapsed < 3.8


def test_a_session_start_message_does_not_restart_the_message_bound():
    from claude_agent_sdk.types import AssistantMessage, SystemMessage, TextBlock

    from crucible.backends import claude

    bound = _rule().RequestBound(0.3)
    bound.restart()

    async def _late_start():
        await asyncio.sleep(0.2)
        yield SystemMessage(subtype="init", data={"session_id": "s-2"})
        await asyncio.sleep(0.2)
        yield AssistantMessage(content=[TextBlock(text="late")], model=_MODEL)

    async def _drain():
        received = []
        async for message in claude._messages_with_idle_bound(
            _late_start(), bound,
        ):
            received.append(type(message).__name__)
        return received

    started = time.monotonic()
    with pytest.raises(claude._MessageWaitBoundExceeded):
        asyncio.run(_drain())
    # Counted from before the start message: 0.3 s, not 0.2 + 0.3 s.
    assert time.monotonic() - started < 0.45


def test_the_message_bound_stop_is_named(monkeypatch):
    result, _elapsed = _play_claude(
        monkeypatch, _session_messages(silent_after=1), role_wall=5.0,
    )

    assert result.stop_reason == "timeout"
    assert result.error.retriable is False
    assert "request bound" in result.error.message
    assert "wall" not in result.error.message


def test_a_session_outside_the_block_gets_no_shared_bound(monkeypatch):
    backend = _claude_backend(monkeypatch, 0.4)
    seen: list[dict] = []

    async def _attempt(*_args, **kwargs):
        seen.append(dict(kwargs))
        return _session_result("claude")

    backend._invoke_once = _attempt  # type: ignore[assignment]  # noqa: SLF001
    result = asyncio.run(backend._invoke_with_retries(Invocation(
        system="s", user="u", tools=None, max_turns=10, budget_usd=1.0,
    )))

    assert result.error is None
    assert len(seen) == 1
    assert "request_bound" not in seen[0]


# ---------- the Codex session adapter ----------


async def _turn_events(bound, script) -> None:
    """Deliver ``(method, delay)`` events through the adapter's capture."""

    from crucible.backends import codex

    client = SimpleNamespace(_apply_event_to_session=lambda _session, _event: None)
    if bound is not None:
        codex._install_codex_event_capture(client, [], on_event=bound.restart)
    for method, delay in script:
        await asyncio.sleep(delay)
        client._apply_event_to_session(  # noqa: SLF001
            SimpleNamespace(), {"method": method, "params": {}},
        )


def _codex_result(backend, *, error=None) -> InvocationResult:
    return InvocationResult(
        final_message="done" if error is None else "",
        transcript=(),
        usage=Usage(input_tokens=3, output_tokens=2, cost_usd=0.0),
        stop_reason="end_turn" if error is None else "error",
        error=error,
        completeness=ExecutionCompleteness(
            token_usage_complete=True,
            cost_complete=True,
            terminal_complete=True,
            trace_complete=True,
        ),
        execution_trace=BackendExecutionTrace(
            backend="codex",
            requested_model=backend.model,
            events=(
                BackendExecutionEvent(sequence=0, kind="request", name="physical"),
                BackendExecutionEvent(sequence=1, kind="usage", name="complete"),
                BackendExecutionEvent(sequence=2, kind="terminal", name="end_turn"),
            ),
        ),
        pricing_evidence=UsagePricingEvidence(
            segments=(UsagePricingSegment(
                input_tokens=3, output_tokens=2,
                cache_creation_tokens=0, cache_read_tokens=0, cost_usd=0.0,
            ),),
            complete=True,
        ),
    )


def _codex_invocation() -> Invocation:
    return Invocation(
        system="s", user="u", tools=None, max_turns=2, budget_usd=1.0,
    )


@pytest.mark.parametrize("role_wall", [None, 2.0])
def test_a_codex_call_in_the_block_runs_past_the_per_call_wall(role_wall):
    from crucible.backends.codex import CodexBackend

    backend = CodexBackend()
    backend._default_policy = replace(backend._default_policy, timeout_seconds=0.3)

    async def _slow_turn(*_args, **kwargs):
        # A turn that keeps sending events (one each 0.1 s) for 0.6 s.
        await _turn_events(
            kwargs.get("request_bound"), [("item/agentMessage/delta", 0.1)] * 6,
        )
        return _codex_result(backend)

    backend._invoke_once = _slow_turn  # type: ignore[assignment]  # noqa: SLF001
    if role_wall is None:
        result = backend.invoke(_codex_invocation())
        assert result.stop_reason == "timeout"
    else:
        with _rule().role_call_wall(role_wall):
            result = backend.invoke(_codex_invocation())
        assert result.error is None
        assert result.final_message == "done"


@pytest.mark.parametrize("in_block", [False, True])
def test_a_silent_codex_turn_is_not_retried_in_the_block(monkeypatch, in_block):
    from crucible.backends.codex import CodexBackend

    backend = CodexBackend()
    attempts = 0

    async def _turn(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return _codex_result(backend, error=TransportError(
                message="CodexTurnInactiveError: turn became inactive for 1800.0s",
                retriable=True,
            ))
        return _codex_result(backend)

    async def _no_sleep(_seconds):
        return None

    backend._invoke_once = _turn  # type: ignore[assignment]  # noqa: SLF001
    monkeypatch.setattr("crucible.backends.codex.asyncio.sleep", _no_sleep)
    if in_block:
        with _rule().role_call_wall(_ROLE):
            result = backend.invoke(_codex_invocation())
        assert attempts == 1
        assert result.error is not None
        assert result.error.retriable is False
        assert "silent turn" in result.error.message
    else:
        result = backend.invoke(_codex_invocation())
        assert attempts == 2
        assert result.error is None


def _codex_backend(per_call: float):
    from crucible.backends.codex import CodexBackend

    backend = CodexBackend()
    backend._default_policy = replace(
        backend._default_policy, timeout_seconds=per_call,
    )
    return backend


def test_a_codex_retry_gets_only_what_is_left_of_the_turn_bound():
    backend = _codex_backend(0.4)
    attempts: list[object] = []

    async def _turn(*_args, **kwargs):
        bound = kwargs.get("request_bound")
        attempts.append(bound)
        if len(attempts) > 1:
            return _codex_result(backend)
        # The session's start event does not restart the bound; the next
        # event (at 0.1 s) does. The attempt then fails at 0.3 s.
        await _turn_events(
            bound, [("thread/started", 0.0), ("item/agentMessage/delta", 0.1)],
        )
        await asyncio.sleep(0.2)
        return _codex_result(backend, error=_transient_fault())

    backend._invoke_once = _turn  # type: ignore[assignment]  # noqa: SLF001
    started = time.monotonic()
    with _rule().role_call_wall(5.0):
        result = backend.invoke(_codex_invocation())
    elapsed = time.monotonic() - started

    assert len(attempts) == 1
    assert attempts[0] is not None
    assert result.stop_reason == "timeout"
    assert result.error.retriable is False
    assert "request bound" in result.error.message
    assert elapsed < 0.9


def test_a_codex_attempt_with_no_event_ends_at_the_turn_bound():
    backend = _codex_backend(0.3)
    attempts = 0

    async def _quiet_turn(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(5.0)
        return _codex_result(backend)

    backend._invoke_once = _quiet_turn  # type: ignore[assignment]  # noqa: SLF001
    started = time.monotonic()
    with _rule().role_call_wall(3.0):
        result = backend.invoke(_codex_invocation())
    elapsed = time.monotonic() - started

    assert attempts == 1
    assert result.stop_reason == "timeout"
    assert result.error.retriable is False
    assert "request bound" in result.error.message
    assert elapsed < 1.0


@pytest.mark.parametrize("case", ["outside_the_block", "official_transport"])
def test_a_codex_call_without_a_turn_bound_gets_no_shared_bound(case):
    backend = _codex_backend(30.0)
    if case == "official_transport":
        backend.transport = "official_sdk"
    seen: list[dict] = []

    async def _turn(*_args, **kwargs):
        seen.append(dict(kwargs))
        return _codex_result(backend)

    backend._invoke_once = _turn  # type: ignore[assignment]  # noqa: SLF001
    if case == "outside_the_block":
        result = backend.invoke(_codex_invocation())
    else:
        with _rule().role_call_wall(_ROLE):
            result = backend.invoke(_codex_invocation())

    assert result.error is None
    assert len(seen) == 1
    assert "request_bound" not in seen[0]


def test_a_codex_turn_inactivity_never_exceeds_the_request_bound():
    from crucible.backends import codex

    assert codex._turn_inactivity_timeout(None) == 1800.0
    assert codex._turn_inactivity_timeout(_PER_CALL) == 1800.0
    assert codex._turn_inactivity_timeout(1000.0) == 1000.0


def test_a_codex_transport_without_a_silent_turn_bound_keeps_its_wall():
    from crucible.backends.codex import CodexBackend

    policy = BackendPolicy(
        retry_budget=3, timeout_seconds=_PER_CALL,
        on_cancellation="convert_to_backend_error", on_max_turns="raise",
    )
    invocation = _codex_invocation()
    with _rule().role_call_wall(_ROLE):
        assert CodexBackend._call_wall(
            SimpleNamespace(transport="legacy_app_server"), invocation, policy,
        ) == (_ROLE, _PER_CALL)
        assert CodexBackend._call_wall(
            SimpleNamespace(transport="official_sdk"), invocation, policy,
        ) == (_PER_CALL, None)


# ---------- the single call's proxy enters the block; nothing else does ----------


def _ledger(max_calls: int):
    from crucible.workflows import deepswe
    from crucible.workflows._development_budget import DevelopmentBudgetLedger

    policy = deepswe._single_call_development_budget_policy(5.0)
    if max_calls != 1:
        policy = replace(
            policy, roles=(replace(policy.roles[0], max_calls=max_calls),),
        )
    return DevelopmentBudgetLedger(policy)


class _ProbeBackend:
    """Write one file, record the wall the call would get, then stop."""

    name = "role-wall-probe"
    model = "stub"

    def __init__(
        self, repo: Path, *, stop: str = "end_turn", played=None,
    ) -> None:
        self.repo = repo
        self.stop = stop
        # A result an adapter returned, handed back after the write.
        self.played = played
        self.toolset = None
        self.seen: list[tuple[float | None, float | None]] = []

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        self.toolset = toolset

    def close(self) -> None:
        pass

    def invoke(self, invocation):
        self.seen.append(
            _rule().call_wall(_PER_CALL, invocation_policy=invocation.policy)
        )
        written = self.toolset.dispatch("write_source", {
            "file_path": "allowed.py",
            "content": "after\n",
            "expected_sha256": hashlib.sha256(
                (self.repo / "allowed.py").read_bytes()
            ).hexdigest(),
        })
        assert written.startswith("OK:"), written
        if self.played is not None:
            return self.played
        error = {
            "end_turn": None,
            "timeout": TransportError(
                message="wall deadline", retriable=False,
            ),
            "max_turns": MaxTurnsExceeded(turns_used=7, turns_limit=7),
            "budget_exhausted": BudgetExhausted(spent_usd=5.5, limit_usd=5.0),
        }[self.stop]
        return InvocationResult(
            final_message="DONE" if error is None else "",
            transcript=(),
            usage=Usage(input_tokens=11, output_tokens=7, cost_usd=0.0),
            stop_reason=self.stop,
            error=error,
            completeness=ExecutionCompleteness(
                token_usage_complete=True,
                cost_complete=True,
                terminal_complete=True,
                trace_complete=True,
            ),
            execution_trace=BackendExecutionTrace(
                backend=self.name,
                requested_model=self.model,
                served_model=self.model,
                events=(BackendExecutionEvent(
                    sequence=0, kind="terminal", name=self.stop,
                ),),
            ),
        )


def _run_entry(
    tmp_path: Path, monkeypatch, *, ledger, stop: str = "end_turn", played=None,
):
    from tests.test_workflows_implement_transaction import (
        _entry_args,
        _patch_backend,
        _plan_less_directive,
        _plan_less_setup,
    )

    repo, corpus = _plan_less_setup(tmp_path)
    backend = _ProbeBackend(repo, stop=stop, played=played)
    _patch_backend(monkeypatch, backend)
    monkeypatch.chdir(tmp_path)

    from crucible.products.deepswe.prompts import DEEPSWE_SYSTEM_PROMPT
    from crucible.workflows import _outcome, deepswe
    from crucible.workflows import implement as implement_workflow

    kwargs = {}
    if ledger is not None:
        kwargs["development_budget_ledger"] = ledger
    parent = tmp_path / "parent-run"
    parent.mkdir()
    _outcome.begin_run(parent, workflow="deepswe")
    operation_id = deepswe._single_call_operation_id("task")
    with _outcome.child_operation(
        parent, operation_id=operation_id, workflow="implement",
    ):
        rc = implement_workflow.run_implement(
            _entry_args(corpus, slice_id="single-call"),
            cwd=repo,
            directive=_plan_less_directive(),
            system_prompt=DEEPSWE_SYSTEM_PROMPT,
            container_id="authoring-cid",
            read_call_limit=deepswe.SINGLE_CALL_READ_CALL_LIMIT,
            **kwargs,
        )
    assert _rule()._ROLE_WALL.get() is None
    return rc, repo, backend.seen


def test_the_single_call_runs_its_one_call_to_the_role_wall(
    tmp_path: Path, monkeypatch,
):
    from crucible.workflows import deepswe

    rc, repo, seen = _run_entry(tmp_path, monkeypatch, ledger=_ledger(1))

    assert rc == 0
    assert (repo / "allowed.py").read_text() == "after\n"
    role_wall = deepswe._single_call_development_budget_policy(5.0).roles[0]
    assert seen == [(role_wall.max_wall_seconds, _PER_CALL)]
    assert role_wall.max_wall_seconds == _ROLE


@pytest.mark.parametrize("ledger", ["none", "two_calls"])
def test_a_role_with_more_than_one_call_keeps_the_per_call_wall(
    tmp_path: Path, monkeypatch, ledger,
):
    rc, _repo, seen = _run_entry(
        tmp_path, monkeypatch,
        ledger=None if ledger == "none" else _ledger(2),
    )

    assert rc == 0
    assert seen == [(_PER_CALL, None)]


@pytest.mark.parametrize("stop", ["timeout", "max_turns", "budget_exhausted"])
def test_every_stop_of_the_single_call_still_restores_the_workspace(
    tmp_path: Path, monkeypatch, stop,
):
    rc, repo, seen = _run_entry(
        tmp_path, monkeypatch, ledger=_ledger(1), stop=stop,
    )

    assert rc != 0
    assert seen == [(_ROLE, _PER_CALL)]
    assert (repo / "allowed.py").read_text() == "before\n"


@pytest.mark.parametrize("fault", ["server_error", "transport_loss"])
def test_a_stop_between_attempts_still_restores_the_workspace(
    tmp_path: Path, monkeypatch, fault,
):
    played, _elapsed, _sent = _play_scripted(
        monkeypatch, _fails_near_its_end(fault, 0.5), role_wall=_ROLE,
    )
    _assert_wall_stop(played)

    rc, repo, seen = _run_entry(
        tmp_path, monkeypatch, ledger=_ledger(1), played=played,
    )

    assert rc != 0
    assert seen == [(_ROLE, _PER_CALL)]
    assert (repo / "allowed.py").read_text() == "before\n"


def test_the_cascade_proxy_never_enters_the_block():
    from crucible.workflows import tier as tier_workflow

    seen: list[tuple[float | None, float | None]] = []

    class _Probe:
        name = "probe"
        model = "probe-model"

        def invoke(self, invocation):
            seen.append(
                _rule().call_wall(_PER_CALL, invocation_policy=invocation.policy)
            )
            return _codex_result(self)

    class _Stack:
        def retain_terminal_precedence(self, _error) -> None:
            raise AssertionError("no mutation terminal is expected here")

    tier_workflow._MutationTerminalObservingBackend(
        _Probe(), _Stack(), output_limit_continuation=True,
    ).invoke(Invocation(
        system="s", user="u", tools=None, max_turns=30, budget_usd=None,
    ))

    assert seen == [(_PER_CALL, None)]


# ---------- where the block starts, and the recipe ----------


def _users_of(word: str) -> list[str]:
    from crucible.workflows import implement as implement_workflow

    root = Path(implement_workflow.__file__).resolve().parents[1]
    users = []
    for top in ("backends", "common", "products", "tools", "workflows"):
        for directory, subdirs, files in os.walk(root / top):
            subdirs[:] = [
                name for name in subdirs
                if not name.startswith(".") and name != "__pycache__"
            ]
            for name in files:
                path = Path(directory) / name
                if name.endswith(".py") and word in path.read_text(
                    encoding="utf-8"
                ):
                    users.append(path.relative_to(root).as_posix())
    return sorted(users)


def test_only_the_single_call_proxy_enters_the_block():
    from crucible.workflows import implement as implement_workflow

    # No other cascade workflow (breach, architect, deepswe) names it; the
    # tier enters it only for a slice's first call, from an explicit figure.
    assert _users_of("role_call_wall") == [
        "backends/call_wall.py",
        "workflows/implement.py",
        "workflows/tier.py",
    ]
    tree = ast.parse(
        Path(implement_workflow.__file__).read_text(encoding="utf-8")
    )
    entered = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.With)
        and any(
            isinstance(item.context_expr, ast.Call)
            and getattr(item.context_expr.func, "id", None) == "role_call_wall"
            for item in node.items
        )
    ]
    assert len(entered) == 1


def test_the_adapters_read_the_one_rule():
    assert _users_of("from .call_wall import RequestBound, call_wall") == [
        "backends/claude.py",
        "backends/codex.py",
        "backends/openai_compat.py",
    ]


def test_the_planning_recipe_names_none_of_the_rule_files():
    from crucible.workflows import _benchmark_planning

    for path in (
        "backends/call_wall.py",
        "backends/openai_compat.py",
        "backends/claude.py",
        "backends/codex.py",
        "workflows/implement.py",
    ):
        assert path not in _benchmark_planning._RECIPE_PATHS
