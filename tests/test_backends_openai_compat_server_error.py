# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Recovered server-error attempts of ``OpenAIBackend`` booked at their bound.

A retriable 500, 502, 503, 504 or 529 reply, or a 408 request-timeout reply,
that carries no usage, read from the reply itself, and recovered within the
adapter's own retry budget is attached to the served result as a typed bound
computed before the send; the completeness flags stay false. Every other
unknown keeps the call unbounded.
The client is stubbed and the clock is virtual: nothing sleeps and nothing
goes out.
"""

from __future__ import annotations

import copy
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import BackendPolicy, Invocation, MaxTurnsExceeded
from crucible.backends import openai_compat
from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import (
    EXACT_COST_BOUND_POLICY,
    SERVER_ERROR_BOUND_POLICY,
)
from crucible.backends.openai_compat import OpenAIBackend
from crucible.backends.pricing import pricing_for_model
from crucible.common.cost import CostAccumulator, CostLimitExceeded
from crucible.workflows._development_budget import DevelopmentBudgetLedger
from crucible.workflows._diagnostic_cost import call_accounting_covered

from .server_error_adapter_golden import (
    GOLDEN_PRICING_YAML,
    adapter_projections,
)
from .test_server_error_bound import (
    _Backend as _LedgerBackend,
    _invocation as _ledger_invocation,
    _ledger_policy,
)

MODEL = "example-priced-model"
_WALL = 3600.0


@pytest.fixture(autouse=True)
def _priced_model(monkeypatch, tmp_path):
    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        f"{MODEL}:\n  input_per_mtok: 2.0\n  output_per_mtok: 10.0\n"
        + GOLDEN_PRICING_YAML,
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


@pytest.fixture
def clock(monkeypatch):
    state = {"now": 1000.0}

    def _sleep(delay):
        state["now"] += delay

    monkeypatch.setattr(
        "crucible.backends.openai_compat.time.monotonic",
        lambda: state["now"],
    )
    monkeypatch.setattr("crucible.backends.openai_compat.time.sleep", _sleep)
    return state


class StatusError(Exception):
    """An SDK status error; ``reply`` says whether it carries the reply."""

    def __init__(self, status, *, reply=True, body=None):
        super().__init__(f"Error code: {status}")
        self.status_code = status
        if reply:
            self.response = SimpleNamespace(status_code=status, headers={})
        if body is not None:
            self.body = body


def _response(text, *, tool_calls=None, usage=(10, 20)):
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
            finish_reason="stop",
        )],
        usage=(
            None if usage is None
            else SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1])
        ),
    )


def _tool_round(usage=(10, 20)):
    return _response(
        "",
        usage=usage,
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


def _play(
    clock,
    script,
    *,
    tools=False,
    chat=False,
    max_turns=1,
    retry_budget=3,
    backend=None,
):
    """Play ``script``; return the result and each request as it was sent."""

    del clock
    backend = backend or OpenAIBackend(model=MODEL, capability="read_only")
    if tools:
        backend.attach_toolset(_ToolSet())
    steps = iter(script)
    sent = []

    def _create(**kwargs):
        sent.append(copy.deepcopy(kwargs))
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
        result = backend.chat_with_tools(
            invocation, _ToolSet(), retry_budget=retry_budget,
        )
    else:
        result = backend.invoke(invocation)
    assert next(steps, None) is None, "script not played to its end"
    return result, sent


def _bound_of(kwargs):
    n = seb.request_input_bound_tokens(kwargs)
    limit = kwargs["max_tokens"]
    upper = seb.request_upper_bound_usd(
        pricing_for_model(MODEL), input_bound_tokens=n, output_limit_tokens=limit,
    )
    return n, limit, upper


def _events(result):
    return [(e.kind, e.name) for e in result.execution_trace.events]


def _server_error_events(result):
    return [
        name for kind, name in _events(result)
        if kind == "usage" and name.startswith("server_error_bound:")
    ]


def _assert_bounded(result, expected):
    """``expected``: (status, N, L, upper) per lost attempt, in order."""

    assert result.completeness.token_usage_complete is False
    assert result.completeness.cost_complete is False
    assert result.pricing_evidence.complete is False
    bounds = result.usage.cost_bounds
    assert bounds is not None and bounds.coverage_complete is True
    assert bounds.covers(result.usage)
    lost = [s for s in bounds.segments if s.policy == SERVER_ERROR_BOUND_POLICY]
    assert [s.upper_bound_usd for s in lost] == pytest.approx(
        [upper for *_, upper in expected], rel=1e-12,
    )
    assert all(
        (s.input_tokens, s.output_tokens, s.lower_bound_usd) == (0, 0, 0.0)
        for s in lost
    )
    exact = [s for s in bounds.segments if s.policy == EXACT_COST_BOUND_POLICY]
    assert [(s.input_tokens, s.output_tokens, s.lower_bound_usd) for s in exact] == [
        (p.input_tokens, p.output_tokens, p.cost_usd)
        for p in result.pricing_evidence.segments
    ]
    assert _server_error_events(result) == [
        f"server_error_bound:{status}:{n}:{limit}" for status, n, limit, _ in expected
    ]
    events = _events(result)
    for index, (kind, name) in enumerate(events):
        if kind == "usage" and name.startswith("server_error_bound:"):
            assert events[index + 1][0] == "retry"
    # The bound replays against the trace and the price row (what the
    # budget ledger checks).
    assert call_accounting_covered(result, policy=None)


def _assert_unbounded(result):
    assert result.usage.cost_bounds is None
    assert result.completeness.token_usage_complete is False
    assert result.completeness.cost_complete is False
    assert not call_accounting_covered(result, policy=None)


def _assert_debited_range_not_rankable(result, uppers):
    """The bound is debited, reported as a range with its count, not rankable."""

    from crucible.workflows import deepswe as wf

    lower = result.usage.cost_usd
    excess = math.fsum(uppers)
    costs = CostAccumulator(max_cost_usd=1.0, server_error_admission=True)
    costs.record(
        role="critic", usage=result.usage, backend_name="openai_compat",
        model=MODEL, pricing_evidence=result.pricing_evidence,
    )
    assert costs.server_error_budget_covered
    assert costs.budget_cost_usd == pytest.approx(lower + excess)
    assert costs.remaining() == pytest.approx(1.0 - lower - excess)
    summary = costs.to_dict()
    assert summary["server_error_cost_bound"] == {
        "policy": SERVER_ERROR_BOUND_POLICY,
        "lost_attempts": len(uppers),
        "server_error_excess_usd": pytest.approx(excess),
        "cost_lower_usd": pytest.approx(lower),
        "cost_upper_usd": pytest.approx(lower + excess),
        "covered": True,
    }
    fields = wf._server_error_row_fields(summary, summary["total_usd"])
    assert fields == {
        "cost_bound_policy": SERVER_ERROR_BOUND_POLICY,
        "cost_upper_bound_usd": pytest.approx(summary["total_usd"] + excess),
        "server_error_lost_attempts": len(uppers),
        "rankable": False,
    }
    ledger = DevelopmentBudgetLedger(_ledger_policy())
    returned = ledger.wrap("critic", _LedgerBackend([result])).invoke(_ledger_invocation())
    # The ledger passes the result through unchanged (a forced finalization
    # keeps its own max-turns error).
    assert returned.error is result.error
    ledger_summary = ledger.to_summary()
    assert ledger_summary["authority_revoked"] is False
    assert ledger_summary["server_error_lost_attempts"] == len(uppers)
    assert ledger_summary["server_error_excess_usd"] == pytest.approx(round(excess, 6))


# ----------------------------------------------------------------------
# Single shot
# ----------------------------------------------------------------------


def test_single_shot_503_then_served_is_bounded_before_its_retry(clock):
    result, sent = _play(clock, [StatusError(503), _response("answer")])

    n, limit, upper = _bound_of(sent[0])
    assert limit == 16384
    _assert_bounded(result, [(503, n, limit, upper)])
    assert _events(result) == [
        ("request", "single_shot"),
        ("usage", f"server_error_bound:503:{n}:{limit}"),
        ("retry", "transport"),
        ("request", "single_shot"),
        ("usage", "complete"),
        ("terminal", "end_turn"),
    ]
    assert result.error is None
    assert result.final_message == "answer"
    assert result.usage.cost_usd == pytest.approx(10 * 2e-6 + 20 * 1e-5)
    assert result.usage.cost_bounds.upper_bound_usd == pytest.approx(
        result.usage.cost_usd + upper,
    )


@pytest.mark.parametrize("status", [500, 502, 504, 529])
def test_single_shot_each_server_error_status_is_bounded(clock, status):
    result, sent = _play(clock, [StatusError(status), _response("answer")])

    n, limit, upper = _bound_of(sent[0])
    _assert_bounded(result, [(status, n, limit, upper)])


def test_single_shot_two_server_errors_then_served_book_two_attempts(clock):
    result, sent = _play(
        clock, [StatusError(503), StatusError(502), _response("answer")],
    )

    first = _bound_of(sent[0])
    second = _bound_of(sent[1])
    _assert_bounded(result, [(503, *first), (502, *second)])


def test_a_server_error_reply_that_carries_usage_books_it_and_still_halts(clock):
    body = {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    result, _ = _play(clock, [StatusError(503, body=body), _response("answer")])

    _assert_unbounded(result)
    # The reported usage is booked as a priced segment beside the served one.
    assert result.usage.input_tokens == 17
    assert result.usage.output_tokens == 23
    assert [
        (s.input_tokens, s.output_tokens) for s in result.pricing_evidence.segments
    ] == [(7, 3), (10, 20)]
    assert result.usage.cost_usd == pytest.approx(17 * 2e-6 + 23 * 1e-5)
    assert result.pricing_evidence.complete is False
    assert _server_error_events(result) == []


def test_reported_usage_under_error_and_partial_usage_are_booked_unbounded(clock):
    nested = {"error": {"usage": {"prompt_tokens": 4}}}
    result, _ = _play(clock, [StatusError(500, body=nested), _response("answer")])

    _assert_unbounded(result)
    # Only one counter: its tokens are booked, without a priced segment.
    assert result.usage.input_tokens == 14
    assert [
        (s.input_tokens, s.output_tokens) for s in result.pricing_evidence.segments
    ] == [(10, 20)]


def test_unrecovered_server_error_with_usage_books_it_on_the_error_result(clock):
    body = {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    result, _ = _play(clock, [StatusError(503, body=body)], retry_budget=1)

    _assert_unbounded(result)
    assert result.error is not None and result.error.http_status == 503
    assert (result.usage.input_tokens, result.usage.output_tokens) == (7, 3)


def test_status_attribute_without_the_reply_is_not_bounded(clock):
    result, _ = _play(clock, [StatusError(503, reply=False), _response("answer")])

    _assert_unbounded(result)
    assert _server_error_events(result) == []


@pytest.mark.parametrize(
    "first",
    [
        pytest.param(ConnectionError("refused"), id="connection"),
        pytest.param(TimeoutError("slow"), id="timeout"),
        pytest.param(StatusError(409), id="409"),
    ],
)
def test_faults_that_are_not_the_sdk_send_failure_then_served_stay_unbounded(
    clock, first,
):
    result, _ = _play(clock, [first, _response("answer")])

    _assert_unbounded(result)
    assert _server_error_events(result) == []


def test_mixed_chain_server_error_then_connection_error_is_unbounded(clock):
    result, sent = _play(
        clock,
        [StatusError(503), ConnectionError("refused"), _response("answer")],
    )

    n, limit, _ = _bound_of(sent[0])
    _assert_unbounded(result)
    # A halting chain gains only the bound's event before its retry.
    assert _events(result) == [
        ("request", "single_shot"),
        ("usage", f"server_error_bound:503:{n}:{limit}"),
        ("retry", "transport"),
        ("request", "single_shot"),
        ("retry", "transport"),
        ("request", "single_shot"),
        ("usage", "complete"),
        ("terminal", "end_turn"),
    ]


@pytest.mark.parametrize("over", ["input", "output"])
def test_served_retry_above_the_bound_is_unbounded(clock, caplog, over):
    probe, sent = _play(clock, [StatusError(503), _response("answer")])
    n, limit, _ = _bound_of(sent[0])
    usage = (n + 1, 20) if over == "input" else (10, limit + 1)

    with caplog.at_level(logging.WARNING, logger=openai_compat.__name__):
        result, _ = _play(clock, [StatusError(503), _response("answer", usage=usage)])

    assert probe.usage.cost_bounds is not None
    _assert_unbounded(result)
    assert any("does not fit the attempt's bound" in r.message for r in caplog.records)


def test_served_retry_without_usage_is_unbounded(clock):
    result, _ = _play(clock, [StatusError(503), _response("answer", usage=None)])

    _assert_unbounded(result)


def test_server_error_then_empty_completion_then_served_is_unbounded(clock):
    result, _ = _play(
        clock, [StatusError(503), _response(""), _response("answer")],
    )

    _assert_unbounded(result)


def test_unrecovered_server_errors_end_unbounded_with_their_events(clock):
    result, sent = _play(clock, [StatusError(503)] * 3)

    n, limit, _ = _bound_of(sent[0])
    _assert_unbounded(result)
    assert result.error is not None and result.error.http_status == 503
    assert _events(result) == [
        ("request", "single_shot"),
        ("usage", f"server_error_bound:503:{n}:{limit}"),
        ("retry", "transport"),
        ("request", "single_shot"),
        ("usage", f"server_error_bound:503:{n}:{limit}"),
        ("retry", "transport"),
        ("request", "single_shot"),
        ("terminal", "error"),
    ]


def test_no_price_row_at_send_time_leaves_the_attempt_unbounded(clock, monkeypatch):
    def _no_row(model):
        raise ValueError("no price row")

    monkeypatch.setattr(seb, "pricing_for_model", _no_row)
    result, _ = _play(clock, [StatusError(503), _response("answer")])

    _assert_unbounded(result)
    assert _server_error_events(result) == []


def test_output_limit_that_is_not_an_integer_leaves_the_attempt_unbounded(clock):
    backend = OpenAIBackend(model=MODEL, capability="read_only")
    backend._max_tokens = 1.5
    result, _ = _play(
        clock, [StatusError(503), _response("answer")], backend=backend,
    )

    _assert_unbounded(result)


def test_a_server_error_raised_after_a_normal_return_is_not_bounded(clock):
    """The pending bound is cleared when the request returns normally."""

    class _Raising:
        id = "request-1"
        model = MODEL
        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=20)

        @property
        def choices(self):
            raise StatusError(503)

    result, _ = _play(clock, [_Raising(), _response("answer")])

    _assert_unbounded(result)
    assert _server_error_events(result) == []


def test_a_pending_bound_of_an_earlier_request_is_not_taken():
    control = openai_compat._InvocationControl(
        timeout_seconds=None, close_event=__import__("threading").Event(),
    )
    control.record("request", name="first")
    control.arm_server_error_bound(MODEL, {"model": MODEL, "max_tokens": 8}, 8)
    assert control.pending_server_error_bound is not None
    control.record("request", name="second")

    assert control.take_server_error_bound() is None
    assert control.pending_server_error_bound is None
    control.arm_server_error_bound(MODEL, {"model": MODEL, "max_tokens": 8}, 8)
    taken = control.take_server_error_bound()
    assert taken is not None and taken.request_sequence == 1


def test_a_tampered_bound_does_not_replay(clock):
    result, _ = _play(clock, [StatusError(503), _response("answer")])
    bounds = result.usage.cost_bounds
    segments = tuple(
        s if s.policy != SERVER_ERROR_BOUND_POLICY
        else type(s)(0, 0, 0, 0, 0.0, s.upper_bound_usd * 0.5, s.policy)
        for s in bounds.segments
    )
    from dataclasses import replace

    tampered = replace(
        result,
        usage=replace(result.usage, cost_bounds=type(bounds)(segments, True)),
    )

    assert call_accounting_covered(result, policy=None)
    assert not call_accounting_covered(tampered, policy=None)


# ----------------------------------------------------------------------
# Tool loop, forced finalization and the direct tool loop
# ----------------------------------------------------------------------


def test_tool_loop_server_error_mid_loop_then_served_is_bounded(clock):
    result, sent = _play(
        clock,
        [_tool_round(), StatusError(503), _response("DONE")],
        tools=True,
        max_turns=5,
    )

    n, limit, upper = _bound_of(sent[1])
    _assert_bounded(result, [(503, n, limit, upper)])
    # The lost attempt sits between the two served replies.
    assert [s.policy for s in result.usage.cost_bounds.segments] == [
        EXACT_COST_BOUND_POLICY, SERVER_ERROR_BOUND_POLICY, EXACT_COST_BOUND_POLICY,
    ]
    assert result.final_message == "DONE"


def test_tool_loop_served_reply_without_usage_beside_a_server_error(clock):
    result, _ = _play(
        clock,
        [_tool_round(usage=None), StatusError(503), _response("DONE")],
        tools=True,
        max_turns=5,
    )

    _assert_unbounded(result)


def test_tool_loop_mixed_chain_is_unbounded(clock):
    result, _ = _play(
        clock,
        [_tool_round(), StatusError(503), StatusError(409), _response("DONE")],
        tools=True,
        max_turns=5,
    )

    _assert_unbounded(result)


def test_tool_loop_503_then_408_then_served_books_both_bounds(clock):
    result, sent = _play(
        clock,
        [_tool_round(), StatusError(503), StatusError(408), _response("DONE")],
        tools=True,
        max_turns=5,
    )

    first, second = _bound_of(sent[1]), _bound_of(sent[2])
    _assert_bounded(result, [(503, *first), (408, *second)])
    _assert_debited_range_not_rankable(result, [first[2], second[2]])
    assert result.final_message == "DONE"


def test_tool_loop_server_error_with_usage_books_it_unbounded(clock):
    body = {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    result, _ = _play(
        clock,
        [_tool_round(), StatusError(503, body=body), _response("DONE")],
        tools=True,
        max_turns=5,
    )

    _assert_unbounded(result)
    assert [
        (s.input_tokens, s.output_tokens) for s in result.pricing_evidence.segments
    ] == [(10, 20), (7, 3), (10, 20)]


def test_tool_loop_final_create_failure_after_a_recovered_server_error(clock):
    result, _ = _play(
        clock,
        [
            _tool_round(), StatusError(503), _tool_round(),
            StatusError(400),
        ],
        tools=True,
        max_turns=5,
    )

    _assert_unbounded(result)
    assert result.error is not None and result.error.http_status == 400


def test_tool_loop_unclassified_error_after_a_server_error_raises(clock):
    class _Unknown(Exception):
        pass

    with pytest.raises(_Unknown):
        _play(
            clock,
            [_tool_round(), StatusError(503), _Unknown("contract")],
            tools=True,
            max_turns=5,
        )


def test_forced_finalization_server_error_then_served_is_bounded(clock):
    result, sent = _play(
        clock,
        [_tool_round(), StatusError(503), _response("forced answer")],
        tools=True,
        max_turns=1,
    )

    n, limit, upper = _bound_of(sent[1])
    _assert_bounded(result, [(503, n, limit, upper)])
    assert result.stop_reason == "max_turns"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert result.final_message == "forced answer"


def test_forced_finalization_failure_after_a_recovered_server_error(clock):
    result, _ = _play(
        clock,
        [_tool_round(), StatusError(503), _tool_round(), *[StatusError(503)] * 3],
        tools=True,
        max_turns=2,
    )

    _assert_unbounded(result)


def test_forced_finalization_server_error_with_usage_is_booked(clock):
    body = {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    result, _ = _play(
        clock,
        [_tool_round(), StatusError(503, body=body), _response("forced answer")],
        tools=True,
        max_turns=1,
    )

    _assert_unbounded(result)
    assert [
        (s.input_tokens, s.output_tokens) for s in result.pricing_evidence.segments
    ] == [(10, 20), (7, 3), (10, 20)]


def test_chat_with_tools_server_error_then_served_is_bounded(clock):
    result, sent = _play(
        clock,
        [_tool_round(), StatusError(529), _response("DONE")],
        chat=True,
        max_turns=5,
    )

    n, limit, upper = _bound_of(sent[1])
    assert limit == 16_000
    _assert_bounded(result, [(529, n, limit, upper)])


# ----------------------------------------------------------------------
# The opt-in continuation of a reply cut at its output limit
# ----------------------------------------------------------------------


def _cut(text="partial"):
    reply = _response(text)
    reply.choices[0].finish_reason = "length"
    return reply


def _play_continued(clock, script):
    with openai_compat.output_limit_continuation():
        return _play(clock, script, tools=True, max_turns=6)


def _request_names(result):
    return [name for kind, name in _events(result) if kind == "request"]


def _policies(result):
    return [s.policy for s in result.usage.cost_bounds.segments]


def test_continuation_server_error_after_a_cut_is_bounded_by_its_own_body(clock):
    result, sent = _play_continued(
        clock, [_cut(), StatusError(503), _response("DONE")],
    )

    assert _request_names(result)[1].startswith("output_limit_continuation_")
    n, limit, upper = _bound_of(sent[1])
    # The continuation carries the cut text and the nudge, so its own body
    # is larger than the first request's.
    assert n > seb.request_input_bound_tokens(sent[0])
    _assert_bounded(result, [(503, n, limit, upper)])
    assert _policies(result) == [
        EXACT_COST_BOUND_POLICY, SERVER_ERROR_BOUND_POLICY, EXACT_COST_BOUND_POLICY,
    ]
    assert result.final_message == "DONE"


def test_continuation_server_error_before_a_cut_is_booked_once(clock):
    result, sent = _play_continued(
        clock, [StatusError(503), _cut(), _response("DONE")],
    )

    assert _request_names(result)[2].startswith("output_limit_continuation_")
    n, limit, upper = _bound_of(sent[0])
    _assert_bounded(result, [(503, n, limit, upper)])
    # The cut reply is a served reply, booked exactly, never a lost attempt.
    assert _policies(result) == [
        SERVER_ERROR_BOUND_POLICY, EXACT_COST_BOUND_POLICY, EXACT_COST_BOUND_POLICY,
    ]
    assert result.final_message == "DONE"


def test_continuation_two_cuts_each_with_a_server_error_book_two_bounds(clock):
    result, sent = _play_continued(
        clock,
        [_cut(), StatusError(502), _cut(), StatusError(503), _response("DONE")],
    )

    first, second = _bound_of(sent[1]), _bound_of(sent[3])
    # Each bound is taken from its own continuation request.
    assert second[0] > first[0]
    _assert_bounded(result, [(502, *first), (503, *second)])
    assert _policies(result) == [
        EXACT_COST_BOUND_POLICY, SERVER_ERROR_BOUND_POLICY,
        EXACT_COST_BOUND_POLICY, SERVER_ERROR_BOUND_POLICY,
        EXACT_COST_BOUND_POLICY,
    ]
    assert result.final_message == "DONE"


def test_continuation_server_error_then_timeout_stays_unbounded(clock):
    result, _ = _play_continued(
        clock, [_cut(), StatusError(503), TimeoutError("slow"), _response("DONE")],
    )

    _assert_unbounded(result)
    assert result.final_message == "DONE"


def test_continuation_server_error_then_408_books_both_bounds(clock):
    result, sent = _play_continued(
        clock, [_cut(), StatusError(503), StatusError(408), _response("DONE")],
    )

    first, second = _bound_of(sent[1]), _bound_of(sent[2])
    _assert_bounded(result, [(503, *first), (408, *second)])
    assert result.final_message == "DONE"


# ----------------------------------------------------------------------
# A 408 request-timeout reply is bounded like a gateway time-out
# ----------------------------------------------------------------------


def _408_mismatched_reply():
    error = StatusError(408)
    error.response = SimpleNamespace(status_code=504, headers={})
    return error


def test_single_shot_408_then_served_is_bounded_debited_and_not_rankable(clock):
    result, sent = _play(clock, [StatusError(408), _response("answer")])

    n, limit, upper = _bound_of(sent[0])
    _assert_bounded(result, [(408, n, limit, upper)])
    assert _events(result) == [
        ("request", "single_shot"),
        ("usage", f"server_error_bound:408:{n}:{limit}"),
        ("retry", "transport"),
        ("request", "single_shot"),
        ("usage", "complete"),
        ("terminal", "end_turn"),
    ]
    assert result.error is None
    assert result.usage.cost_bounds.upper_bound_usd == pytest.approx(
        result.usage.cost_usd + upper,
    )
    _assert_debited_range_not_rankable(result, [upper])


def test_tool_loop_408_then_served_is_bounded_debited_and_not_rankable(clock):
    result, sent = _play(
        clock,
        [_tool_round(), StatusError(408), _response("DONE")],
        tools=True,
        max_turns=5,
    )

    n, limit, upper = _bound_of(sent[1])
    _assert_bounded(result, [(408, n, limit, upper)])
    assert [s.policy for s in result.usage.cost_bounds.segments] == [
        EXACT_COST_BOUND_POLICY, SERVER_ERROR_BOUND_POLICY, EXACT_COST_BOUND_POLICY,
    ]
    assert result.final_message == "DONE"
    _assert_debited_range_not_rankable(result, [upper])


def test_forced_finalization_408_then_served_is_bounded_debited_and_not_rankable(
    clock,
):
    result, sent = _play(
        clock,
        [_tool_round(), StatusError(408), _response("forced answer")],
        tools=True,
        max_turns=1,
    )

    n, limit, upper = _bound_of(sent[1])
    _assert_bounded(result, [(408, n, limit, upper)])
    assert result.stop_reason == "max_turns"
    assert result.final_message == "forced answer"
    _assert_debited_range_not_rankable(result, [upper])


def test_chat_with_tools_408_then_served_is_bounded(clock):
    result, sent = _play(
        clock,
        [_tool_round(), StatusError(408), _response("DONE")],
        chat=True,
        max_turns=5,
    )

    n, limit, upper = _bound_of(sent[1])
    _assert_bounded(result, [(408, n, limit, upper)])


def test_single_shot_503_then_408_then_served_debits_both_bounds(clock):
    result, sent = _play(
        clock, [StatusError(503), StatusError(408), _response("answer")],
    )

    first, second = _bound_of(sent[0]), _bound_of(sent[1])
    _assert_bounded(result, [(503, *first), (408, *second)])
    _assert_debited_range_not_rankable(result, [first[2], second[2]])


@pytest.mark.parametrize("site", ["single_shot", "tool_loop", "finalization"])
def test_408_whose_reply_reports_another_status_is_not_bounded(clock, site):
    def script(first):
        if site == "single_shot":
            return {"script": [first, _response("answer")]}
        return {
            "script": [_tool_round(), first, _response("DONE")],
            "tools": True,
            "max_turns": 5 if site == "tool_loop" else 1,
        }

    matching = script(StatusError(408))
    probe, _ = _play(clock, matching.pop("script"), **matching)
    mismatched = script(_408_mismatched_reply())
    result, _ = _play(clock, mismatched.pop("script"), **mismatched)

    assert probe.usage.cost_bounds is not None
    _assert_unbounded(result)
    assert _server_error_events(result) == []


def test_408_status_attribute_without_the_reply_is_not_bounded(clock):
    probe, _ = _play(clock, [StatusError(408), _response("answer")])
    result, _ = _play(clock, [StatusError(408, reply=False), _response("answer")])

    assert probe.usage.cost_bounds is not None
    _assert_unbounded(result)
    assert _server_error_events(result) == []


def test_408_without_an_integer_output_limit_is_not_bounded(clock):
    probe, _ = _play(clock, [StatusError(408), _response("answer")])
    backend = OpenAIBackend(model=MODEL, capability="read_only")
    backend._max_tokens = 1.5
    result, _ = _play(
        clock, [StatusError(408), _response("answer")], backend=backend,
    )

    assert probe.usage.cost_bounds is not None
    _assert_unbounded(result)
    assert _server_error_events(result) == []


def test_408_without_a_price_row_is_not_bounded(clock, monkeypatch):
    probe, _ = _play(clock, [StatusError(408), _response("answer")])

    def _no_row(model):
        raise ValueError("no price row")

    monkeypatch.setattr(seb, "pricing_for_model", _no_row)
    result, _ = _play(clock, [StatusError(408), _response("answer")])

    assert probe.usage.cost_bounds is not None
    _assert_unbounded(result)
    assert _server_error_events(result) == []


def test_408_bound_larger_than_the_budget_left_ends_on_budget(clock):
    result, sent = _play(clock, [StatusError(408), _response("answer")])
    _n, _limit, upper = _bound_of(sent[0])
    assert result.usage.cost_bounds is not None
    lower = result.usage.cost_usd

    # The accumulator's cap trips on the worst case, not the observed cost.
    cap = lower + upper / 2
    costs = CostAccumulator(max_cost_usd=cap, server_error_admission=True)
    with pytest.raises(CostLimitExceeded):
        costs.record(
            role="critic", usage=result.usage, backend_name="openai_compat",
            model=MODEL, pricing_evidence=result.pricing_evidence,
        )
    assert costs.total_cost_usd < cap < costs.budget_cost_usd

    # The ledger ends the role on budget before the next call is sent.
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


@pytest.mark.parametrize(
    "script",
    [
        pytest.param(
            [StatusError(408), ConnectionError("refused"), _response("answer")],
            id="408-then-connection",
        ),
        pytest.param(
            [ConnectionError("refused"), StatusError(408), _response("answer")],
            id="connection-then-408",
        ),
        pytest.param(
            [StatusError(408), TimeoutError("slow"), _response("answer")],
            id="408-then-timeout",
        ),
        pytest.param(
            [StatusError(408), StatusError(409), _response("answer")],
            id="408-then-409",
        ),
        pytest.param(
            [StatusError(408), _response(""), _response("answer")],
            id="408-then-empty",
        ),
        pytest.param(
            [StatusError(408), _response("answer", usage=None)],
            id="408-then-served-without-usage",
        ),
    ],
)
def test_408_beside_an_unbounded_unknown_in_the_same_call_halts(clock, script):
    probe, _ = _play(clock, [StatusError(408), _response("answer")])
    result, _ = _play(clock, script)

    assert probe.usage.cost_bounds is not None
    _assert_unbounded(result)


def test_tool_loop_408_beside_an_unbounded_unknown_halts(clock):
    result, _ = _play(
        clock,
        [_tool_round(), StatusError(408), ConnectionError("refused"), _response("DONE")],
        tools=True,
        max_turns=5,
    )

    _assert_unbounded(result)


@pytest.mark.parametrize("site", ["single_shot", "tool_loop", "finalization"])
def test_a_408_reply_that_carries_usage_books_it_unbounded(clock, site):
    body = {"usage": {"prompt_tokens": 7, "completion_tokens": 3}}
    if site == "single_shot":
        result, _ = _play(clock, [StatusError(408, body=body), _response("answer")])
        expected = [(7, 3), (10, 20)]
    else:
        result, _ = _play(
            clock,
            [_tool_round(), StatusError(408, body=body), _response("DONE")],
            tools=True,
            max_turns=5 if site == "tool_loop" else 1,
        )
        expected = [(10, 20), (7, 3), (10, 20)]

    _assert_unbounded(result)
    assert [
        (s.input_tokens, s.output_tokens) for s in result.pricing_evidence.segments
    ] == expected
    assert _server_error_events(result) == []


@pytest.mark.parametrize("over", ["input", "output"])
def test_408_whose_served_retry_is_above_the_bound_is_unbounded(clock, caplog, over):
    probe, sent = _play(clock, [StatusError(408), _response("answer")])
    n, limit, _ = _bound_of(sent[0])
    usage = (n + 1, 20) if over == "input" else (10, limit + 1)

    with caplog.at_level(logging.WARNING, logger=openai_compat.__name__):
        result, _ = _play(clock, [StatusError(408), _response("answer", usage=usage)])

    assert probe.usage.cost_bounds is not None
    _assert_unbounded(result)
    assert any("does not fit the attempt's bound" in r.message for r in caplog.records)


def test_unrecovered_408_replies_end_unbounded(clock):
    result, _ = _play(clock, [StatusError(408)] * 3)

    _assert_unbounded(result)
    assert result.error is not None and result.error.http_status == 408


def test_408_whose_served_retry_was_never_checked_is_not_bounded(clock, monkeypatch):
    # The served retry reports complete usage and no other unknown is
    # counted, so only the attempt's own recovered flag keeps it unbounded.
    probe, _ = _play(clock, [StatusError(408), _response("answer")])
    monkeypatch.setattr(
        openai_compat._InvocationControl,
        "check_served",
        lambda self, request_key, response: None,
    )
    result, _ = _play(clock, [StatusError(408), _response("answer")])

    assert probe.usage.cost_bounds is not None
    _assert_unbounded(result)
    assert result.error is None


@pytest.mark.parametrize("status", [409, 429])
def test_409_and_429_are_still_not_bounded(clock, status):
    result, _ = _play(clock, [StatusError(status), _response("answer")])

    assert status not in seb.SERVER_ERROR_BOUND_STATUSES
    assert result.usage.cost_bounds is None
    assert _server_error_events(result) == []


# ----------------------------------------------------------------------
# Every sequence without a bounded server-error reply is the base's
# ----------------------------------------------------------------------


def test_sequences_without_a_server_error_reply_equal_the_base():
    golden = json.loads(
        (
            Path(__file__).parent / "fixtures" / "server_error_adapter_golden_base.json"
        ).read_text(encoding="utf-8")
    )

    current = json.loads(json.dumps(adapter_projections(openai_compat), sort_keys=True))

    assert sorted(current) == sorted(golden)
    for name in golden:
        assert current[name] == golden[name], name
