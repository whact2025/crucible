# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A slice's first implementer call gets one write-only turn at the read limit.

A caller of the tier (the benchmark workflow, through Architect) may pass
``implementer_first_call_read_limit_write_turn=True``. The first implementer
call of each slice then runs inside the OpenAI-compatible bridge's
``read_limit_write_turn`` opt-in, entered in the mutation-observing proxy, in
its first-call form: a call that reaches the limit of consecutive reads with
no accepted write so far gets the one write-only turn, once. A turn that writes
nothing ends the call as the denial did, and the edit-now retry follows, as
it also does when the wall, a request bound or a request that failed for good
ends the call inside the turn before any write; a turn that writes lets the call go on, and the call's own ending decides: an
ending by itself faces every gate, a later limit ending is restored as any
limit ending of a call that wrote. Every other call keeps the stop, except
the review-feedback retry call, which its own setting gives the same turn.
Without the setting the tier is exactly as before.

Clients are scripted; nothing goes out.
"""

from __future__ import annotations

import ast
import asyncio
import copy
import dataclasses
import inspect
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    ContentRejected,
    ExternalCancellation,
    Invocation,
    InvocationResult,
    MaxTurnsExceeded,
    Usage,
)
from crucible.backends import call_wall as call_wall_module
from crucible.backends import openai_compat
from crucible.backends.openai_compat import OpenAIBackend
from crucible.common.policies import BreachPolicy
from crucible.tools._dispatch_budget import ProgressBoundedMutatingToolSet
from crucible.workflows import tier as tier_workflow

from tests.test_backends_openai_compat import _stub_response, _tool_call
from tests.test_single_call_read_limit_write_turn import _ScriptedWrites
from tests.test_workflows_tier_empty_diff_retry import (
    _COMPLETE_EXECUTION,
    _successful_gate_outcome,
    _run as _run_tier,
)

_KEYWORD = "implementer_first_call_read_limit_write_turn"
_LIMIT = 2
_BASE = "value = 1\n"
_REQUEST = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
_RECORD_KEYS = {
    "denied_at_turn",
    "write_only_request_sent",
    "reply_cut",
    "cut_recovery_used",
    "rejected_write_recovery_used",
    "writes_accepted",
    "writes_refused",
    "files_written",
    "went_on",
}


@pytest.fixture(autouse=True)
def _zero_priced_test_model(monkeypatch, tmp_path_factory):
    """The made-up model id is zero-priced; another one has a price."""

    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path_factory.mktemp("pricing") / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n"
        "priced:\n  input_per_mtok: 1\n  output_per_mtok: 1\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


def _opt_in_kind() -> str:
    value = openai_compat._READ_LIMIT_WRITE_TURN.get()
    if value is False:
        return "off"
    if value is True:
        return "single"
    return "cascade"


# ---------- the bridge's tool loop ----------


def _bridge_reply(*calls, text: str = "", finish_reason: str | None = None):
    """``calls`` are (name, arguments) pairs; none gives a text reply."""

    tool_calls = [
        _tool_call(f"c{index}", name, json.dumps(arguments))
        for index, (name, arguments) in enumerate(calls)
    ]
    return _stub_response(
        text,
        tool_calls=tool_calls or None,
        finish_reason=finish_reason or ("tool_calls" if calls else "stop"),
    )


def _lookups(count: int = _LIMIT + 1):
    return _bridge_reply(*[("lookup", {})] * count)


def _edit(path: str = "a.py"):
    return _bridge_reply(("apply_patch", {"file_path": path}))


def _bridge(
    replies,
    *,
    opt_in: str,
    max_turns: int = 30,
    write_results=(),
    model: str = "x",
    budget_usd: float | None = None,
    log_dir: Path | None = None,
):
    """One tool-loop call of the real adapter under ``opt_in``.

    ``opt_in`` is ``off``, ``single`` (the single call's form) or
    ``cascade``. Returns the result, the dispatched tools, the requests and
    the record the cascade form yields (``None`` for the other forms).
    """

    inner = _ScriptedWrites(write_results)
    backend = OpenAIBackend(
        model=model, capability="workspace_write", log_dir=log_dir,
    )
    backend.attach_toolset(ProgressBoundedMutatingToolSet(
        inner, max_consecutive_read_calls=_LIMIT,
    ))
    calls: list[dict] = []
    script = iter(replies)

    def _create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        return next(script)

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    invocation = Invocation(
        system="s", user="u", tools=None, max_turns=max_turns,
        budget_usd=budget_usd,
    )
    record = None
    if opt_in == "off":
        result = backend.invoke(invocation)
    elif opt_in == "single":
        with openai_compat.read_limit_write_turn() as yielded:
            assert yielded is None
            result = backend.invoke(invocation)
    else:
        with openai_compat.read_limit_write_turn(
            before_any_write=True,
        ) as record:
            result = backend.invoke(invocation)
    return result, inner.dispatched, calls, record


def _tool_names(request) -> set[str]:
    return {tool["function"]["name"] for tool in request["tools"]}


def _limit_events(result) -> list[str | None]:
    return [
        event.name
        for event in result.execution_trace.events
        if event.kind == "limit"
    ]


def _assert_read_limit_end(result) -> None:
    assert result.stop_reason == "tool_budget_exhausted"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert "consecutive-read limit exhausted" in result.error.message


def _assert_write_turn(request) -> None:
    assert request["tool_choice"] == "required"
    assert _tool_names(request) == {"apply_patch"}
    assert request["messages"][-1] == {
        "role": "user",
        "content": openai_compat._READ_LIMIT_WRITE_TURN_NUDGE,
    }


def _record(**changed) -> dict:
    expected = {
        "denied_at_turn": 1,
        "write_only_request_sent": True,
        "reply_cut": False,
        "cut_recovery_used": False,
        "rejected_write_recovery_used": False,
        "writes_accepted": 0,
        "writes_refused": 0,
        "files_written": 0,
        "went_on": "ended_at_read_limit",
    }
    expected.update(changed)
    assert set(expected) == _RECORD_KEYS
    return expected


def test_a_first_read_limit_with_no_write_gets_the_write_only_turn():
    result, dispatched, calls, record = _bridge(
        [_lookups(), _edit(), _stub_response("DONE")], opt_in="cascade",
    )

    assert len(calls) == 3
    # The next request offers only the scoped write tools, and requires one.
    _assert_write_turn(calls[1])
    assert dispatched == [
        ("lookup", {}), ("lookup", {}), ("apply_patch", {"file_path": "a.py"}),
    ]
    # Back in the normal loop with every tool; the call ends by itself.
    assert "tool_choice" not in calls[2]
    assert _tool_names(calls[2]) == {"lookup", "apply_patch"}
    assert result.stop_reason == "end_turn"
    assert result.error is None
    assert record.as_record() == _record(
        writes_accepted=1, files_written=1, went_on="returned_to_loop",
    )


def test_the_turn_is_given_at_most_once_per_call():
    result, dispatched, calls, record = _bridge(
        [_lookups(), _edit(), _lookups(), _stub_response("never sent")],
        opt_in="cascade",
    )

    # The second arrival at the limit ends the call as at the base.
    assert len(calls) == 3
    assert [name for name, _args in dispatched] == [
        "lookup", "lookup", "apply_patch", "lookup", "lookup",
    ]
    _assert_read_limit_end(result)
    assert result.error.turns_used == 3
    assert _limit_events(result) == [
        "tool_dispatch_budget", "tool_dispatch_budget",
    ]
    assert record.as_record() == _record(
        writes_accepted=1, files_written=1, went_on="returned_to_loop",
    )


@pytest.mark.parametrize(
    ("earlier_write", "turn_given"),
    [("OK: applied", False), ("ERROR: refused", True)],
    ids=["after_an_accepted_write", "after_a_refused_write"],
)
def test_no_turn_after_an_accepted_write_in_the_call(earlier_write, turn_given):
    script = [_edit(), _lookups(), _edit(), _stub_response("DONE")]
    result, _dispatched, calls, record = _bridge(
        copy.deepcopy(script), opt_in="cascade",
        write_results=(earlier_write,),
    )

    if not turn_given:
        # The call wrote earlier: the read limit ends it as at the base.
        assert len(calls) == 2
        _assert_read_limit_end(result)
        assert result.error.turns_used == 2
        assert record.as_record() is None
        # The single call's form gives such a call the turn: the cascade's
        # rule is narrower, by the one condition.
        single, _d, single_calls, _r = _bridge(
            copy.deepcopy(script), opt_in="single",
            write_results=(earlier_write,),
        )
        assert len(single_calls) == 4
        _assert_write_turn(single_calls[2])
        assert single.stop_reason == "end_turn"
        return
    # A refused write is not an accepted one: the turn is given.
    assert len(calls) == 4
    _assert_write_turn(calls[2])
    assert result.stop_reason == "end_turn"
    assert record.as_record() == _record(
        denied_at_turn=2, writes_accepted=1, files_written=1,
        went_on="returned_to_loop",
    )


@pytest.mark.parametrize(
    "turn_reply",
    [
        pytest.param(_stub_response("I would edit the file."), id="prose"),
        pytest.param(_lookups(1), id="a-read"),
    ],
)
def test_a_turn_that_writes_nothing_ends_the_call_as_the_denial(turn_reply):
    result, dispatched, calls, record = _bridge(
        [_lookups(), turn_reply], opt_in="cascade",
    )

    assert len(calls) == 2
    _assert_write_turn(calls[1])
    assert dispatched == [("lookup", {}), ("lookup", {})]
    _assert_read_limit_end(result)
    assert result.error.turns_used == 2
    assert _limit_events(result) == ["tool_dispatch_budget"]
    assert record.as_record() == _record()


def test_a_turn_whose_write_stays_refused_ends_the_call():
    result, _dispatched, calls, record = _bridge(
        [_lookups(), _edit(), _edit()],
        opt_in="cascade",
        write_results=("ERROR: refused once", "ERROR: refused twice"),
    )

    assert len(calls) == 3
    assert "Bounded source-edit recovery" in calls[2]["messages"][-1]["content"]
    _assert_read_limit_end(result)
    assert record.as_record() == _record(
        rejected_write_recovery_used=True, writes_refused=2,
    )


@pytest.mark.parametrize("recovery_writes", [True, False])
def test_a_cut_reply_of_the_turn_gets_the_one_write_recovery(recovery_writes):
    cut = _stub_response("", out_tokens=64, finish_reason="length")
    script = [_lookups(), cut]
    script += (
        [_edit("b.py"), _stub_response("DONE")]
        if recovery_writes
        else [_stub_response("", out_tokens=64, finish_reason="length")]
    )
    result, _dispatched, calls, record = _bridge(script, opt_in="cascade")

    assert calls[2]["tool_choice"] == "required"
    assert _tool_names(calls[2]) == {"apply_patch"}
    assert calls[2]["messages"][-1]["content"] == (
        openai_compat._LENGTH_WRITE_COMPLETION_NUDGE
    )
    if recovery_writes:
        assert result.stop_reason == "end_turn"
        assert record.as_record() == _record(
            reply_cut=True, cut_recovery_used=True, writes_accepted=1,
            files_written=1, went_on="returned_to_loop",
        )
    else:
        assert len(calls) == 3
        _assert_read_limit_end(result)
        assert record.as_record() == _record(
            reply_cut=True, cut_recovery_used=True,
        )


def test_the_writes_of_the_rest_of_the_denied_reply_count_for_the_turn():
    denied = _bridge_reply(
        *[("lookup", {})] * (_LIMIT + 1),
        ("apply_patch", {"file_path": "a.py"}),
        ("apply_patch", {"file_path": "a.py"}),
        ("apply_patch", {"file_path": "b.py"}),
    )
    result, _dispatched, calls, record = _bridge(
        [denied, _stub_response("DONE")],
        opt_in="cascade",
        write_results=("OK: one", "ERROR: refused", "OK: two"),
    )

    # A write of the denied reply succeeded: no forced turn, the call goes on.
    assert len(calls) == 2
    assert "tool_choice" not in calls[1]
    assert result.stop_reason == "end_turn"
    assert record.as_record() == _record(
        write_only_request_sent=False,
        writes_accepted=2, writes_refused=1, files_written=2,
        went_on="returned_to_loop",
    )


@pytest.mark.parametrize(
    ("max_turns", "budget", "given"),
    [(2, None, True), (1, None, False), (30, 1.0, False)],
    ids=["on_the_last_allowed_turn", "no_turn_left", "over_the_budget"],
)
def test_the_turn_stays_inside_the_turn_limit_and_the_budget(
    max_turns, budget, given,
):
    first = _lookups()
    if budget is not None:
        first = _bridge_reply(*[("lookup", {})] * (_LIMIT + 1))
        first.usage = SimpleNamespace(
            prompt_tokens=10_000_000, completion_tokens=10_000_000,
        )
    result, dispatched, calls, record = _bridge(
        [first, _edit(), _stub_response("never sent")],
        opt_in="cascade",
        max_turns=max_turns,
        model="priced" if budget is not None else "x",
        budget_usd=budget,
    )

    if not given:
        assert record.as_record() is None
        if budget is None:
            # The call's only turn is its final write turn: its catalog
            # refuses the reads, so they never reach the limit.
            assert all(name != "lookup" for name, _args in dispatched)
            return
        assert len(calls) == 1
        _assert_read_limit_end(result)
        return
    # The turn is the call's last allowed turn: its write ends the call on
    # the turn limit (a limit ending, never a clean one).
    assert len(calls) == 2
    _assert_write_turn(calls[1])
    assert result.stop_reason == "max_turns"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert record.as_record() == _record(
        writes_accepted=1, files_written=1, went_on="ended_in_turn",
    )


def test_the_call_record_keeps_the_turn_only_in_the_cascade_form(tmp_path):
    def _payloads(log_dir: Path) -> list[dict]:
        return [
            json.loads(path.read_text(encoding="utf-8"))
            for path in sorted(log_dir.glob("sdk_*.json"))
        ]

    records = {}
    for form in ("off", "single", "cascade"):
        log_dir = tmp_path / form
        _result, _d, _c, record = _bridge(
            [_lookups(), _edit(), _stub_response("DONE")],
            opt_in=form, log_dir=log_dir,
        )
        payloads = _payloads(log_dir)
        assert payloads
        records[form] = [
            payload["result"].get("read_limit_write_turn")
            for payload in payloads
        ]
        if form == "cascade":
            assert records[form] == [record.as_record()]
    assert records["off"] == [None]
    assert records["single"] == [None]
    assert records["cascade"] == [_record(
        writes_accepted=1, files_written=1, went_on="returned_to_loop",
    )]
    # A cascade call that never reaches the limit has no such field.
    quiet = tmp_path / "quiet"
    _bridge([_edit(), _stub_response("DONE")], opt_in="cascade", log_dir=quiet)
    assert [
        "read_limit_write_turn" in payload["result"]
        for payload in _payloads(quiet)
    ] == [False]


def _requests(calls):
    return [
        {key: value for key, value in call.items() if key != "timeout"}
        for call in calls
    ]


def _same_play(result, dispatched, calls, plain, plain_dispatched, plain_calls):
    assert result.stop_reason == plain.stop_reason
    assert result.transcript == plain.transcript
    assert [
        (event.kind, event.name) for event in result.execution_trace.events
    ] == [
        (event.kind, event.name) for event in plain.execution_trace.events
    ]
    assert dispatched == plain_dispatched
    assert _requests(calls) == _requests(plain_calls)


@pytest.mark.parametrize(
    "script",
    [
        [_lookups(), _edit(), _stub_response("DONE")],
        [_edit(), _lookups(1), _stub_response("DONE")],
    ],
    ids=["reaches_the_limit", "never_reaches_the_limit"],
)
def test_the_single_call_form_and_no_opt_in_are_unchanged(script):
    """The base's two forms: no opt-in stops; the single call's turn."""

    plain, plain_dispatched, plain_calls, _r = _bridge(
        copy.deepcopy(script), opt_in="off",
    )
    single, single_dispatched, single_calls, _s = _bridge(
        copy.deepcopy(script), opt_in="single",
    )
    if script[0].choices[0].message.tool_calls[0].function.name == "lookup":
        # Today's stop without the opt-in; the single call's turn with it.
        assert len(plain_calls) == 1
        _assert_read_limit_end(plain)
        assert len(single_calls) == 3
        _assert_write_turn(single_calls[1])
        return
    assert plain.stop_reason == "end_turn"
    _same_play(
        single, single_dispatched, single_calls,
        plain, plain_dispatched, plain_calls,
    )


@pytest.mark.parametrize(
    "script",
    [
        [_edit(), _lookups(1), _stub_response("DONE")],
        [_lookups(_LIMIT), _stub_response("DONE")],
        [_stub_response("DONE")],
    ],
    ids=["writes_first", "stops_at_the_limit_edge", "no_tool_call"],
)
def test_the_first_call_form_plays_as_no_opt_in_until_the_limit(
    script, tmp_path,
):
    """A call that never reaches the limit: requests and record as without."""

    plain, plain_dispatched, plain_calls, _r = _bridge(
        copy.deepcopy(script), opt_in="off", log_dir=tmp_path / "off",
    )
    first, first_dispatched, first_calls, record = _bridge(
        copy.deepcopy(script), opt_in="cascade", log_dir=tmp_path / "first",
    )
    assert record.as_record() is None
    _same_play(
        first, first_dispatched, first_calls,
        plain, plain_dispatched, plain_calls,
    )

    def _results(log_dir):
        return [
            sorted(json.loads(path.read_text(encoding="utf-8"))["result"])
            for path in sorted(log_dir.glob("sdk_*.json"))
        ]

    # The call record has exactly the keys it has without the opt-in.
    assert _results(tmp_path / "first") == _results(tmp_path / "off")


def test_the_opt_in_forms_are_scoped_to_their_block():
    assert openai_compat._READ_LIMIT_WRITE_TURN.get() is False
    with openai_compat.read_limit_write_turn() as plain:
        assert plain is None
        assert openai_compat._READ_LIMIT_WRITE_TURN.get() is True
    with openai_compat.read_limit_write_turn(before_any_write=True) as record:
        assert isinstance(record, openai_compat.ReadLimitWriteTurnRecord)
        assert _opt_in_kind() == "cascade"
        assert record.as_record() is None
    assert openai_compat._READ_LIMIT_WRITE_TURN.get() is False


def test_the_record_spans_the_attempts_of_one_call():
    """A tool loop run again inside one call: no second turn, no turn after
    a write of the earlier attempt."""

    def _backend(inner):
        backend = OpenAIBackend(model="x", capability="workspace_write")
        backend.attach_toolset(ProgressBoundedMutatingToolSet(
            inner, max_consecutive_read_calls=_LIMIT,
        ))
        return backend

    def _scripted(backend, replies):
        calls: list[dict] = []
        script = iter(replies)

        def _create(**kwargs):
            calls.append(copy.deepcopy(kwargs))
            return next(script)

        backend._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
        )
        return calls

    invocation = Invocation(
        system="s", user="u", tools=None, max_turns=30, budget_usd=None,
    )
    for first_attempt in (
        [_lookups(), _edit(), _stub_response("DONE")],
        [_edit(), _stub_response("DONE")],
    ):
        inner = _ScriptedWrites()
        backend = _backend(inner)
        with openai_compat.read_limit_write_turn(
            before_any_write=True,
        ) as record:
            _scripted(backend, copy.deepcopy(first_attempt))
            backend.invoke(invocation)
            # The same call's tool loop again (as after an escaped error).
            again = _scripted(backend, [_lookups(), _edit()])
            result = backend.invoke(invocation)
        assert len(again) == 1
        _assert_read_limit_end(result)


def test_an_accepted_then_refused_write_in_the_turn_is_a_limit_ending():
    """The latest edit decides: a refused write after an accepted one in the
    turn, and a recovery that writes nothing, end the call at the limit with
    the accepted write counted."""

    result, _dispatched, calls, record = _bridge(
        [
            _lookups(),
            _bridge_reply(
                ("apply_patch", {"file_path": "a.py"}),
                ("apply_patch", {"file_path": "b.py"}),
            ),
            _stub_response("no write"),
        ],
        opt_in="cascade",
        write_results=("OK: applied", "ERROR: refused"),
    )

    assert len(calls) == 3
    _assert_read_limit_end(result)
    assert record.as_record() == _record(
        rejected_write_recovery_used=True,
        writes_accepted=1, writes_refused=1, files_written=1,
    )


# ---------- the proxy: only its call, however dispatched, no leak ----------


class _Stack:
    def retain_terminal_precedence(self, _error) -> None:
        raise AssertionError("no mutation terminal is expected here")


class _Recorder:
    name = "recorder"
    model = "stub-model"

    def __init__(self, *, raise_after: bool = False) -> None:
        self.seen: list[str] = []
        self._raise = raise_after

    def invoke(self, invocation):
        self.seen.append(_opt_in_kind())
        if self._raise:
            raise RuntimeError("made-up fault after the call")
        return InvocationResult(
            final_message="DONE",
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=BackendExecutionTrace(
                backend="stub",
                requested_model="stub-model",
                served_model="stub-model",
                events=(
                    BackendExecutionEvent(sequence=0, kind="request"),
                    BackendExecutionEvent(
                        sequence=1, kind="terminal", name="end_turn",
                    ),
                ),
            ),
        )


def _invocation() -> Invocation:
    return Invocation(
        system="s", user="u", tools=None, max_turns=30, budget_usd=None,
    )


def _proxy(backend, opted: bool, records: list | None = None):
    kwargs = (
        {"read_limit_write_turn_records": [] if records is None else records}
        if opted else {}
    )
    return tier_workflow._MutationTerminalObservingBackend(
        backend, _Stack(), output_limit_continuation=True, **kwargs,
    )


@pytest.mark.parametrize("ending", ["returns", "raises"])
def test_the_opt_in_does_not_leak_into_the_next_call(ending):
    main = _Recorder(raise_after=ending == "raises")
    if ending == "raises":
        with pytest.raises(RuntimeError):
            _proxy(main, True).invoke(_invocation())
    else:
        _proxy(main, True).invoke(_invocation())
    assert _opt_in_kind() == "off"
    following = _Recorder()
    _proxy(following, False).invoke(_invocation())
    assert main.seen == ["cascade"]
    assert following.seen == ["off"]


def _on_thread(call):
    box = {}

    def _run():
        box["value"] = call()

    worker = threading.Thread(target=_run)
    worker.start()
    worker.join()
    return box["value"]


def _with_executor(call):
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(call).result()


class _TaskRecorder(_Recorder):
    """An adapter that runs its call in an asyncio task."""

    def invoke(self, invocation):
        async def _call():
            self.seen.append(_opt_in_kind())

        asyncio.run(_call())
        return super().invoke(invocation)


@pytest.mark.parametrize(
    "dispatch", ["direct", "thread", "executor", "asyncio_task"],
)
def test_the_opt_in_reaches_the_first_call_however_it_is_dispatched(dispatch):
    backend = _TaskRecorder() if dispatch == "asyncio_task" else _Recorder()
    proxy = _proxy(backend, True)

    def _call():
        return proxy.invoke(_invocation())

    if dispatch == "thread":
        _on_thread(_call)
    elif dispatch == "executor":
        _with_executor(_call)
    else:
        _call()

    assert set(backend.seen) == {"cascade"}
    assert _opt_in_kind() == "off"


class _TurnBackend:
    """Runs the real tool loop to the limit inside whatever opt-in is set."""

    name = "turn-backend"
    model = "x"

    def __init__(self, replies, *, raise_after: bool = False) -> None:
        self._replies = replies
        self._raise = raise_after

    def invoke(self, invocation):
        inner = _ScriptedWrites()
        backend = OpenAIBackend(model="x", capability="workspace_write")
        backend.attach_toolset(ProgressBoundedMutatingToolSet(
            inner, max_consecutive_read_calls=_LIMIT,
        ))
        script = iter(copy.deepcopy(self._replies))
        backend._client = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_kw: next(script)),
        ))
        result = backend.invoke(invocation)
        if self._raise:
            raise RuntimeError("made-up fault after the call")
        return result


@pytest.mark.parametrize("ending", ["returns", "raises"])
def test_the_proxy_keeps_the_record_of_its_call(ending):
    records: list = []
    turned = _TurnBackend(
        [_lookups(), _edit(), _stub_response("DONE")],
        raise_after=ending == "raises",
    )
    proxy = _proxy(turned, True, records)
    if ending == "raises":
        with pytest.raises(RuntimeError):
            proxy.invoke(_invocation())
        stop = None
    else:
        proxy.invoke(_invocation())
        stop = "end_turn"
    assert records == [{
        **_record(writes_accepted=1, files_written=1, went_on="returned_to_loop"),
        "call_stop_reason": stop,
    }]
    # A call that reached no limit keeps nothing; without the list, the
    # proxy enters nothing and the call stops at the limit.
    quiet: list = []
    _proxy(_Recorder(), True, quiet).invoke(_invocation())
    assert quiet == []
    plain = _TurnBackend([_lookups()])
    result = _proxy(plain, False).invoke(_invocation())
    _assert_read_limit_end(result)


# ---------- the tier, its real first call on the real bridge ----------


def _read():
    return ("read_source", {"file_path": "target.py"})


def _patch(before: str, after: str):
    return (
        "apply_patch",
        {"file_path": "target.py", "before": before, "after": after},
    )


class _Route:
    """Every role resolves to the real adapter over one scripted reply list.

    Each request is kept with the opt-in form active when it was sent; a
    request with only the system and user messages starts a new call.
    ``steps`` advances the clock (when one is installed) per answered
    request; ``silent`` marks the request (by index) that is never answered.
    """

    def __init__(self, replies, *, steps=None, silent=None, clock=None):
        self._replies = list(replies)
        self._steps = list(steps or [])
        self._silent = silent
        self._clock = clock
        self.requests: list[tuple[dict, str]] = []
        self._counter = 0

    def _create(self, **kwargs):
        index = len(self.requests)
        self.requests.append((copy.deepcopy(kwargs), _opt_in_kind()))
        if self._silent is not None and index == self._silent:
            self._clock.now += kwargs["timeout"]
            raise openai.APITimeoutError(request=_REQUEST)
        if self._clock is not None and self._steps:
            self._clock.now += self._steps.pop(0)
        return self._replies.pop(0)

    def resolve(self, role, *args, capability="text", cwd=None, log_dir=None,
                **kwargs):
        backend = OpenAIBackend(
            model="x",
            base_url="http://127.0.0.1:9/v1",
            api_key="not-needed",
            capability=capability,
            cwd=cwd,
            log_dir=log_dir,
        )
        backend._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(
                create=self._create,
            )),
            close=lambda: None,
        )
        return backend

    def calls(self) -> list[list[tuple[dict, str]]]:
        grouped: list[list[tuple[dict, str]]] = []
        for request, kind in self.requests:
            if len(request["messages"]) == 2:
                grouped.append([])
            grouped[-1].append((request, kind))
        return grouped


_CALL_IDS = iter(range(1_000_000))


def _reply(*calls, text: str = ""):
    tool_calls = [
        _tool_call(f"t{next(_CALL_IDS)}", name, json.dumps(arguments))
        for name, arguments in calls
    ]
    return _stub_response(
        text,
        tool_calls=tool_calls or None,
        finish_reason="tool_calls" if calls else "stop",
    )


def _reads():
    return _reply(*[_read()] * (_LIMIT + 1))


def _user(request) -> str:
    return request["messages"][1]["content"]


class _Clock:
    """A virtual clock for the adapter and the role wall only."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.now += delay

    def __getattr__(self, name):
        return getattr(time, name)


def _gates(monkeypatch):
    """Stub the slice gate and a gating review; return what each saw."""

    from assay import ReviewCoverage, Verdict

    seen: dict[str, list] = {"gate": [], "review": []}

    def _gate(*args, **kwargs):
        from crucible.workflows import _build_verify

        seen["gate"].append(_opt_in_kind())
        _build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="made_up_gate_stub",
            succeeded=True,
        )
        return _successful_gate_outcome()

    def _review(artifact, rubric, *, corpus, **kwargs):
        rendered = bytes(artifact)
        seen["review"].append((_opt_in_kind(), len(rendered)))
        return Verdict(
            rubric=rubric.name,
            decision="pass",
            findings=(),
            artifact_ref=corpus.put_artifact(
                rendered, kind="reviewed_artifacts",
            ),
            artifact_commit=None,
            reasoning="Made-up passing review.",
            coverage=ReviewCoverage(
                complete=True,
                sources_reviewed=("artifact",),
                omissions=(),
                artifact_chars_total=len(rendered.decode("utf-8")),
                artifact_chars_reviewed=len(rendered.decode("utf-8")),
            ),
            backend_name="made-up",
            transcript_ref=corpus.put_artifact(b"[]", kind="transcripts"),
            cost_usd=0.0,
            execution=None,
        )

    monkeypatch.setattr(
        "crucible.workflows.tier._build_verify.build_and_verify", _gate,
    )
    monkeypatch.setattr(tier_workflow, "review", _review)
    return seen


def _tier(
    tmp_path,
    monkeypatch,
    replies,
    *,
    opt_in,
    gates: bool = False,
    clock: _Clock | None = None,
    steps=None,
    silent=None,
    route_factory=None,
    **kwargs,
):
    """Run one tier whose implementer is the real adapter.

    ``opt_in`` is ``absent`` or a value passed as the setting. Returns the
    exit code, the summary, the repository, the route, what the gates saw
    (the file's bytes at each gate) and the call records of the run.
    """

    from crucible.common.policies import ReviewPolicy

    route = (route_factory or _Route)(
        replies, steps=steps, silent=silent, clock=clock,
    )
    if clock is not None:
        monkeypatch.setattr(openai_compat, "time", clock)
        monkeypatch.setattr(call_wall_module, "time", clock)
    gate_bytes: list[str] = []
    if gates:
        seen = _gates(monkeypatch)
        kwargs.update(
            skip_build_verify=False,
            skip_review=False,
            review_policy=ReviewPolicy(rubrics=("tier_completeness",)),
        )
    else:
        seen = {"gate": [], "review": []}
    repo_box: dict[str, Path] = {}
    if gates:
        original = tier_workflow._build_verify.build_and_verify

        def _gate_reading_bytes(*args, **gate_kwargs):
            gate_bytes.append(
                repo_box["repo"].joinpath("target.py").read_text()
            )
            return original(*args, **gate_kwargs)

        monkeypatch.setattr(
            "crucible.workflows.tier._build_verify.build_and_verify",
            _gate_reading_bytes,
        )
    if opt_in != "absent":
        kwargs[_KEYWORD] = opt_in
    kwargs.setdefault("implementer_read_call_limit", _LIMIT)

    class _RepoBox:
        @property
        def repo(self):
            return repo_box.get("repo")

        @repo.setter
        def repo(self, value):
            repo_box["repo"] = value

    rc, summary, repo = _run_tier(
        tmp_path, monkeypatch, _RepoBox(),
        backend_resolver=route.resolve, **kwargs,
    )
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted((tmp_path / "corpus" / "runs").glob("*/sdk_*.json"))
    ]
    return rc, summary, repo, route, gate_bytes, seen, records


def _turn_records(records) -> list[dict]:
    return [
        payload["result"]["read_limit_write_turn"]
        for payload in records
        if isinstance(payload.get("result"), dict)
        and "read_limit_write_turn" in payload["result"]
    ]


def _slice(summary) -> dict:
    return summary["phase_1_slices"][0]


def test_case_i_the_turn_writes_nothing_and_the_edit_now_retry_follows(
    tmp_path, monkeypatch,
):
    played = {}
    for form, first_call in (
        ("absent", [_reads()]),
        (True, [_reads(), _reply(text="I would edit the file.")]),
    ):
        root = tmp_path / str(form)
        root.mkdir()
        # The edit-now retry also reaches the read limit: it ends there.
        rc, summary, repo, route, _g, _s, records = _tier(
            root, monkeypatch, [*first_call, _reads()], opt_in=form,
        )
        calls = route.calls()
        assert len(calls) == 2
        retry = calls[1]
        assert "EMPTY-DIFF RECOVERY" in _user(retry[0][0])
        assert [kind for _request, kind in retry] == ["off"]
        assert "tool_choice" not in retry[0][0]
        phase = dict(_slice(summary))
        played[str(form)] = (rc, repo.joinpath("target.py").read_text(), phase)
        if form is True:
            first = calls[0]
            assert [kind for _request, kind in first] == ["cascade", "cascade"]
            # The turn offers exactly the call's scoped write tools.
            writes = _tool_names(first[0][0]) & {
                "apply_patch", "write_source", "delete_source",
            }
            assert writes and _tool_names(first[1][0]) == writes
            assert first[1][0]["tool_choice"] == "required"
            assert first[1][0]["messages"][-1]["content"] == (
                openai_compat._READ_LIMIT_WRITE_TURN_NUDGE
            )
            assert phase.pop("first_call_read_limit_write_turn") == {
                **_record(),
                "call_stop_reason": "tool_budget_exhausted",
                "call_classification": "hard_fail_max_turns",
                "slice_went_on": ["edit_now_retry"],
            }
            assert _turn_records(records) == [_record()]
        else:
            assert len(calls[0]) == 1
            assert "first_call_read_limit_write_turn" not in phase
            assert _turn_records(records) == []
    absent, opted = played["absent"], played["True"]
    # Same class, same retry, same ending and record apart from the new field.
    assert absent[0] == opted[0] != 0
    assert absent[1] == opted[1] == _BASE
    assert opted[2]["classification"] == "hard_fail_max_turns"
    for key in ("diff_ref", "candidate_diff_sha256"):
        absent[2].pop(key, None)
        opted[2].pop(key, None)
    assert absent[2] == opted[2]


def test_case_i_a_blocked_reply_of_the_turn_does_not_stop_the_edit_now_retry(
    tmp_path, monkeypatch,
):
    played = {}
    for form, first_call in (
        ("absent", [_reads()]),
        (True, [_reads(), _reply(text="BLOCKED: made-up reason")]),
    ):
        root = tmp_path / str(form)
        root.mkdir()
        rc, summary, repo, route, _g, _s, records = _tier(
            root, monkeypatch, [*first_call, _reads()], opt_in=form,
        )
        calls = route.calls()
        # The turn wrote nothing: the edit-now retry is sent as at the base.
        assert len(calls) == 2
        assert "EMPTY-DIFF RECOVERY" in _user(calls[1][0][0])
        phase = dict(_slice(summary))
        assert phase["implementer_terminal_disposition"] is None
        played[str(form)] = (rc, repo.joinpath("target.py").read_text(), phase)
        if form is True:
            assert phase.pop("first_call_read_limit_write_turn") == {
                **_record(),
                "call_stop_reason": "tool_budget_exhausted",
                "call_classification": "hard_fail_max_turns",
                "reply_disposition": "blocked",
                "slice_went_on": ["edit_now_retry"],
            }
    absent, opted = played["absent"], played["True"]
    assert absent[0] == opted[0] != 0
    assert absent[1] == opted[1] == _BASE
    assert opted[2]["classification"] == "hard_fail_max_turns"
    for key in ("diff_ref", "candidate_diff_sha256"):
        absent[2].pop(key, None)
        opted[2].pop(key, None)
    assert absent[2] == opted[2]


def test_case_ii_the_turn_writes_and_the_call_ends_by_itself_faces_every_gate(
    tmp_path, monkeypatch,
):
    played = {}
    for form, first_call in (
        ("absent", [_reply(_patch("value = 1", "value = 2"))]),
        (True, [_reads(), _reply(_patch("value = 1", "value = 2"))]),
    ):
        root = tmp_path / str(form)
        root.mkdir()
        rc, summary, repo, route, gate_bytes, seen, records = _tier(
            root, monkeypatch, [*first_call, _reply(text="DONE")],
            opt_in=form, gates=True,
        )
        phase = dict(_slice(summary))
        if form is True:
            turn = phase.pop("first_call_read_limit_write_turn")
            assert turn.pop("call_classification").startswith("success")
            assert turn == {
                **_record(
                    writes_accepted=1, files_written=1,
                    went_on="returned_to_loop",
                ),
                "call_stop_reason": "end_turn",
                "slice_went_on": ["with_its_own_result"],
            }
            assert len(_turn_records(records)) == 1
        played[str(form)] = (
            rc,
            repo.joinpath("target.py").read_text(),
            phase["classification"],
            phase["build_verify"],
            gate_bytes,
            [kind for kind, _size in seen["review"]],
            len(route.calls()),
        )
    # The same gates ran on the same bytes, none skipped, none softened.
    assert played["absent"] == played["True"]
    rc, content, classification, build_verify, gate_bytes, reviews, calls = (
        played["True"]
    )
    assert rc == 0
    assert content == "value = 2\n"
    assert classification.startswith("success")
    assert build_verify.startswith("success")
    assert gate_bytes == ["value = 2\n"]
    assert reviews and set(reviews) == {"off"}
    assert calls == 1


def _limit_endings(kind: str):
    """The first call's script with and without the turn, for ``kind``.

    The call writes, then ends on a limit. The recovery that follows writes
    other bytes and ends by itself.
    """

    write = _reply(_patch("value = 1", "value = 2"))
    recovery = [_reply(_patch("value = 1", "value = 3")), _reply(text="DONE")]
    if kind == "turn_limit":
        # Four turns: the write, two turns refused in the write-only phase,
        # then the loop's forced finalization.
        tail = [_reply(_read()), _reply(_read()), _reply(text="summary")]
        return (
            [write, _reply(_read()), *tail, *recovery],
            [_reads(), write, *tail, *recovery],
            {"max_turns": 4},
            None,
            ("max_turns", "hard_fail_max_turns"),
        )
    if kind == "read_limit_again":
        return (
            [write, _reads(), *recovery],
            [_reads(), write, _reads(), *recovery],
            {},
            None,
            ("tool_budget_exhausted", "hard_fail_max_turns"),
        )
    assert kind == "role_wall"
    return (
        [write, *recovery],
        [_reads(), write, *recovery],
        {"implementer_main_call_wall_seconds": 10_800.0},
        ([9000.0], [4500.0, 4500.0]),
        ("timeout", "hard_fail_transport"),
    )


@pytest.mark.parametrize("kind", ["turn_limit", "read_limit_again", "role_wall"])
def test_case_iii_a_later_limit_ending_is_restored_as_at_the_base(
    tmp_path, monkeypatch, kind,
):
    base_script, turn_script, extra, steps, ending = _limit_endings(kind)
    played = {}
    for form, script in (("absent", base_script), (True, turn_script)):
        root = tmp_path / str(form)
        root.mkdir()
        clock = _Clock() if steps is not None else None
        rc, summary, repo, route, gate_bytes, _seen, records = _tier(
            root, monkeypatch, script, opt_in=form, gates=True,
            clock=clock,
            steps=(
                None if steps is None
                else steps[0] if form == "absent" else steps[1]
            ),
            silent=(
                None if steps is None else 1 if form == "absent" else 2
            ),
            **extra,
        )
        phase = dict(_slice(summary))
        turn = phase.pop("first_call_read_limit_write_turn", None)
        if form is True:
            assert turn is not None
            went_on = turn.pop("slice_went_on")
            assert (turn.pop("call_stop_reason"), turn.pop("call_classification")) == ending
            assert turn == _record(
                writes_accepted=1, files_written=1,
                went_on="returned_to_loop",
            )
            recovery = phase["incomplete_terminal_recovery"]
            assert went_on[0] == (
                "incomplete_terminal_recovery"
                if recovery["retry_attempted"]
                else "restored_without_recovery"
            )
            assert _turn_records(records) == [turn]
            # Only the first call ran inside the opt-in.
            calls = route.calls()
            assert {kind for _r, kind in calls[0]} == {"cascade"}
            assert all(
                kind == "off" for call in calls[1:] for _r, kind in call
            )
        else:
            assert turn is None
        recovery = phase["incomplete_terminal_recovery"]
        played[str(form)] = (
            rc,
            repo.joinpath("target.py").read_text(),
            phase["classification"],
            recovery,
            gate_bytes,
            summary["status"],
        )
    assert played["absent"] == played["True"]
    _rc, _content, _classification, recovery, gate_bytes, _status = (
        played["True"]
    )
    # The first call's bytes were restored and no gate saw them.
    assert recovery["restored_paths"] == ["target.py"]
    assert recovery["restored_to_pre_call_snapshot"] is True
    assert "value = 2\n" not in gate_bytes


# ---------- an ending inside the turn with no write ----------


def _bad_request() -> openai.BadRequestError:
    return openai.BadRequestError(
        "made-up bad request",
        response=httpx.Response(400, request=_REQUEST),
        body=None,
    )


class _EndingRoute(_Route):
    """``_Route`` with a failed request, an ending swap and kept accounting.

    ``fail_at`` (a request index) is answered by a non-retriable failed
    request. ``ending`` replaces the first call's error and stop reason after
    the real adapter returned it. ``accounted`` presents each call's
    accounting to the tier as complete, a fixture choice (as the role-wall
    tests make it): the adapter's own accounting of a request ended in flight
    or of a failed request is incomplete, and the tier then gives no paid
    retry at all, which the guard below shows.
    """

    def __init__(
        self, replies, *, fail_at=None, ending=None, accounted=False, **kwargs,
    ):
        super().__init__(replies, **kwargs)
        self._fail_at = fail_at
        self._ending = ending
        self._accounted = accounted
        self._invoked = 0

    def _create(self, **kwargs):
        if self._fail_at is not None and len(self.requests) == self._fail_at:
            self.requests.append((copy.deepcopy(kwargs), _opt_in_kind()))
            raise _bad_request()
        return super()._create(**kwargs)

    def resolve(self, role, *args, **kwargs):
        backend = super().resolve(role, *args, **kwargs)
        adapter_invoke = backend.invoke
        route = self

        def _invoke(invocation):
            result = adapter_invoke(invocation)
            route._invoked += 1
            if route._ending is not None and route._invoked == 1:
                result = dataclasses.replace(result, **route._ending)
            if route._accounted:
                result = dataclasses.replace(
                    result,
                    usage=Usage(
                        input_tokens=result.usage.input_tokens,
                        output_tokens=result.usage.output_tokens,
                        cost_usd=0.0,
                    ),
                    completeness=_COMPLETE_EXECUTION,
                    pricing_evidence=None,
                )
            return result

        backend.invoke = _invoke
        return backend


def _ending_route(**options):
    def _factory(replies, **kwargs):
        return _EndingRoute(replies, **options, **kwargs)

    return _factory


_WALL = {"implementer_main_call_wall_seconds": 10_800.0}


def _in_turn_endings(kind: str):
    """The opted first call's script for an ending inside the turn.

    Returns the replies before the edit-now retry, the run's extra keywords,
    the clock steps, the silent request, the failed request, the first
    call's stop reason and the turn record's changed fields.
    """

    if kind == "role_wall":
        # The reads take 9,000 s of the 10,800 s wall; the turn's request is
        # sent with the 1,800 s left and is never answered.
        return [_reads()], _WALL, [9000.0], 1, None, "timeout", {}
    if kind == "request_bound":
        # The turn's request is never answered: the client gives up at the
        # request's own bound, long before the wall.
        return [_reads()], _WALL, [100.0], 1, None, "timeout", {}
    if kind == "failed_request":
        return [_reads()], {}, None, None, 1, "error", {}
    assert kind == "blocked_reply_then_wall"
    # The turn's reply has no tool call, is cut at the output limit and
    # begins with BLOCKED; its one write-only recovery request is sent with
    # the wall's last 1,700 s and is never answered.
    cut = _stub_response(
        "BLOCKED: made-up reason", finish_reason="length",
    )
    return (
        [_reads(), cut], _WALL, [9000.0, 100.0], 2, None, "timeout",
        {"reply_cut": True, "cut_recovery_used": True},
    )


@pytest.mark.parametrize(
    "kind",
    ["role_wall", "request_bound", "failed_request", "blocked_reply_then_wall"],
)
def test_an_ending_inside_the_turn_with_no_write_gets_the_edit_now_retry(
    tmp_path, monkeypatch, kind,
):
    first_call, extra, steps, silent, fail_at, stop, changed = (
        _in_turn_endings(kind)
    )
    played = {}
    for form in ("absent", True):
        root = tmp_path / str(form)
        root.mkdir()
        # Without the setting the first call ends at the denial, in one
        # request; with it the turn's request is sent and ended. The edit-now
        # retry then also reaches the read limit and ends there.
        script = [_reads(), _reads()] if form == "absent" else [
            *first_call, _reads(),
        ]
        rc, summary, repo, route, _g, _s, records = _tier(
            root, monkeypatch, script, opt_in=form,
            clock=_Clock() if steps is not None else None,
            steps=(
                None if steps is None
                else [steps[0]] if form == "absent" else steps
            ),
            silent=None if form == "absent" else silent,
            route_factory=_ending_route(
                fail_at=None if form == "absent" else fail_at,
                accounted=True,
            ),
            **extra,
        )
        calls = route.calls()
        # One edit-now retry, outside the opt-in, under its own turn limit.
        assert len(calls) == 2
        retry = calls[1]
        assert "EMPTY-DIFF RECOVERY" in _user(retry[0][0])
        assert [kind_ for _request, kind_ in retry] == ["off"]
        phase = dict(_slice(summary))
        assert phase["implementer_terminal_disposition"] is None
        played[str(form)] = (rc, repo.joinpath("target.py").read_text(), phase)
        if form is True:
            assert {kind_ for _r, kind_ in calls[0]} == {"cascade"}
            assert len(calls[0]) == 2 + bool(changed)
            turn = phase.pop("first_call_read_limit_write_turn")
            expected = {
                **_record(went_on="ended_in_turn", **changed),
                "call_stop_reason": stop,
                "call_classification": "hard_fail_transport",
                "slice_went_on": ["edit_now_retry"],
            }
            if kind == "blocked_reply_then_wall":
                expected["reply_disposition"] = "blocked"
            assert turn == expected
            assert "``hard_fail_transport``" in _user(retry[0][0])
        else:
            assert len(calls[0]) == 1
    absent, opted = played["absent"], played["True"]
    # The slice goes on as at the base: the same retry, the same ending.
    assert absent[0] == opted[0] != 0
    assert absent[1] == opted[1] == _BASE
    assert opted[2]["classification"] == "hard_fail_max_turns"
    for key in ("diff_ref", "candidate_diff_sha256"):
        absent[2].pop(key, None)
        opted[2].pop(key, None)
    assert absent[2] == opted[2]


@pytest.mark.parametrize("setting", ["absent", True])
def test_a_transport_ending_before_the_read_limit_gets_no_retry(
    tmp_path, monkeypatch, setting,
):
    # One read, under the limit; the next request fails for good.
    rc, summary, repo, route, _g, _s, records = _tier(
        tmp_path, monkeypatch, [_reply(_read()), _reads()], opt_in=setting,
        route_factory=_ending_route(fail_at=1, accounted=True),
    )

    calls = route.calls()
    assert len(calls) == 1
    phase = _slice(summary)
    assert phase["classification"] == "hard_fail_transport"
    assert "first_call_read_limit_write_turn" not in phase
    assert _turn_records(records) == []
    assert rc != 0
    assert repo.joinpath("target.py").read_text() == _BASE


@pytest.mark.parametrize(
    "kind", ["role_wall", "request_bound", "failed_request"],
)
def test_an_ending_inside_the_turn_with_accounting_debt_gets_no_retry(
    tmp_path, monkeypatch, kind,
):
    first_call, extra, steps, silent, fail_at, stop, _changed = (
        _in_turn_endings(kind)
    )
    # The adapter's own accounting: the request ended in flight, or the
    # failed request, leaves the call's usage incomplete.
    rc, summary, repo, route, _g, _s, records = _tier(
        tmp_path, monkeypatch, [*first_call, _reads()], opt_in=True,
        clock=_Clock() if steps is not None else None,
        steps=steps, silent=silent,
        route_factory=_ending_route(fail_at=fail_at),
        **extra,
    )

    calls = route.calls()
    assert len(calls) == 1
    assert _turn_records(records) == [_record(went_on="ended_in_turn")]
    turn = _slice(summary)["first_call_read_limit_write_turn"]
    assert turn["call_stop_reason"] == stop
    assert turn["call_classification"] == "hard_fail_transport"
    assert turn["slice_went_on"] == ["with_its_own_result"]
    assert rc != 0
    assert repo.joinpath("target.py").read_text() == _BASE


@pytest.mark.parametrize(
    ("ending", "classification"),
    [
        (
            {
                "error": ExternalCancellation(
                    cause="made-up", message="made-up stop",
                ),
                "stop_reason": "cancelled",
            },
            "hard_fail_cancellation",
        ),
        (
            {
                "error": ContentRejected(message="made-up refusal"),
                "stop_reason": "error",
            },
            "hard_fail_content_rejected",
        ),
    ],
    ids=["cancellation", "content_rejected"],
)
def test_a_cancelled_or_rejected_call_inside_the_turn_gets_no_retry(
    tmp_path, monkeypatch, ending, classification,
):
    first_call, extra, steps, silent, _fail_at, _stop, _changed = (
        _in_turn_endings("role_wall")
    )
    rc, summary, repo, route, _g, _s, records = _tier(
        tmp_path, monkeypatch, [*first_call, _reads()], opt_in=True,
        clock=_Clock(), steps=steps, silent=silent,
        route_factory=_ending_route(ending=ending, accounted=True),
        **extra,
    )

    calls = route.calls()
    # The turn was given and the call ended inside it with no write, but
    # its ending is not the transport class: no edit-now retry.
    assert len(calls) == 1
    assert _turn_records(records) == [_record(went_on="ended_in_turn")]
    slices = summary.get("phase_1_slices") or []
    if slices:
        turn = slices[0]["first_call_read_limit_write_turn"]
        assert turn["call_classification"] == classification
        assert turn["slice_went_on"] == ["with_its_own_result"]
    assert rc != 0
    assert repo.joinpath("target.py").read_text() == _BASE


def test_a_turn_that_wrote_then_met_the_wall_takes_the_restore_path(
    tmp_path, monkeypatch,
):
    _base_script, turn_script, extra, steps, _ending = _limit_endings(
        "role_wall",
    )
    rc, summary, repo, route, gate_bytes, _seen, records = _tier(
        tmp_path, monkeypatch, turn_script, opt_in=True, gates=True,
        clock=_Clock(), steps=steps[1], silent=2,
        route_factory=_ending_route(accounted=True),
        **extra,
    )

    phase = _slice(summary)
    turn = phase["first_call_read_limit_write_turn"]
    assert turn["call_classification"] == "hard_fail_transport"
    assert turn["writes_accepted"] == 1
    assert turn["went_on"] == "returned_to_loop"
    # Restored, then the one recovery of a call that wrote: no edit-now retry.
    assert turn["slice_went_on"] == ["incomplete_terminal_recovery"]
    recovery = phase["incomplete_terminal_recovery"]
    assert recovery["restored_paths"] == ["target.py"]
    assert recovery["retry_attempted"] is True
    calls = route.calls()
    assert len(calls) == 2
    assert "EMPTY-DIFF RECOVERY" not in _user(calls[1][0][0])
    assert "INCOMPLETE-TERMINAL RECOVERY" in _user(calls[1][0][0])
    assert "value = 2\n" not in gate_bytes


def test_the_build_feedback_retry_keeps_the_stop(tmp_path, monkeypatch):
    from tests import test_tier_build_progress_retry as progress

    outcomes = [progress._failure(progress.FAILURE_A), progress._success()]

    def _gate(*args, **kwargs):
        from crucible.workflows import _build_verify

        outcome = outcomes.pop(0)
        _build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="made_up_gate_stub",
            succeeded=outcome.classification.startswith("success"),
        )
        return outcome

    monkeypatch.setattr(
        "crucible.workflows.tier._build_verify.build_and_verify", _gate,
    )
    _rc, _summary, _repo, route, _g, _s, _records = _tier(
        tmp_path, monkeypatch,
        [
            _reads(), _reply(_patch("value = 1", "value = 2")),
            _reply(text="DONE"),
            # The build-feedback retry reaches the read limit: it ends there.
            _reads(),
        ],
        opt_in=True, skip_build_verify=False, build_retries=1,
    )

    calls = route.calls()
    assert [kind for _r, kind in calls[0]] == ["cascade"] * 3
    retry = calls[1]
    assert [kind for _r, kind in retry] == ["off"]
    assert len(retry) == 1


def test_the_incomplete_terminal_recovery_keeps_the_stop(tmp_path, monkeypatch):
    rc, summary, repo, route, _g, _s, _records = _tier(
        tmp_path, monkeypatch,
        [
            _reads(), _reply(_patch("value = 1", "value = 2")),
            # The second arrival at the limit ends the first call.
            _reads(),
            # The recovery reaches the read limit: it ends there.
            _reads(),
        ],
        opt_in=True,
    )

    calls = route.calls()
    assert [kind for _r, kind in calls[0]] == ["cascade"] * 3
    assert [kind for _r, kind in calls[1]] == ["off"]
    assert "tool_choice" not in calls[1][0][0]
    assert len(calls) == 2
    assert rc != 0
    assert repo.joinpath("target.py").read_text() == _BASE
    turn = _slice(summary)["first_call_read_limit_write_turn"]
    assert turn["slice_went_on"] == ["incomplete_terminal_recovery"]
    assert turn["call_stop_reason"] == "tool_budget_exhausted"


def test_a_gating_review_and_the_attack_phase_do_not_get_the_turn(
    tmp_path, monkeypatch,
):
    seen_attack: list[str] = []

    def _breach_main(argv, **_kwargs):
        seen_attack.append(_opt_in_kind())
        return 1

    monkeypatch.setattr(
        tier_workflow.breach_workflow,
        "validate_breach_observation_runner",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(tier_workflow.breach_workflow, "main", _breach_main)

    _rc, _summary, _repo, route, gate_bytes, seen, _records = _tier(
        tmp_path, monkeypatch,
        [_reads(), _reply(_patch("value = 1", "value = 2")), _reply(text="DONE")],
        opt_in=True, gates=True, breach_policy=BreachPolicy(enabled=True),
    )

    assert [kind for _r, kind in route.calls()[0]] == ["cascade"] * 3
    assert gate_bytes == ["value = 2\n"]
    assert set(kind for kind, _size in seen["review"]) <= {"off"}
    assert seen_attack == ["off"]


@pytest.mark.parametrize("setting", [None, True])
def test_planners_do_not_get_the_turn_and_architect_forwards_the_setting(
    tmp_path, monkeypatch, setting,
):
    from crucible.workflows import architect
    from crucible.workflows._benchmark_planning import BenchmarkPlanningPolicy

    from tests.test_benchmark_planning_budget import (
        _install_pool,
        _tier_boundary,
    )
    from tests.test_plan_competition import Backend, _repo

    _, root, corpus, _ = _repo(tmp_path)
    _install_pool(monkeypatch)
    tier_calls = _tier_boundary(monkeypatch, corpus, root)
    seen: list[str] = []
    raw_invoke = Backend.invoke

    def _observed(backend, invocation):
        seen.append(_opt_in_kind())
        return raw_invoke(backend, invocation)

    monkeypatch.setattr(Backend, "invoke", _observed)
    extra = {} if setting is None else {_KEYWORD: setting}
    architect.run_architect(
        spec=corpus.spec_dir, cwd=str(root), budget_usd=10,
        planning_policy=BenchmarkPlanningPolicy(
            execution_fingerprint="sha256:" + "d" * 64,
        ),
        enable_source_tools=True,
        **extra,
    )

    assert seen and set(seen) == {"off"}
    assert len(tier_calls) == 1
    if setting is None:
        # Called exactly as before: the keyword is not passed.
        assert _KEYWORD not in tier_calls[0]
    else:
        assert tier_calls[0][_KEYWORD] is True


def _calls_of_the_capture() -> list[ast.Call]:
    tree = ast.parse(Path(tier_workflow.__file__).read_text(encoding="utf-8"))
    return [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None)
        == "_invoke_implementer_with_terminal_capture"
    ]


def _phase_of(call: ast.Call) -> str:
    for keyword in call.keywords:
        if keyword.arg == "phase":
            return ast.unparse(keyword.value)
    raise AssertionError("every implementer call names its phase")


@pytest.mark.parametrize(
    "kind",
    [
        "incomplete_terminal_recovery",
        "scope_escape_retry",
        "edit_now_retry",
        "declared_create_retry",
        "test_evidence_retry",
        "build_feedback_retry",
        "review_retry",
        "review_conflict_reconciliation",
    ],
)
def test_no_other_implementer_call_site_passes_the_opt_in(kind):
    calls = _calls_of_the_capture()
    opted = [
        call for call in calls
        if any(k.arg == "read_limit_write_turn_records" for k in call.keywords)
    ]
    # Exactly two sites pass it: the slice's first call and the
    # review-feedback retry call.
    assert sorted(_phase_of(call) for call in opted) == [
        "'initial_implementer'", "'review_retry_implementer'",
    ]
    source = Path(tier_workflow.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    helper = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_invoke_retry_with_checkpoint"
    )
    assert "read_limit_write_turn" not in ast.unparse(helper)
    others = {_phase_of(call) for call in calls} - {"'initial_implementer'"}
    phase_of_kind = {
        "review_retry": "'review_retry_implementer'",
        "review_conflict_reconciliation": (
            "'review_conflict_reconciliation_implementer'"
        ),
    }
    assert phase_of_kind.get(kind, "f'retry_implementer:{label}'") in others
    # The tier enters the bridge opt-in in exactly one place, the proxy.
    entered = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and getattr(node.func, "id", None) == "read_limit_write_turn"
    ]
    assert len(entered) == 1
    assert "before_any_write=True" in inspect.getsource(
        tier_workflow._MutationTerminalObservingBackend.invoke
    )


@pytest.mark.parametrize("setting", ["absent", False])
def test_without_the_setting_the_tier_plays_exactly_as_before(
    tmp_path, monkeypatch, setting,
):
    rc, summary, repo, route, _g, _s, records = _tier(
        tmp_path, monkeypatch,
        [
            _reads(),
            _reply(_patch("value = 1", "value = 2")), _reply(text="DONE"),
        ],
        opt_in=setting,
    )

    calls = route.calls()
    # Today's tier: the first call ends at the denial in one request; the
    # edit-now retry writes.
    assert [len(call) for call in calls] == [1, 2]
    assert {kind for call in calls for _r, kind in call} == {"off"}
    assert rc == 0
    assert repo.joinpath("target.py").read_text() == "value = 2\n"
    assert "first_call_read_limit_write_turn" not in _slice(summary)
    assert records
    assert _turn_records(records) == []
    events = (tmp_path / "corpus" / "runs").glob("*/events.jsonl")
    for path in events:
        assert "first_call_read_limit_write_turn" not in path.read_text(
            encoding="utf-8",
        )


def test_the_two_runs_without_the_setting_are_identical(tmp_path, monkeypatch):
    played = []
    for index, setting in enumerate(("absent", False)):
        root = tmp_path / f"run{index}"
        root.mkdir()
        rc, summary, _repo, route, _g, _s, records = _tier(
            root, monkeypatch,
            [
                _reads(),
                _reply(_patch("value = 1", "value = 2")), _reply(text="DONE"),
            ],
            opt_in=setting,
        )
        # The prompts name each run's own folders; compare the shape of
        # every request: its message count, tools and tool choice.
        requests = [
            (
                len(request["messages"]),
                sorted(_tool_names(request)) if request.get("tools") else [],
                request.get("tool_choice"),
                kind,
            )
            for request, kind in route.requests
        ]
        played.append((
            rc,
            requests,
            [
                (payload["result"]["stop_reason"],
                 sorted(payload["result"]))
                for payload in records
            ],
            _slice(summary)["classification"],
            _slice(summary)["incomplete_terminal_recovery"],
            summary["status"],
        ))
    assert played[0] == played[1]


# ---------- the setting: passed explicitly, recorded; no limit moved ----------


@pytest.mark.parametrize("value", [1, "yes", None, 0])
@pytest.mark.parametrize("entrypoint", ["run_tier", "run_architect"])
def test_a_setting_that_is_not_a_bool_is_refused(tmp_path, value, entrypoint):
    from crucible.workflows import architect

    kwargs = {
        "spec": tmp_path / "missing-spec",
        "cwd": str(tmp_path),
        _KEYWORD: value,
    }
    if entrypoint == "run_tier":
        kwargs["tier_id"] = "t0"
        call = tier_workflow.run_tier
    else:
        call = architect.run_architect
    with pytest.raises(ValueError, match=_KEYWORD):
        call(**kwargs)
    assert not list(tmp_path.iterdir())


def test_the_benchmark_workflow_turns_it_on_and_records_the_rule(
    tmp_path, monkeypatch,
):
    from crucible.workflows import deepswe as wf

    from tests.test_deepswe_planner_output_allowance import _route
    from tests.test_workflows_deepswe import (
        _build_corpus,
        _emit_summary_payload,
    )

    manifest = _build_corpus(tmp_path)
    args = wf._parse_args([
        "--spec", str(tmp_path / "s"), "--dataset", str(manifest),
        "--implement", "--budget-usd-per-instance", "12",
        "--backend-config", str(_route(tmp_path, planner_extra=None)),
    ])
    inst = wf._load_and_filter(args)[0]
    kwargs = wf._build_run_architect_kwargs(
        args=args, inst=inst, instance_spec_dir=tmp_path / "instance",
        container_id="author", instance_log_dir=tmp_path / "logs",
        host_workspace=tmp_path / "workspace", budget_usd=12.0,
    )
    assert kwargs[_KEYWORD] is True

    assert wf.CASCADE_FIRST_CALL_READ_LIMIT_WRITE_TURN == {
        "rule": "one_write_only_turn_at_read_limit_first_call_no_write.v1",
        "bridge": "openai_compat",
    }
    (tmp_path / "cascade").mkdir()
    cascade = _emit_summary_payload(
        tmp_path / "cascade",
        [{"task_id": "t0", "ext_id": "e0", "status": "resolved"}],
        tasks_selected=1, tasks_not_started=0,
    )
    assert cascade["cascade_policy"] == {
        "read_limit_write_turn": wf.CASCADE_FIRST_CALL_READ_LIMIT_WRITE_TURN,
        "retry_read_limit_write_turn": (
            wf.CASCADE_REVIEW_RETRY_READ_LIMIT_WRITE_TURN
        ),
    }
    # The single call's own rule is unchanged.
    assert wf.SINGLE_CALL_READ_LIMIT_WRITE_TURN == {
        "rule": "one_write_only_turn_at_read_limit.v2",
        "bridge": "openai_compat",
    }
    assert "read_limit_write_turn=True" in inspect.getsource(
        wf._single_call_implement_args
    )


def test_other_backends_do_not_read_the_opt_in():
    root = Path(openai_compat.__file__).resolve().parent
    readers = sorted(
        path.name for path in root.glob("*.py")
        if "_READ_LIMIT_WRITE_TURN" in path.read_text(encoding="utf-8")
        or "read_limit_write_turn" in path.read_text(encoding="utf-8")
    )
    # The bridge reads it; the call record names its field. Every other
    # backend keeps the stop at the read limit.
    assert readers == ["_sdk_debug.py", "openai_compat.py"]


def test_no_limit_moves():
    from crucible.workflows import architect
    from crucible.workflows import deepswe as wf

    for entrypoint in (tier_workflow.run_tier, architect.run_architect):
        parameters = inspect.signature(entrypoint).parameters
        assert parameters["implementer_read_call_limit"].default == 96
        assert parameters[_KEYWORD].default is False
    assert wf.SINGLE_CALL_READ_CALL_LIMIT == 96
    assert tier_workflow._EMPTY_IMPLEMENTATION_RETRIES == 1
    assert tier_workflow._EMPTY_IMPLEMENTATION_RETRY_MAX_TURNS == 24
    assert tier_workflow._INCOMPLETE_TERMINAL_RECOVERY_MAX_TURNS == 24
    assert "hard_fail_max_turns" in (
        tier_workflow._EMPTY_IMPLEMENTATION_RETRY_CLASSES
    )
    assert "hard_fail_max_turns" in (
        tier_workflow._NONAUTHORIZING_TERMINAL_MUTATION_CLASSES
    )

