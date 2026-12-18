# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A cut reply of the write-only turn at the read limit (single call only).

Inside the ``read_limit_write_turn`` opt-in, the one write-only turn a call
gets at the consecutive-read limit used to end the call on any reply without
a tool call. A reply of that turn cut at the output limit now gets the one
bounded write-only recovery request that a tool-less cut gets elsewhere in
the loop: the same fixed nudge, write tools only, reads still refused. It
shares the call's one-use recovery flags, so a call gets at most one such
request, whichever of a cut or a refused write comes first. A reply that
ends by itself, a recovery cut again, a recovery with no write and a
recovery whose write is refused all end the call as the turn did before.
The cascade never runs inside the opt-in and is unchanged.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    Invocation,
    InvocationResult,
    MaxTurnsExceeded,
    Usage,
)
from crucible.backends import openai_compat
from crucible.backends.openai_compat import OpenAIBackend
from crucible.tools._dispatch_budget import ProgressBoundedMutatingToolSet
from crucible.workflows import tier as tier_workflow

from tests.test_backends_openai_compat import _stub_response
from tests.test_single_call_read_limit_write_turn import (
    _LIMIT,
    _ScriptedWrites,
    _TierReadLimitBackend,
    _UnusedStack,
    _assert_read_limit_end,
    _assert_write_turn,
    _limit_events,
    _reply,
    _run,
    _tool_names,
    _tool_results,
    _zero_priced_test_model,  # noqa: F401 (autouse fixture)
)
from tests.test_workflows_tier_empty_diff_retry import (
    _COMPLETE_EXECUTION,
    _run as _run_tier,
)

_RECOVERY_PHASE = "read_limit_length_recovery"


def _cut(text: str | None = None, *, out_tokens: int = 64):
    """A reply cut at the output limit with no tool call."""

    return _stub_response(text, out_tokens=out_tokens, finish_reason="length")


def _streak():
    return _reply("lookup", "lookup", "lookup")


def _request_names(result) -> list[str | None]:
    return [
        event.name
        for event in result.execution_trace.events
        if event.kind == "request"
    ]


def _recovery_requests(result) -> int:
    return sum(
        1 for name in _request_names(result)
        if name is not None and name.startswith(_RECOVERY_PHASE + "_")
    )


def _assert_recovery_request(request) -> None:
    """The one recovery: write tools only, a required call, the fixed nudge
    of the write-only completion after a cut, after the cut reply."""

    assert request["tool_choice"] == "required"
    assert _tool_names(request) == {"apply_patch"}
    assert request["messages"][-1] == {
        "role": "user",
        "content": openai_compat._LENGTH_WRITE_COMPLETION_NUDGE,
    }
    assert request["messages"][-2]["role"] == "assistant"


def _without_timeout(calls) -> list[dict]:
    return [
        {key: value for key, value in call.items() if key != "timeout"}
        for call in calls
    ]


# ---------- (a) and (d): one recovery; a second cut ends the call ----------


def test_the_nudge_is_the_fixed_text_of_the_write_only_completion():
    assert openai_compat._LENGTH_WRITE_COMPLETION_NUDGE == (
        "Bounded implementation completion: the previous response hit its "
        "output limit before applying a write. Investigation is over. Use one "
        "available scoped write tool NOW to complete the requested "
        "implementation. Do not read, test, or ask for another turn."
    )


@pytest.mark.parametrize("cut_text", [None, "partial"], ids=["empty", "text"])
def test_a_cut_turn_gets_one_recovery_and_a_second_cut_ends_the_call(
    cut_text,
):
    result, dispatched, calls = _run(
        [_streak(), _cut(cut_text), _cut(), _stub_response("never sent")],
        opt_in=True,
    )

    assert len(calls) == 3
    _assert_write_turn(calls[1])
    _assert_recovery_request(calls[2])
    assert calls[2]["messages"][-2]["content"] == (cut_text or "")
    assert _request_names(result) == [
        "tool_round_1_attempt_1",
        "read_limit_write_turn_round_2_attempt_1",
        f"{_RECOVERY_PHASE}_round_3_attempt_1",
    ]
    assert _recovery_requests(result) == 1
    # No write was made; the reads stayed refused.
    assert dispatched == [("lookup", {}), ("lookup", {})]
    _assert_read_limit_end(result, turns_used=3)


def test_reads_stay_refused_in_the_recovery():
    result, dispatched, calls = _run(
        [_streak(), _cut(), _reply("lookup"), _stub_response("never sent")],
        opt_in=True,
    )

    assert len(calls) == 3
    _assert_recovery_request(calls[2])
    # The read in the recovery was not dispatched and made no write.
    assert dispatched == [("lookup", {}), ("lookup", {})]
    _assert_read_limit_end(result, turns_used=3)


# ---------- (b): an accepted write in the recovery goes on ----------


def test_an_accepted_write_in_the_recovery_goes_on_as_in_the_turn():
    recovered, recovered_dispatched, recovered_calls = _run(
        [_streak(), _cut(), _reply("apply_patch"), _stub_response("DONE")],
        opt_in=True,
    )
    # Today's accepted write in the turn itself, for comparison.
    written, written_dispatched, written_calls = _run(
        [_streak(), _reply("apply_patch"), _stub_response("DONE")],
        opt_in=True,
    )

    assert len(recovered_calls) == 4
    _assert_recovery_request(recovered_calls[2])
    # Back in the normal loop with every tool, as after the turn's write.
    assert "tool_choice" not in recovered_calls[3]
    assert _tool_names(recovered_calls[3]) == _tool_names(written_calls[2])
    assert recovered_dispatched == written_dispatched == [
        ("lookup", {}), ("lookup", {}), ("apply_patch", {"patch": "p"}),
    ]
    for result in (recovered, written):
        assert result.stop_reason == "end_turn"
        assert result.error is None
        assert result.final_message == "DONE"
        assert _limit_events(result) == ["tool_dispatch_budget"]


def test_after_the_recovery_wrote_a_later_read_limit_ends_the_call():
    result, dispatched, calls = _run(
        [
            _streak(),
            _cut(),
            _reply("apply_patch"),
            _streak(),
            _stub_response("never sent"),
        ],
        opt_in=True,
    )

    # The write reset the read counter; the second denial is today's stop.
    assert len(calls) == 4
    assert [name for name, _args in dispatched] == [
        "lookup", "lookup", "apply_patch", "lookup", "lookup",
    ]
    assert result.stop_reason == "tool_budget_exhausted"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert result.error.turns_used == 4
    assert _limit_events(result) == [
        "tool_dispatch_budget", "tool_dispatch_budget",
    ]
    assert _recovery_requests(result) == 1


def test_after_the_recovery_wrote_a_later_cut_gets_no_second_recovery():
    result, _dispatched, calls = _run(
        [
            _streak(),
            _cut(),
            _reply("apply_patch"),
            _reply("apply_patch"),
            _cut(),
            _stub_response("never sent"),
        ],
        opt_in=True,
        write_results=("OK: applied", "ERROR: refused"),
    )

    # The later cut, with the write obligation open again, would have
    # had the write-only completion; that allowance is spent.
    assert len(calls) == 5
    assert _recovery_requests(result) == 1
    assert not any(
        (name or "").startswith("length_write_recovery_")
        for name in _request_names(result)
    )
    assert result.stop_reason == "max_turns"


# ---------- (c): a reply that ends by itself ends the call at once ----------


@pytest.mark.parametrize(
    "turn_reply",
    [
        pytest.param(_stub_response("I would edit the file."), id="prose"),
        pytest.param(_stub_response(None), id="empty-stop"),
        pytest.param(
            _stub_response(None, finish_reason="content_filter"),
            id="other-finish-reason",
        ),
    ],
)
def test_a_turn_reply_that_ends_by_itself_ends_the_call_at_once(turn_reply):
    result, dispatched, calls = _run(
        [_streak(), turn_reply, _stub_response("never sent")],
        opt_in=True,
    )

    assert len(calls) == 2
    _assert_write_turn(calls[1])
    assert dispatched == [("lookup", {}), ("lookup", {})]
    assert _recovery_requests(result) == 0
    _assert_read_limit_end(result, turns_used=2)


# ---------- (e): refused writes; the flags are shared in both orders ----------


def test_a_recovery_with_only_refused_writes_ends_the_call():
    result, dispatched, calls = _run(
        [
            _streak(),
            _cut(),
            _reply("apply_patch"),
            _stub_response("never sent"),
        ],
        opt_in=True,
        write_results=("ERROR: refused",),
    )

    assert len(calls) == 3
    _assert_recovery_request(calls[2])
    assert [name for name, _args in dispatched] == [
        "lookup", "lookup", "apply_patch",
    ]
    assert _recovery_requests(result) == 1
    _assert_read_limit_end(result, turns_used=3)


def test_a_refused_write_then_a_cut_gets_one_recovery_only():
    result, dispatched, calls = _run(
        [
            _streak(),
            _reply("apply_patch"),
            _cut(),
            _stub_response("never sent"),
        ],
        opt_in=True,
        write_results=("ERROR: refused",),
    )

    # The refused write took the one recovery; its cut reply ends the call.
    assert len(calls) == 3
    _assert_write_turn(calls[1])
    assert "Bounded source-edit recovery" in calls[2]["messages"][-1]["content"]
    assert _recovery_requests(result) == 0
    assert [name for name, _args in dispatched] == [
        "lookup", "lookup", "apply_patch",
    ]
    _assert_read_limit_end(result, turns_used=3)


def test_a_cut_then_a_refused_write_gets_one_recovery_only():
    result, _dispatched, calls = _run(
        [
            _streak(),
            _cut(),
            _reply("apply_patch"),
            _reply("apply_patch"),
            _stub_response("never sent"),
        ],
        opt_in=True,
        write_results=("ERROR: refused", "OK: applied"),
    )

    # The cut took the one recovery; its refused write gets no further one.
    assert len(calls) == 3
    _assert_recovery_request(calls[2])
    assert _recovery_requests(result) == 1
    _assert_read_limit_end(result, turns_used=3)


# ---------- the recovery's own bounds ----------


def test_a_cut_turn_on_the_last_allowed_turn_gets_no_recovery():
    result, _dispatched, calls = _run(
        [_streak(), _cut(), _stub_response("never sent")],
        opt_in=True,
        max_turns=2,
    )

    assert len(calls) == 2
    _assert_read_limit_end(result, turns_used=2)
    assert result.error.turns_limit == 2


def test_a_cut_turn_over_the_budget_gets_no_recovery():
    result, _dispatched, calls = _run(
        [
            _streak(),
            _cut(out_tokens=2_000_000),
            _stub_response("never sent"),
        ],
        opt_in=True,
        model="priced",
        budget_usd=1.0,
    )

    assert len(calls) == 2
    _assert_read_limit_end(result, turns_used=2)


def test_a_cut_turn_after_the_earlier_cut_completion_gets_no_recovery():
    """The write-only completion after a cut was spent before the limit."""

    inner = _ScriptedWrites()
    backend = OpenAIBackend(model="x", capability="workspace_write")
    backend.attach_toolset(ProgressBoundedMutatingToolSet(
        inner, max_consecutive_read_calls=_LIMIT,
    ))
    calls: list[dict] = []
    script = iter([
        _cut(),
        _reply("apply_patch"),
        _streak(),
        _cut(),
        _stub_response("never sent"),
    ])

    def _create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        return next(script)

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    with (
        openai_compat.read_limit_write_turn(),
        openai_compat.output_limit_continuation(),
    ):
        result = backend.invoke(Invocation(
            system="s", user="u", tools=None, max_turns=30, budget_usd=None,
        ))

    assert len(calls) == 4
    assert calls[1]["messages"][-1]["content"] == (
        openai_compat._LENGTH_WRITE_COMPLETION_NUDGE
    )
    _assert_write_turn(calls[3])
    assert _recovery_requests(result) == 0
    assert result.stop_reason == "tool_budget_exhausted"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert result.error.turns_used == 4


# ---------- (f): with the switch off nothing changes ----------


def test_with_the_switch_off_a_cut_script_is_the_base_call():
    """Without the opt-in the denied read ends the call: one request, and
    the request, the record and the result do not depend on what the
    script would have sent next."""

    runs = [
        _run(copy.deepcopy(script), opt_in=False)
        for script in (
            [_streak(), _cut(), _cut()],
            [_streak(), _stub_response("I would edit the file.")],
            [_streak()],
        )
    ]

    for result, dispatched, calls in runs:
        assert len(calls) == 1
        assert "tool_choice" not in calls[0]
        assert _tool_names(calls[0]) == {"lookup", "apply_patch"}
        assert calls[0]["messages"][:2] == [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
        ]
        assert dispatched == [("lookup", {}), ("lookup", {})]
        assert _request_names(result) == ["tool_round_1_attempt_1"]
        _assert_read_limit_end(result, turns_used=1)
    first = runs[0]
    for other in runs[1:]:
        assert _without_timeout(first[2]) == _without_timeout(other[2])
        assert first[0].transcript == other[0].transcript
        assert [
            (event.kind, event.name)
            for event in first[0].execution_trace.events
        ] == [
            (event.kind, event.name)
            for event in other[0].execution_trace.events
        ]
        assert first[0].stop_reason == other[0].stop_reason
        assert str(first[0].error) == str(other[0].error)


def test_with_the_switch_off_the_cut_completion_sends_the_same_bytes():
    """The cut completion outside the turn still sends its fixed text."""

    result, _dispatched, calls = _run(
        [_cut(), _reply("apply_patch")],
        opt_in=False,
    )

    assert len(calls) == 2
    assert calls[1]["tool_choice"] == "required"
    assert _tool_names(calls[1]) == {"apply_patch"}
    assert calls[1]["messages"][-1] == {
        "role": "user",
        "content": (
            "Bounded implementation completion: the previous response hit "
            "its output limit before applying a write. Investigation is "
            "over. Use one available scoped write tool NOW to complete the "
            "requested implementation. Do not read, test, or ask for another "
            "turn."
        ),
    }
    assert _request_names(result) == [
        "tool_round_1_attempt_1",
        "length_write_recovery_round_2_attempt_1",
    ]
    assert result.stop_reason == "max_turns"


# ---------- (g): the cascade (tier) call is unchanged ----------


def test_the_tier_proxy_with_a_cut_script_stops_at_the_denial():
    seen: list[bool] = []
    requests: list[int] = []

    class _Probe:
        name = "probe"
        model = "probe-model"

        def invoke(self, invocation):
            seen.append(openai_compat._READ_LIMIT_WRITE_TURN.get())
            result, _dispatched, calls = _run(
                [_streak(), _cut(), _cut()], opt_in=seen[-1],
            )
            requests.append(len(calls))
            return result

    result = tier_workflow._MutationTerminalObservingBackend(
        _Probe(), _UnusedStack(), output_limit_continuation=True,
    ).invoke(Invocation(
        system="s", user="u", tools=None, max_turns=30, budget_usd=None,
    ))

    assert seen == [False]
    assert requests == [1]
    assert _request_names(result) == ["tool_round_1_attempt_1"]
    _assert_read_limit_end(result, turns_used=1)


def test_the_tier_call_with_a_cut_script_takes_its_retry_as_before(
    tmp_path, monkeypatch,
):
    backend = _TierReadLimitBackend(
        [
            [_streak(), _cut(), _cut(), _stub_response("never sent")],
            [_reply("apply_patch"), _stub_response("DONE")],
        ],
        [("target.py", "unused\n"), ("target.py", "value = 3\n")],
    )

    rc, summary, repo = _run_tier(
        tmp_path, monkeypatch, backend, budget_usd=12, max_turns=90,
    )

    assert rc == 0
    assert backend.opt_in_seen == [False, False]
    assert backend.requests == [1, 2]
    assert backend.stop_reasons == ["tool_budget_exhausted", "end_turn"]
    assert [call.max_turns for call in backend.invocations] == [
        90, tier_workflow._EMPTY_IMPLEMENTATION_RETRY_MAX_TURNS,
    ]
    assert repo.joinpath("target.py").read_text() == "value = 3\n"
    assert summary["phase_1_slices"][0]["classification"].startswith("success")


# ---------- (h): the single call's workspace on each ending ----------


class _SingleCallAdapterBackend:
    """The implementer backend of one single call: the real tool loop over a
    read tool with a small read limit and a source-edit tool that writes a
    tracked file through the call's own scoped toolset."""

    name = "stub-single-call"
    model = "stub-single-call-model"

    def __init__(self, repo: Path, replies, write_results=()) -> None:
        self.repo = repo
        self._replies = list(replies)
        self._write_results = list(write_results)
        self.toolset = None
        self.opt_in_seen: list[bool] = []
        self.requests = 0
        self.writes = 0
        self.loop: InvocationResult | None = None

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        self.toolset = toolset

    def close(self) -> None:
        pass

    def invoke(self, invocation: Invocation) -> InvocationResult:
        self.opt_in_seen.append(openai_compat._READ_LIMIT_WRITE_TURN.get())
        outer = self
        scoped = self.toolset
        assert scoped is not None

        class _Bridge(_ScriptedWrites):
            def dispatch(self, name, args):
                if name != "apply_patch":
                    return super().dispatch(name, args)
                self.dispatched.append((name, args))
                outer.writes += 1
                if outer.writes > 1 and outer._write_results:
                    # A scripted result for a write after the first.
                    return outer._write_results.pop(0)
                current = (outer.repo / "allowed.py").read_bytes()
                return scoped.dispatch("write_source", {
                    "file_path": "allowed.py",
                    "content": "after\n",
                    "expected_sha256": hashlib.sha256(current).hexdigest(),
                })

        adapter = OpenAIBackend(model="x", capability="workspace_write")
        adapter.attach_toolset(ProgressBoundedMutatingToolSet(
            _Bridge(), max_consecutive_read_calls=_LIMIT,
        ))
        script = iter(self._replies)

        def _create(**kwargs):
            self.requests += 1
            return next(script)

        adapter._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
        )
        loop = adapter.invoke(Invocation(
            system="s", user=invocation.user, tools=None, max_turns=30,
            budget_usd=None,
        ))
        self.loop = loop
        return InvocationResult(
            final_message=loop.final_message or "",
            transcript=(),
            usage=Usage(input_tokens=13, output_tokens=4, cost_usd=0.25),
            stop_reason=loop.stop_reason,
            error=loop.error,
            completeness=_COMPLETE_EXECUTION,
            execution_trace=BackendExecutionTrace(
                backend=self.name,
                requested_model=self.model,
                served_model=self.model,
                events=(
                    BackendExecutionEvent(sequence=0, kind="request"),
                    BackendExecutionEvent(
                        sequence=1, kind="terminal", name=loop.stop_reason,
                    ),
                ),
            ),
        )


def _run_single_call(tmp_path: Path, monkeypatch, replies, write_results=()):
    from crucible.products.deepswe.prompts import DEEPSWE_SYSTEM_PROMPT
    from crucible.workflows import _outcome, deepswe
    from crucible.workflows import implement as implement_workflow
    from crucible.workflows._development_budget import DevelopmentBudgetLedger

    from tests.test_workflows_implement_transaction import (
        _entry_args,
        _patch_backend,
        _plan_less_directive,
        _plan_less_setup,
    )

    repo, corpus = _plan_less_setup(tmp_path)
    backend = _SingleCallAdapterBackend(repo, replies, write_results)
    _patch_backend(monkeypatch, backend)
    monkeypatch.chdir(tmp_path)
    args = _entry_args(corpus, slice_id="single-call")
    args.read_limit_write_turn = True
    parent = tmp_path / "parent-run"
    parent.mkdir()
    _outcome.begin_run(parent, workflow="deepswe")
    ledger = DevelopmentBudgetLedger(
        deepswe._single_call_development_budget_policy(5.0)
    )
    operation_id = deepswe._single_call_operation_id("task")
    with _outcome.child_operation(
        parent, operation_id=operation_id, workflow="implement",
    ):
        implement_workflow.run_implement(
            args,
            cwd=repo,
            directive=_plan_less_directive(),
            system_prompt=DEEPSWE_SYSTEM_PROMPT,
            development_budget_ledger=ledger,
            container_id="authoring-cid",
            read_call_limit=deepswe.SINGLE_CALL_READ_CALL_LIMIT,
        )
    child_summary = json.loads(
        (_outcome.child_run_dir(parent, operation_id) / "summary.json")
        .read_text(encoding="utf-8")
    )
    return repo, backend, child_summary


def _written_then_streak():
    """A write that succeeds, then a read streak that reaches the limit."""

    return _reply("apply_patch", "lookup", "lookup", "lookup")


@pytest.mark.parametrize(
    ("tail", "write_results", "requests"),
    [
        pytest.param([_cut(), _cut()], (), 3, id="recovery-cut-again"),
        pytest.param(
            [_cut(), _reply("apply_patch")], ("ERROR: refused",), 3,
            id="recovery-write-refused",
        ),
        pytest.param([_cut(), _reply("lookup")], (), 3, id="recovery-read"),
        pytest.param(
            [_stub_response("I would edit the file.")], (), 2,
            id="turn-ended-by-itself",
        ),
    ],
)
def test_every_ending_restores_the_single_call_workspace(
    tmp_path, monkeypatch, tail, write_results, requests,
):
    # The first write of the script succeeds through the scoped toolset;
    # the scripted results apply to the writes after it.
    repo, backend, child_summary = _run_single_call(
        tmp_path,
        monkeypatch,
        [_written_then_streak(), *tail, _stub_response("never sent")],
        write_results,
    )

    assert backend.opt_in_seen == [True]
    assert backend.writes >= 1
    assert backend.requests == requests
    assert backend.loop is not None
    assert backend.loop.stop_reason == "tool_budget_exhausted"
    assert isinstance(backend.loop.error, MaxTurnsExceeded)
    assert child_summary["classification"] == "hard_fail_max_turns"
    # The write the call made is discarded, as at today's stop.
    assert (repo / "allowed.py").read_text() == "before\n"


def test_an_accepted_write_in_the_recovery_keeps_the_single_call_going(
    tmp_path, monkeypatch,
):
    repo, backend, child_summary = _run_single_call(
        tmp_path,
        monkeypatch,
        [_streak(), _cut(), _reply("apply_patch"), _stub_response("DONE")],
    )

    assert backend.requests == 4
    assert backend.loop is not None
    assert backend.loop.stop_reason == "end_turn"
    assert _recovery_requests(backend.loop) == 1
    assert child_summary["classification"].startswith("success")
    assert (repo / "allowed.py").read_text() == "after\n"


def test_the_turns_record_shows_the_recovery_by_its_request_name():
    result, _dispatched, calls = _run(
        [_streak(), _cut(), _cut()], opt_in=True,
    )
    plain, _dispatched, _plain_calls = _run(
        [_streak(), _stub_response("I would edit the file.")], opt_in=True,
    )

    assert _recovery_requests(result) == 1
    assert _recovery_requests(plain) == 0
    # The recovery request carries the denied read's result, as the turn's.
    assert _tool_results(calls[2])[-1] == openai_compat._READ_LIMIT_DENIED_READ
