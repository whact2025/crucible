# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""One write-only turn at the consecutive-read limit (single call only).

The OpenAI-compatible bridge, inside its ``read_limit_write_turn`` opt-in,
gives a call whose read is denied at the limit of consecutive reads one
write-only turn instead of ending it. The rest of the denied reply runs with
its reads refused and its writes dispatched. No write in the turn, or a write
still refused after the single rejected-write recovery, ends the call as the
denial did. Only the single call's implement arguments set the opt-in; the
cascade never runs inside it and keeps its stop and its retry.
"""

from __future__ import annotations

import argparse
import ast
import copy
import inspect
import os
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

from tests.test_backends_openai_compat import (
    _CutToolSet,
    _stub_response,
    _tool_call,
)
from tests.test_workflows_tier_empty_diff_retry import (
    _COMPLETE_EXECUTION,
    _run as _run_tier,
)

_LIMIT = 2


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


class _ScriptedWrites(_CutToolSet):
    """A read tool and a source-edit tool whose results are scripted."""

    def __init__(self, write_results=()) -> None:
        super().__init__()
        self._write_results = list(write_results)

    def dispatch(self, name, args):
        self.dispatched.append((name, args))
        if name == "lookup":
            return "context"
        if self._write_results:
            return self._write_results.pop(0)
        return "OK: applied"


def _reply(*names: str, text: str = "", **usage):
    calls = [
        _tool_call(
            f"c{index}",
            name,
            '{"patch":"p"}' if name == "apply_patch" else "{}",
        )
        for index, name in enumerate(names)
    ]
    return _stub_response(
        text, tool_calls=calls or None,
        finish_reason="tool_calls" if calls else "stop",
        **usage,
    )


def _run(
    replies,
    *,
    opt_in: bool,
    max_turns: int = 30,
    write_results=(),
    model: str = "x",
    budget_usd: float | None = None,
):
    inner = _ScriptedWrites(write_results)
    backend = OpenAIBackend(model=model, capability="workspace_write")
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
    if opt_in:
        with openai_compat.read_limit_write_turn():
            result = backend.invoke(invocation)
    else:
        result = backend.invoke(invocation)
    return result, inner.dispatched, calls


def _tool_names(request) -> set[str]:
    return {tool["function"]["name"] for tool in request["tools"]}


def _tool_results(request) -> list[str]:
    return [
        message["content"]
        for message in request["messages"]
        if message.get("role") == "tool"
    ]


def _limit_events(result) -> list[str | None]:
    return [
        event.name
        for event in result.execution_trace.events
        if event.kind == "limit"
    ]


def _assert_read_limit_end(result, *, turns_used: int) -> None:
    """Today's ending at the read limit: the max-turns signal."""

    assert result.stop_reason == "tool_budget_exhausted"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert result.error.turns_used == turns_used
    assert "consecutive-read limit exhausted" in result.error.message
    assert _limit_events(result) == ["tool_dispatch_budget"]


def _assert_write_turn(request) -> None:
    assert request["tool_choice"] == "required"
    assert _tool_names(request) == {"apply_patch"}
    assert request["messages"][-1] == {
        "role": "user",
        "content": openai_compat._READ_LIMIT_WRITE_TURN_NUDGE,
    }


# ---------- the bridge's branches ----------


@pytest.mark.parametrize("opt_in", [True, False])
def test_a_write_in_the_turn_returns_the_call_to_its_loop(opt_in):
    result, dispatched, calls = _run(
        [
            _reply("lookup", "lookup", "lookup"),
            _reply("apply_patch"),
            _stub_response("DONE"),
        ],
        opt_in=opt_in,
    )

    if not opt_in:
        # Today: the denied read ends the call.
        assert len(calls) == 1
        assert dispatched == [("lookup", {}), ("lookup", {})]
        _assert_read_limit_end(result, turns_used=1)
        return
    assert len(calls) == 3
    _assert_write_turn(calls[1])
    # The denied read was not run; its result says so.
    assert _tool_results(calls[1])[-1] == openai_compat._READ_LIMIT_DENIED_READ
    assert dispatched == [
        ("lookup", {}), ("lookup", {}), ("apply_patch", {"patch": "p"}),
    ]
    # Back in the normal loop with every tool.
    assert "tool_choice" not in calls[2]
    assert _tool_names(calls[2]) == {"lookup", "apply_patch"}
    assert result.stop_reason == "end_turn"
    assert result.error is None
    assert result.final_message == "DONE"
    assert _limit_events(result) == ["tool_dispatch_budget"]


@pytest.mark.parametrize(
    "turn_reply",
    [
        pytest.param(_stub_response("I would edit the file."), id="prose"),
        pytest.param(_reply("lookup"), id="a-read"),
    ],
)
def test_no_write_in_the_turn_ends_the_call_as_the_denial_did(turn_reply):
    result, dispatched, calls = _run(
        [_reply("lookup", "lookup", "lookup"), turn_reply],
        opt_in=True,
    )

    assert len(calls) == 2
    _assert_write_turn(calls[1])
    # Reads stay denied: the read in the turn was never dispatched.
    assert dispatched == [("lookup", {}), ("lookup", {})]
    _assert_read_limit_end(result, turns_used=2)


def test_a_write_refused_after_the_single_recovery_ends_the_call():
    result, dispatched, calls = _run(
        [
            _reply("lookup", "lookup", "lookup"),
            _reply("apply_patch"),
            _reply("apply_patch"),
        ],
        opt_in=True,
        write_results=("ERROR: refused once", "ERROR: refused twice"),
    )

    assert len(calls) == 3
    _assert_write_turn(calls[1])
    assert calls[2]["tool_choice"] == "required"
    assert _tool_names(calls[2]) == {"apply_patch"}
    assert "Bounded source-edit recovery" in calls[2]["messages"][-1]["content"]
    assert [name for name, _args in dispatched] == [
        "lookup", "lookup", "apply_patch", "apply_patch",
    ]
    _assert_read_limit_end(result, turns_used=3)


def test_a_refused_write_whose_recovery_writes_goes_on():
    result, _dispatched, calls = _run(
        [
            _reply("lookup", "lookup", "lookup"),
            _reply("apply_patch"),
            _reply("apply_patch"),
            _stub_response("DONE"),
        ],
        opt_in=True,
        write_results=("ERROR: refused once",),
    )

    assert len(calls) == 4
    assert "tool_choice" not in calls[3]
    assert result.stop_reason == "end_turn"
    assert result.error is None


def test_the_recovery_stays_inside_the_turn_limit():
    """The turn is the call's last: a refused write gets no recovery."""

    result, _dispatched, calls = _run(
        [_reply("lookup", "lookup", "lookup"), _reply("apply_patch")],
        opt_in=True,
        max_turns=2,
        write_results=("ERROR: refused",),
    )

    assert len(calls) == 2
    _assert_write_turn(calls[1])
    _assert_read_limit_end(result, turns_used=2)
    assert result.error.turns_limit == 2


def test_the_turn_is_not_given_over_the_budget():
    result, dispatched, calls = _run(
        [_reply(
            "lookup", "lookup", "lookup",
            in_tokens=10_000_000, out_tokens=10_000_000,
        )],
        opt_in=True,
        model="priced",
        budget_usd=1.0,
    )

    assert len(calls) == 1
    assert dispatched == [("lookup", {}), ("lookup", {})]
    _assert_read_limit_end(result, turns_used=1)


def test_a_second_read_streak_after_the_turn_ends_the_call():
    result, dispatched, calls = _run(
        [
            _reply("lookup", "lookup", "lookup"),
            _reply("apply_patch"),
            _reply("lookup", "lookup", "lookup"),
            _stub_response("never sent"),
        ],
        opt_in=True,
    )

    # The write reset the counter; the second denial is today's stop.
    assert len(calls) == 3
    assert [name for name, _args in dispatched] == [
        "lookup", "lookup", "apply_patch", "lookup", "lookup",
    ]
    assert result.stop_reason == "tool_budget_exhausted"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert result.error.turns_used == 3
    assert _limit_events(result) == [
        "tool_dispatch_budget", "tool_dispatch_budget",
    ]


@pytest.mark.parametrize(
    ("write_result", "forced_turn"),
    [("OK: applied", False), ("ERROR: refused", True)],
)
def test_the_rest_of_the_denied_reply_refuses_reads_and_dispatches_writes(
    write_result, forced_turn,
):
    result, dispatched, calls = _run(
        [
            _reply("lookup", "lookup", "lookup", "lookup", "apply_patch"),
            _reply("apply_patch"),
            _stub_response("DONE"),
        ],
        opt_in=True,
        write_results=(write_result,),
    )

    # The later read was refused without a dispatch; the write ran.
    assert dispatched[:3] == [
        ("lookup", {}), ("lookup", {}), ("apply_patch", {"patch": "p"}),
    ]
    results = _tool_results(calls[1])
    assert results[2] == results[3] == openai_compat._READ_LIMIT_DENIED_READ
    assert results[4] == write_result
    if forced_turn:
        # The write was refused: the one write-only turn follows.
        _assert_write_turn(calls[1])
    else:
        # A write succeeded: the counter is reset and the call goes on.
        assert "tool_choice" not in calls[1]
        assert _tool_names(calls[1]) == {"lookup", "apply_patch"}
    assert result.stop_reason == "end_turn"


def test_a_call_that_never_reaches_the_limit_is_the_same_with_the_opt_in():
    script = [
        _reply("lookup", "lookup"),
        _reply("apply_patch"),
        _reply("lookup"),
        _stub_response("DONE"),
    ]
    opted = _run(copy.deepcopy(script), opt_in=True)
    plain = _run(copy.deepcopy(script), opt_in=False)

    def _requests(calls):
        return [
            {key: value for key, value in call.items() if key != "timeout"}
            for call in calls
        ]

    assert opted[0].stop_reason == plain[0].stop_reason == "end_turn"
    assert opted[0].transcript == plain[0].transcript
    assert [
        (event.kind, event.name) for event in opted[0].execution_trace.events
    ] == [
        (event.kind, event.name) for event in plain[0].execution_trace.events
    ]
    assert opted[1] == plain[1]
    assert _requests(opted[2]) == _requests(plain[2])


def test_the_opt_in_is_scoped_to_its_block():
    assert openai_compat._READ_LIMIT_WRITE_TURN.get() is False
    with openai_compat.read_limit_write_turn():
        assert openai_compat._READ_LIMIT_WRITE_TURN.get() is True
    assert openai_compat._READ_LIMIT_WRITE_TURN.get() is False


# ---------- where the opt-in starts ----------


def test_the_opt_in_starts_only_in_the_single_call_implement_args():
    from crucible.workflows import deepswe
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
                if name.endswith(".py") and "read_limit_write_turn" in (
                    path.read_text(encoding="utf-8")
                ):
                    users.append(path.relative_to(root).as_posix())
    users.sort()
    # The breach workflow never names it. The tier enters only its
    # first-call form, and Architect only passes that setting on (see
    # tests/test_cascade_first_call_read_limit_write_turn.py); the call
    # record names its field. The kept-candidate module names only the
    # kept record's policy field and the summary key that says the two
    # policies differ; it imports and enters nothing.
    assert users == [
        "backends/_sdk_debug.py",
        "backends/openai_compat.py",
        "tools/_dispatch_budget.py",
        "workflows/_kept_suite.py",
        "workflows/architect.py",
        "workflows/deepswe.py",
        "workflows/implement.py",
        "workflows/tier.py",
    ]
    assert "read_limit_write_turn=True" in inspect.getsource(
        deepswe._single_call_implement_args
    )
    args = deepswe._single_call_implement_args(
        argparse.Namespace(backend_config=None, max_turns=7),
        instance_spec_dir=Path("spec"),
        budget_usd=5.0,
    )
    assert args.read_limit_write_turn is True
    # implement forwards only what its caller's arguments say, and enters
    # the bridge opt-in in exactly one place.
    assert (
        'getattr(args, "read_limit_write_turn", False) is True'
        in inspect.getsource(implement_workflow.run_implement)
    )
    tree = ast.parse(
        Path(implement_workflow.__file__).read_text(encoding="utf-8")
    )
    entered = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.With)
        and any(
            isinstance(item.context_expr, ast.Call)
            and getattr(item.context_expr.func, "id", None)
            == "read_limit_write_turn"
            for item in node.items
        )
    ]
    assert len(entered) == 1


def test_the_policy_names_the_rule_and_its_bridge():
    from crucible.workflows import deepswe

    assert deepswe.SINGLE_CALL_READ_LIMIT_WRITE_TURN == {
        "rule": "one_write_only_turn_at_read_limit.v2",
        "bridge": OpenAIBackend.name,
    }


# ---------- the cascade: unchanged stop, retry still taken ----------


class _UnusedStack:
    def retain_terminal_precedence(self, _error) -> None:
        raise AssertionError("no mutation terminal is expected here")


@pytest.mark.parametrize("output_limit_opt_in", [True, False])
def test_the_tier_proxy_never_enters_the_opt_in(output_limit_opt_in):
    seen: list[bool] = []

    class _Probe:
        name = "probe"
        model = "probe-model"

        def invoke(self, invocation):
            seen.append(openai_compat._READ_LIMIT_WRITE_TURN.get())
            result, _dispatched, _calls = _run(
                [_reply("lookup", "lookup", "lookup")], opt_in=seen[-1],
            )
            return result

    result = tier_workflow._MutationTerminalObservingBackend(
        _Probe(), _UnusedStack(),
        output_limit_continuation=output_limit_opt_in,
    ).invoke(Invocation(
        system="s", user="u", tools=None, max_turns=30, budget_usd=None,
    ))

    assert seen == [False]
    _assert_read_limit_end(result, turns_used=1)


class _TierReadLimitBackend:
    """A tier implementer backend; each call runs the real tool loop with
    the read limit, and its source-edit tool writes ``writes[n]``."""

    name = "stub-writer"
    model = "stub-writer-model"

    def __init__(self, scripts, writes) -> None:
        self.repo: Path | None = None
        self._scripts = list(scripts)
        self._writes = list(writes)
        self.invocations: list[Invocation] = []
        self.opt_in_seen: list[bool] = []
        self.requests: list[int] = []
        self.stop_reasons: list[str] = []

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        pass

    def close(self) -> None:
        pass

    def invoke(self, invocation: Invocation) -> InvocationResult:
        self.invocations.append(invocation)
        self.opt_in_seen.append(openai_compat._READ_LIMIT_WRITE_TURN.get())
        relative, content = self._writes.pop(0)
        repo = self.repo

        class _RepoToolSet(_ScriptedWrites):
            def dispatch(self, name, args):
                if name == "apply_patch":
                    assert repo is not None
                    (repo / relative).write_text(content, encoding="utf-8")
                return super().dispatch(name, args)

        adapter = OpenAIBackend(model="x", capability="workspace_write")
        adapter.attach_toolset(ProgressBoundedMutatingToolSet(
            _RepoToolSet(), max_consecutive_read_calls=_LIMIT,
        ))
        calls: list[dict] = []
        script = iter(self._scripts.pop(0))

        def _create(**kwargs):
            calls.append(kwargs)
            return next(script)

        adapter._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
        )
        loop = adapter.invoke(Invocation(
            system="s", user=invocation.user, tools=None,
            max_turns=invocation.max_turns, budget_usd=None,
        ))
        self.requests.append(len(calls))
        self.stop_reasons.append(loop.stop_reason)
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


def test_the_tier_call_stops_at_the_read_limit_and_takes_its_retry(
    tmp_path, monkeypatch,
):
    backend = _TierReadLimitBackend(
        [
            # A write would follow, but the call ends at the denied read.
            [
                _reply("lookup", "lookup", "lookup"),
                _reply("apply_patch"),
                _stub_response("never sent"),
            ],
            [_reply("apply_patch"), _stub_response("DONE")],
        ],
        [("target.py", "unused\n"), ("target.py", "value = 3\n")],
    )

    rc, summary, repo = _run_tier(
        tmp_path, monkeypatch, backend, budget_usd=12, max_turns=90,
    )

    assert rc == 0
    assert backend.opt_in_seen == [False, False]
    # The first call ended at the denial with today's stop; the edit-now
    # retry of an empty implementation followed.
    assert backend.requests == [1, 2]
    assert backend.stop_reasons == ["tool_budget_exhausted", "end_turn"]
    assert [call.max_turns for call in backend.invocations] == [
        90, tier_workflow._EMPTY_IMPLEMENTATION_RETRY_MAX_TURNS,
    ]
    assert "hard_fail_max_turns" in (
        tier_workflow._EMPTY_IMPLEMENTATION_RETRY_CLASSES
    )
    assert repo.joinpath("target.py").read_text() == "value = 3\n"
    assert summary["phase_1_slices"][0]["classification"].startswith("success")
