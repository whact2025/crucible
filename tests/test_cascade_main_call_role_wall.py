# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The cascade slice's main implementer call runs to the role's wall.

A caller of the tier (the benchmark workflow, through Architect) may pass
``implementer_main_call_wall_seconds``. The first implementer call of each
slice then runs inside ``role_call_wall`` at that figure, entered in the
mutation-observing proxy on the calling thread: the call runs to the role's
wall while its requests keep being answered, and each request keeps the
lesser of the per-call wall and what is left, so a silent request still ends
the call at the per-call wall. Every other call keeps the per-call wall: the
incomplete-terminal recovery, the edit-now and test-evidence retries, the
build-feedback retries, reviews, the attack phase and planners. With no
figure the tier is exactly as before. Every stop still restores the
workspace.

Clients are scripted and the clock is virtual; nothing goes out.
"""

from __future__ import annotations

import ast
import asyncio
import functools
import threading
from concurrent.futures import ThreadPoolExecutor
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
)
from crucible.backends import call_wall as rule
from crucible.backends import openai_compat
from crucible.backends.openai_compat import OpenAIBackend
from crucible.common.policies import BreachPolicy
from crucible.workflows import tier as tier_workflow

from tests.test_backends_openai_compat import _CutToolSet, _patch_reply
from tests.test_workflows_tier_empty_diff_retry import (
    _COMPLETE_EXECUTION,
    _successful_gate_outcome,
    _run as _run_tier,
)

_PER_CALL = 2700.0
_ROLE = 10_800.0
_START = 1000.0
_REQUEST = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
_BASE = "value = 1\n"
_KEYWORD = "implementer_main_call_wall_seconds"


@pytest.fixture(autouse=True)
def _zero_priced_models(monkeypatch, tmp_path_factory):
    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path_factory.mktemp("pricing") / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


def _wall_seen(invocation) -> tuple[float | None, float | None]:
    """The (wall, request bound) an adapter with a 2,700 s wall would use.

    As the adapters do, an Invocation's own policy gives the per-call wall.
    """

    policy = invocation.policy
    per_call = _PER_CALL if policy is None else policy.timeout_seconds
    return rule.call_wall(per_call, invocation_policy=policy)


def _trace(name: str) -> BackendExecutionTrace:
    return BackendExecutionTrace(
        backend="stub",
        requested_model="stub-model",
        served_model="stub-model",
        events=(
            BackendExecutionEvent(sequence=0, kind="request"),
            BackendExecutionEvent(sequence=1, kind="terminal", name=name),
        ),
    )


# ---------- the real adapter on a virtual clock ----------


def _play(
    monkeypatch,
    repo: Path | None,
    *,
    step: float,
    silent_after: float | None,
    max_turns: int,
    policy=None,
    content: str = "value = written\n",
):
    """One tool-loop call of the real adapter, in the current context.

    Each answered request takes ``step`` seconds and asks for one write; a
    request sent at or after ``silent_after`` seconds is never answered (the
    client gives up at its timeout). Returns the result, the time the call
    took and each request's (send time, timeout).
    """

    clock = {"now": _START}
    sent: list[tuple[float, float]] = []

    class _RepoToolSet(_CutToolSet):
        def dispatch(self, name, args):
            if name == "apply_patch" and repo is not None:
                (repo / "target.py").write_text(content, encoding="utf-8")
            return super().dispatch(name, args)

    adapter = OpenAIBackend(model="x", capability="workspace_write")
    adapter.attach_toolset(_RepoToolSet())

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

    adapter._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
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
        result = adapter.invoke(Invocation(
            system="s", user="u", tools=None, max_turns=max_turns,
            budget_usd=None, policy=policy,
        ))
    return result, clock["now"] - _START, sent


class _ClockedTierBackend:
    """A tier implementer backend whose every call runs the real tool loop.

    Call ``n`` answers each request in ``steps[n]`` seconds (silent from
    ``silent[n]`` seconds, when given) and writes the scoped file. The
    tier sees complete accounting, as a fixture choice.
    """

    name = "clocked-writer"
    model = "clocked-writer-model"

    def __init__(self, monkeypatch, steps, silent=None) -> None:
        self.repo: Path | None = None
        self._patch = monkeypatch
        self._steps = list(steps)
        self._silent = list(silent or [None] * len(self._steps))
        self.invocations: list[Invocation] = []
        self.walls: list[tuple[float | None, float | None]] = []
        self.elapsed: list[float] = []
        self.sent: list[list[tuple[float, float]]] = []
        self.results: list[InvocationResult] = []

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        pass

    def close(self) -> None:
        pass

    def invoke(self, invocation: Invocation) -> InvocationResult:
        self.invocations.append(invocation)
        self.walls.append(_wall_seen(invocation))
        result, elapsed, sent = _play(
            self._patch,
            self.repo,
            step=self._steps.pop(0),
            silent_after=self._silent.pop(0),
            max_turns=invocation.max_turns,
            policy=invocation.policy,
            content=f"value = call {len(self.invocations)}\n",
        )
        self.results.append(result)
        self.elapsed.append(elapsed)
        self.sent.append(sent)
        return InvocationResult(
            final_message=result.final_message or "",
            transcript=(),
            usage=Usage(input_tokens=13, output_tokens=4, cost_usd=0.0),
            stop_reason=result.stop_reason,
            error=result.error,
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_trace(result.stop_reason),
        )


def _assert_wall_stop(result) -> None:
    assert result.stop_reason == "timeout"
    assert isinstance(result.error, TransportError)
    assert result.error.retriable is False


def test_the_main_call_runs_to_the_role_wall_and_the_recovery_keeps_the_per_call_wall(
    tmp_path, monkeypatch,
):
    # The main call is answered every 25 s; the recovery every 200 s.
    backend = _ClockedTierBackend(monkeypatch, [25.0, 200.0])

    rc, summary, repo = _run_tier(
        tmp_path, monkeypatch, backend, max_turns=1000,
        **{_KEYWORD: _ROLE},
    )

    # The main call: not ended at 2,700 s, ended at the role's wall.
    assert backend.walls[0] == (_ROLE, _PER_CALL)
    _assert_wall_stop(backend.results[0])
    assert backend.elapsed[0] == pytest.approx(_ROLE)
    assert len(backend.sent[0]) == 432
    for at, timeout in backend.sent[0]:
        assert timeout == pytest.approx(min(_PER_CALL, _ROLE - at))
    # Near the end of the wall a request gets the time left.
    assert backend.sent[0][-1][1] == pytest.approx(25.0)
    # The recovery: the per-call wall, every request the remaining wall.
    assert backend.walls[1] == (_PER_CALL, None)
    _assert_wall_stop(backend.results[1])
    assert backend.elapsed[1] == pytest.approx(_PER_CALL)
    for at, timeout in backend.sent[1]:
        assert timeout == pytest.approx(_PER_CALL - at)
    assert [call.max_turns for call in backend.invocations] == [1000, 24]
    # Both stops restored the workspace; nothing reached a gate.
    assert rc != 0
    assert repo.joinpath("target.py").read_text() == _BASE
    recovery = summary["phase_1_slices"][0]["incomplete_terminal_recovery"]
    assert recovery["restored_paths"] == ["target.py"]
    assert recovery["restored_to_pre_call_snapshot"] is True
    assert recovery["retry_attempted"] is True
    assert rule._ROLE_WALL.get() is None


def _played_requests(backend):
    return (
        backend.walls,
        backend.elapsed,
        backend.sent,
        [(r.stop_reason, type(r.error).__name__, r.error.retriable)
         for r in backend.results],
        [call.max_turns for call in backend.invocations],
    )


@pytest.mark.parametrize("figure", ["absent", "explicit_none"])
def test_with_no_figure_the_tier_plays_exactly_as_before(
    tmp_path, monkeypatch, figure,
):
    backend = _ClockedTierBackend(monkeypatch, [25.0, 200.0])
    extra = {} if figure == "absent" else {_KEYWORD: None}

    rc, summary, repo = _run_tier(
        tmp_path, monkeypatch, backend, max_turns=1000, **extra,
    )

    walls, elapsed, sent, stops, turns = _played_requests(backend)
    # Today's tier: both calls at the per-call wall, each request the
    # remaining wall, 108 answered requests then the wall.
    assert walls == [(_PER_CALL, None), (_PER_CALL, None)]
    assert elapsed == [pytest.approx(_PER_CALL), pytest.approx(_PER_CALL)]
    assert len(sent[0]) == 108
    for call in sent:
        for at, timeout in call:
            assert timeout == pytest.approx(_PER_CALL - at)
    assert stops == [("timeout", "TransportError", False)] * 2
    assert turns == [1000, 24]
    assert rc != 0
    assert repo.joinpath("target.py").read_text() == _BASE
    phase = summary["phase_1_slices"][0]
    assert phase["classification"] == "hard_fail_transport"
    assert phase["incomplete_terminal_recovery"]["retry_attempted"] is True


def test_the_two_runs_without_a_figure_are_identical(tmp_path, monkeypatch):
    played = []
    for index, extra in enumerate(({}, {_KEYWORD: None})):
        root = tmp_path / f"run{index}"
        root.mkdir()
        backend = _ClockedTierBackend(monkeypatch, [25.0, 200.0])
        rc, summary, _repo = _run_tier(
            root, monkeypatch, backend, max_turns=1000, **extra,
        )
        phase = dict(summary["phase_1_slices"][0])
        played.append((
            rc,
            _played_requests(backend),
            phase["classification"],
            phase["incomplete_terminal_recovery"],
            summary["status"],
            summary["costs"]["by_role"],
        ))
    assert played[0] == played[1]


@pytest.mark.parametrize(
    ("silent_after", "ends_at", "requests"),
    [(0.0, _PER_CALL, 1), (5000.0, 5000.0 + _PER_CALL, 201)],
    ids=["silent_from_the_start", "silent_after_work"],
)
def test_a_silent_request_in_the_main_call_ends_it_at_the_request_bound(
    tmp_path, monkeypatch, silent_after, ends_at, requests,
):
    backend = _ClockedTierBackend(
        monkeypatch, [25.0, 200.0], silent=[silent_after, None],
    )

    _run_tier(
        tmp_path, monkeypatch, backend, max_turns=1000, **{_KEYWORD: _ROLE},
    )

    assert backend.walls[0] == (_ROLE, _PER_CALL)
    _assert_wall_stop(backend.results[0])
    assert backend.elapsed[0] == pytest.approx(ends_at)
    assert len(backend.sent[0]) == requests
    # The silent request was sent once, with the per-call bound.
    assert backend.sent[0][-1] == (
        pytest.approx(silent_after), pytest.approx(_PER_CALL),
    )


# ---------- only the main call widens ----------


class _ProbeBackend:
    """Record the wall each call would get; write per a script; end."""

    name = "wall-probe"
    model = "stub-model"

    def __init__(self, writes, *, stops=None, accounting=None) -> None:
        self.repo: Path | None = None
        self._writes = list(writes)
        self._stops = list(stops or ["end_turn"] * len(self._writes))
        self._accounting = list(accounting or [True] * len(self._writes))
        self.invocations: list[Invocation] = []
        self.walls: list[tuple[float | None, float | None]] = []

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        pass

    def close(self) -> None:
        pass

    def invoke(self, invocation: Invocation) -> InvocationResult:
        self.invocations.append(invocation)
        self.walls.append(_wall_seen(invocation))
        content = self._writes.pop(0) if self._writes else None
        stop = self._stops.pop(0) if self._stops else "end_turn"
        complete = self._accounting.pop(0) if self._accounting else True
        if content is not None:
            assert self.repo is not None
            self.repo.joinpath("target.py").write_text(
                content, encoding="utf-8",
            )
        error = {
            "end_turn": None,
            "timeout": TransportError(
                message="wall deadline", retriable=False,
            ),
            "max_turns": MaxTurnsExceeded(turns_used=7, turns_limit=7),
            "budget_exhausted": BudgetExhausted(spent_usd=5.5, limit_usd=5.0),
        }[stop]
        return InvocationResult(
            final_message="DONE" if error is None else "",
            transcript=(),
            usage=Usage(input_tokens=5, output_tokens=1, cost_usd=0.0),
            stop_reason=stop,
            error=error,
            completeness=(
                _COMPLETE_EXECUTION
                if complete
                else ExecutionCompleteness(
                    token_usage_complete=False,
                    cost_complete=False,
                    terminal_complete=True,
                    trace_complete=True,
                )
            ),
            execution_trace=_trace(stop),
        )


def test_the_edit_now_retry_keeps_the_per_call_wall(tmp_path, monkeypatch):
    # The main call writes nothing; the edit-now retry writes.
    backend = _ProbeBackend([None, "value = 2\n"])

    rc, _summary, repo = _run_tier(
        tmp_path, monkeypatch, backend, max_turns=90, **{_KEYWORD: _ROLE},
    )

    assert rc == 0
    assert "EMPTY-DIFF RECOVERY" in backend.invocations[1].user
    assert backend.walls == [(_ROLE, _PER_CALL), (_PER_CALL, None)]
    assert repo.joinpath("target.py").read_text() == "value = 2\n"


def test_the_build_feedback_retry_keeps_the_per_call_wall(
    tmp_path, monkeypatch,
):
    from tests import test_tier_build_progress_retry as progress

    seen: list[tuple[float | None, float | None]] = []

    class _Probe(progress._EditingBackend):
        def invoke(self, invocation):
            seen.append(_wall_seen(invocation))
            return super().invoke(invocation)

    monkeypatch.setattr(progress, "_EditingBackend", _Probe)
    monkeypatch.setattr(
        tier_workflow,
        "run_tier",
        functools.partial(tier_workflow.run_tier, **{_KEYWORD: _ROLE}),
    )

    rc, backend, gate_calls, _spec_dir = progress._run_tier_with_gate_sequence(
        tmp_path,
        monkeypatch,
        (progress._failure(progress.FAILURE_A), progress._success()),
    )

    assert rc == 0
    assert gate_calls == 2
    assert backend.implement_calls == 2
    # The first call, then its build-feedback retry.
    assert seen == [(_ROLE, _PER_CALL), (_PER_CALL, None)]


def test_a_gating_review_keeps_the_per_call_wall(tmp_path, monkeypatch):
    from assay import ReviewCoverage, Verdict
    from crucible.common.policies import ReviewPolicy

    seen: list[tuple[float | None, float | None]] = []
    backend = _ProbeBackend(["value = 2\n"])

    def _review(artifact, rubric, *, corpus, **kwargs):
        seen.append(rule.call_wall(_PER_CALL, invocation_policy=None))
        rendered = bytes(artifact)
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
            backend_name=backend.name,
            transcript_ref=corpus.put_artifact(b"[]", kind="transcripts"),
            cost_usd=0.0,
            execution=None,
        )

    def _gate(*args, **kwargs):
        from crucible.workflows import _build_verify

        _build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="made_up_gate_stub",
            succeeded=True,
        )
        return _successful_gate_outcome()

    monkeypatch.setattr(
        "crucible.workflows.tier._build_verify.build_and_verify", _gate,
    )
    monkeypatch.setattr(tier_workflow, "review", _review)

    _run_tier(
        tmp_path, monkeypatch, backend, max_turns=90,
        skip_build_verify=False, skip_review=False,
        review_policy=ReviewPolicy(rubrics=("tier_completeness",)),
        **{_KEYWORD: _ROLE},
    )

    assert backend.walls[0] == (_ROLE, _PER_CALL)
    assert seen and set(seen) == {(_PER_CALL, None)}


def test_the_attack_phase_keeps_the_per_call_wall(tmp_path, monkeypatch):
    seen: list[tuple[float | None, float | None]] = []
    backend = _ProbeBackend(["value = 2\n"])

    def _breach_main(argv, **_kwargs):
        seen.append(rule.call_wall(_PER_CALL, invocation_policy=None))
        return 1

    monkeypatch.setattr(
        tier_workflow.breach_workflow,
        "validate_breach_observation_runner",
        lambda *args, **kwargs: None,
    )
    monkeypatch.setattr(tier_workflow.breach_workflow, "main", _breach_main)

    _run_tier(
        tmp_path, monkeypatch, backend, max_turns=90,
        breach_policy=BreachPolicy(enabled=True),
        **{_KEYWORD: _ROLE},
    )

    assert backend.walls[0] == (_ROLE, _PER_CALL)
    assert seen == [(_PER_CALL, None)]


@pytest.mark.parametrize("figure", [None, _ROLE])
def test_planners_keep_the_per_call_wall_and_architect_forwards_the_figure(
    tmp_path, monkeypatch, figure,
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
    seen: list[tuple[float | None, float | None]] = []
    raw_invoke = Backend.invoke

    def _observed(backend, invocation):
        seen.append(_wall_seen(invocation))
        return raw_invoke(backend, invocation)

    monkeypatch.setattr(Backend, "invoke", _observed)
    extra = {} if figure is None else {_KEYWORD: figure}
    architect.run_architect(
        spec=corpus.spec_dir, cwd=str(root), budget_usd=10,
        planning_policy=BenchmarkPlanningPolicy(
            execution_fingerprint="sha256:" + "d" * 64,
        ),
        enable_source_tools=True,
        **extra,
    )

    # Every planner, critic and judge call keeps the per-call wall.
    assert seen and set(seen) == {(_PER_CALL, None)}
    assert len(tier_calls) == 1
    if figure is None:
        # Called exactly as before: the keyword is not passed.
        assert _KEYWORD not in tier_calls[0]
    else:
        assert tier_calls[0][_KEYWORD] == figure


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
def test_no_other_implementer_call_site_passes_the_role_wall(kind):
    calls = _calls_of_the_capture()
    widened = [
        call for call in calls
        if any(k.arg == "role_wall_seconds" for k in call.keywords)
    ]
    # Exactly one site passes it, and it is the slice's first call.
    assert [_phase_of(call) for call in widened] == ["'initial_implementer'"]
    # Every retry and recovery goes through the checkpointed retry helper
    # (or the review paths), none of which takes or passes the role wall.
    source = Path(tier_workflow.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)
    helper = next(
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef)
        and node.name == "_invoke_retry_with_checkpoint"
    )
    assert "role_wall_seconds" not in ast.unparse(helper)
    others = {_phase_of(call) for call in calls} - {"'initial_implementer'"}
    phase_of_kind = {
        "review_retry": "'review_retry_implementer'",
        "review_conflict_reconciliation": (
            "'review_conflict_reconciliation_implementer'"
        ),
    }
    expected = phase_of_kind.get(kind, "f'retry_implementer:{label}'")
    assert expected in others


# ---------- no leak; any dispatch; an Invocation's own policy ----------


class _Stack:
    def retain_terminal_precedence(self, _error) -> None:
        raise AssertionError("no mutation terminal is expected here")


class _Recorder:
    name = "recorder"
    model = "stub-model"

    def __init__(self, *, raise_after: bool = False) -> None:
        self.seen: list[tuple[float | None, float | None]] = []
        self._raise = raise_after

    def invoke(self, invocation):
        self.seen.append(_wall_seen(invocation))
        if self._raise:
            raise RuntimeError("made-up fault after the call")
        return InvocationResult(
            final_message="DONE",
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_trace("end_turn"),
        )


def _invocation(policy=None) -> Invocation:
    return Invocation(
        system="s", user="u", tools=None, max_turns=30, budget_usd=None,
        policy=policy,
    )


def _proxy(backend, role_wall):
    kwargs = {} if role_wall is None else {"role_wall_seconds": role_wall}
    return tier_workflow._MutationTerminalObservingBackend(
        backend, _Stack(), output_limit_continuation=True, **kwargs,
    )


@pytest.mark.parametrize("ending", ["returns", "raises"])
def test_the_role_wall_does_not_leak_into_the_next_call(ending):
    main = _Recorder(raise_after=ending == "raises")
    if ending == "raises":
        with pytest.raises(RuntimeError):
            _proxy(main, _ROLE).invoke(_invocation())
    else:
        _proxy(main, _ROLE).invoke(_invocation())
    assert rule._ROLE_WALL.get() is None
    following = _Recorder()
    _proxy(following, None).invoke(_invocation())
    assert main.seen == [(_ROLE, _PER_CALL)]
    assert following.seen == [(_PER_CALL, None)]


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


class _SessionLikeRecorder(_Recorder):
    """An adapter that runs its call in an asyncio task, as sessions do."""

    def invoke(self, invocation):
        async def _call():
            self.seen.append(_wall_seen(invocation))

        asyncio.run(_call())
        return super().invoke(invocation)


@pytest.mark.parametrize(
    "dispatch", ["direct", "thread", "executor", "asyncio_task"],
)
def test_the_role_wall_reaches_the_main_call_however_it_is_dispatched(
    dispatch,
):
    backend = (
        _SessionLikeRecorder() if dispatch == "asyncio_task" else _Recorder()
    )
    proxy = _proxy(backend, _ROLE)

    def _call():
        return proxy.invoke(_invocation())

    if dispatch == "thread":
        _on_thread(_call)
    elif dispatch == "executor":
        _with_executor(_call)
    else:
        _call()

    assert set(backend.seen) == {(_ROLE, _PER_CALL)}
    assert rule._ROLE_WALL.get() is None


def test_an_invocation_policy_is_not_widened(monkeypatch):
    policy = BackendPolicy(
        retry_budget=3,
        timeout_seconds=3600.0,
        on_cancellation="convert_to_backend_error",
        on_max_turns="raise",
    )
    recorder = _Recorder()
    _proxy(recorder, _ROLE).invoke(_invocation(policy))
    assert recorder.seen == [(3600.0, None)]

    adapter = _PlayingAdapter(monkeypatch, step=25.0)
    result = _proxy(adapter, _ROLE).invoke(_invocation(policy))
    _played, elapsed, sent = adapter.played
    _assert_wall_stop(result)
    assert elapsed == pytest.approx(3600.0)
    assert sent[0][1] == pytest.approx(3600.0)


# ---------- every stop restores; the call-wall bound at both bounds ----------


@pytest.mark.parametrize(
    ("stop", "complete"),
    [
        ("timeout", True),
        ("request_bound", False),
        ("max_turns", True),
        ("budget_exhausted", True),
    ],
)
def test_every_stop_of_the_main_call_restores_exactly_as_without_the_figure(
    tmp_path, monkeypatch, stop, complete,
):
    played = []
    for index, extra in enumerate(({}, {_KEYWORD: _ROLE})):
        root = tmp_path / f"run{index}"
        root.mkdir()
        kind = "timeout" if stop == "request_bound" else stop
        backend = _ProbeBackend(
            ["value = main\n", "value = recovery\n"],
            stops=[kind, kind],
            accounting=[complete, True],
        )
        rc, summary, repo = _run_tier(
            root, monkeypatch, backend, max_turns=90, **extra,
        )
        phase = summary["phase_1_slices"][0]
        played.append((
            rc,
            repo.joinpath("target.py").read_text(),
            phase["classification"],
            phase["incomplete_terminal_recovery"],
            summary["status"],
            len(backend.invocations),
            [call.max_turns for call in backend.invocations],
        ))
        assert backend.walls[0] == (
            (_PER_CALL, None) if not extra else (_ROLE, _PER_CALL)
        )
        assert all(wall == (_PER_CALL, None) for wall in backend.walls[1:])
    assert played[0] == played[1]
    rc, content = played[1][:2]
    assert rc != 0
    assert content == _BASE


@pytest.fixture
def controls(monkeypatch):
    built: list[openai_compat._InvocationControl] = []
    original = openai_compat._InvocationControl.__init__

    def _init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        built.append(self)

    monkeypatch.setattr(openai_compat._InvocationControl, "__init__", _init)
    return built


class _PlayingAdapter:
    name = "adapter"
    model = "x"

    def __init__(self, monkeypatch, *, step, silent_after=None) -> None:
        self._patch = monkeypatch
        self._step = step
        self._silent = silent_after
        self.played = None

    def invoke(self, invocation):
        self.played = _play(
            self._patch, None, step=self._step, silent_after=self._silent,
            max_turns=100_000, policy=invocation.policy,
        )
        return self.played[0]


def _usage_names(result) -> list[str]:
    return [
        str(event.name) for event in result.execution_trace.events
        if event.kind == "usage"
    ]


def test_a_request_in_flight_at_the_role_wall_is_booked_at_its_bound(
    monkeypatch, controls,
):
    # Five requests answered in 2,000 s each; the sixth, sent with 800 s of
    # the role's wall left, is in flight when the wall falls.
    adapter = _PlayingAdapter(monkeypatch, step=2000.0)

    result = _proxy(adapter, _ROLE).invoke(_invocation())

    _result, elapsed, sent = adapter.played
    _assert_wall_stop(result)
    assert elapsed == pytest.approx(_ROLE)
    assert sent[-1] == (pytest.approx(10_000.0), pytest.approx(800.0))
    control, = controls
    assert control.call_wall_refusal is None
    assert control.call_wall_bound is not None
    assert [name for name in _usage_names(result)
            if name.startswith("call_wall_bound:")]


def test_a_request_ended_at_the_request_bound_is_not_booked_and_stays_incomplete(
    monkeypatch, controls,
):
    adapter = _PlayingAdapter(monkeypatch, step=25.0, silent_after=5000.0)

    result = _proxy(adapter, _ROLE).invoke(_invocation())

    _result, elapsed, _sent = adapter.played
    _assert_wall_stop(result)
    assert elapsed == pytest.approx(5000.0 + _PER_CALL)
    control, = controls
    # Not the wall: no bound is recorded, and the call's usage stays
    # incomplete (never counted as zero).
    assert control.call_wall_refusal == "not_at_wall"
    assert control.call_wall_bound is None
    assert not [name for name in _usage_names(result)
                if name.startswith("call_wall_bound:")]
    assert result.completeness.token_usage_complete is False


# ---------- the figure: passed explicitly, validated ----------


def test_the_benchmark_workflow_passes_the_implementer_unit_wall(
    tmp_path, monkeypatch,
):
    from crucible.workflows import deepswe as wf

    from tests.test_deepswe_planner_output_allowance import _route
    from tests.test_workflows_deepswe import _build_corpus

    manifest = _build_corpus(tmp_path)
    args = wf._parse_args([
        "--spec", str(tmp_path / "s"), "--dataset", str(manifest),
        "--implement", "--budget-usd-per-instance", "12",
        "--backend-config", str(_route(tmp_path, planner_extra=None)),
    ])
    inst = wf._load_and_filter(args)[0]

    def _kwargs():
        return wf._build_run_architect_kwargs(
            args=args, inst=inst, instance_spec_dir=tmp_path / "instance",
            container_id="author", instance_log_dir=tmp_path / "logs",
            host_workspace=tmp_path / "workspace", budget_usd=12.0,
        )

    assert _kwargs()[_KEYWORD] == wf._IMPLEMENTER_ROLE_LIMITS[2] == _ROLE
    # The figure is read from the implementer limits, not a second constant.
    monkeypatch.setattr(wf, "_IMPLEMENTER_ROLE_LIMITS", (12, 160_000, 5000.0))
    assert _kwargs()[_KEYWORD] == 5000.0


@pytest.mark.parametrize(
    "figure", [0, -1.0, float("inf"), float("nan"), True, "10800"],
)
@pytest.mark.parametrize("entrypoint", ["run_tier", "run_architect"])
def test_a_figure_that_is_not_a_finite_positive_number_is_refused(
    tmp_path, figure, entrypoint,
):
    from crucible.workflows import architect

    kwargs = {
        "spec": tmp_path / "missing-spec",
        "cwd": str(tmp_path),
        _KEYWORD: figure,
    }
    if entrypoint == "run_tier":
        kwargs["tier_id"] = "t0"
        call = tier_workflow.run_tier
    else:
        call = architect.run_architect
    with pytest.raises(ValueError, match=_KEYWORD):
        call(**kwargs)
    assert not list(tmp_path.iterdir())
