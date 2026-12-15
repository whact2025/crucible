# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""An interrupt or a termination signal during a ProgramBench task.

The task's clean-up runs on any exit and the interrupt then propagates: the
lease is released and retired, the containers and the derived image are
removed, the lifecycle row and the task summary say ``task_interrupted``,
and the run ends in the core's ``cancelled`` status with its cost marked a
lower bound. A repeated interrupt during the clean-up is deferred once; a
second one abandons the clean-up. SIGTERM and SIGHUP become a plain
``KeyboardInterrupt`` where their handler was the default.

The fakes are the ones of ``test_workflows_programbench``; signals are sent
to this process only, and only where the handler that receives them raises.
"""

from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import signal
import threading
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from crucible.common.task_deadline import TaskDeadlineSpec
from crucible.products.programbench import containers
from crucible.workflows import _outcome
from crucible.workflows import _programbench_cascade as cascade
from crucible.workflows._provider_settlement import ProviderSettlementCleanupError
from crucible.workflows import _programbench_probes as probes
from crucible.workflows import _programbench_records as records
from crucible.workflows import _programbench_task as task_mod
from crucible.workflows import programbench as wf

from .test_workflows_programbench import (
    _REFERENCE,
    _REVISION,
    DEV,
    SCORED,
    SELECTION,
    Env,
    _no_lease,
    _raise,
    _row,
    _single_call_result,
)

INTERRUPTED = "task_interrupted"
"""The task status of an interrupted attempt, as the summary and the
lifecycle row spell it."""
SUMMARY_ATTRIBUTE = "programbench_task_summary"
CHECKPOINT_ATTRIBUTE = "programbench_checkpoint_outcome"

needs_signals = pytest.mark.skipif(
    not hasattr(signal, "SIGHUP") or os.name != "posix", reason="needs POSIX signals"
)


def _signals() -> ModuleType:
    # Imported where it is used, so that every test of this file fails on its
    # own assertion while the module does not exist yet.
    return importlib.import_module("crucible.workflows._programbench_signals")


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    return Env(tmp_path, monkeypatch)


@contextlib.contextmanager
def _handler(number: int, handler: Any) -> Iterator[None]:
    previous = signal.signal(number, handler)
    try:
        yield
    finally:
        signal.signal(number, previous)


def _summary(exc: BaseException) -> task_mod.TaskSummary:
    found = getattr(exc, SUMMARY_ATTRIBUTE, None)
    assert isinstance(found, task_mod.TaskSummary), f"no task summary on {type(exc).__name__}"
    return found


# ---------- the task: clean-up on an interrupt ----------


def test_an_interrupt_in_a_step_cleans_up_and_then_propagates(env: Env) -> None:
    def pull(image: str) -> str:
        env.recorder.call("pull", image)
        raise KeyboardInterrupt

    env.monkeypatch.setattr(task_mod, "pull_image", pull)

    with pytest.raises(KeyboardInterrupt) as raised:
        env.run_task()

    assert type(raised.value) is KeyboardInterrupt
    summary = _summary(raised.value)
    assert summary.status == INTERRUPTED and summary.result_status == INTERRUPTED
    assert summary.error_step == "pull" and summary.error is not None
    assert summary.error.startswith("KeyboardInterrupt")
    events = env.recorder.events
    for name in ("kill", "remove_containers", "quota_exit", "retire"):
        assert name in events, (name, events)
    assert summary.cleanup_status == task_mod.CLEANUP_OK, summary.cleanup_errors
    assert summary.storage_settlement is not None and summary.storage_settlement["status"] == "settled"
    assert not os.path.lexists(env.leased)
    # No model was called before the pull: the cost is exact.
    assert summary.cost_usd == 0.0 and summary.cost_incomplete is False


def test_an_interrupt_during_the_authoring_call_tears_down_and_marks_the_cost_incomplete(env: Env) -> None:
    def run_cascade(inputs: cascade.CascadeInputs, **_kwargs: Any) -> cascade.CascadeResult:
        env.recorder.call("cascade", inputs)
        raise KeyboardInterrupt

    env.monkeypatch.setattr(cascade, "run_cascade", run_cascade)

    with pytest.raises(KeyboardInterrupt) as raised:
        env.run_task()

    summary = _summary(raised.value)
    assert summary.status == INTERRUPTED and summary.error_step == "cascade"
    events = env.recorder.events
    for name in ("teardown", "kill", "remove_containers", "quota_exit", "retire", "remove_image"):
        assert name in events, (name, events)
    assert "capture" not in env.recorder.calls and "hold_or_issue" not in env.recorder.calls
    # The child's cost is read, but the call in flight was paid for an
    # unknown amount: the total is a lower bound.
    assert summary.costs is not None and summary.costs["authoring_usd"] == pytest.approx(0.25)
    assert summary.cost_incomplete is True


def test_an_interrupt_releases_what_its_frames_held_before_the_clean_up(env: Env) -> None:
    # A context left suspended in an interrupted frame (a writer lock held
    # on the checkout, say) keeps its descriptors open while anything holds
    # the frame; the interrupt's own traceback does, and the lease's mount
    # then cannot be retired.
    held = {"open": False, "at_kill": None}

    def holder() -> Iterator[None]:
        held["open"] = True
        try:
            yield
        finally:
            held["open"] = False

    def run_cascade(inputs: cascade.CascadeInputs, **_kwargs: Any) -> cascade.CascadeResult:
        suspended = holder()
        next(suspended)
        raise KeyboardInterrupt

    def kill(scope: str, key: str, *, run_docker: Any) -> tuple[str, ...]:
        env.recorder.call("kill", key)
        held["at_kill"] = held["open"]
        return ()

    env.monkeypatch.setattr(cascade, "run_cascade", run_cascade)
    env.monkeypatch.setattr(containers, "kill_task_containers", kill)

    with pytest.raises(KeyboardInterrupt) as raised:
        env.run_task()

    assert held["at_kill"] is False
    assert _summary(raised.value).status == INTERRUPTED
    # The traceback still names where the interrupt came from.
    assert raised.traceback[-1].name == "run_cascade"


class _RetainedOwner:
    """A Tier-style settlement owner kept on an interrupt: its retry
    settles the writer (here: closes what it held) and then replays the
    interrupt, as the core's owners do once everything has settled."""

    def __init__(self, held: dict[str, Any], *, error: BaseException | None = None) -> None:
        self.held = held
        self.error = error
        self.cleanup_complete = False
        self.retries = 0

    def retry_cleanup(self) -> None:
        self.retries += 1
        if self.error is not None:
            raise self.error
        self.held["open"] = False
        self.cleanup_complete = True
        raise KeyboardInterrupt


def _interrupt_with_owner(owner: _RetainedOwner) -> KeyboardInterrupt:
    retained = ProviderSettlementCleanupError(
        owner,  # type: ignore[arg-type]
        primary_error=KeyboardInterrupt(),
        cleanup_error=KeyboardInterrupt(),
    )
    interrupt = KeyboardInterrupt()
    interrupt.__cause__ = retained
    return interrupt


def test_an_interrupt_settles_the_retained_writer_before_the_clean_up(env: Env) -> None:
    # The core keeps an interrupted writer's settlement (and its locks on the
    # checkout) on a retry owner in the interrupt's cause chain; until it is
    # retried the checkout stays open and the lease's mount busy.
    held: dict[str, Any] = {"open": True, "at_kill": None}
    owner = _RetainedOwner(held)

    def run_cascade(inputs: cascade.CascadeInputs, **_kwargs: Any) -> cascade.CascadeResult:
        raise _interrupt_with_owner(owner)

    def kill(scope: str, key: str, *, run_docker: Any) -> tuple[str, ...]:
        env.recorder.call("kill", key)
        held["at_kill"] = held["open"]
        return ()

    env.monkeypatch.setattr(cascade, "run_cascade", run_cascade)
    env.monkeypatch.setattr(containers, "kill_task_containers", kill)

    with pytest.raises(KeyboardInterrupt) as raised:
        env.run_task()

    assert owner.retries == 1 and held["at_kill"] is False
    summary = _summary(raised.value)
    assert summary.status == INTERRUPTED and summary.cleanup_status == task_mod.CLEANUP_OK


def test_a_writer_settlement_that_fails_is_a_clean_up_failure_and_the_clean_up_goes_on(env: Env) -> None:
    held: dict[str, Any] = {"open": True}
    owner = _RetainedOwner(held, error=RuntimeError("journal restore refused"))

    def run_cascade(inputs: cascade.CascadeInputs, **_kwargs: Any) -> cascade.CascadeResult:
        raise _interrupt_with_owner(owner)

    env.monkeypatch.setattr(cascade, "run_cascade", run_cascade)

    with pytest.raises(KeyboardInterrupt) as raised:
        env.run_task()

    summary = _summary(raised.value)
    assert summary.status == INTERRUPTED
    assert summary.cleanup_status == task_mod.CLEANUP_FAILED
    assert any("journal restore refused" in item for item in summary.cleanup_errors), summary.cleanup_errors
    for name in ("teardown", "quota_exit", "retire", "remove_image"):
        assert name in env.recorder.events, (name, env.recorder.events)


# ---------- cost truth ----------


def test_an_authoring_call_that_raised_marks_its_cost_incomplete(env: Env) -> None:
    # The child's summary after an exception is a failure summary: its costs
    # come from an earlier checkpoint and miss the call that raised.
    env.cascade_error = "RuntimeError: boom"

    summary = env.run_task()

    assert summary.status == records.STATUS_CASCADE_ERROR
    assert summary.cost_usd == pytest.approx(0.25)
    assert summary.cost_incomplete is True


def test_a_single_call_that_raised_marks_its_cost_incomplete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env = Env(tmp_path, monkeypatch, arm="C")
    monkeypatch.setattr(
        cascade, "run_single_call", lambda **_kwargs: _single_call_result(error="RuntimeError: boom")
    )

    summary = env.run_task()

    assert summary.status == records.STATUS_CASCADE_ERROR
    assert summary.cost_incomplete is True


def test_a_completed_authoring_call_keeps_an_exact_cost(env: Env) -> None:
    summary = env.run_task()

    assert summary.status == records.STATUS_SUBMITTED
    assert summary.cost_incomplete is False


@pytest.mark.parametrize("debt", [True, False], ids=["debt", "no_debt"])
def test_an_explorer_ledger_in_debt_marks_the_cost_incomplete(env: Env, debt: bool) -> None:
    def explore(ctx: probes.ProbeContext, *, rounds: int, ledger: Any) -> probes.ExplorationResult:
        env.recorder.call("exploration", rounds)
        if debt:
            # What a settle that raised leaves: the call's cost is unknown.
            for usage in ledger._usage.values():
                usage.accounting_debt = True
        return probes.ExplorationResult(rounds=(), ended="stop", cost_usd=0.0, development_budget={})

    env.monkeypatch.setattr(probes, "run_exploration", explore)

    summary = env.run_task(exploration_allowed=True)

    assert "exploration" in env.recorder.calls
    assert summary.cost_incomplete is debt


# ---------- the lifecycle row and resume ----------


def _checkpoint_kwargs(env: Env) -> dict[str, Any]:
    return dict(
        args=env.args,
        run_dir=env.run_dir,
        spec_root=env.spec_root,
        task=DEV,
        arm="dryrun",
        image_digest_pin=None,
        task_budget_usd=5.0,
        deadline_spec=TaskDeadlineSpec(limit_seconds=1000),
        exploration_allowed=False,
        fingerprint="sha256:" + "1" * 64,
        clock=env.clock,
        now=env.now,
        lease=_no_lease,
    )


def test_an_interrupted_attempt_writes_its_final_row_and_reruns_only_with_a_reason(env: Env) -> None:
    def interrupted_pull(image: str) -> str:
        env.clock.value += 7.0
        raise KeyboardInterrupt

    env.monkeypatch.setattr(task_mod, "pull_image", interrupted_pull)

    with pytest.raises(KeyboardInterrupt) as raised:
        records.execute_task_with_checkpoint(run_task=task_mod.run_programbench_task, **_checkpoint_kwargs(env))

    rows = records.read_lifecycle(env.args.lifecycle_out)
    assert [row.status for row in rows] == [INTERRUPTED], rows
    assert rows[0].wall_seconds == pytest.approx(7.0)
    checkpoint = getattr(raised.value, CHECKPOINT_ATTRIBUTE, None)
    assert isinstance(checkpoint, records.CheckpointOutcome)
    assert checkpoint.status == INTERRUPTED and checkpoint.wall_seconds == pytest.approx(7.0)
    assert checkpoint.summary is not None and checkpoint.summary.status == INTERRUPTED

    skipped = records.execute_task_with_checkpoint(
        run_task=_raise(AssertionError("rerun")), **_checkpoint_kwargs(env)
    )
    assert skipped.status == INTERRUPTED and skipped.summary is None
    assert skipped.decision is not None and skipped.decision.action == records.RESUME_SKIP
    assert "interrupted" in skipped.decision.reason and "cascade_error" not in skipped.decision.reason

    env.monkeypatch.setattr(task_mod, "pull_image", lambda _image: _REFERENCE)
    env.args.rerun_reason = "the first attempt was interrupted by the operator"
    rerun = records.execute_task_with_checkpoint(run_task=task_mod.run_programbench_task, **_checkpoint_kwargs(env))
    assert rerun.status == records.STATUS_SUBMITTED
    assert rerun.decision is not None and rerun.decision.rerun_reason_used is True
    assert rerun.decision.prior_wall_seconds == pytest.approx(7.0)


def test_an_interrupted_task_is_a_failed_task_of_the_run() -> None:
    assert wf.derive_run_status([_row(INTERRUPTED), _row("submitted", cost_incomplete=True)], None) == (
        wf.STATUS_TASKS_FAILED
    )
    assert INTERRUPTED in records.TASK_STATUSES and INTERRUPTED in records.RERUN_REASON_STATUSES
    assert INTERRUPTED not in records.REUSABLE_TASK_STATUSES


# ---------- the deferral window around the clean-up ----------


@needs_signals
def test_an_interrupt_during_a_normal_clean_up_is_deferred_once_then_raised(env: Env) -> None:
    sent: list[str] = []

    def kill(scope: str, key: str, *, run_docker: Any) -> tuple[str, ...]:
        env.recorder.call("kill", key)
        if not sent:
            sent.append("SIGINT")
            os.kill(os.getpid(), signal.SIGINT)
        return ()

    env.monkeypatch.setattr(containers, "kill_task_containers", kill)

    with _handler(signal.SIGINT, signal.default_int_handler), pytest.raises(KeyboardInterrupt) as raised:
        env.run_task()

    assert type(raised.value) is KeyboardInterrupt
    # The clean-up went on after the deferred interrupt, and the task's own
    # result is kept: it ended before the interrupt.
    summary = _summary(raised.value)
    assert summary.status == records.STATUS_SUBMITTED
    for name in ("quota_exit", "retire", "remove_image"):
        assert name in env.recorder.events, (name, env.recorder.events)
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


@needs_signals
def test_a_second_interrupt_abandons_the_clean_up(env: Env) -> None:
    def pull(image: str) -> str:
        raise KeyboardInterrupt

    def kill(scope: str, key: str, *, run_docker: Any) -> tuple[str, ...]:
        env.recorder.call("kill", key)
        os.kill(os.getpid(), signal.SIGINT)
        os.kill(os.getpid(), signal.SIGINT)
        return ()

    env.monkeypatch.setattr(task_mod, "pull_image", pull)
    env.monkeypatch.setattr(containers, "kill_task_containers", kill)

    with _handler(signal.SIGINT, signal.default_int_handler), pytest.raises(KeyboardInterrupt) as raised:
        env.run_task()

    # The first repeat was deferred; the second ended the clean-up where it
    # was: the lease is left for the next invocation's preflight.
    assert "kill" in env.recorder.events and "quota_exit" not in env.recorder.events
    assert getattr(raised.value, SUMMARY_ATTRIBUTE, None) is None
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


@needs_signals
def test_one_repeated_interrupt_during_the_interrupted_clean_up_is_absorbed(env: Env) -> None:
    def pull(image: str) -> str:
        raise KeyboardInterrupt

    def kill(scope: str, key: str, *, run_docker: Any) -> tuple[str, ...]:
        env.recorder.call("kill", key)
        os.kill(os.getpid(), signal.SIGINT)
        return ()

    env.monkeypatch.setattr(task_mod, "pull_image", pull)
    env.monkeypatch.setattr(containers, "kill_task_containers", kill)

    with _handler(signal.SIGINT, signal.default_int_handler), pytest.raises(KeyboardInterrupt) as raised:
        env.run_task()

    summary = _summary(raised.value)
    assert summary.status == INTERRUPTED and summary.cleanup_status == task_mod.CLEANUP_OK
    assert "retire" in env.recorder.events


@needs_signals
def test_the_window_defers_one_repeat_and_raises_on_the_second() -> None:
    signals = _signals()
    with _handler(signal.SIGINT, signal.default_int_handler):
        window = signals.InterruptWindow()
        with pytest.raises(KeyboardInterrupt) as raised:
            with window:
                os.kill(os.getpid(), signal.SIGINT)
                assert window.deferred == ["SIGINT"]
                os.kill(os.getpid(), signal.SIGINT)
        assert type(raised.value) is KeyboardInterrupt
        assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


@needs_signals
def test_the_window_is_not_installed_over_an_ignored_interrupt() -> None:
    signals = _signals()
    with _handler(signal.SIGINT, signal.SIG_IGN):
        window = signals.InterruptWindow()
        with window:
            assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN
            os.kill(os.getpid(), signal.SIGINT)
        assert window.deferred == []
        assert signal.getsignal(signal.SIGINT) is signal.SIG_IGN


def test_the_window_does_nothing_off_the_main_thread() -> None:
    signals = _signals()
    before = signal.getsignal(signal.SIGINT)
    seen: list[object] = []

    def body() -> None:
        try:
            with signals.InterruptWindow() as window:
                seen.append(window.deferred)
        except BaseException as exc:  # noqa: BLE001 - reported below
            seen.append(exc)

    thread = threading.Thread(target=body)
    thread.start()
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    assert seen == [[]]
    assert signal.getsignal(signal.SIGINT) is before


# ---------- termination signals ----------


@needs_signals
def test_a_termination_signal_raises_a_plain_interrupt_and_the_handlers_are_restored() -> None:
    signals = _signals()
    with _handler(signal.SIGTERM, signal.SIG_DFL), _handler(signal.SIGHUP, signal.SIG_DFL):
        signals.forget_received()
        with pytest.raises(KeyboardInterrupt) as raised:
            with signals.termination_as_interrupt() as installed:
                assert set(installed) == {"SIGTERM", "SIGHUP"}
                os.kill(os.getpid(), signal.SIGTERM)
        # Exactly the type a Ctrl-C raises: the mutation journal recognises
        # only that type as an interrupt it can replay.
        assert type(raised.value) is KeyboardInterrupt
        assert signals.received_signal() == "SIGTERM"
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL
        signals.forget_received()


@needs_signals
def test_an_ignored_hangup_stays_ignored() -> None:
    signals = _signals()
    with _handler(signal.SIGTERM, signal.SIG_DFL), _handler(signal.SIGHUP, signal.SIG_IGN):
        with signals.termination_as_interrupt() as installed:
            assert installed == ("SIGTERM",)
            assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
            os.kill(os.getpid(), signal.SIGHUP)
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_IGN
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL


def test_termination_handlers_are_not_installed_off_the_main_thread() -> None:
    signals = _signals()
    seen: list[object] = []

    def body() -> None:
        try:
            with signals.termination_as_interrupt() as installed:
                seen.append(installed)
        except BaseException as exc:  # noqa: BLE001 - reported below
            seen.append(exc)

    thread = threading.Thread(target=body)
    thread.start()
    thread.join(timeout=10.0)
    assert not thread.is_alive()
    assert seen == [()]


@needs_signals
def test_sigterm_inside_a_task_cleans_up_and_records_the_signal(env: Env) -> None:
    signals = _signals()

    def pull(image: str) -> str:
        assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL, "no SIGTERM handler is installed"
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("the signal did not interrupt the step")

    env.monkeypatch.setattr(task_mod, "pull_image", pull)
    with _handler(signal.SIGTERM, signal.SIG_DFL), _handler(signal.SIGHUP, signal.SIG_DFL):
        signals.forget_received()
        with pytest.raises(KeyboardInterrupt) as raised:
            with signals.termination_as_interrupt():
                env.run_task()
        assert type(raised.value) is KeyboardInterrupt
        summary = _summary(raised.value)
        assert summary.status == INTERRUPTED and summary.error == "KeyboardInterrupt: SIGTERM"
        assert "retire" in env.recorder.events
        assert signals.received_signal() == "SIGTERM"
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        signals.forget_received()


# ---------- the command ----------


class _Summary:
    def __init__(self, task_id: str, status: str, cost: float, *, incomplete: bool) -> None:
        self.status = status
        self.task_id = task_id
        self.cost = cost
        self.incomplete = incomplete

    def to_payload(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "cost_usd": self.cost,
            "cost_incomplete": self.incomplete,
            "cleanup_status": task_mod.CLEANUP_OK,
            "attempt_refs": [],
        }


def _implement_two_tasks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, second: Any
) -> tuple[pytest.ExceptionInfo[KeyboardInterrupt], dict[str, Any], dict[str, Any], dict[str, Any]]:
    clean = SimpleNamespace(default=SimpleNamespace(extra={}), roles={})
    monkeypatch.setattr(records, "load_verified_selection", lambda *_args: SELECTION)
    monkeypatch.setattr(wf, "load_routing", lambda **_kwargs: clean)
    monkeypatch.setattr(wf, "routing_fingerprint", lambda _routing: "sha256:" + "4" * 64)
    monkeypatch.setattr(wf, "routing_feature_fingerprint", lambda _routing: "sha256:" + "4" * 64)
    monkeypatch.setattr(wf, "routing_source_fingerprint", lambda _routing: None)
    monkeypatch.setattr(_outcome, "record_provenance_inputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(records, "source_files_fingerprint", lambda **_kwargs: "sha256:" + "6" * 64)
    monkeypatch.setattr(wf, "docker_available", lambda: True)
    monkeypatch.setattr(wf, "_collect_dead_attempts", lambda _scope: None)
    monkeypatch.setattr(wf, "bind_routing_snapshot", lambda _routing: contextlib.nullcontext())

    def execute(**kwargs: Any) -> records.CheckpointOutcome:
        task = kwargs["task"]
        if task is DEV:
            summary = _Summary(task.task_id, records.STATUS_SUBMITTED, 1.0, incomplete=False)
            return records.CheckpointOutcome(records.STATUS_SUBMITTED, None, summary, "a" * 32, None, None, 1.0)
        return second(task)

    monkeypatch.setattr(records, "execute_task_with_checkpoint", execute)
    spec = tmp_path / "spec"
    with pytest.raises(KeyboardInterrupt) as raised:
        wf.main(
            [
                "--implement",
                "--spec", str(spec),
                "--tasks-root", str(tmp_path / "tasks"),
                "--selection", str(tmp_path / "selection.json"),
                "--task-id", DEV.task_id,
                "--task-id", SCORED[0].task_id,
                "--arm", "dryrun",
                "--tests-revision", _REVISION,
                "--budget-usd-per-task", "5",
                "--lifecycle-out", str(tmp_path / "lifecycle.jsonl"),
                "--exploration-rounds", "0",
                "--skip-disk-check",
            ]
        )
    (run_dir,) = sorted(path.parent for path in spec.glob("runs/*/result.json"))
    result = json.loads((run_dir / "result.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    outcome = json.loads((run_dir / "outcome.json").read_text())
    return raised, result, summary, outcome


def test_an_interrupted_run_is_cancelled_with_a_lower_bound_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(task: Any) -> records.CheckpointOutcome:
        exc = KeyboardInterrupt()
        summary = _Summary(task.task_id, INTERRUPTED, 0.5, incomplete=True)
        setattr(
            exc,
            CHECKPOINT_ATTRIBUTE,
            records.CheckpointOutcome(INTERRUPTED, None, summary, "b" * 32, None, None, 2.0),
        )
        raise exc

    raised, result, summary, outcome = _implement_two_tasks(tmp_path, monkeypatch, interrupted)

    assert type(raised.value) is KeyboardInterrupt
    assert result["status"] == "cancelled" and result["error_kind"] == "KeyboardInterrupt"
    assert result["cost_usd"] == pytest.approx(1.5)
    assert _outcome.classify_terminal_status(result["status"]) is _outcome.TerminalClass.CANCELLED
    assert outcome["terminal_class"] == "cancelled"
    assert summary["status"] == "cancelled" and summary["workflow"] == "programbench"
    assert summary["cost_usd"] == pytest.approx(1.5)
    assert summary["cost_usd_is_lower_bound"] is True and summary["accounting_debt"] is True
    assert summary["halt_reason"] == "interrupted" and summary["signal"] is None
    assert [item["status"] for item in summary["tasks"]] == [records.STATUS_SUBMITTED, INTERRUPTED]
    assert summary["tasks"][1]["checkpoint"]["status"] == INTERRUPTED
    assert summary["tasks_selected"] == 2 and summary["tasks_not_started"] == 0
    assert summary["mode"] == "implement" and summary["arm"] == "dryrun"


@needs_signals
def test_sigterm_during_a_run_cancels_it_and_names_the_signal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    signals = _signals()

    def terminated(task: Any) -> records.CheckpointOutcome:
        assert signal.getsignal(signal.SIGTERM) is not signal.SIG_DFL, "no SIGTERM handler is installed"
        os.kill(os.getpid(), signal.SIGTERM)
        raise AssertionError("the signal did not interrupt the task")

    with _handler(signal.SIGTERM, signal.SIG_DFL), _handler(signal.SIGHUP, signal.SIG_DFL):
        raised, result, summary, _outcome_payload = _implement_two_tasks(tmp_path, monkeypatch, terminated)
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_DFL
        assert signal.getsignal(signal.SIGHUP) is signal.SIG_DFL
    signals.forget_received()

    assert type(raised.value) is KeyboardInterrupt
    assert result["status"] == "cancelled" and result["cost_usd"] == pytest.approx(1.0)
    assert summary["signal"] == "SIGTERM"
    # No summary came back from the interrupted task: its row says so, and
    # its unknown spend makes the total a lower bound with debt.
    second = summary["tasks"][1]
    assert second["status"] == INTERRUPTED and second["cost_incomplete"] is True
    assert summary["cost_usd_is_lower_bound"] is True and summary["accounting_debt"] is True


def test_an_interrupt_before_any_model_call_keeps_the_cost_exact_but_a_lower_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def interrupted(task: Any) -> records.CheckpointOutcome:
        exc = KeyboardInterrupt()
        summary = _Summary(task.task_id, INTERRUPTED, 0.0, incomplete=False)
        setattr(
            exc,
            CHECKPOINT_ATTRIBUTE,
            records.CheckpointOutcome(INTERRUPTED, None, summary, "b" * 32, None, None, 2.0),
        )
        raise exc

    _raised, result, summary, _outcome_payload = _implement_two_tasks(tmp_path, monkeypatch, interrupted)

    assert result["status"] == "cancelled" and result["cost_usd"] == pytest.approx(1.0)
    assert summary["cost_usd_is_lower_bound"] is True and summary["accounting_debt"] is False


def test_the_loop_keeps_the_rows_of_an_interrupted_run(env: Env) -> None:
    # The rows of tasks that ran before the interrupt reach the caller's
    # progress record, so the run's terminal can report them.
    progress = wf._RunProgress()

    def execute(**kwargs: Any) -> records.CheckpointOutcome:
        task = kwargs["task"]
        if task is DEV:
            summary = _Summary(task.task_id, records.STATUS_SUBMITTED, 1.0, incomplete=False)
            return records.CheckpointOutcome(records.STATUS_SUBMITTED, None, summary, "a" * 32, None, None, 1.0)
        raise KeyboardInterrupt

    env.monkeypatch.setattr(records, "execute_task_with_checkpoint", execute)
    args: argparse.Namespace = env.args
    args.task_wall_seconds = 1000
    args.budget_usd_per_task = 5.0
    args.budget_usd = None

    class Handle:
        run_dir = env.run_dir
        events: list[dict[str, Any]] = []

        def write_event(self, payload: dict[str, Any]) -> None:
            self.events.append(payload)

    handle = Handle()
    with pytest.raises(KeyboardInterrupt):
        wf._implement_serial(
            args,
            handle,  # type: ignore[arg-type]
            (DEV, SCORED[0], SCORED[1]),
            spec_root=env.spec_root,
            pins={},
            safety=None,
            inputs=args.programbench_fingerprint_inputs,
            progress=progress,
        )

    assert [row["status"] for row in progress.rows] == [records.STATUS_SUBMITTED, INTERRUPTED]
    assert progress.rows[1]["cost_incomplete"] is True
    assert handle.events[-1]["phase"] == "interrupted" and handle.events[-1]["index"] == 2
