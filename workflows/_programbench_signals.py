# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Interrupts and termination signals of a ProgramBench implement run.

A task's clean-up (its containers, its storage lease, its derived image) must
run on any exit, an interrupt included, and the interrupt must then reach the
caller. Two pieces make that hold:

- ``termination_as_interrupt``: while an implement run is open, SIGTERM and
  SIGHUP raise a plain ``KeyboardInterrupt`` instead of ending the process at
  once, so they take the same clean-up path as a Ctrl-C. A handler is
  installed only where the signal's handler is the default: a run started
  with a signal ignored (``nohup``) keeps ignoring it. The exception is the
  exact ``KeyboardInterrupt`` type, because the mutation journal recognises
  only that type as an interrupt it can replay.
- ``InterruptWindow``: around a task's clean-up, a repeated interrupt is
  deferred once (logged and absorbed) and a second one abandons the clean-up.
  What an abandoned clean-up leaves is collected by the next invocation's
  preflight.

Both act on the main thread only (Python delivers signals there), and both
always restore the handlers they replaced.

The task summary and the checkpoint outcome of an interrupted task travel on
the propagating exception, under ``TASK_SUMMARY_ATTRIBUTE`` and
``CHECKPOINT_ATTRIBUTE``, so each caller can record its part before the
exception goes on.
"""

from __future__ import annotations

import gc
import logging
import signal
import threading
import traceback
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import FrameType, TracebackType
from typing import Any

logger = logging.getLogger(__name__)

TERMINATION_SIGNAL_NAMES = ("SIGTERM", "SIGHUP")
"""Signals that end an implement run by interrupting it, when their handler
is the default."""
INTERRUPT_SIGNAL_NAMES = ("SIGINT", *TERMINATION_SIGNAL_NAMES)

TASK_SUMMARY_ATTRIBUTE = "programbench_task_summary"
"""Attribute of a propagating exception that holds the interrupted task's
summary, once its clean-up has run."""
CHECKPOINT_ATTRIBUTE = "programbench_checkpoint_outcome"
"""Attribute of a propagating exception that holds the interrupted task's
checkpoint outcome, once its final lifecycle row is written."""

_received: list[str] = []


def received_signal() -> str | None:
    """The first termination signal turned into an interrupt since the last
    ``forget_received``; ``None`` when there was none (a Ctrl-C is not
    recorded: it raises without a handler of this module)."""

    return _received[0] if _received else None


def forget_received() -> None:
    _received.clear()


def _on_main_thread() -> bool:
    return threading.current_thread() is threading.main_thread()


def _signal_number(name: str) -> int | None:
    number = getattr(signal, name, None)
    return int(number) if number is not None else None


def interrupt_for(name: str) -> KeyboardInterrupt:
    """The exception a signal of ``name`` raises: a bare one for SIGINT, as
    Python's own handler raises it, and one carrying the name otherwise."""

    return KeyboardInterrupt() if name == "SIGINT" else KeyboardInterrupt(name)


def _raise_interrupt(signum: int, _frame: FrameType | None) -> None:
    name = signal.Signals(signum).name
    _received.append(name)
    raise interrupt_for(name)


@contextmanager
def termination_as_interrupt() -> Iterator[tuple[str, ...]]:
    """Turn SIGTERM and SIGHUP into a plain ``KeyboardInterrupt`` while the
    block runs; yields the names of the signals it took over."""

    installed: list[tuple[int, Any]] = []
    try:
        if _on_main_thread():
            for name in TERMINATION_SIGNAL_NAMES:
                number = _signal_number(name)
                if number is None or signal.getsignal(number) is not signal.SIG_DFL:
                    continue
                installed.append((number, signal.signal(number, _raise_interrupt)))
        yield tuple(signal.Signals(number).name for number, _previous in installed)
    finally:
        for number, previous in reversed(installed):
            signal.signal(number, previous)


class InterruptWindow:
    """Defers one repeated interrupt while a clean-up runs.

    On entry, every interrupt signal whose current handler would raise (a
    Python callable: the default SIGINT handler, or a handler of
    ``termination_as_interrupt``) gets this window's handler instead. The
    first signal is logged and absorbed, and its name kept in ``deferred``;
    the next one raises ``KeyboardInterrupt`` and so abandons the clean-up.
    A signal that is ignored, or whose default action ends the process, is
    left alone. Off the main thread the window does nothing. The caller
    decides what a deferred signal means once the clean-up is done."""

    def __init__(self) -> None:
        self.deferred: list[str] = []
        self._installed: list[tuple[int, Any]] = []

    def __enter__(self) -> InterruptWindow:
        if not _on_main_thread():
            return self
        try:
            for name in INTERRUPT_SIGNAL_NAMES:
                number = _signal_number(name)
                if number is None:
                    continue
                current: Callable[..., Any] | int | None = signal.getsignal(number)
                if not callable(current):
                    continue
                self._installed.append((number, signal.signal(number, self._handle)))
        except BaseException:
            self._restore()
            raise
        return self

    def _handle(self, signum: int, _frame: FrameType | None) -> None:
        name = signal.Signals(signum).name
        if name != "SIGINT":
            _received.append(name)
        self.deferred.append(name)
        if len(self.deferred) == 1:
            logger.warning(
                "programbench: %s received during a task's clean-up; the clean-up goes on "
                "(a second signal abandons it)",
                name,
            )
            return
        raise interrupt_for(name)

    def _restore(self) -> None:
        while self._installed:
            number, previous = self._installed.pop()
            signal.signal(number, previous)

    def __exit__(
        self,
        _type: type[BaseException] | None,
        _value: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        self._restore()


MAX_CHAINED_EXCEPTIONS = 64
"""Bound on the chained exceptions ``release_frames`` walks."""


def release_frames(exc: BaseException) -> None:
    """Drop the local variables of the finished frames an interrupt's
    traceback holds, and collect what that frees.

    An exception kept for re-raising keeps every frame it passed through
    alive, and with them any context still suspended there: a writer's lock
    on the checkout keeps its descriptors open, and so the lease's mount
    stays busy. An exception that is handled and dropped frees them at once;
    an interrupt kept across the clean-up must free them the same way before
    the clean-up runs. The traceback itself (code and line of each frame) is
    kept; a frame still running is left as it is."""

    seen: set[int] = set()
    pending: list[BaseException] = [exc]
    while pending and len(seen) < MAX_CHAINED_EXCEPTIONS:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        traceback.clear_frames(item.__traceback__)
        for chained in (item.__cause__, item.__context__):
            if chained is not None:
                pending.append(chained)
    gc.collect()


def attach(exc: BaseException, name: str, value: object) -> None:
    """Put ``value`` on a propagating exception; an exception that takes no
    attributes is left as it is."""

    try:
        setattr(exc, name, value)
    except (AttributeError, TypeError):
        logger.warning("programbench: could not attach %s to %s", name, type(exc).__name__)


def attached(exc: BaseException, name: str) -> object | None:
    return getattr(exc, name, None)


__all__ = [
    "CHECKPOINT_ATTRIBUTE",
    "INTERRUPT_SIGNAL_NAMES",
    "TASK_SUMMARY_ATTRIBUTE",
    "TERMINATION_SIGNAL_NAMES",
    "InterruptWindow",
    "attach",
    "attached",
    "forget_received",
    "interrupt_for",
    "received_signal",
    "release_frames",
    "termination_as_interrupt",
]
