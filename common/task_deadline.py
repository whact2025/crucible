# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A per-task wall-clock limit checked before every dispatch.

Role calls and gates each carry their own timeout, but nothing else bounds
the whole task.  A :class:`TaskDeadline` fixes one deadline on a monotonic
clock when the task starts.  The owning workflow asks it before each dispatch
(a role call, a gate, a probe batch, a capture) and hands the dispatched step
a timeout that cannot run past the deadline.

Expiry is a typed terminal record, :class:`TaskDeadlineExpired`, not an
exception message.  Its ``detail_status`` is ``task_deadline_expired``: the
workflow outcome taxonomy classifies it as an exhausted budget, so a workflow
can place it in its terminal record unchanged, while the status itself stays
distinct from a spending cap and a reader can tell a time stop from a cost
stop.  Expiry is sticky:
after the first expired check every later check returns the same record, so
two code paths cannot disagree about whether, when, or at which step the task
ended.

Wall-clock time is read once, only to record the start instant; all deadline
arithmetic uses the injected monotonic clock.  The module performs no I/O,
keeps no global state and starts no threads.  One instance belongs to one
task and is consulted from that task's dispatching thread.  The deadline lives
in that process only: it carries no elapsed time across a restart.  A workflow
that resumes an interrupted task measures the time its earlier attempts used
and calls :func:`remaining_spec` to derive the smaller limit the new attempt
runs under.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import math
import time
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Literal

TASK_DEADLINE_SCHEMA = "crucible.task-deadline.v1"
TASK_DEADLINE_EXPIRED_SCHEMA = "crucible.task-deadline-expired.v1"
TASK_DEADLINE_RECORD_SCHEMA = "crucible.task-deadline-record.v1"

# The limit is an exact whole number of seconds.  Seven days is far above any
# single benchmark task allowance and keeps a mistyped value (for example
# milliseconds given as seconds) from silently disabling the bound.
MAX_TASK_LIMIT_SECONDS = 7 * 24 * 60 * 60

# A step handed less than this many seconds cannot do useful work, so a
# remainder below it is reported as expiry instead of a token timeout.
DEFAULT_MIN_USEFUL_REMAINING_SECONDS = 1

# The one limit this module enforces, named in every expiry record.
TASK_WALL_CLOCK_LIMIT = "task_wall_clock"

ExpiryReason = Literal["deadline_reached", "remaining_below_minimum"]
_EXPIRY_REASONS: frozenset[str] = frozenset(
    {"deadline_reached", "remaining_below_minimum"}
)

_MAX_STEP_LENGTH = 200


def _exact_int(value: object, *, field: str) -> int:
    if type(value) is not int:
        raise TypeError(f"task deadline {field} must be an exact integer")
    return value


def _validate_limits(limit_seconds: object, min_remaining: object) -> None:
    limit = _exact_int(limit_seconds, field="limit_seconds")
    if not 1 <= limit <= MAX_TASK_LIMIT_SECONDS:
        raise ValueError(
            "task deadline limit_seconds must be between 1 and "
            f"{MAX_TASK_LIMIT_SECONDS}"
        )
    minimum = _exact_int(min_remaining, field="min_useful_remaining_seconds")
    if not 1 <= minimum <= limit:
        raise ValueError(
            "task deadline min_useful_remaining_seconds must be between 1 "
            "and limit_seconds"
        )


def _finite_float(value: object) -> float | None:
    """``value`` as a float when it is a finite int or float, else None.

    An int beyond the float range is not finite here instead of raising
    ``OverflowError`` from the conversion.
    """

    if type(value) not in (int, float):
        return None
    try:
        converted = float(value)  # type: ignore[arg-type]
    except OverflowError:
        return None
    return converted if math.isfinite(converted) else None


def _validate_step(step: object) -> str:
    if type(step) is not str:
        raise TypeError("task deadline step must be a string")
    if not step or len(step) > _MAX_STEP_LENGTH or not step.isprintable():
        raise ValueError(
            "task deadline step must be 1 to "
            f"{_MAX_STEP_LENGTH} printable characters"
        )
    return step


def _closed_keys(value: Mapping[str, Any], expected: frozenset[str], name: str) -> None:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")
    keys = set(value)
    if keys != expected:
        raise ValueError(
            f"{name} fields differ: missing={sorted(expected - keys)}, "
            f"extra={sorted(str(key) for key in keys - expected)}"
        )


@dataclasses.dataclass(frozen=True)
class TaskDeadlineSpec:
    """The validated, canonical per-task limit carried in run arguments.

    ``min_useful_remaining_seconds`` may equal ``limit_seconds``: the task can
    then dispatch only at its very start, before any time has elapsed.
    """

    limit_seconds: int
    min_useful_remaining_seconds: int = DEFAULT_MIN_USEFUL_REMAINING_SECONDS

    def __post_init__(self) -> None:
        _validate_limits(self.limit_seconds, self.min_useful_remaining_seconds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": TASK_DEADLINE_SCHEMA,
            "limit_seconds": self.limit_seconds,
            "min_useful_remaining_seconds": self.min_useful_remaining_seconds,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> TaskDeadlineSpec:
        _closed_keys(
            value,
            frozenset({
                "schema_version", "limit_seconds", "min_useful_remaining_seconds",
            }),
            "TaskDeadlineSpec",
        )
        if value["schema_version"] != TASK_DEADLINE_SCHEMA:
            raise ValueError("unsupported TaskDeadlineSpec schema")
        return cls(
            limit_seconds=value["limit_seconds"],
            min_useful_remaining_seconds=value["min_useful_remaining_seconds"],
        )


@dataclasses.dataclass(frozen=True)
class TaskDeadlineExpired:
    """Typed terminal outcome: the task's wall-clock limit ended the task.

    ``step`` names the dispatch that was about to start and did not.
    ``elapsed_seconds`` is the monotonic time since the task started, read at
    that check.
    """

    detail_status: ClassVar[str] = "task_deadline_expired"
    error_kind: ClassVar[str] = "TaskDeadlineExpired"

    limit: str
    reason: ExpiryReason
    limit_seconds: int
    min_useful_remaining_seconds: int
    elapsed_seconds: float
    step: str

    def __post_init__(self) -> None:
        if self.limit != TASK_WALL_CLOCK_LIMIT:
            raise ValueError("task deadline expiry names an unknown limit")
        if type(self.reason) is not str or self.reason not in _EXPIRY_REASONS:
            raise ValueError("task deadline expiry reason is invalid")
        _validate_limits(self.limit_seconds, self.min_useful_remaining_seconds)
        if type(self.elapsed_seconds) is not float or not math.isfinite(
            self.elapsed_seconds
        ):
            raise TypeError("task deadline elapsed_seconds must be a finite float")
        _validate_step(self.step)
        remaining = self.limit_seconds - self.elapsed_seconds
        if self.reason == "deadline_reached" and remaining > 0:
            raise ValueError("deadline_reached conflicts with elapsed_seconds")
        if self.reason == "remaining_below_minimum" and not (
            0 < remaining < self.min_useful_remaining_seconds
        ):
            raise ValueError("remaining_below_minimum conflicts with elapsed_seconds")

    @property
    def error_message(self) -> str:
        return (
            f"task wall-clock limit of {self.limit_seconds} s reached "
            f"({self.reason}) after {self.elapsed_seconds:.3f} s, "
            f"before step {self.step!r}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": TASK_DEADLINE_EXPIRED_SCHEMA,
            "limit": self.limit,
            "reason": self.reason,
            "limit_seconds": self.limit_seconds,
            "min_useful_remaining_seconds": self.min_useful_remaining_seconds,
            "elapsed_seconds": self.elapsed_seconds,
            "step": self.step,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> TaskDeadlineExpired:
        _closed_keys(
            value,
            frozenset({
                "schema_version", "limit", "reason", "limit_seconds",
                "min_useful_remaining_seconds", "elapsed_seconds", "step",
            }),
            "TaskDeadlineExpired",
        )
        if value["schema_version"] != TASK_DEADLINE_EXPIRED_SCHEMA:
            raise ValueError("unsupported TaskDeadlineExpired schema")
        return cls(
            limit=value["limit"],
            reason=value["reason"],
            limit_seconds=value["limit_seconds"],
            min_useful_remaining_seconds=value["min_useful_remaining_seconds"],
            elapsed_seconds=value["elapsed_seconds"],
            step=value["step"],
        )


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


class TaskDeadline:
    """One task's running deadline, fixed when the instance is created."""

    def __init__(
        self,
        spec: TaskDeadlineSpec,
        *,
        clock: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], dt.datetime] = _utc_now,
    ) -> None:
        if type(spec) is not TaskDeadlineSpec:
            raise TypeError("TaskDeadline requires a TaskDeadlineSpec")
        self._spec = spec
        self._clock = clock
        self._start = self._read_clock()
        self._last = self._start
        started = wall_clock()
        if not isinstance(started, dt.datetime) or started.utcoffset() is None:
            raise ValueError("task deadline start instant must be timezone-aware")
        self._started_at = started.astimezone(dt.timezone.utc).isoformat(
            timespec="microseconds"
        )
        self._expired: TaskDeadlineExpired | None = None

    @property
    def spec(self) -> TaskDeadlineSpec:
        return self._spec

    @property
    def deadline_monotonic(self) -> float:
        """The deadline as a reading of the injected monotonic clock.

        A step whose own timer starts some time after :meth:`bound` (after a
        container start or a lease) recomputes its timeout at its real start
        as the smaller of the bound and this value minus the clock reading
        then, so dispatch latency cannot carry it past the deadline.
        """

        return self._start + self._spec.limit_seconds

    @property
    def started_at(self) -> str:
        """ISO-8601 start instant in UTC, for records only."""

        return self._started_at

    @property
    def expired(self) -> TaskDeadlineExpired | None:
        """The sticky expiry outcome, or None while the task may continue."""

        return self._expired

    def _read_clock(self) -> float:
        reading = _finite_float(self._clock())
        if reading is None:
            raise ValueError("task deadline clock must return a finite number")
        return reading

    def check(self, step: str) -> float | TaskDeadlineExpired:
        """Return the remaining seconds before ``step`` starts, or the expiry.

        The task has expired when the remaining time is at most zero or below
        the spec's minimum useful remainder.  Once an expiry is returned, every
        later call returns that same record without reading the clock or
        validating ``step``, so no later argument error can replace it.
        """

        if self._expired is not None:
            return self._expired
        _validate_step(step)
        now = self._read_clock()
        if now < self._last:
            raise ValueError("task deadline clock went backwards")
        elapsed = now - self._start
        if not math.isfinite(elapsed):
            raise ValueError("task deadline clock readings overflow elapsed time")
        self._last = now
        remaining = self._spec.limit_seconds - elapsed
        if remaining > 0 and remaining >= self._spec.min_useful_remaining_seconds:
            return remaining
        self._expired = TaskDeadlineExpired(
            limit=TASK_WALL_CLOCK_LIMIT,
            reason="deadline_reached" if remaining <= 0 else "remaining_below_minimum",
            limit_seconds=self._spec.limit_seconds,
            min_useful_remaining_seconds=self._spec.min_useful_remaining_seconds,
            elapsed_seconds=elapsed,
            step=step,
        )
        return self._expired

    def bound(self, step: str, cap_seconds: float) -> float | TaskDeadlineExpired:
        """Return the timeout to hand ``step``: its own cap or the remainder.

        ``cap_seconds`` is the step's own limit (a role cap, a gate timeout)
        and must be a finite positive number.  The result is never zero or
        negative; when too little time remains the expiry is returned instead.
        The minimum useful remainder governs only the time left in the task:
        a cap smaller than it is the step's own choice and is returned as is.
        The remainder is measured at this call; see :attr:`deadline_monotonic`
        for a step whose timer starts later.  After expiry the stored record is
        returned before any argument is validated.
        """

        if self._expired is not None:
            return self._expired
        cap = _finite_float(cap_seconds)
        if cap is None:
            raise TypeError("task deadline cap_seconds must be a finite number")
        if cap <= 0:
            raise ValueError("task deadline cap_seconds must be positive")
        remaining = self.check(step)
        if isinstance(remaining, TaskDeadlineExpired):
            return remaining
        return min(cap, remaining)

    def to_record(self) -> dict[str, Any]:
        """The deadline as it belongs in a run's records."""

        return {
            "schema_version": TASK_DEADLINE_RECORD_SCHEMA,
            "deadline": self._spec.to_dict(),
            "started_at": self._started_at,
            "expired": None if self._expired is None else self._expired.to_dict(),
        }


def remaining_spec(
    spec: TaskDeadlineSpec, *, prior_wall_seconds: float, step: str
) -> TaskDeadlineSpec | TaskDeadlineExpired:
    """The limit left for a resumed task, or its expiry.

    ``prior_wall_seconds`` is the wall-clock time the task's earlier attempts
    already used.  The returned spec keeps the minimum useful remainder and
    has ``limit_seconds`` equal to the whole seconds still left, rounded
    down; the subtraction is done in floating point, as ``TaskDeadline.check``
    does it, so a prior time below the precision of the limit counts as none.
    When fewer seconds than the minimum useful remainder are left, the task
    is over before ``step`` starts and the expiry record is returned instead,
    with the original ``limit_seconds`` and ``elapsed_seconds`` equal to the
    time already used.

    A ``TaskDeadline`` built from the returned spec measures only the resumed
    attempt: its own expiry names the reduced limit and the attempt's
    elapsed time. A caller that reports the whole task keeps the original
    spec and ``prior_wall_seconds`` beside that record.

    A negative, non-finite or non-numeric prior time is refused: an unknown
    amount of used time must never be read as none.
    """

    if type(spec) is not TaskDeadlineSpec:
        raise TypeError("remaining_spec requires a TaskDeadlineSpec")
    if type(prior_wall_seconds) not in (int, float):
        raise TypeError("task deadline prior_wall_seconds must be a number")
    prior = _finite_float(prior_wall_seconds)
    if prior is None:
        raise ValueError("task deadline prior_wall_seconds must be finite")
    if prior < 0:
        raise ValueError("task deadline prior_wall_seconds must not be negative")
    _validate_step(step)
    remaining = spec.limit_seconds - prior
    if not math.isfinite(remaining):
        raise ValueError("task deadline prior_wall_seconds overflows the limit")
    left = math.floor(remaining)
    if left >= spec.min_useful_remaining_seconds:
        return TaskDeadlineSpec(
            limit_seconds=left,
            min_useful_remaining_seconds=spec.min_useful_remaining_seconds,
        )
    # The minimum is a whole number, so ``left`` falls below it exactly when
    # the unrounded remainder does; the record's own consistency check holds.
    return TaskDeadlineExpired(
        limit=TASK_WALL_CLOCK_LIMIT,
        reason="deadline_reached" if remaining <= 0 else "remaining_below_minimum",
        limit_seconds=spec.limit_seconds,
        min_useful_remaining_seconds=spec.min_useful_remaining_seconds,
        elapsed_seconds=prior,
        step=step,
    )


__all__ = [
    "DEFAULT_MIN_USEFUL_REMAINING_SECONDS",
    "MAX_TASK_LIMIT_SECONDS",
    "TASK_DEADLINE_EXPIRED_SCHEMA",
    "TASK_DEADLINE_RECORD_SCHEMA",
    "TASK_DEADLINE_SCHEMA",
    "TASK_WALL_CLOCK_LIMIT",
    "ExpiryReason",
    "TaskDeadline",
    "TaskDeadlineExpired",
    "TaskDeadlineSpec",
    "remaining_spec",
]
