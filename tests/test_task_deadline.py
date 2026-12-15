# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

from __future__ import annotations

import dataclasses
import datetime as dt
import json
from collections.abc import Callable, Iterable

import pytest

from crucible.common.task_deadline import (
    DEFAULT_MIN_USEFUL_REMAINING_SECONDS,
    MAX_TASK_LIMIT_SECONDS,
    TASK_DEADLINE_EXPIRED_SCHEMA,
    TASK_DEADLINE_RECORD_SCHEMA,
    TASK_DEADLINE_SCHEMA,
    TASK_WALL_CLOCK_LIMIT,
    TaskDeadline,
    TaskDeadlineExpired,
    TaskDeadlineSpec,
    remaining_spec,
)
from crucible.workflows._outcome import TerminalClass, classify_terminal_status

_START = dt.datetime(2026, 1, 2, 3, 4, 5, 678901, tzinfo=dt.timezone.utc)


class FakeClock:
    """Monotonic readings set by the test; never real time."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.reads = 0

    def __call__(self) -> float:
        self.reads += 1
        return self.now


def _sequence(values: Iterable[float]) -> Callable[[], float]:
    iterator = iter(values)
    return lambda: next(iterator)


def _deadline(
    limit: int = 100,
    *,
    minimum: int = DEFAULT_MIN_USEFUL_REMAINING_SECONDS,
    clock: Callable[[], float] | None = None,
) -> TaskDeadline:
    return TaskDeadline(
        TaskDeadlineSpec(limit, minimum),
        clock=clock if clock is not None else FakeClock(),
        wall_clock=lambda: _START,
    )


# --- spec validation and payload ---------------------------------------------


def test_spec_round_trip_is_exact_and_json_safe() -> None:
    spec = TaskDeadlineSpec(21_600, 30)
    payload = spec.to_dict()
    assert payload == {
        "schema_version": TASK_DEADLINE_SCHEMA,
        "limit_seconds": 21_600,
        "min_useful_remaining_seconds": 30,
    }
    assert TaskDeadlineSpec.from_mapping(payload) == spec
    reloaded = json.loads(json.dumps(payload))
    assert TaskDeadlineSpec.from_mapping(reloaded) == spec
    assert TaskDeadlineSpec.from_mapping(reloaded).to_dict() == payload


def test_spec_default_minimum_is_documented_constant() -> None:
    assert TaskDeadlineSpec(10).min_useful_remaining_seconds == (
        DEFAULT_MIN_USEFUL_REMAINING_SECONDS
    )


def test_spec_is_frozen() -> None:
    spec = TaskDeadlineSpec(10)
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.limit_seconds = 20  # type: ignore[misc]


@pytest.mark.parametrize("value", [True, False, 10.0, "10", None, 10.5])
def test_spec_refuses_non_integer_limit(value: object) -> None:
    with pytest.raises(TypeError):
        TaskDeadlineSpec(value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [0, -1, MAX_TASK_LIMIT_SECONDS + 1])
def test_spec_refuses_limit_out_of_range(value: int) -> None:
    with pytest.raises(ValueError):
        TaskDeadlineSpec(value)


def test_spec_accepts_limit_bounds() -> None:
    assert TaskDeadlineSpec(1).limit_seconds == 1
    assert TaskDeadlineSpec(MAX_TASK_LIMIT_SECONDS).limit_seconds == (
        MAX_TASK_LIMIT_SECONDS
    )


@pytest.mark.parametrize("value", [True, 1.0, "1"])
def test_spec_refuses_non_integer_minimum(value: object) -> None:
    with pytest.raises(TypeError):
        TaskDeadlineSpec(10, value)  # type: ignore[arg-type]


@pytest.mark.parametrize("value", [0, -1, 11])
def test_spec_refuses_minimum_out_of_range(value: int) -> None:
    with pytest.raises(ValueError):
        TaskDeadlineSpec(10, value)


def test_spec_minimum_may_equal_limit() -> None:
    assert TaskDeadlineSpec(10, 10).min_useful_remaining_seconds == 10


@pytest.mark.parametrize(
    "payload",
    [
        {"limit_seconds": 10, "min_useful_remaining_seconds": 1},
        {
            "schema_version": TASK_DEADLINE_SCHEMA,
            "limit_seconds": 10,
            "min_useful_remaining_seconds": 1,
            "extra": 1,
        },
        {
            "schema_version": "crucible.task-deadline.v0",
            "limit_seconds": 10,
            "min_useful_remaining_seconds": 1,
        },
    ],
)
def test_spec_from_mapping_is_closed(payload: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        TaskDeadlineSpec.from_mapping(payload)


def test_spec_from_mapping_refuses_float_limit() -> None:
    with pytest.raises(TypeError):
        TaskDeadlineSpec.from_mapping({
            "schema_version": TASK_DEADLINE_SCHEMA,
            "limit_seconds": 10.0,
            "min_useful_remaining_seconds": 1,
        })


def test_spec_from_mapping_refuses_non_mapping() -> None:
    with pytest.raises(TypeError):
        TaskDeadlineSpec.from_mapping([("limit_seconds", 10)])  # type: ignore[arg-type]


# --- check before dispatch ---------------------------------------------------


def test_check_returns_remaining_seconds() -> None:
    clock = FakeClock()
    deadline = _deadline(100, clock=clock)
    assert deadline.check("role:planner") == 100.0
    clock.now += 40
    assert deadline.check("gate:build") == 60.0
    assert deadline.expired is None


def test_exactly_at_deadline_is_expired() -> None:
    clock = FakeClock()
    deadline = _deadline(100, clock=clock)
    clock.now += 100
    outcome = deadline.check("gate:build")
    assert isinstance(outcome, TaskDeadlineExpired)
    assert outcome.reason == "deadline_reached"
    assert outcome.limit == TASK_WALL_CLOCK_LIMIT
    assert outcome.limit_seconds == 100
    assert outcome.elapsed_seconds == 100.0
    assert outcome.step == "gate:build"


def test_one_tick_before_deadline_is_below_minimum() -> None:
    clock = FakeClock(0.0)
    deadline = _deadline(100, clock=clock)
    clock.now = 99.75
    outcome = deadline.check("capture")
    assert isinstance(outcome, TaskDeadlineExpired)
    assert outcome.reason == "remaining_below_minimum"
    assert outcome.elapsed_seconds == 99.75


def test_minimum_remainder_boundary() -> None:
    clock = FakeClock(0.0)
    deadline = _deadline(100, minimum=10, clock=clock)
    clock.now = 89.75
    assert deadline.check("probe-batch") == 10.25
    clock.now = 90.0
    assert deadline.check("probe-batch") == 10.0
    clock.now = 90.25
    outcome = deadline.check("probe-batch")
    assert isinstance(outcome, TaskDeadlineExpired)
    assert outcome.reason == "remaining_below_minimum"
    assert outcome.min_useful_remaining_seconds == 10


def test_remaining_equal_to_minimum_is_dispatchable() -> None:
    # With the minimum equal to one second, one second before the deadline is
    # still dispatchable and anything later is not.
    clock = FakeClock(0.0)
    deadline = _deadline(100, minimum=1, clock=clock)
    clock.now = 99.0
    assert deadline.check("role:implementer") == 1.0


def test_expiry_is_sticky_with_same_elapsed_and_step() -> None:
    clock = FakeClock()
    deadline = _deadline(100, clock=clock)
    clock.now += 150
    first = deadline.check("role:implementer")
    assert isinstance(first, TaskDeadlineExpired)
    reads = clock.reads
    clock.now += 1000
    second = deadline.check("gate:build")
    third = deadline.bound("capture", 30)
    assert second is first and third is first
    assert second.elapsed_seconds == 150.0
    assert second.step == "role:implementer"
    assert deadline.expired is first
    assert clock.reads == reads


def test_sticky_expiry_holds_even_if_clock_would_allow() -> None:
    # A reading that would have remained in bounds after expiry cannot revive
    # the task: the second answer is the recorded one.
    readings = [0.0, 0.0, 100.0]
    deadline = _deadline(100, clock=_sequence(readings))
    assert deadline.check("a") == 100.0
    outcome = deadline.check("b")
    assert isinstance(outcome, TaskDeadlineExpired)
    assert deadline.check("c") is outcome


def test_equal_clock_readings_are_deterministic() -> None:
    deadline = _deadline(100, clock=_sequence([5.0, 5.0, 5.0, 5.0]))
    assert deadline.check("a") == 100.0
    assert deadline.check("b") == 100.0
    assert deadline.bound("c", 30) == 30.0


def test_clock_jumping_far_ahead_expires() -> None:
    deadline = _deadline(100, clock=_sequence([0.0, 1e12]))
    outcome = deadline.check("role:planner")
    assert isinstance(outcome, TaskDeadlineExpired)
    assert outcome.reason == "deadline_reached"
    assert outcome.elapsed_seconds == 1e12


def test_integer_clock_readings_are_accepted() -> None:
    deadline = _deadline(100, clock=_sequence([3, 13]))
    remaining = deadline.check("a")
    assert remaining == 90.0 and type(remaining) is float


def test_clock_going_backwards_is_refused() -> None:
    deadline = _deadline(100, clock=_sequence([10.0, 20.0, 15.0]))
    assert deadline.check("a") == 90.0
    with pytest.raises(ValueError, match="backwards"):
        deadline.check("b")


@pytest.mark.parametrize("reading", [float("nan"), float("inf"), True, "1"])
def test_clock_must_return_finite_number(reading: object) -> None:
    with pytest.raises(ValueError):
        TaskDeadline(
            TaskDeadlineSpec(10),
            clock=lambda: reading,  # type: ignore[arg-type,return-value]
            wall_clock=lambda: _START,
        )


def test_wall_clock_is_only_a_recorded_start_instant() -> None:
    calls: list[int] = []

    def wall() -> dt.datetime:
        calls.append(1)
        return _START

    clock = FakeClock()
    deadline = TaskDeadline(TaskDeadlineSpec(100), clock=clock, wall_clock=wall)
    clock.now += 10
    assert deadline.check("a") == 90.0
    deadline.bound("b", 5)
    assert calls == [1]
    assert deadline.started_at == "2026-01-02T03:04:05.678901+00:00"


def test_naive_wall_clock_is_refused() -> None:
    with pytest.raises(ValueError):
        TaskDeadline(
            TaskDeadlineSpec(10),
            clock=FakeClock(),
            wall_clock=lambda: dt.datetime(2026, 1, 1),
        )


def test_deadline_requires_exact_spec() -> None:
    with pytest.raises(TypeError):
        TaskDeadline({"limit_seconds": 10}, clock=FakeClock())  # type: ignore[arg-type]


@pytest.mark.parametrize("step", ["", "x" * 201, "a\nb"])
def test_step_name_is_validated(step: str) -> None:
    with pytest.raises(ValueError):
        _deadline().check(step)


def test_step_name_must_be_string() -> None:
    with pytest.raises(TypeError):
        _deadline().check(3)  # type: ignore[arg-type]


# --- in-flight bound -----------------------------------------------------------


def test_bound_returns_step_cap_when_smaller() -> None:
    clock = FakeClock()
    deadline = _deadline(21_600, clock=clock)
    clock.now += 600
    assert deadline.bound("role:implementer", 10_800) == 10_800.0


def test_bound_returns_remaining_when_smaller() -> None:
    clock = FakeClock()
    deadline = _deadline(21_600, clock=clock)
    clock.now += 20_000
    assert deadline.bound("gate:build", 900) == 900.0
    clock.now += 1_000
    assert deadline.bound("role:implementer", 10_800) == 600.0


def test_bound_accepts_float_cap_and_is_never_zero() -> None:
    clock = FakeClock(0.0)
    deadline = _deadline(100, minimum=5, clock=clock)
    assert deadline.bound("probe", 0.5) == 0.5
    clock.now = 95.0
    assert deadline.bound("probe", 180) == 5.0
    clock.now = 100.0
    outcome = deadline.bound("probe", 180)
    assert isinstance(outcome, TaskDeadlineExpired)
    assert outcome.step == "probe"


def test_bound_below_minimum_is_expiry() -> None:
    clock = FakeClock(0.0)
    deadline = _deadline(100, minimum=30, clock=clock)
    clock.now = 75.0
    outcome = deadline.bound("role:reviewer", 600)
    assert isinstance(outcome, TaskDeadlineExpired)
    assert outcome.reason == "remaining_below_minimum"
    assert outcome.elapsed_seconds == 75.0


@pytest.mark.parametrize("cap", [True, "10", None, float("nan"), float("inf")])
def test_bound_refuses_non_numeric_cap(cap: object) -> None:
    with pytest.raises(TypeError):
        _deadline().bound("a", cap)  # type: ignore[arg-type]


@pytest.mark.parametrize("cap", [0, 0.0, -1, -0.5])
def test_bound_refuses_non_positive_cap(cap: float) -> None:
    with pytest.raises(ValueError):
        _deadline().bound("a", cap)


def test_refused_cap_does_not_consume_a_check() -> None:
    clock = FakeClock()
    deadline = _deadline(100, clock=clock)
    clock.now += 100
    with pytest.raises(ValueError):
        deadline.bound("a", 0)
    assert deadline.expired is None


# --- typed terminal outcome ----------------------------------------------------


def test_expiry_maps_to_budget_exhausted_terminal_class() -> None:
    clock = FakeClock()
    deadline = _deadline(10, clock=clock)
    clock.now += 11
    outcome = deadline.check("gate:build")
    assert isinstance(outcome, TaskDeadlineExpired)
    # A time stop has its own status, apart from a spending cap, in the same
    # exhausted-budget class.
    assert outcome.detail_status == "task_deadline_expired"
    assert classify_terminal_status(outcome.detail_status) is (
        TerminalClass.BUDGET_EXHAUSTED
    )
    assert outcome.error_kind == "TaskDeadlineExpired"
    assert "10 s" in outcome.error_message
    assert "gate:build" in outcome.error_message


def test_expiry_round_trip_is_exact_and_json_safe() -> None:
    clock = FakeClock(0.0)
    deadline = _deadline(21_600, minimum=30, clock=clock)
    clock.now = 21_590.125
    outcome = deadline.check("role:implementer")
    assert isinstance(outcome, TaskDeadlineExpired)
    payload = outcome.to_dict()
    assert payload == {
        "schema_version": TASK_DEADLINE_EXPIRED_SCHEMA,
        "limit": TASK_WALL_CLOCK_LIMIT,
        "reason": "remaining_below_minimum",
        "limit_seconds": 21_600,
        "min_useful_remaining_seconds": 30,
        "elapsed_seconds": 21_590.125,
        "step": "role:implementer",
    }
    assert TaskDeadlineExpired.from_mapping(payload) == outcome
    reloaded = json.loads(json.dumps(payload))
    assert TaskDeadlineExpired.from_mapping(reloaded) == outcome
    assert TaskDeadlineExpired.from_mapping(reloaded).to_dict() == payload


def test_expiry_is_frozen() -> None:
    outcome = TaskDeadlineExpired(
        limit=TASK_WALL_CLOCK_LIMIT,
        reason="deadline_reached",
        limit_seconds=10,
        min_useful_remaining_seconds=1,
        elapsed_seconds=10.0,
        step="a",
    )
    with pytest.raises(dataclasses.FrozenInstanceError):
        outcome.step = "b"  # type: ignore[misc]


def _expiry_payload(**changes: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": TASK_DEADLINE_EXPIRED_SCHEMA,
        "limit": TASK_WALL_CLOCK_LIMIT,
        "reason": "deadline_reached",
        "limit_seconds": 10,
        "min_useful_remaining_seconds": 1,
        "elapsed_seconds": 12.0,
        "step": "a",
    }
    payload.update(changes)
    return payload


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": "crucible.task-deadline-expired.v0"},
        {"limit": "role_cap"},
        {"reason": "timeout"},
        {"limit_seconds": 0},
        {"reason": "deadline_reached", "elapsed_seconds": 9.5},
        {"reason": "remaining_below_minimum", "elapsed_seconds": 10.0},
        {"reason": "remaining_below_minimum", "elapsed_seconds": 8.0},
        {"step": ""},
    ],
)
def test_expiry_from_mapping_refuses_inconsistent_values(
    changes: dict[str, object],
) -> None:
    with pytest.raises(ValueError):
        TaskDeadlineExpired.from_mapping(_expiry_payload(**changes))


@pytest.mark.parametrize(
    "changes",
    [
        {"elapsed_seconds": 12},
        {"elapsed_seconds": float("nan")},
        {"limit_seconds": 10.0},
        {"limit_seconds": True},
    ],
)
def test_expiry_from_mapping_refuses_wrong_types(changes: dict[str, object]) -> None:
    with pytest.raises(TypeError):
        TaskDeadlineExpired.from_mapping(_expiry_payload(**changes))


def test_expiry_from_mapping_is_closed() -> None:
    payload = _expiry_payload()
    payload["extra"] = 1
    with pytest.raises(ValueError):
        TaskDeadlineExpired.from_mapping(payload)
    del payload["extra"]
    del payload["step"]
    with pytest.raises(ValueError):
        TaskDeadlineExpired.from_mapping(payload)


# --- record ------------------------------------------------------------------


def test_record_carries_spec_start_and_expiry() -> None:
    clock = FakeClock()
    deadline = _deadline(100, minimum=2, clock=clock)
    record = deadline.to_record()
    assert record == {
        "schema_version": TASK_DEADLINE_RECORD_SCHEMA,
        "deadline": TaskDeadlineSpec(100, 2).to_dict(),
        "started_at": "2026-01-02T03:04:05.678901+00:00",
        "expired": None,
    }
    clock.now += 100
    outcome = deadline.check("gate:build")
    assert isinstance(outcome, TaskDeadlineExpired)
    record = deadline.to_record()
    assert record["expired"] == outcome.to_dict()
    assert json.loads(json.dumps(record)) == record
    assert deadline.spec == TaskDeadlineSpec(100, 2)


# --- dispatch start, overflow and precedence ---------------------------------


def test_deadline_instant_is_exposed_on_the_monotonic_clock() -> None:
    # A step whose timer starts after the check can recompute its timeout
    # from the absolute deadline at its real start.
    clock = FakeClock(0.0)
    deadline = _deadline(100, clock=clock)
    assert deadline.deadline_monotonic == 100.0
    clock.now = 90.0
    assert deadline.bound("gate", 900) == 10.0
    step_start = 95.0
    assert step_start + (deadline.deadline_monotonic - step_start) == 100.0


def test_elapsed_overflow_is_refused_as_a_clock_fault() -> None:
    deadline = _deadline(100, clock=_sequence([-1e308, 1e308, 1e308]))
    with pytest.raises(ValueError, match="clock"):
        deadline.check("a")
    assert deadline.expired is None


def test_huge_integer_cap_is_refused_as_documented() -> None:
    with pytest.raises(TypeError):
        _deadline().bound("a", 10**400)


def test_huge_integer_clock_reading_is_refused_as_documented() -> None:
    with pytest.raises(ValueError):
        TaskDeadline(
            TaskDeadlineSpec(10),
            clock=lambda: 10**400,
            wall_clock=lambda: _START,
        )


def test_sticky_expiry_takes_precedence_over_argument_errors() -> None:
    clock = FakeClock(0.0)
    deadline = _deadline(10, clock=clock)
    clock.now = 20.0
    outcome = deadline.check("a")
    assert isinstance(outcome, TaskDeadlineExpired)
    assert deadline.bound("b", 0) is outcome
    assert deadline.check("") is outcome


def test_started_at_is_normalised_to_utc() -> None:
    plus_five = dt.timezone(dt.timedelta(hours=5))
    deadline = TaskDeadline(
        TaskDeadlineSpec(10),
        clock=FakeClock(),
        wall_clock=lambda: dt.datetime(2026, 1, 1, tzinfo=plus_five),
    )
    assert deadline.started_at == "2025-12-31T19:00:00.000000+00:00"


# --- resume: the limit left after earlier attempts ---------------------------


def test_remaining_spec_subtracts_prior_time_and_rounds_down() -> None:
    spec = TaskDeadlineSpec(21_600, 30)
    left = remaining_spec(spec, prior_wall_seconds=600.75, step="resume")
    assert left == TaskDeadlineSpec(20_999, 30)
    assert type(left.limit_seconds) is int


def test_remaining_spec_with_no_prior_time_keeps_the_limit() -> None:
    spec = TaskDeadlineSpec(100, 5)
    assert remaining_spec(spec, prior_wall_seconds=0, step="resume") == spec
    assert remaining_spec(spec, prior_wall_seconds=0.0, step="resume") == spec


def test_remaining_spec_integer_prior_is_exact() -> None:
    left = remaining_spec(TaskDeadlineSpec(100), prior_wall_seconds=40, step="resume")
    assert left == TaskDeadlineSpec(60)


def test_remaining_spec_remainder_equal_to_minimum_is_a_spec() -> None:
    left = remaining_spec(
        TaskDeadlineSpec(100, 10), prior_wall_seconds=90.0, step="resume"
    )
    assert left == TaskDeadlineSpec(10, 10)


def test_remaining_spec_below_minimum_is_expiry() -> None:
    spec = TaskDeadlineSpec(100, 10)
    outcome = remaining_spec(spec, prior_wall_seconds=90.25, step="resume")
    assert isinstance(outcome, TaskDeadlineExpired)
    assert outcome.reason == "remaining_below_minimum"
    assert outcome.limit == TASK_WALL_CLOCK_LIMIT
    assert outcome.limit_seconds == 100
    assert outcome.min_useful_remaining_seconds == 10
    assert outcome.elapsed_seconds == 90.25
    assert outcome.step == "resume"
    assert outcome.detail_status == "task_deadline_expired"
    assert TaskDeadlineExpired.from_mapping(outcome.to_dict()) == outcome


def test_remaining_spec_fraction_below_one_second_is_expiry() -> None:
    outcome = remaining_spec(
        TaskDeadlineSpec(100), prior_wall_seconds=99.5, step="resume"
    )
    assert isinstance(outcome, TaskDeadlineExpired)
    assert outcome.reason == "remaining_below_minimum"


@pytest.mark.parametrize("prior", [100, 100.0, 150.5, 1e300])
def test_remaining_spec_used_up_limit_is_deadline_reached(prior: float) -> None:
    outcome = remaining_spec(TaskDeadlineSpec(100), prior_wall_seconds=prior, step="resume")
    assert isinstance(outcome, TaskDeadlineExpired)
    assert outcome.reason == "deadline_reached"
    assert outcome.elapsed_seconds == float(prior)
    assert type(outcome.elapsed_seconds) is float


@pytest.mark.parametrize("prior", [-1, -0.5, float("nan"), float("inf"), float("-inf")])
def test_remaining_spec_refuses_unusable_prior_time(prior: float) -> None:
    with pytest.raises(ValueError):
        remaining_spec(TaskDeadlineSpec(100), prior_wall_seconds=prior, step="resume")


def test_remaining_spec_refuses_an_integer_beyond_float_range() -> None:
    with pytest.raises(ValueError):
        remaining_spec(
            TaskDeadlineSpec(100), prior_wall_seconds=10**400, step="resume"
        )


@pytest.mark.parametrize("prior", [True, "10", None])
def test_remaining_spec_refuses_non_numeric_prior_time(prior: object) -> None:
    with pytest.raises(TypeError):
        remaining_spec(
            TaskDeadlineSpec(100),
            prior_wall_seconds=prior,  # type: ignore[arg-type]
            step="resume",
        )


def test_remaining_spec_refuses_a_spec_of_another_type() -> None:
    with pytest.raises(TypeError):
        remaining_spec(
            {"limit_seconds": 100},  # type: ignore[arg-type]
            prior_wall_seconds=0,
            step="resume",
        )


@pytest.mark.parametrize("step", ["", "x" * 201, "a\nb"])
def test_remaining_spec_validates_the_step(step: str) -> None:
    with pytest.raises(ValueError):
        remaining_spec(TaskDeadlineSpec(100), prior_wall_seconds=0, step=step)


def test_remaining_spec_arguments_are_keyword_only() -> None:
    with pytest.raises(TypeError):
        remaining_spec(TaskDeadlineSpec(100), 0, "resume")  # type: ignore[misc]


def test_remaining_spec_result_runs_a_fresh_deadline() -> None:
    left = remaining_spec(TaskDeadlineSpec(100, 5), prior_wall_seconds=70.4, step="resume")
    assert isinstance(left, TaskDeadlineSpec)
    clock = FakeClock(0.0)
    deadline = TaskDeadline(left, clock=clock, wall_clock=lambda: _START)
    assert deadline.check("role:planner") == 29.0
    clock.now = 24.5
    outcome = deadline.check("capture")
    assert isinstance(outcome, TaskDeadlineExpired)
    assert outcome.reason == "remaining_below_minimum"


@pytest.mark.parametrize("prior", [-0.0, 5e-324])
def test_remaining_spec_prior_below_float_precision_counts_as_none(prior: float) -> None:
    spec = TaskDeadlineSpec(100, 5)
    assert remaining_spec(spec, prior_wall_seconds=prior, step="resume") == spec


def test_a_resumed_attempt_expiry_names_the_reduced_limit() -> None:
    left = remaining_spec(TaskDeadlineSpec(100, 5), prior_wall_seconds=90.5, step="resume")
    assert left == TaskDeadlineSpec(9, 5)
    clock = FakeClock(0.0)
    deadline = TaskDeadline(left, clock=clock, wall_clock=lambda: _START)
    clock.now = 9.0
    outcome = deadline.check("capture")
    assert isinstance(outcome, TaskDeadlineExpired)
    # The attempt's own record: the reduced limit and the attempt's time,
    # not the original limit or the time of the earlier attempts.
    assert outcome.limit_seconds == 9
    assert outcome.elapsed_seconds == 9.0
