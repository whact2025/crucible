# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""ProgramBench task results as counts, and the benchmark's score arithmetic.

The official evaluator writes one result file per task. That file carries the
hidden tests' names and their expected and actual output, so it is hidden
material: it stays where deterministic harness code put it. What may leave it
is this record: how many of the task's counted tests exist and how many
passed, and the evaluator's own error code if it reported one.

The benchmark's figures, as its tooling computes them:

- a task is **resolved** when every counted test passed;
- **near** when at least 95 percent passed;
- both are shares of the tasks that were to be run, so a task without a
  result counts as not resolved.

Two rules keep a partial run from reading as a result:

- A task the evaluator did not grade is ``unevaluated`` and carries no
  counts. It is never recorded as zero tests passed. (A task the evaluator
  graded with an error of the candidate's making, such as a failed build, is
  ``evaluated`` with zero passed: that is the evaluator's own verdict.)
- The suite result says how many selected tasks are unevaluated, and gives
  the mean pass rate both over the evaluated tasks and over all selected
  tasks with the unevaluated ones at zero.

Pure arithmetic on integers: no container, no model, no evaluator is touched
here, and no test name ever enters a record.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

BENCHMARK_TASKS = 200
"""Tasks in the benchmark. Its registry scores every run over this number."""

TASK_RESULT_SCHEMA = "crucible.programbench.task-result.v1"

_STATUS_EVALUATED = "evaluated"
_STATUS_UNEVALUATED = "unevaluated"
_STATUSES = frozenset({_STATUS_EVALUATED, _STATUS_UNEVALUATED})
_RECORD_FIELDS = frozenset(
    {
        "schema",
        "task_id",
        "status",
        "tests_counted",
        "tests_passed",
        "evaluator_error",
        "reason",
    }
)
_SAFE_PART = r"[a-z0-9]+(?:[._-][a-z0-9]+)*"
_SAFE_TASK_ID = re.compile(rf"{_SAFE_PART}__{_SAFE_PART}\.[0-9a-f]{{7}}\Z")
_SAFE_CODE = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)*\Z")
_MAX_TASK_ID_LENGTH = 96
_MAX_CODE_LENGTH = 64
_MAX_TESTS = 10_000_000


class ProgramBenchResultError(ValueError):
    """Raised when a task result or a set of results is not admissible."""


def _require_count(value: Any, *, label: str) -> int:
    if type(value) is not int or not 0 <= value <= _MAX_TESTS:
        raise ProgramBenchResultError(
            f"{label} must be an exact integer from 0 to {_MAX_TESTS}"
        )
    return value


def _require_code(value: Any, *, label: str, required: bool) -> str:
    if type(value) is not str or len(value) > _MAX_CODE_LENGTH:
        raise ProgramBenchResultError(f"{label} must be a short string")
    if not value:
        if required:
            raise ProgramBenchResultError(f"{label} is required")
        return value
    if not _SAFE_CODE.fullmatch(value):
        raise ProgramBenchResultError(f"{label} must be a plain identifier")
    return value


@dataclass(frozen=True)
class ProgramBenchTaskResult:
    """What one task's evaluation amounts to, as counts.

    ``tests_counted`` is the number of the task's tests the benchmark counts
    (expected and not ignored); ``tests_passed`` how many of those passed.
    ``evaluator_error`` is the evaluator's own error code for a graded task
    (for example a failed build), empty otherwise. An ``unevaluated`` task has
    no counts and a ``reason``.
    """

    task_id: str
    status: str
    tests_counted: int | None = None
    tests_passed: int | None = None
    evaluator_error: str = ""
    reason: str = ""

    def __post_init__(self) -> None:
        if (
            type(self.task_id) is not str
            or len(self.task_id) > _MAX_TASK_ID_LENGTH
            or self.task_id.count("__") != 1
            or not _SAFE_TASK_ID.fullmatch(self.task_id)
        ):
            raise ProgramBenchResultError(
                f"result task_id is not a task id: {self.task_id!r}"
            )
        if type(self.status) is not str or self.status not in _STATUSES:
            raise ProgramBenchResultError(
                f"result status must be one of {sorted(_STATUSES)!r}"
            )
        if self.status == _STATUS_EVALUATED:
            counted = _require_count(self.tests_counted, label="tests_counted")
            passed = _require_count(self.tests_passed, label="tests_passed")
            if counted == 0:
                raise ProgramBenchResultError(
                    "an evaluated task counts at least one test"
                )
            if passed > counted:
                raise ProgramBenchResultError(
                    "a task cannot pass more tests than it counts"
                )
            _require_code(self.evaluator_error, label="evaluator_error", required=False)
            if self.reason:
                raise ProgramBenchResultError("an evaluated task carries no reason")
        else:
            if self.tests_counted is not None or self.tests_passed is not None:
                raise ProgramBenchResultError("an unevaluated task carries no counts")
            if self.evaluator_error:
                raise ProgramBenchResultError(
                    "an unevaluated task carries no evaluator error"
                )
            _require_code(self.reason, label="reason", required=True)

    @classmethod
    def evaluated(
        cls,
        task_id: str,
        *,
        tests_counted: int,
        tests_passed: int,
        evaluator_error: str = "",
    ) -> ProgramBenchTaskResult:
        return cls(
            task_id=task_id,
            status=_STATUS_EVALUATED,
            tests_counted=tests_counted,
            tests_passed=tests_passed,
            evaluator_error=evaluator_error,
        )

    @classmethod
    def unevaluated(cls, task_id: str, reason: str) -> ProgramBenchTaskResult:
        return cls(task_id=task_id, status=_STATUS_UNEVALUATED, reason=reason)

    @property
    def is_evaluated(self) -> bool:
        return self.status == _STATUS_EVALUATED

    @property
    def pass_rate(self) -> float | None:
        """Passed over counted tests; ``None`` for an unevaluated task."""

        if self.tests_counted is None or self.tests_passed is None:
            return None
        return self.tests_passed / self.tests_counted

    @property
    def resolved(self) -> bool:
        """Every counted test passed. Decided on the integers."""

        return self.is_evaluated and self.tests_passed == self.tests_counted

    @property
    def near(self) -> bool:
        """At least 95 percent of the counted tests passed (resolved tasks
        included). Decided on the integers."""

        if self.tests_counted is None or self.tests_passed is None:
            return False
        return self.tests_passed * 20 >= self.tests_counted * 19

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": TASK_RESULT_SCHEMA,
            "task_id": self.task_id,
            "status": self.status,
            "tests_counted": self.tests_counted,
            "tests_passed": self.tests_passed,
            "evaluator_error": self.evaluator_error,
            "reason": self.reason,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> ProgramBenchTaskResult:
        if type(payload) is not dict or set(payload) != _RECORD_FIELDS:
            raise ProgramBenchResultError("task result must have exactly its fields")
        if payload["schema"] != TASK_RESULT_SCHEMA:
            raise ProgramBenchResultError("task result schema is unsupported")
        return cls(
            task_id=payload["task_id"],
            status=payload["status"],
            tests_counted=payload["tests_counted"],
            tests_passed=payload["tests_passed"],
            evaluator_error=payload["evaluator_error"],
            reason=payload["reason"],
        )


@dataclass(frozen=True)
class ProgramBenchSuiteResult:
    """The selected tasks' results reduced to the benchmark's figures."""

    tasks_selected: int
    tasks_evaluated: int
    tasks_unevaluated: int  # recorded as unevaluated, or no record at all
    tasks_resolved: int
    tasks_near: int  # includes the resolved tasks
    # Shares of the selected tasks: an unevaluated task is not resolved.
    resolved_share: float
    near_share: float
    # What the benchmark's registry would show for this run: the same counts
    # over all of the benchmark's tasks.
    resolved_share_of_benchmark: float
    mean_pass_rate_evaluated: float | None
    mean_pass_rate_selected: float  # unevaluated tasks at zero
    tasks: tuple[ProgramBenchTaskResult, ...]

    @property
    def complete(self) -> bool:
        """Whether every selected task was evaluated."""

        return self.tasks_evaluated == self.tasks_selected

    @property
    def covers_benchmark(self) -> bool:
        """Whether the selection is the size of the whole benchmark."""

        return self.tasks_selected == BENCHMARK_TASKS


def score_suite(
    task_ids: Iterable[str],
    results: Iterable[ProgramBenchTaskResult],
) -> ProgramBenchSuiteResult:
    """Reduce the recorded results of a selection of tasks.

    ``task_ids`` is the selection the run was asked to cover. A selected task
    with no record is unevaluated (reason ``not_recorded``) and stays in every
    denominator. A result for a task outside the selection, or two results
    for one task, is an error.
    """

    selected = list(task_ids)
    if not selected:
        raise ProgramBenchResultError("a suite result needs at least one task")
    if len(set(selected)) != len(selected):
        raise ProgramBenchResultError("the task selection repeats a task id")
    if len(selected) > BENCHMARK_TASKS:
        raise ProgramBenchResultError(
            f"the task selection is larger than the benchmark ({BENCHMARK_TASKS} tasks)"
        )
    by_task: dict[str, ProgramBenchTaskResult] = {}
    wanted = set(selected)
    for result in results:
        if result.task_id not in wanted:
            raise ProgramBenchResultError(
                f"result of task {result.task_id!r} is outside the selection"
            )
        if result.task_id in by_task:
            raise ProgramBenchResultError(
                f"task {result.task_id!r} has two results"
            )
        by_task[result.task_id] = result
    ordered = tuple(
        by_task.get(task_id)
        or ProgramBenchTaskResult.unevaluated(task_id, "not_recorded")
        for task_id in selected
    )
    rates = [
        result.pass_rate
        for result in ordered
        if result.pass_rate is not None
    ]
    resolved = sum(1 for result in ordered if result.resolved)
    near = sum(1 for result in ordered if result.near)
    return ProgramBenchSuiteResult(
        tasks_selected=len(ordered),
        tasks_evaluated=len(rates),
        tasks_unevaluated=len(ordered) - len(rates),
        tasks_resolved=resolved,
        tasks_near=near,
        resolved_share=resolved / len(ordered),
        near_share=near / len(ordered),
        resolved_share_of_benchmark=resolved / BENCHMARK_TASKS,
        mean_pass_rate_evaluated=(math.fsum(rates) / len(rates)) if rates else None,
        mean_pass_rate_selected=math.fsum(rates) / len(ordered),
        tasks=ordered,
    )


__all__ = [
    "BENCHMARK_TASKS",
    "TASK_RESULT_SCHEMA",
    "ProgramBenchResultError",
    "ProgramBenchSuiteResult",
    "ProgramBenchTaskResult",
    "score_suite",
]
