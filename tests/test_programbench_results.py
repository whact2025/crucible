# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.results``.

Pure arithmetic over invented task results. No container, no model, no
evaluator, no test name.
"""

from __future__ import annotations

import json

import pytest

from crucible.products.programbench.results import (
    BENCHMARK_TASKS,
    TASK_RESULT_SCHEMA,
    ProgramBenchResultError,
    ProgramBenchTaskResult,
    score_suite,
)

_A = "org__alpha.abcdef0"
_B = "org__beta.abcdef0"
_C = "org__gamma.abcdef0"


def _evaluated(task_id: str, counted: int, passed: int, error: str = "") -> ProgramBenchTaskResult:
    return ProgramBenchTaskResult.evaluated(
        task_id,
        tests_counted=counted,
        tests_passed=passed,
        evaluator_error=error,
    )


# ---------- one task ----------


def test_resolved_needs_every_counted_test():
    assert _evaluated(_A, 770, 770).resolved is True
    almost = _evaluated(_A, 770, 769)
    assert almost.resolved is False
    assert almost.near is True
    assert almost.pass_rate == pytest.approx(769 / 770)


@pytest.mark.parametrize(
    ("counted", "passed", "near"),
    [
        (100, 95, True),
        (100, 94, False),
        (20, 19, True),
        (19, 18, False),  # 94.7 percent
        (1, 1, True),
        (3, 2, False),
        (1000, 950, True),
        (1000, 949, False),
    ],
)
def test_near_is_ninety_five_percent_on_integers(counted: int, passed: int, near: bool):
    assert _evaluated(_A, counted, passed).near is near


def test_near_boundary_does_not_depend_on_float_rounding():
    """95 percent of a count that is not a multiple of twenty: the decision is
    made on integers, so no rounding of 0.95 can move it."""

    for counted in range(1, 400):
        for passed in range(counted + 1):
            expected = passed * 100 >= counted * 95
            assert _evaluated(_A, counted, passed).near is expected


def test_a_failed_build_is_an_evaluated_zero():
    """The evaluator grades a candidate that does not build: every test is
    counted and none passed. That is a result, not a missing one."""

    result = _evaluated(_A, 500, 0, error="compile_failed")
    assert result.is_evaluated
    assert result.pass_rate == 0.0
    assert result.resolved is False
    assert result.evaluator_error == "compile_failed"


def test_unevaluated_task_has_no_counts():
    result = ProgramBenchTaskResult.unevaluated(_A, "evaluator_wrote_no_result")
    assert not result.is_evaluated
    assert result.pass_rate is None
    assert result.resolved is False
    assert result.near is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"task_id": "Org__alpha.abcdef0", "status": "evaluated", "tests_counted": 1, "tests_passed": 1},
        {"task_id": "alpha", "status": "evaluated", "tests_counted": 1, "tests_passed": 1},
        {"task_id": _A, "status": "resolved", "tests_counted": 1, "tests_passed": 1},
        {"task_id": _A, "status": "evaluated"},
        {"task_id": _A, "status": "evaluated", "tests_counted": 0, "tests_passed": 0},
        {"task_id": _A, "status": "evaluated", "tests_counted": 5, "tests_passed": 6},
        {"task_id": _A, "status": "evaluated", "tests_counted": 5, "tests_passed": -1},
        {"task_id": _A, "status": "evaluated", "tests_counted": True, "tests_passed": 1},
        {"task_id": _A, "status": "evaluated", "tests_counted": 5.0, "tests_passed": 5},
        {"task_id": _A, "status": "evaluated", "tests_counted": 10**9, "tests_passed": 1},
        {"task_id": _A, "status": "evaluated", "tests_counted": 5, "tests_passed": 5, "reason": "note"},
        {"task_id": _A, "status": "evaluated", "tests_counted": 5, "tests_passed": 0, "evaluator_error": "has spaces"},
        {"task_id": _A, "status": "evaluated", "tests_counted": 5, "tests_passed": 0, "evaluator_error": "x" * 65},
        {"task_id": _A, "status": "unevaluated"},
        {"task_id": _A, "status": "unevaluated", "reason": "Evaluator failed!"},
        {"task_id": _A, "status": "unevaluated", "reason": "no_result", "tests_counted": 5, "tests_passed": 0},
        {"task_id": _A, "status": "unevaluated", "reason": "no_result", "evaluator_error": "compile_failed"},
    ],
)
def test_task_result_rejections(kwargs: dict):
    with pytest.raises(ProgramBenchResultError):
        ProgramBenchTaskResult(**kwargs)


def test_payload_round_trip_through_json_holds_counts_only():
    for result in (
        _evaluated(_A, 770, 12, error="XmlParseError"),
        ProgramBenchTaskResult.unevaluated(_B, "evaluator_wrote_no_result"),
    ):
        payload = json.loads(json.dumps(result.to_payload()))
        assert payload["schema"] == TASK_RESULT_SCHEMA
        assert set(payload) == {
            "schema",
            "task_id",
            "status",
            "tests_counted",
            "tests_passed",
            "evaluator_error",
            "reason",
        }
        assert ProgramBenchTaskResult.from_payload(payload) == result


@pytest.mark.parametrize(
    "mutate",
    [
        lambda payload: payload.pop("reason"),
        lambda payload: payload.update(test_names=["hidden"]),
        lambda payload: payload.update(schema="crucible.programbench.task-result.v0"),
        lambda payload: payload.update(tests_passed=10**9),
    ],
)
def test_payload_rejections(mutate):
    payload = _evaluated(_A, 5, 5).to_payload()
    mutate(payload)
    with pytest.raises(ProgramBenchResultError):
        ProgramBenchTaskResult.from_payload(payload)


def test_payload_must_be_an_object():
    with pytest.raises(ProgramBenchResultError):
        ProgramBenchTaskResult.from_payload([])


# ---------- a selection of tasks ----------


def test_benchmark_has_two_hundred_tasks():
    assert BENCHMARK_TASKS == 200


def test_suite_counts_resolved_and_near_over_the_selection():
    suite = score_suite(
        [_A, _B, _C],
        [_evaluated(_A, 10, 10), _evaluated(_B, 100, 96), _evaluated(_C, 4, 1)],
    )
    assert suite.complete
    assert not suite.covers_benchmark
    assert suite.tasks_selected == 3
    assert suite.tasks_evaluated == 3
    assert suite.tasks_unevaluated == 0
    assert suite.tasks_resolved == 1
    assert suite.tasks_near == 2
    assert suite.resolved_share == pytest.approx(1 / 3)
    assert suite.near_share == pytest.approx(2 / 3)
    assert suite.resolved_share_of_benchmark == pytest.approx(1 / 200)
    assert suite.mean_pass_rate_evaluated == pytest.approx((1.0 + 0.96 + 0.25) / 3)
    assert suite.mean_pass_rate_selected == suite.mean_pass_rate_evaluated
    assert [result.task_id for result in suite.tasks] == [_A, _B, _C]


def test_unevaluated_task_is_not_resolved_and_not_a_zero():
    """A task without a result stays in the denominator of the shares, and the
    two mean pass rates say what its absence does."""

    suite = score_suite(
        [_A, _B, _C],
        [_evaluated(_A, 10, 10), ProgramBenchTaskResult.unevaluated(_B, "evaluator_wrote_no_result")],
    )
    assert not suite.complete
    assert suite.tasks_evaluated == 1
    assert suite.tasks_unevaluated == 2
    assert suite.tasks_resolved == 1
    assert suite.resolved_share == pytest.approx(1 / 3)
    assert suite.mean_pass_rate_evaluated == 1.0
    assert suite.mean_pass_rate_selected == pytest.approx(1 / 3)
    by_id = {result.task_id: result for result in suite.tasks}
    assert by_id[_B].reason == "evaluator_wrote_no_result"
    # A selected task with no record at all is made explicit.
    assert by_id[_C].status == "unevaluated"
    assert by_id[_C].reason == "not_recorded"
    assert by_id[_C].tests_passed is None


def test_suite_with_nothing_evaluated_has_no_evaluated_mean():
    suite = score_suite([_A, _B], [])
    assert suite.tasks_evaluated == 0
    assert suite.mean_pass_rate_evaluated is None
    assert suite.mean_pass_rate_selected == 0.0
    assert suite.resolved_share == 0.0


def test_result_order_does_not_change_the_suite():
    results = [_evaluated(_A, 7, 3), _evaluated(_B, 9, 9), _evaluated(_C, 13, 12)]
    assert score_suite([_A, _B, _C], results) == score_suite([_A, _B, _C], results[::-1])


def test_whole_benchmark_selection_is_recognised():
    ids = [f"org__task-{index}.abcdef0" for index in range(BENCHMARK_TASKS)]
    suite = score_suite(ids, [_evaluated(ids[0], 3, 3)])
    assert suite.covers_benchmark
    assert suite.resolved_share == suite.resolved_share_of_benchmark == pytest.approx(1 / 200)


@pytest.mark.parametrize(
    ("task_ids", "results", "message"),
    [
        ([], [], "at least one task"),
        ([_A, _A], [], "repeats a task id"),
        ([_A], [_evaluated(_B, 1, 1)], "outside the selection"),
        ([_A], [_evaluated(_A, 1, 1), _evaluated(_A, 2, 1)], "two results"),
        ([f"org__task-{index}.abcdef0" for index in range(BENCHMARK_TASKS + 1)], [], "larger than the benchmark"),
    ],
)
def test_score_suite_rejections(task_ids, results, message: str):
    with pytest.raises(ProgramBenchResultError, match=message):
        score_suite(task_ids, results)
