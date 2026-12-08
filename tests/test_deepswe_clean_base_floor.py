# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The floor a declared file's invalid clean-base plays give.

When the clean base's plays of a declared existing test file are invalid,
the candidate's valid play is judged alone against the counts those plays
parsed: at least the highest test count, no skipped or non-passing count
above the lowest of theirs, the same parser kind, and no failure forgiven.
A file whose plays parsed no count has no floor.  Pure: no container.
"""

from __future__ import annotations

import pytest

from crucible.products.deepswe.runners import dev_verify_outcome as outcome

_COMMAND = "cd /app && pytest tests/test_declared.py"
_FAILURE = (
    "================ short test summary info ================\n"
    "FAILED tests/test_declared.py::test_contract - AssertionError: expected\n"
    "================ 1 failed, 2 passed in 0.10s ================\n"
)


def _pytest(stdout: str, rc: int) -> outcome.TestOutcome:
    return outcome.parse_test_outcome(
        language="python", command=_COMMAND, actual_returncode=rc,
        stdout=stdout, stderr="", parser_hint="pytest",
    )


def _floor(*plays: outcome.TestOutcome):
    return outcome.clean_base_floor(plays)


# A made-up ava-tap play holding only a to-do: the runner leaves it out of
# its test total and counts it in its fail figure.
_AVA_TODO_ONLY = (
    "TAP version 13\n"
    "not ok 1 - zz t # TODO\n"
    "\n1..1\n# tests 0\n# pass 0\n# fail 1\n"
)


def _tap(stdout: str, rc: int, parser_hint: str) -> outcome.TestOutcome:
    return outcome.parse_test_outcome(
        language="javascript", command="cd /app && npx ava --tap",
        actual_returncode=rc, stdout=stdout, stderr="",
        parser_hint=parser_hint,
    )


def test_counted_ava_tap_todo_plays_give_a_floor():
    plays = [_tap(_AVA_TODO_ONLY, 125, "ava-tap") for _ in range(2)]
    assert not any(play.structurally_valid for play in plays)

    floor = _floor(*plays)

    assert floor is not None
    assert floor.parser_kind == "ava-tap"
    assert floor.tests_run == 1
    assert dict(floor.non_passing)["tests_expected_failed"] == 1
    # The same plays read under the node-tap kind keep today's refusal,
    # which parses no count and so gives no floor.
    assert _floor(*(_tap(_AVA_TODO_ONLY, 125, "node-tap") for _ in range(2))) is None


def test_the_floor_takes_the_highest_count_and_the_lowest_non_passing():
    first = _pytest("33 passed, 2 skipped, 1 deselected in 1.0s", 125)
    second = _pytest("32 passed, 1 skipped, 3 deselected in 1.0s", 125)
    assert not first.structurally_valid and not second.structurally_valid

    floor = _floor(first, second)

    assert floor is not None
    assert floor.parser_kind == "pytest"
    assert floor.tests_run == 35
    assert floor.plays_parsed == 2
    assert dict(floor.non_passing) == {
        "tests_skipped": 1,
        "tests_expected_failed": 0,
        "tests_unexpected_successes": 0,
        "tests_deselected": 1,
        "tests_rerun": 0,
    }
    assert tuple(key for key, _count in floor.non_passing) == (
        outcome.NON_PASSING_SUMMARY_KEYS
    )


def test_plays_without_a_parsed_count_give_no_floor():
    killed = _pytest("", 125)
    assert killed.tests_run is None

    assert _floor(killed, killed) is None
    assert _floor() is None
    # A parsed play still gives the floor beside an unparsed one.
    parsed = _pytest("4 passed in 1.0s", 125)
    floor = _floor(killed, parsed)
    assert floor is not None and floor.tests_run == 4 and floor.plays_parsed == 1


def test_the_non_passing_keys_are_the_comparisons_own():
    base = _pytest("2 passed in 1.0s", 0)
    candidate = _pytest("2 passed, 1 rerun in 1.0s", 0)
    assert outcome.compare_outcomes(candidate, base).mode == "regressed"
    assert outcome.NON_PASSING_SUMMARY_KEYS == (
        "tests_skipped",
        "tests_expected_failed",
        "tests_unexpected_successes",
        "tests_deselected",
        "tests_rerun",
    )


def _base_floor():
    """Two invalid plays that each parsed two passing tests."""

    return outcome.CleanBaseFloor(
        parser_kind="pytest",
        tests_run=2,
        non_passing=tuple(
            (key, 0) for key in outcome.NON_PASSING_SUMMARY_KEYS
        ),
        plays_parsed=2,
    )


def test_a_passing_candidate_that_meets_the_floor_matches():
    comparison = outcome.compare_to_clean_base_floor(
        _pytest("3 passed in 1.0s", 0), _base_floor(), cache_key="k",
    )

    assert comparison.mode == "clean_base_floor_match"
    assert comparison.effective_returncode == 0
    assert comparison.cache_key == "k"
    assert comparison.cache_hit is False
    assert comparison.baseline_returncode is None
    assert comparison.preexisting_failures == 0


@pytest.mark.parametrize(
    ("stdout", "rc", "mode", "returncode", "reason"),
    [
        ("1 passed in 1.0s", 0, "incomparable", 1, "did not execute every test"),
        ("2 passed, 1 skipped in 1.0s", 0, "regressed", 1,
         "increased skipped or non-passing"),
        ("2 passed, 1 xfailed in 1.0s", 0, "regressed", 1,
         "increased skipped or non-passing"),
        ("2 passed, 1 xpassed in 1.0s", 0, "regressed", 1,
         "increased skipped or non-passing"),
        ("2 passed, 1 deselected in 1.0s", 0, "regressed", 1,
         "increased skipped or non-passing"),
        ("2 passed, 1 rerun in 1.0s", 0, "regressed", 1,
         "increased skipped or non-passing"),
        (_FAILURE, 1, "regressed", 1, "no failure is forgiven"),
    ],
    ids=["count", "skipped", "xfailed", "xpassed", "deselected", "rerun",
         "failure"],
)
def test_the_floor_refuses_a_candidate_below_it(
    stdout, rc, mode, returncode, reason,
):
    candidate = _pytest(stdout, rc)
    assert candidate.structurally_valid

    comparison = outcome.compare_to_clean_base_floor(candidate, _base_floor())

    assert comparison.mode == mode
    assert comparison.effective_returncode == returncode
    assert reason in comparison.reason


def test_a_candidate_failure_is_never_forgiven_even_when_the_base_had_it():
    failure = _FAILURE
    # The base parsed the same failure, but its play was inconsistent with
    # its status, so the failure cannot be compared as a clean-base one.
    base = _pytest(failure, 0)
    assert not base.structurally_valid
    floor = _floor(base)
    assert floor is not None

    comparison = outcome.compare_to_clean_base_floor(_pytest(failure, 1), floor)

    assert comparison.mode == "regressed"
    assert comparison.new_failures == 1
    assert comparison.regressed_failure_ids == (
        "tests/test_declared.py::test_contract",
    )


def test_checks_run_in_order_kind_count_skips_failures():
    # Every check fails at once: the parser kind is reported first.
    other_kind = outcome.CleanBaseFloor(
        parser_kind="mocha",
        tests_run=9,
        non_passing=_base_floor().non_passing,
        plays_parsed=1,
    )
    candidate = _pytest(
        _FAILURE.replace("1 failed, 2 passed", "1 failed, 1 skipped"), 1,
    )
    kind = outcome.compare_to_clean_base_floor(candidate, other_kind)
    assert kind.mode == "incomparable"
    assert "parser kinds differ" in kind.reason

    count = outcome.compare_to_clean_base_floor(
        candidate, outcome.CleanBaseFloor(
            parser_kind="pytest", tests_run=9,
            non_passing=_base_floor().non_passing, plays_parsed=1,
        ),
    )
    assert count.mode == "incomparable"
    assert "did not execute every test" in count.reason

    skips = outcome.compare_to_clean_base_floor(candidate, _base_floor())
    assert skips.mode == "regressed"
    assert "skipped or non-passing" in skips.reason


def test_an_invalid_candidate_is_incomparable():
    candidate = _pytest("3 passed in 1.0s", 125)

    comparison = outcome.compare_to_clean_base_floor(candidate, _base_floor())

    assert comparison.mode == "incomparable"
    assert comparison.effective_returncode == 2
