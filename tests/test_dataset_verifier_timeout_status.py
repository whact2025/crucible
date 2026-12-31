# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A hidden verifier command that ran to its time limit is typed ``timeout``.

The verifier runner reports a command stopped at its time limit with the
return code 124. Such a result is typed ``timeout`` whatever state its reward
artifact was left in; the reward fields still record that state. Every other
return code keeps its old typing: the reward state first, then the code. The
task status is ``verification_failed`` for the old word and the new one, so
no result becomes a grade and no grade changes.

Hermetic: hand-built verdicts, reward artifacts written under ``tmp_path``,
and the stubbed cascade of ``tests/test_workflows_deepswe.py``.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from crucible.products.deepswe.secure_artifacts import RewardTestInventory
from crucible.workflows import deepswe as wf
from tests.test_workflows_deepswe import (
    _ALL_PASSING_COUNTS,
    _BOUND_INVENTORY,
    _FIXTURE_WHITELIST,
    _exit_verdict,
    _run_cascade_with_reward_artifact,
    _v11_reward,
    _write_reward,
)


_INVALID_REWARD_FIELDS = {
    "raw_reward": "",
    "reward": None,
    "resolved": None,
    "reward_counts": None,
    "reward_valid": False,
    "reward_pending": False,
    "reward_absent_before_invocation": True,
}


def _verdict(
    reward_state: str,
    *,
    command_returncode: object,
    verify_returncode: object,
    rc: int = 1,
) -> dict:
    """A verdict as the post-stop reward check leaves it, before typing."""

    verdict = {
        "rc": rc,
        "command_returncode": command_returncode,
        "verify_returncode": verify_returncode,
        "reward_state": reward_state,
    }
    if reward_state == "valid":
        verdict.update({
            "raw_reward": "1",
            "reward": 1.0,
            "resolved": 1.0,
            "reward_counts": dict(_ALL_PASSING_COUNTS),
            "reward_valid": True,
            "reward_error": None,
            "reward_pending": False,
            "reward_absent_before_invocation": True,
        })
    else:
        verdict.update(_INVALID_REWARD_FIELDS)
        verdict["reward_error"] = reward_state
    return verdict


def _typed(verdict: dict) -> tuple[str, str]:
    """Type ``verdict``; assert the call leaves the record as it was."""

    before = copy.deepcopy(verdict)
    word = wf._dataset_verifier_status(verdict).value
    task_status = wf._dataset_verdict_status(verdict)
    assert verdict == before
    return word, task_status


# The return code as either key can carry it: the runner's own key, the same
# code under both keys as a float, and the older key alone.
_TIME_LIMIT_CODES = (
    pytest.param(124, 124, id="int"),
    pytest.param(124.0, 124.0, id="float"),
    pytest.param(None, 124.0, id="verify_returncode_only"),
    pytest.param(None, 124, id="verify_returncode_only_int"),
)


@pytest.mark.parametrize(
    ("command_returncode", "verify_returncode"), _TIME_LIMIT_CODES,
)
@pytest.mark.parametrize(
    "reward_state", ("invalid", "unreadable", "missing", "mismatch"),
)
def test_time_limit_code_is_a_timeout_whatever_the_reward_state(
    reward_state: str,
    command_returncode: object,
    verify_returncode: object,
):
    verdict = _verdict(
        reward_state,
        command_returncode=command_returncode,
        verify_returncode=verify_returncode,
        rc=124,
    )

    word, task_status = _typed(verdict)

    assert word == "timeout"
    assert task_status == "verification_failed"
    # The reward's own state stays beside the new word.
    assert verdict["reward_state"] == reward_state
    assert verdict["reward_valid"] is False
    assert verdict["reward"] is None
    assert verdict["reward_counts"] is None


@pytest.mark.parametrize(
    ("command_returncode", "verify_returncode"), _TIME_LIMIT_CODES,
)
def test_time_limit_code_with_a_valid_reward_stays_a_timeout(
    command_returncode: object,
    verify_returncode: object,
):
    """No-change guard: this input was a time-out before the rule too."""

    verdict = _verdict(
        "valid",
        command_returncode=command_returncode,
        verify_returncode=verify_returncode,
        rc=124,
    )

    word, task_status = _typed(verdict)

    assert word == "timeout"
    assert task_status == "verification_failed"
    assert verdict["reward_valid"] is True
    assert verdict["reward"] == 1.0
    assert verdict["reward_counts"] == _ALL_PASSING_COUNTS


@pytest.mark.parametrize(
    ("reward_state", "codes", "rc", "word"),
    (
        # A non-zero exit other than the time limit keeps its reward word.
        pytest.param("missing", (1, 1.0), 1, "reward_missing", id="exit_1_missing"),
        pytest.param("invalid", (1.0, 1.0), 1, "reward_invalid", id="exit_1_invalid"),
        pytest.param(
            "unreadable", (137.0, 137.0), 137, "reward_invalid",
            id="exit_137_unreadable",
        ),
        pytest.param(
            "mismatch", (2.0, 2.0), 2, "reward_mismatch", id="exit_2_mismatch",
        ),
        pytest.param(
            "missing", (125.0, 125.0), 125, "reward_missing", id="exit_125_missing",
        ),
        pytest.param(
            "invalid", (-124.0, -124.0), 1, "reward_invalid",
            id="exit_minus_124_invalid",
        ),
        pytest.param("mismatch", (0.0, 0.0), 0, "reward_mismatch", id="exit_0_mismatch"),
        # A return code that is absent or not a number reaches the reward
        # branches exactly as before.
        pytest.param("invalid", (None, None), 1, "reward_invalid", id="no_code_invalid"),
        pytest.param(
            "invalid", ("not a number", None), 1, "reward_invalid",
            id="non_numeric_code_invalid",
        ),
        pytest.param(
            "missing", (None, "not a number"), 1, "reward_missing",
            id="non_numeric_verify_code_missing",
        ),
        pytest.param(
            "invalid", (["124"], None), 1, "reward_invalid",
            id="non_numeric_list_invalid",
        ),
        pytest.param(
            "missing", (10**400, None), 1, "reward_missing",
            id="code_too_large_for_a_float_missing",
        ),
        pytest.param("valid", (None, None), 0, "command_failed", id="no_code_valid"),
        # A fractional code next to the time limit is not the time limit.
        pytest.param(
            "invalid", (124.5, 124.5), 124, "reward_invalid",
            id="fractional_124_5_invalid",
        ),
        pytest.param(
            "missing", (123.5, 123.5), 123, "reward_missing",
            id="fractional_123_5_missing",
        ),
    ),
)
def test_other_return_codes_keep_their_reward_word(
    reward_state: str,
    codes: tuple[object, object],
    rc: int,
    word: str,
):
    verdict = _verdict(
        reward_state,
        command_returncode=codes[0],
        verify_returncode=codes[1],
        rc=rc,
    )

    typed_word, task_status = _typed(verdict)

    assert typed_word == word
    assert task_status == "verification_failed"
    assert verdict["reward_state"] == reward_state


def test_fractional_code_next_to_the_time_limit_is_not_rounded_to_it():
    verdict = _verdict(
        "invalid",
        command_returncode=124.5,
        verify_returncode=124.5,
        rc=124,
    )

    assert _typed(verdict) == ("reward_invalid", "verification_failed")


def test_fractional_code_next_to_the_time_limit_with_a_valid_reward_is_unchanged():
    """No-change guard: a valid reward beside 124.5 keeps the word it had.

    The later return-code reading truncates the fractional code before it
    meets the time-limit test, as it did before; this rule does not touch it.
    """

    verdict = _verdict(
        "valid",
        command_returncode=124.5,
        verify_returncode=124.5,
        rc=124,
    )

    assert _typed(verdict) == ("timeout", "verification_failed")


@pytest.mark.parametrize(
    ("reward", "resolved", "word", "task_status"),
    (
        (1.0, 1.0, "resolved", "resolved"),
        (0.0, 0.0, "unresolved", "unresolved"),
    ),
)
def test_exit_0_with_a_valid_reward_is_still_a_grade(
    reward: float,
    resolved: float,
    word: str,
    task_status: str,
):
    verdict = _verdict(
        "valid", command_returncode=0.0, verify_returncode=0.0, rc=0,
    )
    verdict["reward"] = reward
    verdict["resolved"] = resolved

    assert _typed(verdict) == (word, task_status)


@pytest.mark.parametrize(
    ("code", "word", "task_status"),
    (
        (1.0, "resolved_nonzero_exit", "resolved"),
        (2.0, "command_failed", "verification_failed"),
        (125.0, "command_failed", "verification_failed"),
        (137.0, "command_failed", "verification_failed"),
    ),
)
def test_other_nonzero_exit_with_a_valid_reward_keeps_its_exit_grade(
    code: float,
    word: str,
    task_status: str,
):
    verdict = _verdict(
        "valid", command_returncode=code, verify_returncode=code, rc=int(code),
    )

    assert wf._nonzero_exit_grade(verdict, int(code)).value == word
    assert _typed(verdict) == (word, task_status)


# ---------- through the post-stop reward check ----------


def _plant_reward(
    tmp_path: Path, reward_state: str,
) -> RewardTestInventory | None:
    """Leave a reward artifact in ``reward_state``; return its inventory."""

    if reward_state == "invalid":
        _write_reward(
            tmp_path,
            "reward.json",
            '{"reward":1,"f2p_passed":44,"f2p_total":44}',
        )
        return _BOUND_INVENTORY
    if reward_state == "unreadable":
        forged = tmp_path / "forged-reward"
        forged.write_text("1\n", encoding="utf-8")
        reward = tmp_path / "verifier" / "reward.txt"
        reward.parent.mkdir()
        reward.symlink_to(forged)
        return None
    if reward_state == "mismatch":
        _write_reward(tmp_path, "reward.txt", "1\n")
        return _BOUND_INVENTORY
    assert reward_state == "missing"
    return _BOUND_INVENTORY


_REWARD_FIELDS = (
    "raw_reward",
    "reward_pending",
    "reward",
    "resolved",
    "reward_counts",
    "reward_error",
    "reward_state",
    "reward_valid",
    "reward_absent_before_invocation",
)


@pytest.mark.parametrize(
    "use_command_returncode", (True, False), ids=("command_code", "verify_code"),
)
@pytest.mark.parametrize(
    "reward_state", ("invalid", "unreadable", "missing", "mismatch"),
)
def test_stopped_check_at_its_time_limit_is_a_timeout_beside_its_reward_state(
    tmp_path: Path,
    reward_state: str,
    use_command_returncode: bool,
):
    timed_out_dir = tmp_path / "timed-out"
    exit_1_dir = tmp_path / "exit-1"
    timed_out_dir.mkdir()
    exit_1_dir.mkdir()
    inventory = _plant_reward(timed_out_dir, reward_state)
    _plant_reward(exit_1_dir, reward_state)
    timed_out = _exit_verdict(124.0)
    if not use_command_returncode:
        timed_out["command_returncode"] = None

    validated = wf._validate_stopped_verifier_reward(
        timed_out,
        instance_log_dir=timed_out_dir,
        test_inventory=inventory,
        reward_absent_before_invocation=True,
    )
    # The same artifact after an ordinary failing exit: its reward fields are
    # what the check writes for this state, and its word is the reward word.
    exit_1 = wf._validate_stopped_verifier_reward(
        _exit_verdict(1.0),
        instance_log_dir=exit_1_dir,
        test_inventory=inventory,
        reward_absent_before_invocation=True,
    )

    assert validated["verifier_status"] == "timeout"
    assert wf._dataset_verdict_status(validated) == "verification_failed"
    assert validated["reward_state"] == reward_state
    assert validated["reward_valid"] is False
    assert validated["reward"] is None
    assert validated["resolved"] is None
    assert validated["reward_counts"] is None
    assert validated["raw_reward"] == ""
    assert validated["reward_error"]
    assert {name: validated[name] for name in _REWARD_FIELDS} == {
        name: exit_1[name] for name in _REWARD_FIELDS
    }
    assert exit_1["verifier_status"] in {
        "reward_invalid",
        "reward_missing",
        "reward_mismatch",
    }
    assert wf._dataset_verdict_status(exit_1) == "verification_failed"
    # The return code stays in the record beside the word.
    assert validated["verify_returncode"] == 124.0
    assert validated["rc"] == 124


def test_stopped_check_at_its_time_limit_with_invalid_reward_keeps_its_error(
    tmp_path: Path,
):
    _write_reward(
        tmp_path,
        "reward.json",
        '{"reward":1,"f2p_passed":44,"f2p_total":44}',
    )

    validated = wf._validate_stopped_verifier_reward(
        _exit_verdict(124.0),
        instance_log_dir=tmp_path,
        test_inventory=_BOUND_INVENTORY,
        reward_absent_before_invocation=True,
    )

    assert validated["verifier_status"] == "timeout"
    assert validated["reward_state"] == "invalid"
    assert validated["reward_error"] == (
        "reward.json fields are not the exact v1.1 contract"
    )
    assert validated["command_returncode"] == 124.0
    assert wf._dataset_verdict_status(validated) == "verification_failed"


# ---------- through the task summary ----------


@pytest.mark.parametrize(
    ("artifact", "payload", "reward_state"),
    (
        ("reward.json", '{"reward":1,"f2p_passed":2,"f2p_total":2}', "invalid"),
        ("reward.json", None, "missing"),
        ("reward.txt", "1\n", "mismatch"),
    ),
    ids=("invalid", "missing", "mismatch"),
)
def test_task_summary_of_a_check_at_its_time_limit_is_a_timeout(
    tmp_path: Path,
    monkeypatch,
    artifact: str,
    payload: str | None,
    reward_state: str,
):
    summary, corpus = _run_cascade_with_reward_artifact(
        tmp_path,
        monkeypatch,
        whitelist=_FIXTURE_WHITELIST,
        artifact=artifact,
        payload=payload,
        exit_code=124,
    )

    assert summary["status"] == "verification_failed"
    assert summary["verifier_status"] == "timeout"
    assert summary["failure_phase"] == "hidden_verifier"
    assert summary["failure_kind"] == "timeout"
    assert summary["reward_state"] == reward_state
    assert summary["reward_valid"] is False
    assert summary["reward"] is None
    assert summary["resolved"] is None
    assert summary["reward_counts"] is None
    assert summary["reward_error"]
    assert summary["command_returncode"] == 124.0
    assert summary["verify_returncode"] == 124.0
    record = wf._validate_lifecycle_record(
        wf._lifecycle_record(summary),
        line_number=1,
    )
    assert record["status"] == "verification_failed"
    assert record["verifier_status"] == "timeout"
    measurement = corpus.get_measurement(
        summary["hidden_verifier_measurement_ref"]
    )
    raw = json.loads(corpus.get_artifact(measurement.raw_output_ref))
    assert raw["status"] == "verification_failed"
    assert raw["verifier"]["verifier_status"] == "timeout"
    assert raw["verifier"]["reward_state"] == reward_state


def test_task_summary_of_a_check_at_its_time_limit_with_a_valid_reward_is_unchanged(
    tmp_path: Path,
    monkeypatch,
):
    """No-change guard: this summary was a time-out before the rule too."""

    summary, _corpus = _run_cascade_with_reward_artifact(
        tmp_path,
        monkeypatch,
        whitelist=_FIXTURE_WHITELIST,
        artifact="reward.json",
        payload=json.dumps(
            _v11_reward(f2p_passed=2, f2p_total=2, p2p_passed=3, p2p_total=3)
        ),
        exit_code=124,
    )

    assert summary["status"] == "verification_failed"
    assert summary["verifier_status"] == "timeout"
    assert summary["failure_kind"] == "timeout"
    assert summary["reward_state"] == "valid"
    assert summary["reward_valid"] is True
