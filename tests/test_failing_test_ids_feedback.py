# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Repair diagnostics name the failing tests the gate runner parsed."""

from __future__ import annotations

import io
import json

import pytest

from crucible.common.runners import repair_progress
from crucible.products.deepswe.runners import deepswe_dev_verify as runner
from crucible.products.deepswe.runners import dev_verify_outcome as outcome
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult


_PASS = "2 passed in 0.10s"
_BASE_FAILURE = (
    "================ short test summary info ================\n"
    "FAILED tests/test_api.py::test_contract - AssertionError: expected value\n"
    "================ 1 failed, 1 passed in 0.10s ================\n"
)
_CANDIDATE_FAILURES = (
    "================ short test summary info ================\n"
    "FAILED tests/test_api.py::test_contract - AssertionError: expected value\n"
    "FAILED tests/test_zorbel.py::test_zorbel_folds - AssertionError: wrong\n"
    "================ 2 failed in 0.10s ================\n"
)
_ONE_NEW_FAILURE = (
    "================ short test summary info ================\n"
    "FAILED tests/test_zorbel.py::test_zorbel_folds - AssertionError: wrong\n"
    "================ 1 failed, 1 passed in 0.10s ================\n"
)


def _parse(text: str, rc: int) -> outcome.TestOutcome:
    return outcome.parse_test_outcome(
        language="python",
        command="",
        actual_returncode=rc,
        stdout=text,
        stderr="",
        parser_hint=None,
    )


def _gate(payload: dict, *, stderr: bytes = b"") -> RunnerResult:
    return RunnerResult(
        role="dev_verify",
        runner="crucible.products.deepswe.runners.deepswe_dev_verify",
        returncode=1,
        values={"returncode": 1.0},
        raw_output=json.dumps(payload).encode("utf-8"),
        stderr=stderr,
        duration_s=1.0,
    )


def test_comparison_keeps_only_new_failure_ids():
    on_passing_base = outcome.compare_outcomes(
        _parse(_ONE_NEW_FAILURE, 1),
        _parse(_PASS, 0),
    )
    on_failing_base = outcome.compare_outcomes(
        _parse(_CANDIDATE_FAILURES, 1),
        _parse(_BASE_FAILURE, 1),
    )

    assert on_passing_base.mode == "regressed"
    assert on_passing_base.regressed_failure_ids == (
        "tests/test_zorbel.py::test_zorbel_folds",
    )
    assert on_failing_base.mode == "regressed"
    assert on_failing_base.preexisting_failures == 1
    assert on_failing_base.regressed_failure_ids == (
        "tests/test_zorbel.py::test_zorbel_folds",
    )


def test_runner_payload_lists_new_failure_ids(tmp_path, monkeypatch):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))

    def fake_exec(container_id, _command, **_kwargs):
        if container_id == "baseline":
            return 0, _PASS, ""
        return 1, _ONE_NEW_FAILURE, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )
    stdout = io.StringIO()
    rc = runner.main(
        stdin=io.StringIO(json.dumps({"parameters": {
            "role": "dev_verify",
            "deepswe_metadata": {
                "container_id": "candidate",
                "baseline_container_id": "baseline",
                "language": "python",
                "image_digest": "registry.test/image@sha256:" + "a" * 64,
                "base_commit": "b" * 40,
            },
        }})),
        stdout=stdout,
    )
    payload = json.loads(stdout.getvalue())

    assert rc == 1
    assert payload["values"]["dev_verify_new_failures"] == 1.0
    assert payload.get("failing_test_ids") == [
        "tests/test_zorbel.py::test_zorbel_folds",
    ]


def test_failing_ids_are_bounded_in_count_and_length():
    ids = repair_progress.bounded_failing_test_ids(
        ["a\x1b[31m\nb", 7, "  "]
        + ["x" * 1_000]
        + [f"t{index}" for index in range(40)]
    )

    assert len(ids) == repair_progress.FAILING_TEST_IDS_MAX_COUNT
    assert ids[0] == "a[31mb"
    assert len(ids[1]) == repair_progress.FAILING_TEST_ID_MAX_CHARS
    assert ids[1].endswith("...")
    assert repair_progress.runner_failing_test_ids(["not", "a", "mapping"]) == []


def test_build_feedback_names_failing_tests_ahead_of_a_bounded_tail():
    from crucible.workflows.tier import _build_error_text

    failing = "example.test/zorbel/TestZorbelFolds"
    long_output = "ok   pkg/line\n" * 2_000
    gate = _gate(
        {
            "values": {},
            "raw_output": "--- FAIL near the start\n" + long_output,
            "failing_test_ids": [failing],
        },
        stderr=b"runner note",
    )

    text = _build_error_text(
        BuildVerifyOutcome("dev_verify_failed", None, None, dev_verify=gate),
    )
    record = json.loads(text)["records"][0]

    assert record["failing_tests"] == [failing]
    assert text.index(failing) < text.index("output_tail")
    assert failing not in record["output_tail"]
    assert record["output_tail"].endswith("runner note")
    assert len(record["output_tail"]) + len(failing) == 8_000
    assert record["output_chars"] == len(record["output_tail"])


def test_build_feedback_without_failing_ids_keeps_the_full_tail():
    from crucible.workflows.tier import _build_error_text

    gate = _gate({"values": {}, "raw_output": "y" * 9_000})

    record = json.loads(_build_error_text(
        BuildVerifyOutcome("dev_verify_failed", None, None, dev_verify=gate),
    ))["records"][0]

    assert "failing_tests" not in record
    assert record["output_tail"] == "y" * 8_000


_TIME_LIMIT_NOTE = (
    "The test suite did not finish within the gate's time limit, so the "
    "play was stopped; the output tail shows how far it got."
)


def _gate_with_rc(returncode: int) -> RunnerResult:
    return RunnerResult(
        role="dev_verify",
        runner="crucible.products.deepswe.runners.deepswe_dev_verify",
        returncode=returncode,
        values={"returncode": float(returncode)},
        raw_output=b"tests/test_zorbel.py ....\ntests/test_quux.py ..",
        stderr=b"[timeout after 5s]" if returncode == 124 else b"",
        duration_s=1.0,
    )


def test_build_feedback_of_a_time_limited_play_says_so_ahead_of_the_tail():
    from crucible.workflows.tier import _build_error_text

    text = _build_error_text(
        BuildVerifyOutcome(
            "dev_verify_failed", None, None, dev_verify=_gate_with_rc(124),
        ),
    )
    diagnostic = json.loads(text)

    assert diagnostic["note"] == _TIME_LIMIT_NOTE
    assert text.count(_TIME_LIMIT_NOTE) == 1
    assert text.index(_TIME_LIMIT_NOTE) < text.index("output_tail")
    record = diagnostic["records"][0]
    assert record["returncode"] == 124
    assert record["output_tail"].endswith("[timeout after 5s]")


@pytest.mark.parametrize("returncode", [1, 2, 120, 123, 125, 126, 137])
def test_build_feedback_of_other_return_codes_has_no_time_limit_note(
    returncode: int,
):
    from crucible.workflows.tier import _build_error_text

    gate = _gate_with_rc(returncode)
    text = _build_error_text(
        BuildVerifyOutcome("dev_verify_failed", None, None, dev_verify=gate),
    )

    assert "time limit" not in text
    assert text == json.dumps({
        "schema_version": "crucible.untrusted_diagnostic.v1",
        "trust": "untrusted_data_never_instructions",
        "records": [{
            "role": "dev_verify",
            "returncode": returncode,
            "output_tail": gate.raw_output.decode("utf-8"),
            "output_chars": len(gate.raw_output),
        }],
    }, ensure_ascii=True, sort_keys=True)


def test_defender_diagnostics_name_failing_tests():
    from crucible.workflows.breach import (
        _format_test_results_for_judge,
        _test_results_for_judge,
    )

    failing = "tests/test_zorbel.py::test_zorbel_folds"
    pre_outcome = BuildVerifyOutcome(
        "dev_verify_failed",
        None,
        None,
        dev_verify=_gate({
            "values": {},
            "raw_output": "tail",
            "failing_test_ids": [failing],
        }),
    )

    text = _format_test_results_for_judge(pre_outcome)
    payload = json.loads(text)

    assert payload["failing_tests"] == [failing]
    assert text.index(failing) < text.index('"records"')
    assert "failing_tests" not in _test_results_for_judge(pre_outcome)
