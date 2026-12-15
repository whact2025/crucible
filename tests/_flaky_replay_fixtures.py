# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Made-up gate plays and base evidence records for the flaky replay tests."""

from __future__ import annotations

import hashlib
import json

from crucible.common.runners.flaky_replay import (
    FLAKY_BASE_EVIDENCE_OUTPUT_KEY,
    FLAKY_BASE_EVIDENCE_VALUE,
    BaseEvidenceId,
    BaseEvidencePlay,
    BaseEvidenceRecord,
    BaseIdentity,
    IdEvidence,
    record_payload,
)
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult

DEV_RUNNER = "crucible.products.deepswe.runners.deepswe_dev_verify"
FLAKY_ID = "test/widget.test.js::renders the widget twice"
OTHER_ID = "test/gadget.test.js::closes the gadget"
TESTS_RUN = 40.0


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def identity(commit: str = "1" * 40) -> BaseIdentity:
    return BaseIdentity(
        image_digest="sha256:" + "a" * 64,
        base_commit=commit,
        command_sha256=digest("cd /app && npm test"),
        language="javascript",
        parser="",
    )


GREEN_VALUES = {
    "returncode": 0.0,
    "dev_verify_candidate_process_returncode": 0.0,
    "dev_verify_candidate_returncode": 0.0,
    "dev_verify_structurally_valid": 1.0,
    "dev_verify_failure_set_complete": 1.0,
    "dev_verify_baseline_attempted": 1.0,
    "dev_verify_baseline_passed": 1.0,
    "dev_verify_candidate_incomparable": 0.0,
    "dev_verify_baseline_unavailable": 0.0,
    "dev_verify_baseline_cache_hit": 1.0,
    "dev_verify_new_failures": 0.0,
    "dev_verify_worsened_failures": 0.0,
    "dev_verify_preexisting_failures": 0.0,
    "tests_failed": 0.0,
    "tests_errored": 0.0,
    "tests_skipped": 2.0,
    "dev_verify_tests_run": TESTS_RUN,
}


def red_values(new: int = 1, **overrides: float) -> dict[str, float]:
    values = {
        **GREEN_VALUES,
        "returncode": 1.0,
        "dev_verify_candidate_process_returncode": 1.0,
        "dev_verify_candidate_returncode": 1.0,
        "dev_verify_baseline_passed": 0.0,
        "dev_verify_new_failures": float(new),
        "tests_failed": float(new),
    }
    values.update(overrides)
    return values


def runner_result(
    returncode: int,
    values: dict[str, float],
    payload_extra: dict | None = None,
    *,
    raw_output: bytes | None = None,
) -> RunnerResult:
    payload = {"values": values, **(payload_extra or {})}
    return RunnerResult(
        role="dev_verify",
        runner=DEV_RUNNER,
        returncode=returncode,
        values=values,
        raw_output=(
            raw_output if raw_output is not None
            else json.dumps(payload).encode()
        ),
        stderr=b"",
        duration_s=1.5,
        process_settlement_digest="sha256:" + "e" * 64,
    )


def green_outcome(**overrides: float) -> BuildVerifyOutcome:
    values = {**GREEN_VALUES, **overrides}
    return BuildVerifyOutcome(
        "success", build=None, verify=None,
        dev_verify=runner_result(0, values),
    )


def red_outcome(
    ids: tuple[str, ...] = (FLAKY_ID,),
    *,
    classification: str = "dev_verify_failed",
    returncode: int = 1,
    **overrides: float,
) -> BuildVerifyOutcome:
    values = red_values(len(ids), **overrides)
    return BuildVerifyOutcome(
        classification, build=None, verify=None,
        dev_verify=runner_result(
            returncode, values, {"failing_test_ids": list(ids)},
        ),
    )


def _play(
    index: int,
    failing: tuple[str, ...],
    *,
    parser_kind: str = "jest",
    counted: bool = True,
) -> BaseEvidencePlay:
    return BaseEvidencePlay(
        index=index,
        process_returncode=1 if failing else 0,
        counted=counted,
        reason="counted" if counted else "parser_differs",
        parser_kind=parser_kind,
        tests_run=int(TESTS_RUN),
        tests_failed=len(failing),
        output_sha256=digest(f"play {index} {failing}"),
        wall_seconds=50.0,
        failing_ids=failing,
        failing_ids_truncated=False,
    )


def evidence_record(
    ids: tuple[str, ...],
    budgets: tuple[int, ...],
    *,
    found: tuple[str, ...] = (),
    status: str = "complete",
    clean_after: bool = True,
    commit: str = "1" * 40,
    observed: tuple[str, ...] = (),
    parser_kind: str = "jest",
    counted: bool = True,
) -> BaseEvidenceRecord:
    """A record in which every id of ``found`` fails at the call's last play.

    ``observed`` are further ids that play fails (observations only, never
    requested); ``counted=False`` makes every play one that does not count
    (then nothing may be found).
    """

    requested = tuple(
        test_id for test_id, budget in zip(ids, budgets, strict=True) if budget > 0
    )
    played = (
        1 if requested and all(test_id in found for test_id in requested)
        else max(budgets)
    )
    if status == "base_unavailable":
        played = min(1, max(budgets))
    plays = tuple(
        _play(
            index,
            (found + observed) if index == played else (),
            parser_kind=parser_kind,
            counted=counted,
        )
        for index in range(1, played + 1)
    )
    entries = []
    for test_id, budget in zip(ids, budgets, strict=True):
        if budget == 0:
            entries.append(BaseEvidenceId(test_id, 0, 0, "not_requested", None))
        elif status == "base_unavailable":
            entries.append(BaseEvidenceId(
                test_id, budget, played, "base_unavailable", None,
            ))
        elif test_id in found:
            play = plays[played - 1]
            entries.append(BaseEvidenceId(
                test_id, budget, played, "found",
                IdEvidence(
                    play=played,
                    fingerprint=digest(f"fingerprint {test_id}"),
                    output_sha256=play.output_sha256,
                    parser_kind=play.parser_kind,
                    tests_run=int(TESTS_RUN),
                    wall_seconds=play.wall_seconds,
                ),
            ))
        else:
            entries.append(BaseEvidenceId(
                test_id, budget, budget, "not_found", None,
            ))
    return BaseEvidenceRecord(
        status=status,
        clean_after=clean_after,
        base_identity=identity(commit),
        plays=plays,
        ids=tuple(entries),
    )


def evidence_result(
    record: BaseEvidenceRecord,
    *,
    returncode: int | None = None,
    payload: dict | None = None,
) -> RunnerResult:
    found = sum(1 for entry in record.ids if entry.status == "found")
    if returncode is None:
        returncode = (
            2 if record.status == "base_unavailable"
            else 0 if all(
                entry.status in {"found", "not_requested"}
                for entry in record.ids
            )
            else 1
        )
    values = {
        "returncode": float(returncode),
        FLAKY_BASE_EVIDENCE_VALUE: 1.0,
        "dev_verify_flaky_base_evidence_plays": float(len(record.plays)),
        "dev_verify_flaky_base_evidence_found": float(found),
    }
    body = {
        "values": values,
        "wall_seconds": 60.0,
        "raw_output": "base evidence",
        FLAKY_BASE_EVIDENCE_OUTPUT_KEY: (
            payload if payload is not None else record_payload(record)
        ),
    }
    return RunnerResult(
        role="dev_verify",
        runner=DEV_RUNNER,
        returncode=returncode,
        values=values,
        raw_output=json.dumps(body).encode(),
        stderr=b"",
        duration_s=60.0,
        process_settlement_digest="sha256:" + "f" * 64,
    )
