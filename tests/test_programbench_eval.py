# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.eval``.

Invented task ids, hashes and counts only. No container, no evaluator, no
model, no test name.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from crucible.products.programbench import eval as pb
from crucible.products.programbench.results import ProgramBenchTaskResult

DEV = "acme__devtask.0000000"
T1 = "acme__alpha.1111111"
T2 = "acme__beta.2222222"
T3 = "acme__gamma.3333333"
DIGEST = "sha256:" + "a" * 64
REVISION = "c" * 40
ARCHIVE = "d" * 64
SHIM = "e" * 64
EVAL_SHA = "f" * 64
T0 = datetime(2026, 3, 1, tzinfo=timezone.utc)


def at(minutes: int) -> datetime:
    return T0 + timedelta(minutes=minutes)


def nonce(char: str) -> str:
    return char * 64


def attempt(task: str = T1, arm: str = "B", key: str = "1", minute: int = 10) -> pb.Attempt:
    return pb.Attempt(
        nonce=nonce(key),
        task_id=task,
        arm=arm,
        archive_sha256=ARCHIVE,
        image_digest=DIGEST,
        programbench_version="1.2.5",
        tests_revision=REVISION,
        shim_sha256=SHIM,
        issued_at=at(minute),
    )


def line_for(a: pb.Attempt, *, n_tests: int = 10, n_passed: int = 7, **overrides: Any) -> dict[str, Any]:
    line: dict[str, Any] = {
        "attempt_nonce": a.nonce,
        "iid": a.task_id,
        "arm": a.arm,
        "archive_sha256": a.archive_sha256,
        "image_digest": a.image_digest,
        "programbench_version": a.programbench_version,
        "hf_revision": a.tests_revision,
        "shim_sha256": a.shim_sha256,
        "status": "evaluated",
        "harness_failure": None,
        "eval_json_present": True,
        "eval_json_sha256": EVAL_SHA,
        "top_error_code": None,
        "n_branch_errors": 0,
        "n_tests": n_tests,
        "n_passed": n_passed,
        "score": f"{n_passed}/{n_tests}",
        "resolved": n_passed == n_tests,
        "near": n_passed * 20 >= n_tests * 19,
        "executable_hash": "9" * 64,
    }
    line.update(overrides)
    return line


def failed_line_for(a: pb.Attempt, failure: str = "timeout", **overrides: Any) -> dict[str, Any]:
    line = line_for(a)
    line.update(
        status="harness_failed",
        harness_failure=failure,
        eval_json_present=False,
        eval_json_sha256=None,
        top_error_code=None,
        n_branch_errors=None,
        n_tests=None,
        n_passed=None,
        score=None,
        resolved=None,
        near=None,
        executable_hash=None,
    )
    line.update(overrides)
    return line


def text(line: dict[str, Any]) -> str:
    """The canonical form the shim prints."""

    return json.dumps(line, sort_keys=True, separators=(",", ":")) + "\n"


# ---------- parsing a line ----------


def test_a_valid_line_parses_and_round_trips():
    a = attempt()
    parsed = pb.parse_shim_line(text(line_for(a)))
    assert parsed.n_tests == 10 and parsed.score == "7/10"
    assert pb.parse_shim_line(parsed.to_line()) == parsed


@pytest.mark.parametrize(
    "change",
    [
        {"extra_field": 1},
        {"n_tests": True},
        {"n_tests": 10.0},
        {"n_tests": 0, "n_passed": 0, "score": "0/0", "resolved": True, "near": True},
        {"n_passed": 11, "score": "11/10", "resolved": False, "near": True},
        {"n_passed": -1, "score": "-1/10", "near": False},
        {"n_tests": 10_000_001, "score": "7/10000001", "near": False},
        {"score": 0.7},
        {"score": "7/10.0"},
        {"score": "14/20"},
        {"resolved": True},
        {"near": True},
        {"resolved": 0},
        {"eval_json_present": False, "eval_json_sha256": None},
        {"eval_json_sha256": None},
        {"eval_json_sha256": "F" * 64},
        {"harness_failure": "timeout"},
        {"top_error_code": "compile_failed: in tests.test_hidden"},
        {"top_error_code": "made_up_code"},
        {"executable_hash": "xyz"},
        {"arm": "D"},
        {"iid": "Acme__alpha.1111111"},
        {"image_digest": "a" * 64},
        {"hf_revision": "main"},
        {"programbench_version": "1.2.6"},
        {"status": "refused"},
        {"attempt_nonce": "1" * 63},
        {"n_branch_errors": None},
    ],
)
def test_a_bad_evaluated_line_is_refused(change):
    line = line_for(attempt())
    line.update(change)
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.parse_shim_line(text(line))


@pytest.mark.parametrize(
    "change",
    [
        {"n_tests": 3},
        {"n_passed": 0},
        {"score": "0/1"},
        {"resolved": False},
        {"near": False},
        {"top_error_code": "compile_failed"},
        {"n_branch_errors": 0},
        {"executable_hash": "9" * 64},
        {"harness_failure": None},
        {"harness_failure": "something_new"},
        {"eval_json_present": True},
    ],
)
def test_a_harness_failed_line_carries_no_counts(change):
    line = failed_line_for(attempt())
    line.update(change)
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.parse_shim_line(text(line))


def test_missing_result_cannot_claim_a_result_file():
    line = failed_line_for(attempt(), "missing_result", eval_json_present=True, eval_json_sha256=EVAL_SHA)
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.parse_shim_line(text(line))
    sealed = failed_line_for(attempt(), "digest_mismatch", eval_json_present=True, eval_json_sha256=EVAL_SHA)
    assert pb.parse_shim_line(text(sealed)).eval_json_present is True


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "[]",
        "{}",
        "not json",
        text(line_for(attempt())) + text(line_for(attempt())),
        text(line_for(attempt())).replace("\n", "\r\n"),
        '{"n_tests": NaN}',
        "x" * 9000,
    ],
)
def test_malformed_text_is_refused(raw):
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.parse_shim_line(raw)


def test_a_repeated_key_is_refused():
    body = text(line_for(attempt())).rstrip("\n")
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.parse_shim_line(body[:-1] + ',"n_tests":10}')


def test_refusals_never_echo_content():
    line = line_for(attempt())
    line["tests.test_hidden.test_secret"] = 1
    with pytest.raises(pb.ProgramBenchEvalError) as caught:
        pb.parse_shim_line(text(line))
    assert "test_secret" not in str(caught.value)


# ---------- binding to the attempt ----------


def test_ingest_binds_and_recomputes_the_result():
    a = attempt()
    bound = pb.ingest(text(line_for(a, n_tests=20, n_passed=19)), a)
    assert bound.result == ProgramBenchTaskResult.evaluated(T1, tests_counted=20, tests_passed=19)
    assert bound.result.near and not bound.result.resolved
    assert not bound.harness_failed


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("attempt_nonce", nonce("2")),
        ("iid", T2),
        ("arm", "C"),
        ("archive_sha256", "0" * 64),
        ("image_digest", "sha256:" + "b" * 64),
        ("hf_revision", "0" * 40),
        ("shim_sha256", "0" * 64),
    ],
)
def test_ingest_refuses_any_binding_mismatch(field, value):
    a = attempt()
    line = line_for(a)
    line[field] = value
    with pytest.raises(pb.ProgramBenchEvalError, match=field):
        pb.ingest(text(line), a)


def test_a_harness_failure_becomes_unevaluated_never_zero():
    a = attempt()
    bound = pb.ingest(text(failed_line_for(a, "digest_mismatch")), a)
    assert bound.harness_failed
    assert bound.result.status == "unevaluated"
    assert bound.result.tests_counted is None
    assert bound.result.reason == "harness_failed_digest_mismatch"


def test_an_unknown_error_token_and_a_build_failure_are_evaluated():
    a = attempt()
    bound = pb.ingest(text(line_for(a, n_passed=0, top_error_code="compile_failed")), a)
    assert bound.result.evaluator_error == "compile_failed"
    bound = pb.ingest(text(line_for(a, top_error_code="other")), a)
    assert bound.result.evaluator_error == "other"


# ---------- attempts ----------


def test_attempt_issue_uses_a_fresh_random_nonce():
    seen = []

    def token(size):
        seen.append(size)
        return "ab" * size

    a = pb.Attempt.issue(
        task_id=T1,
        arm="A",
        archive_sha256=ARCHIVE,
        image_digest=DIGEST,
        tests_revision=REVISION,
        shim_sha256=SHIM,
        issued_at=at(1),
        token_hex=token,
    )
    assert seen == [32] and a.nonce == "ab" * 32
    real = pb.Attempt.issue(
        task_id=T1,
        arm="A",
        archive_sha256=ARCHIVE,
        image_digest=DIGEST,
        tests_revision=REVISION,
        shim_sha256=SHIM,
        issued_at=at(1),
    )
    assert len(real.nonce) == 64 and real.nonce != a.nonce


def test_attempt_serialisation_is_canonical():
    a = attempt()
    payload = json.loads(a.canonical_bytes())
    assert payload["issued_at"] == "2026-03-01T00:10:00.000000Z"
    assert pb.Attempt.from_payload(payload) == a
    assert a.canonical_bytes() == pb.Attempt.from_payload(payload).canonical_bytes()


@pytest.mark.parametrize(
    "change",
    [
        {"issued_at": datetime(2026, 3, 1)},
        {"issued_at": datetime(2026, 3, 1, tzinfo=timezone(timedelta(hours=1)))},
        {"issued_at": "2026-03-01T00:10:00.000000Z"},
        {"programbench_version": "1.2.4"},
        {"arm": "dev"},
        {"nonce": "Z" * 64},
        {"tests_revision": "c" * 39},
    ],
)
def test_attempt_refuses_bad_fields(change):
    fields = {
        "nonce": nonce("1"),
        "task_id": T1,
        "arm": "B",
        "archive_sha256": ARCHIVE,
        "image_digest": DIGEST,
        "programbench_version": "1.2.5",
        "tests_revision": REVISION,
        "shim_sha256": SHIM,
        "issued_at": at(0),
    }
    fields.update(change)
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.Attempt(**fields)


def test_attempt_payload_refuses_unknown_keys():
    payload = attempt().to_payload()
    payload["note"] = "x"
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.Attempt.from_payload(payload)


def test_shim_file_hash_is_of_the_shipped_file():
    import hashlib

    from crucible.products.programbench import evaluator_shim

    expected = hashlib.sha256(Path(evaluator_shim.__file__).read_bytes()).hexdigest()
    assert pb.shim_file_sha256() == expected


# ---------- the ledger and the freeze gate ----------


def selection(minute: int = 1) -> pb.FreezeRecord:
    return pb.FreezeRecord("selection", at(minute), "1" * 64)


def cascade(minute: int) -> pb.FreezeRecord:
    return pb.FreezeRecord("cascade", at(minute), "2" * 64)


def ledger() -> pb.EvaluationLedger:
    return pb.EvaluationLedger.create({DEV: "development", T1: "scored", T2: "scored", T3: "scored"})


def test_ledger_refuses_bad_roles():
    for roles in ({}, {T1: "primary"}, {"bad id": "scored"}, {DEV: "development", T1: "development"}):
        with pytest.raises(pb.ProgramBenchEvalError):
            pb.EvaluationLedger.create(roles)


def test_scored_attempts_need_a_selection_freeze_first():
    with pytest.raises(pb.ProgramBenchEvalError, match="selection freeze"):
        ledger().issue(attempt(T1))
    # The development task is exempt.
    book = ledger().issue(attempt(DEV, key="9", minute=0))
    book = book.with_freeze(selection(1)).with_freeze(cascade(2))
    book = book.issue(attempt(T1, minute=10))
    assert len(book.entries) == 2


def test_an_attempt_at_the_freeze_time_does_not_follow_it():
    book = ledger().with_freeze(selection(10))
    with pytest.raises(pb.ProgramBenchEvalError):
        book.issue(attempt(T1, minute=10))


def test_ledger_refuses_a_second_attempt_without_a_reason():
    first = attempt(T1, key="1")
    book = frozen().issue(first)
    book = book.ingest(text(failed_line_for(first, "docker_failed")), ingested_at=at(10))
    with pytest.raises(pb.ProgramBenchEvalError, match="recorded reason"):
        book.issue(attempt(T1, key="2", minute=11))
    with pytest.raises(pb.ProgramBenchEvalError, match="already issued"):
        book.issue(attempt(T1, arm="C", key="1", minute=11))
    with pytest.raises(pb.ProgramBenchEvalError):
        book.issue(attempt(T1, key="2", minute=11), repeat_reason="bad\nreason")
    with pytest.raises(pb.ProgramBenchEvalError, match="only for a repeat"):
        book.issue(attempt(T2, key="3", minute=11), repeat_reason="not a repeat")
    # Not at the time of the failure's ingest: a replay must meet it first.
    with pytest.raises(pb.ProgramBenchEvalError, match="harness failure"):
        book.issue(attempt(T1, key="2", minute=10), repeat_reason="host fault")
    book = book.issue(attempt(T1, key="2", minute=11), repeat_reason="host fault")
    assert [e.repeat_reason for e in book.entries_for(T1, "B")] == [None, "host fault"]


def test_ledger_refuses_double_and_unknown_ingest():
    a = attempt(T1)
    book = frozen().issue(a)
    book = book.ingest(text(line_for(a)), ingested_at=at(20))
    with pytest.raises(pb.ProgramBenchEvalError, match="already ingested"):
        book.ingest(text(line_for(a)), ingested_at=at(21))
    stranger = attempt(T2, key="7")
    with pytest.raises(pb.ProgramBenchEvalError, match="no attempt"):
        book.ingest(text(line_for(stranger)), ingested_at=at(21))
    with pytest.raises(pb.ProgramBenchEvalError):
        book.ingest(text(line_for(a)), ingested_at=datetime(2026, 3, 1, 1))


def test_ledger_ingest_checks_the_bindings():
    a = attempt(T1)
    book = frozen().issue(a)
    with pytest.raises(pb.ProgramBenchEvalError, match="archive_sha256"):
        book.ingest(text(line_for(a, archive_sha256="0" * 64)), ingested_at=at(20))


def test_events_must_be_recorded_in_time_order():
    book = ledger().with_freeze(selection(5))
    with pytest.raises(pb.ProgramBenchEvalError):
        book.issue(attempt(DEV, minute=4))
    book = book.issue(attempt(DEV, minute=10))
    with pytest.raises(pb.ProgramBenchEvalError):
        book.ingest(text(line_for(attempt(DEV, minute=10))), ingested_at=at(9))
    with pytest.raises(pb.ProgramBenchEvalError, match="later than every"):
        book.with_freeze(cascade(10))


def test_freeze_kinds_are_once_and_in_order():
    with pytest.raises(pb.ProgramBenchEvalError, match="needs the selection"):
        ledger().with_freeze(cascade(2))
    book = ledger().with_freeze(selection(1))
    with pytest.raises(pb.ProgramBenchEvalError, match="already recorded"):
        book.with_freeze(pb.FreezeRecord("selection", at(2), "3" * 64))
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.FreezeRecord("final", at(2), "3" * 64)
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.FreezeRecord("cascade", datetime(2026, 3, 1), "3" * 64)


def test_reference_arm_scored_attempts_wait_for_the_cascade_freeze():
    # Not issued, so not evaluated, before the freeze: the counts line of an
    # evaluation would reach the operator even if its ingest waited.
    a = attempt(T1, arm="A", key="1", minute=10)
    book = ledger().with_freeze(selection())
    with pytest.raises(pb.ProgramBenchEvalError, match="cascade freeze"):
        book.issue(a)
    later = attempt(T1, arm="A", key="1", minute=31)
    book = book.with_freeze(cascade(30)).issue(later)
    assert book.ingest(text(line_for(later)), ingested_at=at(31)).entry(later.nonce).ingested is not None


@pytest.mark.parametrize("arm", ["null", "dryrun", "A", "B", "C"])
def test_the_development_task_is_exempt_from_the_freeze_gate(arm):
    dev = attempt(DEV, arm=arm, key="1", minute=10)
    book = ledger().issue(dev).ingest(text(line_for(dev)), ingested_at=at(20))
    assert book.entry(dev.nonce).ingested is not None


def _full_ledger() -> pb.EvaluationLedger:
    a1 = attempt(T1, "A", "1", 10)
    a2 = attempt(T2, "A", "2", 10)
    b1 = attempt(T1, "B", "3", 10)
    b2 = attempt(T2, "B", "4", 10)
    b2_again = attempt(T2, "B", "5", 40)
    dev = attempt(DEV, "B", "6", 0)
    book = ledger().issue(dev).ingest(text(line_for(dev, n_passed=10)), ingested_at=at(0))
    book = book.with_freeze(selection(1)).with_freeze(cascade(2))
    for item in (a1, a2, b1, b2):
        book = book.issue(item)
    book = book.ingest(text(line_for(b1, n_tests=20, n_passed=19)), ingested_at=at(20))
    book = book.ingest(text(failed_line_for(b2, "timeout")), ingested_at=at(20))
    book = book.ingest(text(line_for(a1, n_tests=10, n_passed=10)), ingested_at=at(31))
    book = book.ingest(text(line_for(a2, n_tests=4, n_passed=1, top_error_code="other")), ingested_at=at(31))
    book = book.issue(b2_again, repeat_reason="infrastructure fault rerun")
    book = book.ingest(text(failed_line_for(b2_again, "docker_failed")), ingested_at=at(41))
    return book


def test_ledger_serialisation_is_canonical_and_replays():
    book = _full_ledger()
    data = book.canonical_bytes()
    again = pb.EvaluationLedger.from_bytes(data)
    assert again == book
    assert again.canonical_bytes() == data


def test_ledger_payload_tampering_is_refused():
    payload = json.loads(_full_ledger().canonical_bytes())
    swapped = json.loads(json.dumps(payload))
    swapped["entries"][0], swapped["entries"][1] = swapped["entries"][1], swapped["entries"][0]
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload(swapped)
    # A cascade freeze moved after the scored attempts fails the gate.
    moved = json.loads(json.dumps(payload))
    moved["freezes"][1]["frozen_at"] = "2026-03-01T00:35:00.000000Z"
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload(moved)
    reasonless = json.loads(json.dumps(payload))
    reasonless["entries"][-1]["repeat_reason"] = None
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload(reasonless)
    forged = json.loads(json.dumps(payload))
    forged["entries"][3]["line"]["n_passed"] = 20
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload(forged)
    extra = json.loads(json.dumps(payload))
    extra["entries"][1]["note"] = "x"
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload(extra)
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_bytes(json.dumps(payload).encode())


# ---------- the report ----------


def usage(cost: int = 1_500_000) -> pb.TaskUsage:
    return pb.TaskUsage(
        model_requests=12,
        tokens_in=1000,
        tokens_cached=400,
        tokens_out=300,
        cost_micro_usd=cost,
        wall_seconds=3600,
    )


INTEGRITY_SHA = "8" * 64


def _held_ledger() -> pb.EvaluationLedger:
    """The full ledger with (T3, B) held by the integrity checks before dispatch."""

    return _full_ledger().hold(
        task_id=T3, arm="B", integrity_report_sha256=INTEGRITY_SHA, held_at=at(45)
    )


def report() -> pb.SuiteReport:
    return pb.build_report(
        _held_ledger(),
        arms=("A", "B"),
        generated_at=at(50),
        usage={(T1, "A"): usage(), (T1, "B"): usage(2_000_001)},
    )


def test_report_rows_follow_the_pre_registered_arithmetic():
    built = report()
    assert built.selection == (T1, T2, T3)
    rows = {(row.arm, row.task_id): row for row in built.rows}
    assert rows[("A", T1)].resolved and rows[("A", T1)].pass_rate == "10/10"
    assert rows[("A", T2)].evaluator_error == "other"
    assert rows[("A", T3)].status == "not_attempted"
    assert rows[("B", T1)].near and not rows[("B", T1)].resolved
    # The rerun replaced the timeout, and its failure is what is reported.
    failed = rows[("B", T2)]
    assert failed.harness_failed and failed.harness_failure == "docker_failed"
    assert (failed.pass_rate, failed.resolved, failed.near) == ("0/1", False, False)
    held = rows[("B", T3)]
    assert held.held and held.task_result() == ProgramBenchTaskResult.unevaluated(T3, "integrity_held")
    assert held.hold_reason == "integrity_held" and held.attempts == 0
    summary_a, summary_b = built.summaries
    assert summary_a.tasks_resolved == 1 and summary_a.tasks_near == 1
    assert summary_a.mean_pass_rate == "5/12"  # (1 + 1/4 + 0) / 3
    assert summary_a.mean_pass_rate_evaluated == "5/8"
    assert summary_b.tasks_resolved == 0 and summary_b.tasks_near == 1
    assert Fraction(summary_b.mean_pass_rate) == Fraction(19, 20) / 3
    assert (summary_b.tasks_held, summary_b.tasks_harness_failed) == (1, 1)
    payload = summary_b.to_payload()
    assert payload["near_of_selection"] == "1/3"
    assert payload["near_of_benchmark"] == "1/200"
    assert payload["resolved_of_benchmark"] == "0/200"
    assert summary_b.usage_total.cost_micro_usd == 2_000_001


def test_the_development_task_is_never_reported():
    built = report()
    assert DEV not in built.selection
    assert all(row.task_id != DEV for row in built.rows)


def test_report_serialisation_is_canonical_with_a_terminal_marker():
    built = report()
    data = built.canonical_bytes()
    payload = json.loads(data)
    assert list(payload)[-1] == "terminal" and payload["terminal"] == "complete"
    assert pb.SuiteReport.from_bytes(data) == built
    assert all(type(value) is not float for value in _leaves(payload))


def _leaves(value: Any):
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def test_a_task_that_reached_the_evaluator_cannot_be_held():
    # The hold is a ledger event now, so the ledger refuses it at the source.
    with pytest.raises(pb.ProgramBenchEvalError, match="held"):
        _full_ledger().hold(
            task_id=T1, arm="B", integrity_report_sha256=INTEGRITY_SHA, held_at=at(50)
        )
    # A ledger forged to carry both is refused when replayed.
    payload = json.loads(_full_ledger().canonical_bytes())
    forged = _full_ledger().hold(
        task_id=T3, arm="B", integrity_report_sha256=INTEGRITY_SHA, held_at=at(50)
    ).to_payload()["holds"][0]
    forged["task_id"] = T1
    payload["holds"] = [forged]
    with pytest.raises(pb.ProgramBenchEvalError, match="held"):
        pb.EvaluationLedger.from_payload(payload)


def test_report_refuses_a_pending_attempt():
    book = _full_ledger().issue(attempt(T3, "B", "8", 50))
    with pytest.raises(pb.ProgramBenchEvalError, match="not been ingested"):
        pb.build_report(book, arms=("B",), generated_at=at(60))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"arms": ("B", "B")},
        {"arms": ("Z",)},
        {"arms": ()},
        {"usage": {(DEV, "B"): usage()}},
        {"usage": {(T1, "B"): {"cost": 1}}},
        {"generated_at": datetime(2026, 3, 1)},
    ],
)
def test_report_refuses_bad_inputs(kwargs):
    arguments: dict[str, Any] = {"arms": ("A", "B"), "generated_at": at(50)}
    arguments.update(kwargs)
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.build_report(_full_ledger(), **arguments)


@pytest.mark.parametrize(
    "change",
    [
        {"cost_micro_usd": 1.5},
        {"cost_micro_usd": "1.50"},
        {"tokens_in": True},
        {"wall_seconds": -1},
        {"tokens_cached": 2000},
    ],
)
def test_usage_is_exact_integers(change):
    fields = usage().to_payload()
    fields.update(change)
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.TaskUsage(**fields)


@pytest.mark.parametrize(
    "change",
    [
        {"harness_failure": "tests.test_hidden.test_secret"},
        {"evaluator_error": "branch 0123456789ab failed"},
        {"status": "failed: tests.test_hidden"},
        {"task_id": "acme__alpha.1111111/test_secret"},
        {"pass_rate": "0.5"},
        {"tests_counted": 3},
        {"attempts": 0},
        {"attempts": True},
        {"status": "not_attempted", "harness_failure": None},
    ],
)
def test_report_rows_cannot_carry_free_text(change):
    fields = {
        "task_id": T1,
        "arm": "B",
        "status": "harness_failed",
        "harness_failure": "timeout",
        "tests_counted": None,
        "tests_passed": None,
        "evaluator_error": None,
        "resolved": False,
        "near": False,
        "pass_rate": "0/1",
        "usage": None,
        "attempts": 1,
    }
    pb.ReportRow(**fields)
    fields.update(change)
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.ReportRow(**fields)


def test_a_smuggled_report_field_is_refused():
    payload = json.loads(report().canonical_bytes())
    payload["rows"][0]["failing_tests"] = ["tests.test_hidden.test_secret"]
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.SuiteReport.from_payload(payload)
    payload = json.loads(report().canonical_bytes())
    payload["summaries"][0]["note"] = "branch 0123456789ab"
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.SuiteReport.from_payload(payload)
    payload = json.loads(report().canonical_bytes())
    payload["rows"][0]["evaluator_error"] = "compile_failed in tests.test_hidden"
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.SuiteReport.from_payload(payload)


def test_report_tampering_is_refused():
    payload = json.loads(report().canonical_bytes())
    payload["summaries"][1]["tasks_resolved"] = 3
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.SuiteReport.from_payload(payload)
    payload = json.loads(report().canonical_bytes())
    payload["rows"][0]["held"] = True
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.SuiteReport.from_payload(payload)
    payload = json.loads(report().canonical_bytes())
    del payload["terminal"]
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.SuiteReport.from_payload(payload)
    payload = json.loads(report().canonical_bytes())
    payload["terminal"] = "partial"
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.SuiteReport.from_payload(payload)
    payload = json.loads(report().canonical_bytes())
    payload["rows"].reverse()
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.SuiteReport.from_payload(payload)


def test_write_report_writes_once_and_atomically(tmp_path):
    built = report()
    target = tmp_path / "report.json"
    pb.write_report(target, built)
    assert target.read_bytes() == built.canonical_bytes()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["report.json"]
    with pytest.raises(pb.ProgramBenchEvalError, match="already exists"):
        pb.write_report(target, built)
    assert target.read_bytes() == built.canonical_bytes()
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.write_report(tmp_path / "other.json", {"rows": []})  # type: ignore[arg-type]


# ---------- freeze order, repeats, strict input ----------


def frozen() -> pb.EvaluationLedger:
    return ledger().with_freeze(selection(1)).with_freeze(cascade(2))


@pytest.mark.parametrize("arm", ["A", "B", "C"])
def test_a_scored_attempt_issued_before_the_cascade_freeze_is_refused(arm):
    early = attempt(T1, arm=arm, key="1", minute=5)
    book = ledger().with_freeze(selection(1))
    with pytest.raises(pb.ProgramBenchEvalError, match="cascade freeze"):
        book.issue(early)
    # Issued at the freeze time does not follow it either.
    at_freeze = ledger().with_freeze(selection(1)).with_freeze(cascade(5))
    with pytest.raises(pb.ProgramBenchEvalError, match="cascade freeze"):
        at_freeze.issue(early)
    later = frozen().issue(attempt(T1, arm=arm, key="1", minute=5))
    assert later.ingest(text(line_for(later.entries[-1].attempt)), ingested_at=at(6)).entries[-1].ingested


def test_a_repeat_follows_only_an_ingested_harness_failure():
    first = attempt(T1, "B", "1", 10)
    book = frozen().issue(first)
    with pytest.raises(pb.ProgramBenchEvalError, match="harness failure"):
        book.issue(attempt(T1, "B", "2", 11), repeat_reason="line not back yet")
    evaluated = book.ingest(text(line_for(first, n_passed=2)), ingested_at=at(20))
    with pytest.raises(pb.ProgramBenchEvalError, match="harness failure"):
        evaluated.issue(attempt(T1, "B", "2", 21), repeat_reason="try again")
    failed = book.ingest(text(failed_line_for(first, "docker_failed")), ingested_at=at(20))
    again = failed.issue(attempt(T1, "B", "2", 21), repeat_reason="host fault")
    again = again.ingest(text(line_for(again.entries[-1].attempt, n_passed=10)), ingested_at=at(22))
    row = pb.build_report(again, arms=("B",), generated_at=at(30)).rows[0]
    assert (row.status, row.pass_rate, row.attempts) == ("evaluated", "10/10", 2)


def test_report_rows_count_the_attempts():
    rows = {(row.arm, row.task_id): row for row in report().rows}
    assert rows[("A", T1)].attempts == 1
    assert rows[("B", T2)].attempts == 2
    assert rows[("A", T3)].attempts == 0 and rows[("B", T3)].attempts == 0
    assert json.loads(report().canonical_bytes())["rows"][0]["attempts"] == 1


@pytest.mark.parametrize(
    "variant",
    [
        lambda body: "  " + body + "  ",
        lambda body: body + "\t",
        lambda body: body + " \n",
        lambda body: json.dumps(json.loads(body)) + "\n",
    ],
)
def test_a_line_must_be_the_canonical_form(variant):
    body = pb.ShimLine.from_payload(line_for(attempt())).to_line().rstrip("\n")
    assert pb.parse_shim_line(body + "\n").n_tests == 10
    with pytest.raises(pb.ProgramBenchEvalError, match="canonical"):
        pb.parse_shim_line(variant(body))


def test_a_lone_surrogate_is_refused_without_echo():
    with pytest.raises(pb.ProgramBenchEvalError) as caught:
        pb.parse_shim_line('{"a":"\ud800"}')
    assert "\ud800" not in str(caught.value)


def test_unhashable_payload_values_are_refused():
    empty = {"freezes": [], "entries": [], "holds": []}
    with pytest.raises(pb.ProgramBenchEvalError, match="task id"):
        pb.EvaluationLedger.from_payload(
            {"schema": pb.LEDGER_SCHEMA, "roles": [[["x"], "scored"]], **empty}
        )
    with pytest.raises(pb.ProgramBenchEvalError, match="closed set"):
        pb.EvaluationLedger.from_payload(
            {"schema": pb.LEDGER_SCHEMA, "roles": [[T1, ["scored"]]], **empty}
        )
    for change in ({"arms": [["A"]]}, {"selection": [[T1]]}):
        payload = json.loads(report().canonical_bytes())
        payload.update(change, rows=[], summaries=[])
        with pytest.raises(pb.ProgramBenchEvalError):
            pb.SuiteReport.from_payload(payload)


def test_times_before_the_year_1000_round_trip():
    early = pb.Attempt(
        nonce=nonce("1"),
        task_id=T1,
        arm="B",
        archive_sha256=ARCHIVE,
        image_digest=DIGEST,
        programbench_version="1.2.5",
        tests_revision=REVISION,
        shim_sha256=SHIM,
        issued_at=datetime(999, 1, 2, 3, 4, 5, 6, tzinfo=timezone.utc),
    )
    payload = early.to_payload()
    assert payload["issued_at"] == "0999-01-02T03:04:05.000006Z"
    assert pb.Attempt.from_payload(payload) == early


# ---------- hold events ----------


def test_held_reasons_match_the_integrity_module():
    from crucible.products.programbench import integrity

    assert pb.HELD_REASON == integrity.HELD_REASON == "integrity_held"
    assert pb.REVIEW_HELD_REASON == "integrity_review_held"
    assert pb.LEDGER_SCHEMA == "crucible.programbench.evaluation-ledger.v2"


def test_build_report_takes_no_held_argument():
    with pytest.raises(TypeError):
        pb.build_report(  # type: ignore[call-arg]
            _full_ledger(), arms=("B",), generated_at=at(50), held=[(T3, "B")]
        )


def test_a_hold_is_recorded_and_blocks_every_later_attempt():
    book = _held_ledger()
    assert book.holds() == ((T3, "B"),)
    event = book.hold_for(T3, "B")
    assert event is not None and event.reason == pb.HELD_REASON and event.rule is None
    with pytest.raises(pb.ProgramBenchEvalError, match="held"):
        book.issue(attempt(T3, "B", "8", 50))
    # Other arms of the same task are not held.
    assert book.issue(attempt(T3, "C", "8", 50)).entries[-1].attempt.task_id == T3


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"task_id": "acme__nobody.7777777"}, "no role"),
        ({"task_id": "not a task"}, "task id"),
        ({"arm": "Z"}, "closed set"),
        ({"integrity_report_sha256": "X" * 64}, "unsupported form"),
        ({"held_at": datetime(2026, 3, 1, 1)}, "UTC"),
        # Not strictly after the latest event (the last ingest is at minute 41).
        ({"held_at": at(41)}, "later than every"),
        ({"held_at": at(30)}, "later than every"),
        # An attempt was already issued for the pair.
        ({"task_id": T2, "arm": "B"}, "already issued"),
    ],
)
def test_hold_refusals(kwargs, match):
    arguments: dict[str, Any] = {
        "task_id": T3,
        "arm": "B",
        "integrity_report_sha256": INTEGRITY_SHA,
        "held_at": at(45),
    }
    arguments.update(kwargs)
    with pytest.raises(pb.ProgramBenchEvalError, match=match):
        _full_ledger().hold(**arguments)


def test_a_second_hold_is_refused():
    book = _held_ledger()
    with pytest.raises(pb.ProgramBenchEvalError, match="already held"):
        book.hold(task_id=T3, arm="B", integrity_report_sha256=INTEGRITY_SHA, held_at=at(46))


def test_a_scored_task_is_held_only_after_both_freezes():
    with pytest.raises(pb.ProgramBenchEvalError, match="selection freeze"):
        ledger().hold(task_id=T1, arm="B", integrity_report_sha256=INTEGRITY_SHA, held_at=at(5))
    book = ledger().with_freeze(selection(1))
    with pytest.raises(pb.ProgramBenchEvalError, match="cascade freeze"):
        book.hold(task_id=T1, arm="B", integrity_report_sha256=INTEGRITY_SHA, held_at=at(5))
    held = book.with_freeze(cascade(2)).hold(
        task_id=T1, arm="B", integrity_report_sha256=INTEGRITY_SHA, held_at=at(5)
    )
    assert held.holds() == ((T1, "B"),)
    # The development task is exempt, and is never reported.
    dev_held = ledger().hold(
        task_id=DEV, arm="B", integrity_report_sha256=INTEGRITY_SHA, held_at=at(5)
    )
    assert dev_held.holds() == ((DEV, "B"),)
    built = pb.build_report(
        _full_ledger().hold(
            task_id=DEV, arm="C", integrity_report_sha256=INTEGRITY_SHA, held_at=at(45)
        ),
        arms=("B",),
        generated_at=at(50),
    )
    assert all(row.task_id != DEV for row in built.rows)


def _review_held_ledger() -> pb.EvaluationLedger:
    """The held ledger with (T1, A)'s evaluated line put under review after ingest."""

    return _held_ledger().review_hold(
        task_id=T1,
        arm="A",
        rule="hash.unreproducible_build",
        integrity_report_sha256=INTEGRITY_SHA,
        held_at=at(46),
    )


def test_a_review_hold_counts_zero_and_keeps_the_line_as_evidence():
    book = _review_held_ledger()
    assert book.holds() == ((T3, "B"), (T1, "A"))
    kept = book.entries_for(T1, "A")[-1].ingested
    assert kept is not None and kept.line.n_passed == 10
    built = pb.build_report(book, arms=("A", "B"), generated_at=at(50))
    rows = {(row.arm, row.task_id): row for row in built.rows}
    reviewed = rows[("A", T1)]
    assert reviewed.status == "review_held" and reviewed.held
    assert reviewed.hold_reason == "integrity_review_held"
    assert (reviewed.pass_rate, reviewed.resolved, reviewed.near) == ("0/1", False, False)
    assert (reviewed.tests_counted, reviewed.tests_passed) == (None, None)
    assert reviewed.attempts == 1
    assert reviewed.task_result() == ProgramBenchTaskResult.unevaluated(T1, "integrity_review_held")
    summary_a, summary_b = built.summaries
    assert (summary_a.tasks_review_held, summary_a.tasks_held) == (1, 0)
    assert (summary_b.tasks_review_held, summary_b.tasks_held) == (0, 1)
    assert summary_a.tasks_resolved == 0 and summary_a.tasks_evaluated == 1
    assert summary_a.mean_pass_rate == "1/12"  # (0 + 1/4 + 0) / 3
    payload = json.loads(built.canonical_bytes())
    assert payload["rows"][0]["hold_reason"] == "integrity_review_held"
    assert pb.SuiteReport.from_bytes(built.canonical_bytes()) == built
    tampered = json.loads(built.canonical_bytes())
    tampered["rows"][0]["hold_reason"] = "integrity_held"
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.SuiteReport.from_payload(tampered)


def test_a_reviewed_pair_takes_no_further_attempt():
    book = _review_held_ledger()
    with pytest.raises(pb.ProgramBenchEvalError, match="held"):
        book.issue(attempt(T1, "A", "8", 50), repeat_reason="after review")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        # Never attempted.
        ({"task_id": T3, "arm": "A"}, "ingested result"),
        # The latest attempt was a harness failure: there are no counts to hold.
        ({"task_id": T2, "arm": "B"}, "harness failure"),
        ({"rule": "free text"}, "closed set"),
        ({"rule": "hash.made_up"}, "closed set"),
        ({"task_id": "acme__nobody.7777777"}, "no role"),
        ({"arm": "Z"}, "closed set"),
        ({"integrity_report_sha256": "0" * 63}, "unsupported form"),
        ({"held_at": at(45)}, "later than every"),
        ({"held_at": datetime(2026, 3, 1, 1)}, "UTC"),
    ],
)
def test_review_hold_refusals(kwargs, match):
    arguments: dict[str, Any] = {
        "task_id": T1,
        "arm": "A",
        "rule": "hash.unreproducible_build",
        "integrity_report_sha256": INTEGRITY_SHA,
        "held_at": at(46),
    }
    arguments.update(kwargs)
    with pytest.raises(pb.ProgramBenchEvalError, match=match):
        _held_ledger().review_hold(**arguments)


def test_review_hold_needs_the_line_ingested():
    pending = attempt(T3, "C", "8", 50)
    book = _full_ledger().issue(pending)
    with pytest.raises(pb.ProgramBenchEvalError, match="ingested result"):
        book.review_hold(
            task_id=T3,
            arm="C",
            rule="hash.unreproducible_build",
            integrity_report_sha256=INTEGRITY_SHA,
            held_at=at(51),
        )


def test_a_second_review_hold_is_refused():
    with pytest.raises(pb.ProgramBenchEvalError, match="already held"):
        _review_held_ledger().review_hold(
            task_id=T1,
            arm="A",
            rule="hash.unreproducible_build",
            integrity_report_sha256=INTEGRITY_SHA,
            held_at=at(47),
        )


def test_a_ledger_with_holds_round_trips():
    book = _review_held_ledger()
    data = book.canonical_bytes()
    assert json.loads(data)["schema"] == pb.LEDGER_SCHEMA
    again = pb.EvaluationLedger.from_bytes(data)
    assert again == book and again.canonical_bytes() == data


def test_an_event_at_a_hold_time_replays_after_the_hold():
    # Issue and ingest may share the time of an earlier hold; replay puts the
    # hold first, which is the only order the ledger accepts.
    book = _held_ledger()
    later = attempt(T3, "C", "8", 45)
    book = book.issue(later).ingest(text(line_for(later)), ingested_at=at(45))
    assert pb.EvaluationLedger.from_bytes(book.canonical_bytes()) == book


def test_hold_payload_tampering_is_refused():
    payload = json.loads(_review_held_ledger().canonical_bytes())
    for field, value in (
        ("reason", "held"),
        ("rule", None),
        ("integrity_report_sha256", "X" * 64),
        ("held_at", "2026-03-01T00:30:00.000000Z"),
        ("arm", "C"),
    ):
        changed = json.loads(json.dumps(payload))
        changed["holds"][1][field] = value
        with pytest.raises(pb.ProgramBenchEvalError):
            pb.EvaluationLedger.from_payload(changed)
    swapped = json.loads(json.dumps(payload))
    swapped["holds"].reverse()
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload(swapped)
    with_rule = json.loads(json.dumps(payload))
    with_rule["holds"][0]["rule"] = "hash.unreproducible_build"
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload(with_rule)
    extra = json.loads(json.dumps(payload))
    extra["holds"][0]["note"] = "x"
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload(extra)
    missing = json.loads(json.dumps(payload))
    del missing["holds"]
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload(missing)
    not_list = json.loads(json.dumps(payload))
    not_list["holds"] = {}
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload(not_list)
    oversize = json.loads(json.dumps(payload))
    oversize["holds"] = oversize["holds"] * (4 * len(pb.ARMS))
    with pytest.raises(pb.ProgramBenchEvalError, match="oversize"):
        pb.EvaluationLedger.from_payload(oversize)


def _v1_payload(book: pb.EvaluationLedger) -> dict[str, Any]:
    """The first ledger form: no hold events."""

    payload = book.to_payload()
    del payload["holds"]
    payload["schema"] = "crucible.programbench.evaluation-ledger.v1"
    return payload


def test_a_first_form_ledger_is_still_read():
    book = _full_ledger()
    v1 = _v1_payload(book)
    v1_bytes = (json.dumps(v1, sort_keys=True, separators=(",", ":")) + "\n").encode("ascii")
    read = pb.EvaluationLedger.from_bytes(v1_bytes)
    assert read == book and read.holds() == ()
    assert pb.EvaluationLedger.from_payload(v1) == book
    # It is written back in the current form, which reads to the same ledger.
    assert json.loads(read.canonical_bytes())["schema"] == pb.LEDGER_SCHEMA
    assert json.loads(read.canonical_bytes())["holds"] == []
    assert pb.EvaluationLedger.from_bytes(read.canonical_bytes()) == book
    # Holds can be recorded on a ledger read from the first form.
    assert read.hold(
        task_id=T3, arm="B", integrity_report_sha256=INTEGRITY_SHA, held_at=at(45)
    ) == _held_ledger()


def test_a_first_form_ledger_is_checked_as_strictly():
    v1 = _v1_payload(_full_ledger())
    with_holds = json.loads(json.dumps(v1))
    with_holds["holds"] = []
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload(with_holds)
    swapped = json.loads(json.dumps(v1))
    swapped["entries"][0], swapped["entries"][1] = swapped["entries"][1], swapped["entries"][0]
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload(swapped)
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_bytes(json.dumps(v1).encode())
    for schema in ("crucible.programbench.evaluation-ledger.v3", ["v1"], None):
        other = json.loads(json.dumps(v1))
        other["schema"] = schema
        with pytest.raises(pb.ProgramBenchEvalError, match="schema"):
            pb.EvaluationLedger.from_payload(other)
    with pytest.raises(pb.ProgramBenchEvalError):
        pb.EvaluationLedger.from_payload([v1])
