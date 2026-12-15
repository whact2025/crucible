# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Accept evaluator count lines only for the attempts crucible issued.

The official evaluator runs on a separate machine through
``evaluator_shim.py``, which prints one closed-schema line of counts per
attempt. This module is the receiving side:

- ``Attempt`` is what crucible issues before it sends an archive to be
  evaluated: a random nonce plus every value the line must echo (task id,
  arm, archive hash, pinned image digest, evaluator version, tests revision,
  hash of the shim file) and the issue time.
- ``parse_shim_line`` reads a line strictly: closed keys, exact types,
  ranges and hex forms, and the bytes must be the canonical form the shim
  prints (sorted keys, no whitespace). It does not trust the line's derived figures: the
  resolved and near flags are recomputed from the two counts with
  ``results.py``'s definitions and ``score`` must be exactly
  ``"<n_passed>/<n_tests>"``; a line that disagrees is refused.
- ``ingest`` accepts a line only when every binding field equals the
  attempt's. A ``harness_failed`` line becomes an unevaluated task result
  with a closed reason, never a zero.
- ``EvaluationLedger`` is an in-memory, immutable record of task roles,
  freeze records, issued attempts, ingested lines and hold events. It refuses a second
  attempt for one (task id, arm) unless every earlier attempt for the pair
  was ingested as ``harness_failed`` and a reason is recorded, so an
  evaluated result is never replaced and a pending one is never bypassed. It
  refuses a second ingest for one nonce and a line for an unknown nonce.
  Events must be recorded in time order. Persisting its canonical form is
  the caller's job.
- Freeze gate: issuing an attempt for a ``scored`` task, under any arm,
  needs a ``selection`` and a ``cascade`` freeze record strictly earlier than
  the issue time, so no scored archive is evaluated before crucible's
  settings are frozen. Ingesting an arm ``A`` line for a ``scored`` task also
  needs the ``cascade`` freeze strictly earlier than the ingest time.
  ``development`` tasks are exempt.
- Holds: a (task id, arm) pair the integrity checks stopped before dispatch
  is recorded with ``hold`` and can never be issued an attempt; a pair whose
  evaluated line needs a human decision after ingest (for example an
  executable hash the replay could not reproduce) is recorded with
  ``review_hold``. The ingested counts stay in the ledger as evidence, but
  the report counts either kind of hold as 0 and flags it with its reason.
- ``build_report`` reduces the ledger to a typed suite report and
  ``write_report`` writes it once, atomically, with a terminal marker.

Every time is an aware UTC ``datetime`` supplied by the caller; nothing here
reads a clock. Report types hold closed enumerations, task ids, hashes and
integers only: there is no field that could carry a test name, a branch id
or evaluator text. Exact rationals are written as ``"<numerator>/<denominator>"``
strings and money as integer micro-units of a US dollar; no float is stored.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from crucible.products.programbench import integrity as _integrity
from crucible.products.programbench.results import (
    BENCHMARK_TASKS,
    ProgramBenchResultError,
    ProgramBenchTaskResult,
    score_suite,
)

SUPPORTED_PROGRAMBENCH_VERSION = "1.2.5"
ARMS = ("null", "dryrun", "A", "B", "C")
REFERENCE_ARM = "A"
TASK_ROLES = ("development", "scored")
FREEZE_KINDS = ("selection", "cascade")

STATUS_EVALUATED = "evaluated"
STATUS_HARNESS_FAILED = "harness_failed"

HARNESS_FAILURES = frozenset(
    {
        "digest_mismatch",
        "docker_failed",
        "internal",
        "missing_result",
        "no_counted_tests",
        "score_disagreement",
        "timeout",
    }
)
TOP_ERROR_CODES = frozenset(
    {
        "clear_stale_executable_failed",
        "compile_failed",
        "copy_executable_failed",
        "hash_executable_failed",
        "seed_git_failed",
        "wipe_workspace_failed",
    }
)
OTHER_ERROR_CODE = "other"

SHIM_LINE_FIELDS = frozenset(
    {
        "attempt_nonce",
        "iid",
        "arm",
        "archive_sha256",
        "image_digest",
        "programbench_version",
        "hf_revision",
        "shim_sha256",
        "status",
        "harness_failure",
        "eval_json_present",
        "eval_json_sha256",
        "top_error_code",
        "n_branch_errors",
        "n_tests",
        "n_passed",
        "score",
        "resolved",
        "near",
        "executable_hash",
    }
)

ATTEMPT_SCHEMA = "crucible.programbench.attempt.v1"
FREEZE_SCHEMA = "crucible.programbench.freeze.v1"
LEDGER_SCHEMA = "crucible.programbench.evaluation-ledger.v2"
# The first ledger form has no hold events; it is still read, and written
# back in the current form.
LEDGER_SCHEMA_V1 = "crucible.programbench.evaluation-ledger.v1"
REPORT_SCHEMA = "crucible.programbench.suite-report.v2"
REPORT_TERMINAL = "complete"

ROW_EVALUATED = "evaluated"
ROW_HELD = "held"
ROW_REVIEW_HELD = "review_held"
ROW_HARNESS_FAILED = "harness_failed"
ROW_NOT_ATTEMPTED = "not_attempted"
ROW_STATUSES = (
    ROW_EVALUATED,
    ROW_HELD,
    ROW_REVIEW_HELD,
    ROW_HARNESS_FAILED,
    ROW_NOT_ATTEMPTED,
)

# Equal to the integrity module's reason, so a held task's result row reads
# the same whichever module produced it.
HELD_REASON = "integrity_held"
REVIEW_HELD_REASON = "integrity_review_held"
HOLD_REASONS = (HELD_REASON, REVIEW_HELD_REASON)
HARNESS_REASON_PREFIX = "harness_failed_"

_MAX_LINE_BYTES = 8192
_MAX_TESTS = 10_000_000
_MAX_USAGE = 10**15
_MAX_REASON_LENGTH = 200
_MAX_ENTRIES = 100_000
_SAFE_PART = r"[a-z0-9]+(?:[._-][a-z0-9]+)*"
_TASK_ID = re.compile(rf"{_SAFE_PART}__{_SAFE_PART}\.[0-9a-f]{{7}}\Z")
_MAX_TASK_ID_LENGTH = 96
_NONCE = re.compile(r"[0-9a-f]{64}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
_REVISION = re.compile(r"[0-9a-f]{40}\Z")
_REASON = re.compile(r"[\x20-\x7e]+\Z")
_FRACTION = re.compile(r"(0|[1-9][0-9]*)/([1-9][0-9]*)\Z")
_UTC_TEXT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z\Z")
_UTC_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
_NONCE_BYTES = 32


class ProgramBenchEvalError(ValueError):
    """Raised when a line, an attempt, a ledger event or a report is refused."""


# ---------- shared validation ----------


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("ascii")


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("repeated key")
        out[key] = value
    return out


def _reject_constant(_name: str) -> Any:
    raise ValueError("non-finite number")


def _utf8(data: bytes | str, *, label: str) -> bytes:
    if not isinstance(data, str):
        return data
    try:
        return data.encode("utf-8")
    except UnicodeEncodeError:
        raise ProgramBenchEvalError(f"{label} is not strict JSON") from None


def _strict_json(data: bytes | str, *, label: str, limit: int) -> Any:
    raw = _utf8(data, label=label)
    if type(raw) is not bytes or len(raw) > limit:
        raise ProgramBenchEvalError(f"{label} must be at most {limit} bytes")
    try:
        return json.loads(
            raw.decode("utf-8", errors="strict"),
            object_pairs_hook=_strict_pairs,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise ProgramBenchEvalError(f"{label} is not strict JSON") from None


def _require_task_id(value: Any, *, label: str) -> str:
    if (
        type(value) is not str
        or len(value) > _MAX_TASK_ID_LENGTH
        or value.count("__") != 1
        or not _TASK_ID.fullmatch(value)
    ):
        raise ProgramBenchEvalError(f"{label} is not a task id")
    return value


def _require_pattern(value: Any, pattern: re.Pattern[str], *, label: str) -> str:
    if type(value) is not str or not pattern.fullmatch(value):
        raise ProgramBenchEvalError(f"{label} has an unsupported form")
    return value


def _require_choice(value: Any, choices: Iterable[str], *, label: str) -> str:
    allowed = tuple(choices)
    if type(value) is not str or value not in allowed:
        raise ProgramBenchEvalError(f"{label} is outside the closed set {sorted(allowed)!r}")
    return value


def _require_int(value: Any, *, label: str, maximum: int, minimum: int = 0) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ProgramBenchEvalError(
            f"{label} must be an exact integer from {minimum} to {maximum}"
        )
    return value


def _require_bool(value: Any, *, label: str) -> bool:
    if type(value) is not bool:
        raise ProgramBenchEvalError(f"{label} must be a boolean")
    return value


def _require_utc(value: Any, *, label: str) -> datetime:
    if type(value) is not datetime:
        raise ProgramBenchEvalError(f"{label} must be a datetime")
    offset = value.utcoffset()
    if offset is None or offset.total_seconds() != 0:
        raise ProgramBenchEvalError(f"{label} must be an aware UTC time")
    return value.astimezone(timezone.utc)


def _utc_text(value: datetime) -> str:
    # Formatted field by field: strftime("%Y") does not zero-pad years below
    # 1000 on every C library, and the text must parse back to the same time.
    moment = value.astimezone(timezone.utc)
    return (
        f"{moment.year:04d}-{moment.month:02d}-{moment.day:02d}T"
        f"{moment.hour:02d}:{moment.minute:02d}:{moment.second:02d}."
        f"{moment.microsecond:06d}Z"
    )


def _parse_utc(value: Any, *, label: str) -> datetime:
    if type(value) is not str or not _UTC_TEXT.fullmatch(value):
        raise ProgramBenchEvalError(f"{label} must be a UTC time text")
    try:
        parsed = datetime.strptime(value, _UTC_FORMAT)
    except ValueError:
        raise ProgramBenchEvalError(f"{label} is not a valid time") from None
    return parsed.replace(tzinfo=timezone.utc)


def _require_reason(value: Any, *, label: str) -> str:
    if (
        type(value) is not str
        or len(value) > _MAX_REASON_LENGTH
        or not _REASON.fullmatch(value)
    ):
        raise ProgramBenchEvalError(
            f"{label} must be 1 to {_MAX_REASON_LENGTH} printable ASCII characters"
        )
    return value


def _require_fields(payload: Any, fields: Iterable[str], *, label: str) -> dict[str, Any]:
    expected = set(fields)
    if type(payload) is not dict:
        raise ProgramBenchEvalError(f"{label} must be an object")
    observed = set(payload)
    if observed != expected:
        raise ProgramBenchEvalError(
            f"{label} fields differ: missing={sorted(expected - observed)!r}, "
            f"unknown={len(observed - expected)}"
        )
    return payload


def _fraction_text(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def is_near(tests_passed: int, tests_counted: int) -> bool:
    """At least 95 percent passed, decided on integers as in ``results.py``."""

    return tests_passed * 20 >= tests_counted * 19


# ---------- the shim line ----------


@dataclass(frozen=True)
class ShimLine:
    """One validated counts line of the evaluator shim."""

    attempt_nonce: str
    iid: str
    arm: str
    archive_sha256: str
    image_digest: str
    programbench_version: str
    hf_revision: str
    shim_sha256: str
    status: str
    harness_failure: str | None
    eval_json_present: bool
    eval_json_sha256: str | None
    top_error_code: str | None
    n_branch_errors: int | None
    n_tests: int | None
    n_passed: int | None
    score: str | None
    resolved: bool | None
    near: bool | None
    executable_hash: str | None

    def __post_init__(self) -> None:
        _require_pattern(self.attempt_nonce, _NONCE, label="attempt_nonce")
        _require_task_id(self.iid, label="iid")
        _require_choice(self.arm, ARMS, label="arm")
        _require_pattern(self.archive_sha256, _SHA256, label="archive_sha256")
        _require_pattern(self.image_digest, _DIGEST, label="image_digest")
        _require_choice(
            self.programbench_version,
            (SUPPORTED_PROGRAMBENCH_VERSION,),
            label="programbench_version",
        )
        _require_pattern(self.hf_revision, _REVISION, label="hf_revision")
        _require_pattern(self.shim_sha256, _SHA256, label="shim_sha256")
        _require_choice(
            self.status, (STATUS_EVALUATED, STATUS_HARNESS_FAILED), label="status"
        )
        _require_bool(self.eval_json_present, label="eval_json_present")
        if self.eval_json_present:
            _require_pattern(self.eval_json_sha256, _SHA256, label="eval_json_sha256")
        elif self.eval_json_sha256 is not None:
            raise ProgramBenchEvalError("eval_json_sha256 needs eval_json_present")
        if self.status == STATUS_EVALUATED:
            self._check_evaluated()
        else:
            self._check_harness_failed()

    def _check_evaluated(self) -> None:
        if self.harness_failure is not None:
            raise ProgramBenchEvalError("an evaluated line carries no harness_failure")
        if not self.eval_json_present:
            raise ProgramBenchEvalError("an evaluated line needs the result-file hash")
        n_tests = _require_int(self.n_tests, label="n_tests", maximum=_MAX_TESTS, minimum=1)
        n_passed = _require_int(self.n_passed, label="n_passed", maximum=_MAX_TESTS)
        if n_passed > n_tests:
            raise ProgramBenchEvalError("n_passed exceeds n_tests")
        _require_int(self.n_branch_errors, label="n_branch_errors", maximum=_MAX_TESTS)
        if self.top_error_code is not None:
            _require_choice(
                self.top_error_code,
                (*TOP_ERROR_CODES, OTHER_ERROR_CODE),
                label="top_error_code",
            )
        if self.executable_hash is not None:
            _require_pattern(self.executable_hash, _SHA256, label="executable_hash")
        if type(self.score) is not str or self.score != f"{n_passed}/{n_tests}":
            raise ProgramBenchEvalError("score must be exactly n_passed/n_tests")
        _require_bool(self.resolved, label="resolved")
        _require_bool(self.near, label="near")
        if self.resolved != (n_passed == n_tests):
            raise ProgramBenchEvalError("resolved disagrees with the counts")
        if self.near != is_near(n_passed, n_tests):
            raise ProgramBenchEvalError("near disagrees with the counts")

    def _check_harness_failed(self) -> None:
        _require_choice(self.harness_failure, HARNESS_FAILURES, label="harness_failure")
        carried = (
            self.top_error_code,
            self.n_branch_errors,
            self.n_tests,
            self.n_passed,
            self.score,
            self.resolved,
            self.near,
            self.executable_hash,
        )
        if any(value is not None for value in carried):
            raise ProgramBenchEvalError("a harness_failed line carries no counts")
        if self.harness_failure == "missing_result" and self.eval_json_present:
            raise ProgramBenchEvalError("missing_result contradicts eval_json_present")

    def to_payload(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in sorted(SHIM_LINE_FIELDS)}

    def to_line(self) -> str:
        return _canonical_bytes(self.to_payload()).decode("ascii")

    @classmethod
    def from_payload(cls, payload: Any) -> ShimLine:
        fields = _require_fields(payload, SHIM_LINE_FIELDS, label="shim line")
        return cls(**fields)


def parse_shim_line(line: str | bytes) -> ShimLine:
    """Parse one line printed by the shim. One trailing newline is allowed.

    The bytes must equal the canonical form of the parsed line, so a line
    altered on its way (whitespace, key order, escapes) is refused rather
    than bound.
    """

    raw = _utf8(line, label="shim line")
    if type(raw) is not bytes:
        raise ProgramBenchEvalError("shim line must be text")
    if raw.endswith(b"\n"):
        raw = raw[:-1]
    if b"\n" in raw or b"\r" in raw:
        raise ProgramBenchEvalError("shim line must be one line")
    parsed = ShimLine.from_payload(_strict_json(raw, label="shim line", limit=_MAX_LINE_BYTES))
    if _canonical_bytes(parsed.to_payload()) != raw + b"\n":
        raise ProgramBenchEvalError("shim line is not in canonical form")
    return parsed


# ---------- attempts ----------


_ATTEMPT_FIELDS = frozenset(
    {
        "schema",
        "nonce",
        "task_id",
        "arm",
        "archive_sha256",
        "image_digest",
        "programbench_version",
        "tests_revision",
        "shim_sha256",
        "issued_at",
    }
)


@dataclass(frozen=True)
class Attempt:
    """One evaluation attempt crucible issued before dispatching an archive."""

    nonce: str
    task_id: str
    arm: str
    archive_sha256: str
    image_digest: str
    programbench_version: str
    tests_revision: str
    shim_sha256: str
    issued_at: datetime

    def __post_init__(self) -> None:
        _require_pattern(self.nonce, _NONCE, label="nonce")
        _require_task_id(self.task_id, label="task_id")
        _require_choice(self.arm, ARMS, label="arm")
        _require_pattern(self.archive_sha256, _SHA256, label="archive_sha256")
        _require_pattern(self.image_digest, _DIGEST, label="image_digest")
        _require_choice(
            self.programbench_version,
            (SUPPORTED_PROGRAMBENCH_VERSION,),
            label="programbench_version",
        )
        _require_pattern(self.tests_revision, _REVISION, label="tests_revision")
        _require_pattern(self.shim_sha256, _SHA256, label="shim_sha256")
        object.__setattr__(self, "issued_at", _require_utc(self.issued_at, label="issued_at"))

    @classmethod
    def issue(
        cls,
        *,
        task_id: str,
        arm: str,
        archive_sha256: str,
        image_digest: str,
        tests_revision: str,
        shim_sha256: str,
        issued_at: datetime,
        programbench_version: str = SUPPORTED_PROGRAMBENCH_VERSION,
        token_hex: Callable[[int], str] = secrets.token_hex,
    ) -> Attempt:
        """A new attempt with a fresh nonce of 32 random bytes."""

        return cls(
            nonce=token_hex(_NONCE_BYTES),
            task_id=task_id,
            arm=arm,
            archive_sha256=archive_sha256,
            image_digest=image_digest,
            programbench_version=programbench_version,
            tests_revision=tests_revision,
            shim_sha256=shim_sha256,
            issued_at=issued_at,
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": ATTEMPT_SCHEMA,
            "nonce": self.nonce,
            "task_id": self.task_id,
            "arm": self.arm,
            "archive_sha256": self.archive_sha256,
            "image_digest": self.image_digest,
            "programbench_version": self.programbench_version,
            "tests_revision": self.tests_revision,
            "shim_sha256": self.shim_sha256,
            "issued_at": _utc_text(self.issued_at),
        }

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.to_payload())

    @classmethod
    def from_payload(cls, payload: Any) -> Attempt:
        fields = _require_fields(payload, _ATTEMPT_FIELDS, label="attempt")
        if fields["schema"] != ATTEMPT_SCHEMA:
            raise ProgramBenchEvalError("attempt schema is unsupported")
        return cls(
            nonce=fields["nonce"],
            task_id=fields["task_id"],
            arm=fields["arm"],
            archive_sha256=fields["archive_sha256"],
            image_digest=fields["image_digest"],
            programbench_version=fields["programbench_version"],
            tests_revision=fields["tests_revision"],
            shim_sha256=fields["shim_sha256"],
            issued_at=_parse_utc(fields["issued_at"], label="issued_at"),
        )


def shim_file_sha256() -> str:
    """sha256 of the shim file shipped in this package.

    The copy run on the evaluating machine must be byte-identical; its lines
    echo this hash.
    """

    path = Path(__file__).with_name("evaluator_shim.py")
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class IngestedLine:
    """A bound line and what it amounts to as a task result."""

    line: ShimLine
    result: ProgramBenchTaskResult

    @property
    def harness_failed(self) -> bool:
        return self.line.status == STATUS_HARNESS_FAILED


def ingest(line: str | bytes | ShimLine, attempt: Attempt) -> IngestedLine:
    """Accept ``line`` only when every binding field equals ``attempt``'s."""

    parsed = line if isinstance(line, ShimLine) else parse_shim_line(line)
    if not isinstance(attempt, Attempt):
        raise ProgramBenchEvalError("ingest needs an issued Attempt")
    bindings = (
        ("attempt_nonce", parsed.attempt_nonce, attempt.nonce),
        ("iid", parsed.iid, attempt.task_id),
        ("arm", parsed.arm, attempt.arm),
        ("archive_sha256", parsed.archive_sha256, attempt.archive_sha256),
        ("image_digest", parsed.image_digest, attempt.image_digest),
        (
            "programbench_version",
            parsed.programbench_version,
            attempt.programbench_version,
        ),
        ("hf_revision", parsed.hf_revision, attempt.tests_revision),
        ("shim_sha256", parsed.shim_sha256, attempt.shim_sha256),
    )
    for name, observed, expected in bindings:
        if observed != expected:
            raise ProgramBenchEvalError(f"line field {name} does not match the attempt")
    if parsed.status == STATUS_EVALUATED:
        assert parsed.n_tests is not None and parsed.n_passed is not None
        result = ProgramBenchTaskResult.evaluated(
            parsed.iid,
            tests_counted=parsed.n_tests,
            tests_passed=parsed.n_passed,
            evaluator_error=parsed.top_error_code or "",
        )
        if result.resolved != parsed.resolved or result.near != parsed.near:
            raise ProgramBenchEvalError("line flags disagree with the result arithmetic")
    else:
        result = ProgramBenchTaskResult.unevaluated(
            parsed.iid, f"{HARNESS_REASON_PREFIX}{parsed.harness_failure}"
        )
    return IngestedLine(line=parsed, result=result)


# ---------- freeze records ----------


_FREEZE_FIELDS = frozenset({"schema", "kind", "frozen_at", "settings_sha256"})


@dataclass(frozen=True)
class FreezeRecord:
    """A frozen settings document: its kind, time and sha256."""

    kind: str
    frozen_at: datetime
    settings_sha256: str

    def __post_init__(self) -> None:
        _require_choice(self.kind, FREEZE_KINDS, label="freeze kind")
        object.__setattr__(self, "frozen_at", _require_utc(self.frozen_at, label="frozen_at"))
        _require_pattern(self.settings_sha256, _SHA256, label="settings_sha256")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": FREEZE_SCHEMA,
            "kind": self.kind,
            "frozen_at": _utc_text(self.frozen_at),
            "settings_sha256": self.settings_sha256,
        }

    @classmethod
    def from_payload(cls, payload: Any) -> FreezeRecord:
        fields = _require_fields(payload, _FREEZE_FIELDS, label="freeze record")
        if fields["schema"] != FREEZE_SCHEMA:
            raise ProgramBenchEvalError("freeze record schema is unsupported")
        return cls(
            kind=fields["kind"],
            frozen_at=_parse_utc(fields["frozen_at"], label="frozen_at"),
            settings_sha256=fields["settings_sha256"],
        )


# ---------- the ledger ----------


_ENTRY_FIELDS = frozenset({"attempt", "repeat_reason", "line", "ingested_at"})
_LEDGER_FIELDS = frozenset({"schema", "roles", "freezes", "entries", "holds"})
_LEDGER_V1_FIELDS = frozenset({"schema", "roles", "freezes", "entries"})
_HOLD_FIELDS = frozenset(
    {"reason", "task_id", "arm", "rule", "integrity_report_sha256", "held_at"}
)


@dataclass(frozen=True)
class HoldEvent:
    """One (task id, arm) pair the integrity checks stopped.

    ``reason`` is ``HELD_REASON`` for a pair stopped before any attempt was
    issued (no ``rule``: the integrity report names its findings) or
    ``REVIEW_HELD_REASON`` for a pair whose evaluated line awaits a human
    decision, with the integrity ``rule`` that raised it. The report's hash
    binds the event to the integrity record it came from.
    """

    reason: str
    task_id: str
    arm: str
    rule: str | None
    integrity_report_sha256: str
    held_at: datetime

    def __post_init__(self) -> None:
        _require_choice(self.reason, HOLD_REASONS, label="hold reason")
        _require_task_id(self.task_id, label="hold task_id")
        _require_choice(self.arm, ARMS, label="hold arm")
        if self.reason == HELD_REASON:
            if self.rule is not None:
                raise ProgramBenchEvalError("a pre-dispatch hold carries no rule")
        else:
            _require_choice(self.rule, tuple(_integrity.RULES), label="review hold rule")
        _require_pattern(
            self.integrity_report_sha256, _SHA256, label="integrity_report_sha256"
        )
        object.__setattr__(self, "held_at", _require_utc(self.held_at, label="held_at"))

    def to_payload(self) -> dict[str, Any]:
        return {
            "reason": self.reason,
            "task_id": self.task_id,
            "arm": self.arm,
            "rule": self.rule,
            "integrity_report_sha256": self.integrity_report_sha256,
            "held_at": _utc_text(self.held_at),
        }

    @classmethod
    def from_payload(cls, payload: Any) -> HoldEvent:
        fields = _require_fields(payload, _HOLD_FIELDS, label="hold event")
        return cls(
            reason=fields["reason"],
            task_id=fields["task_id"],
            arm=fields["arm"],
            rule=fields["rule"],
            integrity_report_sha256=fields["integrity_report_sha256"],
            held_at=_parse_utc(fields["held_at"], label="held_at"),
        )


@dataclass(frozen=True)
class LedgerEntry:
    """One issued attempt and, once ingested, its bound line."""

    attempt: Attempt
    repeat_reason: str | None = None
    ingested: IngestedLine | None = None
    ingested_at: datetime | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt.to_payload(),
            "repeat_reason": self.repeat_reason,
            "line": None if self.ingested is None else self.ingested.line.to_payload(),
            "ingested_at": None if self.ingested_at is None else _utc_text(self.ingested_at),
        }


@dataclass(frozen=True)
class EvaluationLedger:
    """Crucible's record of task roles, freezes, attempts, ingested lines and holds.

    Immutable: each event returns a new ledger. Every event time must be at
    or after the latest recorded event time, and a freeze record or a hold
    strictly after it, so the canonical form replays to the same state.
    """

    roles: tuple[tuple[str, str], ...]
    freezes: tuple[FreezeRecord, ...] = ()
    entries: tuple[LedgerEntry, ...] = ()
    hold_events: tuple[HoldEvent, ...] = ()

    @classmethod
    def create(cls, roles: Mapping[str, str]) -> EvaluationLedger:
        """A ledger for tasks with roles ``development`` (at most one) or ``scored``."""

        if not isinstance(roles, Mapping) or not roles:
            raise ProgramBenchEvalError("the ledger needs at least one task role")
        checked = []
        for task_id, role in roles.items():
            _require_task_id(task_id, label="role task id")
            _require_choice(role, TASK_ROLES, label="task role")
            checked.append((task_id, role))
        checked.sort(key=lambda pair: pair[0].encode("utf-8"))
        if sum(1 for _, role in checked if role == "development") > 1:
            raise ProgramBenchEvalError("at most one task is the development task")
        if sum(1 for _, role in checked if role == "scored") > BENCHMARK_TASKS:
            raise ProgramBenchEvalError("more scored tasks than the benchmark holds")
        return cls(roles=tuple(checked))

    # ----- queries -----

    def role_of(self, task_id: str) -> str:
        for known, role in self.roles:
            if known == task_id:
                return role
        raise ProgramBenchEvalError("task has no role in this ledger")

    @property
    def scored_tasks(self) -> tuple[str, ...]:
        return tuple(task_id for task_id, role in self.roles if role == "scored")

    def freeze(self, kind: str) -> FreezeRecord | None:
        for record in self.freezes:
            if record.kind == kind:
                return record
        return None

    def entry(self, nonce: str) -> LedgerEntry:
        for item in self.entries:
            if item.attempt.nonce == nonce:
                return item
        raise ProgramBenchEvalError("no attempt was issued with this nonce")

    def entries_for(self, task_id: str, arm: str) -> tuple[LedgerEntry, ...]:
        return tuple(
            item
            for item in self.entries
            if item.attempt.task_id == task_id and item.attempt.arm == arm
        )

    def holds(self) -> tuple[tuple[str, str], ...]:
        """Every held (task id, arm) pair, of both kinds, in recording order."""

        return tuple((event.task_id, event.arm) for event in self.hold_events)

    def hold_for(self, task_id: str, arm: str) -> HoldEvent | None:
        """The hold recorded for the pair, if any (at most one per pair)."""

        for event in self.hold_events:
            if event.task_id == task_id and event.arm == arm:
                return event
        return None

    def _latest_event(self) -> datetime | None:
        times = [record.frozen_at for record in self.freezes]
        for item in self.entries:
            times.append(item.attempt.issued_at)
            if item.ingested_at is not None:
                times.append(item.ingested_at)
        times.extend(event.held_at for event in self.hold_events)
        return max(times) if times else None

    def _require_after_latest(self, moment: datetime, *, what: str) -> None:
        latest = self._latest_event()
        if latest is not None and moment <= latest:
            raise ProgramBenchEvalError(f"{what} must be later than every recorded event")

    def _with(
        self,
        *,
        freezes: tuple[FreezeRecord, ...] | None = None,
        entries: tuple[LedgerEntry, ...] | None = None,
        hold_events: tuple[HoldEvent, ...] | None = None,
    ) -> EvaluationLedger:
        return EvaluationLedger(
            roles=self.roles,
            freezes=self.freezes if freezes is None else freezes,
            entries=self.entries if entries is None else entries,
            hold_events=self.hold_events if hold_events is None else hold_events,
        )

    # ----- events -----

    def with_freeze(self, record: FreezeRecord) -> EvaluationLedger:
        """Record a freeze. One per kind; ``cascade`` needs ``selection`` first."""

        if not isinstance(record, FreezeRecord):
            raise ProgramBenchEvalError("a freeze must be a FreezeRecord")
        if self.freeze(record.kind) is not None:
            raise ProgramBenchEvalError(f"a {record.kind} freeze is already recorded")
        if record.kind == "cascade" and self.freeze("selection") is None:
            raise ProgramBenchEvalError("the cascade freeze needs the selection freeze")
        latest = self._latest_event()
        if latest is not None and record.frozen_at <= latest:
            raise ProgramBenchEvalError("a freeze must be later than every recorded event")
        return self._with(freezes=(*self.freezes, record))

    def issue(self, attempt: Attempt, *, repeat_reason: str | None = None) -> EvaluationLedger:
        """Record an attempt before it is dispatched. A held pair is refused."""

        if not isinstance(attempt, Attempt):
            raise ProgramBenchEvalError("issue needs an Attempt")
        if len(self.entries) >= _MAX_ENTRIES:
            raise ProgramBenchEvalError("the ledger is full")
        role = self.role_of(attempt.task_id)
        if self.hold_for(attempt.task_id, attempt.arm) is not None:
            raise ProgramBenchEvalError(
                "this task and arm are held; no attempt may be issued for them"
            )
        if any(item.attempt.nonce == attempt.nonce for item in self.entries):
            raise ProgramBenchEvalError("an attempt with this nonce was already issued")
        latest = self._latest_event()
        if latest is not None and attempt.issued_at < latest:
            raise ProgramBenchEvalError("attempt issued before the latest recorded event")
        if role == "scored":
            for kind in FREEZE_KINDS:
                record = self.freeze(kind)
                if record is None or not record.frozen_at < attempt.issued_at:
                    raise ProgramBenchEvalError(
                        f"a scored task needs a {kind} freeze before the attempt"
                    )
        earlier = self.entries_for(attempt.task_id, attempt.arm)
        if earlier and repeat_reason is None:
            raise ProgramBenchEvalError(
                "a second attempt for this task and arm needs a recorded reason"
            )
        if not earlier and repeat_reason is not None:
            raise ProgramBenchEvalError("a repeat reason is recorded only for a repeat")
        # Strictly later than the earlier ingests, so a replay in time order
        # meets the harness failure before the repeat.
        if any(
            item.ingested is None
            or not item.ingested.harness_failed
            or item.ingested_at is None
            or not item.ingested_at < attempt.issued_at
            for item in earlier
        ):
            raise ProgramBenchEvalError(
                "a repeat follows only an ingested harness failure of every earlier attempt"
            )
        if repeat_reason is not None:
            _require_reason(repeat_reason, label="repeat_reason")
        return self._with(
            entries=(*self.entries, LedgerEntry(attempt=attempt, repeat_reason=repeat_reason)),
        )

    def ingest(
        self, line: str | bytes | ShimLine, *, ingested_at: datetime
    ) -> EvaluationLedger:
        """Bind a shim line to its issued attempt and record it once."""

        moment = _require_utc(ingested_at, label="ingested_at")
        parsed = line if isinstance(line, ShimLine) else parse_shim_line(line)
        index = next(
            (
                position
                for position, item in enumerate(self.entries)
                if item.attempt.nonce == parsed.attempt_nonce
            ),
            None,
        )
        if index is None:
            raise ProgramBenchEvalError("line names a nonce no attempt was issued with")
        current = self.entries[index]
        if current.ingested is not None:
            raise ProgramBenchEvalError("a line was already ingested for this nonce")
        latest = self._latest_event()
        if latest is not None and moment < latest:
            raise ProgramBenchEvalError("ingest time is before the latest recorded event")
        bound = ingest(parsed, current.attempt)
        if (
            current.attempt.arm == REFERENCE_ARM
            and self.role_of(current.attempt.task_id) == "scored"
        ):
            cascade = self.freeze("cascade")
            if cascade is None or not cascade.frozen_at < moment:
                raise ProgramBenchEvalError(
                    "a scored reference-arm line needs a cascade freeze before the ingest"
                )
        updated = LedgerEntry(
            attempt=current.attempt,
            repeat_reason=current.repeat_reason,
            ingested=bound,
            ingested_at=moment,
        )
        entries = (*self.entries[:index], updated, *self.entries[index + 1 :])
        return self._with(entries=entries)

    def hold(
        self,
        *,
        task_id: str,
        arm: str,
        integrity_report_sha256: str,
        held_at: datetime,
    ) -> EvaluationLedger:
        """Record that the integrity checks stopped a pair before dispatch.

        Refused for a task without a role, a pair that already has an issued
        attempt (its archive may have left the host), a pair already held, a
        time not strictly after every recorded event, and a scored task
        before both freezes. Once held, the pair can never be issued an
        attempt.
        """

        moment = _require_utc(held_at, label="held_at")
        _require_task_id(task_id, label="hold task_id")
        role = self.role_of(task_id)
        _require_choice(arm, ARMS, label="hold arm")
        if self.entries_for(task_id, arm):
            raise ProgramBenchEvalError(
                "an attempt was already issued for this task and arm; it cannot be held"
            )
        if self.hold_for(task_id, arm) is not None:
            raise ProgramBenchEvalError("this task and arm are already held")
        self._require_after_latest(moment, what="a hold")
        if role == "scored":
            for kind in FREEZE_KINDS:
                if self.freeze(kind) is None:
                    raise ProgramBenchEvalError(
                        f"a scored task is held only after the {kind} freeze"
                    )
        event = HoldEvent(
            reason=HELD_REASON,
            task_id=task_id,
            arm=arm,
            rule=None,
            integrity_report_sha256=integrity_report_sha256,
            held_at=moment,
        )
        return self._with(hold_events=(*self.hold_events, event))

    def review_hold(
        self,
        *,
        task_id: str,
        arm: str,
        rule: str,
        integrity_report_sha256: str,
        held_at: datetime,
    ) -> EvaluationLedger:
        """Record that a pair's ingested, evaluated line awaits a human decision.

        The line stays in the ledger as evidence; the report counts the pair
        as 0 and flags it. Refused when the pair's latest attempt has no
        ingested line, when that line is a harness failure (it carries no
        counts to hold), when the pair is already held of either kind, when
        ``rule`` is not an integrity rule, and when the time is not strictly
        after every recorded event.
        """

        moment = _require_utc(held_at, label="held_at")
        _require_task_id(task_id, label="review hold task_id")
        self.role_of(task_id)
        _require_choice(arm, ARMS, label="review hold arm")
        entries = self.entries_for(task_id, arm)
        if not entries or entries[-1].ingested is None:
            raise ProgramBenchEvalError(
                "a review hold needs an ingested result for this task and arm"
            )
        if entries[-1].ingested.harness_failed:
            raise ProgramBenchEvalError("a review hold needs an evaluated line, not a harness failure")
        if self.hold_for(task_id, arm) is not None:
            raise ProgramBenchEvalError("this task and arm are already held")
        self._require_after_latest(moment, what="a review hold")
        event = HoldEvent(
            reason=REVIEW_HELD_REASON,
            task_id=task_id,
            arm=arm,
            rule=rule,
            integrity_report_sha256=integrity_report_sha256,
            held_at=moment,
        )
        return self._with(hold_events=(*self.hold_events, event))

    # ----- serialisation -----

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": LEDGER_SCHEMA,
            "roles": [[task_id, role] for task_id, role in self.roles],
            "freezes": [record.to_payload() for record in self.freezes],
            "entries": [item.to_payload() for item in self.entries],
            "holds": [event.to_payload() for event in self.hold_events],
        }

    def _payload_as(self, schema: str) -> dict[str, Any]:
        payload = self.to_payload()
        if schema == LEDGER_SCHEMA_V1:
            if self.hold_events:
                raise ProgramBenchEvalError("a ledger with holds has no first-form payload")
            del payload["holds"]
            payload["schema"] = LEDGER_SCHEMA_V1
        return payload

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.to_payload())

    @classmethod
    def from_payload(cls, payload: Any) -> EvaluationLedger:
        """Rebuild by replaying every event in time order through the checks.

        Reads the current form and the first form, which has no hold events.
        """

        return cls._read_payload(payload)[0]

    @classmethod
    def _read_payload(cls, payload: Any) -> tuple[EvaluationLedger, str]:
        if type(payload) is not dict:
            raise ProgramBenchEvalError("ledger must be an object")
        schema = payload.get("schema")
        if schema == LEDGER_SCHEMA:
            fields = _require_fields(payload, _LEDGER_FIELDS, label="ledger")
            holds_raw = fields["holds"]
        elif schema == LEDGER_SCHEMA_V1:
            fields = _require_fields(payload, _LEDGER_V1_FIELDS, label="ledger")
            holds_raw = []
        else:
            raise ProgramBenchEvalError("ledger schema is unsupported")
        roles_raw, freezes_raw, entries_raw = (
            fields["roles"],
            fields["freezes"],
            fields["entries"],
        )
        if type(roles_raw) is not list or not all(
            type(item) is list and len(item) == 2 for item in roles_raw
        ):
            raise ProgramBenchEvalError("ledger roles must be [task id, role] pairs")
        roles: dict[str, str] = {}
        for task_id, role in roles_raw:
            _require_task_id(task_id, label="role task id")
            _require_choice(role, TASK_ROLES, label="task role")
            if task_id in roles:
                raise ProgramBenchEvalError("ledger roles repeat a task id")
            roles[task_id] = role
        if (
            type(freezes_raw) is not list
            or type(entries_raw) is not list
            or type(holds_raw) is not list
        ):
            raise ProgramBenchEvalError("ledger freezes, entries and holds must be lists")
        if (
            len(entries_raw) > _MAX_ENTRIES
            or len(freezes_raw) > len(FREEZE_KINDS)
            or len(holds_raw) > len(roles) * len(ARMS)
        ):
            raise ProgramBenchEvalError("ledger is oversize")
        # Replay order: time, then event rank, then position. A hold must be
        # strictly later than every event recorded before it, so any event at
        # a hold's time was recorded after it: holds rank first.
        events: list[tuple[datetime, int, int, Any]] = []
        for position, raw in enumerate(holds_raw):
            event = HoldEvent.from_payload(raw)
            events.append((event.held_at, 0, position, event))
        for position, raw in enumerate(freezes_raw):
            record = FreezeRecord.from_payload(raw)
            events.append((record.frozen_at, 1, position, record))
        for position, raw in enumerate(entries_raw):
            entry_fields = _require_fields(raw, _ENTRY_FIELDS, label=f"ledger entry {position}")
            attempt = Attempt.from_payload(entry_fields["attempt"])
            events.append((attempt.issued_at, 2, position, (attempt, entry_fields["repeat_reason"])))
            line_raw, at_raw = entry_fields["line"], entry_fields["ingested_at"]
            if (line_raw is None) != (at_raw is None):
                raise ProgramBenchEvalError(
                    f"ledger entry {position} needs both line and ingested_at or neither"
                )
            if line_raw is not None:
                moment = _parse_utc(at_raw, label=f"ledger entry {position} ingested_at")
                events.append((moment, 3, position, ShimLine.from_payload(line_raw)))
        events.sort(key=lambda event: (event[0], event[1], event[2]))
        ledger = cls.create(roles)
        for moment, kind, _position, value in events:
            if kind == 0:
                ledger = ledger._replay_hold(value)
            elif kind == 1:
                ledger = ledger.with_freeze(value)
            elif kind == 2:
                attempt, reason = value
                ledger = ledger.issue(attempt, repeat_reason=reason)
            else:
                ledger = ledger.ingest(value, ingested_at=moment)
        if ledger._payload_as(schema) != fields:
            raise ProgramBenchEvalError("ledger is not in canonical order")
        return ledger, schema

    def _replay_hold(self, event: HoldEvent) -> EvaluationLedger:
        if event.reason == HELD_REASON:
            return self.hold(
                task_id=event.task_id,
                arm=event.arm,
                integrity_report_sha256=event.integrity_report_sha256,
                held_at=event.held_at,
            )
        assert event.rule is not None
        return self.review_hold(
            task_id=event.task_id,
            arm=event.arm,
            rule=event.rule,
            integrity_report_sha256=event.integrity_report_sha256,
            held_at=event.held_at,
        )

    @classmethod
    def from_bytes(cls, data: bytes) -> EvaluationLedger:
        """Read canonical bytes of either form; ``canonical_bytes`` writes the current form."""

        payload = _strict_json(data, label="ledger", limit=256 * 1024 * 1024)
        ledger, schema = cls._read_payload(payload)
        if _canonical_bytes(ledger._payload_as(schema)) != data:
            raise ProgramBenchEvalError("ledger bytes are not canonical")
        return ledger


# ---------- the suite report ----------


_USAGE_FIELDS = (
    "model_requests",
    "tokens_in",
    "tokens_cached",
    "tokens_out",
    "cost_micro_usd",
    "wall_seconds",
)


@dataclass(frozen=True)
class TaskUsage:
    """Resources one arm spent on one task. Cost in integer micro-USD."""

    model_requests: int
    tokens_in: int
    tokens_cached: int
    tokens_out: int
    cost_micro_usd: int
    wall_seconds: int

    def __post_init__(self) -> None:
        for name in _USAGE_FIELDS:
            _require_int(getattr(self, name), label=name, maximum=_MAX_USAGE)
        if self.tokens_cached > self.tokens_in:
            raise ProgramBenchEvalError("tokens_cached exceeds tokens_in")

    def to_payload(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in _USAGE_FIELDS}

    @classmethod
    def from_payload(cls, payload: Any) -> TaskUsage:
        fields = _require_fields(payload, _USAGE_FIELDS, label="usage")
        return cls(**fields)

    @classmethod
    def total(cls, items: Iterable[TaskUsage]) -> TaskUsage:
        sums = dict.fromkeys(_USAGE_FIELDS, 0)
        for item in items:
            for name in _USAGE_FIELDS:
                sums[name] += getattr(item, name)
        return cls(**sums)


_ROW_FIELDS = frozenset(
    {
        "task_id",
        "arm",
        "status",
        "harness_failure",
        "tests_counted",
        "tests_passed",
        "evaluator_error",
        "resolved",
        "near",
        "pass_rate",
        "held",
        "hold_reason",
        "harness_failed",
        "attempts",
        "usage",
    }
)


@dataclass(frozen=True)
class ReportRow:
    """One task under one arm.

    ``pass_rate`` is the exact rate as ``"<passed>/<counted>"`` for an
    evaluated task and ``"0/1"`` otherwise: a held, review-held,
    harness-failed or unattempted task counts as pass rate 0, not resolved
    and not near, while its status keeps it marked. ``held`` is true for
    both kinds of hold and ``hold_reason`` names which one.

    ``attempts`` is the number of attempts issued for the pair: at least one
    for an evaluated, review-held or harness-failed row (more than one shows a
    re-run after a harness failure), none for a held or unattempted row.
    """

    task_id: str
    arm: str
    status: str
    harness_failure: str | None
    tests_counted: int | None
    tests_passed: int | None
    evaluator_error: str | None
    resolved: bool
    near: bool
    pass_rate: str
    usage: TaskUsage | None
    attempts: int

    def __post_init__(self) -> None:
        _require_task_id(self.task_id, label="row task_id")
        _require_choice(self.arm, ARMS, label="row arm")
        _require_choice(self.status, ROW_STATUSES, label="row status")
        _require_bool(self.resolved, label="row resolved")
        _require_bool(self.near, label="row near")
        if self.usage is not None and not isinstance(self.usage, TaskUsage):
            raise ProgramBenchEvalError("row usage must be TaskUsage")
        attempted = self.status in (ROW_EVALUATED, ROW_REVIEW_HELD, ROW_HARNESS_FAILED)
        _require_int(
            self.attempts,
            label="row attempts",
            maximum=_MAX_ENTRIES if attempted else 0,
            minimum=1 if attempted else 0,
        )
        if self.status == ROW_EVALUATED:
            counted = _require_int(
                self.tests_counted, label="row tests_counted", maximum=_MAX_TESTS, minimum=1
            )
            passed = _require_int(self.tests_passed, label="row tests_passed", maximum=_MAX_TESTS)
            if passed > counted:
                raise ProgramBenchEvalError("row tests_passed exceeds tests_counted")
            if self.harness_failure is not None:
                raise ProgramBenchEvalError("an evaluated row has no harness_failure")
            if self.evaluator_error is not None:
                _require_choice(
                    self.evaluator_error,
                    (*TOP_ERROR_CODES, OTHER_ERROR_CODE),
                    label="row evaluator_error",
                )
            expected_rate = f"{passed}/{counted}"
            expected_resolved = passed == counted
            expected_near = is_near(passed, counted)
        else:
            if (
                self.tests_counted is not None
                or self.tests_passed is not None
                or self.evaluator_error is not None
            ):
                raise ProgramBenchEvalError("an unevaluated row carries no counts")
            if self.status == ROW_HARNESS_FAILED:
                _require_choice(self.harness_failure, HARNESS_FAILURES, label="row harness_failure")
            elif self.harness_failure is not None:
                raise ProgramBenchEvalError("only a harness_failed row has a harness_failure")
            expected_rate, expected_resolved, expected_near = "0/1", False, False
        if self.pass_rate != expected_rate:
            raise ProgramBenchEvalError("row pass_rate disagrees with its counts")
        if self.resolved != expected_resolved or self.near != expected_near:
            raise ProgramBenchEvalError("row flags disagree with its counts")

    @property
    def held(self) -> bool:
        return self.status in (ROW_HELD, ROW_REVIEW_HELD)

    @property
    def hold_reason(self) -> str | None:
        if self.status == ROW_HELD:
            return HELD_REASON
        if self.status == ROW_REVIEW_HELD:
            return REVIEW_HELD_REASON
        return None

    @property
    def harness_failed(self) -> bool:
        return self.status == ROW_HARNESS_FAILED

    @property
    def rate(self) -> Fraction:
        if self.tests_counted is None or self.tests_passed is None:
            return Fraction(0)
        return Fraction(self.tests_passed, self.tests_counted)

    def task_result(self) -> ProgramBenchTaskResult | None:
        """The row as a ``results.py`` record; None for an unattempted task."""

        if self.status == ROW_EVALUATED:
            assert self.tests_counted is not None and self.tests_passed is not None
            return ProgramBenchTaskResult.evaluated(
                self.task_id,
                tests_counted=self.tests_counted,
                tests_passed=self.tests_passed,
                evaluator_error=self.evaluator_error or "",
            )
        hold_reason = self.hold_reason
        if hold_reason is not None:
            return ProgramBenchTaskResult.unevaluated(self.task_id, hold_reason)
        if self.status == ROW_HARNESS_FAILED:
            return ProgramBenchTaskResult.unevaluated(
                self.task_id, f"{HARNESS_REASON_PREFIX}{self.harness_failure}"
            )
        return None

    def to_payload(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "arm": self.arm,
            "status": self.status,
            "harness_failure": self.harness_failure,
            "tests_counted": self.tests_counted,
            "tests_passed": self.tests_passed,
            "evaluator_error": self.evaluator_error,
            "resolved": self.resolved,
            "near": self.near,
            "pass_rate": self.pass_rate,
            "held": self.held,
            "hold_reason": self.hold_reason,
            "harness_failed": self.harness_failed,
            "attempts": self.attempts,
            "usage": None if self.usage is None else self.usage.to_payload(),
        }

    @classmethod
    def from_payload(cls, payload: Any) -> ReportRow:
        fields = _require_fields(payload, _ROW_FIELDS, label="report row")
        row = cls(
            task_id=fields["task_id"],
            arm=fields["arm"],
            status=fields["status"],
            harness_failure=fields["harness_failure"],
            tests_counted=fields["tests_counted"],
            tests_passed=fields["tests_passed"],
            evaluator_error=fields["evaluator_error"],
            resolved=fields["resolved"],
            near=fields["near"],
            pass_rate=fields["pass_rate"],
            usage=None if fields["usage"] is None else TaskUsage.from_payload(fields["usage"]),
            attempts=fields["attempts"],
        )
        if (
            fields["held"] is not row.held
            or fields["harness_failed"] is not row.harness_failed
            or type(fields["hold_reason"]) not in (str, type(None))
            or fields["hold_reason"] != row.hold_reason
        ):
            raise ProgramBenchEvalError("report row flags disagree with its status")
        return row


_SUMMARY_FIELDS = frozenset(
    {
        "arm",
        "tasks_selected",
        "tasks_evaluated",
        "tasks_held",
        "tasks_review_held",
        "tasks_harness_failed",
        "tasks_not_attempted",
        "tasks_resolved",
        "tasks_near",
        "benchmark_tasks",
        "resolved_of_selection",
        "near_of_selection",
        "resolved_of_benchmark",
        "near_of_benchmark",
        "mean_pass_rate",
        "mean_pass_rate_evaluated",
        "usage_total",
    }
)


@dataclass(frozen=True)
class ArmSummary:
    """One arm's pre-registered figures over the selection.

    ``mean_pass_rate`` averages every selected task, with held, review-held,
    harness-failed and unattempted tasks at 0. ``mean_pass_rate_evaluated``
    averages the evaluated tasks only (null when there are none). Shares are
    exact ``"<count>/<denominator>"`` strings over the selection and over the
    benchmark's 200 tasks. ``tasks_held`` counts pairs held before dispatch
    and ``tasks_review_held`` pairs held after ingest; neither is evaluated.
    """

    arm: str
    tasks_selected: int
    tasks_evaluated: int
    tasks_held: int
    tasks_review_held: int
    tasks_harness_failed: int
    tasks_not_attempted: int
    tasks_resolved: int
    tasks_near: int
    mean_pass_rate: str
    mean_pass_rate_evaluated: str | None
    usage_total: TaskUsage

    @classmethod
    def from_rows(cls, arm: str, rows: Iterable[ReportRow]) -> ArmSummary:
        chosen = tuple(row for row in rows if row.arm == arm)
        if not chosen:
            raise ProgramBenchEvalError("an arm summary needs at least one row")
        results = [result for row in chosen if (result := row.task_result()) is not None]
        try:
            suite = score_suite([row.task_id for row in chosen], results)
        except ProgramBenchResultError as exc:
            raise ProgramBenchEvalError("arm rows do not form a suite") from exc
        evaluated = [row.rate for row in chosen if row.status == ROW_EVALUATED]
        total = sum((row.rate for row in chosen), Fraction(0))
        return cls(
            arm=arm,
            tasks_selected=suite.tasks_selected,
            tasks_evaluated=suite.tasks_evaluated,
            tasks_held=sum(1 for row in chosen if row.status == ROW_HELD),
            tasks_review_held=sum(1 for row in chosen if row.status == ROW_REVIEW_HELD),
            tasks_harness_failed=sum(1 for row in chosen if row.harness_failed),
            tasks_not_attempted=sum(1 for row in chosen if row.status == ROW_NOT_ATTEMPTED),
            tasks_resolved=suite.tasks_resolved,
            tasks_near=suite.tasks_near,
            mean_pass_rate=_fraction_text(total / len(chosen)),
            mean_pass_rate_evaluated=(
                _fraction_text(sum(evaluated, Fraction(0)) / len(evaluated))
                if evaluated
                else None
            ),
            usage_total=TaskUsage.total(row.usage for row in chosen if row.usage is not None),
        )

    def to_payload(self) -> dict[str, Any]:
        return {
            "arm": self.arm,
            "tasks_selected": self.tasks_selected,
            "tasks_evaluated": self.tasks_evaluated,
            "tasks_held": self.tasks_held,
            "tasks_review_held": self.tasks_review_held,
            "tasks_harness_failed": self.tasks_harness_failed,
            "tasks_not_attempted": self.tasks_not_attempted,
            "tasks_resolved": self.tasks_resolved,
            "tasks_near": self.tasks_near,
            "benchmark_tasks": BENCHMARK_TASKS,
            "resolved_of_selection": f"{self.tasks_resolved}/{self.tasks_selected}",
            "near_of_selection": f"{self.tasks_near}/{self.tasks_selected}",
            "resolved_of_benchmark": f"{self.tasks_resolved}/{BENCHMARK_TASKS}",
            "near_of_benchmark": f"{self.tasks_near}/{BENCHMARK_TASKS}",
            "mean_pass_rate": self.mean_pass_rate,
            "mean_pass_rate_evaluated": self.mean_pass_rate_evaluated,
            "usage_total": self.usage_total.to_payload(),
        }


_REPORT_FIELDS = frozenset(
    {"schema", "generated_at", "arms", "selection", "rows", "summaries", "terminal"}
)


@dataclass(frozen=True)
class SuiteReport:
    """The paired table: one row per selected task and arm, one summary per arm."""

    generated_at: datetime
    arms: tuple[str, ...]
    selection: tuple[str, ...]
    rows: tuple[ReportRow, ...]
    summaries: tuple[ArmSummary, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "generated_at", _require_utc(self.generated_at, label="generated_at")
        )
        if type(self.arms) is not tuple or type(self.selection) is not tuple:
            raise ProgramBenchEvalError("report arms and selection must be tuples")
        # Element checks come first: a non-string element must be refused
        # before the set comparisons try to hash it.
        for arm in self.arms:
            _require_choice(arm, ARMS, label="report arm")
        if not self.arms or len(set(self.arms)) != len(self.arms):
            raise ProgramBenchEvalError("report arms must be distinct and non-empty")
        if len(self.selection) > BENCHMARK_TASKS:
            raise ProgramBenchEvalError("report selection is larger than the benchmark")
        for task_id in self.selection:
            _require_task_id(task_id, label="selection task id")
        if not self.selection or len(set(self.selection)) != len(self.selection):
            raise ProgramBenchEvalError("report selection must be distinct and non-empty")
        expected_keys = [(arm, task_id) for arm in self.arms for task_id in self.selection]
        if [(row.arm, row.task_id) for row in self.rows] != expected_keys:
            raise ProgramBenchEvalError("report rows must be one per arm and task, in order")
        if any(not isinstance(row, ReportRow) for row in self.rows):
            raise ProgramBenchEvalError("report rows must be ReportRow records")
        expected = tuple(ArmSummary.from_rows(arm, self.rows) for arm in self.arms)
        if self.summaries != expected:
            raise ProgramBenchEvalError("report summaries disagree with the rows")

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": REPORT_SCHEMA,
            "generated_at": _utc_text(self.generated_at),
            "arms": list(self.arms),
            "selection": list(self.selection),
            "rows": [row.to_payload() for row in self.rows],
            "summaries": [summary.to_payload() for summary in self.summaries],
            "terminal": REPORT_TERMINAL,
        }

    def canonical_bytes(self) -> bytes:
        return _canonical_bytes(self.to_payload())

    @classmethod
    def from_payload(cls, payload: Any) -> SuiteReport:
        fields = _require_fields(payload, _REPORT_FIELDS, label="report")
        if fields["schema"] != REPORT_SCHEMA:
            raise ProgramBenchEvalError("report schema is unsupported")
        if fields["terminal"] != REPORT_TERMINAL:
            raise ProgramBenchEvalError("report lacks its terminal marker")
        for name in ("arms", "selection", "rows", "summaries"):
            if type(fields[name]) is not list:
                raise ProgramBenchEvalError(f"report {name} must be a list")
        rows = tuple(ReportRow.from_payload(item) for item in fields["rows"])
        arms = tuple(fields["arms"])
        summaries = tuple(ArmSummary.from_rows(arm, rows) for arm in arms) if rows else ()
        report = cls(
            generated_at=_parse_utc(fields["generated_at"], label="generated_at"),
            arms=arms,
            selection=tuple(fields["selection"]),
            rows=rows,
            summaries=summaries,
        )
        if report.to_payload() != fields:
            raise ProgramBenchEvalError("report summaries or order disagree with the rows")
        return report

    @classmethod
    def from_bytes(cls, data: bytes) -> SuiteReport:
        report = cls.from_payload(_strict_json(data, label="report", limit=64 * 1024 * 1024))
        if report.canonical_bytes() != data:
            raise ProgramBenchEvalError("report bytes are not canonical")
        return report


def build_report(
    ledger: EvaluationLedger,
    *,
    arms: Iterable[str],
    generated_at: datetime,
    usage: Mapping[tuple[str, str], TaskUsage] | None = None,
) -> SuiteReport:
    """Reduce the ledger's scored tasks to the paired report.

    For each arm and scored task the latest issued attempt decides the row:
    its ingested line, evaluated or harness_failed. The ledger admits a later
    attempt only after every earlier one was ingested as harness_failed, and
    the row counts every attempt issued for the pair. Holds are read from the
    ledger's events: a pair held before dispatch has no attempt and its row is
    ``held``; a pair review-held after ingest keeps its line in the ledger but
    its row is ``review_held``. Both count 0 and carry their reason. A pair
    without an attempt or hold is ``not_attempted``. An issued attempt that
    has not been ingested is refused: a report is written once, at the end.
    The development task is never reported.
    """

    if not isinstance(ledger, EvaluationLedger):
        raise ProgramBenchEvalError("build_report needs an EvaluationLedger")
    chosen_arms = tuple(arms)
    selection = ledger.scored_tasks
    if not selection:
        raise ProgramBenchEvalError("the ledger has no scored task")
    usage_map = dict(usage or {})
    for key, value in usage_map.items():
        if (
            type(key) is not tuple
            or len(key) != 2
            or key[0] not in selection
            or key[1] not in chosen_arms
        ):
            raise ProgramBenchEvalError("usage is keyed by a scored (task id, arm) pair")
        if not isinstance(value, TaskUsage):
            raise ProgramBenchEvalError("usage values must be TaskUsage")
    rows: list[ReportRow] = []
    for arm in chosen_arms:
        _require_choice(arm, ARMS, label="report arm")
        for task_id in selection:
            entries = ledger.entries_for(task_id, arm)
            spent = usage_map.get((task_id, arm))
            hold = ledger.hold_for(task_id, arm)
            if hold is not None and hold.reason == HELD_REASON:
                # The ledger refuses this; checked again because the row
                # would otherwise hide an archive that left the host.
                if entries:
                    raise ProgramBenchEvalError("a held task must never reach the evaluator")
                rows.append(_unevaluated_row(task_id, arm, ROW_HELD, None, spent, 0))
                continue
            if not entries:
                rows.append(_unevaluated_row(task_id, arm, ROW_NOT_ATTEMPTED, None, spent, 0))
                continue
            latest = entries[-1]
            if latest.ingested is None:
                raise ProgramBenchEvalError("an issued attempt has not been ingested")
            line = latest.ingested.line
            if hold is not None:
                if line.status != STATUS_EVALUATED:
                    raise ProgramBenchEvalError("a review hold must follow an evaluated line")
                rows.append(
                    _unevaluated_row(task_id, arm, ROW_REVIEW_HELD, None, spent, len(entries))
                )
                continue
            if line.status == STATUS_HARNESS_FAILED:
                rows.append(
                    _unevaluated_row(
                        task_id,
                        arm,
                        ROW_HARNESS_FAILED,
                        line.harness_failure,
                        spent,
                        len(entries),
                    )
                )
                continue
            assert line.n_tests is not None and line.n_passed is not None
            rows.append(
                ReportRow(
                    task_id=task_id,
                    arm=arm,
                    status=ROW_EVALUATED,
                    harness_failure=None,
                    tests_counted=line.n_tests,
                    tests_passed=line.n_passed,
                    evaluator_error=line.top_error_code,
                    resolved=line.n_passed == line.n_tests,
                    near=is_near(line.n_passed, line.n_tests),
                    pass_rate=f"{line.n_passed}/{line.n_tests}",
                    usage=spent,
                    attempts=len(entries),
                )
            )
    frozen_rows = tuple(rows)
    return SuiteReport(
        generated_at=generated_at,
        arms=chosen_arms,
        selection=selection,
        rows=frozen_rows,
        summaries=tuple(ArmSummary.from_rows(arm, frozen_rows) for arm in chosen_arms),
    )


def _unevaluated_row(
    task_id: str,
    arm: str,
    status: str,
    failure: str | None,
    spent: TaskUsage | None,
    attempts: int,
) -> ReportRow:
    return ReportRow(
        task_id=task_id,
        arm=arm,
        status=status,
        harness_failure=failure,
        tests_counted=None,
        tests_passed=None,
        evaluator_error=None,
        resolved=False,
        near=False,
        pass_rate="0/1",
        usage=spent,
        attempts=attempts,
    )


def write_report(path: Path, report: SuiteReport) -> None:
    """Write the report once: a temporary file, ``fsync``, then a hard link.

    The link fails if ``path`` exists, so a report is never overwritten and a
    reader never sees a partial file.
    """

    if not isinstance(report, SuiteReport):
        raise ProgramBenchEvalError("write_report needs a SuiteReport")
    target = Path(path)
    data = report.canonical_bytes()
    if os.path.lexists(target):
        raise ProgramBenchEvalError("the report file already exists")
    temporary = target.with_name(f".{target.name}.{secrets.token_hex(8)}.partial")
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_BINARY", 0)
    )
    descriptor = os.open(temporary, flags, 0o600)
    try:
        try:
            view = memoryview(data)
            while view:
                written = os.write(descriptor, view)
                view = view[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        try:
            os.link(temporary, target)
        except FileExistsError:
            raise ProgramBenchEvalError("the report file already exists") from None
    finally:
        os.unlink(temporary)
    if hasattr(os, "O_DIRECTORY"):
        directory = os.open(target.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


__all__ = [
    "ARMS",
    "ATTEMPT_SCHEMA",
    "FREEZE_KINDS",
    "HARNESS_FAILURES",
    "HELD_REASON",
    "HOLD_REASONS",
    "LEDGER_SCHEMA",
    "LEDGER_SCHEMA_V1",
    "OTHER_ERROR_CODE",
    "REPORT_SCHEMA",
    "REPORT_TERMINAL",
    "REVIEW_HELD_REASON",
    "ROW_STATUSES",
    "SHIM_LINE_FIELDS",
    "SUPPORTED_PROGRAMBENCH_VERSION",
    "TASK_ROLES",
    "TOP_ERROR_CODES",
    "ArmSummary",
    "Attempt",
    "EvaluationLedger",
    "FreezeRecord",
    "HoldEvent",
    "IngestedLine",
    "LedgerEntry",
    "ProgramBenchEvalError",
    "ReportRow",
    "ShimLine",
    "SuiteReport",
    "TaskUsage",
    "build_report",
    "ingest",
    "is_near",
    "parse_shim_line",
    "shim_file_sha256",
    "write_report",
]
