# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Records, ledger, lifecycle and resume for the ProgramBench workflow.

This module holds every durable record the ProgramBench workflow writes and
every rule that reads them back:

- Per-task Corpus records. Each record is one ``Corpus.commit``: a content
  artifact and a JSON envelope (``put_artifact`` with a fixed kind), one
  ``Measurement`` whose ``raw_output_ref`` is the envelope and whose
  ``execution`` is a full ``ExecutionContext``, and one lifecycle event made
  by the commit's factory. Bench ids are ``programbench/<task key>/<name>``;
  the task key is a hash prefix, so no dataset string becomes a path or a
  record name.
- The evaluation ledger (``products/programbench/eval.py``) persisted as its
  canonical bytes under ``<spec root>/programbench_ledger/``. It is created
  once, every change is made under an exclusive lock after a fresh read, and
  each written version is also stored as an artifact of the workspace Corpus.
  The ledger is the authority for "this task and arm were dispatched or
  held": an attempt is written to it before anything leaves the host.
- Hold or issue at the end of a task, the dispatch bundle handed to the
  external evaluator, and the ingest of the evaluator's counts line (with the
  executable-hash comparison and, on a differing hash, a review hold).
- The freeze and report bodies of the command's other modes.
- The lifecycle JSONL (one row per attempt, written when the attempt starts
  and again when it ends), the heartbeat file of a running attempt, the
  checkpoint fingerprint, and the resume rules that combine them.

Every check fails closed: a record, row or file that does not validate is a
refusal, never a default. Nothing here calls a model or runs a container.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import socket
import stat
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Protocol, cast

from assay import ExecutionContext, LifecycleEvent, Measurement, Spec
from assay.corpus.store import Corpus

from crucible import __version__ as _CRUCIBLE_VERSION
from crucible.common.benchmark_runtime import (
    TaskLeaseBusy,
    canonical_fingerprint,
    file_digest,
    file_set_fingerprint,
    task_execution_lease,
)
from crucible.common.task_deadline import (
    TaskDeadline,
    TaskDeadlineExpired,
    TaskDeadlineSpec,
    remaining_spec,
)
from crucible.products.programbench import eval as pb_eval
from crucible.products.programbench import integrity as pb_integrity
from crucible.products.programbench import submission as pb_submission
from crucible.products.programbench.dataset import (
    SELECTION_SCHEMA,
    ProgramBenchCorpus,
    ProgramBenchSelection,
    ProgramBenchTask,
    load_corpus,
    select_tasks,
    task_identifiers_in_text,
)
from crucible.products.programbench.results import ProgramBenchTaskResult
from crucible.products.programbench.tree import TreeCopyRefused
from crucible.workflows import _outcome
from crucible.workflows import _programbench_signals as signals
from crucible.workflows._run import write_atomic_bytes


class ProgramBenchRecordError(ValueError):
    """Raised when a record, a ledger file, a lifecycle row or an input is refused."""


class LedgerError(ProgramBenchRecordError):
    """Raised when the ledger file is missing, unreadable or inconsistent."""


# ---------- layout ----------

WORKFLOW_ARMS = ("B", "C", "dryrun")
"""The arms this workflow runs. Arm ``A`` and the null arm are not built here."""

INSTANCES_DIR = "programbench_instances"
"""``<spec root>/programbench_instances/<arm>/<task key>/corpus`` is a task's Corpus."""

LEDGER_DIR = "programbench_ledger"
LEDGER_FILE_NAME = "ledger.json"
LEDGER_LOCK_NAME = ".lock"
MAX_LEDGER_BYTES = 256 * 1024 * 1024

TASK_KEY_LENGTH = 16
MAX_LINE_BYTES = 8192
MAX_SETTINGS_BYTES = 1024 * 1024
MAX_SELECTION_BYTES = 1024 * 1024
MAX_USAGE_BYTES = 4 * 1024 * 1024
MAX_LIFECYCLE_BYTES = 64 * 1024 * 1024
MAX_HEARTBEAT_BYTES = 4096
MAX_ENVELOPE_BYTES = 4 * 1024 * 1024
MAX_REASON_LENGTH = 200

RECORD_SCHEMA = "crucible.programbench.record.v1"
LIFECYCLE_SCHEMA = "crucible.programbench.lifecycle.v1"
USAGE_SCHEMA = "crucible.programbench.usage.v1"

HEARTBEAT_NAME = "heartbeat.json"
HEARTBEAT_INTERVAL_SECONDS = 60.0
HEARTBEAT_GRACE_SECONDS = 60.0
"""A crashed attempt is charged its last heartbeat plus this much: the
heartbeat is written every ``HEARTBEAT_INTERVAL_SECONDS``, so at most that much
of the attempt's time is unrecorded."""

DISPATCH_DIR_NAME = "dispatch"
DISPATCH_ARCHIVE_NAME = pb_submission.SUBMISSION_ARCHIVE_NAME
DISPATCH_ATTEMPT_NAME = "attempt.json"
DISPATCH_ARGV_NAME = "shim-argv.json"
DISPATCH_IMAGE_NAME = "task-image.json"
SHIM_TIMEOUT_SECONDS = 3600
# The evaluating host's absolute paths are not known here; the operator
# replaces these three strings there before running the shim.
ARCHIVE_PLACEHOLDER = "${PROGRAMBENCH_ARCHIVE}"
QUARANTINE_PLACEHOLDER = "${PROGRAMBENCH_QUARANTINE}"
EVALUATOR_LEDGER_PLACEHOLDER = "${PROGRAMBENCH_EVALUATOR_LEDGER}"

# Artifact kinds are path components below ``artifacts/`` and are never
# sanitised by the store, so only these fixed constants are used.
KIND_REFERENCE_IMAGE = "pb_reference_image"
KIND_OBSERVATIONS = "pb_observations"
KIND_EXPLORER = "pb_explorer_response"
KIND_GATE = "pb_gate"
KIND_SUBMISSION = "pb_submission"
KIND_INTEGRITY = "pb_integrity"
KIND_ATTEMPT = "pb_attempt"
KIND_HOLD = "pb_hold"
KIND_COUNTS_LINE = "pb_counts_line"
KIND_LEDGER = "pb_ledger"
KIND_SETTINGS = "pb_settings"
RECORD_KINDS = frozenset(
    {
        KIND_REFERENCE_IMAGE,
        KIND_OBSERVATIONS,
        KIND_EXPLORER,
        KIND_GATE,
        KIND_SUBMISSION,
        KIND_INTEGRITY,
        KIND_ATTEMPT,
        KIND_HOLD,
        KIND_COUNTS_LINE,
    }
)

LIFECYCLE_SETUP = "programbench_setup"
LIFECYCLE_OBSERVED = "programbench_observed"
LIFECYCLE_EXPLORED = "programbench_explored"
LIFECYCLE_GATED = "programbench_gated"
LIFECYCLE_DISPATCHED = "programbench_dispatched"
LIFECYCLE_EVALUATED = "programbench_evaluated"
LIFECYCLE_ABANDONED = "abandoned"
LIFECYCLE_KINDS = frozenset(
    {
        LIFECYCLE_SETUP,
        LIFECYCLE_OBSERVED,
        LIFECYCLE_EXPLORED,
        LIFECYCLE_GATED,
        LIFECYCLE_DISPATCHED,
        LIFECYCLE_EVALUATED,
        LIFECYCLE_ABANDONED,
    }
)

# ---------- task statuses ----------

STATUS_RUNNING = "running"
STATUS_SUBMITTED = "submitted"
STATUS_INTEGRITY_HELD = "integrity_held"
STATUS_NO_CANDIDATE = "no_candidate"
STATUS_DEADLINE_EXPIRED = "task_deadline_expired"
STATUS_BUDGET_EXHAUSTED = "budget_exhausted"
STATUS_STORAGE_EXCEEDED = "storage_quota_exceeded"
STATUS_CASCADE_ERROR = "cascade_error"
STATUS_SETUP_FAILED = "setup_failed"
STATUS_STORAGE_UNAVAILABLE = "storage_quota_unavailable"
STATUS_LEASE_BUSY = "task_lease_busy"
STATUS_CLEANUP_FAILED = "cleanup_failed"
STATUS_INTERRUPTED = "task_interrupted"

TASK_STATUSES = frozenset(
    {
        STATUS_SUBMITTED,
        STATUS_INTEGRITY_HELD,
        STATUS_NO_CANDIDATE,
        STATUS_DEADLINE_EXPIRED,
        STATUS_BUDGET_EXHAUSTED,
        STATUS_STORAGE_EXCEEDED,
        STATUS_CASCADE_ERROR,
        STATUS_SETUP_FAILED,
        STATUS_STORAGE_UNAVAILABLE,
        STATUS_LEASE_BUSY,
        STATUS_CLEANUP_FAILED,
        STATUS_INTERRUPTED,
    }
)
REUSABLE_TASK_STATUSES = frozenset(
    {
        STATUS_SUBMITTED,
        STATUS_INTEGRITY_HELD,
        STATUS_NO_CANDIDATE,
        STATUS_DEADLINE_EXPIRED,
        STATUS_BUDGET_EXHAUSTED,
        STATUS_STORAGE_EXCEEDED,
        # The task's result stands; only the host needs attention.
        STATUS_CLEANUP_FAILED,
    }
)
"""A latest row with one of these statuses is kept on resume, never rerun."""
RETRYABLE_TASK_STATUSES = frozenset(
    {STATUS_SETUP_FAILED, STATUS_STORAGE_UNAVAILABLE, STATUS_LEASE_BUSY}
)
"""Statuses reached before any model call: rerun on resume."""
RERUN_REASON_STATUSES = frozenset({STATUS_CASCADE_ERROR, STATUS_INTERRUPTED})
"""Statuses rerun only when the operator records a rerun reason. An
interrupted attempt is one of them even when the interrupt came before any
model call: like a crashed attempt, it may have paid for a call whose cost is
unknown, and only the operator can say it may run again."""
_RERUN_REASON_SKIP_MESSAGES = {
    STATUS_CASCADE_ERROR: "a cascade_error reruns only with a rerun reason",
    STATUS_INTERRUPTED: "an interrupted attempt reruns only with a rerun reason",
}

INGESTED_STATUS = "programbench_ingested"
INGEST_REFUSED_STATUS = "programbench_ingest_refused"
FREEZE_RECORDED_STATUS = "programbench_freeze_recorded"
REPORT_WRITTEN_STATUS = "programbench_report_written"

PRICING_IDENTITY_UNBOUND = (
    "the task fingerprint binds no pricing identity: the DeepSWE pricing "
    "identity covers DeepSWE's own role set (breach roles, no explorer role), "
    "so it cannot be reused unchanged for this workflow's roles"
)
"""Why ``pricing_identity`` is ``None`` in the run settings, in every task
fingerprint and in the outcome of a report run."""

CRUCIBLE_SOURCE_PATTERNS = (
    "workflows/_programbench_*.py",
    "workflows/programbench.py",
    "workflows/deepswe.py",
    "workflows/architect.py",
    "workflows/tier.py",
    "workflows/_build_verify.py",
    "workflows/_backends.py",
    "workflows/_development_budget.py",
    "workflows/_mutation_journal.py",
    "products/deepswe/mutation_settlement.py",
    "products/deepswe/instance_container.py",
    "products/deepswe/git_safety.py",
    "products/deepswe/rust_toolchain.py",
    "products/programbench/**/*.py",
    "common/runners/container_exec.py",
    "common/task_deadline.py",
)
"""Crucible source files whose content binds a task checkpoint, relative to
the package root. Only ``.py`` files are matched, so compiled caches never
change the fingerprint."""

_SHA256_HEX = re.compile(r"[0-9a-f]{64}\Z")
_CONTENT_REF = re.compile(r"sha256:[0-9a-f]{64}\Z")
_PINNED_REFERENCE = re.compile(r"([^@\s]+)@(sha256:[0-9a-f]{64})\Z")
_TASK_ID = re.compile(
    r"[a-z0-9]+(?:[._-][a-z0-9]+)*__[a-z0-9]+(?:[._-][a-z0-9]+)*\.[0-9a-f]{7}\Z"
)
_TASK_KEY = re.compile(r"[0-9a-f]{16}\Z")
_ATTEMPT_ID = re.compile(r"[0-9a-f]{32}\Z")
_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,199}\Z")
_RECORD_NAME = re.compile(r"[a-z_]+(?:/[a-z0-9-]+)?\Z")
_REASON = re.compile(r"[\x20-\x7e]+\Z")
_UTC_TEXT = re.compile(
    r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z\Z"
)


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def utc_text(moment: datetime) -> str:
    """An aware time as ``YYYY-MM-DDTHH:MM:SS.ffffffZ`` (the ledger's form)."""

    if not isinstance(moment, datetime) or moment.utcoffset() is None:
        raise ProgramBenchRecordError("a recorded time must be timezone-aware")
    value = moment.astimezone(timezone.utc)
    return (
        f"{value.year:04d}-{value.month:02d}-{value.day:02d}T"
        f"{value.hour:02d}:{value.minute:02d}:{value.second:02d}."
        f"{value.microsecond:06d}Z"
    )


def _parse_utc_text(value: object, *, label: str) -> datetime:
    if type(value) is not str or not _UTC_TEXT.fullmatch(value):
        raise ProgramBenchRecordError(f"{label} must be a UTC time text")
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%fZ")
    except ValueError:
        raise ProgramBenchRecordError(f"{label} is not a valid time") from None
    return parsed.replace(tzinfo=timezone.utc)


def _canonical_json(payload: object) -> bytes:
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


def strict_json(data: bytes, *, label: str) -> Any:
    """Parse UTF-8 JSON refusing repeated keys and non-finite numbers."""

    if type(data) is not bytes:
        raise ProgramBenchRecordError(f"{label} must be bytes")
    try:
        return json.loads(
            data.decode("utf-8", errors="strict"),
            object_pairs_hook=_strict_pairs,
            parse_constant=_reject_constant,
        )
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise ProgramBenchRecordError(f"{label} is not strict JSON") from None


def _check_reason(value: object, *, label: str) -> str:
    if (
        type(value) is not str
        or len(value) > MAX_REASON_LENGTH
        or not _REASON.fullmatch(value)
    ):
        raise ProgramBenchRecordError(
            f"{label} must be 1 to {MAX_REASON_LENGTH} printable ASCII characters"
        )
    return value


def _check_arm(arm: object) -> str:
    if type(arm) is not str or arm not in WORKFLOW_ARMS:
        raise ProgramBenchRecordError(f"arm must be one of {list(WORKFLOW_ARMS)!r}")
    return arm


def _finite_non_negative(value: object, *, label: str) -> float:
    if type(value) not in (int, float):
        raise ProgramBenchRecordError(f"{label} must be a number")
    number = float(value)  # type: ignore[arg-type]
    if not math.isfinite(number) or number < 0:
        raise ProgramBenchRecordError(f"{label} must be finite and not negative")
    return number


def task_key(task_id: str) -> str:
    """The first 16 hex digits of the task id's canonical fingerprint.

    Used for every directory and record name of a task, so no dataset string
    becomes a path component or a record key.
    """

    if type(task_id) is not str or not task_id:
        raise ProgramBenchRecordError("task id must be a non-empty string")
    return canonical_fingerprint(task_id).split(":", 1)[1][:TASK_KEY_LENGTH]


def _check_task_key(value: object) -> str:
    if type(value) is not str or not _TASK_KEY.fullmatch(value):
        raise ProgramBenchRecordError("task key must be 16 lowercase hex digits")
    return value


def task_corpus_dir(spec_root: Path, arm: str, key: str) -> Path:
    """The per-task Corpus directory of ``key`` under ``arm``."""

    return Path(spec_root) / INSTANCES_DIR / _check_arm(arm) / _check_task_key(key) / "corpus"


def task_evidence_dir(run_dir: Path, key: str) -> Path:
    """``<run dir>/tasks/<task key>/evidence``: the unleased evidence directory."""

    return Path(run_dir) / "tasks" / _check_task_key(key) / "evidence"


def split_pinned_reference(reference: str) -> tuple[str, str]:
    """Split ``repo@sha256:<64 hex>`` into the repository and the bare digest.

    Exactly one ``@sha256:`` suffix is accepted; anything else is refused.
    """

    if type(reference) is not str or reference.count("@") != 1:
        raise ProgramBenchRecordError("an image reference needs exactly one @sha256 digest")
    match = _PINNED_REFERENCE.fullmatch(reference)
    if match is None:
        raise ProgramBenchRecordError("an image reference needs exactly one @sha256 digest")
    return match.group(1), match.group(2)


def read_bounded(path: Path, *, limit: int) -> bytes:
    """Read a regular file of at most ``limit`` bytes without following a link.

    ``FileNotFoundError`` propagates; any other refusal is a
    ``ProgramBenchRecordError``.
    """

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(Path(path), flags)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise ProgramBenchRecordError(f"file cannot be opened: {exc.strerror}") from None
    try:
        status = os.fstat(descriptor)
        if not stat.S_ISREG(status.st_mode):
            raise ProgramBenchRecordError("file is not a regular file")
        if status.st_size > limit:
            raise ProgramBenchRecordError(f"file is larger than {limit} bytes")
        chunks: list[bytes] = []
        remaining = limit + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(remaining, 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        data = b"".join(chunks)
    finally:
        os.close(descriptor)
    if len(data) > limit:
        raise ProgramBenchRecordError(f"file is larger than {limit} bytes")
    return data


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    except OSError:
        # Not every filesystem supports fsync on a directory handle.
        pass
    finally:
        os.close(descriptor)


def _write_new_file(path: Path, data: bytes) -> None:
    """Write ``path`` once: a synced temporary file hard-linked to the name.

    The link fails when the name exists, so an existing file is never
    replaced and a reader never sees a partial one.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(8)}.partial")
    descriptor = os.open(
        temporary,
        os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_CLOEXEC", 0),
        0o600,
    )
    try:
        try:
            view = memoryview(data)
            while view:
                written = os.write(descriptor, view)
                view = view[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    _fsync_directory(path.parent)


@contextlib.contextmanager
def _exclusive_lock(lock_path: Path) -> Iterator[None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(
        lock_path,
        os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0),
        0o600,
    )
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


# ---------- per-task Corpus records ----------


@dataclasses.dataclass(frozen=True)
class RecordStamp:
    """What every record of one task attempt carries besides its content.

    ``config_hash`` is the attempt's checkpoint fingerprint; ``run_id`` the
    name of the outer run directory. The execution context is built from
    these at each commit, with ``cwd`` set to the fixed marker ``"run"`` so
    no host path enters a record.
    """

    task_key: str
    config_hash: str
    run_id: str | None
    backend: str | None = None
    model: str | None = None
    recipe_commit: str | None = None
    machine: str | None = None
    clock: Callable[[], datetime] = dataclasses.field(default=_utc_now, compare=False)

    def __post_init__(self) -> None:
        _check_task_key(self.task_key)
        if type(self.config_hash) is not str or not self.config_hash:
            raise ProgramBenchRecordError("config_hash must be a non-empty string")
        if self.run_id is not None and (
            type(self.run_id) is not str or not _RUN_ID.fullmatch(self.run_id)
        ):
            raise ProgramBenchRecordError("run_id must be a run directory name")

    def execution(self) -> ExecutionContext:
        moment = self.clock()
        if not isinstance(moment, datetime) or moment.utcoffset() is None:
            raise ProgramBenchRecordError("the record clock must return an aware time")
        return execution_context(
            timestamp=moment,
            run_id=self.run_id,
            backend=self.backend,
            model=self.model,
            recipe_commit=self.recipe_commit,
            machine=self.machine,
        )


def execution_context(
    *,
    timestamp: datetime,
    run_id: str | None,
    backend: str | None = None,
    model: str | None = None,
    recipe_commit: str | None = None,
    machine: str | None = None,
) -> ExecutionContext:
    """The ``ExecutionContext`` every ProgramBench record carries."""

    if not isinstance(timestamp, datetime) or timestamp.utcoffset() is None:
        raise ProgramBenchRecordError("an execution timestamp must be timezone-aware")
    return ExecutionContext(
        timestamp=timestamp.astimezone(timezone.utc).isoformat(timespec="microseconds"),
        machine=machine if machine is not None else socket.gethostname(),
        cwd="run",
        toolchain={"crucible": _CRUCIBLE_VERSION},
        backend=backend,
        model=model,
        recipe="programbench",
        recipe_commit=recipe_commit,
        gpu_model=None,
        run_id=run_id,
    )


@dataclasses.dataclass(frozen=True)
class RecordRefs:
    """What one record commit published."""

    name: str
    content_ref: str
    envelope_ref: str
    measurement_ref: str
    lifecycle_ref: str
    spec_version: int

    def to_payload(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class StoredRecord:
    """A record read back: its envelope metadata and its content bytes."""

    name: str
    meta: dict[str, Any]
    content: bytes
    measurement_ref: str


def bench_id(key: str, name: str) -> str:
    """``programbench/<task key>/<name>``."""

    if type(name) is not str or not _RECORD_NAME.fullmatch(name):
        raise ProgramBenchRecordError("record name is outside the fixed forms")
    return f"programbench/{_check_task_key(key)}/{name}"


def round_name(prefix: str, round_number: int) -> str:
    """``<prefix>/round-NNNN``: the seed batch is round 1, exploration round n is n + 1."""

    if prefix not in ("observations", "explorer"):
        raise ProgramBenchRecordError("round records are observations or explorer")
    if type(round_number) is not int or not 1 <= round_number <= 9999:
        raise ProgramBenchRecordError("round number must be from 1 to 9999")
    return f"{prefix}/round-{round_number:04d}"


def commit_task_record(
    corpus: Corpus,
    stamp: RecordStamp,
    *,
    name: str,
    kind: str,
    content: bytes,
    meta: Mapping[str, Any],
    values: Mapping[str, float],
    lifecycle_kind: str,
) -> RecordRefs:
    """Commit one record: content and envelope artifacts, a Measurement and a
    lifecycle event in one ``Corpus.commit``.

    The Measurement's ``commit`` is the Spec version the record was made
    against, its ``config_hash`` the stamp's fingerprint, its ``values`` the
    given floats.
    """

    identity = bench_id(stamp.task_key, name)
    if kind not in RECORD_KINDS:
        raise ProgramBenchRecordError("artifact kind is outside the fixed set")
    if lifecycle_kind not in LIFECYCLE_KINDS:
        raise ProgramBenchRecordError("lifecycle kind is outside the fixed set")
    if type(content) is not bytes:
        raise ProgramBenchRecordError("record content must be bytes")
    checked: dict[str, float] = {}
    for label, number in values.items():
        if type(label) is not str or type(number) not in (int, float):
            raise ProgramBenchRecordError("measurement values must be numbers")
        value = float(number)
        if not math.isfinite(value):
            raise ProgramBenchRecordError("measurement values must be finite")
        checked[label] = value
    latest = corpus.latest_spec()
    if latest is None:
        raise ProgramBenchRecordError("the task Corpus has no Spec")
    content_ref = str(corpus.put_artifact(content, kind=kind, name_hint=f"{kind}.bin"))
    envelope = {
        "schema": RECORD_SCHEMA,
        "record": name,
        "content_ref": content_ref,
        "content_bytes": len(content),
        "meta": dict(meta),
    }
    envelope_bytes = _canonical_json(envelope)
    if len(envelope_bytes) > MAX_ENVELOPE_BYTES:
        raise ProgramBenchRecordError("record metadata is too large")
    envelope_ref = corpus.put_artifact(envelope_bytes, kind=kind, name_hint=f"{kind}.json")
    execution = stamp.execution()
    measurement = Measurement(
        bench_id=identity,
        commit=str(latest.version),
        config_hash=stamp.config_hash,
        values=checked,
        raw_output_ref=envelope_ref,
        execution=execution,
    )
    committed = corpus.commit(
        measurements=(measurement,),
        lifecycle_event_factory=lambda version: LifecycleEvent(
            kind=lifecycle_kind,
            reason=f"programbench record {name}",
            affected_versions=(version,),
            execution=execution,
        ),
    )
    return RecordRefs(
        name=name,
        content_ref=content_ref,
        envelope_ref=str(envelope_ref),
        measurement_ref=str(committed.refs.measurement_refs[0]),
        lifecycle_ref=str(committed.refs.lifecycle_event_refs[0]),
        spec_version=committed.spec.version,
    )


def read_task_record(
    corpus: Corpus, *, key: str, name: str, max_content_bytes: int
) -> StoredRecord | None:
    """The latest record ``name`` of the task, in the latest Spec's order."""

    identity = bench_id(key, name)
    latest = corpus.latest_spec()
    if latest is None or not latest.measurement_refs:
        return None
    found: Measurement | None = None
    found_ref = ""
    for ref in latest.measurement_refs:
        measurement = corpus.get_measurement(ref)
        if measurement is not None and measurement.bench_id == identity:
            found, found_ref = measurement, str(ref)
    if found is None:
        return None
    envelope = strict_json(
        corpus.get_artifact_bounded(found.raw_output_ref, max_bytes=MAX_ENVELOPE_BYTES),
        label="record envelope",
    )
    if (
        type(envelope) is not dict
        or set(envelope) != {"schema", "record", "content_ref", "content_bytes", "meta"}
        or envelope["schema"] != RECORD_SCHEMA
        or envelope["record"] != name
        or type(envelope["content_ref"]) is not str
        or not _CONTENT_REF.fullmatch(envelope["content_ref"])
        or type(envelope["meta"]) is not dict
        or type(envelope["content_bytes"]) is not int
    ):
        raise ProgramBenchRecordError("record envelope is malformed")
    if envelope["content_bytes"] > max_content_bytes:
        raise ProgramBenchRecordError("record content is larger than allowed")
    content = corpus.get_artifact_bounded(envelope["content_ref"], max_bytes=max_content_bytes)
    if len(content) != envelope["content_bytes"]:
        raise ProgramBenchRecordError("record content size disagrees with its envelope")
    return StoredRecord(
        name=name, meta=envelope["meta"], content=content, measurement_ref=found_ref
    )


def _prepare_task_corpus(
    corpus_dir: Path, spec: Spec, *, task: ProgramBenchTask | None = None
) -> Corpus:
    """Open the per-task Corpus, publishing ``spec`` as v0 when it is empty.

    An existing lineage must carry the same project context, intent,
    constraints, done criteria and plan policy, else the task's stable
    directory would reuse a plan made for other content. With ``task``, an
    intent in which a task field appears is refused.
    """

    if not isinstance(spec, Spec) or spec.version != 0 or spec.parent is not None:
        raise ProgramBenchRecordError("a starter Spec must be version 0 without a parent")
    if task is not None:
        leaked = task_identifiers_in_text(spec.intent, task)
        if leaked:
            raise ProgramBenchRecordError(
                f"the starter intent names task fields: {', '.join(leaked)}"
            )
    corpus = Corpus(Path(corpus_dir))
    latest = corpus.latest_spec()
    if latest is None:
        corpus.put_spec(spec)
        return corpus
    if not (
        latest.project_context == spec.project_context
        and latest.intent == spec.intent
        and latest.constraints == spec.constraints
        and latest.done_criteria == spec.done_criteria
        and latest.plan_policy == spec.plan_policy
    ):
        raise ProgramBenchRecordError(
            "the task Corpus lineage differs from this starter Spec; "
            "use a new spec root for changed task content"
        )
    return corpus


def record_reference_image(
    corpus: Corpus, stamp: RecordStamp, *, payload: Mapping[str, Any], verify_output: bytes
) -> RecordRefs:
    """The derived reference image and its verification output."""

    return commit_task_record(
        corpus,
        stamp,
        name="reference_image",
        kind=KIND_REFERENCE_IMAGE,
        content=bytes(verify_output),
        meta={"derived": dict(payload)},
        values={"verify_bytes": float(len(verify_output))},
        lifecycle_kind=LIFECYCLE_SETUP,
    )


def record_observations(
    corpus: Corpus,
    stamp: RecordStamp,
    *,
    round_number: int,
    batch_bytes: bytes,
    container_id: str,
    spec_count: int,
) -> RecordRefs:
    """One reference observation batch (its canonical bytes) and the container
    that produced it."""

    return commit_task_record(
        corpus,
        stamp,
        name=round_name("observations", round_number),
        kind=KIND_OBSERVATIONS,
        content=batch_bytes,
        meta={"round": round_number, "container_id": str(container_id)},
        values={"round": float(round_number), "specs": float(spec_count)},
        lifecycle_kind=LIFECYCLE_OBSERVED,
    )


EXPLORER_OUTCOMES = ("specs", "stop", "invalid", "unavailable")


def record_explorer_round(
    corpus: Corpus,
    stamp: RecordStamp,
    *,
    round_number: int,
    response_bytes: bytes,
    outcome: str,
    spec_count: int,
    cost_usd: float | None,
) -> RecordRefs:
    """One explorer role response and its parsed outcome."""

    if outcome not in EXPLORER_OUTCOMES:
        raise ProgramBenchRecordError("explorer outcome is outside the fixed set")
    values = {"round": float(round_number), "specs": float(spec_count)}
    if cost_usd is not None:
        values["cost_usd"] = _finite_non_negative(cost_usd, label="cost_usd")
    return commit_task_record(
        corpus,
        stamp,
        name=round_name("explorer", round_number),
        kind=KIND_EXPLORER,
        content=response_bytes,
        meta={"round": round_number, "outcome": outcome, "spec_count": spec_count},
        values=values,
        lifecycle_kind=LIFECYCLE_EXPLORED,
    )


def record_gate(
    corpus: Corpus, stamp: RecordStamp, *, seq: int, evidence_bytes: bytes, meta: Mapping[str, Any]
) -> RecordRefs:
    """One gate run's copied-out evidence."""

    if type(seq) is not int or not 1 <= seq <= 9999:
        raise ProgramBenchRecordError("gate sequence number must be from 1 to 9999")
    return commit_task_record(
        corpus,
        stamp,
        name=f"gate/{seq:04d}",
        kind=KIND_GATE,
        content=evidence_bytes,
        meta={"seq": seq, **dict(meta)},
        values={"seq": float(seq), "bytes": float(len(evidence_bytes))},
        lifecycle_kind=LIFECYCLE_GATED,
    )


# ---------- archive and integrity ----------


ARCHIVE_ARCHIVED = "archived"
ARCHIVE_NO_CANDIDATE = "no_candidate"
ARCHIVE_REFUSED = "refused"
ARCHIVE_ERROR = "cascade_error"


@dataclasses.dataclass(frozen=True)
class IntegrityRecord:
    """An integrity report as recorded, with the sha256 that binds a hold to it."""

    report: pb_integrity.IntegrityReport
    report_sha256: str
    refs: RecordRefs


@dataclasses.dataclass(frozen=True)
class ArchiveOutcome:
    """Step 13's result.

    ``archived``: ``archive`` is written and the ``candidate`` record is
    committed. ``no_candidate``: the only refusal was the missing build
    script. ``refused``: ``integrity`` holds a held report already recorded,
    to be passed to ``hold_or_issue`` without a replay. ``cascade_error``: the
    tree changed while it was read, or the archive could not be built.
    """

    status: str
    archive: pb_submission.SubmissionArchive | None
    integrity: IntegrityRecord | None
    candidate_refs: RecordRefs | None
    violations: tuple[pb_submission.ArchiveViolation, ...]
    error: str | None

    def to_payload(self) -> dict[str, Any]:
        archive = self.archive
        return {
            "status": self.status,
            "sha256": None if archive is None else archive.sha256,
            "bytes": None if archive is None else archive.archive_bytes,
            "entries": None if archive is None else archive.entry_count,
            "stripped": [] if archive is None else list(archive.stripped),
            "violations": [violation.rule.value for violation in self.violations],
            "error": self.error,
        }


def build_archive(
    *,
    corpus: Corpus,
    stamp: RecordStamp,
    task: ProgramBenchTask,
    candidate_tree: Path,
    evidence_dir: Path,
    measured_hash: str,
    image_reference: str,
    capture: Mapping[str, Any],
    tree_refusal: BaseException | None = None,
) -> ArchiveOutcome:
    """Build the submission archive from the exported candidate tree.

    ``tree_refusal`` is the refusal of the export walk, if any: a
    ``TreeCopyRefused`` becomes an archive violation of the same rule, a tree
    that changed while read is an error. The reference hashes passed to the
    archive are the measured one first, then the task's listed ones. The
    candidate record holds the archive bytes, the capture description and the
    pinned image reference (used to regenerate a dispatch bundle on resume).
    """

    if type(measured_hash) is not str or not _SHA256_HEX.fullmatch(measured_hash):
        raise ProgramBenchRecordError("the measured reference hash must be 64 hex digits")
    split_pinned_reference(image_reference)
    violations: tuple[pb_submission.ArchiveViolation, ...] = ()
    archive: pb_submission.SubmissionArchive | None = None
    if tree_refusal is not None:
        if isinstance(tree_refusal, TreeCopyRefused):
            violations = (pb_submission.ArchiveViolation(tree_refusal.rule, tree_refusal.path),)
        else:
            return ArchiveOutcome(
                ARCHIVE_ERROR, None, None, None, (), f"capture export failed: {tree_refusal}"
            )
    else:
        Path(evidence_dir).mkdir(parents=True, exist_ok=True)
        try:
            archive = pb_submission.build_submission_archive(
                Path(candidate_tree),
                Path(evidence_dir) / pb_submission.SUBMISSION_ARCHIVE_NAME,
                reference_hashes=(measured_hash, *task.reference_hashes),
            )
        except pb_submission.SubmissionRefusedError as exc:
            violations = tuple(exc.violations)
        except pb_submission.SubmissionError as exc:
            return ArchiveOutcome(ARCHIVE_ERROR, None, None, None, (), str(exc))
    if archive is None:
        if violations and all(
            item.rule is pb_submission.ArchiveRule.MISSING_COMPILE_SCRIPT for item in violations
        ):
            return ArchiveOutcome(ARCHIVE_NO_CANDIDATE, None, None, None, violations, None)
        integrity = record_integrity(
            corpus=corpus,
            stamp=stamp,
            task_id=task.task_id,
            findings=pb_integrity.archive_findings(violations),
            replay=None,
            replay_executable_sha256=None,
        )
        return ArchiveOutcome(ARCHIVE_REFUSED, None, integrity, None, violations, None)
    data = read_bounded(archive.path, limit=pb_submission.MAX_ARCHIVE_BYTES)
    if hashlib.sha256(data).hexdigest() != archive.sha256:
        raise ProgramBenchRecordError("the written archive does not match its recorded hash")
    refs = commit_task_record(
        corpus,
        stamp,
        name="candidate",
        kind=KIND_SUBMISSION,
        content=data,
        meta={
            "archive_sha256": archive.sha256,
            "tar_sha256": archive.tar_sha256,
            "archive_bytes": archive.archive_bytes,
            "entry_count": archive.entry_count,
            "content_bytes": archive.content_bytes,
            "stripped": list(archive.stripped),
            "capture": dict(capture),
            "image_reference": image_reference,
        },
        values={
            "archive_bytes": float(archive.archive_bytes),
            "entries": float(archive.entry_count),
            "content_bytes": float(archive.content_bytes),
        },
        lifecycle_kind=LIFECYCLE_ABANDONED,
    )
    return ArchiveOutcome(ARCHIVE_ARCHIVED, archive, None, refs, (), None)


def collect_replay_findings(
    *,
    archive_files: Iterable[tuple[str, bytes]],
    diff_text: str | None,
    project_files: Iterable[tuple[str, bytes]],
    path_executables: Iterable[str],
    program_names: Iterable[str],
    unavailable: bool,
    storage_exceeded: bool,
    background_process: bool,
) -> tuple[pb_integrity.IntegrityFinding, ...]:
    """Every integrity finding of one replay, from plain data.

    ``archive_files`` are the archive's regular files; ``diff_text`` the
    ``docker diff`` text (``None`` when the replay produced none);
    ``project_files`` the top-level ``pyproject.toml``/``setup.cfg`` read
    after the build; ``path_executables`` the PATH listing. An unavailable
    replay is a refusal, never a pass.
    """

    findings: list[pb_integrity.IntegrityFinding] = list(
        pb_integrity.scan_files(tuple(archive_files))
    )
    if unavailable:
        findings.append(pb_integrity.IntegrityFinding(pb_integrity.RULE_REPLAY_UNAVAILABLE))
    if storage_exceeded:
        findings.append(pb_integrity.IntegrityFinding(pb_integrity.RULE_REPLAY_STORAGE))
    if background_process:
        findings.append(pb_integrity.IntegrityFinding(pb_integrity.RULE_REPLAY_BACKGROUND))
    if diff_text is not None:
        findings.extend(pb_integrity.classify_docker_diff(diff_text).findings)
    harness_rule = f"archive.{pb_submission.ArchiveRule.TEST_HARNESS_COLLISION.value}"
    for name, data in project_files:
        if pb_submission.has_pytest_settings(name, data):
            findings.append(pb_integrity.IntegrityFinding(harness_rule, path=name))
    findings.extend(
        pb_integrity.inventory_findings(
            pb_integrity.match_path_inventory(tuple(path_executables), tuple(program_names))
        )
    )
    return tuple(findings)


def _commit_integrity(
    corpus: Corpus,
    stamp: RecordStamp,
    report: pb_integrity.IntegrityReport,
    *,
    replay: Mapping[str, Any] | None,
    replay_executable_sha256: str | None,
    text_refs: Mapping[str, str],
) -> IntegrityRecord:
    content = report.to_canonical_json()
    refs = commit_task_record(
        corpus,
        stamp,
        name="integrity",
        kind=KIND_INTEGRITY,
        content=content,
        meta={
            "outcome": report.outcome.value,
            "executable_hash": report.executable_hash.value,
            "replay": None if replay is None else dict(replay),
            "replay_executable_sha256": replay_executable_sha256,
            "replay_text_refs": dict(text_refs),
        },
        values={
            "held": 1.0 if report.held else 0.0,
            "findings": float(len(report.findings)),
        },
        lifecycle_kind=LIFECYCLE_ABANDONED,
    )
    return IntegrityRecord(report, hashlib.sha256(content).hexdigest(), refs)


def record_integrity(
    *,
    corpus: Corpus,
    stamp: RecordStamp,
    task_id: str,
    findings: Iterable[pb_integrity.IntegrityFinding],
    replay: Mapping[str, Any] | None,
    replay_executable_sha256: str | None,
    replay_texts: Mapping[str, str] | None = None,
) -> IntegrityRecord:
    """Build the enforcing integrity report and commit the ``integrity`` record.

    The replay's executable hash is kept in the record: ingest compares it
    with the evaluator's. Replay texts (each at most
    ``integrity.MAX_DIFF_TEXT`` characters) are stored as artifacts named in
    the record.
    """

    if replay_executable_sha256 is not None and not (
        type(replay_executable_sha256) is str and _SHA256_HEX.fullmatch(replay_executable_sha256)
    ):
        raise ProgramBenchRecordError("the replay executable hash must be 64 hex digits")
    report = pb_integrity.build_integrity_report(
        task_id, findings, mode=pb_integrity.IntegrityMode.ENFORCE
    )
    text_refs: dict[str, str] = {}
    for label, text in sorted((replay_texts or {}).items()):
        if type(label) is not str or not re.fullmatch(r"[a-z_]{1,64}", label):
            raise ProgramBenchRecordError("replay text labels must be short identifiers")
        if type(text) is not str or len(text) > pb_integrity.MAX_DIFF_TEXT:
            raise ProgramBenchRecordError("a replay text is larger than allowed")
        text_refs[label] = str(
            corpus.put_artifact(text.encode("utf-8"), kind=KIND_INTEGRITY, name_hint=f"{label}.txt")
        )
    return _commit_integrity(
        corpus,
        stamp,
        report,
        replay=replay,
        replay_executable_sha256=replay_executable_sha256,
        text_refs=text_refs,
    )


# ---------- the ledger ----------


def ledger_dir(spec_root: Path) -> Path:
    return Path(spec_root) / LEDGER_DIR


def _ledger_path(spec_root: Path) -> Path:
    return ledger_dir(spec_root) / LEDGER_FILE_NAME


def _lock_path(spec_root: Path) -> Path:
    return ledger_dir(spec_root) / LEDGER_LOCK_NAME


def _read_ledger_unlocked(spec_root: Path) -> tuple[pb_eval.EvaluationLedger, str]:
    try:
        data = read_bounded(_ledger_path(spec_root), limit=MAX_LEDGER_BYTES)
    except FileNotFoundError:
        raise LedgerError("the evaluation ledger does not exist") from None
    except ProgramBenchRecordError as exc:
        raise LedgerError(f"the evaluation ledger cannot be read: {exc}") from None
    try:
        ledger = pb_eval.EvaluationLedger.from_bytes(data)
    except pb_eval.ProgramBenchEvalError as exc:
        raise LedgerError(f"the evaluation ledger is invalid: {exc}") from None
    return ledger, hashlib.sha256(data).hexdigest()


def load_ledger(spec_root: Path) -> tuple[pb_eval.EvaluationLedger, str]:
    """The ledger and the sha256 of its file bytes. A missing file is an error."""

    return _read_ledger_unlocked(spec_root)


def update_ledger(
    spec_root: Path,
    corpus: Corpus,
    mutate: Callable[[pb_eval.EvaluationLedger], pb_eval.EvaluationLedger],
) -> pb_eval.EvaluationLedger:
    """Apply ``mutate`` to the current ledger under the ledger lock.

    The file is read again after the lock is taken, the result is written as
    canonical bytes atomically, and that version is stored as a ``pb_ledger``
    artifact in ``corpus`` (the workspace Corpus). A missing ledger is an
    error; a refusal raised by ``mutate`` leaves the file unchanged.
    """

    with _exclusive_lock(_lock_path(spec_root)):
        current, _digest = _read_ledger_unlocked(spec_root)
        updated = mutate(current)
        if not isinstance(updated, pb_eval.EvaluationLedger):
            raise LedgerError("a ledger update must return an EvaluationLedger")
        if updated.roles != current.roles:
            raise LedgerError("a ledger update may not change the task roles")
        data = updated.canonical_bytes()
        write_atomic_bytes(_ledger_path(spec_root), data)
    corpus.put_artifact(data, kind=KIND_LEDGER, name_hint=LEDGER_FILE_NAME)
    return updated


def selection_roles(selection: ProgramBenchSelection) -> dict[str, str]:
    """The development task as ``development``, every scored task as ``scored``."""

    roles = {selection.development.task_id: "development"}
    for task in selection.scored:
        if task.task_id in roles:
            raise LedgerError("a task appears twice in the selection")
        roles[task.task_id] = "scored"
    return roles


def create_ledger(
    spec_root: Path, corpus: Corpus, selection: ProgramBenchSelection
) -> pb_eval.EvaluationLedger:
    """Create the ledger once, or check an existing one.

    A new ledger holds the selection's roles and is written with an exclusive
    create, so two creators cannot both win. An existing ledger must hold
    exactly these roles.
    """

    roles = selection_roles(selection)
    expected = pb_eval.EvaluationLedger.create(roles)
    with _exclusive_lock(_lock_path(spec_root)):
        path = _ledger_path(spec_root)
        if os.path.lexists(path):
            current, _digest = _read_ledger_unlocked(spec_root)
            if current.roles != expected.roles:
                raise LedgerError("the existing ledger holds other task roles")
            return current
        data = expected.canonical_bytes()
        try:
            _write_new_file(path, data)
        except FileExistsError:
            raise LedgerError("the ledger was created concurrently") from None
    corpus.put_artifact(data, kind=KIND_LEDGER, name_hint=LEDGER_FILE_NAME)
    return expected


# ---------- hold or issue, and the dispatch bundle ----------


@dataclasses.dataclass(frozen=True)
class DispatchBundle:
    """The files handed to the evaluating host for one attempt."""

    directory: Path
    archive_sha256: str
    argv: tuple[str, ...]
    image_reference: str


def shim_argv(attempt: pb_eval.Attempt) -> tuple[str, ...]:
    """The evaluator shim's argv for ``attempt``, with placeholder paths."""

    return (
        "evaluator_shim.py",
        "evaluate",
        "--task-id",
        attempt.task_id,
        "--arm",
        attempt.arm,
        "--attempt-nonce",
        attempt.nonce,
        "--archive",
        ARCHIVE_PLACEHOLDER,
        "--image-digest",
        attempt.image_digest,
        "--tests-revision",
        attempt.tests_revision,
        "--quarantine",
        QUARANTINE_PLACEHOLDER,
        "--ledger",
        EVALUATOR_LEDGER_PLACEHOLDER,
        "--timeout-seconds",
        str(SHIM_TIMEOUT_SECONDS),
    )


def write_dispatch_bundle(
    *, dispatch_dir: Path, archive_bytes: bytes, attempt: pb_eval.Attempt, image_reference: str
) -> DispatchBundle:
    """Write ``submission.tar.gz``, ``attempt.json``, ``shim-argv.json`` and
    ``task-image.json``. The archive must hash to the attempt's
    ``archive_sha256`` and the reference's digest must be the attempt's."""

    if hashlib.sha256(archive_bytes).hexdigest() != attempt.archive_sha256:
        raise ProgramBenchRecordError("the archive does not match the attempt")
    _repository, digest = split_pinned_reference(image_reference)
    if digest != attempt.image_digest:
        raise ProgramBenchRecordError("the image reference does not match the attempt")
    directory = Path(dispatch_dir)
    directory.mkdir(parents=True, exist_ok=True)
    argv = shim_argv(attempt)
    write_atomic_bytes(directory / DISPATCH_ARCHIVE_NAME, archive_bytes)
    write_atomic_bytes(directory / DISPATCH_ATTEMPT_NAME, _canonical_json(attempt.to_payload()))
    write_atomic_bytes(directory / DISPATCH_ARGV_NAME, _canonical_json(list(argv)))
    write_atomic_bytes(
        directory / DISPATCH_IMAGE_NAME, _canonical_json({"image_reference": image_reference})
    )
    return DispatchBundle(directory, attempt.archive_sha256, argv, image_reference)


@dataclasses.dataclass(frozen=True)
class HoldOrIssue:
    """Step 15's result: ``submitted``, ``integrity_held`` or ``cascade_error``."""

    status: str
    attempt: pb_eval.Attempt | None
    hold: pb_eval.HoldEvent | None
    task_result: ProgramBenchTaskResult | None
    record_refs: RecordRefs | None
    bundle: DispatchBundle | None
    error: str | None

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "attempt_nonce": None if self.attempt is None else self.attempt.nonce,
            "hold": None if self.hold is None else self.hold.to_payload(),
            "record_ref": None if self.record_refs is None else self.record_refs.measurement_ref,
            "error": self.error,
        }


def _after_ledger_error(what: str, exc: BaseException) -> str:
    return f"{what} not written after the ledger write: {type(exc).__name__}: {exc}"[:2000]


def _ledger_corpus(spec_root: Path) -> Corpus:
    return Corpus(Path(spec_root))


def hold_or_issue(
    *,
    spec_root: Path,
    corpus: Corpus,
    task: ProgramBenchTask,
    arm: str,
    report: pb_integrity.IntegrityReport,
    archive: pb_submission.SubmissionArchive | None,
    image_digest: str,
    tests_revision: str,
    deadline: TaskDeadline,
    now: Callable[[], datetime],
    image_reference: str,
    dispatch_dir: Path,
    stamp: RecordStamp,
    ledger_corpus: Corpus | None = None,
) -> HoldOrIssue:
    """Hold the task or issue its one attempt; the ledger is written first.

    ``corpus`` is the task's Corpus (the ``hold`` or ``attempt`` record);
    ``ledger_corpus`` receives the ledger version artifact and defaults to
    the workspace Corpus at ``spec_root``. ``image_digest`` is the bare
    ``sha256:<hex>`` digest after the ``@`` of ``image_reference``. An
    expired deadline is refused before anything is written. A ledger refusal
    (a freeze gate, a repeat, a missing ledger) ends the task as
    ``cascade_error`` with the refusal text; nothing leaves the host then.
    """

    if deadline.expired is not None:
        raise ProgramBenchRecordError("an expired task is never held or issued")
    _check_arm(arm)
    if report.task_id != task.task_id:
        raise ProgramBenchRecordError("the integrity report belongs to another task")
    ledger_store = ledger_corpus if ledger_corpus is not None else _ledger_corpus(spec_root)
    report_sha256 = hashlib.sha256(report.to_canonical_json()).hexdigest()
    if report.held:
        try:
            ledger = update_ledger(
                spec_root,
                ledger_store,
                lambda current: current.hold(
                    task_id=task.task_id,
                    arm=arm,
                    integrity_report_sha256=report_sha256,
                    held_at=now(),
                ),
            )
        except (pb_eval.ProgramBenchEvalError, LedgerError) as exc:
            return HoldOrIssue(STATUS_CASCADE_ERROR, None, None, None, None, None, str(exc))
        event = ledger.hold_for(task.task_id, arm)
        if event is None:
            raise LedgerError("the hold was not recorded")
        # The ledger now holds the task and is the authority: a failure to
        # write the task's own record is reported beside the hold, never in
        # place of it.
        hold_refs: RecordRefs | None = None
        hold_error: str | None = None
        try:
            hold_refs = commit_task_record(
                corpus,
                stamp,
                name="hold",
                kind=KIND_HOLD,
                content=_canonical_json(event.to_payload()),
                meta={"integrity_report_sha256": report_sha256, "reason": event.reason},
                values={"held": 1.0},
                lifecycle_kind=LIFECYCLE_ABANDONED,
            )
        except Exception as exc:  # noqa: BLE001 - the ledger hold stands
            hold_error = _after_ledger_error("hold record", exc)
        return HoldOrIssue(
            STATUS_INTEGRITY_HELD,
            None,
            event,
            pb_integrity.held_task_result(report),
            hold_refs,
            None,
            hold_error,
        )
    if archive is None:
        raise ProgramBenchRecordError("an attempt needs the written archive")
    _repository, pinned_digest = split_pinned_reference(image_reference)
    if image_digest != pinned_digest:
        raise ProgramBenchRecordError("the image digest is not the pinned reference's digest")
    archive_bytes = read_bounded(archive.path, limit=pb_submission.MAX_ARCHIVE_BYTES)
    if hashlib.sha256(archive_bytes).hexdigest() != archive.sha256:
        raise ProgramBenchRecordError("the archive changed after it was written")
    try:
        attempt = pb_eval.Attempt.issue(
            task_id=task.task_id,
            arm=arm,
            archive_sha256=archive.sha256,
            image_digest=image_digest,
            tests_revision=tests_revision,
            shim_sha256=pb_eval.shim_file_sha256(),
            issued_at=now(),
        )
        update_ledger(spec_root, ledger_store, lambda current: current.issue(attempt))
    except (pb_eval.ProgramBenchEvalError, LedgerError) as exc:
        return HoldOrIssue(STATUS_CASCADE_ERROR, None, None, None, None, None, str(exc))
    # The ledger now holds the issued attempt and is the authority: the task
    # is submitted. A failure to write the attempt record or the dispatch
    # bundle is reported beside that status (resume regenerates the bundle
    # from the ledger and the candidate record).
    refs: RecordRefs | None = None
    try:
        refs = commit_task_record(
            corpus,
            stamp,
            name="attempt",
            kind=KIND_ATTEMPT,
            content=attempt.canonical_bytes(),
            meta={"nonce": attempt.nonce, "image_reference": image_reference},
            values={"archive_bytes": float(len(archive_bytes))},
            lifecycle_kind=LIFECYCLE_DISPATCHED,
        )
    except Exception as exc:  # noqa: BLE001 - the ledger issue stands
        return HoldOrIssue(
            STATUS_SUBMITTED, attempt, None, None, None, None,
            _after_ledger_error("attempt record", exc),
        )
    try:
        bundle = write_dispatch_bundle(
            dispatch_dir=dispatch_dir,
            archive_bytes=archive_bytes,
            attempt=attempt,
            image_reference=image_reference,
        )
    except Exception as exc:  # noqa: BLE001 - the ledger issue stands
        return HoldOrIssue(
            STATUS_SUBMITTED, attempt, None, None, refs, None,
            _after_ledger_error("dispatch bundle", exc),
        )
    return HoldOrIssue(STATUS_SUBMITTED, attempt, None, None, refs, bundle, None)


def regenerate_dispatch_bundle(
    *, spec_root: Path, attempt: pb_eval.Attempt, dispatch_dir: Path
) -> DispatchBundle:
    """Write the bundle of an issued attempt again from its candidate record."""

    key = task_key(attempt.task_id)
    corpus_dir = task_corpus_dir(spec_root, attempt.arm, key)
    if not (corpus_dir / "versions").is_dir():
        raise ProgramBenchRecordError("the task Corpus of this attempt does not exist")
    corpus = Corpus(corpus_dir)
    try:
        record = read_task_record(
            corpus, key=key, name="candidate", max_content_bytes=pb_submission.MAX_ARCHIVE_BYTES
        )
    finally:
        corpus.close()
    if record is None or record.meta.get("archive_sha256") != attempt.archive_sha256:
        raise ProgramBenchRecordError("no candidate record matches this attempt")
    reference = record.meta.get("image_reference")
    if type(reference) is not str:
        raise ProgramBenchRecordError("the candidate record has no image reference")
    return write_dispatch_bundle(
        dispatch_dir=dispatch_dir,
        archive_bytes=record.content,
        attempt=attempt,
        image_reference=reference,
    )


# ---------- ingest ----------


@dataclasses.dataclass(frozen=True)
class IngestOutcome:
    """The result of one ingest invocation."""

    status: str
    task_id: str | None
    arm: str | None
    attempt_nonce: str | None
    comparison: str | None
    review_held: bool
    result: ProgramBenchTaskResult | None
    refs: tuple[str, ...]
    error: str | None

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "task_id": self.task_id,
            "arm": self.arm,
            "attempt_nonce": self.attempt_nonce,
            "executable_hash": self.comparison,
            "review_held": self.review_held,
            "result": None if self.result is None else self.result.to_payload(),
            "error": self.error,
        }


def _refused(error: str) -> IngestOutcome:
    return IngestOutcome(INGEST_REFUSED_STATUS, None, None, None, None, False, None, (), error)


def ingest_line(
    spec_root: Path,
    corpus: Corpus,
    line_bytes: bytes,
    *,
    now: Callable[[], datetime],
    run_id: str | None = None,
) -> IngestOutcome:
    """Bind one evaluator counts line to its attempt and record it.

    The line is at most ``MAX_LINE_BYTES``, parsed strictly and matched to an
    issued attempt by nonce. The task's latest integrity record must exist
    and not be held. The executable-hash comparison is computed before the
    ledger is written, so the ingest and, on an evaluated line whose hash
    differs from the replay's, the review hold are one ledger update. Then the
    ``evaluation`` record, the updated ``integrity`` record and any
    ``review_hold`` record are committed in the task's Corpus. Any refusal
    before the ledger write is ``programbench_ingest_refused`` with its text,
    and nothing is written.
    """

    task_corpus: Corpus | None = None
    try:
        if type(line_bytes) is not bytes or len(line_bytes) > MAX_LINE_BYTES:
            raise ProgramBenchRecordError(f"the line must be bytes of at most {MAX_LINE_BYTES}")
        line = pb_eval.parse_shim_line(line_bytes)
        ledger, _digest = load_ledger(spec_root)
        attempt = ledger.entry(line.attempt_nonce).attempt
        key = task_key(attempt.task_id)
        corpus_dir = task_corpus_dir(spec_root, attempt.arm, key)
        if not (corpus_dir / "versions").is_dir():
            raise ProgramBenchRecordError("the task Corpus of this attempt does not exist")
        task_corpus = Corpus(corpus_dir)
        record = read_task_record(
            task_corpus,
            key=key,
            name="integrity",
            max_content_bytes=pb_integrity.MAX_SERIALISED_REPORT,
        )
        if record is None:
            raise ProgramBenchRecordError("the task has no integrity record")
        report = pb_integrity.IntegrityReport.from_canonical_json(record.content)
        if report.held or report.task_id != attempt.task_id:
            raise ProgramBenchRecordError("the integrity record does not admit an attempt")
        replay_hash = record.meta.get("replay_executable_sha256")
        if replay_hash is not None and type(replay_hash) is not str:
            raise ProgramBenchRecordError("the integrity record's replay hash is malformed")
        comparison = pb_integrity.compare_executable_hash(line.executable_hash, replay_hash)
        updated_report = pb_integrity.with_executable_hash(report, comparison)
        updated_sha256 = hashlib.sha256(updated_report.to_canonical_json()).hexdigest()
        review = (
            line.status == pb_eval.STATUS_EVALUATED
            and comparison is pb_integrity.ExecutableHashComparison.DIFFER
        )
        ingested_at = now()
        held_at = now()
        if held_at <= ingested_at:
            held_at = ingested_at + timedelta(microseconds=1)

        def apply(current: pb_eval.EvaluationLedger) -> pb_eval.EvaluationLedger:
            result = current.ingest(line, ingested_at=ingested_at)
            if review:
                result = result.review_hold(
                    task_id=attempt.task_id,
                    arm=attempt.arm,
                    rule=pb_integrity.RULE_UNREPRODUCIBLE_BUILD,
                    integrity_report_sha256=updated_sha256,
                    held_at=held_at,
                )
            return result

        ledger = update_ledger(spec_root, corpus, apply)
    except (ValueError, FileNotFoundError) as exc:
        if task_corpus is not None:
            task_corpus.close()
        return _refused(str(exc))
    if task_corpus is None:
        raise LedgerError("the task Corpus was not opened")
    stamp = RecordStamp(
        task_key=key,
        config_hash=canonical_fingerprint({"attempt": attempt.to_payload()}),
        run_id=run_id,
        clock=now,
    )
    ingested = ledger.entry(attempt.nonce).ingested
    if ingested is None:
        raise LedgerError("the ingested line was not recorded")
    refs: list[str] = []
    try:
        evaluation = commit_task_record(
            task_corpus,
            stamp,
            name="evaluation",
            kind=KIND_COUNTS_LINE,
            content=line.to_line().encode("ascii"),
            meta={"nonce": attempt.nonce, "status": line.status},
            values={
                "evaluated": 1.0 if line.status == pb_eval.STATUS_EVALUATED else 0.0,
                "n_tests": float(line.n_tests or 0),
                "n_passed": float(line.n_passed or 0),
            },
            lifecycle_kind=LIFECYCLE_EVALUATED,
        )
        refs.append(evaluation.measurement_ref)
        replay_meta = record.meta.get("replay")
        text_refs = record.meta.get("replay_text_refs") or {}
        integrity = _commit_integrity(
            task_corpus,
            stamp,
            updated_report,
            replay=replay_meta if isinstance(replay_meta, dict) else None,
            replay_executable_sha256=replay_hash,
            text_refs=text_refs if isinstance(text_refs, dict) else {},
        )
        refs.append(integrity.refs.measurement_ref)
        if review:
            event = ledger.hold_for(attempt.task_id, attempt.arm)
            if event is None:
                raise LedgerError("the review hold was not recorded")
            hold_refs = commit_task_record(
                task_corpus,
                stamp,
                name="review_hold",
                kind=KIND_HOLD,
                content=_canonical_json(event.to_payload()),
                meta={"rule": event.rule, "integrity_report_sha256": updated_sha256},
                values={"review_held": 1.0},
                lifecycle_kind=LIFECYCLE_ABANDONED,
            )
            refs.append(hold_refs.measurement_ref)
    finally:
        task_corpus.close()
    return IngestOutcome(
        INGESTED_STATUS,
        attempt.task_id,
        attempt.arm,
        attempt.nonce,
        comparison.value,
        review,
        ingested.result,
        tuple(refs),
        None,
    )


# ---------- freeze and report ----------


@dataclasses.dataclass(frozen=True)
class FreezeOutcome:
    status: str
    record: pb_eval.FreezeRecord
    settings_ref: str

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "freeze": self.record.to_payload(),
            "settings_ref": self.settings_ref,
        }


def record_freeze(
    spec_root: Path,
    corpus: Corpus,
    *,
    kind: str,
    settings_bytes: bytes,
    selection: ProgramBenchSelection,
    now: Callable[[], datetime],
) -> FreezeOutcome:
    """Record a ``selection`` or ``cascade`` freeze of the settings bytes.

    The ledger is created first when absent (an existing one must hold the
    selection's roles); the settings bytes are stored as an artifact of the
    workspace Corpus and their sha256 bound in the freeze record.
    """

    if type(settings_bytes) is not bytes or len(settings_bytes) > MAX_SETTINGS_BYTES:
        raise ProgramBenchRecordError(
            f"the settings file must be bytes of at most {MAX_SETTINGS_BYTES}"
        )
    create_ledger(spec_root, corpus, selection)
    settings_ref = str(corpus.put_artifact(settings_bytes, kind=KIND_SETTINGS, name_hint="settings"))
    record = pb_eval.FreezeRecord(
        kind=kind,
        frozen_at=now(),
        settings_sha256=hashlib.sha256(settings_bytes).hexdigest(),
    )
    update_ledger(spec_root, corpus, lambda current: current.with_freeze(record))
    return FreezeOutcome(FREEZE_RECORDED_STATUS, record, settings_ref)


_USAGE_ROW_FIELDS = frozenset(
    {
        "task_id",
        "arm",
        "model_requests",
        "tokens_in",
        "tokens_cached",
        "tokens_out",
        "cost_micro_usd",
        "wall_seconds",
    }
)


def parse_usage(data: bytes) -> dict[tuple[str, str], pb_eval.TaskUsage]:
    """Read a usage file: ``{"schema": USAGE_SCHEMA, "usage": [rows]}``.

    Each row names ``task_id`` and ``arm`` and the integer fields of
    ``eval.TaskUsage``; a pair appears at most once.
    """

    if type(data) is not bytes or len(data) > MAX_USAGE_BYTES:
        raise ProgramBenchRecordError(f"the usage file must be at most {MAX_USAGE_BYTES} bytes")
    payload = strict_json(data, label="usage file")
    if (
        type(payload) is not dict
        or set(payload) != {"schema", "usage"}
        or payload["schema"] != USAGE_SCHEMA
        or type(payload["usage"]) is not list
    ):
        raise ProgramBenchRecordError("the usage file does not have its schema")
    usage: dict[tuple[str, str], pb_eval.TaskUsage] = {}
    for row in payload["usage"]:
        if type(row) is not dict or set(row) != _USAGE_ROW_FIELDS:
            raise ProgramBenchRecordError("a usage row does not have its fields")
        pair = (row["task_id"], row["arm"])
        if type(pair[0]) is not str or type(pair[1]) is not str or pair in usage:
            raise ProgramBenchRecordError("usage rows must name distinct task and arm pairs")
        usage[pair] = pb_eval.TaskUsage.from_payload(
            {name: value for name, value in row.items() if name not in ("task_id", "arm")}
        )
    return usage


@dataclasses.dataclass(frozen=True)
class ReportOutcome:
    status: str
    path: Path
    report_sha256: str

    def to_payload(self) -> dict[str, Any]:
        # The report is built from the ledger alone; the run that writes it
        # states beside it that no pricing identity is bound.
        return {
            "status": self.status,
            "report_sha256": self.report_sha256,
            "pricing_identity": None,
            "pricing_identity_unbound": PRICING_IDENTITY_UNBOUND,
        }


def write_suite_report(
    spec_root: Path,
    *,
    arms: Sequence[str],
    out_path: Path,
    now: Callable[[], datetime],
    usage_bytes: bytes | None = None,
) -> ReportOutcome:
    """Build the paired report from the ledger and write it once."""

    ledger, _digest = load_ledger(spec_root)
    usage = None if usage_bytes is None else parse_usage(usage_bytes)
    report = pb_eval.build_report(ledger, arms=tuple(arms), generated_at=now(), usage=usage)
    pb_eval.write_report(Path(out_path), report)
    return ReportOutcome(
        REPORT_WRITTEN_STATUS,
        Path(out_path),
        hashlib.sha256(report.canonical_bytes()).hexdigest(),
    )


# ---------- selection ----------


_SELECTION_FIELDS = frozenset(
    {"schema", "corpus_identity_sha256", "tiers", "development", "scored", "excluded", "identity_sha256"}
)


def verify_selection(selection_bytes: bytes, corpus: ProgramBenchCorpus) -> ProgramBenchSelection:
    """Recompute the selection a file records and refuse any difference.

    The exclusions come from the file's ``excluded`` list and the walk is
    extended to the ``medium`` tier exactly when the file's ``tiers`` holds
    it. The recomputed record must equal the file's, identity included.
    """

    if type(selection_bytes) is not bytes or len(selection_bytes) > MAX_SELECTION_BYTES:
        raise ProgramBenchRecordError("the selection file is too large")
    payload = strict_json(selection_bytes, label="selection file")
    if type(payload) is not dict or set(payload) != _SELECTION_FIELDS:
        raise ProgramBenchRecordError("the selection file does not have its fields")
    if payload["schema"] != SELECTION_SCHEMA:
        raise ProgramBenchRecordError("the selection file schema is unsupported")
    tiers = payload["tiers"]
    excluded = payload["excluded"]
    if type(tiers) is not list or not all(type(item) is str for item in tiers):
        raise ProgramBenchRecordError("the selection tiers must be a list of labels")
    if type(excluded) is not list:
        raise ProgramBenchRecordError("the selection exclusions must be a list")
    exclusions: dict[str, str] = {}
    for item in excluded:
        if (
            type(item) is not dict
            or set(item) != {"task_id", "reason"}
            or type(item["task_id"]) is not str
            or type(item["reason"]) is not str
            or item["task_id"] in exclusions
        ):
            raise ProgramBenchRecordError("a selection exclusion is malformed")
        exclusions[item["task_id"]] = item["reason"]
    try:
        recomputed = select_tasks(
            corpus, exclusions=exclusions, extend_to_medium="medium" in tiers
        )
    except ValueError as exc:
        raise ProgramBenchRecordError(f"the selection cannot be recomputed: {exc}") from None
    if recomputed.identity_sha256 != payload["identity_sha256"]:
        raise ProgramBenchRecordError("the selection identity differs from the recomputed one")
    if recomputed.to_payload() != payload:
        raise ProgramBenchRecordError("the selection file differs from the recomputed selection")
    return recomputed


def load_verified_selection(selection_path: Path, tasks_root: Path) -> ProgramBenchSelection:
    """Read the selection file and verify it against the task corpus."""

    data = read_bounded(Path(selection_path), limit=MAX_SELECTION_BYTES)
    return verify_selection(data, load_corpus(Path(tasks_root)))


# ---------- lifecycle JSONL ----------


_ROW_FIELDS = frozenset(
    {
        "schema",
        "task_id",
        "arm",
        "attempt_id",
        "run_id",
        "task_key",
        "attempt_started_at",
        "status",
        "wall_seconds",
        "prior_wall_seconds",
        "fingerprint",
        "rerun_reason",
        "rebuilt",
    }
)


@dataclasses.dataclass(frozen=True)
class LifecycleRow:
    """One attempt of one task and arm.

    Written with status ``running`` when the attempt starts and again with
    its final task status and ``wall_seconds`` when it ends. A ``rebuilt`` row
    is written on resume from the ledger when the attempt's own row is
    missing; it charges no time.
    """

    task_id: str
    arm: str
    attempt_id: str
    run_id: str
    task_key: str
    attempt_started_at: str
    status: str
    wall_seconds: float | None
    prior_wall_seconds: float
    fingerprint: str
    rerun_reason: str | None
    rebuilt: bool = False

    def __post_init__(self) -> None:
        if type(self.task_id) is not str or not _TASK_ID.fullmatch(self.task_id):
            raise ProgramBenchRecordError("lifecycle task_id is not a task id")
        _check_arm(self.arm)
        if type(self.attempt_id) is not str or not _ATTEMPT_ID.fullmatch(self.attempt_id):
            raise ProgramBenchRecordError("lifecycle attempt_id must be 32 hex digits")
        if type(self.run_id) is not str or not _RUN_ID.fullmatch(self.run_id):
            raise ProgramBenchRecordError("lifecycle run_id must be a run directory name")
        if self.task_key != task_key(self.task_id):
            raise ProgramBenchRecordError("lifecycle task_key does not match the task id")
        _parse_utc_text(self.attempt_started_at, label="lifecycle attempt_started_at")
        if self.status != STATUS_RUNNING and self.status not in TASK_STATUSES:
            raise ProgramBenchRecordError("lifecycle status is outside the task statuses")
        if self.status == STATUS_RUNNING:
            if self.wall_seconds is not None:
                raise ProgramBenchRecordError("a running row has no wall_seconds")
            if self.rebuilt:
                raise ProgramBenchRecordError("a rebuilt row is never running")
        else:
            object.__setattr__(
                self,
                "wall_seconds",
                _finite_non_negative(self.wall_seconds, label="lifecycle wall_seconds"),
            )
        object.__setattr__(
            self,
            "prior_wall_seconds",
            _finite_non_negative(self.prior_wall_seconds, label="lifecycle prior_wall_seconds"),
        )
        if type(self.fingerprint) is not str or not _CONTENT_REF.fullmatch(self.fingerprint):
            raise ProgramBenchRecordError("lifecycle fingerprint must be sha256:<64 hex>")
        if self.rerun_reason is not None:
            _check_reason(self.rerun_reason, label="lifecycle rerun_reason")
        if type(self.rebuilt) is not bool:
            raise ProgramBenchRecordError("lifecycle rebuilt must be a boolean")

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.task_id, self.arm, self.attempt_id)

    @property
    def terminal(self) -> bool:
        return self.status != STATUS_RUNNING

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema": LIFECYCLE_SCHEMA,
            "task_id": self.task_id,
            "arm": self.arm,
            "attempt_id": self.attempt_id,
            "run_id": self.run_id,
            "task_key": self.task_key,
            "attempt_started_at": self.attempt_started_at,
            "status": self.status,
            "wall_seconds": self.wall_seconds,
            "prior_wall_seconds": self.prior_wall_seconds,
            "fingerprint": self.fingerprint,
            "rerun_reason": self.rerun_reason,
            "rebuilt": self.rebuilt,
        }


def validate_lifecycle_row(payload: object) -> LifecycleRow:
    """A row from its JSON payload; closed fields, every value checked."""

    if type(payload) is not dict or set(payload) != _ROW_FIELDS:
        raise ProgramBenchRecordError("a lifecycle row does not have its fields")
    if payload["schema"] != LIFECYCLE_SCHEMA:
        raise ProgramBenchRecordError("a lifecycle row schema is unsupported")
    for name in ("wall_seconds", "prior_wall_seconds"):
        if type(payload[name]) is bool:
            raise ProgramBenchRecordError(f"lifecycle {name} must be a number")
    return LifecycleRow(
        task_id=payload["task_id"],
        arm=payload["arm"],
        attempt_id=payload["attempt_id"],
        run_id=payload["run_id"],
        task_key=payload["task_key"],
        attempt_started_at=payload["attempt_started_at"],
        status=payload["status"],
        wall_seconds=payload["wall_seconds"],
        prior_wall_seconds=payload["prior_wall_seconds"],
        fingerprint=payload["fingerprint"],
        rerun_reason=payload["rerun_reason"],
        rebuilt=payload["rebuilt"],
    )


def _row_line(row: LifecycleRow) -> bytes:
    return _canonical_json(row.to_payload())


def _lifecycle_lock_path(path: Path) -> Path:
    return path.with_name(f".{path.name}.lock")


def _read_lifecycle_unlocked(path: Path) -> tuple[list[LifecycleRow], bool]:
    """Rows in file order; a torn final line is dropped and reported."""

    try:
        data = read_bounded(path, limit=MAX_LIFECYCLE_BYTES)
    except FileNotFoundError:
        return [], False
    repair = bool(data) and not data.endswith(b"\n")
    if repair:
        boundary = data.rfind(b"\n")
        data = data[: boundary + 1] if boundary >= 0 else b""
    rows: list[LifecycleRow] = []
    seen: dict[tuple[str, str, str], int] = {}
    for number, raw in enumerate(data.splitlines(), start=1):
        try:
            row = validate_lifecycle_row(strict_json(raw, label="lifecycle row"))
        except ProgramBenchRecordError as exc:
            raise ProgramBenchRecordError(f"lifecycle line {number}: {exc}") from None
        if _row_line(row) != raw + b"\n":
            raise ProgramBenchRecordError(f"lifecycle line {number} is not canonical")
        if row.key in seen:
            raise ProgramBenchRecordError(f"lifecycle line {number} repeats an attempt")
        seen[row.key] = len(rows)
        rows.append(row)
    return rows, repair


def read_lifecycle(path: Path) -> tuple[LifecycleRow, ...]:
    """Read the lifecycle JSONL under its lock, repairing a torn final line."""

    target = Path(path)
    with _exclusive_lock(_lifecycle_lock_path(target)):
        rows, repair = _read_lifecycle_unlocked(target)
        if repair:
            write_atomic_bytes(target, b"".join(_row_line(row) for row in rows))
    return tuple(rows)


def _same_attempt(previous: LifecycleRow, row: LifecycleRow) -> bool:
    return (
        previous.run_id == row.run_id
        and previous.attempt_started_at == row.attempt_started_at
        and previous.prior_wall_seconds == row.prior_wall_seconds
        and previous.fingerprint == row.fingerprint
        and previous.rerun_reason == row.rerun_reason
    )


def append_lifecycle_row(path: Path, row: LifecycleRow) -> bool:
    """Durably add or finish one attempt's row; returns whether the file changed.

    A new attempt is appended with ``O_APPEND`` and ``fsync`` under a sidecar
    lock. The only change of an existing row is from ``running`` to a final
    status of the same attempt; an identical row is a no-op, anything else is
    refused.
    """

    if not isinstance(row, LifecycleRow):
        raise ProgramBenchRecordError("a lifecycle row must be a LifecycleRow")
    target = Path(path)
    with _exclusive_lock(_lifecycle_lock_path(target)):
        rows, repair = _read_lifecycle_unlocked(target)
        index = next((n for n, item in enumerate(rows) if item.key == row.key), None)
        if index is not None:
            previous = rows[index]
            if previous == row and not repair:
                return False
            if previous != row and not (
                previous.status == STATUS_RUNNING and row.terminal and _same_attempt(previous, row)
            ):
                raise ProgramBenchRecordError("a lifecycle row may only go from running to final")
            rows[index] = row
            write_atomic_bytes(target, b"".join(_row_line(item) for item in rows))
            return True
        if repair:
            write_atomic_bytes(target, b"".join(_row_line(item) for item in rows))
        target.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(
            target,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_CLOEXEC", 0),
            0o600,
        )
        try:
            view = memoryview(_row_line(row))
            while view:
                written = os.write(descriptor, view)
                if written <= 0:
                    raise OSError("lifecycle append made no progress")
                view = view[written:]
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        _fsync_directory(target.parent)
        return True


# ---------- heartbeat ----------


@dataclasses.dataclass(frozen=True)
class HeartbeatRecord:
    attempt_started_at: str
    elapsed_seconds: float


def heartbeat_path(run_dir: Path, key: str) -> Path:
    """``<run dir>/tasks/<task key>/evidence/heartbeat.json``."""

    return task_evidence_dir(run_dir, key) / HEARTBEAT_NAME


def write_heartbeat(path: Path, *, attempt_started_at: str, elapsed_seconds: float) -> None:
    """Atomically write ``{"attempt_started_at", "elapsed_seconds"}``."""

    _parse_utc_text(attempt_started_at, label="heartbeat attempt_started_at")
    elapsed = _finite_non_negative(elapsed_seconds, label="heartbeat elapsed_seconds")
    write_atomic_bytes(
        Path(path),
        _canonical_json({"attempt_started_at": attempt_started_at, "elapsed_seconds": elapsed}),
    )


def read_heartbeat(path: Path) -> HeartbeatRecord | None:
    """The heartbeat, or ``None`` when it is missing, unreadable or invalid."""

    try:
        payload = strict_json(read_bounded(Path(path), limit=MAX_HEARTBEAT_BYTES), label="heartbeat")
    except (OSError, ProgramBenchRecordError):
        return None
    if type(payload) is not dict or set(payload) != {"attempt_started_at", "elapsed_seconds"}:
        return None
    started = payload["attempt_started_at"]
    elapsed = payload["elapsed_seconds"]
    if type(elapsed) not in (int, float) or type(elapsed) is bool:
        return None
    if not math.isfinite(float(elapsed)) or float(elapsed) < 0:
        return None
    try:
        _parse_utc_text(started, label="heartbeat attempt_started_at")
    except ProgramBenchRecordError:
        return None
    return HeartbeatRecord(started, float(elapsed))


class Heartbeat:
    """Writes the heartbeat file at start and then every ``interval`` seconds.

    The first write happens in ``start`` itself, before it returns, so an
    attempt always leaves a heartbeat once it has begun. The thread is a
    daemon and stops on ``stop``; a failed write is retried at the next beat.
    """

    def __init__(
        self,
        path: Path,
        *,
        attempt_started_at: str,
        clock: Callable[[], float] = time.monotonic,
        interval: float = HEARTBEAT_INTERVAL_SECONDS,
    ) -> None:
        _parse_utc_text(attempt_started_at, label="heartbeat attempt_started_at")
        if not math.isfinite(interval) or interval <= 0:
            raise ProgramBenchRecordError("the heartbeat interval must be positive")
        self._path = Path(path)
        self._started_at = attempt_started_at
        self._clock = clock
        self._interval = interval
        self._origin = clock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def path(self) -> Path:
        return self._path

    def elapsed(self) -> float:
        return max(0.0, float(self._clock() - self._origin))

    def beat(self) -> None:
        write_heartbeat(
            self._path, attempt_started_at=self._started_at, elapsed_seconds=self.elapsed()
        )

    def _run(self) -> None:
        while not self._stop.wait(self._interval):
            try:
                self.beat()
            except (OSError, ProgramBenchRecordError):
                continue

    def start(self) -> None:
        if self._thread is not None:
            raise ProgramBenchRecordError("the heartbeat is already running")
        self.beat()
        self._thread = threading.Thread(
            target=self._run, name="programbench-heartbeat", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join()
        try:
            self.beat()
        except (OSError, ProgramBenchRecordError):
            pass


# ---------- checkpoint fingerprint ----------


def source_files_fingerprint(
    *, crucible_root: Path | None = None, assay_root: Path | None = None
) -> str:
    """Fingerprint of the crucible and Assay source a task's behaviour depends on."""

    root = Path(crucible_root) if crucible_root is not None else Path(__file__).resolve().parents[1]
    if assay_root is None:
        import assay

        assay_root = Path(assay.__file__).resolve().parent
    lock = root / "uv.lock"
    return canonical_fingerprint(
        {
            "crucible": {
                pattern: file_set_fingerprint(root, pattern) for pattern in CRUCIBLE_SOURCE_PATTERNS
            },
            "assay": file_set_fingerprint(Path(assay_root), "**/*.py"),
            "uv_lock": file_digest(lock) if lock.is_file() else None,
        }
    )


def task_fields(task: ProgramBenchTask) -> dict[str, Any]:
    return {
        "task_id": task.task_id,
        "repository": task.repository,
        "commit": task.commit,
        "language": task.language,
        "difficulty": task.difficulty,
        "reference_hashes": list(task.reference_hashes),
        "task_yaml_sha256": task.task_yaml_sha256,
    }


def programbench_checkpoint_fingerprint(
    *,
    task: ProgramBenchTask,
    image_reference: str | None,
    recipe_sha256: str | None,
    reference_hash_measured: str | None,
    driver_sha256: str,
    seed_spec_hashes: Sequence[str],
    observation_manifest_identity: str | None,
    settings: Mapping[str, Any],
    development_budget_digest: str,
    pricing_identity: str | None,
    routing_fingerprint: str,
    source_fingerprint: str,
) -> str:
    """``canonical_fingerprint`` over every input a task attempt depends on.

    Inputs measured inside the task (the measured reference hash, the
    observation manifest identity) are ``None`` in the fingerprint that a
    lifecycle row carries at the attempt's start; the same function with
    them filled gives the execution fingerprint for plan reuse.
    """

    return canonical_fingerprint(
        {
            "task": task_fields(task),
            "image_reference": image_reference,
            "recipe_sha256": recipe_sha256,
            "reference_hash_measured": reference_hash_measured,
            "reference_hashes_listed": list(task.reference_hashes),
            "driver_sha256": driver_sha256,
            "seed_spec_hashes": list(seed_spec_hashes),
            "observation_manifest_identity": observation_manifest_identity,
            "settings": dict(settings),
            "development_budget_digest": development_budget_digest,
            "pricing_identity": pricing_identity,
            "routing_fingerprint": routing_fingerprint,
            "source_fingerprint": source_fingerprint,
        }
    )


# ---------- resume ----------


RESUME_RUN = "run"
RESUME_SKIP = "skip"
RESUME_REFUSE = "refuse"


@dataclasses.dataclass(frozen=True)
class ResumeDecision:
    """What resume decided for one task and arm.

    ``status`` is the task status a skip or a refusal reports (a refusal is
    ``cascade_error``: it reruns only with a rerun reason). ``from_ledger``
    is true when the ledger made the task terminal.
    ``unaccounted_attempts`` names crashed attempts whose time could not be
    read and that only a rerun reason lets pass. ``rerun_reason_used`` is
    true when this task's rerun needed the operator's rerun reason (an
    earlier ``cascade_error``, a crashed attempt, fingerprint drift or an
    unaccounted attempt); only then may the attempt treat an earlier
    attempt's consumed state (the single-call marker) as void.
    """

    action: str
    status: str | None
    reason: str
    prior_wall_seconds: float
    from_ledger: bool = False
    unaccounted_attempts: tuple[str, ...] = ()
    rerun_reason_used: bool = False

    def to_payload(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "status": self.status,
            "reason": self.reason,
            "prior_wall_seconds": self.prior_wall_seconds,
            "from_ledger": self.from_ledger,
            "unaccounted_attempts": list(self.unaccounted_attempts),
            "rerun_reason_used": self.rerun_reason_used,
        }


def charged_wall_seconds(
    rows: Sequence[LifecycleRow], *, runs_root: Path
) -> tuple[float, tuple[str, ...]]:
    """Time the given attempts used, and the attempts whose time is unknown.

    A finished attempt counts its ``wall_seconds``. A running one (a crash)
    counts its heartbeat's elapsed time plus ``HEARTBEAT_GRACE_SECONDS``; a
    missing or unreadable heartbeat, or one of another attempt, makes it
    unaccounted, never zero.
    """

    total = 0.0
    unknown: list[str] = []
    for row in rows:
        if row.terminal:
            assert row.wall_seconds is not None
            total += row.wall_seconds
            continue
        beat = read_heartbeat(heartbeat_path(Path(runs_root) / row.run_id, row.task_key))
        if beat is None or beat.attempt_started_at != row.attempt_started_at:
            unknown.append(row.attempt_id)
            continue
        total += beat.elapsed_seconds + HEARTBEAT_GRACE_SECONDS
    return total, tuple(unknown)


def decide_resume(
    *,
    ledger: pb_eval.EvaluationLedger,
    rows: Sequence[LifecycleRow],
    task_id: str,
    arm: str,
    fingerprint: str,
    rerun_reason: str | None,
    runs_root: Path,
) -> ResumeDecision:
    """Apply the resume rules to one task and arm.

    1. The ledger decides first: an issued attempt makes the task
       ``submitted``, a hold ``integrity_held``; neither is ever rerun.
    2. Otherwise the latest lifecycle row: a reusable status is kept; a
       ``cascade_error`` or a ``task_interrupted`` attempt reruns only with a
       rerun reason, each skip naming its own status; so does a crashed
       ``running`` row, because the crashed attempt may already have paid
       for model roles; a retryable status (reached before any model call)
       reruns.
    3. A rerun of a row whose fingerprint differs needs a rerun reason.
    4. The time every earlier attempt used is charged; an attempt whose time
       cannot be read refuses the rerun unless a rerun reason is given.
    """

    _check_arm(arm)
    if rerun_reason is not None:
        _check_reason(rerun_reason, label="rerun reason")
    try:
        ledger.role_of(task_id)
    except pb_eval.ProgramBenchEvalError:
        return ResumeDecision(RESUME_REFUSE, STATUS_CASCADE_ERROR, "the task has no ledger role", 0.0)
    if ledger.entries_for(task_id, arm):
        return ResumeDecision(
            RESUME_SKIP, STATUS_SUBMITTED, "an attempt is issued in the ledger", 0.0, True
        )
    hold = ledger.hold_for(task_id, arm)
    if hold is not None:
        return ResumeDecision(
            RESUME_SKIP, STATUS_INTEGRITY_HELD, "the task is held in the ledger", 0.0, True
        )
    mine = [row for row in rows if row.task_id == task_id and row.arm == arm]
    if not mine:
        return ResumeDecision(RESUME_RUN, None, "no earlier attempt", 0.0)
    latest = mine[-1]
    if latest.status in REUSABLE_TASK_STATUSES:
        return ResumeDecision(RESUME_SKIP, latest.status, "the earlier result is kept", 0.0)
    if latest.status in RERUN_REASON_STATUSES and rerun_reason is None:
        return ResumeDecision(
            RESUME_SKIP, latest.status, _RERUN_REASON_SKIP_MESSAGES[latest.status], 0.0
        )
    drift = latest.fingerprint != fingerprint
    if drift and rerun_reason is None:
        return ResumeDecision(
            RESUME_REFUSE,
            STATUS_CASCADE_ERROR,
            "the checkpoint fingerprint changed; a rerun needs a rerun reason",
            0.0,
        )
    prior, unknown = charged_wall_seconds(mine, runs_root=runs_root)
    if unknown and rerun_reason is None:
        return ResumeDecision(
            RESUME_REFUSE,
            STATUS_CASCADE_ERROR,
            "an earlier attempt has no usable heartbeat; a rerun needs a rerun reason",
            prior,
            False,
            unknown,
        )
    if latest.status == STATUS_RUNNING and rerun_reason is None:
        return ResumeDecision(
            RESUME_REFUSE,
            STATUS_CASCADE_ERROR,
            "a crashed attempt reruns only with a rerun reason",
            prior,
        )
    used = bool(
        latest.status in RERUN_REASON_STATUSES
        or latest.status == STATUS_RUNNING
        or drift
        or unknown
    )
    return ResumeDecision(RESUME_RUN, None, "rerun", prior, False, unknown, used)


class TaskSummaryLike(Protocol):
    """What ``execute_task_with_checkpoint`` reads from a task's summary."""

    @property
    def status(self) -> str: ...

    def to_payload(self) -> dict[str, Any]: ...


@dataclasses.dataclass(frozen=True)
class CheckpointOutcome:
    """One task's result under the checkpoint rules.

    ``summary`` is the task summary when an attempt ran; otherwise ``status``
    and ``decision`` say why none ran. ``deadline_spec`` is what the attempt
    was given (the original limit less the time already used).
    """

    status: str
    decision: ResumeDecision | None
    summary: TaskSummaryLike | None
    attempt_id: str | None
    deadline_spec: TaskDeadlineSpec | None
    expiry: TaskDeadlineExpired | None
    wall_seconds: float
    bundle_error: str | None = None

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "resume": None if self.decision is None else self.decision.to_payload(),
            "attempt_id": self.attempt_id,
            "deadline": None if self.deadline_spec is None else self.deadline_spec.to_dict(),
            "expiry": None if self.expiry is None else self.expiry.to_dict(),
            "wall_seconds": self.wall_seconds,
            "bundle_error": self.bundle_error,
        }


def _rebuild_from_ledger(
    *,
    ledger: pb_eval.EvaluationLedger,
    rows: Sequence[LifecycleRow],
    lifecycle_path: Path,
    task: ProgramBenchTask,
    arm: str,
    status: str,
    run_dir: Path,
    fingerprint: str,
    spec_root: Path,
    now: Callable[[], datetime],
) -> str | None:
    """Write a final row for a ledger-terminal task whose row is missing and,
    for an issued attempt, its dispatch bundle. Returns a bundle error text."""

    mine = [row for row in rows if row.task_id == task.task_id and row.arm == arm]
    if not mine or mine[-1].status != status:
        append_lifecycle_row(
            lifecycle_path,
            LifecycleRow(
                task_id=task.task_id,
                arm=arm,
                attempt_id=secrets.token_hex(16),
                run_id=Path(run_dir).name,
                task_key=task_key(task.task_id),
                attempt_started_at=utc_text(now()),
                status=status,
                wall_seconds=0.0,
                prior_wall_seconds=0.0,
                fingerprint=fingerprint,
                rerun_reason=None,
                rebuilt=True,
            ),
        )
    if status != STATUS_SUBMITTED:
        return None
    attempt = ledger.entries_for(task.task_id, arm)[-1].attempt
    dispatch_dir = task_evidence_dir(run_dir, task_key(task.task_id)) / DISPATCH_DIR_NAME
    try:
        existing = read_bounded(dispatch_dir / DISPATCH_ATTEMPT_NAME, limit=MAX_HEARTBEAT_BYTES)
    except (OSError, ProgramBenchRecordError):
        existing = b""
    if existing == _canonical_json(attempt.to_payload()):
        return None
    try:
        regenerate_dispatch_bundle(spec_root=spec_root, attempt=attempt, dispatch_dir=dispatch_dir)
    except (OSError, ValueError) as exc:
        return str(exc)
    return None


def execute_task_with_checkpoint(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    spec_root: Path,
    task: ProgramBenchTask,
    arm: str,
    image_digest_pin: str | None,
    task_budget_usd: float,
    deadline_spec: TaskDeadlineSpec,
    exploration_allowed: bool,
    fingerprint: str,
    run_task: Callable[..., TaskSummaryLike],
    run_docker: Callable[..., Any] | None = None,
    clock: Callable[[], float] = time.monotonic,
    now: Callable[[], datetime] = _utc_now,
    lease: Callable[..., contextlib.AbstractContextManager[Any]] = task_execution_lease,
    heartbeat_interval: float = HEARTBEAT_INTERVAL_SECONDS,
) -> CheckpointOutcome:
    """Run one task under its lease and the resume rules.

    Under ``task_execution_lease(spec_root, namespace="programbench/<arm>")``:
    the ledger and the lifecycle file (``args.lifecycle_out``) decide whether
    the task runs (``decide_resume``); a ledger-terminal task gets a rebuilt
    row and, if issued, its bundle again. Before an attempt runs, the time
    already used is subtracted from ``deadline_spec`` (``remaining_spec``;
    an expiry ends the task as ``task_deadline_expired`` without running it),
    the attempt's ``running`` row is written and its heartbeat started. Then
    ``run_task`` (``run_programbench_task``) is called with its own keyword
    arguments (``args`` is a copy carrying ``programbench_attempt_started_at``
    and ``programbench_rerun_reason_used``), and the attempt's final row
    records the summary's status and
    the attempt's wall time. A busy lease is ``task_lease_busy`` with nothing
    touched.
    """

    _check_arm(arm)
    lifecycle_path = Path(args.lifecycle_out)
    rerun_reason = getattr(args, "rerun_reason", None)
    key = task_key(task.task_id)
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(
                lease(spec_root, namespace=f"programbench/{arm}", task_id=task.task_id)
            )
        except TaskLeaseBusy:
            return CheckpointOutcome(STATUS_LEASE_BUSY, None, None, None, None, None, 0.0)
        return _execute_under_lease(
            args=args,
            run_dir=run_dir,
            spec_root=spec_root,
            task=task,
            arm=arm,
            image_digest_pin=image_digest_pin,
            task_budget_usd=task_budget_usd,
            deadline_spec=deadline_spec,
            exploration_allowed=exploration_allowed,
            fingerprint=fingerprint,
            run_task=run_task,
            run_docker=run_docker,
            clock=clock,
            now=now,
            heartbeat_interval=heartbeat_interval,
            lifecycle_path=lifecycle_path,
            rerun_reason=rerun_reason,
            key=key,
        )
    raise AssertionError("unreachable")


def _execute_under_lease(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    spec_root: Path,
    task: ProgramBenchTask,
    arm: str,
    image_digest_pin: str | None,
    task_budget_usd: float,
    deadline_spec: TaskDeadlineSpec,
    exploration_allowed: bool,
    fingerprint: str,
    run_task: Callable[..., TaskSummaryLike],
    run_docker: Callable[..., Any] | None,
    clock: Callable[[], float],
    now: Callable[[], datetime],
    heartbeat_interval: float,
    lifecycle_path: Path,
    rerun_reason: str | None,
    key: str,
) -> CheckpointOutcome:
    ledger, _digest = load_ledger(spec_root)
    rows = read_lifecycle(lifecycle_path)
    decision = decide_resume(
        ledger=ledger,
        rows=rows,
        task_id=task.task_id,
        arm=arm,
        fingerprint=fingerprint,
        rerun_reason=rerun_reason,
        runs_root=Path(spec_root) / "runs",
    )
    if decision.action != RESUME_RUN:
        bundle_error = None
        if decision.from_ledger and decision.status is not None:
            bundle_error = _rebuild_from_ledger(
                ledger=ledger,
                rows=rows,
                lifecycle_path=lifecycle_path,
                task=task,
                arm=arm,
                status=decision.status,
                run_dir=run_dir,
                fingerprint=fingerprint,
                spec_root=spec_root,
                now=now,
            )
        return CheckpointOutcome(
            decision.status or STATUS_CASCADE_ERROR,
            decision,
            None,
            None,
            None,
            None,
            0.0,
            bundle_error,
        )
    started = utc_text(now())
    attempt_id = secrets.token_hex(16)
    remaining = remaining_spec(
        deadline_spec, prior_wall_seconds=decision.prior_wall_seconds, step="resume"
    )

    def row(status: str, wall_seconds: float | None) -> LifecycleRow:
        return LifecycleRow(
            task_id=task.task_id,
            arm=arm,
            attempt_id=attempt_id,
            run_id=Path(run_dir).name,
            task_key=key,
            attempt_started_at=started,
            status=status,
            wall_seconds=wall_seconds,
            prior_wall_seconds=decision.prior_wall_seconds,
            fingerprint=fingerprint,
            rerun_reason=rerun_reason,
        )

    if isinstance(remaining, TaskDeadlineExpired):
        append_lifecycle_row(lifecycle_path, row(STATUS_DEADLINE_EXPIRED, 0.0))
        return CheckpointOutcome(
            STATUS_DEADLINE_EXPIRED, decision, None, attempt_id, None, remaining, 0.0
        )
    append_lifecycle_row(lifecycle_path, row(STATUS_RUNNING, None))
    origin = clock()
    heartbeat = Heartbeat(
        heartbeat_path(Path(run_dir), key),
        attempt_started_at=started,
        clock=clock,
        interval=heartbeat_interval,
    )
    heartbeat.start()
    extra: dict[str, Any] = {} if run_docker is None else {"run_docker": run_docker}
    # The attempt gets its own copy of the run's arguments carrying what only
    # this attempt knows: its row's start, and whether its rerun needed the
    # operator's reason. The run's arguments stay unchanged for other tasks.
    attempt_args = argparse.Namespace(**vars(args))
    attempt_args.programbench_attempt_started_at = started
    attempt_args.programbench_rerun_reason_used = decision.rerun_reason_used
    raised: BaseException | None = None
    summary: TaskSummaryLike | None = None
    try:
        summary = run_task(
            args=attempt_args,
            run_dir=run_dir,
            spec_root=spec_root,
            task=task,
            arm=arm,
            image_digest_pin=image_digest_pin,
            task_budget_usd=task_budget_usd,
            deadline_spec=remaining,
            prior_wall_seconds=decision.prior_wall_seconds,
            exploration_allowed=exploration_allowed,
            **extra,
        )
    except BaseException as exc:  # noqa: BLE001 - re-raised below, after the row
        raised = exc
    finally:
        heartbeat.stop()
    wall = max(0.0, float(clock() - origin))
    if raised is not None:
        # An interrupted task ran its clean-up and put its summary on the
        # exception: its final row is written before the interrupt goes on.
        # Without a summary (the clean-up was abandoned) the row stays
        # ``running`` and resume treats it as a crashed attempt.
        attached = signals.attached(raised, signals.TASK_SUMMARY_ATTRIBUTE)
        attached_status = getattr(attached, "status", None)
        if isinstance(attached_status, str) and attached_status in TASK_STATUSES:
            with signals.InterruptWindow():
                append_lifecycle_row(lifecycle_path, row(attached_status, wall))
            signals.attach(
                raised,
                signals.CHECKPOINT_ATTRIBUTE,
                CheckpointOutcome(
                    attached_status, decision, cast(TaskSummaryLike, attached), attempt_id, remaining, None, wall
                ),
            )
        raise raised
    assert summary is not None
    status = summary.status
    if status not in TASK_STATUSES:
        raise ProgramBenchRecordError("the task summary has a status outside the task statuses")
    append_lifecycle_row(lifecycle_path, row(status, wall))
    return CheckpointOutcome(status, decision, summary, attempt_id, remaining, None, wall)


# ---------- child cost ----------


def child_cost(
    run_dir: Path, operation_id: str, workflow: str
) -> tuple[dict[str, Any] | None, _outcome.WorkflowOutcome | None, Path | None]:
    """Cost data and identity of a saga-bound child run.

    The parent saga is the only authority for which run is the child; the
    cost is read from the child's ``summary.json`` ``costs`` (or its
    ``partial_summary.costs`` after a failure). An unbound or mismatched
    child gives ``(None, None, None)``; an unreadable summary keeps the
    outcome and directory.
    """

    try:
        outcome = _outcome.child_outcome(run_dir, operation_id)
        child_dir = _outcome.child_run_dir(run_dir, operation_id)
    except ValueError:
        return None, None, None
    if outcome.workflow != workflow:
        return None, None, None
    try:
        summary = strict_json(
            read_bounded(Path(child_dir) / "summary.json", limit=MAX_ENVELOPE_BYTES),
            label="child summary",
        )
    except (OSError, ProgramBenchRecordError):
        return None, outcome, Path(child_dir)
    if type(summary) is not dict:
        return None, outcome, Path(child_dir)
    source: Any = summary
    if not isinstance(source.get("costs"), dict):
        partial = summary.get("partial_summary")
        if isinstance(partial, dict):
            source = partial
    costs = source.get("costs")
    return (costs if isinstance(costs, dict) else None), outcome, Path(child_dir)


def copy_evidence_file(source: Path, destination: Path, *, limit: int) -> int:
    """Copy one bounded regular file without following a link; returns its size."""

    data = read_bounded(Path(source), limit=limit)
    Path(destination).parent.mkdir(parents=True, exist_ok=True)
    write_atomic_bytes(Path(destination), data)
    return len(data)


__all__ = [
    "ARCHIVE_PLACEHOLDER",
    "CRUCIBLE_SOURCE_PATTERNS",
    "EVALUATOR_LEDGER_PLACEHOLDER",
    "HEARTBEAT_GRACE_SECONDS",
    "HEARTBEAT_INTERVAL_SECONDS",
    "INGESTED_STATUS",
    "INGEST_REFUSED_STATUS",
    "LEDGER_DIR",
    "LIFECYCLE_SCHEMA",
    "PRICING_IDENTITY_UNBOUND",
    "QUARANTINE_PLACEHOLDER",
    "REUSABLE_TASK_STATUSES",
    "RETRYABLE_TASK_STATUSES",
    "TASK_STATUSES",
    "WORKFLOW_ARMS",
    "ArchiveOutcome",
    "CheckpointOutcome",
    "DispatchBundle",
    "Heartbeat",
    "HoldOrIssue",
    "IngestOutcome",
    "IntegrityRecord",
    "LedgerError",
    "LifecycleRow",
    "ProgramBenchRecordError",
    "RecordRefs",
    "RecordStamp",
    "ResumeDecision",
    "append_lifecycle_row",
    "build_archive",
    "child_cost",
    "collect_replay_findings",
    "commit_task_record",
    "create_ledger",
    "decide_resume",
    "execute_task_with_checkpoint",
    "hold_or_issue",
    "ingest_line",
    "load_ledger",
    "load_verified_selection",
    "programbench_checkpoint_fingerprint",
    "read_heartbeat",
    "read_lifecycle",
    "read_task_record",
    "record_freeze",
    "record_integrity",
    "source_files_fingerprint",
    "task_corpus_dir",
    "task_key",
    "update_ledger",
    "validate_lifecycle_row",
    "verify_selection",
    "write_dispatch_bundle",
    "write_heartbeat",
    "write_suite_report",
]
