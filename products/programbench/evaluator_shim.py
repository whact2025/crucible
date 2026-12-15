# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Run the official ProgramBench evaluator once and print one line of counts.

This file is standalone. It imports only the Python standard library, plus the
evaluator package ``programbench`` lazily, inside the evaluating child process.
It calls Docker through ``subprocess``. It never imports crucible: it is copied
to the machine that holds the evaluator and run there by path::

    <venv>/bin/python -I evaluator_shim.py evaluate \\
        --task-id <task id> --arm <null|dryrun|A|B|C> \\
        --attempt-nonce <64 hex> --archive <submission.tar.gz> \\
        --image-digest sha256:<64 hex> --tests-revision <40 hex> \\
        --quarantine <directory> --ledger <file> \\
        [--repeat-reason <text>] [--timeout-seconds <60..172800>]

Every path is absolute. Options are given as separate ``--name value`` pairs,
each at most once.

What one run does, in order:

1. Refusals before any work. The arguments are checked; the installed
   ``programbench`` distribution must be exactly version 1.2.5 and must be a
   build whose scoring drops test results that are not in a task's test list
   (two builds carry that version number; the older one also counts tests a
   submission wrote itself; the check reads the package's source text and
   does not import it); the quarantine
   directory must be a real directory of this user with no group or other
   access; the archive must be a regular file of 1 byte to 64 MiB; the
   attempt's run directory must not exist yet. Then, holding an exclusive
   ``flock`` on the ledger file (so two shims of one machine cannot both pass
   the checks), the ledger must be well formed, must not know the nonce, and
   must not hold an earlier attempt for the same (task id, arm) unless
   ``--repeat-reason`` is given (a reason without an earlier attempt is
   refused as well). A refusal prints one line
   ``{"refusal": <code>, "status": "refused"}`` and exits with status 2.
2. Under the same lock the attempt is appended to the ledger (one
   ``O_APPEND`` write, then ``fsync``). From here on the attempt is consumed,
   even by a crash. If the append fails after its bytes reached the file, the
   attempt is consumed too: it is not evaluated and is reported as
   ``harness_failed`` with ``internal``.
3. A fresh run directory ``<quarantine>/attempt-<nonce>`` is created with
   mode 0700. It holds a one-instance run tree with the archive bytes that
   were hashed, the Hugging Face cache (``HF_HOME``), a temporary directory,
   and every file the evaluator writes or prints.
4. The evaluator containers of this task and its compiled images present
   before the run are listed, and the image the evaluator's tag names, if
   any, is recorded. The task image is pulled by its pinned digest, tagged
   with the tag the evaluator selects, and its ``RepoDigests`` must contain
   the pinned digest. The same check runs again after the evaluation, and the
   image id must not have changed. The tag is shared by every user of the
   Docker daemon, so after the run it is pointed back at the image it named
   before, when that was another image; it is moved only for the duration of
   the run. When the tag named no image before the run, the tag is removed
   again afterwards, and so is the digest reference unless that reference was
   already present before the pull: an image only this run brought in does
   not stay behind, and one somebody else pulled is left to them. Another
   user's evaluator that pulls the tag during the run makes the post-run
   check fail with ``digest_mismatch``.
5. The evaluator runs in a child process (this file, ``child`` command) with a
   reduced environment: a short allowlist of the parent's variables (search
   path, home, locale, Docker client and proxy settings), ``HF_HOME`` and
   ``TMPDIR`` inside the run directory, and ``PROGRAMBENCH_HF_REVISION`` set
   to the pinned tests revision. No other ``PROGRAMBENCH_*`` variable passes,
   so ``PROGRAMBENCH_BLOB_DIR`` is never set (an empty blob directory would
   disable the download) and the package's other settings keep their
   defaults. The package reads these variables when it is imported, which is
   why it runs in a child process that imports it fresh. The child's standard
   output and error are files inside the run directory: the evaluator's table
   and warnings name test branches, and nothing of it reaches this process's
   output. The child is killed with its process group when the timeout
   expires or the wait is interrupted. Through a Python audit hook on process
   creation, the child records in its run directory the container names
   (``--name``) and compiled image references that its own ``docker``
   commands name.
6. The child calls ``run_eval_batch`` on the one-instance run tree, with
   ``force`` off and ``summarize_only`` off, and scores the result file only
   through the package's own functions: ``submission.test_results_map``
   (which applies ``for_branches``, ``only_expected`` and ``without_ignored``)
   for the counts and ``submission.score_instance`` for the score, which must
   equal the counts' quotient exactly.
7. Containers and compiled images of this task that are new since step 4
   and that the child recorded are removed: containers named like the
   evaluator's (``programbench-<12 hex>``) whose image is this task's image
   or one of its compiled images, and compiled images
   ``programbench-compiled/<task id>:<12 hex>``. The machine is shared, so a
   new object of this task that the child did not record (another user's
   evaluation of the same task, for example) is left in place and only
   counted in a note in the run directory. Nothing is pruned and nothing is
   removed by name prefix alone.
8. The terminal state is appended to the ledger and one line of JSON is
   printed (exit status 0), whether the task was evaluated or not. An
   interrupt or a termination signal (``SIGTERM``, ``SIGHUP``) after step 2
   ends the run the same way, as ``harness_failed`` with ``internal``.

The printed line has exactly the keys of ``LINE_FIELDS``. ``status`` is
``evaluated`` or ``harness_failed``; a harness failure carries one code of
``HARNESS_FAILURES`` and no counts. ``score`` is the exact string
``"<n_passed>/<n_tests>"`` (unreduced) rather than a float: the two integers
are exact and the reader recomputes every derived figure from them.
``top_error_code`` is one of the evaluator's own build-step codes, the
fixed token ``other`` for a code outside that set, or null.
``n_branch_errors`` is the number of active test branches with at least one
recorded branch error. ``executable_hash`` is the evaluator's hash of the
built program when it is 64 lowercase hex digits, else null. No test name,
branch id, path, exception text or evaluator message is ever printed.

Decisions taken here: an evaluated task must count at least one test (a
result with none is ``no_counted_tests``); a post-run digest mismatch wins
over every other outcome of the run; a timeout raised inside the package, or
logged with its exception by any logger, is reported as ``timeout`` only when
no result file was written, because the package writes the file only for a
completed evaluation and handles some timeouts on its way to one.

The ledger guards the runs of one account against repeats and races. It does
not bind an operator who points a run at another ledger file; the line names
no ledger. Crucible's own record accepts one line per nonce and is the
authority on which attempt counts.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import logging
import os
import re
import signal
import stat
import subprocess
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

try:
    import fcntl
except ImportError:  # not POSIX: the shim refuses before touching the ledger
    fcntl = None  # type: ignore[assignment]

SUPPORTED_PROGRAMBENCH_VERSION = "1.2.5"
DISTRIBUTION_NAME = "programbench"
IMAGE_ORGANISATION = "programbench"
IMAGE_TAG = "task_cleanroom_v6"
COMPILED_IMAGE_PREFIX = "programbench-compiled/"

ARMS = ("null", "dryrun", "A", "B", "C")
STATUS_EVALUATED = "evaluated"
STATUS_HARNESS_FAILED = "harness_failed"
STATUS_REFUSED = "refused"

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
"""Why a consumed attempt produced no evaluation."""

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
"""The evaluator's top-level (build step) error codes in version 1.2.5."""

OTHER_ERROR_CODE = "other"

REFUSALS = frozenset(
    {
        "archive_unsafe",
        "bad_arguments",
        "internal",
        "ledger_malformed",
        "ledger_nonce_reused",
        "ledger_repeat",
        "ledger_unexpected_reason",
        "package_missing",
        "quarantine_unsafe",
        "run_directory_exists",
        "scoring_step_missing",
        "version_mismatch",
    }
)

LINE_FIELDS = (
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
)
REFUSAL_FIELDS = ("refusal", "status")

MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_LEDGER_BYTES = 16 * 1024 * 1024
MAX_LEDGER_LINE_BYTES = 4096
MAX_REASON_LENGTH = 200
MAX_PATH_LENGTH = 4096
DEFAULT_TIMEOUT_SECONDS = 21_600
MIN_TIMEOUT_SECONDS = 60
MAX_TIMEOUT_SECONDS = 172_800
MAX_COUNT = 10_000_000

_PULL_TIMEOUT_SECONDS = 3600.0
_DOCKER_TIMEOUT_SECONDS = 120.0
_MAX_DOCKER_OUTPUT = 4 * 1024 * 1024

_SAFE_PART = r"[a-z0-9]+(?:[._-][a-z0-9]+)*"
_TASK_ID = re.compile(rf"{_SAFE_PART}__{_SAFE_PART}\.[0-9a-f]{{7}}\Z")
_MAX_TASK_ID_LENGTH = 96
_NONCE = re.compile(r"[0-9a-f]{64}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
_REVISION = re.compile(r"[0-9a-f]{40}\Z")
_TIMEOUT = re.compile(r"[1-9][0-9]{0,5}\Z")
_REASON = re.compile(r"[\x20-\x7e]+\Z")
_UTC_TEXT = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z\Z")
_UTC_FORMAT = "%Y-%m-%dT%H:%M:%S.%fZ"
_CONTAINER_NAME = re.compile(r"programbench-[0-9a-f]{12}\Z")
_CONTAINER_ID = re.compile(r"[0-9a-f]{64}\Z")
_COMPILED_TAG = re.compile(r"[0-9a-f]{12}\Z")

# Variables of the parent environment the evaluator and the Docker client may
# see. Everything else, every PROGRAMBENCH_* variable included, is dropped.
_PASSED_ENVIRONMENT = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TZ",
        "DOCKER_HOST",
        "DOCKER_CONTEXT",
        "DOCKER_CONFIG",
        "DOCKER_CERT_PATH",
        "DOCKER_TLS_VERIFY",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
    }
)
_DEFAULT_PATH = "/usr/local/bin:/usr/bin:/bin"

_STARTED_FIELDS = frozenset(
    {
        "event",
        "attempt_nonce",
        "iid",
        "arm",
        "archive_sha256",
        "image_digest",
        "hf_revision",
        "repeat_reason",
        "at",
    }
)
_FINISHED_FIELDS = frozenset(
    {"event", "attempt_nonce", "status", "harness_failure", "at"}
)

_CHILD_RESULT_NAME = "child-result.json"
_CHILD_OUTCOMES = frozenset(
    {
        "scored",
        "missing_result",
        "timeout",
        "internal",
        "no_counted_tests",
        "score_disagreement",
    }
)
_CHILD_FIELDS = frozenset(
    {
        "outcome",
        "n_tests",
        "n_passed",
        "n_branch_errors",
        "top_error_code",
        "executable_hash",
    }
)


class ShimRefusal(Exception):
    """A refusal before any work. ``code`` is one of ``REFUSALS``."""

    def __init__(self, code: str) -> None:
        if code not in REFUSALS:
            code = "internal"
        super().__init__(code)
        self.code = code


class _HarnessFailure(Exception):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code if code in HARNESS_FAILURES else "internal"


# ---------- small pure helpers ----------


def image_repository(task_id: str) -> str:
    """The task image's repository name, as the evaluator derives it."""

    return f"{IMAGE_ORGANISATION}/{task_id.replace('__', '_1776_')}"


def _is_task_id(value: Any) -> bool:
    return (
        type(value) is str
        and len(value) <= _MAX_TASK_ID_LENGTH
        and value.count("__") == 1
        and _TASK_ID.fullmatch(value) is not None
    )


def _canonical(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False
    )


def _refusal_payload(code: str) -> dict[str, Any]:
    return {"refusal": code if code in REFUSALS else "internal", "status": STATUS_REFUSED}


def _utc_text(moment: datetime) -> str:
    offset = moment.utcoffset()
    if offset is None or offset.total_seconds() != 0:
        raise ValueError("clock must return an aware UTC time")
    # Formatted field by field: strftime("%Y") does not zero-pad years below
    # 1000 on every C library, and the text must match _UTC_TEXT.
    utc = moment.astimezone(timezone.utc)
    return (
        f"{utc.year:04d}-{utc.month:02d}-{utc.day:02d}T"
        f"{utc.hour:02d}:{utc.minute:02d}:{utc.second:02d}.{utc.microsecond:06d}Z"
    )


def _is_utc_text(value: Any) -> bool:
    if type(value) is not str or not _UTC_TEXT.fullmatch(value):
        return False
    try:
        datetime.strptime(value, _UTC_FORMAT)
    except ValueError:
        return False
    return True


def _strict_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError("repeated key")
        out[key] = value
    return out


def _reject_constant(_name: str) -> Any:
    raise ValueError("non-finite number")


def _strict_json(text: str) -> Any:
    return json.loads(
        text, object_pairs_hook=_strict_pairs, parse_constant=_reject_constant
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _count(value: Any) -> bool:
    return type(value) is int and 0 <= value <= MAX_COUNT


# ---------- arguments ----------


@dataclass(frozen=True)
class EvaluateArguments:
    """The validated arguments of one ``evaluate`` call."""

    task_id: str
    arm: str
    attempt_nonce: str
    archive: Path
    image_digest: str
    tests_revision: str
    quarantine: Path
    ledger: Path
    repeat_reason: str | None
    timeout_seconds: int


_OPTIONS = {
    "--task-id": "task_id",
    "--arm": "arm",
    "--attempt-nonce": "attempt_nonce",
    "--archive": "archive",
    "--image-digest": "image_digest",
    "--tests-revision": "tests_revision",
    "--quarantine": "quarantine",
    "--ledger": "ledger",
    "--repeat-reason": "repeat_reason",
    "--timeout-seconds": "timeout_seconds",
}
_OPTIONAL = frozenset({"repeat_reason", "timeout_seconds"})


def _absolute_path(value: str) -> Path:
    if (
        not value
        or len(value) > MAX_PATH_LENGTH
        or "\0" in value
        or not os.path.isabs(value)
    ):
        raise ShimRefusal("bad_arguments")
    return Path(os.path.normpath(value))


def parse_arguments(argv: Sequence[str]) -> EvaluateArguments:
    """Parse ``evaluate --name value ...``; refuse anything else."""

    if len(argv) < 1 or argv[0] != "evaluate" or (len(argv) - 1) % 2:
        raise ShimRefusal("bad_arguments")
    raw: dict[str, str] = {}
    for index in range(1, len(argv), 2):
        option, value = argv[index], argv[index + 1]
        name = _OPTIONS.get(option) if type(option) is str else None
        if name is None or name in raw or type(value) is not str:
            raise ShimRefusal("bad_arguments")
        raw[name] = value
    if set(_OPTIONS.values()) - _OPTIONAL - set(raw):
        raise ShimRefusal("bad_arguments")
    task_id = raw["task_id"]
    if not _is_task_id(task_id):
        raise ShimRefusal("bad_arguments")
    if raw["arm"] not in ARMS:
        raise ShimRefusal("bad_arguments")
    if not _NONCE.fullmatch(raw["attempt_nonce"]):
        raise ShimRefusal("bad_arguments")
    if not _DIGEST.fullmatch(raw["image_digest"]):
        raise ShimRefusal("bad_arguments")
    if not _REVISION.fullmatch(raw["tests_revision"]):
        raise ShimRefusal("bad_arguments")
    reason = raw.get("repeat_reason")
    if reason is not None and (
        len(reason) > MAX_REASON_LENGTH or not _REASON.fullmatch(reason)
    ):
        raise ShimRefusal("bad_arguments")
    timeout = DEFAULT_TIMEOUT_SECONDS
    if "timeout_seconds" in raw:
        if not _TIMEOUT.fullmatch(raw["timeout_seconds"]):
            raise ShimRefusal("bad_arguments")
        timeout = int(raw["timeout_seconds"])
        if not MIN_TIMEOUT_SECONDS <= timeout <= MAX_TIMEOUT_SECONDS:
            raise ShimRefusal("bad_arguments")
    return EvaluateArguments(
        task_id=task_id,
        arm=raw["arm"],
        attempt_nonce=raw["attempt_nonce"],
        archive=_absolute_path(raw["archive"]),
        image_digest=raw["image_digest"],
        tests_revision=raw["tests_revision"],
        quarantine=_absolute_path(raw["quarantine"]),
        ledger=_absolute_path(raw["ledger"]),
        repeat_reason=reason,
        timeout_seconds=timeout,
    )


# ---------- ledger ----------


def _valid_started(record: dict[str, Any]) -> bool:
    reason = record["repeat_reason"]
    return (
        set(record) == _STARTED_FIELDS
        and type(record["attempt_nonce"]) is str
        and _NONCE.fullmatch(record["attempt_nonce"]) is not None
        and _is_task_id(record["iid"])
        and record["arm"] in ARMS
        and type(record["archive_sha256"]) is str
        and _SHA256.fullmatch(record["archive_sha256"]) is not None
        and type(record["image_digest"]) is str
        and _DIGEST.fullmatch(record["image_digest"]) is not None
        and type(record["hf_revision"]) is str
        and _REVISION.fullmatch(record["hf_revision"]) is not None
        and (
            reason is None
            or (
                type(reason) is str
                and len(reason) <= MAX_REASON_LENGTH
                and _REASON.fullmatch(reason) is not None
            )
        )
        and _is_utc_text(record["at"])
    )


def _valid_finished(record: dict[str, Any]) -> bool:
    status = record["status"]
    failure = record["harness_failure"]
    return (
        set(record) == _FINISHED_FIELDS
        and type(record["attempt_nonce"]) is str
        and _NONCE.fullmatch(record["attempt_nonce"]) is not None
        and status in (STATUS_EVALUATED, STATUS_HARNESS_FAILED)
        and (
            (status == STATUS_EVALUATED and failure is None)
            or (
                status == STATUS_HARNESS_FAILED
                and type(failure) is str
                and failure in HARNESS_FAILURES
            )
        )
        and _is_utc_text(record["at"])
    )


def read_ledger(path: Path) -> tuple[dict[str, Any], ...]:
    """Read and validate the evaluator-side ledger.

    A missing file is an empty ledger. Anything else that is not a regular
    file of well-formed records, each line ending in a newline, refuses with
    ``ledger_malformed``.
    """

    try:
        before = os.lstat(path)
    except FileNotFoundError:
        return ()
    except OSError:
        raise ShimRefusal("ledger_malformed") from None
    if not stat.S_ISREG(before.st_mode) or before.st_size > MAX_LEDGER_BYTES:
        raise ShimRefusal("ledger_malformed")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        raise ShimRefusal("ledger_malformed") from None
    try:
        data = _read_descriptor(descriptor)
    finally:
        os.close(descriptor)
    return _parse_ledger(data)


def _read_descriptor(descriptor: int) -> bytes:
    """Read a ledger from its start, at most one byte past the size limit."""

    os.lseek(descriptor, 0, os.SEEK_SET)
    chunks: list[bytes] = []
    remaining = MAX_LEDGER_BYTES + 1
    while remaining > 0:
        chunk = os.read(descriptor, min(remaining, 1 << 20))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _parse_ledger(data: bytes) -> tuple[dict[str, Any], ...]:
    if len(data) > MAX_LEDGER_BYTES or (data and not data.endswith(b"\n")):
        raise ShimRefusal("ledger_malformed")
    records: list[dict[str, Any]] = []
    started: dict[str, dict[str, Any]] = {}
    finished: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    for raw_line in data.split(b"\n")[:-1]:
        if not raw_line or len(raw_line) + 1 > MAX_LEDGER_LINE_BYTES:
            raise ShimRefusal("ledger_malformed")
        try:
            record = _strict_json(raw_line.decode("utf-8", errors="strict"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            raise ShimRefusal("ledger_malformed") from None
        if type(record) is not dict or "event" not in record:
            raise ShimRefusal("ledger_malformed")
        event = record["event"]
        if event == "started" and set(record) == _STARTED_FIELDS and _valid_started(record):
            nonce = record["attempt_nonce"]
            pair = (record["iid"], record["arm"])
            if nonce in started:
                raise ShimRefusal("ledger_malformed")
            if pair in pairs and record["repeat_reason"] is None:
                raise ShimRefusal("ledger_malformed")
            if pair not in pairs and record["repeat_reason"] is not None:
                raise ShimRefusal("ledger_malformed")
            started[nonce] = record
            pairs.add(pair)
        elif (
            event == "finished"
            and set(record) == _FINISHED_FIELDS
            and _valid_finished(record)
        ):
            nonce = record["attempt_nonce"]
            if nonce not in started or nonce in finished:
                raise ShimRefusal("ledger_malformed")
            finished.add(nonce)
        else:
            raise ShimRefusal("ledger_malformed")
        records.append(record)
    return tuple(records)


def check_ledger(records: Sequence[Mapping[str, Any]], args: EvaluateArguments) -> None:
    """Refuse a reused nonce, and a repeat of (task id, arm) without a reason."""

    earlier = False
    for record in records:
        if record["event"] != "started":
            continue
        if record["attempt_nonce"] == args.attempt_nonce:
            raise ShimRefusal("ledger_nonce_reused")
        if record["iid"] == args.task_id and record["arm"] == args.arm:
            earlier = True
    if earlier and args.repeat_reason is None:
        raise ShimRefusal("ledger_repeat")
    if not earlier and args.repeat_reason is not None:
        raise ShimRefusal("ledger_unexpected_reason")


def lock_ledger(path: Path) -> int:
    """Open the ledger for appending, creating it, and hold an exclusive lock.

    Returns the descriptor; closing it releases the lock. Every shim run that
    reads, checks or appends to the ledger holds this lock, so a check and
    the append that follows it are one step for every other run.
    """

    if fcntl is None:
        raise ShimRefusal("internal")
    flags = (
        os.O_RDWR
        | os.O_APPEND
        | os.O_CREAT
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        descriptor = os.open(path, flags, 0o600)
    except OSError:
        raise ShimRefusal("ledger_malformed") from None
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise ShimRefusal("ledger_malformed")
        fcntl.flock(descriptor, fcntl.LOCK_EX)
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _write_record(descriptor: int, record: Mapping[str, Any]) -> None:
    line = (_canonical(record) + "\n").encode("ascii")
    if len(line) > MAX_LEDGER_LINE_BYTES:
        raise ValueError("ledger record is too long")
    written = os.write(descriptor, line)
    if written != len(line):
        raise OSError("short write to the ledger")
    os.fsync(descriptor)


def append_ledger(path: Path, record: Mapping[str, Any]) -> None:
    """Append one record under the ledger lock: one ``O_APPEND`` write, ``fsync``."""

    descriptor = lock_ledger(path)
    try:
        _write_record(descriptor, record)
    finally:
        os.close(descriptor)


# ---------- docker ----------


@dataclass(frozen=True)
class DockerResult:
    """Exit status and standard output of one Docker client call."""

    returncode: int
    stdout: bytes


DockerRunner = Callable[[Sequence[str], float, Mapping[str, str]], DockerResult]


def run_docker(
    args: Sequence[str], timeout: float, environment: Mapping[str, str]
) -> DockerResult:
    """Run ``docker <args>``; standard error is discarded, never echoed."""

    completed = subprocess.run(
        ["docker", *args],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        timeout=timeout,
        env=dict(environment),
        check=False,
    )
    return DockerResult(completed.returncode, completed.stdout[:_MAX_DOCKER_OUTPUT])


def _docker(
    docker: DockerRunner,
    args: Sequence[str],
    environment: Mapping[str, str],
    *,
    timeout: float = _DOCKER_TIMEOUT_SECONDS,
) -> bytes:
    try:
        result = docker(list(args), timeout, environment)
    except (OSError, subprocess.SubprocessError):
        raise _HarnessFailure("docker_failed") from None
    if result.returncode != 0:
        raise _HarnessFailure("docker_failed")
    return result.stdout


def inspect_image(
    docker: DockerRunner, reference: str, environment: Mapping[str, str]
) -> tuple[str, tuple[str, ...]]:
    """Return the image id and ``RepoDigests`` of one local image reference."""

    output = _docker(docker, ["image", "inspect", reference], environment)
    try:
        payload = json.loads(output.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, ValueError, RecursionError):
        raise _HarnessFailure("docker_failed") from None
    if type(payload) is not list or len(payload) != 1 or type(payload[0]) is not dict:
        raise _HarnessFailure("docker_failed")
    image_id = payload[0].get("Id")
    digests = payload[0].get("RepoDigests")
    if (
        type(image_id) is not str
        or not _DIGEST.fullmatch(image_id)
        or type(digests) is not list
        or not all(type(item) is str for item in digests)
    ):
        raise _HarnessFailure("docker_failed")
    return image_id, tuple(digests)


def tagged_image_id(
    docker: DockerRunner, task_id: str, environment: Mapping[str, str]
) -> str | None:
    """The image id the evaluator's tag names now; None when there is no such tag."""

    try:
        image_id, _digests = inspect_image(
            docker, f"{image_repository(task_id)}:{IMAGE_TAG}", environment
        )
    except _HarnessFailure:
        return None
    return image_id


def restore_tag(
    docker: DockerRunner, task_id: str, image_id: str, environment: Mapping[str, str]
) -> None:
    """Point the evaluator's tag back at ``image_id``, the image it named before."""

    _docker(docker, ["tag", image_id, f"{image_repository(task_id)}:{IMAGE_TAG}"], environment)


def image_present(
    docker: DockerRunner, reference: str, environment: Mapping[str, str]
) -> bool:
    """Whether ``reference`` names an image in the local store."""

    try:
        inspect_image(docker, reference, environment)
    except _HarnessFailure:
        return False
    return True


def remove_pinned_image(
    docker: DockerRunner,
    task_id: str,
    digest: str,
    environment: Mapping[str, str],
    *,
    keep_digest_reference: bool,
) -> bool:
    """Remove the references this run gave the task image; True when none is left.

    Called only when the evaluator's tag named no image before the run. The
    tag is removed; the digest reference too, unless it was already present
    before the pull. Docker deletes the image itself once no reference and no
    container holds it, so an image other people still use is only untagged.
    """

    repository = image_repository(task_id)
    references = [f"{repository}:{IMAGE_TAG}"]
    if not keep_digest_reference:
        references.append(f"{repository}@{digest}")
    complete = True
    for reference in references:
        if not image_present(docker, reference, environment):
            continue
        try:
            _docker(docker, ["image", "rm", reference], environment)
        except _HarnessFailure:
            complete = False
    return complete


def pin_image(
    docker: DockerRunner,
    task_id: str,
    digest: str,
    environment: Mapping[str, str],
) -> str:
    """Pull the task image by digest, tag it, check it; return its image id."""

    repository = image_repository(task_id)
    by_digest = f"{repository}@{digest}"
    tagged = f"{repository}:{IMAGE_TAG}"
    _docker(
        docker, ["pull", "--quiet", by_digest], environment, timeout=_PULL_TIMEOUT_SECONDS
    )
    _docker(docker, ["tag", by_digest, tagged], environment)
    image_id, digests = inspect_image(docker, tagged, environment)
    if by_digest not in digests:
        raise _HarnessFailure("digest_mismatch")
    return image_id


def verify_image(
    docker: DockerRunner,
    task_id: str,
    digest: str,
    image_id: str,
    environment: Mapping[str, str],
) -> None:
    """Check after the run that the evaluator's tag still names the pinned image."""

    repository = image_repository(task_id)
    tagged = f"{repository}:{IMAGE_TAG}"
    try:
        current_id, digests = inspect_image(docker, tagged, environment)
    except _HarnessFailure:
        raise _HarnessFailure("digest_mismatch") from None
    if current_id != image_id or f"{repository}@{digest}" not in digests:
        raise _HarnessFailure("digest_mismatch")


@dataclass(frozen=True)
class EvaluatorObjects:
    """Evaluator containers (id, name) and compiled images (references) of a task."""

    containers: frozenset[tuple[str, str]]
    images: frozenset[str]


def list_evaluator_objects(
    docker: DockerRunner, task_id: str, environment: Mapping[str, str]
) -> EvaluatorObjects:
    """List the evaluator's containers and compiled images of one task."""

    task_image = f"{image_repository(task_id)}:{IMAGE_TAG}"
    compiled_repository = f"{COMPILED_IMAGE_PREFIX}{task_id}"
    containers: set[tuple[str, str]] = set()
    output = _docker(
        docker,
        ["ps", "--all", "--no-trunc", "--format", "{{.ID}}\t{{.Names}}\t{{.Image}}"],
        environment,
    )
    for line in output.decode("utf-8", errors="replace").splitlines():
        fields = line.split("\t")
        if len(fields) != 3:
            continue
        container_id, name, image = fields
        if not _CONTAINER_ID.fullmatch(container_id) or not _CONTAINER_NAME.fullmatch(name):
            continue
        repository, _, tag = image.rpartition(":")
        if image == task_image or (
            repository == compiled_repository and _COMPILED_TAG.fullmatch(tag)
        ):
            containers.add((container_id, name))
    images: set[str] = set()
    output = _docker(
        docker,
        ["image", "ls", "--no-trunc", "--format", "{{.Repository}}\t{{.Tag}}\t{{.ID}}"],
        environment,
    )
    for line in output.decode("utf-8", errors="replace").splitlines():
        fields = line.split("\t")
        if len(fields) != 3:
            continue
        repository, tag, _image_id = fields
        if repository == compiled_repository and _COMPILED_TAG.fullmatch(tag):
            images.add(f"{repository}:{tag}")
    return EvaluatorObjects(frozenset(containers), frozenset(images))


def remove_new_objects(
    docker: DockerRunner,
    before: EvaluatorObjects,
    after: EvaluatorObjects,
    environment: Mapping[str, str],
    *,
    owned_names: frozenset[str],
    owned_images: frozenset[str],
) -> tuple[bool, int]:
    """Remove the objects new since ``before`` that this run's child created.

    A new container is removed only when its name is in ``owned_names`` and a
    new compiled image only when its reference is in ``owned_images``. Returns
    whether every removal succeeded and how many new objects were left in
    place because they were not attributed to this run.
    """

    complete = True
    left = 0
    for container_id, name in sorted(after.containers - before.containers):
        if name not in owned_names:
            left += 1
            continue
        try:
            _docker(docker, ["rm", "--force", container_id], environment)
        except _HarnessFailure:
            complete = False
    for reference in sorted(after.images - before.images):
        if reference not in owned_images:
            left += 1
            continue
        try:
            _docker(docker, ["image", "rm", reference], environment)
        except _HarnessFailure:
            complete = False
    return complete, left


# ---------- attributing Docker objects to this run ----------


_OBJECTS_NAME = "evaluator-objects.txt"
_MAX_OBJECTS_BYTES = 1024 * 1024


def _compiled_reference(task_id: str, value: str) -> bool:
    repository, _, tag = value.rpartition(":")
    return repository == f"{COMPILED_IMAGE_PREFIX}{task_id}" and bool(
        _COMPILED_TAG.fullmatch(tag)
    )


def docker_objects_named(task_id: str, argv: Sequence[Any]) -> list[str]:
    """Records for the container names and compiled images one ``docker`` argv names."""

    argv = [os.fspath(item) if isinstance(item, os.PathLike) else item for item in argv]
    if not argv or not all(isinstance(item, str) for item in argv):
        return []
    if os.path.basename(argv[0]) != "docker":
        return []
    records: list[str] = []
    for index, item in enumerate(argv[1:], start=1):
        name = None
        if item == "--name" and index + 1 < len(argv):
            name = argv[index + 1]
        elif item.startswith("--name="):
            name = item[len("--name=") :]
        if name is not None and _CONTAINER_NAME.fullmatch(name):
            records.append(f"container {name}")
        elif _compiled_reference(task_id, item):
            records.append(f"image {item}")
    return records


class _ObjectRecorder:
    """Appends, before each process starts, what its ``docker`` argv names."""

    def __init__(self, path: Path, task_id: str) -> None:
        self.path = path
        self.task_id = task_id

    def observe(self, argv: Any) -> None:
        if not isinstance(argv, (list, tuple)):
            return
        records = docker_objects_named(self.task_id, list(argv))
        if records:
            _write_detail(self.path.parent, self.path.name, "".join(f"{r}\n" for r in records))


_RECORDER: _ObjectRecorder | None = None
_AUDIT_HOOK_INSTALLED = False


def _audit(event: str, arguments: tuple[Any, ...]) -> None:
    # An audit hook must never raise: that would abort the process creation.
    if event != "subprocess.Popen":
        return
    recorder = _RECORDER
    if recorder is None:
        return
    try:
        recorder.observe(arguments[1])
    except Exception:  # noqa: BLE001 - an unrecorded object is left in place
        pass


def _start_recording(attempt_dir: Path, task_id: str) -> None:
    global _RECORDER, _AUDIT_HOOK_INSTALLED
    if not _AUDIT_HOOK_INSTALLED:
        sys.addaudithook(_audit)
        _AUDIT_HOOK_INSTALLED = True
    _RECORDER = _ObjectRecorder(attempt_dir / _OBJECTS_NAME, task_id)


def _stop_recording() -> None:
    global _RECORDER
    _RECORDER = None


def read_attributed_objects(
    attempt_dir: Path, task_id: str
) -> tuple[frozenset[str], frozenset[str]]:
    """Container names and compiled image references the child recorded.

    Lines of another form are ignored, so they attribute nothing.
    """

    path = attempt_dir / _OBJECTS_NAME
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size > _MAX_OBJECTS_BYTES:
            return frozenset(), frozenset()
        with open(path, "rb") as handle:
            data = handle.read(_MAX_OBJECTS_BYTES)
    except OSError:
        return frozenset(), frozenset()
    names: set[str] = set()
    images: set[str] = set()
    for line in data.decode("ascii", errors="replace").split("\n"):
        kind, _, value = line.partition(" ")
        if kind == "container" and _CONTAINER_NAME.fullmatch(value):
            names.add(value)
        elif kind == "image" and _compiled_reference(task_id, value):
            images.add(value)
    return frozenset(names), frozenset(images)


# ---------- the evaluating child ----------


def build_evaluator_environment(
    parent: Mapping[str, str],
    *,
    hf_home: Path,
    temporary: Path,
    tests_revision: str,
) -> dict[str, str]:
    """The child's environment: an allowlist plus the pinned settings."""

    environment = {
        key: value
        for key, value in parent.items()
        if key in _PASSED_ENVIRONMENT and type(value) is str and "\0" not in value
    }
    environment.setdefault("PATH", _DEFAULT_PATH)
    environment["HF_HOME"] = str(hf_home)
    environment["HF_HUB_DISABLE_TELEMETRY"] = "1"
    environment["TMPDIR"] = str(temporary)
    environment["PROGRAMBENCH_HF_REVISION"] = tests_revision
    return environment


def docker_environment(parent: Mapping[str, str]) -> dict[str, str]:
    """The environment of the shim's own Docker client calls."""

    environment = {
        key: value
        for key, value in parent.items()
        if key in _PASSED_ENVIRONMENT and type(value) is str and "\0" not in value
    }
    environment.setdefault("PATH", _DEFAULT_PATH)
    return environment


@dataclass(frozen=True)
class EvaluatorLaunch:
    """What the evaluating child needs."""

    attempt_dir: Path
    task_id: str
    environment: Mapping[str, str]
    timeout_seconds: float
    shim_path: Path


def launch_evaluator(launch: EvaluatorLaunch) -> str:
    """Run the child; return ``completed`` or ``timeout``.

    Its standard output and error go to files in the attempt directory. When
    the wait ends, by completion, timeout or an interrupt, the child's whole
    process group is killed and the child is reaped, so no evaluator keeps
    running after this returns or raises.
    """

    stdout_path = launch.attempt_dir / "evaluator.stdout"
    stderr_path = launch.attempt_dir / "evaluator.stderr"
    with open(stdout_path, "xb") as stdout_file, open(stderr_path, "xb") as stderr_file:
        process = subprocess.Popen(
            [
                sys.executable,
                "-I",
                str(launch.shim_path),
                "child",
                str(launch.attempt_dir),
                launch.task_id,
            ],
            stdin=subprocess.DEVNULL,
            stdout=stdout_file,
            stderr=stderr_file,
            env=dict(launch.environment),
            cwd=str(launch.attempt_dir),
            close_fds=True,
            start_new_session=True,
        )
        outcome = "timeout"
        try:
            process.wait(timeout=launch.timeout_seconds)
            outcome = "completed"
        except subprocess.TimeoutExpired:
            outcome = "timeout"
        finally:
            _kill_group(process)
            process.wait()
    return outcome


def _kill_group(process: subprocess.Popen[bytes]) -> None:
    killpg = getattr(os, "killpg", None)
    kill_signal = getattr(signal, "SIGKILL", signal.SIGTERM)
    try:
        if killpg is not None:
            killpg(process.pid, kill_signal)
        elif process.poll() is None:
            process.kill()
    except (ProcessLookupError, PermissionError):
        pass


class _TimeoutRecorder(logging.Handler):
    """A logging handler that keeps only whether a timeout was logged.

    The package catches an exception of one instance, logs it with its
    traceback and writes no result file; the exception's type is the only
    sign that a timeout caused it. The handler is attached to the root logger
    and to every ``programbench`` logger, so a logger that does not propagate
    is heard too. A logged timeout matters only when no result file exists.
    """

    def __init__(self) -> None:
        super().__init__(level=logging.NOTSET)
        self.saw_timeout = False

    def emit(self, record: logging.LogRecord) -> None:
        info = record.exc_info
        if info and isinstance(info[1], subprocess.TimeoutExpired):
            self.saw_timeout = True


def _closed_error_code(value: Any) -> str | None:
    if value is None:
        return None
    if type(value) is str and value in TOP_ERROR_CODES:
        return value
    return OTHER_ERROR_CODE


def _child_outcome(outcome: str) -> dict[str, Any]:
    return {
        "outcome": outcome,
        "n_tests": None,
        "n_passed": None,
        "n_branch_errors": None,
        "top_error_code": None,
        "executable_hash": None,
    }


def child_evaluate(attempt_dir: Path, task_id: str) -> dict[str, Any]:
    """Evaluate the one-instance run tree and score it with the package.

    Runs inside the child process, whose environment the parent prepared.
    """

    if importlib.metadata.version(DISTRIBUTION_NAME) != SUPPORTED_PROGRAMBENCH_VERSION:
        return _child_outcome("internal")
    if "PROGRAMBENCH_BLOB_DIR" in os.environ:
        return _child_outcome("internal")
    recorder = _TimeoutRecorder()
    attached: list[logging.Logger] = []

    def attach(logger: logging.Logger) -> None:
        if logger not in attached:
            logger.addHandler(recorder)
            attached.append(logger)

    attach(logging.getLogger())
    attach(logging.getLogger(DISTRIBUTION_NAME))
    raised_timeout = False
    _start_recording(attempt_dir, task_id)
    try:
        from programbench.eval.eval_batch import run_eval_batch

        for name, item in list(logging.Logger.manager.loggerDict.items()):
            if isinstance(item, logging.Logger) and (
                name == DISTRIBUTION_NAME or name.startswith(f"{DISTRIBUTION_NAME}.")
            ):
                attach(item)
        run_root = attempt_dir / "run"
        try:
            run_eval_batch(
                sources=[str(run_root)],
                force=False,
                filter_spec=re.escape(task_id) + r"\Z",
                slice_spec="",
                workers=1,
                branch_workers=1,
                summarize_only=False,
                image_tag=IMAGE_TAG,
                output="",
                branch_retries=1,
            )
        except subprocess.TimeoutExpired:
            raised_timeout = True
    finally:
        _stop_recording()
        for logger in attached:
            logger.removeHandler(recorder)
    eval_json = attempt_dir / "run" / task_id / f"{task_id}.eval.json"
    try:
        present = stat.S_ISREG(os.lstat(eval_json).st_mode)
    except FileNotFoundError:
        present = False
    if not present:
        if raised_timeout or recorder.saw_timeout:
            return _child_outcome("timeout")
        return _child_outcome("missing_result")

    from programbench.eval.eval import EvaluationResult
    from programbench.submission import score_instance, test_results_map
    from programbench.utils.load_data import get_active_branches, load_all_instances

    instances = {
        item["instance_id"]: item for item in load_all_instances(include_tests=True)
    }
    instance = instances.get(task_id)
    if instance is None:
        return _child_outcome("internal")
    passed_by_test = test_results_map(eval_json, instance)
    n_tests = len(passed_by_test)
    n_passed = sum(1 for passed in passed_by_test.values() if passed is True)
    if n_tests == 0:
        return _child_outcome("no_counted_tests")
    score = score_instance(eval_json, instance)
    if type(score) is not float or score != n_passed / n_tests:
        return _child_outcome("score_disagreement")
    raw = EvaluationResult.model_validate_json(eval_json.read_text(encoding="utf-8"))
    active = raw.for_branches(get_active_branches(instance))
    n_branch_errors = sum(1 for errors in active.test_branch_errors.values() if errors)
    executable_hash = raw.executable_hash
    if type(executable_hash) is not str or not _SHA256.fullmatch(executable_hash):
        executable_hash = None
    return {
        "outcome": "scored",
        "n_tests": n_tests,
        "n_passed": n_passed,
        "n_branch_errors": n_branch_errors,
        "top_error_code": _closed_error_code(raw.error_code),
        "executable_hash": executable_hash,
    }


def _write_detail(directory: Path, name: str, text: str) -> None:
    """Write diagnostic text inside the quarantine only; never fail."""

    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(directory / name, flags, 0o600)
        try:
            os.write(descriptor, text.encode("utf-8", errors="replace"))
        finally:
            os.close(descriptor)
    except OSError:
        pass


def child_main(argv: Sequence[str]) -> int:
    """Entry of the ``child`` command: evaluate, then write the result file."""

    if len(argv) != 2 or not _is_task_id(argv[1]) or not os.path.isabs(argv[0]):
        return 2
    attempt_dir = Path(argv[0])
    task_id = argv[1]
    outcome = _child_outcome("internal")
    try:
        outcome = child_evaluate(attempt_dir, task_id)
    except subprocess.TimeoutExpired:
        outcome = _child_outcome("timeout")
    except BaseException:  # noqa: BLE001 - every failure becomes a closed outcome
        _write_detail(attempt_dir, "child-internal.txt", traceback.format_exc())
        outcome = _child_outcome("internal")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(attempt_dir / _CHILD_RESULT_NAME, flags, 0o600)
    try:
        os.write(descriptor, (_canonical(outcome) + "\n").encode("ascii"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return 0


def read_child_result(attempt_dir: Path) -> dict[str, Any]:
    """Read and validate the child's result file; ``internal`` if unusable."""

    path = attempt_dir / _CHILD_RESULT_NAME
    try:
        info = os.lstat(path)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 4096:
            return _child_outcome("internal")
        with open(path, "rb") as handle:
            payload = _strict_json(handle.read().decode("utf-8", errors="strict"))
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        return _child_outcome("internal")
    if type(payload) is not dict or set(payload) != _CHILD_FIELDS:
        return _child_outcome("internal")
    outcome = payload["outcome"]
    if outcome not in _CHILD_OUTCOMES:
        return _child_outcome("internal")
    if outcome != "scored":
        if any(payload[key] is not None for key in _CHILD_FIELDS - {"outcome"}):
            return _child_outcome("internal")
        return _child_outcome(outcome)
    n_tests, n_passed = payload["n_tests"], payload["n_passed"]
    code = payload["top_error_code"]
    executable_hash = payload["executable_hash"]
    if (
        not _count(n_tests)
        or not _count(n_passed)
        or not _count(payload["n_branch_errors"])
        or n_tests < 1
        or n_passed > n_tests
        or not (code is None or (type(code) is str and (code in TOP_ERROR_CODES or code == OTHER_ERROR_CODE)))
        or not (
            executable_hash is None
            or (type(executable_hash) is str and _SHA256.fullmatch(executable_hash))
        )
    ):
        return _child_outcome("internal")
    return dict(payload)


# ---------- one evaluation ----------


VersionProbe = Callable[[], "str | None"]
EvaluatorLauncher = Callable[[EvaluatorLaunch], str]
Clock = Callable[[], datetime]


def installed_version() -> str | None:
    """The installed evaluator distribution's version, or None if absent."""

    try:
        return importlib.metadata.version(DISTRIBUTION_NAME)
    except importlib.metadata.PackageNotFoundError:
        return None


_SCORING_STEP_MARKERS = (
    ("eval/eval.py", "def only_expected("),
    ("utils/load_data.py", "def get_expected_tests("),
    ("submission.py", ".only_expected("),
)
_MAX_SOURCE_BYTES = 4 * 1024 * 1024


def has_expected_tests_step() -> bool:
    """Whether the installed evaluator drops results outside a task's test list.

    Two builds of the evaluator carry the supported version number. The older
    one counts every collected test, including tests a submission wrote
    itself; the newer one keeps only the tests the task lists. The version
    alone cannot tell them apart, so this looks for the scoring step in the
    package's source text. The package is not imported: it reads its settings
    from the environment when it is, and that happens only in the child.
    """

    try:
        distribution = importlib.metadata.distribution(DISTRIBUTION_NAME)
    except importlib.metadata.PackageNotFoundError:
        return False
    for relative, marker in _SCORING_STEP_MARKERS:
        try:
            path = Path(str(distribution.locate_file(f"{DISTRIBUTION_NAME}/{relative}")))
            if path.stat().st_size > _MAX_SOURCE_BYTES:
                return False
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return False
        if marker not in text:
            return False
    return True


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


ScoringStepProbe = Callable[[], bool]


@dataclass(frozen=True)
class ShimEffects:
    """Every external effect of an evaluation, replaceable in tests."""

    docker: DockerRunner
    launch: EvaluatorLauncher
    version: VersionProbe
    now: Clock
    environ: Mapping[str, str]
    shim_path: Path
    scoring_step: ScoringStepProbe


def default_effects() -> ShimEffects:
    return ShimEffects(
        docker=run_docker,
        launch=launch_evaluator,
        version=installed_version,
        now=_utc_now,
        environ=dict(os.environ),
        shim_path=Path(os.path.abspath(__file__)),
        scoring_step=has_expected_tests_step,
    )


def _check_quarantine(path: Path) -> None:
    try:
        info = os.lstat(path)
    except OSError:
        raise ShimRefusal("quarantine_unsafe") from None
    getuid = getattr(os, "getuid", None)
    if (
        getuid is None
        or not stat.S_ISDIR(info.st_mode)
        or info.st_uid != getuid()
        or info.st_mode & 0o077
    ):
        raise ShimRefusal("quarantine_unsafe")


def _read_archive(path: Path) -> bytes:
    try:
        info = os.lstat(path)
    except OSError:
        raise ShimRefusal("archive_unsafe") from None
    if not stat.S_ISREG(info.st_mode) or not 1 <= info.st_size <= MAX_ARCHIVE_BYTES:
        raise ShimRefusal("archive_unsafe")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        raise ShimRefusal("archive_unsafe") from None
    try:
        chunks: list[bytes] = []
        remaining = MAX_ARCHIVE_BYTES + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    finally:
        os.close(descriptor)
    data = b"".join(chunks)
    if not 1 <= len(data) <= MAX_ARCHIVE_BYTES:
        raise ShimRefusal("archive_unsafe")
    return data


def _make_private_directory(path: Path) -> None:
    os.mkdir(path, 0o700)
    os.chmod(path, 0o700)


def _write_new_file(path: Path, data: bytes) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    descriptor = os.open(path, flags, 0o600)
    try:
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _eval_json_digest(path: Path) -> str | None:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode):
        raise _HarnessFailure("internal")
    return _sha256_file(path)


def _line(
    args: EvaluateArguments,
    *,
    archive_sha256: str,
    shim_sha256: str,
    failure: str | None,
    eval_json_sha256: str | None,
    child: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if failure is None and child is None:
        failure = "internal"
    line: dict[str, Any] = {
        "attempt_nonce": args.attempt_nonce,
        "iid": args.task_id,
        "arm": args.arm,
        "archive_sha256": archive_sha256,
        "image_digest": args.image_digest,
        "programbench_version": SUPPORTED_PROGRAMBENCH_VERSION,
        "hf_revision": args.tests_revision,
        "shim_sha256": shim_sha256,
        "status": STATUS_HARNESS_FAILED,
        "harness_failure": failure,
        "eval_json_present": eval_json_sha256 is not None,
        "eval_json_sha256": eval_json_sha256,
        "top_error_code": None,
        "n_branch_errors": None,
        "n_tests": None,
        "n_passed": None,
        "score": None,
        "resolved": None,
        "near": None,
        "executable_hash": None,
    }
    if failure is None and child is not None:
        n_tests = child["n_tests"]
        n_passed = child["n_passed"]
        line.update(
            status=STATUS_EVALUATED,
            top_error_code=child["top_error_code"],
            n_branch_errors=child["n_branch_errors"],
            n_tests=n_tests,
            n_passed=n_passed,
            score=f"{n_passed}/{n_tests}",
            resolved=n_passed == n_tests,
            near=n_passed * 20 >= n_tests * 19,
            executable_hash=child["executable_hash"],
        )
    return line


def _consumed(
    args: EvaluateArguments,
    archive: bytes,
    attempt_dir: Path,
    effects: ShimEffects,
) -> tuple[str | None, str | None, dict[str, Any] | None]:
    """Run the consumed attempt; return (failure, eval.json sha256, child result)."""

    _make_private_directory(attempt_dir)
    run_root = attempt_dir / "run"
    hf_home = attempt_dir / "hf-home"
    temporary = attempt_dir / "tmp"
    for directory in (run_root, run_root / args.task_id, hf_home, temporary):
        _make_private_directory(directory)
    _write_new_file(run_root / args.task_id / "submission.tar.gz", archive)
    docker_env = docker_environment(effects.environ)
    evaluator_env = build_evaluator_environment(
        effects.environ,
        hf_home=hf_home,
        temporary=temporary,
        tests_revision=args.tests_revision,
    )
    eval_json = run_root / args.task_id / f"{args.task_id}.eval.json"
    failure: str | None = None
    child: dict[str, Any] | None = None
    before: EvaluatorObjects | None = None
    prior_tag: str | None = None
    image_id: str | None = None
    digest_was_present = True
    pin_attempted = False
    try:
        before = list_evaluator_objects(effects.docker, args.task_id, docker_env)
        prior_tag = tagged_image_id(effects.docker, args.task_id, docker_env)
        digest_was_present = image_present(
            effects.docker,
            f"{image_repository(args.task_id)}@{args.image_digest}",
            docker_env,
        )
        pin_attempted = True
        image_id = pin_image(effects.docker, args.task_id, args.image_digest, docker_env)
        launched = effects.launch(
            EvaluatorLaunch(
                attempt_dir=attempt_dir,
                task_id=args.task_id,
                environment=evaluator_env,
                timeout_seconds=float(args.timeout_seconds),
                shim_path=effects.shim_path,
            )
        )
        try:
            verify_image(
                effects.docker, args.task_id, args.image_digest, image_id, docker_env
            )
        except _HarnessFailure as exc:
            failure = exc.code
        if failure is None and launched != "completed":
            failure = "timeout" if launched == "timeout" else "internal"
        if failure is None:
            child = read_child_result(attempt_dir)
            outcome = child["outcome"]
            if outcome != "scored":
                failure = outcome if outcome in HARNESS_FAILURES else "internal"
                child = None
    except _HarnessFailure as exc:
        failure = exc.code
        child = None
    finally:
        if before is not None:
            try:
                after = list_evaluator_objects(effects.docker, args.task_id, docker_env)
                owned_names, owned_images = read_attributed_objects(attempt_dir, args.task_id)
                complete, left = remove_new_objects(
                    effects.docker,
                    before,
                    after,
                    docker_env,
                    owned_names=owned_names,
                    owned_images=owned_images,
                )
                if not complete:
                    _write_detail(attempt_dir, "shim-internal.txt", "cleanup incomplete\n")
                if left:
                    _write_detail(
                        attempt_dir,
                        "shim-internal.txt",
                        f"{left} new evaluator objects of this task were not created by"
                        " this run and were left in place\n",
                    )
            except _HarnessFailure:
                _write_detail(attempt_dir, "shim-internal.txt", "cleanup listing failed\n")
        if prior_tag is not None and prior_tag != image_id:
            try:
                restore_tag(effects.docker, args.task_id, prior_tag, docker_env)
            except _HarnessFailure:
                _write_detail(attempt_dir, "shim-internal.txt", "tag restore failed\n")
        elif prior_tag is None and pin_attempted:
            if not remove_pinned_image(
                effects.docker,
                args.task_id,
                args.image_digest,
                docker_env,
                keep_digest_reference=digest_was_present,
            ):
                _write_detail(attempt_dir, "shim-internal.txt", "pinned image not removed\n")
    eval_sha = _eval_json_digest(eval_json)
    if failure is None and eval_sha is None:
        failure, child = "internal", None
    if failure == "missing_result" and eval_sha is not None:
        failure = "internal"
    return failure, eval_sha, child


def _record_start(
    args: EvaluateArguments, archive_sha256: str, effects: ShimEffects
) -> bool:
    """Check the ledger and append the ``started`` record under one lock.

    Returns True when the record was written and synced. Returns False when
    the append failed after its bytes reached the file: the attempt is then
    consumed but must not be evaluated. Raises a refusal, or the append's own
    exception when nothing was written.
    """

    descriptor = lock_ledger(args.ledger)
    try:
        data = _read_descriptor(descriptor)
        check_ledger(_parse_ledger(data), args)
        record = {
            "event": "started",
            "attempt_nonce": args.attempt_nonce,
            "iid": args.task_id,
            "arm": args.arm,
            "archive_sha256": archive_sha256,
            "image_digest": args.image_digest,
            "hf_revision": args.tests_revision,
            "repeat_reason": args.repeat_reason,
            "at": _utc_text(effects.now()),
        }
        try:
            _write_record(descriptor, record)
        except BaseException:
            if os.fstat(descriptor).st_size > len(data):
                return False
            raise
        return True
    finally:
        os.close(descriptor)


def run(argv: Sequence[str], effects: ShimEffects) -> tuple[int, dict[str, Any]]:
    """Run one ``evaluate`` call; return the exit status and the printed line."""

    try:
        args = parse_arguments(argv)
        version = effects.version()
        if version is None:
            raise ShimRefusal("package_missing")
        if version != SUPPORTED_PROGRAMBENCH_VERSION:
            raise ShimRefusal("version_mismatch")
        if effects.scoring_step() is not True:
            raise ShimRefusal("scoring_step_missing")
        _check_quarantine(args.quarantine)
        archive = _read_archive(args.archive)
        attempt_dir = args.quarantine / f"attempt-{args.attempt_nonce}"
        if os.path.lexists(attempt_dir):
            raise ShimRefusal("run_directory_exists")
        shim_sha256 = _sha256_file(effects.shim_path)
        archive_sha256 = hashlib.sha256(archive).hexdigest()
        recorded = _record_start(args, archive_sha256, effects)
    except ShimRefusal as refusal:
        return 2, _refusal_payload(refusal.code)
    except Exception:  # noqa: BLE001 - nothing was consumed; refuse without detail
        return 2, _refusal_payload("internal")

    failure: str | None = None if recorded else "internal"
    eval_sha: str | None = None
    child: dict[str, Any] | None = None
    if recorded:
        try:
            failure, eval_sha, child = _consumed(args, archive, attempt_dir, effects)
        # The attempt is consumed: any failure, an interrupt and a termination
        # signal included, is reported as harness_failed and recorded below.
        except BaseException:  # noqa: BLE001
            if os.path.isdir(attempt_dir):
                _write_detail(attempt_dir, "shim-internal.txt", traceback.format_exc())
            failure, child = "internal", None
            try:
                eval_sha = _eval_json_digest(
                    attempt_dir / "run" / args.task_id / f"{args.task_id}.eval.json"
                )
            except Exception:  # noqa: BLE001
                eval_sha = None
    line = _line(
        args,
        archive_sha256=archive_sha256,
        shim_sha256=shim_sha256,
        failure=failure,
        eval_json_sha256=eval_sha,
        child=child,
    )
    try:
        append_ledger(
            args.ledger,
            {
                "event": "finished",
                "attempt_nonce": args.attempt_nonce,
                "status": line["status"],
                "harness_failure": line["harness_failure"],
                "at": _utc_text(effects.now()),
            },
        )
    except Exception:  # noqa: BLE001 - an unrecorded result is not reported
        if os.path.isdir(attempt_dir):
            _write_detail(attempt_dir, "shim-internal.txt", traceback.format_exc())
        line = _line(
            args,
            archive_sha256=archive_sha256,
            shim_sha256=shim_sha256,
            failure="internal",
            eval_json_sha256=eval_sha,
            child=None,
        )
    return 0, line


class _Terminated(BaseException):
    """A termination signal arrived; it ends the run like an interrupt."""


def _raise_terminated(_signum: int, _frame: Any) -> None:
    raise _Terminated()


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments[:1] == ["child"]:
        return child_main(arguments[1:])
    for name in ("SIGTERM", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is not None:
            signal.signal(number, _raise_terminated)
    code, payload = run(arguments, default_effects())
    sys.stdout.write(_canonical(payload) + "\n")
    sys.stdout.flush()
    return code


if __name__ == "__main__":
    try:
        _exit_code = main()
    except BaseException:  # noqa: BLE001 - never print a traceback
        sys.stdout.write(_canonical(_refusal_payload("internal")) + "\n")
        sys.stdout.flush()
        _exit_code = 2
    raise SystemExit(_exit_code)
