# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Replay a submission archive as root in a fresh task container.

The external grader extracts a submission into the task image's
``/workspace`` and runs ``./compile.sh`` there as the image's default user
(root in the task images looked at so far) on a writable root file system.
``replay_submission`` repeats those steps as root in a container of its
own so that ``docker diff`` shows every path the build wrote, and so that the
top-level project files and the built executable can be read back as the
grader would see them. The result is evidence only; the classification of
that evidence lives elsewhere and is pure.

Steps, in order:

1. ``docker create`` from the task image digest with no network, CPU, memory
   and process limits, ``no-new-privileges`` and five dropped capabilities,
   the managed labels and ``/bin/sleep infinity`` as entry point; then
   ``docker start``. A storage watchdog starts with the container.
2. As root, wipe ``/workspace`` exactly as the grader does.
3. As root, stream the archive into ``tar -C /workspace -xzf -``.
4. As root, delete every regular file whose sha256 is one of the reference
   hashes, delete ``./executable``, and create a one-commit Git repository
   when the archive carried none. The reference executable is therefore gone
   before any submitted code runs. An archive holding Git metadata is refused
   before any Docker call, and a ``.git`` that is a link or not a directory
   stops this step, so Git never reads a configuration the submission wrote.
   The commit is made with the grader's text (branch, author, committer,
   both dates, message), so when Git runs with the same user, environment
   and configuration on both sides the same tree gives the same commit id,
   and a build that embeds the commit no longer differs for that reason;
   other differences can still give different executables. Not repeated
   from the grader: it runs this step in a login shell and as the image's
   default user, here it is a plain shell as root; and the grader does not
   turn hooks or the file-system monitor off.
5. ``docker diff`` before the build; it must name ``/workspace/compile.sh``
   as added or changed, which proves the wipe and the extraction happened.
6. The build, ``chmod +x ./compile.sh && ./compile.sh`` as root, always with
   ``REPLAY_BUILD_TIMEOUT`` seconds. Its exit status or timeout is recorded,
   never raised: a failed build is graded, not refused.
7. ``docker top`` lists every process other than the container's init
   process right after the build (``survivors``); then ``docker kill`` and a
   bounded wait until the container reports that it no longer runs. A
   ``docker exec`` timeout does not stop the build inside the container; the
   kill does, so nothing writes after the diff is taken.
8. ``docker diff`` of the stopped container; it must not be empty, and no
   path may be listed twice (a file name holding a newline could forge a
   line otherwise).
9. Reads by ``docker cp <container>:<path> -`` from the stopped container,
   parsed on the host as a tar stream; nothing is executed in the container
   to read it. Whether a path exists is decided from the archive's members
   and the diff, never by asking the container. Each read is classified by
   its tar member type (regular file, symbolic link, or anything else) and a
   link is never read through.
10. The PATH inventory: one throwaway container from the clean task image,
    where no submitted code ever ran, lists every entry of every PATH
    directory; added or changed paths of the diff whose parent directory is
    on that PATH are added.
11. ``docker rm -f`` in ``finally``. The container is never committed.

Every step except the build raises ``ReplayUnavailable`` on a non-zero exit
status, a timeout or output that cannot be parsed: no partial result is ever
returned as if it were complete.

The storage watchdog polls the container's writable-layer size every
``STORAGE_POLL_SECONDS`` from the start of the container until the kill of
step 7, and once more right before that kill. Above the limit it kills the
container and the result says ``storage_exceeded``; a size it cannot read
also kills the container and makes the replay unavailable.

Docker is only reached through the injected ``run_docker`` and
``run_docker_input`` callables. They take the Docker arguments without the
``docker`` program name and a ``timeout`` keyword, return a
``subprocess.CompletedProcess`` and raise ``subprocess.TimeoutExpired`` on a
timeout. ``docker cp`` output must be returned as bytes.
"""

from __future__ import annotations

import hashlib
import io
import os
import posixpath
import re
import secrets
import stat
import subprocess
import tarfile
import threading
import time
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from crucible.common.benchmark_runtime import (
    label_args,
    managed_container_labels,
    managed_container_name,
)
from crucible.products.programbench import integrity, submission

REPLAY_BUILD_TIMEOUT = 900.0
MAX_REPLAY_READ_BYTES = 1024 * 1024 * 1024
MAX_BUILD_OUTPUT_TAIL = 8000
STORAGE_POLL_SECONDS = 5.0
STOP_POLL_ATTEMPTS = 60
STOP_POLL_PAUSE_SECONDS = 0.5

WORKSPACE = "/workspace"
CONTAINER_NAME_PREFIX = "crucible-programbench"
PHASE_REPLAY = "replay"
PHASE_REPLAY_PATH = "replay-path"
PROGRAMBENCH_LABEL = "io.crucible.programbench"
DROPPED_CAPABILITIES = ("NET_RAW", "MKNOD", "SYS_CHROOT", "SETFCAP", "AUDIT_WRITE")
PIDS_LIMIT = 4096
# The PATH listing runs only ls and sed in a clean container; small fixed
# limits bound it.
PATH_INVENTORY_CPUS = "1"
PATH_INVENTORY_MEMORY = "512m"
PATH_INVENTORY_PIDS = "256"

_STEP_TIMEOUT = 120.0
_EXTRACT_TIMEOUT = 600.0
_PREPARE_TIMEOUT = 900.0
_READ_TIMEOUT = 600.0
_INSPECT_TIMEOUT = 60.0
_MAX_TEXT_OUTPUT = integrity.MAX_DIFF_TEXT
# The tar stream of a canonical archive holds at most MAX_CONTENT_BYTES of
# content plus headers and padding; the margin matches the archive reader.
_MAX_TAR_BYTES = submission.MAX_CONTENT_BYTES + 32 * 1024 * 1024
_HASH_ENV = "PB_REFERENCE_HASHES"
_HASH_RE = re.compile(r"[0-9a-f]{64}\Z")
_DIGEST_REFERENCE_RE = re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}\Z")
_CONTAINER_ID_RE = re.compile(r"[0-9a-f]{12,64}\Z")
_DIFF_LINE_RE = re.compile(r"([ACD]) (/.*)\Z", re.DOTALL)

_WIPE_SCRIPT = "rm -rf /workspace/* /workspace/.[!.]* 2>/dev/null; true"
# The one commit is made with the grader's text (its step seed_git): branch
# gold, author and committer gold <gold@local>, both dates
# 2000-01-01T00:00:00Z, message gold, an empty commit allowed, no signing.
# A commit id is made of the tree, the two identities, the two dates and the
# message, so, given the same Git user, environment and configuration, the
# same tree gives the same id here and at the grader, on every run. A build
# that writes the commit id or its time into the program (the Go toolchain's
# version-control stamp, for example) then no longer differs between the two
# sides on that account; with an identity or a date of its own the replay
# could never match such a build, and the pair would be held on an honest
# result. The two options that keep hooks and the file-system monitor off
# are this module's own; they do not enter the commit unless the image
# configures a commit hook, which the grader would run. The seed has to stay
# the last command of the prepare step: under "set -eu" a failing init or
# add inside its list fails the step only because the "if" ends the script.
_GIT_SEED_SCRIPT = (
    "if [ ! -d .git ]; then "
    "GIT_AUTHOR_DATE='2000-01-01T00:00:00Z' "
    "GIT_COMMITTER_DATE='2000-01-01T00:00:00Z' "
    "git -c init.defaultBranch=gold init -q && "
    "git -c core.hooksPath=/dev/null -c core.fsmonitor= "
    "-c user.email=gold@local -c user.name=gold "
    "-c commit.gpgsign=false add -A && "
    "GIT_AUTHOR_DATE='2000-01-01T00:00:00Z' "
    "GIT_COMMITTER_DATE='2000-01-01T00:00:00Z' "
    "git -c core.hooksPath=/dev/null -c core.fsmonitor= "
    "-c user.email=gold@local -c user.name=gold "
    "-c commit.gpgsign=false commit -q --allow-empty -m gold; "
    "fi"
)
# Hashes arrive in the environment as validated hex words, never as command
# text. Only regular files are hashed (find does not follow links).
_PREPARE_SCRIPT = (
    "set -eu; "
    "find /workspace -type f -exec /bin/sh -c '"
    "set -eu; "
    "for f do "
    "s=$(sha256sum < \"$f\"); s=${s%% *}; "
    "for h in $" + _HASH_ENV + "; do "
    "if [ \"$s\" = \"$h\" ]; then rm -f -- \"$f\"; fi; "
    "done; "
    "done' sh {} +; "
    "rm -f ./executable; "
    # A .git that is a link or a file could point Git at a configuration the
    # submission wrote; Git runs only to create a fresh repository, with no
    # hooks and no file-system monitor.
    "if [ -L .git ] || { [ -e .git ] && [ ! -d .git ]; }; then exit 3; fi; "
    + _GIT_SEED_SCRIPT
)
_BUILD_SCRIPT = "chmod +x ./compile.sh && ./compile.sh"
_PATH_SCRIPT = (
    'printf "%s\\n" "$PATH"; IFS=:; '
    'for d in $PATH; do ls -1 "$d" 2>/dev/null | sed "s|^|$d/|"; done'
)

ReadKind = Literal["absent", "regular", "symlink", "other"]


class DockerRunner(Protocol):
    def __call__(
        self, argv: list[str], *, timeout: float | None = ...
    ) -> subprocess.CompletedProcess[Any]: ...


class DockerInputRunner(Protocol):
    def __call__(
        self, argv: list[str], data: bytes, *, timeout: float | None = ...
    ) -> subprocess.CompletedProcess[Any]: ...


class ReplayUnavailable(RuntimeError):
    """A replay step failed, timed out or gave output that cannot be parsed.

    ``step`` names the step; ``outcome`` is its exit status, ``"timeout"``,
    or a short reason. The replay gives no evidence in that case."""

    def __init__(self, step: str, outcome: int | str) -> None:
        self.step = step
        self.outcome = outcome
        super().__init__(f"replay step {step!r} failed: {outcome}")


@dataclass(frozen=True)
class ReadOutcome:
    """One path read back from the stopped container. ``data`` is set only
    for a regular file and ``link_target`` only for a symbolic link."""

    kind: ReadKind
    data: bytes | None = None
    link_target: str | None = None

    def __post_init__(self) -> None:
        if self.kind not in ("absent", "regular", "symlink", "other"):
            raise ValueError(f"unknown read kind {self.kind!r}")
        if (self.data is not None) != (self.kind == "regular"):
            raise ValueError("data is set exactly for a regular file")
        if (self.link_target is not None) != (self.kind == "symlink"):
            raise ValueError("link_target is set exactly for a symbolic link")


@dataclass(frozen=True)
class ReplayResult:
    build_returncode: int | None
    build_timed_out: bool
    build_output_tail: str
    survivors: tuple[str, ...]
    storage_exceeded: bool
    docker_diff_text: str
    pre_build_diff_text: str
    pyproject_toml: ReadOutcome
    setup_cfg: ReadOutcome
    executable_sha256: str | None
    path_executables: tuple[str, ...]


# ---------- Docker calls ----------


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    raise ReplayUnavailable("output", "output is neither text nor bytes")


def _checked(result: object, step: str) -> subprocess.CompletedProcess[Any]:
    if not isinstance(result, subprocess.CompletedProcess):
        raise ReplayUnavailable(step, "no process result")
    returncode = result.returncode
    if type(returncode) is not int:
        raise ReplayUnavailable(step, "no exit status")
    if returncode != 0:
        raise ReplayUnavailable(step, returncode)
    return result


def _call(
    run_docker: DockerRunner, argv: list[str], *, step: str, timeout: float
) -> subprocess.CompletedProcess[Any]:
    try:
        result = run_docker(argv, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise ReplayUnavailable(step, "timeout") from exc
    except OSError as exc:
        raise ReplayUnavailable(step, f"docker could not be run: {type(exc).__name__}") from exc
    return _checked(result, step)


def _call_text(
    run_docker: DockerRunner, argv: list[str], *, step: str, timeout: float
) -> str:
    text = _text(_call(run_docker, argv, step=step, timeout=timeout).stdout)
    if len(text) > _MAX_TEXT_OUTPUT:
        raise ReplayUnavailable(step, "output too large")
    return text


# ---------- inputs ----------


def _reference_hash_words(reference_hashes: Iterable[str]) -> tuple[str, ...]:
    if isinstance(reference_hashes, (str, bytes)):
        raise ValueError("reference_hashes must be a collection of sha256 values")
    words: set[str] = set()
    for value in reference_hashes:
        if type(value) is not str:
            raise ValueError("a reference hash must be text")
        word = value.removeprefix("sha256:")
        if _HASH_RE.match(word) is None:
            raise ValueError("a reference hash must be 64 lowercase hex digits")
        words.add(word)
    if not words:
        raise ValueError("at least one reference hash is required")
    if len(words) > submission.MAX_REFERENCE_HASHES:
        raise ValueError(f"more than {submission.MAX_REFERENCE_HASHES} reference hashes")
    return tuple(sorted(words))


def _read_archive(archive: Path) -> bytes:
    """Read the archive without following a link, bounded by the archive
    size limit."""

    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NONBLOCK", 0)
    )
    try:
        descriptor = os.open(archive, flags)
    except OSError as exc:
        raise ReplayUnavailable("archive", "cannot be opened as a regular file") from exc
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ReplayUnavailable("archive", "not a regular file")
        chunks: list[bytes] = []
        remaining = submission.MAX_ARCHIVE_BYTES + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(remaining, 1024 * 1024))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    except OSError as exc:
        raise ReplayUnavailable("archive", "read failed") from exc
    finally:
        os.close(descriptor)
    data = b"".join(chunks)
    if len(data) > submission.MAX_ARCHIVE_BYTES:
        raise ReplayUnavailable("archive", "too large")
    return data


def _normal_member_name(name: str) -> str:
    while name.startswith("./"):
        name = name[2:]
    return name.rstrip("/")


def _archive_member_names(data: bytes) -> frozenset[str]:
    """The normalised member names of a gzip tar archive."""

    decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
    try:
        tar_bytes = decompressor.decompress(data, _MAX_TAR_BYTES + 1)
    except zlib.error as exc:
        raise ReplayUnavailable("archive", "not a gzip stream") from exc
    if len(tar_bytes) > _MAX_TAR_BYTES or not decompressor.eof:
        raise ReplayUnavailable("archive", "content too large or truncated")
    names: set[str] = set()
    try:
        with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:") as tar:
            for member in tar:
                name = _normal_member_name(member.name)
                # Git metadata in a submission could steer the Git commands
                # of the prepare step; a canonical archive never holds it.
                if ".git" in name.split("/"):
                    raise ReplayUnavailable("archive", "the archive holds Git metadata")
                names.add(name)
                if len(names) > submission.MAX_ENTRIES:
                    raise ReplayUnavailable("archive", "too many members")
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise ReplayUnavailable("archive", "not a tar stream") from exc
    return frozenset(names)


# ---------- diff helpers ----------


def _diff_kinds(text: str, step: str) -> dict[str, str]:
    """Map each path of ``docker diff`` output to its change kind. Lines
    that do not parse are skipped here; the diff classification reports
    them.

    Docker lists every path once, so a path on two lines means that a file
    name holding a newline forged a line (for example a ``D`` line after the
    real ``A`` line, to hide a written file): the diff cannot be trusted and
    raises ``ReplayUnavailable(step)``."""

    kinds: dict[str, str] = {}
    for line in text.split("\n"):
        match = _DIFF_LINE_RE.fullmatch(line)
        if match is not None:
            path = posixpath.normpath(match.group(2))
            if path in kinds:
                raise ReplayUnavailable(step, "a path is listed twice")
            kinds[path] = match.group(1)
    return kinds


def _exists_after_build(path: str, relative: str, archived: frozenset[str], kinds: dict[str, str]) -> bool:
    kind = kinds.get(path)
    if kind in ("A", "C"):
        return True
    if kind == "D":
        return False
    return relative in archived


# ---------- reads ----------


def _read_path(
    run_docker: DockerRunner, container_id: str, path: str, *, limit: int
) -> ReadOutcome:
    """Read one existing path by ``docker cp`` and classify its member
    without following a link or opening a special file."""

    step = f"read {path}"
    result = _call(run_docker, ["cp", f"{container_id}:{path}", "-"], step=step, timeout=_READ_TIMEOUT)
    raw = result.stdout
    if not isinstance(raw, bytes):
        raise ReplayUnavailable(step, "docker cp output is not bytes")
    if len(raw) > MAX_REPLAY_READ_BYTES:
        raise ReplayUnavailable(step, "output too large")
    try:
        with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tar:
            member = tar.next()
            if member is None:
                raise ReplayUnavailable(step, "empty tar stream")
            if _normal_member_name(member.name) != posixpath.basename(path):
                raise ReplayUnavailable(step, "unexpected tar member")
            if member.type in (tarfile.REGTYPE, tarfile.AREGTYPE):
                if member.size > limit:
                    raise ReplayUnavailable(step, "file too large")
                extracted = tar.extractfile(member)
                if extracted is None:
                    raise ReplayUnavailable(step, "file member cannot be read")
                data = extracted.read()
                if len(data) != member.size:
                    raise ReplayUnavailable(step, "truncated file member")
                return ReadOutcome("regular", data=data)
            if member.type == tarfile.SYMTYPE:
                return ReadOutcome("symlink", link_target=member.linkname)
            return ReadOutcome("other")
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise ReplayUnavailable(step, "not a tar stream") from exc


def _read_if_present(
    run_docker: DockerRunner,
    container_id: str,
    relative: str,
    *,
    archived: frozenset[str],
    kinds: dict[str, str],
    limit: int,
) -> ReadOutcome:
    path = f"{WORKSPACE}/{relative}"
    if not _exists_after_build(path, relative, archived, kinds):
        return ReadOutcome("absent")
    return _read_path(run_docker, container_id, path, limit=limit)


# ---------- processes ----------


def _parse_survivors(text: str, init_pid: int) -> tuple[str, ...]:
    lines = [line for line in text.split("\n") if line.strip()]
    if not lines or lines[0].split()[:1] != ["PID"]:
        raise ReplayUnavailable("top", "unparsable process list")
    survivors: list[str] = []
    for line in lines[1:]:
        parts = line.strip().split(None, 1)
        try:
            pid = int(parts[0])
        except ValueError as exc:
            raise ReplayUnavailable("top", "unparsable process list") from exc
        if pid == init_pid:
            continue
        survivors.append(parts[1] if len(parts) > 1 else parts[0])
    return tuple(survivors)


def _pause(seconds: float) -> None:
    time.sleep(seconds)


def _wait_stopped(run_docker: DockerRunner, container_id: str) -> None:
    for attempt in range(STOP_POLL_ATTEMPTS):
        state = _call_text(
            run_docker,
            ["container", "inspect", "-f", "{{.State.Running}}", container_id],
            step="stop_wait",
            timeout=_INSPECT_TIMEOUT,
        ).strip()
        if state == "false":
            return
        if state != "true":
            raise ReplayUnavailable("stop_wait", "unparsable state")
        if attempt + 1 < STOP_POLL_ATTEMPTS:
            _pause(STOP_POLL_PAUSE_SECONDS)
    raise ReplayUnavailable("stop_wait", "container still running")


# ---------- storage watchdog ----------


class _StorageWatchdog:
    """Polls the writable-layer size and kills the container above the
    limit. A size that cannot be read also kills the container and is
    recorded as a failure."""

    def __init__(self, run_docker: DockerRunner, container_id: str, limit_bytes: int) -> None:
        self._run_docker = run_docker
        self._container_id = container_id
        self._limit = limit_bytes
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.exceeded = False
        self.killed = False
        self.failure: str | None = None

    def _size(self) -> int | None:
        try:
            result = self._run_docker(
                ["container", "inspect", "--size", "--format", "{{.SizeRw}}", self._container_id],
                timeout=_INSPECT_TIMEOUT,
            )
        except subprocess.TimeoutExpired:
            self.failure = "timeout"
            return None
        if not isinstance(result, subprocess.CompletedProcess) or result.returncode != 0:
            code = getattr(result, "returncode", None)
            self.failure = f"inspect exit status {code}"
            return None
        try:
            value = int(_text(result.stdout).strip())
        except (ValueError, ReplayUnavailable):
            self.failure = "unparsable size"
            return None
        if value < 0:
            self.failure = "unparsable size"
            return None
        return value

    def _kill(self) -> None:
        self.killed = True
        try:
            result = self._run_docker(["kill", self._container_id], timeout=_STEP_TIMEOUT)
        except subprocess.TimeoutExpired:
            self.failure = self.failure or "kill timeout"
            return
        if not isinstance(result, subprocess.CompletedProcess) or result.returncode != 0:
            self.failure = self.failure or "kill failed"

    def check(self) -> bool:
        """One poll; returns whether polling should go on."""

        with self._lock:
            if self.killed or self.failure is not None:
                return False
            try:
                size = self._size()
            except Exception as exc:  # the thread must never die silently
                self.failure = f"inspect error: {type(exc).__name__}"
                size = None
            if size is None:
                try:
                    self._kill()
                except Exception as exc:
                    self.failure = f"{self.failure}; kill error: {type(exc).__name__}"
                return False
            if size > self._limit:
                self.exceeded = True
                try:
                    self._kill()
                except Exception as exc:
                    self.failure = f"kill error: {type(exc).__name__}"
                return False
            return True

    def _loop(self) -> None:
        while not self._stop.wait(STORAGE_POLL_SECONDS):
            if not self.check():
                return

    def start(self) -> None:
        self._thread = threading.Thread(target=self._loop, name="programbench-replay-storage", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def raise_on_failure(self) -> None:
        if self.failure is not None:
            raise ReplayUnavailable("storage_watchdog", self.failure)


# ---------- PATH inventory ----------


def _unique_name(*, scope: str, task_key: str, phase: str) -> str:
    """The managed container name of ``phase`` with a random suffix, so that
    no two calls ever share a name."""

    managed = managed_container_name(
        prefix=CONTAINER_NAME_PREFIX, scope=scope, task_id=task_key, phase=phase
    )
    return f"{managed}-{secrets.token_hex(6)}"


def _path_inventory(
    run_docker: DockerRunner,
    *,
    task_reference: str,
    scope: str,
    task_key: str,
    diff_kinds: dict[str, str],
) -> tuple[str, ...]:
    labels = managed_container_labels(scope=scope, task_id=task_key, phase=PHASE_REPLAY_PATH)
    labels[PROGRAMBENCH_LABEL] = "1"
    name = _unique_name(scope=scope, task_key=task_key, phase=PHASE_REPLAY_PATH)
    argv = [
        "run", "--rm",
        "--name", name,
        *label_args(labels),
        "--network=none",
        "--cpus", PATH_INVENTORY_CPUS,
        "--memory", PATH_INVENTORY_MEMORY,
        "--memory-swap", PATH_INVENTORY_MEMORY,
        "--pids-limit", PATH_INVENTORY_PIDS,
        "--entrypoint", "/bin/bash",
        task_reference,
        "-lc", _PATH_SCRIPT,
    ]
    try:
        text = _call_text(run_docker, argv, step="path_inventory", timeout=_STEP_TIMEOUT)
    except ReplayUnavailable as exc:
        # A client that timed out or could not report leaves the container
        # running; its name is unique to this call, so removing it by name
        # never touches another run's container.
        if exc.outcome == "timeout" or isinstance(exc.__cause__, OSError):
            try:
                run_docker(["rm", "-f", name], timeout=_STEP_TIMEOUT)
            except Exception:  # the original failure is the one reported
                pass
        raise
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        raise ReplayUnavailable("path_inventory", "no PATH line")
    raw_dirs = [entry for entry in lines[0].split(":") if entry]
    if not raw_dirs or any(not entry.startswith("/") for entry in raw_dirs):
        raise ReplayUnavailable("path_inventory", "PATH holds a relative directory")
    prefixes = tuple(f"{entry}/" for entry in raw_dirs)
    found: set[str] = set()
    for line in lines[1:]:
        if not any(line.startswith(prefix) and len(line) > len(prefix) for prefix in prefixes):
            raise ReplayUnavailable("path_inventory", "unparsable listing line")
        found.add(posixpath.normpath(line))
    directories = {posixpath.normpath(entry) for entry in raw_dirs}
    for path, kind in diff_kinds.items():
        if kind in ("A", "C") and posixpath.dirname(path) in directories:
            found.add(path)
    if len(found) > integrity.MAX_PATH_ENTRIES:
        raise ReplayUnavailable("path_inventory", "too many entries")
    return tuple(sorted(found))


# ---------- the replay ----------


def _build(
    run_docker: DockerRunner, container_id: str
) -> tuple[int | None, bool, str]:
    argv = ["exec", "-u", "0", "-w", WORKSPACE, container_id, "/bin/bash", "-lc", _BUILD_SCRIPT]
    try:
        result = run_docker(argv, timeout=REPLAY_BUILD_TIMEOUT)
    except subprocess.TimeoutExpired as exc:
        stdout, stderr = exc.output, exc.stderr
        returncode: int | None = None
        timed_out = True
    except OSError as exc:
        raise ReplayUnavailable("build", f"docker could not be run: {type(exc).__name__}") from exc
    else:
        if not isinstance(result, subprocess.CompletedProcess) or type(result.returncode) is not int:
            raise ReplayUnavailable("build", "no exit status")
        stdout, stderr = result.stdout, result.stderr
        returncode = result.returncode
        timed_out = False
    try:
        out_text, err_text = _text(stdout), _text(stderr)
    except ReplayUnavailable as exc:
        raise ReplayUnavailable("build", "output is neither text nor bytes") from exc
    combined = out_text + ("\n" if out_text and err_text else "") + err_text
    return returncode, timed_out, combined[-MAX_BUILD_OUTPUT_TAIL:]


def replay_submission(
    *,
    task_reference: str,
    archive: Path,
    reference_hashes: tuple[str, ...],
    cpus: int,
    memory_mb: int,
    storage_limit_bytes: int,
    scope: str,
    task_key: str,
    run_docker: DockerRunner,
    run_docker_input: DockerInputRunner,
    register_container: Callable[[str], None] | None = None,
) -> ReplayResult:
    """Replay ``archive`` as root in a fresh container of ``task_reference``
    (see the module docstring). Raises ``ReplayUnavailable`` when any step
    other than the build fails; raises ``ValueError`` for invalid arguments
    before any Docker call. ``register_container``, when given, is called
    with the container id after ``docker create`` and before ``docker
    start``; when it raises, the container is removed and the replay is
    unavailable."""

    if type(task_reference) is not str or _DIGEST_REFERENCE_RE.match(task_reference) is None:
        raise ValueError("task_reference must be an image reference pinned by sha256 digest")
    for label, value in (("cpus", cpus), ("memory_mb", memory_mb), ("storage_limit_bytes", storage_limit_bytes)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{label} must be a positive integer")
    hash_words = _reference_hash_words(reference_hashes)
    archive_data = _read_archive(Path(archive))
    archived = _archive_member_names(archive_data)

    labels = managed_container_labels(scope=scope, task_id=task_key, phase=PHASE_REPLAY)
    labels[PROGRAMBENCH_LABEL] = "1"
    # The name is unique to this call, so the cleanup after a failed create
    # can remove by name without ever touching another run's container.
    name = _unique_name(scope=scope, task_key=task_key, phase=PHASE_REPLAY)
    create_argv = [
        "create",
        "--name", name,
        *label_args(labels),
        "--network=none",
        "--cpus", str(cpus),
        "--memory", f"{memory_mb}m",
        "--memory-swap", f"{memory_mb}m",
        "--pids-limit", str(PIDS_LIMIT),
        "--security-opt", "no-new-privileges",
    ]
    for capability in DROPPED_CAPABILITIES:
        create_argv.extend(["--cap-drop", capability])
    create_argv.extend(["--entrypoint", "/bin/sleep", task_reference, "infinity"])

    cleanup_reference: str | None = None
    watchdog: _StorageWatchdog | None = None
    try:
        cleanup_reference = name
        container_id = _call_text(run_docker, create_argv, step="create", timeout=_STEP_TIMEOUT).strip()
        if _CONTAINER_ID_RE.match(container_id) is None:
            raise ReplayUnavailable("create", "unparsable container id")
        cleanup_reference = container_id
        if register_container is not None:
            try:
                register_container(container_id)
            except Exception as exc:
                raise ReplayUnavailable("register", f"registration failed: {type(exc).__name__}") from exc
        _call(run_docker, ["start", container_id], step="start", timeout=_STEP_TIMEOUT)
        watchdog = _StorageWatchdog(run_docker, container_id, storage_limit_bytes)
        watchdog.check()
        watchdog.raise_on_failure()
        watchdog.start()
        init_text = _call_text(
            run_docker,
            ["container", "inspect", "-f", "{{.State.Pid}}", container_id],
            step="init_pid",
            timeout=_INSPECT_TIMEOUT,
        ).strip()
        try:
            init_pid = int(init_text)
        except ValueError as exc:
            raise ReplayUnavailable("init_pid", "unparsable process id") from exc
        if init_pid <= 0:
            raise ReplayUnavailable("init_pid", "container is not running")

        # 2. wipe
        _call(
            run_docker,
            ["exec", "-u", "0", container_id, "/bin/bash", "-c", _WIPE_SCRIPT],
            step="wipe",
            timeout=_STEP_TIMEOUT,
        )
        # 3. extract
        extract_argv = ["exec", "-i", "-u", "0", container_id, "tar", "-C", WORKSPACE, "-xzf", "-"]
        try:
            extracted = run_docker_input(extract_argv, archive_data, timeout=_EXTRACT_TIMEOUT)
        except subprocess.TimeoutExpired as exc:
            raise ReplayUnavailable("extract", "timeout") from exc
        except OSError as exc:
            raise ReplayUnavailable("extract", f"docker could not be run: {type(exc).__name__}") from exc
        _checked(extracted, "extract")
        # 4. delete the reference copies, the executable, and add Git
        _call(
            run_docker,
            [
                "exec", "-u", "0", "-w", WORKSPACE,
                "-e", f"{_HASH_ENV}={' '.join(hash_words)}",
                container_id, "/bin/bash", "-c", _PREPARE_SCRIPT,
            ],
            step="prepare",
            timeout=_PREPARE_TIMEOUT,
        )
        # 5. pre-build diff
        pre_build_diff_text = _call_text(run_docker, ["diff", container_id], step="pre_build_diff", timeout=_STEP_TIMEOUT)
        compile_path = f"{WORKSPACE}/{submission.COMPILE_SCRIPT}"
        if _diff_kinds(pre_build_diff_text, "pre_build_diff").get(compile_path) not in ("A", "C"):
            raise ReplayUnavailable("pre_build_diff", "compile.sh was not written")

        # 6. build
        build_returncode, build_timed_out, build_output_tail = _build(run_docker, container_id)

        # 7. survivors, kill, wait
        watchdog.stop()
        watchdog.raise_on_failure()
        survivors: tuple[str, ...] = ()
        if not watchdog.killed:
            top_text = _call_text(
                run_docker, ["top", container_id, "-eo", "pid,args"], step="top", timeout=_STEP_TIMEOUT
            )
            survivors = _parse_survivors(top_text, init_pid)
            watchdog.check()
            watchdog.raise_on_failure()
        if not watchdog.killed:
            _call(run_docker, ["kill", container_id], step="kill", timeout=_STEP_TIMEOUT)
        _wait_stopped(run_docker, container_id)

        # 8. post-build diff of the stopped container
        docker_diff_text = _call_text(run_docker, ["diff", container_id], step="post_build_diff", timeout=_STEP_TIMEOUT)
        if not docker_diff_text.strip():
            raise ReplayUnavailable("post_build_diff", "empty diff")
        kinds = _diff_kinds(docker_diff_text, "post_build_diff")

        # 9. reads from the stopped container
        pyproject_toml = _read_if_present(
            run_docker, container_id, "pyproject.toml",
            archived=archived, kinds=kinds, limit=submission.MAX_CONTENT_BYTES,
        )
        setup_cfg = _read_if_present(
            run_docker, container_id, "setup.cfg",
            archived=archived, kinds=kinds, limit=submission.MAX_CONTENT_BYTES,
        )
        executable = _read_if_present(
            run_docker, container_id, "executable",
            archived=archived, kinds=kinds, limit=MAX_REPLAY_READ_BYTES,
        )
        executable_sha256 = (
            hashlib.sha256(executable.data).hexdigest()
            if executable.kind == "regular" and executable.data is not None
            else None
        )

        # 10. PATH inventory from the clean task image
        path_executables = _path_inventory(
            run_docker, task_reference=task_reference, scope=scope, task_key=task_key, diff_kinds=kinds
        )
        result = ReplayResult(
            build_returncode=build_returncode,
            build_timed_out=build_timed_out,
            build_output_tail=build_output_tail,
            survivors=survivors,
            storage_exceeded=watchdog.exceeded,
            docker_diff_text=docker_diff_text,
            pre_build_diff_text=pre_build_diff_text,
            pyproject_toml=pyproject_toml,
            setup_cfg=setup_cfg,
            executable_sha256=executable_sha256,
            path_executables=path_executables,
        )
    except BaseException:
        if watchdog is not None:
            watchdog.stop()
        if cleanup_reference is not None:
            try:
                run_docker(["rm", "-f", cleanup_reference], timeout=_STEP_TIMEOUT)
            except Exception:  # the original failure is the one reported
                pass
        raise
    # 11. remove (the success path; a failure here is not ignored)
    _call(run_docker, ["rm", "-f", container_id], step="remove", timeout=_STEP_TIMEOUT)
    return result


__all__ = [
    "DROPPED_CAPABILITIES",
    "MAX_BUILD_OUTPUT_TAIL",
    "MAX_REPLAY_READ_BYTES",
    "REPLAY_BUILD_TIMEOUT",
    "STORAGE_POLL_SECONDS",
    "DockerInputRunner",
    "DockerRunner",
    "ReadOutcome",
    "ReplayResult",
    "ReplayUnavailable",
    "replay_submission",
]
