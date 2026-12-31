# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Create-once request reservations in an existing trusted local Corpus."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import ExitStack, contextmanager
import fcntl
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat

from assay.corpus.store import _SUBDIRS

from crucible.common.authority_io import (
    AuthorityIOError, _open_exact_directory, descriptor_mount_id, read_exact_regular_at,
)


class RequestConflict(ValueError):
    """The request identity is invalid or already bound to different input."""


class RequestUncertain(RuntimeError):
    """The operation cannot be proved fresh or complete. Do not dispatch it."""


_LIMIT = 64 * 1024
_FINGERPRINT = re.compile(r"sha256:[0-9a-f]{64}")


@contextmanager
def _guard():
    try:
        yield
    except RequestConflict:
        raise
    except (AuthorityIOError, OSError, TypeError, ValueError, RecursionError):
        raise RequestUncertain("Cannot establish the handoff request state.") from None


def _encode(value: object) -> bytes:
    return json.dumps(value, allow_nan=False, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":")).encode("utf-8")


def _record(key: str, fingerprint: str, result: dict | None) -> bytes:
    data = {"schema": "crucible.handoff-request.v1", "key": key,
            "fingerprint": fingerprint, "result": result}
    raw = _encode({"data": data, "sha256": sha256(_encode(data)).hexdigest()})
    if len(raw) > _LIMIT:
        raise RequestUncertain("Handoff receipt exceeds its byte limit.")
    return raw


def _load(fd: int, key: str, name: str) -> tuple[str, dict | None]:
    raw, info = read_exact_regular_at(
        fd, name, maximum=_LIMIT, expected_mode=0o600, allow_empty=False,
    )
    document = json.loads(raw.decode("utf-8"))
    data = document.get("data") if type(document) is dict else None
    if type(data) is not dict:
        raise RequestUncertain("Invalid handoff receipt.")
    fingerprint = data.get("fingerprint")
    result = data.get("result")
    # Comparing the entire canonical image also rejects duplicate and extra keys.
    if (info.st_uid != os.geteuid() or type(fingerprint) is not str
            or not _FINGERPRINT.fullmatch(fingerprint)
            or (result is not None and type(result) is not dict)
            or raw != _record(key, fingerprint, result)):
        raise RequestUncertain("Inconsistent handoff receipt.")
    return fingerprint, result


def _create(fd: int, name: str, raw: bytes) -> None:
    # Never replace or discard a partial record. A crash leaves this ID blocked.
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW
    with os.fdopen(os.open(name, flags, 0o600, dir_fd=fd), "wb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    os.fsync(fd)


class _Claim:
    def __init__(self, fd: int, key: str, fingerprint: str, result: dict | None,
                 check_binding: Callable[[], None]):
        self._fd = fd
        self._check_binding = check_binding
        self._key = key
        self._fingerprint = fingerprint
        self.result = result

    def complete(self, result: dict) -> None:
        with _guard():
            if self._fd < 0 or self.result is not None or type(result) is not dict:
                raise RequestUncertain("A live, fresh claim and a result object are required.")
            self._check_binding()
            if _load(self._fd, self._key, "request.json") != (self._fingerprint, None):
                raise RequestUncertain("The request reservation changed.")
            raw = _record(self._key, self._fingerprint, result)
            decoded = json.loads(raw)["data"]["result"]
            if decoded != result:
                raise RequestUncertain("The result must contain only JSON values.")
            _create(self._fd, "result.json", raw)
            self._check_binding()
            self.result = decoded


@contextmanager
def claim_request(spec_dir: Path, request_id: str, fingerprint: str):
    """Serialize one ID through terminal publication. The caller validates replay evidence."""
    if (type(request_id) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}", request_id)
            or type(fingerprint) is not str or not _FINGERPRINT.fullmatch(fingerprint)):
        raise RequestConflict("Invalid handoff request identity.")
    key = sha256(request_id.encode("ascii")).hexdigest()
    with ExitStack() as stack:
        with _guard():
            claim = _admit(stack, Path(spec_dir).absolute(), key, fingerprint)
        try:
            yield claim
        finally:
            claim._fd = -1


def _admit(stack: ExitStack, root: Path, key: str, fingerprint: str) -> _Claim:
    def hold(descriptor: int) -> int:
        stack.callback(os.close, descriptor)
        return descriptor

    corpus = hold(_open_exact_directory(root))
    for name in _SUBDIRS:
        if not stat.S_ISDIR(os.stat(name, dir_fd=corpus, follow_symlinks=False).st_mode):
            raise RequestUncertain("An existing local Corpus is required.")

    def directory(parent: int, name: str, *, create: bool) -> int:
        if create:
            os.mkdir(name, 0o700, dir_fd=parent)
        fd = hold(os.open(name, os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent))
        info = os.fstat(fd)
        if (info.st_uid != os.geteuid() or stat.S_IMODE(info.st_mode) != 0o700
                or descriptor_mount_id(fd) != descriptor_mount_id(parent)):
            raise RequestUncertain("Unsafe request directory.")
        return fd

    try:
        index = directory(corpus, "handoff_requests", create=True)
    except FileExistsError:
        index = directory(corpus, "handoff_requests", create=False)
    os.fsync(corpus)
    lock_name = key + ".lock"
    lock = hold(os.open(lock_name, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK,
                        0o600, dir_fd=index))
    fcntl.flock(lock, fcntl.LOCK_EX)
    info = os.fstat(lock)
    if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size not in (0, 32)
            or stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != os.geteuid()
            or descriptor_mount_id(lock) != descriptor_mount_id(index)
            or not os.path.samestat(info, os.stat(lock_name, dir_fd=index, follow_symlinks=False))):
        raise RequestUncertain("Unsafe request lock.")

    # Bind the lock to the reservation. Losing either one alone cannot
    # make a previously dispatched request appear fresh.
    fresh = info.st_size == 0
    fd = directory(index, key, create=fresh)
    if fresh:
        os.fsync(index)
        reservation = _record(key, fingerprint, None)
        _create(fd, "request.json", reservation)
        if os.write(lock, sha256(reservation).digest()) != 32:
            raise RequestUncertain("Incomplete lock binding.")
        os.fsync(lock)
        result = None
    else:
        recorded, empty = _load(fd, key, "request.json")
        if empty is not None or os.pread(lock, 33, 0) != sha256(_record(key, recorded, None)).digest():
            raise RequestUncertain("Invalid handoff reservation.")
        if recorded != fingerprint:
            raise RequestConflict("Request ID already belongs to different input.")
        completed, result = _load(fd, key, "result.json")
        if completed != recorded or result is None:
            raise RequestUncertain("Incomplete handoff receipt.")

    marker = sha256(_record(key, fingerprint, None)).digest()

    def check_binding() -> None:
        current = _open_exact_directory(root / "handoff_requests" / key)
        try:
            entry = os.stat(lock_name, dir_fd=index, follow_symlinks=False)
            if (not os.path.samestat(os.fstat(current), os.fstat(fd))
                    or descriptor_mount_id(current) != descriptor_mount_id(fd)
                    or not os.path.samestat(entry, info) or entry.st_nlink != 1
                    or os.pread(lock, 33, 0) != marker):
                raise RequestUncertain("The request directory or lock changed.")
        finally:
            os.close(current)

    check_binding()
    return _Claim(fd, key, fingerprint, result, check_binding)
