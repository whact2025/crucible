#!/usr/bin/python3
# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Privileged tmpfs-bounded storage helper for Crucible sandboxes.

This helper speaks the protocol consumed by
:class:`crucible.common.storage_quota.KernelQuotaBackend`::

    crucible_tmpfs_quota_helper.py --config FILE reconcile --owner-host HOST
    crucible_tmpfs_quota_helper.py --config FILE reserve --owner-host HOST \
        --owner-pid PID --owner-start-token TOKEN --limit-bytes BYTES \
        --path PATH [--path PATH ...]
    crucible_tmpfs_quota_helper.py --config FILE release --token TOKEN
    crucible_tmpfs_quota_helper.py --config FILE retire --token TOKEN
    crucible_tmpfs_quota_helper.py --config FILE probe
    crucible_tmpfs_quota_helper.py --config FILE status

It serves hosts where project quotas are unavailable, for example inside a
user namespace whose kernel refuses project ids.  Each lease gets its own
tmpfs, mounted ``nosuid,nodev`` with ``size=`` and ``nr_inodes=`` limits in a
private ``volume_root``.  Every leased directory is covered by a bind mount of
its own subdirectory of that tmpfs, so all paths of one lease share one byte
budget and one inode budget.  Execution stays allowed because builds run
binaries from their workspace.

The bound is memory: tmpfs pages are charged to the memory limit of the
process or container that writes them.  The configuration therefore carries a
ceiling for one lease and a ceiling for the sum of all leases whose mounts may
still exist; every allowed inode is charged ``INODE_COST_BYTES`` in both.

``reserve`` accepts only existing, empty, canonical directories below
``allowed_root``; nothing is ever copied in or out.  ``release`` keeps the
mounts and the data, because callers still read their workspace after it.
``retire`` unmounts the binds and the tmpfs, which discards the contents, and
commits RETIRED only after no mount with the lease's source remains in this
mount namespace and no visible process in another mount namespace holds it.
``reconcile`` collects abandoned reservations, leases of exited owners,
released leases whose directories are empty, and retirements already begun.
A lease whose mounts vanished without the helper (a restart, an external
unmount) is reported as LOST; the helper never remounts over a path.

The helper only unmounts mounts that its ledger records and that
``/proc/self/mountinfo`` shows with the recorded identity; it never uses a
lazy or forced unmount and never removes anything outside ``volume_root``.

Configuration (``--config``, a root-owned JSON object, no defaults file)::

    {
      "allowed_root": "/srv/crucible/tasks",
      "volume_root": "/srv/crucible-tmpfs/volumes",
      "ledger_path": "/srv/crucible-tmpfs/state/leases.sqlite3",
      "runtime_process_name": "dockerd",
      "max_lease_bytes": 17179869184,
      "max_total_bytes": 68719476736,
      "inode_limit": 200000,
      "max_paths": 16
    }

``volume_root`` and the ledger directory must already exist, be owned by root
with mode 0700, and lie outside ``allowed_root``.  Always start the helper as
``sudo -n /usr/bin/python3 -I <helper> --config <file>``.  Interpreter and
loader environment variables act before the helper's first line, so its own
refusal of them cannot stop their code; ``-I`` and sudo's environment reset
can.  Starting the file through its ``#!`` line is safe only under a sudoers
rule that resets the environment and keeps no ``PYTHON*`` or ``LD_*``
variable.

``reconcile`` also accepts ``--owner-pid PID --owner-start-token TOKEN``; it
then acts only on the leases of that one owner process and leaves every other
row and mount untouched.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import fcntl
import json
import os
import re
import secrets
import socket
import sqlite3
import stat
import sys
import time
from dataclasses import dataclass, field
from typing import IO, Iterator, Sequence

PROGRAM = "crucible-tmpfs-quota-helper"
TRUSTED_UID = 0

LEASE_PREPARING = "PREPARING"
LEASE_ACTIVE = "ACTIVE"
LEASE_RELEASING = "RELEASING"
LEASE_RETIRING = "RETIRING"
LEASE_RETIRED = "RETIRED"
LEASE_LOST = "LOST"
NON_TERMINAL_STATES = (LEASE_PREPARING, LEASE_ACTIVE, LEASE_RELEASING, LEASE_RETIRING)
TERMINAL_STATES = (LEASE_RETIRED, LEASE_LOST)

SOURCE_PREFIX = "crucible-tmpfs-"
VOLUME_MARKER = ".crucible-tmpfs-ledger"
INODE_COST_BYTES = 1024
MAX_CLEANUPS_PER_RECONCILE = 32
DEFAULT_INODE_LIMIT = 200_000
DEFAULT_MAX_PATHS = 16
LEDGER_SCHEMA_VERSION = "1"

# linux/mount.h and sys/mount.h constants.
MS_NOSUID = 0x2
MS_NODEV = 0x4
MS_REMOUNT = 0x20
MS_BIND = 0x1000
UMOUNT_NOFOLLOW = 0x8
# A process whose mount namespace is refused is looked at again this many
# times, this far apart, before the command gives up (about two seconds).
PROCESS_SCAN_RETRIES = 8
PROCESS_SCAN_PAUSE_SECONDS = 0.25
ST_RDONLY = getattr(os, "ST_RDONLY", 1)
ST_NOSUID = getattr(os, "ST_NOSUID", 2)
ST_NODEV = getattr(os, "ST_NODEV", 4)
ST_NOEXEC = getattr(os, "ST_NOEXEC", 8)

_LEASE_TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{43}\Z")
_LEASE_ID_RE = re.compile(r"[0-9a-f]{32}\Z")
_LINUX_FD_ALIAS_RE = re.compile(
    r"(?P<root>/proc/self/fd|/dev/fd)/(?P<descriptor>[1-9][0-9]*)\Z"
)
_OCTAL_ESCAPE_RE = re.compile(rb"\\([0-7]{3})")
_DIRECTORY_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
_CONFIG_KEYS = frozenset(
    {
        "allowed_root",
        "volume_root",
        "ledger_path",
        "runtime_process_name",
        "max_lease_bytes",
        "max_total_bytes",
        "inode_limit",
        "max_paths",
    }
)
_REQUIRED_CONFIG_KEYS = frozenset(
    {
        "allowed_root",
        "volume_root",
        "ledger_path",
        "runtime_process_name",
        "max_lease_bytes",
        "max_total_bytes",
    }
)


class HelperError(RuntimeError):
    """An operation could not be completed without weakening the bound."""


class Deferred(HelperError):
    """Cleanup cannot finish yet; the bound and its budget still hold."""


# ---------------------------------------------------------------------------
# System effects.  Every mount, unmount, mount-table read, statvfs and chown
# goes through this one object so that tests can replace it in-process.
# ---------------------------------------------------------------------------


class LinuxSystem:
    """The real kernel interface used by the helper."""

    def __init__(self) -> None:
        self._libc: ctypes.CDLL | None = None

    def _c(self) -> ctypes.CDLL:
        if self._libc is None:
            # CDLL(None) uses the already loaded C library; find_library
            # would execute a program to locate it.
            libc = ctypes.CDLL(None, use_errno=True)
            libc.mount.argtypes = [
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_ulong,
                ctypes.c_char_p,
            ]
            libc.mount.restype = ctypes.c_int
            libc.umount2.argtypes = [ctypes.c_char_p, ctypes.c_int]
            libc.umount2.restype = ctypes.c_int
            self._libc = libc
        return self._libc

    @staticmethod
    def _fd_path(descriptor: int) -> bytes:
        return f"/proc/self/fd/{int(descriptor)}".encode("ascii")

    def _mount(
        self,
        source: bytes | None,
        target: bytes,
        fstype: bytes | None,
        flags: int,
        data: bytes | None,
    ) -> None:
        if self._c().mount(source, target, fstype, flags, data) != 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))

    def mount_tmpfs(
        self, target_fd: int, source: str, size_bytes: int, nr_inodes: int
    ) -> None:
        data = f"size={size_bytes},nr_inodes={nr_inodes},mode=0700".encode("ascii")
        self._mount(
            source.encode("ascii"),
            self._fd_path(target_fd),
            b"tmpfs",
            MS_NOSUID | MS_NODEV,
            data,
        )

    def bind_mount(self, source_fd: int, target_fd: int) -> None:
        self._mount(
            self._fd_path(source_fd), self._fd_path(target_fd), None, MS_BIND, None
        )

    def remount_bind_restrict(self, target_fd: int) -> None:
        self._mount(
            None,
            self._fd_path(target_fd),
            None,
            MS_REMOUNT | MS_BIND | MS_NOSUID | MS_NODEV,
            None,
        )

    def unmount_at(self, parent_fd: int, name: str) -> None:
        # A descriptor on the mount itself would make it busy, so the mount
        # is named by one path component below a held parent directory; a
        # renamed ancestor cannot redirect that name.
        if not name or "/" in name or name in {".", ".."}:
            raise OSError(errno.EINVAL, "unmount name must be one path component")
        saved = os.open(".", getattr(os, "O_PATH", os.O_RDONLY) | os.O_CLOEXEC)
        try:
            os.fchdir(parent_fd)
            try:
                if self._c().umount2(os.fsencode(name), UMOUNT_NOFOLLOW) != 0:
                    error = ctypes.get_errno()
                    raise OSError(error, os.strerror(error))
            finally:
                os.fchdir(saved)
        finally:
            os.close(saved)

    def mountinfo(self, pid: int | None = None) -> bytes:
        target = "self" if pid is None else str(int(pid))
        with open(f"/proc/{target}/mountinfo", "rb") as stream:
            return stream.read()

    def pids(self) -> list[int]:
        return sorted(int(name) for name in os.listdir("/proc") if name.isdecimal())

    def process_name(self, pid: int) -> str | None:
        try:
            with open(f"/proc/{int(pid)}/comm", "rb") as stream:
                return os.fsdecode(stream.read().rstrip(b"\n"))
        except (FileNotFoundError, ProcessLookupError):
            return None

    def mount_namespace(self, pid: int | None = None) -> str:
        target = "self" if pid is None else str(int(pid))
        return os.readlink(f"/proc/{target}/ns/mnt")

    def pause(self, seconds: float) -> None:
        time.sleep(seconds)

    def statvfs(self, path_or_fd: str | int) -> os.statvfs_result:
        return os.statvfs(path_or_fd)

    def stat_identity(self, path_or_fd: str | int) -> tuple[int, int]:
        if isinstance(path_or_fd, int):
            info = os.fstat(path_or_fd)
        else:
            info = os.stat(path_or_fd, follow_symlinks=False)
        return info.st_dev, info.st_ino

    def chown(self, dir_fd: int, name: str, uid: int, gid: int) -> None:
        os.chown(name, uid, gid, dir_fd=dir_fd, follow_symlinks=False)

    def geteuid(self) -> int:
        return os.geteuid()

    def hostname(self) -> str:
        return socket.gethostname()

    def boot_id(self) -> str:
        with open("/proc/sys/kernel/random/boot_id", "rb") as stream:
            return stream.read().decode("ascii").strip()

    def page_size(self) -> int:
        return int(os.sysconf("SC_PAGE_SIZE"))

    def process_identity(self, pid: int) -> tuple[str, str] | None:
        if pid <= 0:
            return None
        try:
            with open(f"/proc/{int(pid)}/stat", "rb") as stream:
                raw = stream.read().decode("utf-8", errors="replace")
        except OSError:
            return None
        command_end = raw.rfind(")")
        if command_end < 0:
            return None
        fields = raw[command_end + 1 :].split()
        try:
            state = fields[0]
            start_token = fields[19]
            int(start_token)
        except (IndexError, ValueError):
            return None
        if state in {"Z", "X", "x"}:
            return None
        return start_token, state


SYSTEM = LinuxSystem()


# ---------------------------------------------------------------------------
# Mount table.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Mount:
    mount_id: int
    parent_id: int
    device: str
    root: str
    mount_point: str
    options: frozenset[str]
    propagation: tuple[str, ...]
    fstype: str
    source: str
    super_options: tuple[str, ...]

    def super_option(self, name: str) -> str | None:
        prefix = name + "="
        for option in self.super_options:
            if option.startswith(prefix):
                return option[len(prefix) :]
        return None


def _unescape(raw: bytes) -> str:
    # The kernel escapes space, tab, newline and backslash as \NNN octal.
    # Decoding with os.fsdecode matches how Python decodes path arguments.
    return os.fsdecode(
        _OCTAL_ESCAPE_RE.sub(lambda match: bytes([int(match.group(1), 8) & 0xFF]), raw)
    )


def parse_mountinfo(raw: bytes) -> tuple[Mount, ...]:
    mounts: list[Mount] = []
    for line in raw.split(b"\n"):
        if not line:
            continue
        fields = line.split(b" ")
        try:
            separator = fields.index(b"-", 6)
            mounts.append(
                Mount(
                    mount_id=int(fields[0]),
                    parent_id=int(fields[1]),
                    device=fields[2].decode("ascii"),
                    root=_unescape(fields[3]),
                    mount_point=_unescape(fields[4]),
                    options=frozenset(_unescape(fields[5]).split(",")),
                    propagation=tuple(_unescape(item) for item in fields[6:separator]),
                    fstype=_unescape(fields[separator + 1]),
                    source=_unescape(fields[separator + 2]),
                    super_options=tuple(_unescape(fields[separator + 3]).split(",")),
                )
            )
        except (IndexError, ValueError, UnicodeError) as exc:
            raise HelperError("malformed /proc/self/mountinfo") from exc
    return tuple(mounts)


def _is_within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _strictly_inside(path: str, root: str) -> bool:
    return path != root and _is_within(path, root)


class MountTable:
    def __init__(self, mounts: Sequence[Mount]) -> None:
        self.mounts = tuple(mounts)

    def ids(self) -> set[int]:
        return {mount.mount_id for mount in self.mounts}

    def with_source(self, source: str) -> list[Mount]:
        return [mount for mount in self.mounts if mount.source == source]

    def at(self, point: str) -> list[Mount]:
        return [mount for mount in self.mounts if mount.mount_point == point]

    def is_covered(self, mount: Mount) -> bool:
        return any(
            other.parent_id == mount.mount_id and other.mount_point == mount.mount_point
            for other in self.mounts
        )

    def inside(self, point: str) -> list[Mount]:
        return [m for m in self.mounts if _strictly_inside(m.mount_point, point)]

    def containing(self, path: str) -> Mount | None:
        candidates = [m for m in self.mounts if _is_within(path, m.mount_point)]
        if not candidates:
            return None
        longest = max(len(m.mount_point) for m in candidates)
        deepest = [m for m in candidates if len(m.mount_point) == longest]
        uncovered = [m for m in deepest if not self.is_covered(m)]
        return (uncovered or deepest)[-1]


def _read_own_table() -> MountTable:
    try:
        raw = SYSTEM.mountinfo()
    except OSError as exc:
        raise HelperError(f"cannot read mount table: {exc}") from exc
    return MountTable(parse_mountinfo(raw))


# ---------------------------------------------------------------------------
# Hygiene checks.
# ---------------------------------------------------------------------------


def _plain_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise HelperError(f"{name} must be an integer")
    return value


def _check_path_text(path: object, name: str) -> str:
    if not isinstance(path, str) or not path.startswith("/"):
        raise HelperError(f"{name} must be an absolute path")
    if any(ord(character) < 32 or ord(character) == 127 for character in path):
        raise HelperError(f"{name} contains control characters")
    if path.startswith("//") or os.path.normpath(path) != path:
        raise HelperError(f"{name} must be a normalized absolute path: {path}")
    return path


def _assert_clean_environment() -> None:
    # This check cannot protect anything by itself: loader variables act
    # before Python starts, and interpreter variables (PYTHONPATH with a
    # sitecustomize module, PYTHONHOME, ...) run their code during interpreter
    # start-up, before this module's first line.  The protection is starting
    # the helper as "/usr/bin/python3 -I" under an environment-resetting sudo.
    # The check only stops a misconfigured invocation from going on to change
    # mounts, so that the operator sees the mistake.
    names = sorted(name for name in os.environ if name.startswith("LD_"))
    if not sys.flags.ignore_environment:
        names += sorted(name for name in os.environ if name.startswith("PYTHON"))
    if names:
        raise HelperError(
            "refusing to run with interpreter or loader environment variables: "
            f"{', '.join(names)}; start the helper as /usr/bin/python3 -I under "
            "a clean environment (code named by these variables may already "
            "have run)"
        )


def _assert_secure_script() -> None:
    script_text = __file__
    if not isinstance(script_text, str):
        raise HelperError("helper executable identity is not textual")
    descriptor_match = _LINUX_FD_ALIAS_RE.fullmatch(script_text)
    if descriptor_match is None:
        try:
            info = os.lstat(script_text)
        except OSError as exc:
            raise HelperError(f"cannot inspect helper executable: {exc}") from exc
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise HelperError("helper executable must be a regular file, not a symlink")
    else:
        alias_root = descriptor_match.group("root")
        descriptor_text = descriptor_match.group("descriptor")
        descriptor = int(descriptor_text)
        if descriptor < 3 or str(descriptor) != descriptor_text:
            raise HelperError("helper executable descriptor alias is not canonical")
        try:
            alias_root_info = os.lstat(alias_root)
            followed_root_info = os.stat(alias_root, follow_symlinks=True)
            proc_root_info = os.stat("/proc/self/fd", follow_symlinks=True)
            alias_info = os.lstat(script_text)
            info = os.fstat(descriptor)
            followed_info = os.stat(script_text, follow_symlinks=True)
        except OSError as exc:
            raise HelperError(
                f"cannot inspect helper executable descriptor: {exc}"
            ) from exc
        alias_root_type_is_valid = (
            alias_root == "/proc/self/fd" and stat.S_ISDIR(alias_root_info.st_mode)
        ) or (alias_root == "/dev/fd" and stat.S_ISLNK(alias_root_info.st_mode))
        if (
            not alias_root_type_is_valid
            or (
                followed_root_info.st_dev,
                followed_root_info.st_ino,
                followed_root_info.st_mode,
            )
            != (proc_root_info.st_dev, proc_root_info.st_ino, proc_root_info.st_mode)
            or not stat.S_ISLNK(alias_info.st_mode)
            or (info.st_dev, info.st_ino, info.st_mode, info.st_uid, info.st_nlink)
            != (
                followed_info.st_dev,
                followed_info.st_ino,
                followed_info.st_mode,
                followed_info.st_uid,
                followed_info.st_nlink,
            )
        ):
            raise HelperError(
                "helper executable descriptor alias changed during inspection"
            )
        if not stat.S_ISREG(info.st_mode):
            raise HelperError("helper executable descriptor must hold a regular file")
    if info.st_uid != TRUSTED_UID or info.st_mode & 0o022:
        raise HelperError(
            "helper executable must be root-owned and not group/world writable"
        )


@contextlib.contextmanager
def _open_secure_regular(path: str) -> Iterator[IO[str]]:
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    try:
        descriptor = os.open(path, flags)
    except OSError as exc:
        raise HelperError(f"cannot securely open {path}: {exc}") from exc
    try:
        info = os.fstat(descriptor)
        if not stat.S_ISREG(info.st_mode):
            raise HelperError(f"not a regular file: {path}")
        if info.st_uid != TRUSTED_UID or info.st_mode & 0o022:
            raise HelperError(
                f"{path} must be owned by uid {TRUSTED_UID} and not "
                "group/world writable"
            )
        with os.fdopen(descriptor, "r", encoding="utf-8", closefd=False) as stream:
            yield stream
    finally:
        os.close(descriptor)


def _walk_error(current: str, name: str, parent_fd: int, exc: OSError) -> HelperError:
    if exc.errno in {errno.ELOOP, errno.ENOTDIR}:
        try:
            info = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        except OSError:
            info = None
        if info is not None and stat.S_ISLNK(info.st_mode):
            return HelperError(f"symlink path component is forbidden: {current}")
        return HelperError(f"path is not a directory: {current}")
    if exc.errno == errno.ENOENT:
        return HelperError(f"path does not resolve: {current}: {exc.strerror}")
    return HelperError(f"cannot open path component {current}: {exc.strerror}")


def _open_below(base_fd: int, base_path: str, relative: str) -> int:
    """Open a directory by an O_NOFOLLOW walk from a held directory."""

    descriptor = os.dup(base_fd)
    current = base_path
    try:
        for name in [part for part in relative.split("/") if part]:
            if name in {".", ".."}:
                raise HelperError(f"path must already be canonical: {current}/{name}")
            current = current.rstrip("/") + "/" + name
            try:
                child = os.open(name, _DIRECTORY_FLAGS, dir_fd=descriptor)
            except OSError as exc:
                raise _walk_error(current, name, descriptor, exc) from exc
            os.close(descriptor)
            descriptor = child
    except BaseException:
        os.close(descriptor)
        raise
    return descriptor


def _open_absolute(path: str) -> int:
    root = os.open("/", os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        return _open_below(root, "/", path)
    finally:
        os.close(root)


# ---------------------------------------------------------------------------
# Configuration.
# ---------------------------------------------------------------------------


def _overlaps(first: str, second: str) -> bool:
    return _is_within(first, second) or _is_within(second, first)


@dataclass(frozen=True)
class Config:
    path: str
    allowed_root: str
    volume_root: str
    ledger_path: str
    runtime_process_name: str
    max_lease_bytes: int
    max_total_bytes: int
    inode_limit: int
    max_paths: int

    @property
    def ledger_dir(self) -> str:
        return os.path.dirname(self.ledger_path)

    @property
    def ledger_name(self) -> str:
        return os.path.basename(self.ledger_path)

    @classmethod
    def load(cls, path: str, *, page_size: int) -> "Config":
        if not isinstance(path, str) or not os.path.isabs(path):
            raise HelperError("configuration path must be absolute")

        def no_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
            keys = [key for key, _ in pairs]
            duplicates = sorted({key for key in keys if keys.count(key) > 1})
            if duplicates:
                raise ValueError(f"duplicate keys: {', '.join(duplicates)}")
            return dict(pairs)

        def no_constants(value: str) -> object:
            raise ValueError(f"unsupported JSON constant {value}")

        with _open_secure_regular(path) as stream:
            try:
                raw = json.load(
                    stream,
                    object_pairs_hook=no_duplicates,
                    parse_constant=no_constants,
                )
            except (OSError, UnicodeError, ValueError) as exc:
                raise HelperError(f"invalid configuration: {exc}") from exc
        if not isinstance(raw, dict):
            raise HelperError("configuration must be a JSON object")
        unknown = sorted(set(raw) - _CONFIG_KEYS)
        if unknown:
            raise HelperError(f"unknown configuration keys: {', '.join(unknown)}")
        missing = sorted(_REQUIRED_CONFIG_KEYS - set(raw))
        if missing:
            raise HelperError(f"missing configuration keys: {', '.join(missing)}")
        config = cls(
            path=path,
            allowed_root=_check_path_text(raw["allowed_root"], "allowed_root"),
            volume_root=_check_path_text(raw["volume_root"], "volume_root"),
            ledger_path=_check_path_text(raw["ledger_path"], "ledger_path"),
            runtime_process_name=raw["runtime_process_name"],  # type: ignore[arg-type]
            max_lease_bytes=_plain_int(raw["max_lease_bytes"], "max_lease_bytes"),
            max_total_bytes=_plain_int(raw["max_total_bytes"], "max_total_bytes"),
            inode_limit=_plain_int(
                raw.get("inode_limit", DEFAULT_INODE_LIMIT), "inode_limit"
            ),
            max_paths=_plain_int(raw.get("max_paths", DEFAULT_MAX_PATHS), "max_paths"),
        )
        config.validate(page_size=page_size)
        return config

    def validate(self, *, page_size: int) -> None:
        name = self.runtime_process_name
        if (
            not isinstance(name, str)
            or not 1 <= len(name) <= 15
            or "/" in name
            or not name.strip()
            or any(ord(character) < 32 or ord(character) == 127 for character in name)
        ):
            raise HelperError(
                "runtime_process_name must be a process name of 1 to 15 characters"
            )
        if self.allowed_root == "/":
            raise HelperError("allowed_root must not be /")
        try:
            resolved = os.path.realpath(self.allowed_root, strict=True)
        except OSError as exc:
            raise HelperError(
                "allowed_root must be a canonical directory without symlinks: "
                f"{self.allowed_root}"
            ) from exc
        if resolved != self.allowed_root or not os.path.isdir(resolved):
            raise HelperError(
                "allowed_root must be a canonical directory without symlinks: "
                f"{self.allowed_root}"
            )
        if self.volume_root == "/" or _overlaps(self.volume_root, self.allowed_root):
            raise HelperError("volume_root must not overlap allowed_root")
        ledger_dir = self.ledger_dir
        if (
            not self.ledger_name
            or self.ledger_name in {".", ".."}
            or ledger_dir == "/"
            or _overlaps(ledger_dir, self.allowed_root)
            or _overlaps(ledger_dir, self.volume_root)
        ):
            raise HelperError(
                "ledger directory must not overlap allowed_root or volume_root"
            )
        if not 1 <= self.max_paths <= 256:
            raise HelperError("max_paths is out of range")
        if not self.max_paths + 2 <= self.inode_limit <= 2**32 - 1:
            raise HelperError("inode_limit is out of range")
        if not page_size <= self.max_lease_bytes < 2**63:
            raise HelperError("max_lease_bytes is out of range")
        if self.max_total_bytes < self.max_lease_bytes:
            raise HelperError("max_total_bytes must be at least max_lease_bytes")
        if self.max_total_bytes >= 2**63:
            raise HelperError("max_total_bytes is out of range")


# ---------------------------------------------------------------------------
# Ledger.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LeasePath:
    position: int
    path: str
    subdir: str
    disk_device: int
    disk_inode: int
    uid: int
    gid: int
    mode: int
    dir_bytes: int
    bind_mount_id: int | None


@dataclass(frozen=True)
class Lease:
    token: str
    lease_id: str
    state: str
    owner_host: str
    owner_pid: int
    owner_start_token: str
    owner_boot_id: str
    mount_namespace: str
    limit_bytes: int
    size_bytes: int
    inode_limit: int
    page_size: int
    volume_dir: str
    source: str
    tmpfs_mount_id: int | None
    tmpfs_device: str | None
    created_at: float
    updated_at: float
    last_error: str | None
    lost_reason: str | None
    paths: tuple[LeasePath, ...] = field(default=())

    @property
    def short_id(self) -> str:
        return self.lease_id[:8]

    @property
    def charge(self) -> int:
        return self.size_bytes + self.inode_limit * INODE_COST_BYTES


class Ledger:
    """Root-owned SQLite ledger serialized by an adjacent advisory lock."""

    def __init__(self, dir_fd: int, name: str) -> None:
        self.dir_fd = dir_fd
        self.name = name
        self.lock_descriptor: int | None = None
        self.connection: sqlite3.Connection | None = None

    def __enter__(self) -> "Ledger":
        try:
            self.lock_descriptor = self._open_state_file(self.name + ".lock")
            fcntl.flock(self.lock_descriptor, fcntl.LOCK_EX)
            os.close(self._open_state_file(self.name))
            # The ledger is reached through the walked parent descriptor so a
            # renamed ancestor cannot point SQLite at another directory.
            connection = sqlite3.connect(
                f"/proc/self/fd/{self.dir_fd}/{self.name}",
                timeout=30,
                isolation_level=None,
            )
            connection.row_factory = sqlite3.Row
            self.connection = connection
            connection.execute("PRAGMA journal_mode=DELETE")
            connection.execute("PRAGMA synchronous=FULL")
            connection.execute("PRAGMA foreign_keys=ON")
            self._initialize()
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        if self.lock_descriptor is not None:
            fcntl.flock(self.lock_descriptor, fcntl.LOCK_UN)
            os.close(self.lock_descriptor)
            self.lock_descriptor = None

    def _open_state_file(self, name: str) -> int:
        flags = os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW
        try:
            descriptor = os.open(name, flags, 0o600, dir_fd=self.dir_fd)
        except OSError as exc:
            raise HelperError(f"cannot securely open state file {name}: {exc}") from exc
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != TRUSTED_UID
            or info.st_mode & 0o077
        ):
            os.close(descriptor)
            raise HelperError(
                f"state file must be private and owned by uid {TRUSTED_UID}: {name}"
            )
        return descriptor

    @property
    def db(self) -> sqlite3.Connection:
        if self.connection is None:
            raise HelperError("ledger is not open")
        return self.connection

    @contextlib.contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield self.db
        except BaseException:
            self.db.rollback()
            raise
        else:
            self.db.commit()

    def _initialize(self) -> None:
        with self.transaction() as db:
            db.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS leases (
                    token TEXT PRIMARY KEY,
                    lease_id TEXT NOT NULL UNIQUE,
                    state TEXT NOT NULL CHECK (state IN (
                        'PREPARING','ACTIVE','RELEASING','RETIRING','RETIRED','LOST'
                    )),
                    owner_host TEXT NOT NULL,
                    owner_pid INTEGER NOT NULL,
                    owner_start_token TEXT NOT NULL,
                    owner_boot_id TEXT NOT NULL,
                    mount_namespace TEXT NOT NULL,
                    limit_bytes INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    inode_limit INTEGER NOT NULL,
                    page_size INTEGER NOT NULL,
                    volume_dir TEXT NOT NULL,
                    source TEXT NOT NULL,
                    tmpfs_mount_id INTEGER,
                    tmpfs_device TEXT,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_error TEXT,
                    lost_reason TEXT
                );
                CREATE TABLE IF NOT EXISTS lease_paths (
                    token TEXT NOT NULL REFERENCES leases(token),
                    position INTEGER NOT NULL,
                    path TEXT NOT NULL,
                    subdir TEXT NOT NULL,
                    disk_device INTEGER NOT NULL,
                    disk_inode INTEGER NOT NULL,
                    uid INTEGER NOT NULL,
                    gid INTEGER NOT NULL,
                    mode INTEGER NOT NULL,
                    dir_bytes INTEGER NOT NULL,
                    bind_mount_id INTEGER,
                    PRIMARY KEY (token, position),
                    UNIQUE (token, path)
                );
                """
            )
            version = db.execute(
                "SELECT value FROM metadata WHERE key = 'schema_version'"
            ).fetchone()
            if version is None:
                db.execute(
                    "INSERT INTO metadata(key, value) VALUES ('schema_version', ?), "
                    "('helper_kind', 'tmpfs')",
                    (LEDGER_SCHEMA_VERSION,),
                )
            elif version["value"] != LEDGER_SCHEMA_VERSION:
                raise HelperError(f"unsupported ledger schema version: {version['value']}")

    def metadata(self) -> dict[str, str]:
        return {
            row["key"]: row["value"]
            for row in self.db.execute("SELECT key, value FROM metadata")
        }

    def set_metadata(self, values: dict[str, str]) -> None:
        with self.transaction() as db:
            for key, value in values.items():
                db.execute(
                    "INSERT OR REPLACE INTO metadata(key, value) VALUES (?, ?)",
                    (key, value),
                )

    def _paths(self, token: str) -> tuple[LeasePath, ...]:
        return tuple(
            LeasePath(
                position=row["position"],
                path=row["path"],
                subdir=row["subdir"],
                disk_device=row["disk_device"],
                disk_inode=row["disk_inode"],
                uid=row["uid"],
                gid=row["gid"],
                mode=row["mode"],
                dir_bytes=row["dir_bytes"],
                bind_mount_id=row["bind_mount_id"],
            )
            for row in self.db.execute(
                "SELECT * FROM lease_paths WHERE token = ? ORDER BY position",
                (token,),
            )
        )

    def _lease(self, row: sqlite3.Row) -> Lease:
        values = {key: row[key] for key in row.keys()}
        return Lease(**values, paths=self._paths(row["token"]))

    def lease(self, token: str) -> Lease | None:
        row = self.db.execute("SELECT * FROM leases WHERE token = ?", (token,)).fetchone()
        return None if row is None else self._lease(row)

    def leases(self) -> list[Lease]:
        return [
            self._lease(row)
            for row in self.db.execute(
                "SELECT * FROM leases ORDER BY created_at, rowid"
            ).fetchall()
        ]

    def insert_preparing(self, lease: Lease) -> None:
        with self.transaction() as db:
            db.execute(
                "INSERT INTO leases(token, lease_id, state, owner_host, owner_pid, "
                "owner_start_token, owner_boot_id, mount_namespace, limit_bytes, "
                "size_bytes, inode_limit, page_size, volume_dir, source, "
                "tmpfs_mount_id, tmpfs_device, created_at, updated_at, last_error, "
                "lost_reason) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, "
                "NULL, NULL, ?, ?, NULL, NULL)",
                (
                    lease.token,
                    lease.lease_id,
                    LEASE_PREPARING,
                    lease.owner_host,
                    lease.owner_pid,
                    lease.owner_start_token,
                    lease.owner_boot_id,
                    lease.mount_namespace,
                    lease.limit_bytes,
                    lease.size_bytes,
                    lease.inode_limit,
                    lease.page_size,
                    lease.volume_dir,
                    lease.source,
                    lease.created_at,
                    lease.updated_at,
                ),
            )
            for item in lease.paths:
                db.execute(
                    "INSERT INTO lease_paths(token, position, path, subdir, "
                    "disk_device, disk_inode, uid, gid, mode, dir_bytes, "
                    "bind_mount_id) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                    (
                        lease.token,
                        item.position,
                        item.path,
                        item.subdir,
                        item.disk_device,
                        item.disk_inode,
                        item.uid,
                        item.gid,
                        item.mode,
                        item.dir_bytes,
                    ),
                )

    _UPDATABLE = frozenset(
        {"state", "last_error", "lost_reason", "tmpfs_mount_id", "tmpfs_device"}
    )

    def update(self, token: str, **values: object) -> None:
        if not values or set(values) - self._UPDATABLE:
            raise HelperError("internal error: invalid ledger update")
        if isinstance(values.get("last_error"), str):
            values["last_error"] = str(values["last_error"])[-2000:]
        assignments = ", ".join(f"{key} = ?" for key in values)
        with self.transaction() as db:
            cursor = db.execute(
                f"UPDATE leases SET {assignments}, updated_at = ? WHERE token = ?",
                (*values.values(), time.time(), token),
            )
            if cursor.rowcount != 1:
                raise HelperError("internal error: lease row vanished")

    def set_bind_id(self, token: str, position: int, mount_id: int) -> None:
        with self.transaction() as db:
            db.execute(
                "UPDATE lease_paths SET bind_mount_id = ? WHERE token = ? AND position = ?",
                (mount_id, token, position),
            )
            db.execute(
                "UPDATE leases SET updated_at = ? WHERE token = ?", (time.time(), token)
            )


# ---------------------------------------------------------------------------
# Per-command view of other processes.
# ---------------------------------------------------------------------------


class ProcessView:
    """Process facts read at most once per command.

    All processes of one mount namespace share one mount table, so the table
    of each foreign namespace is read from one of its processes.  The cached
    tables are dropped after every unmount the helper makes.
    """

    def __init__(self, own_namespace: str, runtime_process_name: str) -> None:
        self.own_namespace = own_namespace
        self.runtime_process_name = runtime_process_name
        self._processes: list[tuple[int, str, str | None]] | None = None
        self._tables: list[tuple[int, MountTable]] | None = None
        # One budget of pauses for the whole command: a command reads the
        # processes again for every lease, and a process that stays
        # unreadable must not make it wait once per lease.
        self._pauses_left = PROCESS_SCAN_RETRIES

    def processes(self) -> list[tuple[int, str, str | None]]:
        if self._processes is None:
            # A process that enters this environment from outside (a
            # cluster's exec or probe) is listed before it has joined the
            # user namespace; for that moment even root is refused its mount
            # namespace.  The whole scan is repeated a few times.  A process
            # that stays unreadable still stops the command: the holder scan
            # would be incomplete.
            found, refused = self._scan_processes()
            while refused is not None and self._pauses_left > 0:
                self._pauses_left -= 1
                SYSTEM.pause(PROCESS_SCAN_PAUSE_SECONDS)
                found, refused = self._scan_processes()
            if refused is not None:
                pid, what, exc = refused
                raise HelperError(f"cannot read {what} of pid {pid}: {exc}") from exc
            self._processes = found
        return self._processes

    def _scan_processes(
        self,
    ) -> tuple[list[tuple[int, str, str | None]], tuple[int, str, OSError] | None]:
        """One reading of every process: (pid, mount namespace, name), and
        the first process whose mount namespace or name was refused, if any,
        as (pid, what was refused, error)."""

        found: list[tuple[int, str, str | None]] = []
        refused: tuple[int, str, OSError] | None = None
        try:
            pids = SYSTEM.pids()
        except OSError as exc:
            raise HelperError(f"cannot list processes: {exc}") from exc
        for pid in pids:
            try:
                namespace = SYSTEM.mount_namespace(pid)
            except OSError as exc:
                if exc.errno in {errno.ENOENT, errno.ESRCH}:
                    continue
                if exc.errno in {errno.EACCES, errno.EPERM}:
                    if refused is None:
                        refused = (pid, "mount namespace", exc)
                    continue
                raise HelperError(
                    f"cannot read mount namespace of pid {pid}: {exc}"
                ) from exc
            try:
                name = SYSTEM.process_name(pid)
            except OSError as exc:
                if exc.errno in {errno.EACCES, errno.EPERM}:
                    if refused is None:
                        refused = (pid, "name", exc)
                    continue
                raise HelperError(f"cannot read name of pid {pid}: {exc}") from exc
            found.append((pid, namespace, name))
        return found, refused

    def require_runtime(self) -> None:
        if not any(item[2] == self.runtime_process_name for item in self.processes()):
            raise HelperError(
                "container runtime is not visible to the helper; holder scan "
                "would be incomplete"
            )

    def foreign_tables(self) -> list[tuple[int, MountTable]]:
        self.require_runtime()
        if self._tables is None:
            by_namespace: dict[str, list[int]] = {}
            for pid, namespace, _name in self.processes():
                if namespace != self.own_namespace:
                    by_namespace.setdefault(namespace, []).append(pid)
            tables: list[tuple[int, MountTable]] = []
            for pids in by_namespace.values():
                for pid in pids:
                    try:
                        raw = SYSTEM.mountinfo(pid)
                    except OSError as exc:
                        if exc.errno in {errno.ENOENT, errno.ESRCH}:
                            continue
                        raise HelperError(
                            f"cannot read mount table of pid {pid}: {exc}"
                        ) from exc
                    tables.append((pid, MountTable(parse_mountinfo(raw))))
                    break
            self._tables = tables
        return self._tables

    def namespace_table(self, namespace: str) -> tuple[int, MountTable] | None:
        """Read the current mount table of one namespace, or None if no
        visible process of it is left."""

        for pid, process_namespace, _name in self.processes():
            if process_namespace != namespace:
                continue
            try:
                raw = SYSTEM.mountinfo(pid)
            except OSError as exc:
                if exc.errno in {errno.ENOENT, errno.ESRCH}:
                    continue
                raise HelperError(f"cannot read mount table of pid {pid}: {exc}") from exc
            return pid, MountTable(parse_mountinfo(raw))
        return None

    def runtime_namespaces(self) -> set[str]:
        self.require_runtime()
        return {
            namespace
            for _pid, namespace, name in self.processes()
            if name == self.runtime_process_name
        }

    def holder(
        self, source: str, peers: frozenset[tuple[str, str]] = frozenset()
    ) -> int | None:
        """A pid of another namespace that holds a mount with ``source``.

        ``peers`` lists (root, mount point) pairs to ignore: the propagated
        copies of the helper's own binds, which the helper's unmount removes.
        """

        for pid, table in self.foreign_tables():
            for mount in table.with_source(source):
                if (mount.root, mount.mount_point) not in peers:
                    return pid
        return None

    def invalidate(self) -> None:
        self._tables = None

    def refresh(self) -> None:
        """Forget the process list as well, so that a container started
        since the first read is seen."""

        self._processes = None
        self._tables = None


# ---------------------------------------------------------------------------
# Lease assessment against the mount table.
# ---------------------------------------------------------------------------

PRESENT = "present"
ABSENT = "absent"
MISMATCH = "mismatch"


@dataclass
class Assessment:
    tmpfs: str
    tmpfs_mount: Mount | None
    binds: list[str]
    bind_mounts: list[Mount | None]
    problems: list[str]
    absent_points: list[str]

    @property
    def all_present(self) -> bool:
        return (
            not self.problems
            and self.tmpfs == PRESENT
            and all(state == PRESENT for state in self.binds)
        )


def assess(lease: Lease, table: MountTable) -> Assessment:
    problems: list[str] = []
    expected = {lease.volume_dir, *(item.path for item in lease.paths)}
    for mount in table.with_source(lease.source):
        if mount.mount_point not in expected:
            problems.append(
                f"mount identity mismatch for lease {lease.short_id} at "
                f"{mount.mount_point}: not an expected mount point"
            )

    def classify(
        point: str, root: str, mount_id: int | None, device: str | None, what: str
    ) -> tuple[str, Mount | None]:
        candidates = [m for m in table.at(point) if m.source == lease.source]
        if not candidates:
            return ABSENT, None
        if len(candidates) > 1:
            problems.append(
                f"mount identity mismatch for lease {lease.short_id} at {point}"
            )
            return MISMATCH, None
        mount = candidates[0]
        if (
            mount.fstype != "tmpfs"
            or mount.root != root
            or (mount_id is not None and mount.mount_id != mount_id)
            or (device is not None and mount.device != device)
        ):
            problems.append(
                f"mount identity mismatch for lease {lease.short_id} at {point}"
            )
            return MISMATCH, mount
        if table.is_covered(mount):
            problems.append(f"a foreign mount covers {what} {point}")
            return MISMATCH, mount
        if table.inside(point):
            problems.append(f"a mount exists inside {what} {point}")
            return MISMATCH, mount
        return PRESENT, mount

    tmpfs_state, tmpfs_mount = classify(
        lease.volume_dir, "/", lease.tmpfs_mount_id, lease.tmpfs_device, "volume directory"
    )
    device = lease.tmpfs_device or (tmpfs_mount.device if tmpfs_mount else None)
    binds: list[str] = []
    bind_mounts: list[Mount | None] = []
    absent_points = [lease.volume_dir] if tmpfs_state == ABSENT else []
    for item in lease.paths:
        state, bind_mount = classify(
            item.path, "/" + item.subdir, item.bind_mount_id, device, "leased path"
        )
        binds.append(state)
        bind_mounts.append(bind_mount)
        if state == ABSENT:
            absent_points.append(item.path)
    return Assessment(tmpfs_state, tmpfs_mount, binds, bind_mounts, problems, absent_points)


def _mounts_present_label(assessment: Assessment) -> object:
    if assessment.all_present:
        return True
    if (
        not assessment.problems
        and assessment.tmpfs == ABSENT
        and all(state == ABSENT for state in assessment.binds)
    ):
        return False
    return "mismatch"


# ---------------------------------------------------------------------------
# Session: descriptors, ledger and volume binding.
# ---------------------------------------------------------------------------


def _open_private_directory(path: str, label: str) -> int:
    try:
        descriptor = _open_absolute(path)
    except HelperError as exc:
        raise HelperError(
            f"{label} must already exist as a private directory owned by uid "
            f"{TRUSTED_UID}: {path} ({exc})"
        ) from exc
    info = os.fstat(descriptor)
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != TRUSTED_UID
        or info.st_mode & 0o077
    ):
        os.close(descriptor)
        raise HelperError(f"{label} must be private and owned by uid {TRUSTED_UID}: {path}")
    return descriptor


def _read_marker(volume_fd: int) -> str | None:
    try:
        descriptor = os.open(
            VOLUME_MARKER, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC, dir_fd=volume_fd
        )
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise HelperError(f"cannot read the volume_root marker: {exc}") from exc
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != TRUSTED_UID
            or info.st_mode & 0o022
        ):
            raise HelperError("volume_root marker must be a root-owned regular file")
        content = os.read(descriptor, 4096)
    finally:
        os.close(descriptor)
    try:
        value = content.decode("ascii").strip()
    except UnicodeError as exc:
        raise HelperError("volume_root marker is malformed") from exc
    if _LEASE_ID_RE.fullmatch(value) is None:
        raise HelperError("volume_root marker is malformed")
    return value


def _write_marker(volume_fd: int, ledger_id: str) -> None:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        descriptor = os.open(VOLUME_MARKER, flags, 0o600, dir_fd=volume_fd)
    except OSError as exc:
        raise HelperError(f"cannot write the volume_root marker: {exc}") from exc
    try:
        os.write(descriptor, (ledger_id + "\n").encode("ascii"))
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class Session:
    """Descriptors and the locked ledger for one command."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.allowed_fd = -1
        self.volume_fd = -1
        self.ledger_dir_fd = -1
        self.ledger: Ledger | None = None

    def __enter__(self) -> "Session":
        try:
            self.allowed_fd = _open_absolute(self.config.allowed_root)
            if not stat.S_ISDIR(os.fstat(self.allowed_fd).st_mode):
                raise HelperError(
                    "allowed_root must be a canonical directory without symlinks: "
                    f"{self.config.allowed_root}"
                )
            self.volume_fd = _open_private_directory(self.config.volume_root, "volume_root")
            self.ledger_dir_fd = _open_private_directory(
                self.config.ledger_dir, "ledger directory"
            )
            self.ledger = Ledger(self.ledger_dir_fd, self.config.ledger_name).__enter__()
            self._bind_volume()
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        if self.ledger is not None:
            self.ledger.__exit__(exc_type, exc, traceback)
            self.ledger = None
        for name in ("allowed_fd", "volume_fd", "ledger_dir_fd"):
            descriptor = getattr(self, name)
            if descriptor >= 0:
                os.close(descriptor)
                setattr(self, name, -1)

    def _bind_volume(self) -> None:
        assert self.ledger is not None
        metadata = self.ledger.metadata()
        volume = os.fstat(self.volume_fd)
        marker = _read_marker(self.volume_fd)
        if "ledger_id" not in metadata:
            if marker is not None:
                raise HelperError("volume_root belongs to another ledger")
            ledger_id = secrets.token_hex(16)
            self.ledger.set_metadata(
                {
                    "allowed_root": self.config.allowed_root,
                    "volume_root": self.config.volume_root,
                    "volume_root_device": str(volume.st_dev),
                    "volume_root_inode": str(volume.st_ino),
                    "ledger_id": ledger_id,
                }
            )
        else:
            ledger_id = metadata["ledger_id"]
            if metadata.get("allowed_root") != self.config.allowed_root:
                raise HelperError("ledger was created for a different allowed_root")
            if metadata.get("volume_root") != self.config.volume_root:
                raise HelperError("ledger was created for a different volume_root")
            if (
                metadata.get("volume_root_device") != str(volume.st_dev)
                or metadata.get("volume_root_inode") != str(volume.st_ino)
            ):
                raise HelperError(
                    "volume_root is not the directory this ledger was created for"
                )
            if marker is not None and marker != ledger_id:
                raise HelperError("volume_root belongs to another ledger")
        if marker is None:
            _write_marker(self.volume_fd, ledger_id)


@dataclass(frozen=True)
class Facts:
    hostname: str
    boot_id: str
    page_size: int
    namespace: str


# ---------------------------------------------------------------------------
# Commands.
# ---------------------------------------------------------------------------


class Helper:
    def __init__(self, config: Config, session: Session, facts: Facts) -> None:
        self.config = config
        self.session = session
        assert session.ledger is not None
        self.ledger = session.ledger
        self.facts = facts
        self.view = ProcessView(facts.namespace, config.runtime_process_name)

    # -- small helpers ------------------------------------------------------

    def _reload(self, token: str) -> Lease:
        lease = self.ledger.lease(token)
        if lease is None:
            raise HelperError("internal error: lease row vanished")
        return lease

    def _open_lease_path(self, path: str) -> int:
        root = self.config.allowed_root
        if not _strictly_inside(path, root):
            raise HelperError(f"lease path must be a strict descendant of allowed_root: {path}")
        return _open_below(self.session.allowed_fd, root, path[len(root.rstrip("/")) + 1 :])

    def _owner_alive(self, lease: Lease) -> bool:
        if (
            lease.owner_host != self.facts.hostname
            or lease.owner_boot_id != self.facts.boot_id
        ):
            return False
        identity = SYSTEM.process_identity(lease.owner_pid)
        return identity is not None and identity[0] == lease.owner_start_token

    def _volume_dir_exists(self, lease: Lease) -> bool:
        try:
            os.stat(lease.lease_id, dir_fd=self.session.volume_fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        return True

    def _remove_empty_volume_dir(self, lease: Lease, table: MountTable) -> None:
        if table.at(lease.volume_dir) or not self._volume_dir_exists(lease):
            return
        try:
            os.rmdir(lease.lease_id, dir_fd=self.session.volume_fd)
        except OSError as exc:
            self.ledger.update(
                lease.token,
                last_error=f"volume directory kept: {lease.volume_dir}: {exc.strerror}",
            )

    @staticmethod
    def _observed_charge(table: MountTable, counted: set[str]) -> int:
        total = 0
        seen: set[str] = set(counted)
        for mount in table.mounts:
            if mount.fstype != "tmpfs" or not mount.source.startswith(SOURCE_PREFIX):
                continue
            if mount.source in seen:
                continue
            seen.add(mount.source)
            size = mount.super_option("size")
            if size is None or not size.endswith("k") or not size[:-1].isdecimal():
                raise HelperError(f"cannot read the size of tmpfs {mount.mount_point}")
            inodes = mount.super_option("nr_inodes")
            total += int(size[:-1]) * 1024
            if inodes is not None and inodes.isdecimal():
                total += int(inodes) * INODE_COST_BYTES
        return total

    def _committed(self, table: MountTable) -> int:
        # The union by source: every non-terminal row of this ledger, from
        # its row (whether or not it is still mounted here), plus every
        # crucible tmpfs visible here that no such row accounts for (another
        # ledger's, or one whose row was lost).
        live = [
            lease for lease in self.ledger.leases() if lease.state in NON_TERMINAL_STATES
        ]
        counted = {lease.source for lease in live}
        return sum(lease.charge for lease in live) + self._observed_charge(table, counted)

    def _check_volume_root_mount(self, table: MountTable) -> None:
        mount = table.containing(self.config.volume_root)
        if mount is None:
            raise HelperError("cannot identify the mount that contains volume_root")
        if mount.source.startswith(SOURCE_PREFIX):
            raise HelperError("volume_root must not lie on a mount made by this helper")
        if any(item.startswith("shared:") for item in mount.propagation):
            raise HelperError(
                "volume_root lies on a shared mount; mounts made there would propagate"
            )

    # -- namespace check ------------------------------------------------------

    def _recorded_namespace_holds(self, lease: Lease) -> bool:
        # Mount namespace ids are recycled inode numbers, so a process with
        # the recorded number proves nothing by itself.  A namespace of an
        # earlier boot cannot exist; within this boot the recorded namespace
        # counts as alive only while a namespace with that number still holds
        # a mount with the lease's source, which carries its 128-bit id.
        if lease.owner_boot_id != self.facts.boot_id:
            return False
        found = self.view.namespace_table(lease.mount_namespace)
        return found is not None and bool(found[1].with_source(lease.source))

    def namespace_check(self, leases: Sequence[Lease]) -> None:
        for lease in leases:
            if lease.state not in NON_TERMINAL_STATES:
                continue
            if lease.mount_namespace == self.facts.namespace:
                continue
            if self._recorded_namespace_holds(lease):
                raise HelperError(
                    f"lease {lease.short_id} belongs to mount namespace "
                    f"{lease.mount_namespace}, which still exists; run the helper "
                    "in that namespace"
                )
            table = _read_own_table()
            if table.with_source(lease.source):
                raise HelperError(
                    f"mount identity mismatch for lease {lease.short_id}: its source "
                    "is mounted in this namespace, but it was recorded in another"
                )
            gone = "mount namespace gone: host or container restart"
            keep_retired = lease.state in {LEASE_PREPARING, LEASE_RETIRING} and not (
                lease.lost_reason
            )
            holder = self.view.holder(lease.source)
            if holder is not None:
                self.ledger.update(
                    lease.token,
                    state=LEASE_RETIRING,
                    lost_reason=None if keep_retired else (lease.lost_reason or gone),
                    last_error=(
                        f"tmpfs of lease {lease.short_id} is still mounted in another "
                        f"mount namespace (pid {holder}): stop and remove the "
                        "containers that use it"
                    ),
                )
                continue
            if keep_retired:
                self.ledger.update(
                    lease.token, state=LEASE_RETIRED, last_error="mount namespace gone"
                )
            else:
                self.ledger.update(
                    lease.token, state=LEASE_LOST, lost_reason=lease.lost_reason or gone
                )
            self._remove_empty_volume_dir(self._reload(lease.token), table)

    # -- loss handling ----------------------------------------------------------

    def _handle_loss(self, lease: Lease, assessment: Assessment, table: MountTable) -> Lease:
        reason = f"mount missing: {assessment.absent_points[0]}"
        remaining = bool(table.with_source(lease.source))
        if not remaining:
            remaining = self.view.holder(lease.source) is not None
        if remaining:
            self.ledger.update(
                lease.token, state=LEASE_RETIRING, lost_reason=reason, last_error=reason
            )
        else:
            self.ledger.update(lease.token, state=LEASE_LOST, lost_reason=reason)
            self._remove_empty_volume_dir(self._reload(lease.token), table)
        return self._reload(lease.token)

    # -- unmount and cleanup ----------------------------------------------------

    def _unmount(
        self, lease: Lease, parent_fd: int, name: str, point: str, expected: Mount
    ) -> None:
        before = _read_own_table()
        current = [m for m in before.at(point) if m.source == lease.source]
        if (
            len(current) != 1
            or current[0] != expected
            or before.is_covered(current[0])
            or before.inside(point)
        ):
            raise HelperError(
                f"mount identity mismatch for lease {lease.short_id} at {point}"
            )
        parent_identity = os.fstat(parent_fd)
        try:
            path_identity = SYSTEM.stat_identity(os.path.dirname(point))
        except OSError as exc:
            raise HelperError(f"cannot inspect parent of {point}: {exc}") from exc
        if path_identity != (parent_identity.st_dev, parent_identity.st_ino):
            raise HelperError(f"leased path changed during cleanup: {point}")
        try:
            SYSTEM.unmount_at(parent_fd, name)
        except OSError as exc:
            if exc.errno == errno.EBUSY:
                raise Deferred(
                    "leased path is busy: a process has its working directory or an "
                    f"open file there: {point}"
                ) from exc
            raise HelperError(f"unmount failed for {point}: {exc.strerror}") from exc
        finally:
            self.view.invalidate()
        after = _read_own_table()
        if before.ids() - after.ids() != {expected.mount_id}:
            raise HelperError(f"unmount removed an unexpected mount at {point}")

    def _verify_gone(self, lease: Lease) -> None:
        table = _read_own_table()
        remaining = table.with_source(lease.source)
        if remaining:
            raise HelperError(
                f"mount identity mismatch for lease {lease.short_id} at "
                f"{remaining[0].mount_point}: a mount with its source remains"
            )
        if self._volume_dir_exists(lease):
            raise HelperError(f"volume directory still exists: {lease.volume_dir}")
        holder = self.view.holder(lease.source)
        if holder is not None:
            raise Deferred(
                f"tmpfs of lease {lease.short_id} is still mounted in another mount "
                f"namespace (pid {holder}): stop and remove the containers that use it"
            )

    def _finalize(self, lease: Lease) -> str:
        # Evidence first, then the terminal commit, then the same evidence
        # again; a failure after the commit returns the row to RETIRING so the
        # budget counts it again.  The process list is read afresh, once per
        # lease, so that a container started since the command's first read
        # (and holding a copy of the tmpfs) is seen.
        self.view.refresh()
        self._verify_gone(lease)
        final = LEASE_LOST if lease.lost_reason else LEASE_RETIRED
        self.ledger.update(lease.token, state=final)
        try:
            confirmed = self._reload(lease.token)
            if confirmed.state != final:
                raise HelperError("durable RETIRED state verification failed")
            self._verify_gone(confirmed)
        except HelperError as exc:
            self.ledger.update(lease.token, state=LEASE_RETIRING, last_error=str(exc))
            raise
        return final

    def cleanup(self, lease: Lease) -> str:
        if lease.state != LEASE_RETIRING:
            raise HelperError("internal error: cleanup requires a RETIRING lease")
        table = _read_own_table()
        assessment = assess(lease, table)
        if assessment.problems:
            raise HelperError("; ".join(assessment.problems))
        # Only a bind that this cleanup unmounts is checked afterwards for the
        # reserved directory.  A bind absent at the start was either never
        # made or removed by an earlier unmount of the helper, whose
        # disappearance was proven by mount id; what the caller has put at
        # that path since then proves nothing about this cleanup.
        unmounted_here = [state == PRESENT for state in assessment.binds]
        for index in reversed(range(len(lease.paths))):
            item = lease.paths[index]
            mount = assessment.bind_mounts[index]
            if assessment.binds[index] != PRESENT or mount is None:
                continue
            parent_fd = self._open_parent_of_lease_path(item.path)
            try:
                self._unmount(
                    lease, parent_fd, os.path.basename(item.path), item.path, mount
                )
            finally:
                os.close(parent_fd)
        table = _read_own_table()
        assessment = assess(lease, table)
        if assessment.problems or any(state != ABSENT for state in assessment.binds):
            raise HelperError(
                "; ".join(assessment.problems)
                or f"mount identity mismatch for lease {lease.short_id}"
            )
        for index, item in enumerate(lease.paths):
            if not unmounted_here[index]:
                continue
            try:
                identity = SYSTEM.stat_identity(item.path)
            except FileNotFoundError:
                # The caller removed the directory after the binds were gone.
                continue
            except OSError as exc:
                raise HelperError(f"cannot inspect leased path {item.path}: {exc}") from exc
            if identity != (item.disk_device, item.disk_inode):
                raise HelperError(
                    f"leased path no longer leads to the reserved directory: {item.path}"
                )
        if assessment.tmpfs == PRESENT and assessment.tmpfs_mount is not None:
            self._unmount(
                lease,
                self.session.volume_fd,
                lease.lease_id,
                lease.volume_dir,
                assessment.tmpfs_mount,
            )
        if self._volume_dir_exists(lease):
            info = os.stat(
                lease.lease_id, dir_fd=self.session.volume_fd, follow_symlinks=False
            )
            if not stat.S_ISDIR(info.st_mode):
                raise HelperError(f"volume directory is not a directory: {lease.volume_dir}")
            try:
                os.rmdir(lease.lease_id, dir_fd=self.session.volume_fd)
            except OSError as exc:
                if exc.errno in {errno.ENOTEMPTY, errno.EEXIST}:
                    raise HelperError(
                        f"volume directory is not empty after unmount: {lease.volume_dir}"
                    ) from exc
                raise HelperError(
                    f"cannot remove volume directory {lease.volume_dir}: {exc.strerror}"
                ) from exc
        return self._finalize(lease)

    def _open_parent_of_lease_path(self, path: str) -> int:
        parent = os.path.dirname(path)
        if parent == self.config.allowed_root:
            return os.dup(self.session.allowed_fd)
        return self._open_lease_path(parent)

    def _retire_and_clean(self, lease: Lease, note: str) -> str:
        if lease.state != LEASE_RETIRING:
            self.ledger.update(lease.token, state=LEASE_RETIRING, last_error=note)
            lease = self._reload(lease.token)
        try:
            return self.cleanup(lease)
        except HelperError as exc:
            self.ledger.update(lease.token, last_error=str(exc))
            raise

    # -- reserve ------------------------------------------------------------------

    def _validate_paths(
        self, requested: Sequence[str], table: MountTable
    ) -> list[LeasePath]:
        if not requested:
            raise HelperError("at least one --path is required")
        if len(requested) > self.config.max_paths:
            raise HelperError(f"too many paths (max {self.config.max_paths})")
        root = self.config.allowed_root
        paths: list[str] = []
        for path in requested:
            if not isinstance(path, str) or not path.startswith("/"):
                raise HelperError(f"path must be absolute: {path}")
            if any(ord(character) < 32 or ord(character) == 127 for character in path):
                raise HelperError("path contains control characters")
            try:
                resolved = os.path.realpath(path, strict=True)
            except OSError as exc:
                raise HelperError(f"path does not resolve: {path}: {exc}") from exc
            if resolved != path or os.path.normpath(path) != path or path.startswith("//"):
                raise HelperError(f"path must already be canonical: {path}")
            paths.append(path)
        for index, path in enumerate(paths):
            for other in paths[index + 1 :]:
                if _overlaps(path, other):
                    raise HelperError(f"duplicate or nested lease paths: {other}")
        live = [lease for lease in self.ledger.leases() if lease.state in NON_TERMINAL_STATES]
        root_device = SYSTEM.stat_identity(root)[0]
        records: list[LeasePath] = []
        for position, path in enumerate(paths):
            if not _strictly_inside(path, root):
                raise HelperError(
                    f"lease path must be a strict descendant of allowed_root: {path}"
                )
            descriptor = self._open_lease_path(path)
            try:
                info = os.fstat(descriptor)
                if not stat.S_ISDIR(info.st_mode):
                    raise HelperError(f"path is not a directory: {path}")
                if os.listdir(descriptor):
                    raise HelperError(
                        f"lease path is not empty: {path}; this helper bounds only "
                        "directories reserved before they are populated"
                    )
            finally:
                os.close(descriptor)
            for lease in live:
                for item in lease.paths:
                    if _overlaps(path, item.path):
                        raise HelperError(f"lease path overlaps lease {lease.short_id}: {path}")
            for mount in table.mounts:
                if mount.mount_point == path:
                    raise HelperError(f"lease path is a mount point: {path}")
                if _strictly_inside(mount.mount_point, root) and _is_within(
                    path, mount.mount_point
                ):
                    raise HelperError(f"lease path lies inside another mount: {path}")
                if _strictly_inside(mount.mount_point, path):
                    raise HelperError(f"a mount exists inside lease path: {path}")
            current = root
            for name in path[len(root.rstrip("/")) + 1 :].split("/"):
                current = current.rstrip("/") + "/" + name
                if SYSTEM.stat_identity(current)[0] != root_device:
                    if current == path:
                        raise HelperError(f"lease path is a mount point: {path}")
                    raise HelperError(f"lease path lies inside another mount: {path}")
            records.append(
                LeasePath(
                    position=position,
                    path=path,
                    subdir=f"p{position}",
                    disk_device=info.st_dev,
                    disk_inode=info.st_ino,
                    uid=info.st_uid,
                    gid=info.st_gid,
                    mode=stat.S_IMODE(info.st_mode),
                    dir_bytes=info.st_blocks * 512,
                    bind_mount_id=None,
                )
            )
        return records

    def reserve(
        self,
        *,
        owner_host: str,
        owner_pid: int,
        owner_start_token: str,
        limit_bytes: int,
        requested_paths: Sequence[str],
    ) -> str:
        if owner_host != self.facts.hostname:
            raise HelperError("owner-host must exactly match the local hostname")
        if not owner_start_token.isdecimal():
            raise HelperError("owner-start-token must be a decimal process token")
        identity = SYSTEM.process_identity(owner_pid)
        if identity is None or identity[0] != owner_start_token:
            raise HelperError("owner PID/start token is not currently alive")
        table = _read_own_table()
        records = self._validate_paths(requested_paths, table)
        page = self.facts.page_size
        dir_bytes = sum(item.dir_bytes for item in records)
        # The tmpfs never charges the covered directories' own blocks, which
        # the caller counted in its baseline; subtracting them keeps the
        # kernel bound on file data equal to the caller's limit.
        size_bytes = ((limit_bytes - dir_bytes) // page) * page
        if size_bytes < page:
            raise HelperError(
                f"limit-bytes leaves less than one page ({page} bytes) after the "
                f"covered directories' own {dir_bytes} bytes"
            )
        charge = size_bytes + self.config.inode_limit * INODE_COST_BYTES
        if charge > self.config.max_lease_bytes:
            raise HelperError(
                f"lease charge {charge} exceeds max_lease_bytes "
                f"({self.config.max_lease_bytes})"
            )
        committed = self._committed(table)
        if committed + charge > self.config.max_total_bytes:
            raise HelperError(
                "reservation would exceed max_total_bytes: committed "
                f"{committed} + requested {charge} > {self.config.max_total_bytes}"
            )
        self.view.require_runtime()
        self._check_volume_root_mount(table)

        while True:
            token = secrets.token_urlsafe(32)
            if _LEASE_TOKEN_RE.fullmatch(token) is not None:
                break
        lease_id = secrets.token_hex(16)
        source = SOURCE_PREFIX + lease_id
        volume_dir = self.config.volume_root.rstrip("/") + "/" + lease_id
        if self._volume_dir_exists_name(lease_id) or table.with_source(source):
            raise HelperError(f"volume directory already exists: {volume_dir}")
        now = time.time()
        lease = Lease(
            token=token,
            lease_id=lease_id,
            state=LEASE_PREPARING,
            owner_host=owner_host,
            owner_pid=owner_pid,
            owner_start_token=owner_start_token,
            owner_boot_id=self.facts.boot_id,
            mount_namespace=self.facts.namespace,
            limit_bytes=limit_bytes,
            size_bytes=size_bytes,
            inode_limit=self.config.inode_limit,
            page_size=page,
            volume_dir=volume_dir,
            source=source,
            tmpfs_mount_id=None,
            tmpfs_device=None,
            created_at=now,
            updated_at=now,
            last_error=None,
            lost_reason=None,
            paths=tuple(records),
        )
        self.ledger.insert_preparing(lease)
        try:
            self._provision(lease)
        except Exception as exc:
            message = str(exc) if isinstance(exc, HelperError) else (
                f"{type(exc).__name__}: {exc}"
            )
            try:
                self.ledger.update(token, state=LEASE_RETIRING, last_error=message)
                self.cleanup(self._reload(token))
            except Exception as cleanup_exc:
                raise HelperError(
                    f"{message}; cleanup incomplete, reconcile will finish it: "
                    f"{cleanup_exc}"
                ) from exc
            raise HelperError(message) from exc
        return token

    def _volume_dir_exists_name(self, lease_id: str) -> bool:
        try:
            os.stat(lease_id, dir_fd=self.session.volume_fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        return True

    def _provision(self, lease: Lease) -> None:
        volume_fd = self.session.volume_fd
        volume_info = os.fstat(volume_fd)
        # R4: the private mount point inside volume_root.
        try:
            os.mkdir(lease.lease_id, 0o700, dir_fd=volume_fd)
        except FileExistsError as exc:
            raise HelperError(f"volume directory already exists: {lease.volume_dir}") from exc
        target_fd = os.open(lease.lease_id, _DIRECTORY_FLAGS, dir_fd=volume_fd)
        try:
            info = os.fstat(target_fd)
            if (
                not stat.S_ISDIR(info.st_mode)
                or info.st_uid != TRUSTED_UID
                or info.st_dev != volume_info.st_dev
                or os.listdir(target_fd)
            ):
                raise HelperError(
                    f"volume directory is not a fresh private directory: {lease.volume_dir}"
                )
            # R5
            try:
                SYSTEM.mount_tmpfs(target_fd, lease.source, lease.size_bytes, lease.inode_limit)
            except OSError as exc:
                raise HelperError(
                    f"mount failed for {lease.volume_dir}: {exc.strerror}"
                ) from exc
        finally:
            os.close(target_fd)
        # R6
        table = _read_own_table()
        assessment = assess(lease, table)
        mount = assessment.tmpfs_mount
        if assessment.tmpfs != PRESENT or mount is None:
            raise HelperError(
                f"tmpfs read-back mismatch: mount expected present found {assessment.tmpfs}"
            )
        self._check_tmpfs_readback(lease, mount)
        root_fd = os.open(lease.lease_id, _DIRECTORY_FLAGS, dir_fd=volume_fd)
        try:
            self._check_statvfs(lease, root_fd, "tmpfs read-back mismatch")
            if SYSTEM.stat_identity(root_fd)[0] != _parse_device(mount.device):
                raise HelperError(
                    "tmpfs read-back mismatch: device expected "
                    f"{mount.device} found another"
                )
            root_info = os.fstat(root_fd)
            if root_info.st_uid != TRUSTED_UID or stat.S_IMODE(root_info.st_mode) != 0o700:
                raise HelperError(
                    "tmpfs read-back mismatch: root directory expected private"
                )
            self.ledger.update(
                lease.token, tmpfs_mount_id=mount.mount_id, tmpfs_device=mount.device
            )
            lease = self._reload(lease.token)
            # R7: one covering directory per leased path.
            for item in lease.paths:
                os.mkdir(item.subdir, 0o700, dir_fd=root_fd)
                try:
                    SYSTEM.chown(root_fd, item.subdir, item.uid, item.gid)
                except OSError as exc:
                    raise HelperError(
                        f"cannot set owner of covering directory for {item.path}: "
                        f"{exc.strerror}"
                    ) from exc
                sub_fd = os.open(item.subdir, _DIRECTORY_FLAGS, dir_fd=root_fd)
                try:
                    os.fchmod(sub_fd, item.mode)
                finally:
                    os.close(sub_fd)
                check = os.stat(item.subdir, dir_fd=root_fd, follow_symlinks=False)
                if (
                    not stat.S_ISDIR(check.st_mode)
                    or check.st_uid != item.uid
                    or check.st_gid != item.gid
                    or stat.S_IMODE(check.st_mode) != item.mode
                ):
                    raise HelperError(
                        f"cannot set owner of covering directory for {item.path}: "
                        "read-back differs"
                    )
            # R8: bind every leased path to its covering directory.
            for item in lease.paths:
                self._bind(lease, item, root_fd)
                lease = self._reload(lease.token)
        finally:
            os.close(root_fd)
        # R9: the whole lease once more.
        table = _read_own_table()
        assessment = assess(lease, table)
        if not assessment.all_present:
            raise HelperError(
                "; ".join(assessment.problems)
                or f"mount identity mismatch for lease {lease.short_id}"
            )
        for item in lease.paths:
            self._check_statvfs(lease, item.path, f"bind mount read-back mismatch for {item.path}")
        self._check_runtime_sees(lease)
        # R10
        self.ledger.update(lease.token, state=LEASE_ACTIVE)
        confirmed = self._reload(lease.token)
        if (
            confirmed.state != LEASE_ACTIVE
            or confirmed.tmpfs_mount_id is None
            or any(item.bind_mount_id is None for item in confirmed.paths)
        ):
            raise HelperError("durable ACTIVE state verification failed")

    def _check_runtime_sees(self, lease: Lease) -> None:
        # The container runtime resolves a bind source such as "-v <path>:/w"
        # in its own mount namespace.  If that namespace does not receive the
        # binds, a container would get the plain on-disk directory, so the
        # lease is not reported bounded.
        for namespace in sorted(self.view.runtime_namespaces()):
            if namespace == self.facts.namespace:
                continue
            found = self.view.namespace_table(namespace)
            if found is None:
                continue
            table = found[1]
            for item in lease.paths:
                if not any(
                    mount.source == lease.source
                    and mount.root == "/" + item.subdir
                    and mount.mount_point == item.path
                    for mount in table.at(item.path)
                ):
                    raise HelperError(
                        "container runtime does not see the leased mounts "
                        f"(mount propagation): {item.path}"
                    )

    def _peer_points(self, lease: Lease) -> frozenset[tuple[str, str]]:
        return frozenset(("/" + item.subdir, item.path) for item in lease.paths)

    def _check_tmpfs_readback(self, lease: Lease, mount: Mount) -> None:
        def mismatch(name: str, expected: object, found: object) -> HelperError:
            return HelperError(
                f"tmpfs read-back mismatch: {name} expected {expected} found {found}"
            )

        if mount.fstype != "tmpfs":
            raise mismatch("type", "tmpfs", mount.fstype)
        for option in ("rw", "nosuid", "nodev"):
            if option not in mount.options:
                raise mismatch("options", option, ",".join(sorted(mount.options)))
        if "noexec" in mount.options:
            raise mismatch("options", "exec allowed", "noexec")
        propagation = [
            item for item in mount.propagation
            if item.startswith("shared:") or item.startswith("master:")
        ]
        if propagation:
            raise mismatch("propagation", "private", " ".join(propagation))
        size = mount.super_option("size")
        if size != f"{lease.size_bytes // 1024}k":
            raise mismatch("size", f"{lease.size_bytes // 1024}k", size)
        inodes = mount.super_option("nr_inodes")
        if inodes is not None and inodes != str(lease.inode_limit):
            raise mismatch("nr_inodes", lease.inode_limit, inodes)

    def _check_statvfs(self, lease: Lease, target: str | int, prefix: str) -> None:
        try:
            info = SYSTEM.statvfs(target)
        except OSError as exc:
            raise HelperError(f"{prefix}: statvfs failed: {exc}") from exc
        if info.f_frsize * info.f_blocks != lease.size_bytes:
            raise HelperError(
                f"{prefix}: size expected {lease.size_bytes} found "
                f"{info.f_frsize * info.f_blocks}"
            )
        if info.f_files != lease.inode_limit:
            raise HelperError(
                f"{prefix}: inodes expected {lease.inode_limit} found {info.f_files}"
            )
        if not info.f_flag & ST_NOSUID or not info.f_flag & ST_NODEV:
            raise HelperError(f"{prefix}: flags expected nosuid,nodev")
        if info.f_flag & (ST_RDONLY | ST_NOEXEC):
            raise HelperError(f"{prefix}: flags expected writable and executable")

    def _bind(self, lease: Lease, item: LeasePath, root_fd: int) -> None:
        target_fd = self._open_lease_path(item.path)
        try:
            info = os.fstat(target_fd)
            if (info.st_dev, info.st_ino) != (item.disk_device, item.disk_inode):
                raise HelperError(f"lease path changed before it was covered: {item.path}")
            if os.listdir(target_fd):
                raise HelperError(f"lease path changed before it was covered: {item.path}")
            source_fd = os.open(item.subdir, _DIRECTORY_FLAGS, dir_fd=root_fd)
            try:
                SYSTEM.bind_mount(source_fd, target_fd)
            except OSError as exc:
                raise HelperError(f"mount failed for {item.path}: {exc.strerror}") from exc
            finally:
                os.close(source_fd)
        finally:
            os.close(target_fd)
        mount = self._read_bind(lease, item)
        if "nosuid" not in mount.options or "nodev" not in mount.options:
            restrict_fd = self._open_lease_path(item.path)
            try:
                SYSTEM.remount_bind_restrict(restrict_fd)
            except OSError as exc:
                raise HelperError(
                    f"bind mount read-back mismatch for {item.path}: {exc.strerror}"
                ) from exc
            finally:
                os.close(restrict_fd)
            mount = self._read_bind(lease, item)
            if "nosuid" not in mount.options or "nodev" not in mount.options:
                raise HelperError(f"bind mount read-back mismatch for {item.path}: options")
        if "noexec" in mount.options or "rw" not in mount.options:
            raise HelperError(f"bind mount read-back mismatch for {item.path}: options")
        if any(item.startswith("master:") for item in mount.propagation):
            raise HelperError(f"bind mount read-back mismatch for {item.path}: propagation")
        if SYSTEM.stat_identity(item.path)[0] != _parse_device(mount.device):
            raise HelperError(f"bind mount read-back mismatch for {item.path}: device")
        self.ledger.set_bind_id(lease.token, item.position, mount.mount_id)

    def _read_bind(self, lease: Lease, item: LeasePath) -> Mount:
        assessment = assess(lease, _read_own_table())
        mount = assessment.bind_mounts[item.position]
        if assessment.binds[item.position] != PRESENT or mount is None:
            raise HelperError(f"bind mount read-back mismatch for {item.path}: mount")
        return mount

    # -- release ------------------------------------------------------------------

    def release(self, token: str) -> None:
        if _LEASE_TOKEN_RE.fullmatch(token) is None:
            return
        lease = self.ledger.lease(token)
        if lease is None:
            return
        if lease.state == LEASE_LOST or (
            lease.state == LEASE_RETIRING and lease.lost_reason
        ):
            raise HelperError(f"lease is lost: {lease.lost_reason}")
        if lease.state in {LEASE_RETIRED, LEASE_RETIRING}:
            return
        if lease.state == LEASE_PREPARING:
            raise HelperError("lease was never activated")
        table = _read_own_table()
        assessment = assess(lease, table)
        if assessment.absent_points:
            lease = self._handle_loss(lease, assessment, table)
            raise HelperError(f"lease is lost: {lease.lost_reason}")
        if assessment.problems:
            raise HelperError("; ".join(assessment.problems))
        if lease.state == LEASE_ACTIVE:
            self.ledger.update(token, state=LEASE_RELEASING)
            if self._reload(token).state != LEASE_RELEASING:
                raise HelperError("durable RELEASING state verification failed")

    # -- retire -------------------------------------------------------------------

    def retire(self, token: str) -> None:
        if _LEASE_TOKEN_RE.fullmatch(token) is None:
            raise HelperError("retire token does not match the exact shape")
        lease = self.ledger.lease(token)
        if lease is None:
            raise HelperError("retire token does not identify a known lease")
        if lease.state == LEASE_ACTIVE:
            raise HelperError("lease must be released before retirement")
        if lease.state == LEASE_PREPARING:
            raise HelperError("lease was never activated")
        if lease.state == LEASE_LOST:
            raise HelperError(f"lease is lost: {lease.lost_reason}")
        if lease.state == LEASE_RETIRED:
            try:
                self._verify_gone(lease)
            except HelperError as exc:
                self.ledger.update(token, state=LEASE_RETIRING, last_error=str(exc))
                raise
            return
        if lease.state == LEASE_RELEASING:
            table = _read_own_table()
            assessment = assess(lease, table)
            if assessment.absent_points:
                lease = self._handle_loss(lease, assessment, table)
                if lease.state == LEASE_RETIRING:
                    try:
                        self.cleanup(lease)
                    except HelperError as exc:
                        self.ledger.update(token, last_error=str(exc))
                        raise HelperError(
                            f"lease is lost: {lease.lost_reason}; cleanup: {exc}"
                        ) from exc
                raise HelperError(f"lease is lost: {lease.lost_reason}")
            if assessment.problems:
                raise HelperError("; ".join(assessment.problems))
            self.ledger.update(token, state=LEASE_RETIRING, last_error=None)
            lease = self._reload(token)
        final = self._retire_and_clean(lease, "retire")
        if final == LEASE_LOST:
            raise HelperError(f"lease is lost: {self._reload(token).lost_reason}")

    # -- reconcile ------------------------------------------------------------------

    def owned_by(self, owner_pid: int, owner_start_token: str) -> list[Lease]:
        """The leases of one owner process of this host and boot."""

        return [
            lease
            for lease in self.ledger.leases()
            if lease.owner_host == self.facts.hostname
            and lease.owner_boot_id == self.facts.boot_id
            and lease.owner_pid == owner_pid
            and lease.owner_start_token == owner_start_token
        ]

    def reconcile(self, owner_host: str, scope: Sequence[Lease] | None = None) -> None:
        """Collect what the rules allow.

        With ``scope`` only those leases are considered, and mounts that no
        live lease of this ledger accounts for are not reported: a scoped
        call never acts on, or fails because of, anything outside its scope.
        """

        if owner_host != self.facts.hostname:
            raise HelperError("owner-host must exactly match the local hostname")
        failures: list[str] = []
        cleanups = 0
        rows = self.ledger.leases() if scope is None else list(scope)
        for lease in rows:
            lease = self._reload(lease.token)
            if lease.state in TERMINAL_STATES:
                continue
            if lease.mount_namespace != self.facts.namespace:
                continue
            try:
                if lease.state in {LEASE_PREPARING, LEASE_RETIRING}:
                    if cleanups >= MAX_CLEANUPS_PER_RECONCILE:
                        continue
                    cleanups += 1
                    note = (
                        "abandoned reservation"
                        if lease.state == LEASE_PREPARING
                        else lease.last_error or "retirement in progress"
                    )
                    self._retire_and_clean(lease, note)
                    continue
                table = _read_own_table()
                assessment = assess(lease, table)
                if assessment.absent_points:
                    lease = self._handle_loss(lease, assessment, table)
                    if lease.state == LEASE_RETIRING and cleanups < MAX_CLEANUPS_PER_RECONCILE:
                        cleanups += 1
                        self._retire_and_clean(lease, lease.last_error or "mount missing")
                    continue
                if assessment.problems:
                    raise HelperError("; ".join(assessment.problems))
                if not self._owner_alive(lease):
                    if cleanups >= MAX_CLEANUPS_PER_RECONCILE:
                        continue
                    cleanups += 1
                    self._retire_and_clean(lease, "owner exited")
                    continue
                if lease.state == LEASE_RELEASING and self._released_and_empty(lease):
                    if cleanups >= MAX_CLEANUPS_PER_RECONCILE:
                        continue
                    cleanups += 1
                    self._retire_and_clean(lease, "released and empty")
            except Deferred:
                continue
            except HelperError as exc:
                failures.append(f"{lease.short_id}: {exc}")
        if scope is not None:
            if failures:
                raise HelperError("reconciliation cleanup failed: " + "; ".join(failures))
            return
        table = _read_own_table()
        known = {lease.lease_id: lease for lease in self.ledger.leases()}
        for mount in table.mounts:
            if not mount.source.startswith(SOURCE_PREFIX):
                continue
            lease_id = mount.source[len(SOURCE_PREFIX) :]
            owner = known.get(lease_id)
            if owner is None or owner.state in TERMINAL_STATES:
                failures.append(
                    f"{lease_id[:8]}: mount at {mount.mount_point} of lease "
                    f"{lease_id[:8]} is not a live lease of this ledger; it is never "
                    "unmounted"
                )
        if failures:
            raise HelperError("reconciliation cleanup failed: " + "; ".join(failures))

    def _released_and_empty(self, lease: Lease) -> bool:
        for item in lease.paths:
            descriptor = self._open_lease_path(item.path)
            try:
                if os.listdir(descriptor):
                    return False
            finally:
                os.close(descriptor)
        # A container that still holds the tmpfs could write after a host-side
        # unmount; such a lease is left for retire or a later reconcile.  A
        # propagated copy of one of the helper's own binds (same root, same
        # leased path, for example in the runtime's namespace) is not a
        # holder: the helper's unmount removes it, a busy copy makes that
        # unmount fail with EBUSY, and the scan after the unmount counts
        # every copy that is left.
        return self.view.holder(lease.source, self._peer_points(lease)) is None

    # -- probe and status -------------------------------------------------------------

    def probe(self) -> dict[str, object]:
        table = _read_own_table()
        self.view.require_runtime()
        self._check_volume_root_mount(table)
        try:
            SYSTEM.statvfs(self.session.volume_fd)
        except OSError as exc:
            raise HelperError(f"cannot inspect volume_root: {exc}") from exc
        allowed_mount = table.containing(self.config.allowed_root)
        return {
            "ok": True,
            # Whether the container runtime shares the helper's mount
            # namespace; if not, binds reach it only by propagation from a
            # shared allowed_root mount, and reserve checks that per lease.
            "runtime_in_own_namespace": self.view.runtime_namespaces()
            == {self.facts.namespace},
            "allowed_root_propagation": (
                list(allowed_mount.propagation) if allowed_mount is not None else []
            ),
            "allowed_root": self.config.allowed_root,
            "volume_root": self.config.volume_root,
            "ledger_path": self.config.ledger_path,
            "page_size": self.facts.page_size,
            "inode_limit": self.config.inode_limit,
            "max_lease_bytes": self.config.max_lease_bytes,
            "max_total_bytes": self.config.max_total_bytes,
            "committed_bytes": self._committed(table),
            "mount_namespace": self.facts.namespace,
            "runtime_process_name": self.config.runtime_process_name,
            "backend": "tmpfs",
        }

    def status(self) -> dict[str, object]:
        table = _read_own_table()
        leases = []
        for lease in self.ledger.leases():
            leases.append(
                {
                    "lease_id": lease.lease_id,
                    "state": lease.state,
                    "owner_host": lease.owner_host,
                    "owner_pid": lease.owner_pid,
                    "limit_bytes": lease.limit_bytes,
                    "size_bytes": lease.size_bytes,
                    "inode_limit": lease.inode_limit,
                    "paths": [item.path for item in lease.paths],
                    "volume_dir": lease.volume_dir,
                    "mounts_present": _mounts_present_label(assess(lease, table)),
                    "created_at": lease.created_at,
                    "updated_at": lease.updated_at,
                    "last_error": lease.last_error,
                    "lost_reason": lease.lost_reason,
                }
            )
        return {
            "allowed_root": self.config.allowed_root,
            "volume_root": self.config.volume_root,
            "ledger_path": self.config.ledger_path,
            "page_size": self.facts.page_size,
            "inode_limit": self.config.inode_limit,
            "max_lease_bytes": self.config.max_lease_bytes,
            "max_total_bytes": self.config.max_total_bytes,
            "committed_bytes": self._committed(table),
            "mount_namespace": self.facts.namespace,
            "runtime_process_name": self.config.runtime_process_name,
            "backend": "tmpfs",
            "leases": leases,
        }


def _parse_device(text: str) -> int:
    match = re.fullmatch(r"([0-9]+):([0-9]+)", text)
    if match is None:
        raise HelperError(f"malformed device identity in mount table: {text}")
    return os.makedev(int(match.group(1)), int(match.group(2)))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog=PROGRAM, description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="root-owned JSON configuration")
    subparsers = parser.add_subparsers(dest="operation", required=True)

    reserve = subparsers.add_parser("reserve")
    reserve.add_argument("--owner-host", required=True)
    reserve.add_argument("--owner-pid", type=int, required=True)
    reserve.add_argument("--owner-start-token", required=True)
    reserve.add_argument("--limit-bytes", type=int, required=True)
    reserve.add_argument("--path", action="append", required=True)

    reconcile = subparsers.add_parser("reconcile")
    reconcile.add_argument("--owner-host", required=True)
    reconcile.add_argument("--owner-pid", type=int)
    reconcile.add_argument("--owner-start-token")

    release = subparsers.add_parser("release")
    release.add_argument("--token", required=True)

    retire = subparsers.add_parser("retire")
    retire.add_argument("--token", required=True)

    subparsers.add_parser("probe")
    subparsers.add_parser("status")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    output: str | None = None
    try:
        arguments = _parser().parse_args(argv)
        if SYSTEM.geteuid() != 0:
            raise HelperError("tmpfs quota helper must run as root")
        _assert_clean_environment()
        _assert_secure_script()
        try:
            page_size = SYSTEM.page_size()
            facts_hostname = SYSTEM.hostname()
            facts_boot_id = SYSTEM.boot_id()
            facts_namespace = SYSTEM.mount_namespace()
        except OSError as exc:
            raise HelperError(f"cannot read host facts: {exc}") from exc
        config = Config.load(arguments.config, page_size=page_size)
        facts = Facts(facts_hostname, facts_boot_id, page_size, facts_namespace)
        with Session(config) as session:
            helper = Helper(config, session, facts)
            operation = arguments.operation
            # The namespace check acts on the rows a command is about: every
            # row for a host-wide reconcile, one owner's rows for a scoped
            # one, the token's row for release and retire.  reserve changes no
            # existing row; it counts every non-terminal row as it stands.
            scope: list[Lease] | None = None
            if operation == "reconcile":
                pid, start = arguments.owner_pid, arguments.owner_start_token
                if (pid is None) != (start is None):
                    raise HelperError(
                        "owner-pid and owner-start-token must be given together"
                    )
                if start is not None and not start.isdecimal():
                    raise HelperError("owner-start-token must be a decimal process token")
                if pid is not None and start is not None:
                    scope = helper.owned_by(pid, start)
                helper.namespace_check(helper.ledger.leases() if scope is None else scope)
            elif operation in {"release", "retire"}:
                own = helper.ledger.lease(arguments.token)
                helper.namespace_check([] if own is None else [own])
            if operation == "reserve":
                output = helper.reserve(
                    owner_host=arguments.owner_host,
                    owner_pid=arguments.owner_pid,
                    owner_start_token=arguments.owner_start_token,
                    limit_bytes=arguments.limit_bytes,
                    requested_paths=arguments.path,
                ) + "\n"
            elif operation == "reconcile":
                helper.reconcile(arguments.owner_host, scope)
            elif operation == "release":
                helper.release(arguments.token)
            elif operation == "retire":
                helper.retire(arguments.token)
            elif operation == "probe":
                output = json.dumps(helper.probe(), sort_keys=True) + "\n"
            elif operation == "status":
                output = json.dumps(helper.status(), indent=2, sort_keys=True) + "\n"
            else:  # pragma: no cover - argparse enforces the choices
                raise HelperError("unknown operation")
    except HelperError as exc:
        print(f"{PROGRAM}: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"{PROGRAM}: unexpected error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if output is not None:
        sys.stdout.write(output)
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    # The caller's working directory could lie inside a leased path, where it
    # would keep the mount busy.
    os.chdir("/")
    raise SystemExit(main())
