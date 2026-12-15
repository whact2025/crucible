# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Focused tests for the privileged tmpfs-bounded storage helper.

No test mounts anything, needs root, or uses the network.  Every system effect
of the helper goes through its ``SYSTEM`` seam, which these tests replace with
an in-process fake that models mount tables, superblocks, other mount
namespaces and faults.  The SQLite/flock ledger and the directories are real,
in a private temporary directory.  The protocol tests drive Crucible's real
``KernelQuotaBackend`` and ``DirectoryGrowthQuota`` against the helper started
as a subprocess through a small launcher that installs the same fake.
"""

from __future__ import annotations

import errno
import fcntl
import importlib.util
import json
import os
import shutil
import socket
import sqlite3
import stat
import subprocess
import sys
import zlib
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

if not sys.platform.startswith("linux"):
    pytest.skip("the tmpfs helper and its fake need Linux /proc", allow_module_level=True)

from crucible.common.storage_quota import (  # noqa: E402
    _LEASE_TOKEN_RE as CALLER_TOKEN_RE,
    DirectoryGrowthQuota,
    KernelQuotaBackend,
    KernelQuotaLease,
    StorageQuotaBackendUnavailable,
    StorageQuotaCleanupError,
)

SCRIPT = Path(__file__).parents[1] / "scripts" / "crucible_tmpfs_quota_helper.py"
SPEC = importlib.util.spec_from_file_location("crucible_tmpfs_quota_helper", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
helper = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = helper
SPEC.loader.exec_module(helper)

OWN_NS = "mnt:[4026531840]"
OTHER_NS = "mnt:[4026532999]"
RUNTIME_PID = 4242
CONTAINER_PID = 5151
MIB = 1 << 20
INODES = 1000

_REAL_RMDIR = os.rmdir
_REAL_UNLINK = os.unlink


class SimulatedKill(BaseException):
    """Models SIGKILL: no ``except Exception`` unwind runs."""


def _fd_path(descriptor: int) -> str:
    return os.readlink(f"/proc/self/fd/{descriptor}")


def _within(path: str, root: str) -> bool:
    return path == root or path.startswith(root.rstrip("/") + "/")


def _purge(directory: str) -> None:
    """Delete the real contents of a directory with functions tests do not wrap."""

    if not os.path.isdir(directory) or os.path.islink(directory):
        return
    for entry in list(os.scandir(directory)):
        if entry.is_dir(follow_symlinks=False):
            _purge(entry.path)
            _REAL_RMDIR(entry.path)
        else:
            _REAL_UNLINK(entry.path)


def _escape(text: str) -> bytes:
    return (
        os.fsencode(text)
        .replace(b"\\", b"\\134")
        .replace(b" ", b"\\040")
        .replace(b"\t", b"\\011")
        .replace(b"\n", b"\\012")
    )


def _render(mounts: list[dict[str, Any]]) -> bytes:
    lines = []
    for mount in mounts:
        fields = [
            str(mount["id"]).encode(),
            str(mount["parent"]).encode(),
            mount["device"].encode(),
            _escape(mount["root"]),
            _escape(mount["point"]),
            ",".join(mount["options"]).encode(),
            *[item.encode() for item in mount["propagation"]],
            b"-",
            _escape(mount["fstype"]),
            _escape(mount["source"]),
            ",".join(mount["super"]).encode(),
        ]
        lines.append(b" ".join(fields))
    return b"\n".join(lines) + b"\n"


class FakeSystem:
    """In-process model of the kernel facilities the helper uses."""

    def __init__(self, *, page_size: int = 4096) -> None:
        self.state: dict[str, Any] = {
            "page_size": page_size,
            "namespace": OWN_NS,
            "hostname": socket.gethostname(),
            "boot_id": "boot-a",
            "euid": 0,
            "next_id": 100,
            "next_minor": 40,
            "mounts": [
                {
                    "id": 1,
                    "parent": 1,
                    "device": "8:1",
                    "root": "/",
                    "point": "/",
                    "options": ["rw", "relatime"],
                    "propagation": [],
                    "fstype": "ext4",
                    "source": "/dev/root",
                    "super": ["rw"],
                    "fake": False,
                }
            ],
            "procs": {
                str(RUNTIME_PID): {"ns": OWN_NS, "comm": "dockerd", "mounts": []},
            },
            "busy": [],
            # pids whose mount namespace receives a copy of every bind mount
            # and loses it with the helper's unmount (propagation to a peer)
            "peers": [],
            "dead_pids": [],
            "calls": [],
            "mountinfo_reads": [],
            "effects": 0,
            "counts": {},
            "kill": None,
            "faults": [],
            "tamper": {},
            "forced_token": None,
        }
        self.on_effect: Callable[[str], None] | None = None

    # persistence for the subprocess launcher
    def to_json(self) -> dict[str, Any]:
        return self.state

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "FakeSystem":
        fake = cls.__new__(cls)
        fake.state = data
        fake.on_effect = None
        return fake

    # bookkeeping --------------------------------------------------------
    @property
    def mounts(self) -> list[dict[str, Any]]:
        return self.state["mounts"]

    @property
    def calls(self) -> list[list[Any]]:
        return self.state["calls"]

    def _effect(self, name: str) -> int:
        state = self.state
        index = state["effects"]
        state["effects"] += 1
        state["counts"][name] = state["counts"].get(name, 0) + 1
        if self.on_effect is not None:
            self.on_effect(name)
        kill = state["kill"]
        if kill and kill["index"] == index and kill["phase"] == "before":
            state["kill"] = None
            raise SimulatedKill(f"before {name}")
        for fault in state["faults"]:
            if fault["method"] == name and fault["nth"] == state["counts"][name]:
                raise OSError(fault["errno"], os.strerror(fault["errno"]))
        return index

    def _after(self, index: int, name: str) -> None:
        kill = self.state["kill"]
        if kill and kill["index"] == index and kill["phase"] == "after":
            self.state["kill"] = None
            raise SimulatedKill(f"after {name}")

    def _new_id(self) -> int:
        self.state["next_id"] += 1
        return self.state["next_id"]

    def _new_device(self) -> str:
        self.state["next_minor"] += 1
        return f"0:{self.state['next_minor']}"

    def _covered(self, mount: dict[str, Any]) -> bool:
        return any(
            other["parent"] == mount["id"] and other["point"] == mount["point"]
            for other in self.mounts
        )

    def top_at(self, point: str) -> dict[str, Any] | None:
        candidates = [m for m in self.mounts if m["point"] == point]
        uncovered = [m for m in candidates if not self._covered(m)]
        return uncovered[-1] if uncovered else None

    def covering(self, path: str) -> dict[str, Any] | None:
        candidates = [m for m in self.mounts if _within(path, m["point"])]
        if not candidates:
            return None
        longest = max(len(m["point"]) for m in candidates)
        deepest = [m for m in candidates if len(m["point"]) == longest]
        uncovered = [m for m in deepest if not self._covered(m)]
        return (uncovered or deepest)[-1]

    def add_mount(
        self,
        *,
        point: str,
        source: str,
        fstype: str = "tmpfs",
        root: str = "/",
        device: str | None = None,
        options: tuple[str, ...] = ("rw", "nosuid", "nodev"),
        propagation: tuple[str, ...] = (),
        super_options: tuple[str, ...] = ("rw",),
        parent: int | None = None,
        fake: bool = True,
        size: int = MIB,
        inodes: int = INODES,
    ) -> dict[str, Any]:
        owner = self.covering(point)
        mount = {
            "id": self._new_id(),
            "parent": parent if parent is not None else (owner["id"] if owner else 1),
            "device": device or self._new_device(),
            "root": root,
            "point": point,
            "options": list(options),
            "propagation": list(propagation),
            "fstype": fstype,
            "source": source,
            "super": list(super_options),
            "fake": fake,
            "size": size,
            "inodes": inodes,
        }
        self.mounts.append(mount)
        return mount

    def remove_mount(self, mount: dict[str, Any]) -> None:
        self.mounts.remove(mount)

    def drop_mount(self, mount: dict[str, Any]) -> None:
        """An unmount behind the helper's back, with the same data effects."""

        self.mounts.remove(mount)
        _purge(mount["point"])

    def drop_lease(self, source: str) -> None:
        for mount in [m for m in self.mounts if m["source"] == source]:
            self.drop_mount(mount)

    def lease_mounts(self) -> list[dict[str, Any]]:
        return [m for m in self.mounts if m["source"].startswith(helper.SOURCE_PREFIX)]

    def add_proc(
        self,
        pid: int,
        *,
        ns: str = OTHER_NS,
        comm: str = "sleep",
        mounts: list[dict[str, Any]] | None = None,
        error: str | None = None,
        vanished: str | None = None,
        namespace_refusals: int = 0,
    ) -> None:
        self.state["procs"][str(pid)] = {
            "ns": ns,
            "comm": comm,
            "mounts": mounts or [],
            "error": error,
            "vanished": vanished,
            # how many more readings of the mount namespace are refused
            # (-1: every one)
            "namespace_refusals": namespace_refusals,
        }

    # seam methods --------------------------------------------------------
    def mount_tmpfs(self, target_fd: int, source: str, size_bytes: int, nr_inodes: int) -> None:
        index = self._effect("mount_tmpfs")
        target = _fd_path(target_fd)
        tamper = self.state["tamper"]
        self.calls.append(
            [
                "mount_tmpfs",
                target,
                source,
                size_bytes,
                nr_inodes,
                helper.MS_NOSUID | helper.MS_NODEV,
                f"size={size_bytes},nr_inodes={nr_inodes},mode=0700",
            ]
        )
        parent = self.covering(target)
        shared = parent is not None and any(
            item.startswith("shared:") for item in parent["propagation"]
        )
        mount_id = self._new_id()
        options = ["rw", "nosuid", "nodev", "relatime"]
        if tamper.get("noexec"):
            options.append("noexec")
        propagation = [f"shared:{mount_id}"] if shared else []
        propagation += tamper.get("tmpfs_propagation", [])
        self.mounts.append(
            {
                "id": mount_id,
                "parent": parent["id"] if parent else 1,
                "device": self._new_device(),
                "root": "/",
                "point": target,
                "options": options,
                "propagation": propagation,
                "fstype": tamper.get("fstype", "tmpfs"),
                "source": source,
                "super": [
                    "rw",
                    f"size={tamper.get('size_k', size_bytes // 1024)}k",
                    f"nr_inodes={tamper.get('nr_inodes', nr_inodes)}",
                    "mode=700",
                    "uid=100000",
                    "gid=100000",
                    "inode64",
                ],
                "fake": True,
                "size": size_bytes,
                "inodes": tamper.get("statvfs_files", nr_inodes),
            }
        )
        self._after(index, "mount_tmpfs")

    def bind_mount(self, source_fd: int, target_fd: int) -> None:
        index = self._effect("bind_mount")
        source = _fd_path(source_fd)
        target = _fd_path(target_fd)
        self.calls.append(["bind_mount", source, target, helper.MS_BIND])
        origin = self.covering(source)
        assert origin is not None and origin["fake"], "bind source must be on the tmpfs"
        relative = os.path.relpath(source, origin["point"])
        tamper = self.state["tamper"]
        options = list(origin["options"])
        if tamper.get("bind_drop_nosuid"):
            options = [item for item in options if item not in {"nosuid", "nodev"}]
        parent = self.covering(target)
        mount_id = self._new_id()
        shared = parent is not None and any(
            item.startswith("shared:") for item in parent["propagation"]
        )
        propagation = [f"shared:{mount_id}"] if shared else []
        propagation += tamper.get("bind_propagation", [])
        self.mounts.append(
            {
                "id": mount_id,
                "parent": parent["id"] if parent else 1,
                "device": origin["device"],
                "root": "/" + relative,
                "point": target,
                "options": options,
                "propagation": propagation,
                "fstype": origin["fstype"],
                "source": origin["source"],
                "super": list(origin["super"]),
                "fake": True,
                "size": origin["size"],
                "inodes": origin["inodes"],
            }
        )
        for pid in self.state.get("peers", []):
            peer = self.state["procs"][str(pid)]
            peer["mounts"].append(
                {
                    "id": self._new_id(),
                    "parent": 9000,
                    "device": origin["device"],
                    "root": "/" + relative,
                    "point": target,
                    "options": list(options),
                    "propagation": [],
                    "fstype": origin["fstype"],
                    "source": origin["source"],
                    "super": list(origin["super"]),
                }
            )
        self._after(index, "bind_mount")

    def remount_bind_restrict(self, target_fd: int) -> None:
        index = self._effect("remount_bind_restrict")
        target = _fd_path(target_fd)
        self.calls.append(["remount_bind_restrict", target])
        mount = self.top_at(target)
        if mount is None:
            raise OSError(errno.EINVAL, os.strerror(errno.EINVAL))
        if not self.state["tamper"].get("remount_ineffective"):
            for option in ("nosuid", "nodev"):
                if option not in mount["options"]:
                    mount["options"].append(option)
        self._after(index, "remount_bind_restrict")

    def unmount_at(self, parent_fd: int, name: str) -> None:
        assert name and "/" not in name, "unmount must name one path component"
        path = _fd_path(parent_fd).rstrip("/") + "/" + name
        index = self._effect("unmount_at")
        self.calls.append(["unmount", path, helper.UMOUNT_NOFOLLOW])
        if path in self.state["busy"]:
            raise OSError(errno.EBUSY, os.strerror(errno.EBUSY))
        mount = self.top_at(path)
        if mount is None:
            raise OSError(errno.EINVAL, os.strerror(errno.EINVAL))
        if any(m["point"] != path and _within(m["point"], path) for m in self.mounts):
            raise OSError(errno.EBUSY, os.strerror(errno.EBUSY))
        self.mounts.remove(mount)
        for pid in self.state.get("peers", []):
            peer = self.state["procs"][str(pid)]
            peer["mounts"] = [
                m
                for m in peer["mounts"]
                if (m["source"], m["root"], m["point"])
                != (mount["source"], mount["root"], mount["point"])
            ]
        if mount["fake"]:
            # tmpfs root: its memory vanishes; bind: the on-disk directory
            # reappears without the lease's files.
            _purge(path)
        self._after(index, "unmount_at")

    def mountinfo(self, pid: int | None = None) -> bytes:
        if pid is None:
            return _render(self.mounts)
        self.state["mountinfo_reads"].append(pid)
        proc = self.state["procs"].get(str(pid))
        if proc is None or proc.get("vanished") in {"namespace", "mountinfo"}:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT))
        if proc.get("error") == "EACCES":
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
        return _render(proc["mounts"])

    def pids(self) -> list[int]:
        return sorted(int(pid) for pid in self.state["procs"])

    def process_name(self, pid: int) -> str | None:
        proc = self.state["procs"].get(str(pid))
        if proc is None:
            return None
        # how many more readings of the name are refused (-1: every one)
        refusals = proc.get("comm_refusals", 0)
        if refusals:
            if refusals > 0:
                proc["comm_refusals"] = refusals - 1
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
        return proc.get("comm")

    def mount_namespace(self, pid: int | None = None) -> str:
        if pid is None:
            return self.state["namespace"]
        proc = self.state["procs"].get(str(pid))
        if proc is None or proc.get("vanished") == "namespace":
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT))
        refusals = proc.get("namespace_refusals", 0)
        if refusals:
            if refusals > 0:
                proc["namespace_refusals"] = refusals - 1
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES))
        return proc["ns"]

    def pause(self, seconds: float) -> None:
        self.state.setdefault("pauses", []).append(seconds)

    def statvfs(self, target: str | int) -> Any:
        path = _fd_path(target) if isinstance(target, int) else target
        mount = self.covering(path)
        if mount is not None and mount["fake"]:
            page = self.state["page_size"]
            flags = 0
            if "nosuid" in mount["options"]:
                flags |= helper.ST_NOSUID
            if "nodev" in mount["options"]:
                flags |= helper.ST_NODEV
            if "noexec" in mount["options"]:
                flags |= helper.ST_NOEXEC
            if "ro" in mount["options"]:
                flags |= helper.ST_RDONLY
            return SimpleNamespace(
                f_bsize=page,
                f_frsize=page,
                f_blocks=mount["size"] // page,
                f_files=mount["inodes"],
                f_flag=flags,
            )
        return os.statvfs(path)

    def stat_identity(self, target: str | int) -> tuple[int, int]:
        path = _fd_path(target) if isinstance(target, int) else target
        mount = self.covering(path)
        if mount is not None and mount["fake"]:
            major, minor = (int(part) for part in mount["device"].split(":"))
            return os.makedev(major, minor), zlib.crc32(os.fsencode(path))
        info = os.fstat(target) if isinstance(target, int) else os.stat(
            path, follow_symlinks=False
        )
        return info.st_dev, info.st_ino

    def chown(self, dir_fd: int, name: str, uid: int, gid: int) -> None:
        index = self._effect("chown")
        self.calls.append(["chown", _fd_path(dir_fd) + "/" + name, uid, gid])
        self._after(index, "chown")

    def geteuid(self) -> int:
        return self.state["euid"]

    def hostname(self) -> str:
        return self.state["hostname"]

    def boot_id(self) -> str:
        return self.state["boot_id"]

    def page_size(self) -> int:
        return self.state["page_size"]

    def process_identity(self, pid: int) -> tuple[str, str] | None:
        if pid in self.state["dead_pids"]:
            return None
        return helper.LinuxSystem().process_identity(pid)


OWNER_START = helper.LinuxSystem().process_identity(os.getpid())[0]


@pytest.fixture(autouse=True)
def _clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(os.environ):
        if name.startswith("LD_") or name.startswith("PYTHON"):
            monkeypatch.delenv(name)


@dataclass
class Env:
    root: Path
    allowed: Path
    volume: Path
    state: Path
    ledger: Path
    config: Path
    fake: FakeSystem
    capsys: Any

    def run(self, *args: str) -> tuple[int, str, str]:
        self.capsys.readouterr()
        code = helper.main(["--config", str(self.config), *args])
        out, err = self.capsys.readouterr()
        return code, out, err

    def leased(self, name: str, mode: int = 0o750) -> Path:
        path = self.allowed / name
        path.mkdir(parents=True)
        path.chmod(mode)
        return path

    def reserve(
        self,
        *paths: Path | str,
        limit: int | None = None,
        pid: int | None = None,
        start: str | None = None,
        host: str | None = None,
    ) -> tuple[int, str, str]:
        if limit is None:
            limit = MIB + sum(os.lstat(path).st_blocks * 512 for path in paths)
        args = [
            "reserve",
            "--owner-host", host or self.fake.state["hostname"],
            "--owner-pid", str(pid if pid is not None else os.getpid()),
            "--owner-start-token", start if start is not None else OWNER_START,
            "--limit-bytes", str(limit),
        ]
        for path in paths:
            args += ["--path", str(path)]
        return self.run(*args)

    def lease(self, *paths: Path, **kwargs: Any) -> str:
        code, out, err = self.reserve(*paths, **kwargs)
        assert (code, err) == (0, ""), err
        return out.strip()

    def rows(self) -> list[dict[str, Any]]:
        connection = sqlite3.connect(self.ledger)
        connection.row_factory = sqlite3.Row
        try:
            return [
                dict(row)
                for row in connection.execute("SELECT * FROM leases ORDER BY created_at, rowid")
            ]
        finally:
            connection.close()

    def row(self, token: str) -> dict[str, Any]:
        return next(row for row in self.rows() if row["token"] == token)

    def set_row(self, token: str, **values: Any) -> None:
        connection = sqlite3.connect(self.ledger)
        try:
            assignments = ", ".join(f"{key} = ?" for key in values)
            connection.execute(
                f"UPDATE leases SET {assignments} WHERE token = ?", (*values.values(), token)
            )
            connection.commit()
        finally:
            connection.close()

    def mounts_of(self, token: str) -> list[dict[str, Any]]:
        source = self.row(token)["source"]
        return [m for m in self.fake.mounts if m["source"] == source]

    def drop(self, token: str) -> None:
        """Every mount of the lease vanishes behind the helper's back."""

        self.fake.drop_lease(self.row(token)["source"])

    def volume_entries(self) -> list[str]:
        return sorted(os.listdir(self.volume))

    def write_config(self, **overrides: Any) -> None:
        values: dict[str, Any] = {
            "allowed_root": str(self.allowed),
            "volume_root": str(self.volume),
            "ledger_path": str(self.ledger),
            "runtime_process_name": "dockerd",
            "max_lease_bytes": 64 * MIB,
            "max_total_bytes": 256 * MIB,
            "inode_limit": INODES,
        }
        for key, value in overrides.items():
            if value is _DROP:
                values.pop(key, None)
            else:
                values[key] = value
        self.config.write_text(json.dumps(values), encoding="utf-8")
        self.config.chmod(0o644)


_DROP = object()


def build_env(
    base: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    *,
    page_size: int = 4096,
    **config: Any,
) -> Env:
    base.mkdir(parents=True, exist_ok=True)
    allowed = base / "allowed"
    volume = base / "volumes"
    state = base / "state"
    allowed.mkdir()
    allowed.chmod(0o755)
    volume.mkdir(mode=0o700)
    state.mkdir(mode=0o700)
    fake = FakeSystem(page_size=page_size)
    monkeypatch.setattr(helper, "TRUSTED_UID", os.geteuid())
    monkeypatch.setattr(helper, "SYSTEM", fake)
    env = Env(
        root=base,
        allowed=allowed,
        volume=volume,
        state=state,
        ledger=state / "leases.sqlite3",
        config=base / "tmpfs-quota.json",
        fake=fake,
        capsys=capsys,
    )
    env.write_config(**config)
    return env


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> Env:
    return build_env(tmp_path / "e", monkeypatch, capsys)


def _charge(size: int = MIB, inodes: int = INODES) -> int:
    return size + inodes * helper.INODE_COST_BYTES


def _holder_mount(env: Env, token: str) -> dict[str, Any]:
    bind = next(m for m in env.mounts_of(token) if m["root"] != "/")
    return dict(bind, point="/w", id=9001, parent=9000)


# ---------------------------------------------------------------------------
# 8.1 Configuration and hygiene
# ---------------------------------------------------------------------------


def test_config_requires_every_required_key_and_rejects_unknown_keys(env: Env) -> None:
    env.write_config(max_lease_bytes=_DROP)
    code, out, err = env.run("status")
    assert code == 1 and out == ""
    assert "missing configuration keys: max_lease_bytes" in err
    env.write_config(runtime_process_name=_DROP)
    assert "missing configuration keys: runtime_process_name" in env.run("status")[2]
    env.write_config(surprise=1)
    assert "unknown configuration keys: surprise" in env.run("status")[2]
    env.config.write_text("[1, 2]", encoding="utf-8")
    assert "configuration must be a JSON object" in env.run("status")[2]
    env.config.write_text('{"a": 1, "a": 2}', encoding="utf-8")
    assert "invalid configuration" in env.run("status")[2]


@pytest.mark.parametrize("value", [True, 1.5, "1048576", None])
def test_config_rejects_bool_float_and_string_integers(env: Env, value: object) -> None:
    for key in ("max_lease_bytes", "max_total_bytes", "inode_limit", "max_paths"):
        env.write_config(**{key: value})
        code, _out, err = env.run("status")
        assert code == 1
        assert f"{key} must be an integer" in err


def test_config_rejects_overlapping_allowed_root_volume_root_and_ledger(env: Env) -> None:
    inside_allowed = env.allowed / "v"
    inside_allowed.mkdir()
    cases = [
        ({"volume_root": str(env.allowed)}, "volume_root must not overlap allowed_root"),
        ({"volume_root": str(inside_allowed)}, "volume_root must not overlap allowed_root"),
        ({"volume_root": str(env.root)}, "volume_root must not overlap allowed_root"),
        (
            {"ledger_path": str(env.allowed / "l.sqlite3")},
            "ledger directory must not overlap allowed_root or volume_root",
        ),
        (
            {"ledger_path": str(env.root / "l.sqlite3")},
            "ledger directory must not overlap allowed_root or volume_root",
        ),
        (
            {"ledger_path": str(env.volume / "l.sqlite3")},
            "ledger directory must not overlap allowed_root or volume_root",
        ),
        (
            {"volume_root": str(env.state), "ledger_path": str(env.state / "x" / "l.sqlite3")},
            "ledger directory must not overlap allowed_root or volume_root",
        ),
    ]
    for overrides, message in cases:
        env.write_config(**overrides)
        code, _out, err = env.run("status")
        assert code == 1 and message in err, (overrides, err)


def test_config_rejects_symlinked_or_noncanonical_allowed_root(env: Env) -> None:
    link = env.root / "link"
    link.symlink_to(env.allowed)
    for value, message in (
        (str(link), "allowed_root must be a canonical directory without symlinks"),
        (str(env.allowed) + "/.", "allowed_root must be a normalized absolute path"),
        (str(env.root / "missing"), "allowed_root must be a canonical directory"),
        ("relative/root", "allowed_root must be an absolute path"),
        ("/", "allowed_root must not be /"),
    ):
        env.write_config(allowed_root=value)
        code, _out, err = env.run("status")
        assert code == 1 and message in err, (value, err)


def test_config_file_must_be_regular_private_and_trusted_owner(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    link = env.root / "config-link.json"
    link.symlink_to(env.config)
    code, _out, err = helper_run(env, "--config", str(link), "status")
    assert code == 1 and "cannot securely open" in err
    env.config.chmod(0o664)
    code, _out, err = env.run("status")
    assert code == 1 and "must be owned by uid" in err and "group/world writable" in err
    env.config.chmod(0o644)
    monkeypatch.setattr(helper, "_assert_secure_script", lambda: None)
    monkeypatch.setattr(helper, "TRUSTED_UID", os.geteuid() + 1)
    code, _out, err = env.run("status")
    assert code == 1 and f"must be owned by uid {os.geteuid() + 1}" in err
    code, _out, err = helper_run(env, "--config", "relative.json", "status")
    assert code == 1 and "configuration path must be absolute" in err


def helper_run(env: Env, *argv: str) -> tuple[int, str, str]:
    env.capsys.readouterr()
    code = helper.main(list(argv))
    out, err = env.capsys.readouterr()
    return code, out, err


def test_config_is_required_on_the_command_line(env: Env) -> None:
    with pytest.raises(SystemExit) as raised:
        helper.main(["status"])
    assert raised.value.code == 2
    assert "--config" in env.capsys.readouterr().err


def test_inode_and_byte_ceilings_are_range_checked(env: Env) -> None:
    for overrides, message in (
        ({"inode_limit": 17}, "inode_limit is out of range"),
        ({"inode_limit": 2**32}, "inode_limit is out of range"),
        ({"max_lease_bytes": 4095}, "max_lease_bytes is out of range"),
        ({"max_lease_bytes": 2**63}, "max_lease_bytes is out of range"),
        ({"max_total_bytes": 63 * MIB}, "max_total_bytes must be at least max_lease_bytes"),
        ({"max_paths": 0}, "max_paths is out of range"),
        ({"max_paths": 257}, "max_paths is out of range"),
        ({"runtime_process_name": "a/b"}, "runtime_process_name must be a process name"),
        ({"runtime_process_name": "x" * 16}, "runtime_process_name must be a process name"),
    ):
        env.write_config(**overrides)
        code, _out, err = env.run("status")
        assert code == 1 and message in err, (overrides, err)


def test_non_root_is_refused_before_any_ledger_or_effect(env: Env) -> None:
    env.fake.state["euid"] = 1000
    code, out, err = env.run("status")
    assert (code, out) == (1, "")
    assert err == "crucible-tmpfs-quota-helper: tmpfs quota helper must run as root\n"
    assert not env.ledger.exists()
    assert env.fake.calls == []


def test_script_file_hygiene_matches_the_bundled_rules(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    copy = env.root / "helper-copy.py"
    shutil.copyfile(SCRIPT, copy)
    copy.chmod(0o644)
    link = env.root / "helper-link.py"
    link.symlink_to(copy)
    monkeypatch.setattr(helper, "__file__", str(link))
    assert "must be a regular file, not a symlink" in env.run("status")[2]
    monkeypatch.setattr(helper, "__file__", str(copy))
    assert env.run("status")[0] == 0
    copy.chmod(0o666)
    assert "must be root-owned and not group/world writable" in env.run("status")[2]
    copy.chmod(0o644)
    monkeypatch.setattr(helper, "TRUSTED_UID", os.geteuid() + 1)
    assert "must be root-owned and not group/world writable" in env.run("status")[2]


def test_volume_root_and_ledger_dir_must_exist_private_and_are_never_created(env: Env) -> None:
    env.volume.rmdir()
    code, _out, err = env.run("status")
    assert code == 1 and "volume_root must already exist" in err
    assert not env.volume.exists()
    env.volume.mkdir(mode=0o755)
    env.volume.chmod(0o755)
    code, _out, err = env.run("status")
    assert code == 1 and "volume_root must be private and owned by uid" in err
    env.volume.chmod(0o700)
    shutil.rmtree(env.state)
    code, _out, err = env.run("status")
    assert code == 1 and "ledger directory must already exist" in err
    assert not env.state.exists()
    env.state.mkdir(mode=0o750)
    env.state.chmod(0o750)
    assert "ledger directory must be private" in env.run("status")[2]
    env.state.chmod(0o700)
    assert env.run("status")[0] == 0
    assert stat.S_IMODE(env.ledger.stat().st_mode) == 0o600
    assert env.volume_entries() == [helper.VOLUME_MARKER]


def test_ledger_metadata_binds_allowed_root_and_volume_root(env: Env) -> None:
    assert env.run("status")[0] == 0
    other_allowed = env.root / "other-allowed"
    other_allowed.mkdir()
    env.write_config(allowed_root=str(other_allowed))
    assert "ledger was created for a different allowed_root" in env.run("status")[2]
    other_volume = env.root / "other-volumes"
    other_volume.mkdir(mode=0o700)
    env.write_config(volume_root=str(other_volume))
    assert "ledger was created for a different volume_root" in env.run("status")[2]
    env.write_config()
    env.volume.rename(env.root / "volumes-old")
    env.volume.mkdir(mode=0o700)
    assert "volume_root is not the directory this ledger was created for" in env.run(
        "status"
    )[2]


def test_errors_use_the_prefix_exit_1_and_print_nothing_on_stdout(env: Env) -> None:
    code, out, err = env.run("retire", "--token=" + "A" * 43)
    assert (code, out) == (1, "")
    assert err == (
        "crucible-tmpfs-quota-helper: retire token does not identify a known lease\n"
    )
    code, out, err = env.reserve(env.root / "outside", limit=2 * MIB)
    assert (code, out) == (1, "")
    assert err.startswith("crucible-tmpfs-quota-helper: ") and err.count("\n") == 1


# ---------------------------------------------------------------------------
# 8.2 Command semantics with the fake seam
# ---------------------------------------------------------------------------


def test_reserve_prints_exactly_one_token_line_matching_the_caller_pattern(env: Env) -> None:
    code, out, err = env.reserve(env.leased("a"), env.leased("b"))
    assert (code, err) == (0, "")
    assert out.endswith("\n") and out.count("\n") == 1
    assert CALLER_TOKEN_RE.fullmatch(out[:-1])
    KernelQuotaLease(token=out[:-1])
    assert env.row(out[:-1])["state"] == "ACTIVE"


def test_reserve_commits_preparing_before_the_first_effect(env: Env) -> None:
    seen: list[tuple[str, list[str], int]] = []

    def observe(name: str) -> None:
        connection = sqlite3.connect(env.ledger)
        try:
            states = [row[0] for row in connection.execute("SELECT state FROM leases")]
            paths = connection.execute("SELECT COUNT(*) FROM lease_paths").fetchone()[0]
        finally:
            connection.close()
        seen.append((name, states, paths))

    env.fake.on_effect = observe
    env.lease(env.leased("a"), env.leased("b"))
    assert seen[0] == ("mount_tmpfs", ["PREPARING"], 2)
    assert all(states == ["PREPARING"] for _name, states, _paths in seen)


@pytest.mark.parametrize("page_size", [4096, 65536])
def test_reserve_mount_arguments_are_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any, page_size: int
) -> None:
    env = build_env(tmp_path / "p", monkeypatch, capsys, page_size=page_size)
    path = env.leased("a")
    dir_bytes = os.lstat(path).st_blocks * 512
    token = env.lease(path, limit=dir_bytes + 3 * page_size + page_size - 1)
    row = env.row(token)
    mount_call = next(call for call in env.fake.calls if call[0] == "mount_tmpfs")
    assert mount_call == [
        "mount_tmpfs",
        str(env.volume / row["lease_id"]),
        "crucible-tmpfs-" + row["lease_id"],
        3 * page_size,
        INODES,
        helper.MS_NOSUID | helper.MS_NODEV,
        f"size={3 * page_size},nr_inodes={INODES},mode=0700",
    ]
    assert row["size_bytes"] == 3 * page_size
    assert "noexec" not in mount_call[-1]
    tmpfs = next(m for m in env.mounts_of(token) if m["root"] == "/")
    assert "noexec" not in tmpfs["options"] and {"nosuid", "nodev"} <= set(tmpfs["options"])


def test_reserve_refuses_a_limit_below_one_page_and_above_max_lease_bytes(env: Env) -> None:
    path = env.leased("a")
    dir_bytes = os.lstat(path).st_blocks * 512
    code, _out, err = env.reserve(path, limit=dir_bytes + 4095)
    assert code == 1 and "limit-bytes leaves less than one page (4096 bytes)" in err
    code, _out, err = env.reserve(path, limit=dir_bytes + 64 * MIB)
    assert code == 1 and "exceeds max_lease_bytes (67108864)" in err
    assert env.rows() == [] and env.fake.calls == []


def test_reserve_refuses_beyond_max_total_bytes_counting_every_non_terminal_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    charge = _charge()
    env = build_env(
        tmp_path / "b",
        monkeypatch,
        capsys,
        max_lease_bytes=charge,
        max_total_bytes=charge + charge // 2,
    )
    first = env.lease(env.leased("a"))
    for state in ("PREPARING", "ACTIVE", "RELEASING", "RETIRING"):
        env.set_row(first, state=state)
        code, _out, err = env.reserve(env.leased(f"b-{state}"))
        assert code == 1 and "reservation would exceed max_total_bytes" in err, state
    env.drop(first)
    for state in ("RETIRED", "LOST"):
        env.set_row(first, state=state)
        second = env.lease(env.leased(f"c-{state}"))
        env.set_row(second, state="RETIRED")
        env.drop(second)


def test_reserve_refuses_non_empty_directory_with_the_clear_message_and_no_effect(
    env: Env,
) -> None:
    path = env.leased("a")
    (path / "file").write_text("data", encoding="utf-8")
    code, out, err = env.reserve(path, limit=2 * MIB)
    assert (code, out) == (1, "")
    assert f"lease path is not empty: {path}" in err
    assert "reserved before they are populated" in err
    assert env.fake.calls == [] and env.rows() == []
    assert (path / "file").read_text(encoding="utf-8") == "data"


def test_reserve_refuses_missing_file_symlink_component_noncanonical_outside_or_equal_allowed_root(
    env: Env,
) -> None:
    real = env.leased("real")
    (env.allowed / "link").symlink_to(real)
    regular = env.allowed / "file"
    regular.write_text("x", encoding="utf-8")
    outside = env.root / "outside"
    outside.mkdir()
    cases = [
        (env.allowed / "missing", "path does not resolve"),
        (regular, "path is not a directory"),
        (env.allowed / "link", "path must already be canonical"),
        (str(real) + "/.", "path must already be canonical"),
        (str(real) + "//", "path must already be canonical"),
        (outside, "lease path must be a strict descendant of allowed_root"),
        (env.allowed, "lease path must be a strict descendant of allowed_root"),
    ]
    for path, message in cases:
        code, _out, err = env.reserve(path, limit=2 * MIB)
        assert code == 1 and message in err, (path, err)
    code, _out, err = env.run(
        "reserve", "--owner-host", env.fake.state["hostname"], "--owner-pid",
        str(os.getpid()), "--owner-start-token", OWNER_START, "--limit-bytes",
        str(2 * MIB), "--path", "relative/path",
    )
    assert code == 1 and "path must be absolute" in err
    (real / "sub").mkdir()
    code, _out, err = env.reserve(real, real / "sub", limit=2 * MIB)
    assert code == 1 and "duplicate or nested lease paths" in err
    (real / "sub").rmdir()
    assert env.fake.calls == [] and env.rows() == []


def test_reserve_refuses_mount_point_and_mount_inside(env: Env) -> None:
    point = env.leased("x")
    env.fake.add_mount(point=str(point), source="foreign", fake=False)
    code, _out, err = env.reserve(point, limit=2 * MIB)
    assert code == 1 and f"lease path is a mount point: {point}" in err
    outer = env.leased("y")
    inner = outer / "z"
    env.fake.add_mount(point=str(inner), source="foreign", fake=False)
    code, _out, err = env.reserve(outer, limit=2 * MIB)
    assert code == 1
    assert "not empty" in err or f"a mount exists inside lease path: {outer}" in err
    empty_outer = env.leased("w")
    env.fake.add_mount(point=str(empty_outer / "hidden"), source="foreign", fake=False)
    code, _out, err = env.reserve(empty_outer, limit=2 * MIB)
    assert code == 1 and f"a mount exists inside lease path: {empty_outer}" in err
    assert env.rows() == []


def test_reserve_refuses_overlap_with_non_terminal_leases_and_allows_after_retired_or_lost(
    env: Env,
) -> None:
    path = env.leased("p/a")
    token = env.lease(path)
    code, _out, err = env.reserve(path, limit=2 * MIB)
    assert code == 1 and "lease path overlaps lease" in err
    sub = path / "sub"
    sub.mkdir()
    code, _out, err = env.reserve(sub, limit=2 * MIB)
    assert code == 1 and "lease path overlaps lease" in err
    sub.rmdir()
    assert env.run("release", f"--token={token}")[0] == 0
    assert env.run("retire", f"--token={token}")[0] == 0
    second = env.lease(path)
    env.drop(second)
    code, _out, err = env.run("release", f"--token={second}")
    assert code == 1 and "lease is lost" in err
    assert env.row(second)["state"] == "LOST"
    env.lease(path)


def test_reserve_refuses_dead_or_mismatched_owner_and_foreign_host(env: Env) -> None:
    path = env.leased("a")
    code, _out, err = env.reserve(path, host="another-host")
    assert code == 1 and "owner-host must exactly match the local hostname" in err
    code, _out, err = env.reserve(path, start="12ab")
    assert code == 1 and "owner-start-token must be a decimal process token" in err
    code, _out, err = env.reserve(path, start=str(int(OWNER_START) + 1))
    assert code == 1 and "owner PID/start token is not currently alive" in err
    env.fake.state["dead_pids"].append(os.getpid())
    code, _out, err = env.reserve(path)
    assert code == 1 and "owner PID/start token is not currently alive" in err
    assert env.rows() == [] and env.fake.calls == []


def test_all_paths_of_one_lease_share_one_tmpfs(env: Env) -> None:
    paths = [env.leased(name) for name in ("a", "b", "c")]
    token = env.lease(*paths)
    mounts = env.mounts_of(token)
    tmpfs = [m for m in mounts if m["root"] == "/"]
    binds = [m for m in mounts if m["root"] != "/"]
    assert len(tmpfs) == 1
    assert [(m["point"], m["root"]) for m in binds] == [
        (str(path), f"/p{index}") for index, path in enumerate(paths)
    ]
    assert {m["device"] for m in mounts} == {tmpfs[0]["device"]}
    numbers = {
        (info.f_blocks, info.f_files)
        for info in (env.fake.statvfs(str(path)) for path in paths)
    }
    assert numbers == {(MIB // 4096, INODES)}


def test_covering_directory_takes_owner_group_and_mode_of_the_covered_directory(
    env: Env,
) -> None:
    first = env.leased("a", mode=0o750)
    second = env.leased("b", mode=0o711)
    token = env.lease(first, second)
    lease_id = env.row(token)["lease_id"]
    chowns = [call for call in env.fake.calls if call[0] == "chown"]
    for index, path in enumerate((first, second)):
        info = path.stat()
        assert chowns[index] == [
            "chown", str(env.volume / lease_id / f"p{index}"), info.st_uid, info.st_gid
        ]
        covering = env.volume / lease_id / f"p{index}"
        assert stat.S_IMODE(covering.stat().st_mode) == stat.S_IMODE(info.st_mode)


@pytest.mark.parametrize(
    "tamper, recognised",
    [
        ({"size_k": 1}, True),
        ({"nr_inodes": 7}, True),
        ({"statvfs_files": 5}, True),
        ({"noexec": True}, True),
        ({"fstype": "ramfs"}, False),
    ],
)
def test_readback_mismatch_in_size_inodes_type_or_options_fails_and_unwinds(
    env: Env, tamper: dict[str, Any], recognised: bool
) -> None:
    env.fake.state["tamper"] = tamper
    code, out, err = env.reserve(env.leased("a"))
    assert (code, out) == (1, "")
    assert "read-back mismatch" in err
    (row,) = env.rows()
    if recognised:
        assert row["state"] == "RETIRED"
        assert env.fake.lease_mounts() == []
        assert env.volume_entries() == [helper.VOLUME_MARKER]
    else:
        # A mount whose type differs is not recognised as the helper's own;
        # it is never unmounted and the lease stays counted.
        assert row["state"] == "RETIRING"
        assert "cleanup incomplete, reconcile will finish it" in err
        assert len(env.fake.lease_mounts()) == 1


def test_missing_nosuid_on_bind_is_restricted_once_then_refused(env: Env) -> None:
    env.fake.state["tamper"] = {"bind_drop_nosuid": True}
    token = env.lease(env.leased("a"))
    remounts = [call for call in env.fake.calls if call[0] == "remount_bind_restrict"]
    assert remounts == [["remount_bind_restrict", str(env.allowed / "a")]]
    bind = next(m for m in env.mounts_of(token) if m["root"] != "/")
    assert {"nosuid", "nodev"} <= set(bind["options"])
    env.fake.state["tamper"] = {"bind_drop_nosuid": True, "remount_ineffective": True}
    code, _out, err = env.reserve(env.leased("b"))
    assert code == 1 and f"bind mount read-back mismatch for {env.allowed / 'b'}: options" in err
    assert env.rows()[-1]["state"] == "RETIRED"


def test_reserve_unwind_failure_leaves_retiring_for_reconcile(env: Env) -> None:
    env.fake.state["faults"] = [
        {"method": "bind_mount", "nth": 2, "errno": errno.EIO},
        {"method": "unmount_at", "nth": 1, "errno": errno.EBUSY},
    ]
    code, _out, err = env.reserve(env.leased("a"), env.leased("b"))
    assert code == 1
    assert f"mount failed for {env.allowed / 'b'}" in err
    assert "cleanup incomplete, reconcile will finish it" in err
    (row,) = env.rows()
    assert row["state"] == "RETIRING"
    env.fake.state["faults"] = []
    assert env.run("reconcile", "--owner-host", env.fake.state["hostname"]) == (0, "", "")
    assert env.rows()[0]["state"] == "RETIRED"
    assert env.fake.lease_mounts() == []


def test_path_swapped_after_validation_is_refused_before_bind(env: Env) -> None:
    path = env.leased("a")

    def swap(name: str) -> None:
        if name == "mount_tmpfs":
            path.rename(env.allowed / "a-old")
            path.mkdir()

    env.fake.on_effect = swap
    code, _out, err = env.reserve(path)
    assert code == 1 and f"lease path changed before it was covered: {path}" in err
    assert not [call for call in env.fake.calls if call[0] == "bind_mount"]
    assert env.rows()[0]["state"] == "RETIRED"
    assert env.fake.lease_mounts() == []


def test_release_keeps_mounts_and_data_and_is_idempotent(env: Env) -> None:
    path = env.leased("a")
    token = env.lease(path)
    (path / "result.txt").write_text("kept", encoding="utf-8")
    before = [dict(m) for m in env.mounts_of(token)]
    calls = len(env.fake.calls)
    assert env.run("release", f"--token={token}") == (0, "", "")
    if not token.startswith("-"):
        assert env.run("release", "--token", token) == (0, "", "")
    assert env.run("release", f"--token={token}") == (0, "", "")
    assert env.row(token)["state"] == "RELEASING"
    assert env.mounts_of(token) == before
    assert len(env.fake.calls) == calls
    assert (path / "result.txt").read_text(encoding="utf-8") == "kept"


def test_release_unknown_or_malformed_token_is_a_silent_success(env: Env) -> None:
    for token in ("A" * 43, "short", "-" + "B" * 42, "x" * 300):
        assert env.run("release", f"--token={token}") == (0, "", "")


def test_release_marks_lost_when_a_mount_vanished_and_fails(env: Env) -> None:
    token = env.lease(env.leased("a"), env.leased("b"))
    env.drop(token)
    code, out, err = env.run("release", f"--token={token}")
    assert (code, out) == (1, "")
    assert "lease is lost: mount missing" in err
    row = env.row(token)
    assert row["state"] == "LOST" and row["lost_reason"].startswith("mount missing")
    assert env.volume_entries() == [helper.VOLUME_MARKER]
    assert not [call for call in env.fake.calls if call[0] == "mount_tmpfs"][1:]


def test_retire_before_release_is_refused(env: Env) -> None:
    token = env.lease(env.leased("a"))
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and "lease must be released before retirement" in err
    assert env.row(token)["state"] == "ACTIVE"
    env.set_row(token, state="PREPARING")
    assert "lease was never activated" in env.run("retire", f"--token={token}")[2]
    assert "lease was never activated" in env.run("release", f"--token={token}")[2]


def test_retire_unmounts_binds_then_tmpfs_removes_volume_dir_and_commits_retired(
    env: Env,
) -> None:
    first, second = env.leased("a"), env.leased("b")
    token = env.lease(first, second)
    lease_id = env.row(token)["lease_id"]
    assert env.run("release", f"--token={token}")[0] == 0
    assert env.run("retire", f"--token={token}") == (0, "", "")
    unmounts = [call[1] for call in env.fake.calls if call[0] == "unmount"]
    assert unmounts == [str(second), str(first), str(env.volume / lease_id)]
    assert env.row(token)["state"] == "RETIRED"
    assert env.fake.lease_mounts() == []
    assert env.volume_entries() == [helper.VOLUME_MARKER]
    assert first.is_dir() and second.is_dir()


def test_retire_succeeds_with_contents_present_and_with_contents_already_removed(
    env: Env,
) -> None:
    full, emptied = env.leased("full"), env.leased("emptied")
    first = env.lease(full)
    second = env.lease(emptied)
    (full / "f").write_text("x", encoding="utf-8")
    (emptied / "g").write_text("y", encoding="utf-8")
    (emptied / "g").unlink()
    for token in (first, second):
        assert env.run("release", f"--token={token}")[0] == 0
        assert env.run("retire", f"--token={token}") == (0, "", "")
    assert not (full / "f").exists()
    assert [row["state"] for row in env.rows()] == ["RETIRED", "RETIRED"]


def test_retire_busy_path_defers_in_retiring_and_a_repeat_finishes(env: Env) -> None:
    path = env.leased("a")
    token = env.lease(path)
    env.run("release", f"--token={token}")
    env.fake.state["busy"] = [str(path)]
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and f"leased path is busy: a process has its working directory or an open file there: {path}" in err
    assert env.row(token)["state"] == "RETIRING"
    env.fake.state["busy"] = []
    assert env.run("retire", f"--token={token}") == (0, "", "")
    assert env.row(token)["state"] == "RETIRED"


def test_retire_refuses_while_another_namespace_holds_the_tmpfs_then_finishes(
    env: Env,
) -> None:
    token = env.lease(env.leased("a"))
    env.run("release", f"--token={token}")
    env.fake.add_proc(CONTAINER_PID, mounts=[_holder_mount(env, token)])
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1
    assert f"is still mounted in another mount namespace (pid {CONTAINER_PID})" in err
    assert "stop and remove the containers that use it" in err
    assert env.row(token)["state"] == "RETIRING"
    del env.fake.state["procs"][str(CONTAINER_PID)]
    assert env.run("retire", f"--token={token}") == (0, "", "")


def test_retire_refuses_unreadable_process_mount_table_and_skips_vanished_process(
    env: Env,
) -> None:
    token = env.lease(env.leased("a"))
    env.run("release", f"--token={token}")
    env.fake.add_proc(CONTAINER_PID, error="EACCES")
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and f"cannot read mount table of pid {CONTAINER_PID}" in err
    env.fake.add_proc(CONTAINER_PID, vanished="mountinfo")
    env.fake.add_proc(CONTAINER_PID + 1, vanished="namespace")
    assert env.run("retire", f"--token={token}") == (0, "", "")


def test_a_process_unreadable_for_a_moment_does_not_stop_a_command(env: Env) -> None:
    # A process that enters this environment from outside (the cluster's own
    # exec or probe) is listed before it has joined the user namespace, and
    # for that moment even root may not read its mount namespace (measured
    # on a cluster host: one reserve in about thirty failed this way).
    env.fake.add_proc(CONTAINER_PID, ns=OWN_NS, namespace_refusals=2)

    token = env.lease(env.leased("a"))

    assert env.row(token)["state"] == "ACTIVE"
    assert len(env.fake.state.get("pauses", [])) == 2
    assert all(0 < seconds <= 1 for seconds in env.fake.state["pauses"])


def test_a_process_that_stays_unreadable_stops_the_command(env: Env) -> None:
    path = env.leased("a")
    env.fake.add_proc(CONTAINER_PID, namespace_refusals=-1)
    calls = len(env.fake.calls)

    code, out, err = env.reserve(path)

    assert code == 1 and out == ""
    assert f"cannot read mount namespace of pid {CONTAINER_PID}" in err
    assert len(env.fake.calls) == calls
    assert env.rows() == []
    # It was looked at more than once, and the waiting is bounded.
    pauses = env.fake.state.get("pauses", [])
    assert 1 <= len(pauses) <= 20 and sum(pauses) <= 5


def test_a_process_that_stays_unreadable_is_waited_for_once_per_command(
    env: Env,
) -> None:
    # Reconcile looks at the processes again for every lease it finishes; a
    # process that stays unreadable must not make it wait once per lease.
    tokens = [env.lease(env.leased(name)) for name in ("a", "b", "c", "d")]
    for token in tokens:
        env.run("release", f"--token={token}")
    env.fake.add_proc(CONTAINER_PID, namespace_refusals=-1)
    env.fake.state["pauses"] = []

    code, _out, err = env.run("reconcile", "--owner-host", env.fake.state["hostname"])

    assert code == 1
    assert f"cannot read mount namespace of pid {CONTAINER_PID}" in err
    pauses = env.fake.state["pauses"]
    assert helper.PROCESS_SCAN_RETRIES <= 20
    assert 1 <= len(pauses) <= helper.PROCESS_SCAN_RETRIES and sum(pauses) <= 5


def test_a_process_name_unreadable_for_a_moment_does_not_stop_a_command(
    env: Env,
) -> None:
    env.fake.add_proc(CONTAINER_PID, ns=OWN_NS)
    env.fake.state["procs"][str(CONTAINER_PID)]["comm_refusals"] = 2

    token = env.lease(env.leased("a"))

    assert env.row(token)["state"] == "ACTIVE"
    assert len(env.fake.state.get("pauses", [])) == 2


def test_a_process_name_that_stays_unreadable_stops_the_command_typed(
    env: Env,
) -> None:
    path = env.leased("a")
    env.fake.add_proc(CONTAINER_PID)
    env.fake.state["procs"][str(CONTAINER_PID)]["comm_refusals"] = -1

    code, out, err = env.reserve(path)

    assert code == 1 and out == ""
    assert f"cannot read name of pid {CONTAINER_PID}" in err
    assert "unexpected error" not in err
    assert env.rows() == []


def test_retire_never_unmounts_a_foreign_mount_on_top_or_inside(env: Env) -> None:
    path = env.leased("a")
    token = env.lease(path)
    env.run("release", f"--token={token}")
    bind = next(m for m in env.mounts_of(token) if m["root"] != "/")
    top = env.fake.add_mount(point=str(path), source="foreign", parent=bind["id"], fake=False)
    calls = len(env.fake.calls)
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and f"a foreign mount covers leased path {path}" in err
    assert len(env.fake.calls) == calls
    env.fake.remove_mount(top)
    inner = env.fake.add_mount(point=str(path / "inner"), source="foreign", fake=False)
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and f"a mount exists inside leased path {path}" in err
    assert len(env.fake.calls) == calls
    assert inner in env.fake.mounts


def test_retire_identity_mismatch_is_refused_without_effect(env: Env) -> None:
    path = env.leased("a")
    token = env.lease(path)
    env.run("release", f"--token={token}")
    bind = next(m for m in env.mounts_of(token) if m["root"] != "/")
    calls = len(env.fake.calls)
    original_device = bind["device"]
    bind["device"] = "0:999"
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and "mount identity mismatch for lease" in err
    bind["device"] = original_device
    bind["root"] = "/p7"
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and "mount identity mismatch for lease" in err
    assert len(env.fake.calls) == calls
    assert env.row(token)["state"] in {"RELEASING", "RETIRING"}


def test_retire_of_retired_lease_reverifies_and_has_no_effect(env: Env) -> None:
    token = env.lease(env.leased("a"))
    env.run("release", f"--token={token}")
    assert env.run("retire", f"--token={token}") == (0, "", "")
    calls = len(env.fake.calls)
    assert env.run("retire", f"--token={token}") == (0, "", "")
    assert len(env.fake.calls) == calls
    assert env.row(token)["state"] == "RETIRED"


def test_retire_of_lost_lease_fails(env: Env) -> None:
    token = env.lease(env.leased("a"))
    env.drop(token)
    env.run("release", f"--token={token}")
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and "lease is lost: mount missing" in err


def test_retire_unknown_or_malformed_token_fails(env: Env) -> None:
    code, _out, err = env.run("retire", "--token=short")
    assert code == 1 and "retire token does not match the exact shape" in err
    code, _out, err = env.run("retire", "--token=" + "Z" * 43)
    assert code == 1 and "retire token does not identify a known lease" in err


def test_unmount_never_uses_detach_or_force(tmp_path: Path) -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for forbidden in ("MNT_DETACH", "MNT_FORCE", '"-l"', '"-f"', "subprocess", "shutil"):
        assert forbidden not in source, forbidden
    recorded: list[tuple[bytes, int]] = []

    class Libc:
        @staticmethod
        def umount2(target: bytes, flags: int) -> int:
            recorded.append((target, flags))
            return 0

    system = helper.LinuxSystem()
    system._libc = Libc()  # type: ignore[assignment]
    before = os.getcwd()
    parent = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        system.unmount_at(parent, "child")
    finally:
        os.close(parent)
    assert recorded == [(b"child", helper.UMOUNT_NOFOLLOW)]
    assert os.getcwd() == before
    with pytest.raises(OSError):
        system.unmount_at(0, "a/b")


def test_only_paths_under_volume_root_are_ever_removed(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    removed: list[str] = []

    def record_rmdir(path: Any, *, dir_fd: int | None = None) -> None:
        full = os.fsdecode(path)
        if dir_fd is not None:
            full = _fd_path(dir_fd).rstrip("/") + "/" + full
        removed.append(full)
        _REAL_RMDIR(path, dir_fd=dir_fd)

    def record_rmtree(path: Any, *args: Any, **kwargs: Any) -> None:
        removed.append(os.fsdecode(path))
        raise AssertionError("the helper must never remove a tree")

    monkeypatch.setattr(os, "rmdir", record_rmdir)
    monkeypatch.setattr(shutil, "rmtree", record_rmtree)
    token = env.lease(env.leased("a"), env.leased("b"))
    env.run("release", f"--token={token}")
    env.fake.state["busy"] = [str(env.allowed / "a")]
    env.run("retire", f"--token={token}")
    env.fake.state["busy"] = []
    env.run("retire", f"--token={token}")
    env.fake.state["tamper"] = {"noexec": True}
    env.reserve(env.leased("c"))
    env.fake.state["tamper"] = {}
    lost = env.lease(env.leased("d"))
    env.drop(lost)
    env.run("release", f"--token={lost}")
    assert removed
    assert all(_within(path, str(env.volume)) and path != str(env.volume) for path in removed)


def test_reconcile_keeps_live_owner_leases_untouched(env: Env) -> None:
    active = env.lease(env.leased("a"))
    path = env.leased("b")
    releasing = env.lease(path)
    (path / "keep").write_text("x", encoding="utf-8")
    env.run("release", f"--token={releasing}")
    calls = len(env.fake.calls)
    assert env.run("reconcile", "--owner-host", env.fake.state["hostname"]) == (0, "", "")
    assert len(env.fake.calls) == calls
    assert [env.row(active)["state"], env.row(releasing)["state"]] == ["ACTIVE", "RELEASING"]
    assert (path / "keep").exists()


def test_reconcile_collects_an_empty_releasing_lease_of_a_live_owner_and_retire_then_succeeds(
    env: Env,
) -> None:
    path = env.leased("a")
    token = env.lease(path)
    (path / "f").write_text("x", encoding="utf-8")
    env.run("release", f"--token={token}")
    (path / "f").unlink()
    env.fake.add_proc(CONTAINER_PID, mounts=[_holder_mount(env, token)])
    host = env.fake.state["hostname"]
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    assert env.row(token)["state"] == "RELEASING"
    del env.fake.state["procs"][str(CONTAINER_PID)]
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    assert env.row(token)["state"] == "RETIRED"
    assert env.fake.lease_mounts() == []
    assert env.run("retire", f"--token={token}") == (0, "", "")


def test_reconcile_collects_dead_owner_active_and_releasing_leases(env: Env) -> None:
    active = env.lease(env.leased("a"))
    path = env.leased("b")
    releasing = env.lease(path)
    (path / "data").write_text("x", encoding="utf-8")
    env.run("release", f"--token={releasing}")
    env.fake.state["dead_pids"].append(os.getpid())
    assert env.run("reconcile", "--owner-host", env.fake.state["hostname"]) == (0, "", "")
    assert [env.row(active)["state"], env.row(releasing)["state"]] == ["RETIRED", "RETIRED"]
    assert env.fake.lease_mounts() == []


def test_reconcile_finishes_abandoned_preparing_regardless_of_owner(env: Env) -> None:
    env.fake.state["kill"] = {"index": 0, "phase": "after"}
    with pytest.raises(SimulatedKill):
        env.reserve(env.leased("a"))
    (row,) = env.rows()
    assert row["state"] == "PREPARING" and len(env.fake.lease_mounts()) == 1
    assert env.run("reconcile", "--owner-host", env.fake.state["hostname"]) == (0, "", "")
    assert env.rows()[0]["state"] == "RETIRED"
    assert env.fake.lease_mounts() == []
    assert env.volume_entries() == [helper.VOLUME_MARKER]


def test_reconcile_marks_live_owner_lease_with_missing_mount_lost(env: Env) -> None:
    token = env.lease(env.leased("a"))
    env.drop(token)
    assert env.run("reconcile", "--owner-host", env.fake.state["hostname"]) == (0, "", "")
    row = env.row(token)
    assert row["state"] == "LOST" and row["lost_reason"].startswith("mount missing")


def test_reconcile_marks_lost_when_the_recorded_namespace_is_gone_and_refuses_when_it_lives(
    env: Env,
) -> None:
    host = env.fake.state["hostname"]
    gone = env.lease(env.leased("a"))
    env.drop(gone)
    env.set_row(gone, mount_namespace="mnt:[777]")
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    row = env.row(gone)
    assert row["state"] == "LOST"
    assert row["lost_reason"] == "mount namespace gone: host or container restart"
    alive = env.lease(env.leased("b"))
    env.set_row(alive, mount_namespace="mnt:[778]")
    # The recorded namespace still exists and still holds the lease's mounts.
    env.fake.add_proc(
        CONTAINER_PID,
        ns="mnt:[778]",
        mounts=[{k: v for k, v in m.items() if k != "fake"} for m in env.mounts_of(alive)],
    )
    code, _out, err = env.run("reconcile", "--owner-host", host)
    assert code == 1
    assert "belongs to mount namespace mnt:[778], which still exists" in err
    assert env.row(alive)["state"] == "ACTIVE"


def test_reconcile_defers_busy_or_still_held_leases_without_failing(env: Env) -> None:
    busy_path = env.leased("a")
    busy = env.lease(busy_path)
    held = env.lease(env.leased("b"))
    env.fake.add_proc(CONTAINER_PID, mounts=[_holder_mount(env, held)])
    env.fake.state["busy"] = [str(busy_path)]
    env.fake.state["dead_pids"].append(os.getpid())
    assert env.run("reconcile", "--owner-host", env.fake.state["hostname"]) == (0, "", "")
    assert env.row(busy)["state"] == "RETIRING"
    assert "busy" in env.row(busy)["last_error"]
    assert env.row(held)["state"] == "RETIRING"
    assert "still mounted in another mount namespace" in env.row(held)["last_error"]


def test_reconcile_reports_mismatch_failure_after_processing_other_rows(env: Env) -> None:
    path = env.leased("a")
    broken = env.lease(path)
    collected = env.lease(env.leased("b"))
    bind = next(m for m in env.mounts_of(broken) if m["root"] != "/")
    env.fake.add_mount(point=str(path), source="foreign", parent=bind["id"], fake=False)
    env.fake.state["dead_pids"].append(os.getpid())
    code, out, err = env.run("reconcile", "--owner-host", env.fake.state["hostname"])
    assert (code, out) == (1, "")
    broken_id = env.row(broken)["lease_id"][:8]
    assert f"reconciliation cleanup failed: {broken_id}: a foreign mount covers" in err
    assert env.row(collected)["state"] == "RETIRED"


def test_reconcile_release_retire_print_nothing(env: Env) -> None:
    host = env.fake.state["hostname"]
    token = env.lease(env.leased("a"))
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    assert env.run("release", f"--token={token}") == (0, "", "")
    assert env.run("retire", f"--token={token}") == (0, "", "")
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    code, out, err = env.run("reconcile", "--owner-host", "other")
    assert code == 1 and out == "" and "owner-host must exactly match" in err


def test_probe_prints_one_json_line_and_makes_no_mount(env: Env) -> None:
    code, out, err = env.run("probe")
    assert (code, err) == (0, "")
    assert out.endswith("\n") and out.count("\n") == 1
    payload = json.loads(out)
    assert payload["ok"] is True and payload["backend"] == "tmpfs"
    assert payload["committed_bytes"] == 0 and payload["page_size"] == 4096
    assert out.strip() == json.dumps(payload, sort_keys=True)
    assert env.fake.calls == [] and env.fake.lease_mounts() == []


def test_status_is_indented_json_without_tokens_and_changes_nothing(env: Env) -> None:
    token = env.lease(env.leased("a"))
    lost = env.lease(env.leased("b"))
    env.drop(lost)
    before = env.rows()
    code, out, err = env.run("status")
    assert (code, err) == (0, "")
    assert token not in out and lost not in out
    payload = json.loads(out)
    assert out == json.dumps(payload, indent=2, sort_keys=True) + "\n"
    assert [lease["mounts_present"] for lease in payload["leases"]] == [True, False]
    assert payload["leases"][0]["paths"] == [str(env.allowed / "a")]
    assert env.rows() == before


def _crash_env(base: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> Env:
    return build_env(base, monkeypatch, capsys)


def _assert_no_orphan_mount(env: Env) -> None:
    sources = {row["source"] for row in env.rows()}
    for mount in env.fake.lease_mounts():
        assert mount["source"] in sources


def _assert_settled(env: Env) -> None:
    assert env.fake.lease_mounts() == []
    assert {row["state"] for row in env.rows()} <= {"RETIRED"}
    assert env.volume_entries() == [helper.VOLUME_MARKER]


@pytest.mark.parametrize("command", ["reserve", "release", "retire", "reconcile"])
@pytest.mark.parametrize("phase", ["before", "after"])
def test_crash_between_every_pair_of_effects_is_finished_by_reconcile_or_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any, command: str, phase: str
) -> None:
    index = 0
    while True:
        env = _crash_env(tmp_path / f"{command}-{phase}-{index}", monkeypatch, capsys)
        host = env.fake.state["hostname"]
        token = None
        if command != "reserve":
            token = env.lease(env.leased("a"), env.leased("b"))
            if command == "retire":
                env.run("release", f"--token={token}")
            if command == "reconcile":
                env.fake.state["dead_pids"].append(os.getpid())
        start = env.fake.state["effects"]
        env.fake.state["kill"] = {"index": start + index, "phase": phase}
        try:
            if command == "reserve":
                env.reserve(env.leased("a"), env.leased("b"))
            elif command == "release":
                env.run("release", f"--token={token}")
            elif command == "retire":
                env.run("retire", f"--token={token}")
            else:
                env.run("reconcile", "--owner-host", host)
        except SimulatedKill:
            killed = True
        else:
            killed = False
        env.fake.state["kill"] = None
        _assert_no_orphan_mount(env)
        if not killed:
            break
        for row in env.rows():
            if row["state"] in {"ACTIVE", "RELEASING"}:
                assert len(env.mounts_of(row["token"])) == 3
        if command == "retire":
            assert env.run("retire", f"--token={token}") == (0, "", "")
        else:
            env.fake.state["dead_pids"].append(os.getpid())
            assert env.run("reconcile", "--owner-host", host) == (0, "", "")
        _assert_settled(env)
        index += 1
    if command == "release":
        assert index == 0
    else:
        assert index >= 3


def test_ledger_lock_serialises_commands(tmp_path: Path) -> None:
    proto = ProtocolEnv.create(tmp_path)
    assert proto.helper_process("status").wait(timeout=60) == 0
    lock = os.open(str(proto.ledger) + ".lock", os.O_RDWR)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        process = proto.helper_process("status")
        try:
            with pytest.raises(subprocess.TimeoutExpired):
                process.wait(timeout=3)
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)
        assert process.wait(timeout=60) == 0
    finally:
        os.close(lock)


# ---------------------------------------------------------------------------
# Budget, loss, propagation and descriptor rules
# ---------------------------------------------------------------------------


def test_tmpfs_size_subtracts_the_covered_directories_blocks(env: Env) -> None:
    paths = [env.leased("a"), env.leased("b")]
    baseline = sum(os.lstat(path).st_blocks * 512 for path in paths)
    limit = 5 * MIB + 100
    token = env.lease(*paths, limit=baseline + limit)
    row = env.row(token)
    assert row["size_bytes"] == (limit // 4096) * 4096
    connection = sqlite3.connect(env.ledger)
    try:
        recorded = [r[0] for r in connection.execute("SELECT dir_bytes FROM lease_paths")]
    finally:
        connection.close()
    assert recorded == [os.lstat(path).st_blocks * 512 for path in paths]


def test_holder_scan_matches_by_source_only_and_ignores_a_reused_device_number(
    env: Env,
) -> None:
    token = env.lease(env.leased("a"))
    env.run("release", f"--token={token}")
    device = env.mounts_of(token)[0]["device"]
    reused = dict(_holder_mount(env, token), source="tmpfs", root="/")
    reused["device"] = device
    env.fake.add_proc(CONTAINER_PID, mounts=[reused])
    holder = dict(_holder_mount(env, token), device="0:4999")
    env.fake.add_proc(CONTAINER_PID + 1, ns="mnt:[4026533000]", mounts=[holder])
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and f"(pid {CONTAINER_PID + 1})" in err
    del env.fake.state["procs"][str(CONTAINER_PID + 1)]
    assert env.run("retire", f"--token={token}") == (0, "", "")


def test_dead_owner_lease_with_a_vanished_mount_ends_lost_not_retired(env: Env) -> None:
    token = env.lease(env.leased("a"))
    env.drop(token)
    env.fake.state["dead_pids"].append(os.getpid())
    assert env.run("reconcile", "--owner-host", env.fake.state["hostname"]) == (0, "", "")
    assert env.row(token)["state"] == "LOST"


def test_process_tables_are_read_once_per_namespace_and_reconcile_cleanups_are_capped(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(helper, "MAX_CLEANUPS_PER_RECONCILE", 2)
    tokens = [env.lease(env.leased(name)) for name in ("a", "b", "c")]
    for pid in range(6000, 6005):
        env.fake.add_proc(pid, ns="mnt:[4026534000]")
    env.fake.state["dead_pids"].append(os.getpid())
    env.fake.state["mountinfo_reads"] = []
    host = env.fake.state["hostname"]
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    states = [env.row(token)["state"] for token in tokens]
    assert states == ["RETIRED", "RETIRED", "ACTIVE"]
    reads = env.fake.state["mountinfo_reads"]
    assert set(reads) == {6000}
    assert len(reads) <= 2 * (3 + 1)
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    assert env.row(tokens[2])["state"] == "RETIRED"


def test_partly_missing_lease_stays_counted_until_nothing_with_its_source_remains(
    env: Env,
) -> None:
    host = env.fake.state["hostname"]
    first = env.leased("a")
    moved = env.lease(first, env.leased("b"))
    bind = next(m for m in env.mounts_of(moved) if m["point"] == str(first))
    bind["point"] = str(env.allowed / "renamed")
    code, _out, err = env.run("release", f"--token={moved}")
    assert code == 1 and "lease is lost" in err
    row = env.row(moved)
    assert row["state"] == "RETIRING" and row["lost_reason"].startswith("mount missing")
    code, _out, err = env.run("reconcile", "--owner-host", host)
    assert code == 1 and "not an expected mount point" in err
    assert bind in env.fake.mounts
    payload = json.loads(env.run("status")[1])
    assert payload["committed_bytes"] >= _charge()

    tmpfs_gone = env.lease(env.leased("c"))
    env.run("release", f"--token={tmpfs_gone}")
    tmpfs = next(m for m in env.mounts_of(tmpfs_gone) if m["root"] == "/")
    env.fake.drop_mount(tmpfs)
    code, _out, err = env.run("retire", f"--token={tmpfs_gone}")
    assert code == 1 and "lease is lost: mount missing" in err
    assert env.row(tmpfs_gone)["state"] == "LOST"
    assert env.mounts_of(tmpfs_gone) == []

    replaced_path = env.leased("d")
    replaced = env.lease(replaced_path)
    replaced_bind = next(m for m in env.mounts_of(replaced) if m["root"] != "/")
    env.fake.remove_mount(replaced_bind)
    env.fake.add_mount(point=str(replaced_path), source="other", fake=False)
    code, _out, err = env.run("release", f"--token={replaced}")
    assert code == 1 and "lease is lost" in err
    assert env.row(replaced)["state"] == "RETIRING"


def test_gone_namespace_with_a_holder_stays_retiring_and_counted(env: Env) -> None:
    host = env.fake.state["hostname"]
    token = env.lease(env.leased("a"))
    holder = _holder_mount(env, token)
    env.drop(token)
    env.set_row(token, mount_namespace="mnt:[777]")
    env.fake.add_proc(CONTAINER_PID, mounts=[holder])
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    row = env.row(token)
    assert row["state"] == "RETIRING"
    assert row["lost_reason"] == "mount namespace gone: host or container restart"
    assert json.loads(env.run("status")[1])["committed_bytes"] == _charge()
    del env.fake.state["procs"][str(CONTAINER_PID)]
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    assert env.row(token)["state"] == "LOST"


def test_reserve_refuses_a_path_inside_another_mount_or_device(env: Env) -> None:
    host_path = env.leased("m")
    (host_path / "sub").mkdir()
    env.fake.add_mount(point=str(host_path), source="crucible-tmpfs-" + "0" * 32, root="/p0")
    code, _out, err = env.reserve(host_path / "sub", limit=2 * MIB)
    assert code == 1 and f"lease path lies inside another mount: {host_path / 'sub'}" in err
    original = helper.SYSTEM.stat_identity
    other = env.leased("n")

    def different_device(target: Any) -> tuple[int, int]:
        identity = original(target)
        if target == str(other):
            return identity[0] + 1, identity[1]
        return identity

    env.fake.stat_identity = different_device  # type: ignore[method-assign]
    code, _out, err = env.reserve(other, limit=2 * MIB)
    assert code == 1 and f"lease path is a mount point: {other}" in err


def test_volume_root_and_leased_paths_are_used_through_descriptors(env: Env) -> None:
    real = env.allowed / "real"
    (real / "x").mkdir(parents=True)
    (env.allowed / "link").symlink_to(real)
    descriptor = os.open(env.allowed, os.O_RDONLY | os.O_DIRECTORY)
    try:
        with pytest.raises(helper.HelperError, match="symlink path component is forbidden"):
            helper._open_below(descriptor, str(env.allowed), "link/x")
    finally:
        os.close(descriptor)
    token = env.lease(env.leased("a"))
    env.run("release", f"--token={token}")
    env.run("retire", f"--token={token}")
    assert [call for call in env.fake.calls if call[0] == "unmount"]
    link_volume = env.root / "volume-link"
    link_volume.symlink_to(env.volume)
    env.write_config(volume_root=str(link_volume))
    code, _out, err = env.run("status")
    assert code == 1 and "symlink path component is forbidden" in err


def test_shared_volume_root_mount_is_refused_and_propagation_fields_are_checked(
    env: Env,
) -> None:
    env.fake.mounts[0]["propagation"] = ["shared:1"]
    code, _out, err = env.run("probe")
    assert code == 1 and "volume_root lies on a shared mount" in err
    code, _out, err = env.reserve(env.leased("a"))
    assert code == 1 and "volume_root lies on a shared mount" in err
    env.fake.mounts[0]["propagation"] = []
    env.fake.state["tamper"] = {"tmpfs_propagation": ["master:3"]}
    code, _out, err = env.reserve(env.leased("b"))
    assert code == 1 and "tmpfs read-back mismatch: propagation" in err
    env.fake.state["tamper"] = {"bind_propagation": ["master:4"]}
    code, _out, err = env.reserve(env.leased("c"))
    assert code == 1 and "propagation" in err
    env.fake.state["tamper"] = {}
    allowed_mount = env.fake.add_mount(
        point=str(env.allowed), source="/dev/shared", fstype="ext4",
        propagation=("shared:7",), fake=False,
    )
    token = env.lease(env.leased("d"))
    bind = next(m for m in env.mounts_of(token) if m["root"] != "/")
    assert any(item.startswith("shared:") for item in bind["propagation"])
    assert allowed_mount in env.fake.mounts


def test_budget_counts_unknown_tmpfs_mounts_and_reconcile_reports_them(env: Env) -> None:
    stranger = env.root / "stranger"
    stranger.mkdir()
    env.fake.add_mount(
        point=str(stranger),
        source="crucible-tmpfs-" + "f" * 32,
        super_options=("rw", f"size={255 * 1024}k", "nr_inodes=1000"),
    )
    code, _out, err = env.reserve(env.leased("a"))
    assert code == 1 and "reservation would exceed max_total_bytes" in err
    code, _out, err = env.run("reconcile", "--owner-host", env.fake.state["hostname"])
    assert code == 1 and "is not a live lease of this ledger; it is never unmounted" in err
    assert not [call for call in env.fake.calls if call[0] == "unmount"]
    marker = env.volume / helper.VOLUME_MARKER
    marker.chmod(0o600)
    marker.write_text("e" * 32 + "\n", encoding="utf-8")
    assert "volume_root belongs to another ledger" in env.run("status")[2]


def test_failed_post_commit_verification_returns_the_lease_to_retiring(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = env.lease(env.leased("a"))
    env.run("release", f"--token={token}")
    original = helper.Helper._verify_gone
    calls = {"count": 0}

    def flaky(self: Any, lease: Any) -> None:
        calls["count"] += 1
        if calls["count"] == 2:
            raise helper.HelperError("durable RETIRED state verification failed")
        original(self, lease)

    monkeypatch.setattr(helper.Helper, "_verify_gone", flaky)
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and "durable RETIRED state verification failed" in err
    assert env.row(token)["state"] == "RETIRING"
    monkeypatch.setattr(helper.Helper, "_verify_gone", original)
    assert env.run("retire", f"--token={token}") == (0, "", "")
    env.fake.add_proc(CONTAINER_PID, mounts=[{**_holder_template(), "source": env.row(token)["source"]}])
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and "still mounted in another mount namespace" in err
    assert env.row(token)["state"] == "RETIRING"
    del env.fake.state["procs"][str(CONTAINER_PID)]
    assert env.run("retire", f"--token={token}") == (0, "", "")


def _holder_template() -> dict[str, Any]:
    return {
        "id": 9001,
        "parent": 9000,
        "device": "0:77",
        "root": "/p0",
        "point": "/w",
        "options": ["rw", "nosuid", "nodev"],
        "propagation": [],
        "fstype": "tmpfs",
        "source": "",
        "super": ["rw"],
    }


def test_invisible_container_runtime_is_refused(env: Env) -> None:
    token = env.lease(env.leased("a"))
    env.run("release", f"--token={token}")
    env.fake.state["procs"][str(RUNTIME_PID)]["comm"] = "init"
    message = "container runtime is not visible to the helper; holder scan would be incomplete"
    assert message in env.run("probe")[2]
    assert message in env.reserve(env.leased("b"))[2]
    assert message in env.run("retire", f"--token={token}")[2]
    assert env.row(token)["state"] == "RETIRING"
    env.write_config(runtime_process_name="init")
    assert env.run("retire", f"--token={token}") == (0, "", "")


def test_removed_leased_directory_after_partial_retire_is_accepted(env: Env) -> None:
    path = env.leased("a")
    token = env.lease(path)
    env.run("release", f"--token={token}")
    volume_dir = str(env.volume / env.row(token)["lease_id"])
    env.fake.state["busy"] = [volume_dir]
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and "busy" in err
    assert env.row(token)["state"] == "RETIRING"
    path.rmdir()
    env.fake.state["busy"] = []
    assert env.run("retire", f"--token={token}") == (0, "", "")
    other = env.leased("b")
    second = env.lease(other)
    env.run("release", f"--token={second}")
    env.fake.state["busy"] = [str(env.volume / env.row(second)["lease_id"])]
    env.run("retire", f"--token={second}")
    other.rename(env.allowed / "b-old")
    other.mkdir()
    env.fake.state["busy"] = []
    # The bind of b was unmounted (and its disappearance proven) by the first
    # retire; what the caller later puts at that path proves nothing.
    assert env.run("retire", f"--token={second}") == (0, "", "")
    assert env.row(second)["state"] == "RETIRED"
    # A bind unmounted by this same cleanup must still lead back to the
    # reserved directory.
    third_path = env.leased("c")
    third = env.lease(third_path)
    env.run("release", f"--token={third}")
    original = env.fake.stat_identity

    def moved(target: Any) -> tuple[int, int]:
        identity = original(target)
        if target == str(third_path):
            return identity[0], identity[1] + 1
        return identity

    env.fake.stat_identity = moved  # type: ignore[method-assign]
    code, _out, err = env.run("retire", f"--token={third}")
    assert code == 1 and "leased path no longer leads to the reserved directory" in err
    status = json.loads(env.run("status")[1])
    assert "no longer leads" in status["leases"][-1]["last_error"]


def test_inode_limit_is_charged_in_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    env = build_env(tmp_path / "i", monkeypatch, capsys, max_lease_bytes=_charge() - 1,
                    max_total_bytes=4 * _charge())
    code, _out, err = env.reserve(env.leased("a"))
    assert code == 1 and f"lease charge {_charge()} exceeds max_lease_bytes" in err
    env.write_config(max_lease_bytes=_charge(), max_total_bytes=4 * _charge())
    env.lease(env.leased("b"))
    assert json.loads(env.run("probe")[1])["committed_bytes"] == _charge()


def test_loader_and_interpreter_environment_is_refused_and_mountinfo_is_decoded_as_bytes(
    env: Env, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LD_PRELOAD", "/tmp/x.so")
    code, _out, err = env.run("status")
    assert code == 1 and "LD_PRELOAD" in err and "-I" in err
    monkeypatch.delenv("LD_PRELOAD")
    if not sys.flags.ignore_environment:
        monkeypatch.setenv("PYTHONPATH", "/tmp")
        assert "PYTHONPATH" in env.run("status")[2]
        monkeypatch.delenv("PYTHONPATH")
    name = "tâche one"
    token = env.lease(env.leased(name))
    raw = helper.SYSTEM.mountinfo()
    assert b"\\040" in raw and "â".encode() in raw
    assert any(m.mount_point == str(env.allowed / name) for m in helper.parse_mountinfo(raw))
    env.run("release", f"--token={token}")
    assert env.run("retire", f"--token={token}") == (0, "", "")


# ---------------------------------------------------------------------------
# Namespace identity, propagation, budget union, cleanup evidence and scope
# ---------------------------------------------------------------------------


def test_reused_namespace_number_without_the_lease_is_not_refused(env: Env) -> None:
    host = env.fake.state["hostname"]
    restarted = env.lease(env.leased("a"))
    env.drop(restarted)
    # Host restart: another boot, the helper in a new namespace, and an
    # unrelated process that received the recorded namespace number.
    new_ns = "mnt:[4026532100]"
    env.fake.state["boot_id"] = "boot-b"
    env.fake.state["namespace"] = new_ns
    env.fake.add_proc(CONTAINER_PID, ns=OWN_NS, comm="sh")
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    row = env.row(restarted)
    assert row["state"] == "LOST"
    assert row["lost_reason"] == "mount namespace gone: host or container restart"
    # Same boot: the node container restarted and a new process got the
    # number; that namespace does not hold the lease's mounts.
    env.fake.state["procs"][str(RUNTIME_PID)]["ns"] = new_ns
    same_boot = env.lease(env.leased("b"))
    env.drop(same_boot)
    env.fake.state["namespace"] = "mnt:[4026532200]"
    env.fake.state["procs"][str(RUNTIME_PID)]["ns"] = "mnt:[4026532200]"
    env.fake.add_proc(CONTAINER_PID + 1, ns=new_ns, comm="sh")
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    assert env.row(same_boot)["state"] == "LOST"


def test_runtime_in_another_namespace_without_the_binds_is_not_reported_bounded(
    env: Env,
) -> None:
    env.fake.state["procs"][str(RUNTIME_PID)]["ns"] = OTHER_NS
    path = env.leased("a")
    code, out, err = env.reserve(path)
    assert (code, out) == (1, "")
    assert (
        f"container runtime does not see the leased mounts (mount propagation): {path}"
        in err
    )
    (row,) = env.rows()
    assert row["state"] == "RETIRED"
    assert env.fake.lease_mounts() == []
    probe = json.loads(env.run("probe")[1])
    assert probe["runtime_in_own_namespace"] is False
    assert probe["allowed_root_propagation"] == []
    # Binds that propagate into the runtime's namespace bound its containers.
    env.fake.state["peers"] = [RUNTIME_PID]
    second = env.leased("b")
    token = env.lease(second)
    assert env.row(token)["state"] == "ACTIVE"
    runtime = env.fake.state["procs"][str(RUNTIME_PID)]
    assert [m["point"] for m in runtime["mounts"]] == [str(second)]
    assert env.run("release", f"--token={token}") == (0, "", "")
    assert env.run("retire", f"--token={token}") == (0, "", "")
    assert env.fake.state["procs"][str(RUNTIME_PID)]["mounts"] == []


def test_budget_uses_the_union_of_ledger_and_observed_mounts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    env = build_env(
        tmp_path / "u", monkeypatch, capsys,
        max_lease_bytes=_charge(), max_total_bytes=2 * _charge(),
    )
    first = env.lease(env.leased("a"))
    holder = _holder_mount(env, first)
    env.run("release", f"--token={first}")
    env.fake.add_proc(CONTAINER_PID, mounts=[holder])
    code, _out, err = env.run("retire", f"--token={first}")
    assert code == 1 and "still mounted in another mount namespace" in err
    assert env.row(first)["state"] == "RETIRING" and env.mounts_of(first) == []
    stranger = env.root / "stranger"
    stranger.mkdir()
    env.fake.add_mount(
        point=str(stranger),
        source="crucible-tmpfs-" + "f" * 32,
        super_options=("rw", f"size={MIB // 1024}k", f"nr_inodes={INODES}"),
    )
    assert json.loads(env.run("probe")[1])["committed_bytes"] == 2 * _charge()
    code, out, err = env.reserve(env.leased("c"))
    assert (code, out) == (1, "") and "reservation would exceed max_total_bytes" in err


def test_isolated_interpreter_ignores_startup_code_named_by_the_environment(
    env: Env, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = tmp_path / "site"
    site.mkdir()
    marker = tmp_path / "startup-code-ran"
    (site / "sitecustomize.py").write_text(
        f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8"
    )
    child_env = {
        name: value
        for name, value in os.environ.items()
        if not name.startswith(("LD_", "PYTHON"))
    }
    child_env["PYTHONPATH"] = str(site)
    argv = [str(SCRIPT), "--config", str(tmp_path / "missing.json"), "status"]
    isolated = subprocess.run(
        [sys.executable, "-I", *argv], env=child_env, capture_output=True, timeout=60
    )
    assert isolated.returncode == 1 and not marker.exists()
    # Without -I the code named by the environment runs before the helper's
    # first line, so the helper's own refusal cannot be the protection.
    plain = subprocess.run(
        [sys.executable, *argv], env=child_env, capture_output=True, timeout=60
    )
    assert plain.returncode == 1 and marker.exists()
    monkeypatch.setenv("LD_PRELOAD", "/nonexistent.so")
    code, _out, err = env.run("status")
    assert code == 1
    assert "/usr/bin/python3 -I" in err and "may already have run" in err


def test_partial_retire_then_recreated_root_does_not_block_reconcile(env: Env) -> None:
    first, second = env.leased("a"), env.leased("b")
    token = env.lease(first, second)
    env.run("release", f"--token={token}")
    env.fake.state["busy"] = [str(first)]
    code, _out, err = env.run("retire", f"--token={token}")
    assert code == 1 and "busy" in err
    binds = [m["point"] for m in env.mounts_of(token) if m["root"] != "/"]
    assert binds == [str(first)]
    second.rename(env.allowed / "b-old")
    second.mkdir()
    env.fake.state["busy"] = []
    assert env.run("reconcile", "--owner-host", env.fake.state["hostname"]) == (0, "", "")
    assert env.row(token)["state"] == "RETIRED"
    assert env.fake.lease_mounts() == []


def test_propagated_peer_in_runtime_namespace_does_not_block_collection_of_empty_release(
    env: Env,
) -> None:
    host = env.fake.state["hostname"]
    env.fake.state["procs"][str(RUNTIME_PID)]["ns"] = OTHER_NS
    env.fake.state["peers"] = [RUNTIME_PID]
    path = env.leased("a")
    token = env.lease(path)
    (path / "f").write_text("x", encoding="utf-8")
    env.run("release", f"--token={token}")
    (path / "f").unlink()
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    assert env.row(token)["state"] == "RETIRED"
    assert env.fake.lease_mounts() == []
    assert env.fake.state["procs"][str(RUNTIME_PID)]["mounts"] == []
    # A container's own copy at another mount point still blocks collection.
    held_path = env.leased("b")
    held = env.lease(held_path)
    env.run("release", f"--token={held}")
    env.fake.add_proc(
        CONTAINER_PID, ns="mnt:[4026533000]", mounts=[_holder_mount(env, held)]
    )
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    assert env.row(held)["state"] == "RELEASING"


def test_container_started_during_cleanup_is_seen_before_the_terminal_commit(
    env: Env,
) -> None:
    host = env.fake.state["hostname"]
    token = env.lease(env.leased("a"))
    holder = _holder_mount(env, token)
    env.run("release", f"--token={token}")

    def start_container(name: str) -> None:
        if name == "unmount_at" and str(CONTAINER_PID) not in env.fake.state["procs"]:
            env.fake.add_proc(CONTAINER_PID, mounts=[holder])

    env.fake.on_effect = start_container
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    env.fake.on_effect = None
    row = env.row(token)
    assert row["state"] == "RETIRING"
    assert "still mounted in another mount namespace" in row["last_error"]
    del env.fake.state["procs"][str(CONTAINER_PID)]
    assert env.run("reconcile", "--owner-host", host) == (0, "", "")
    assert env.row(token)["state"] == "RETIRED"


def test_reconcile_limited_to_one_owner_and_token_commands_touch_only_their_lease(
    env: Env,
) -> None:
    host = env.fake.state["hostname"]
    other_pid = os.getppid()
    other_identity = helper.LinuxSystem().process_identity(other_pid)
    assert other_identity is not None
    other_start = other_identity[0]
    mine = env.lease(env.leased("a"))
    theirs = env.lease(env.leased("b"), pid=other_pid, start=other_start)
    gone = env.lease(env.leased("c"), pid=other_pid, start=other_start)
    env.drop(gone)
    env.set_row(gone, mount_namespace="mnt:[777]")
    stranger = env.root / "stranger"
    stranger.mkdir()
    env.fake.add_mount(
        point=str(stranger),
        source="crucible-tmpfs-" + "f" * 32,
        super_options=("rw", "size=4k", "nr_inodes=10"),
    )
    fresh = env.lease(env.leased("d"))
    assert env.run("release", f"--token={mine}") == (0, "", "")
    assert env.row(gone)["state"] == "ACTIVE"
    env.fake.state["dead_pids"] += [os.getpid(), other_pid]
    scoped = (
        "reconcile", "--owner-host", host,
        "--owner-pid", str(os.getpid()), "--owner-start-token", OWNER_START,
    )
    assert env.run(*scoped) == (0, "", "")
    assert [env.row(t)["state"] for t in (mine, fresh, theirs, gone)] == [
        "RETIRED", "RETIRED", "ACTIVE", "ACTIVE",
    ]
    assert any(m["point"] == str(stranger) for m in env.fake.mounts)
    code, out, err = env.run("reconcile", "--owner-host", host, "--owner-pid", "1")
    assert (code, out) == (1, "")
    assert "owner-pid and owner-start-token must be given together" in err
    code, _out, err = env.run("reconcile", "--owner-host", host)
    assert code == 1 and "is not a live lease of this ledger" in err
    assert [env.row(t)["state"] for t in (theirs, gone)] == ["RETIRED", "LOST"]


# ---------------------------------------------------------------------------
# 8.3 Crucible's real classes against the helper as a subprocess
# ---------------------------------------------------------------------------

LAUNCHER = """\
import importlib.util
import json
import os
import sys

TESTS = {tests!r}
STATE = {state!r}
spec = importlib.util.spec_from_file_location("tmpfs_helper_launcher_support", TESTS)
support = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = support
spec.loader.exec_module(support)
helper = support.helper
helper.TRUSTED_UID = os.geteuid()
with open(STATE, encoding="utf-8") as stream:
    fake = support.FakeSystem.from_json(json.load(stream))
helper.SYSTEM = fake
forced = fake.state.get("forced_token")
if forced:
    import secrets as real_secrets
    helper.secrets = type("Secrets", (), {{
        "token_urlsafe": staticmethod(lambda _n: forced),
        "token_hex": staticmethod(real_secrets.token_hex),
    }})


def save():
    with open(STATE + ".tmp", "w", encoding="utf-8") as stream:
        json.dump(fake.to_json(), stream)
    os.replace(STATE + ".tmp", STATE)


try:
    code = helper.main(sys.argv[1:])
except support.SimulatedKill:
    save()
    os._exit(137)
except BaseException:
    save()
    raise
save()
sys.exit(code)
"""

OWNER_CHILD = """\
import sys
from pathlib import Path

from crucible.common.storage_quota import KernelQuotaBackend

backend = KernelQuotaBackend(tuple(sys.argv[3:]))
lease = backend.reserve((Path(sys.argv[1]),), limit_bytes=int(sys.argv[2]))
print(lease.token, flush=True)
sys.stdin.read()
"""


@dataclass
class ProtocolEnv:
    root: Path
    allowed: Path
    volume: Path
    ledger: Path
    config: Path
    state_file: Path
    launcher: Path

    @classmethod
    def create(cls, base: Path) -> "ProtocolEnv":
        allowed = base / "allowed"
        volume = base / "volumes"
        state = base / "state"
        allowed.mkdir(parents=True)
        volume.mkdir(mode=0o700)
        state.mkdir(mode=0o700)
        config = base / "tmpfs-quota.json"
        ledger = state / "leases.sqlite3"
        config.write_text(
            json.dumps(
                {
                    "allowed_root": str(allowed),
                    "volume_root": str(volume),
                    "ledger_path": str(ledger),
                    "runtime_process_name": "dockerd",
                    "max_lease_bytes": 64 * MIB,
                    "max_total_bytes": 256 * MIB,
                    "inode_limit": INODES,
                }
            ),
            encoding="utf-8",
        )
        config.chmod(0o644)
        state_file = base / "fake-state.json"
        state_file.write_text(json.dumps(FakeSystem().to_json()), encoding="utf-8")
        launcher = base / "launcher.py"
        launcher.write_text(
            LAUNCHER.format(tests=str(Path(__file__).resolve()), state=str(state_file)),
            encoding="utf-8",
        )
        return cls(base, allowed, volume, ledger, config, state_file, launcher)

    @property
    def command(self) -> tuple[str, ...]:
        return (sys.executable, "-I", str(self.launcher), "--config", str(self.config))

    def backend(self) -> KernelQuotaBackend:
        return KernelQuotaBackend(self.command)

    def helper_process(self, *args: str) -> subprocess.Popen[bytes]:
        return subprocess.Popen(
            [*self.command, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )

    def fake(self) -> FakeSystem:
        return FakeSystem.from_json(json.loads(self.state_file.read_text(encoding="utf-8")))

    def edit(self, change: Callable[[FakeSystem], None]) -> None:
        fake = self.fake()
        change(fake)
        self.state_file.write_text(json.dumps(fake.to_json()), encoding="utf-8")

    def rows(self) -> list[dict[str, Any]]:
        connection = sqlite3.connect(self.ledger)
        connection.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in connection.execute("SELECT * FROM leases")]
        finally:
            connection.close()

    def root_dir(self, name: str) -> Path:
        path = self.allowed / name
        path.mkdir()
        return path


@pytest.fixture
def proto(tmp_path: Path) -> ProtocolEnv:
    return ProtocolEnv.create(tmp_path)


def test_real_backend_protocol_round_trip(proto: ProtocolEnv) -> None:
    backend = proto.backend()
    backend.reconcile()
    root = proto.root_dir("a")
    lease = backend.reserve((root,), limit_bytes=2 * MIB)
    assert CALLER_TOKEN_RE.fullmatch(lease.token)
    backend.release(lease)
    backend.retire(lease)
    assert [row["state"] for row in proto.rows()] == ["RETIRED"]
    forced = "-" + "Q" * 42
    proto.edit(lambda fake: fake.state.update(forced_token=forced))
    second = backend.reserve((proto.root_dir("b"),), limit_bytes=2 * MIB)
    assert second == KernelQuotaLease(token=forced)
    backend.release(second)
    backend.retire(second)
    assert sorted(row["state"] for row in proto.rows()) == ["RETIRED", "RETIRED"]
    assert proto.fake().lease_mounts() == []


def test_real_directory_growth_quota_cycle_returns_a_settlement_receipt(
    proto: ProtocolEnv,
) -> None:
    roots = (proto.root_dir("a"), proto.root_dir("b"))
    quota = DirectoryGrowthQuota(
        roots, limit_bytes=MIB, kernel_backend=proto.backend(), require_kernel=True
    )
    with quota:
        (roots[0] / "out.txt").write_bytes(b"x" * 1000)
    for root in roots:
        for child in root.iterdir():
            child.unlink()
    receipt = quota.retire_kernel_lease()
    assert receipt is not None
    (row,) = proto.rows()
    assert receipt.close.kernel_hard_limit_bytes >= row["size_bytes"]
    assert row["state"] == "RETIRED"
    assert proto.fake().lease_mounts() == []


def test_real_growth_quota_with_order_copy_out_release_retire_then_rmdir(
    proto: ProtocolEnv, tmp_path: Path
) -> None:
    root = proto.root_dir("work")
    keep = tmp_path / "kept"
    keep.mkdir()
    quota = DirectoryGrowthQuota(
        (root,), limit_bytes=MIB, kernel_backend=proto.backend(), require_kernel=True
    )
    with quota:
        (root / "result.txt").write_text("answer", encoding="utf-8")
    assert [row["state"] for row in proto.rows()] == ["RELEASING"]
    assert (root / "result.txt").read_text(encoding="utf-8") == "answer"
    assert any(m["point"] == str(root) for m in proto.fake().lease_mounts())
    shutil.copy2(root / "result.txt", keep / "result.txt")
    assert quota.retire_kernel_lease() is not None
    assert not any(m["point"] == str(root) for m in proto.fake().mounts)
    root.rmdir()
    assert (keep / "result.txt").read_text(encoding="utf-8") == "answer"


def test_real_reserve_of_a_populated_root_fails_closed(proto: ProtocolEnv) -> None:
    root = proto.root_dir("full")
    (root / "existing").write_text("x", encoding="utf-8")
    quota = DirectoryGrowthQuota(
        (root,), limit_bytes=MIB, kernel_backend=proto.backend(), require_kernel=True
    )
    with pytest.raises(StorageQuotaBackendUnavailable, match="lease path is not empty"):
        quota.__enter__()
    assert quota.kernel_lease is None
    assert proto.rows() == [] and proto.fake().lease_mounts() == []


def test_real_release_of_a_lost_lease_raises_cleanup_error_and_no_receipt(
    proto: ProtocolEnv,
) -> None:
    root = proto.root_dir("a")
    quota = DirectoryGrowthQuota(
        (root,), limit_bytes=MIB, kernel_backend=proto.backend(), require_kernel=True
    )

    def drop(fake: FakeSystem) -> None:
        for mount in fake.lease_mounts():
            fake.drop_mount(mount)

    with pytest.raises(StorageQuotaCleanupError, match="lease is lost"):
        with quota:
            proto.edit(drop)
    with pytest.raises(StorageQuotaCleanupError):
        quota.retire_kernel_lease()
    assert [row["state"] for row in proto.rows()] == ["LOST"]


def test_real_retire_while_container_holds_tmpfs_raises_cleanup_error_then_succeeds(
    proto: ProtocolEnv,
) -> None:
    root = proto.root_dir("a")
    quota = DirectoryGrowthQuota(
        (root,), limit_bytes=MIB, kernel_backend=proto.backend(), require_kernel=True
    )
    with quota:
        pass

    def hold(fake: FakeSystem) -> None:
        bind = next(m for m in fake.lease_mounts() if m["root"] != "/")
        fake.add_proc(CONTAINER_PID, mounts=[dict(bind, point="/w", id=9001, parent=9000)])

    proto.edit(hold)
    with pytest.raises(StorageQuotaCleanupError, match="still mounted in another mount namespace"):
        quota.retire_kernel_lease()
    proto.edit(lambda fake: fake.state["procs"].pop(str(CONTAINER_PID)))
    assert quota.retire_kernel_lease() is not None
    assert [row["state"] for row in proto.rows()] == ["RETIRED"]


def test_real_owner_death_is_collected_by_the_next_runs_reconcile(
    proto: ProtocolEnv, tmp_path: Path
) -> None:
    child_script = tmp_path / "owner_child.py"
    child_script.write_text(OWNER_CHILD, encoding="utf-8")
    owned = proto.root_dir("owned")
    child = subprocess.Popen(
        [sys.executable, str(child_script), str(owned), str(2 * MIB), *proto.command],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert child.stdout is not None
        token = child.stdout.readline().decode("ascii").strip()
        assert CALLER_TOKEN_RE.fullmatch(token)
    finally:
        child.kill()
        child.communicate(timeout=60)
    (row,) = proto.rows()
    assert row["state"] == "ACTIVE" and row["owner_pid"] == child.pid
    quota = DirectoryGrowthQuota(
        (proto.root_dir("next"),), limit_bytes=MIB, kernel_backend=proto.backend(),
        require_kernel=True,
    )
    with quota:
        states = {r["owner_pid"]: r["state"] for r in proto.rows()}
        assert states[child.pid] == "RETIRED"
    assert quota.retire_kernel_lease() is not None
    assert not any(m["point"] == str(owned) for m in proto.fake().mounts)


def test_real_helper_killed_mid_reserve_leaves_a_recoverable_ledger(
    proto: ProtocolEnv,
) -> None:
    proto.edit(lambda fake: fake.state.update(kill={"index": 0, "phase": "after"}))
    quota = DirectoryGrowthQuota(
        (proto.root_dir("a"),), limit_bytes=MIB, kernel_backend=proto.backend(),
        require_kernel=True,
    )
    with pytest.raises(StorageQuotaBackendUnavailable, match="kernel quota reserve failed"):
        quota.__enter__()
    (row,) = proto.rows()
    assert row["state"] == "PREPARING"
    assert len(proto.fake().lease_mounts()) == 1
    proto.backend().reconcile()
    assert [r["state"] for r in proto.rows()] == ["RETIRED"]
    assert proto.fake().lease_mounts() == []
