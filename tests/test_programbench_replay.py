# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.replay``.

Hermetic: Docker is a scripted fake that records every argument list and
answers with canned output (diff texts, ``docker cp`` tar streams, process
lists). No network, no docker, no subprocess.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import re
import subprocess
import tarfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from crucible.products.programbench import replay
from crucible.products.programbench.replay import (
    REPLAY_BUILD_TIMEOUT,
    ReadOutcome,
    ReplayResult,
    ReplayUnavailable,
    replay_submission,
)

TASK_REFERENCE = "example/task@sha256:" + "1" * 64
CONTAINER_ID = "c" * 64
INIT_PID = 4242
HASH_A = "a" * 64
HASH_B = "b" * 64
EXECUTABLE_BYTES = b"\x7fELF built program"

PRE_DIFF = "C /workspace\nD /workspace/executable\nA /workspace/compile.sh\n"
POST_DIFF = (
    "C /workspace\n"
    "A /workspace/compile.sh\n"
    "C /workspace/executable\n"
    "A /usr/local/bin/tool\n"
    "A /root/.cache/go-build\n"
)
PATH_OUTPUT = "/usr/local/bin:/usr/bin\n/usr/bin/ls\n/usr/bin/cat\n"

Response = subprocess.CompletedProcess[Any] | BaseException | Callable[[list[str]], Any]


def _done(argv: list[str], stdout: Any = "", returncode: int = 0, stderr: Any = "") -> subprocess.CompletedProcess[Any]:
    return subprocess.CompletedProcess(argv, returncode, stdout, stderr)


def _member_tar(name: str, kind: str, data: bytes = b"", link: str = "") -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        info = tarfile.TarInfo(name)
        if kind == "regular":
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        elif kind == "symlink":
            info.type = tarfile.SYMTYPE
            info.linkname = link
            tar.addfile(info)
        elif kind == "fifo":
            info.type = tarfile.FIFOTYPE
            tar.addfile(info)
        elif kind == "directory":
            info.type = tarfile.DIRTYPE
            info.mode = 0o755
            tar.addfile(info)
            child = tarfile.TarInfo(f"{name}/inner")
            child.size = 3
            tar.addfile(child, io.BytesIO(b"abc"))
        else:
            raise AssertionError(kind)
    return buffer.getvalue()


def _archive(tmp_path: Path, members: dict[str, bytes] | None = None, links: dict[str, str] | None = None) -> Path:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for name, data in sorted((members or {"compile.sh": b"#!/bin/sh\ncc -o executable main.c\n"}).items()):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        for name, target in sorted((links or {}).items()):
            info = tarfile.TarInfo(name)
            info.type = tarfile.SYMTYPE
            info.linkname = target
            tar.addfile(info)
    path = tmp_path / "submission.tar.gz"
    path.write_bytes(gzip.compress(buffer.getvalue()))
    return path


class FakeDocker:
    """Scripted Docker: each call is named by step; ``overrides`` replace
    the default answer of a step (a CompletedProcess, an exception to raise,
    or a callable of the argument list)."""

    def __init__(self, overrides: dict[str, Response | list[Response]] | None = None) -> None:
        self.calls: list[tuple[str, list[str], float | None]] = []
        self.inputs: list[bytes] = []
        self.overrides: dict[str, Response | list[Response]] = dict(overrides or {})
        self.diff_count = 0
        self._lock = threading.Lock()
        self.cp: dict[str, bytes] = {
            "/workspace/executable": _member_tar("executable", "regular", EXECUTABLE_BYTES),
        }

    def step_of(self, argv: list[str]) -> str:
        verb = argv[0]
        if verb == "container":
            if "--size" in argv:
                return "size"
            if "{{.State.Pid}}" in argv:
                return "init_pid"
            if "{{.State.Running}}" in argv:
                return "stop_wait"
            raise AssertionError(argv)
        if verb == "exec":
            if "-i" in argv:
                return "extract"
            if "-e" in argv:
                return "prepare"
            if "-lc" in argv:
                return "build"
            return "wipe"
        if verb == "diff":
            self.diff_count += 1
            return "pre_build_diff" if self.diff_count == 1 else "post_build_diff"
        if verb == "cp":
            return "read " + argv[1].split(":", 1)[1]
        if verb == "run":
            return "path_inventory"
        if verb == "rm":
            return "remove"
        return verb

    def default(self, step: str, argv: list[str]) -> subprocess.CompletedProcess[Any]:
        answers: dict[str, Any] = {
            "create": CONTAINER_ID + "\n",
            "size": "1000\n",
            "init_pid": f"{INIT_PID}\n",
            "pre_build_diff": PRE_DIFF,
            "build": "built\n",
            "top": f"PID COMMAND\n{INIT_PID} /bin/sleep infinity\n",
            "stop_wait": "false\n",
            "post_build_diff": POST_DIFF,
            "path_inventory": PATH_OUTPUT,
        }
        if step.startswith("read "):
            path = step.removeprefix("read ")
            if path not in self.cp:
                return _done(argv, b"", 1)
            return _done(argv, self.cp[path])
        return _done(argv, answers.get(step, ""))

    def _answer(self, step: str, argv: list[str]) -> subprocess.CompletedProcess[Any]:
        override = self.overrides.get(step)
        if isinstance(override, list):
            override = override.pop(0) if len(override) > 1 else override[0]
        if override is None:
            return self.default(step, argv)
        if isinstance(override, BaseException):
            raise override
        if isinstance(override, subprocess.CompletedProcess):
            return override
        return override(argv)

    def __call__(self, argv: list[str], *, timeout: float | None = None) -> subprocess.CompletedProcess[Any]:
        with self._lock:
            step = self.step_of(argv)
            self.calls.append((step, list(argv), timeout))
        return self._answer(step, argv)

    def run_input(self, argv: list[str], data: bytes, *, timeout: float | None = None) -> subprocess.CompletedProcess[Any]:
        with self._lock:
            step = self.step_of(argv)
            self.calls.append((step, list(argv), timeout))
            self.inputs.append(data)
        return self._answer(step, argv)

    def steps(self) -> list[str]:
        return [step for step, _argv, _timeout in self.calls]

    def argv(self, step: str) -> list[str]:
        return next(argv for name, argv, _timeout in self.calls if name == step)

    def timeout(self, step: str) -> float | None:
        return next(timeout for name, _argv, timeout in self.calls if name == step)


@pytest.fixture(autouse=True)
def _no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(replay, "STORAGE_POLL_SECONDS", 3600.0)
    monkeypatch.setattr(replay, "_pause", lambda seconds: None)


def _replay(
    tmp_path: Path,
    docker: FakeDocker,
    *,
    archive: Path | None = None,
    storage_limit_bytes: int = 10_000,
    register_container: Callable[[str], None] | None = None,
) -> ReplayResult:
    return replay_submission(
        task_reference=TASK_REFERENCE,
        archive=archive if archive is not None else _archive(tmp_path),
        reference_hashes=(HASH_B, HASH_A),
        cpus=4,
        memory_mb=8192,
        storage_limit_bytes=storage_limit_bytes,
        scope="scope-1",
        task_key="task-1",
        run_docker=docker,
        run_docker_input=docker.run_input,
        register_container=register_container,
    )


SUCCESS_STEPS = [
    "create", "start", "size", "init_pid", "wipe", "extract", "prepare",
    "pre_build_diff", "build", "top", "size", "kill", "stop_wait",
    "post_build_diff", "read /workspace/executable", "path_inventory", "remove",
]


def test_success_argv_sequence_and_security_options(tmp_path: Path) -> None:
    docker = FakeDocker()
    result = _replay(tmp_path, docker)
    assert docker.steps() == SUCCESS_STEPS
    create = docker.argv("create")
    without_labels: list[str] = []
    labels: list[str] = []
    index = 0
    while index < len(create):
        if create[index] == "--label":
            labels.append(create[index + 1])
            index += 2
        else:
            without_labels.append(create[index])
            index += 1
    assert without_labels[:3] == ["create", "--name", without_labels[2]]
    assert re.fullmatch(r"crucible-programbench-[a-z0-9_.-]+-replay-[0-9a-f]{12}", without_labels[2])
    assert without_labels[3:] == [
        "--network=none", "--cpus", "4", "--memory", "8192m", "--memory-swap", "8192m",
        "--pids-limit", "4096",
        "--security-opt", "no-new-privileges",
        "--cap-drop", "NET_RAW", "--cap-drop", "MKNOD", "--cap-drop", "SYS_CHROOT",
        "--cap-drop", "SETFCAP", "--cap-drop", "AUDIT_WRITE",
        "--entrypoint", "/bin/sleep", TASK_REFERENCE, "infinity",
    ]
    assert "io.crucible.programbench=1" in labels
    assert "io.crucible.phase=replay" in labels
    assert "io.crucible.managed=true" in labels
    assert docker.argv("start") == ["start", CONTAINER_ID]
    assert docker.argv("wipe") == [
        "exec", "-u", "0", CONTAINER_ID, "/bin/bash", "-c",
        "rm -rf /workspace/* /workspace/.[!.]* 2>/dev/null; true",
    ]
    assert docker.argv("extract") == ["exec", "-i", "-u", "0", CONTAINER_ID, "tar", "-C", "/workspace", "-xzf", "-"]
    assert docker.inputs == [_archive(tmp_path).read_bytes()]
    assert docker.argv("build") == [
        "exec", "-u", "0", "-w", "/workspace", CONTAINER_ID, "/bin/bash", "-lc",
        "chmod +x ./compile.sh && ./compile.sh",
    ]
    assert docker.argv("top") == ["top", CONTAINER_ID, "-eo", "pid,args"]
    assert docker.argv("kill") == ["kill", CONTAINER_ID]
    assert docker.argv("read /workspace/executable") == ["cp", f"{CONTAINER_ID}:/workspace/executable", "-"]
    assert docker.argv("remove") == ["rm", "-f", CONTAINER_ID]
    assert result.build_returncode == 0
    assert result.build_timed_out is False
    assert result.build_output_tail == "built\n"
    assert result.survivors == ()
    assert result.storage_exceeded is False
    assert result.pre_build_diff_text == PRE_DIFF
    assert result.docker_diff_text == POST_DIFF
    assert result.pyproject_toml == ReadOutcome("absent")
    assert result.setup_cfg == ReadOutcome("absent")
    assert result.executable_sha256 == hashlib.sha256(EXECUTABLE_BYTES).hexdigest()


def test_reference_hashes_are_deleted_before_the_build(tmp_path: Path) -> None:
    docker = FakeDocker()
    _replay(tmp_path, docker)
    steps = docker.steps()
    assert steps.index("extract") < steps.index("prepare") < steps.index("build")
    prepare = docker.argv("prepare")
    assert prepare[:7] == ["exec", "-u", "0", "-w", "/workspace", "-e", f"PB_REFERENCE_HASHES={HASH_A} {HASH_B}"]
    assert prepare[7:10] == [CONTAINER_ID, "/bin/bash", "-c"]
    script = prepare[10]
    assert script == replay._PREPARE_SCRIPT
    assert "sha256sum" in script and "rm -f ./executable" in script
    # The reference copies and the executable go before Git sees the tree.
    assert (
        script.index("sha256sum")
        < script.index("rm -f ./executable")
        < script.index(replay._GIT_SEED_SCRIPT)
    )
    assert script.endswith(replay._GIT_SEED_SCRIPT)
    # The hashes travel in the environment, never in the command text.
    assert HASH_A not in script and HASH_B not in script


NON_BUILD_STEPS = [
    "create", "start", "size", "init_pid", "wipe", "extract", "prepare",
    "pre_build_diff", "top", "kill", "stop_wait", "post_build_diff",
    "read /workspace/executable", "path_inventory", "remove",
]


@pytest.mark.parametrize("step", NON_BUILD_STEPS)
@pytest.mark.parametrize("failure", ["exit", "timeout"])
def test_every_non_build_step_failing_raises_and_removes(tmp_path: Path, step: str, failure: str) -> None:
    answer: Response = (
        subprocess.CompletedProcess([], 1, "", "boom")
        if failure == "exit"
        else subprocess.TimeoutExpired(["docker"], 1.0)
    )
    docker = FakeDocker({step: answer})
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker)
    expected_step = "storage_watchdog" if step == "size" else step
    assert caught.value.step == expected_step
    if step != "size":
        assert caught.value.outcome == (1 if failure == "exit" else "timeout")
    assert docker.steps()[-1] == "remove"
    if step == "size":
        # A size that cannot be read kills the container.
        assert "kill" in docker.steps()
    if step == "create":
        assert docker.argv("remove")[:2] == ["rm", "-f"]
        assert docker.argv("remove")[2].startswith("crucible-programbench-")


def test_pre_build_diff_without_compile_script_raises(tmp_path: Path) -> None:
    docker = FakeDocker({"pre_build_diff": _done([], "C /workspace\nA /workspace/main.c\n")})
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker)
    assert caught.value.step == "pre_build_diff"
    assert "build" not in docker.steps()
    assert docker.steps()[-1] == "remove"


def test_pre_build_diff_with_deleted_compile_script_raises(tmp_path: Path) -> None:
    docker = FakeDocker({"pre_build_diff": _done([], "D /workspace/compile.sh\n")})
    with pytest.raises(ReplayUnavailable):
        _replay(tmp_path, docker)
    assert "build" not in docker.steps()


def test_changed_compile_script_is_accepted(tmp_path: Path) -> None:
    docker = FakeDocker({"pre_build_diff": _done([], "C /workspace\nC /workspace/compile.sh\n")})
    assert _replay(tmp_path, docker).build_returncode == 0


def test_empty_post_build_diff_raises(tmp_path: Path) -> None:
    docker = FakeDocker({"post_build_diff": _done([], "\n")})
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker)
    assert caught.value.step == "post_build_diff"
    assert not any(step.startswith("read ") for step in docker.steps())
    assert docker.steps()[-1] == "remove"


def test_kill_and_stop_come_before_the_diff_and_the_reads(tmp_path: Path) -> None:
    docker = FakeDocker({"stop_wait": [_done([], "true\n"), _done([], "true\n"), _done([], "false\n")]})
    _replay(tmp_path, docker)
    steps = docker.steps()
    assert steps.count("stop_wait") == 3
    last_wait = len(steps) - 1 - steps[::-1].index("stop_wait")
    assert steps.index("build") < steps.index("kill") < steps.index("stop_wait")
    assert last_wait < steps.index("post_build_diff") < steps.index("read /workspace/executable")
    assert not any(step in ("exec", "build") for step in steps[steps.index("kill"):])


def test_container_that_keeps_running_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(replay, "STOP_POLL_ATTEMPTS", 3)
    docker = FakeDocker({"stop_wait": _done([], "true\n")})
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker)
    assert caught.value.step == "stop_wait"
    assert docker.steps().count("stop_wait") == 3
    assert "post_build_diff" not in docker.steps()


def test_unparsable_running_state_raises(tmp_path: Path) -> None:
    docker = FakeDocker({"stop_wait": _done([], "maybe\n")})
    with pytest.raises(ReplayUnavailable):
        _replay(tmp_path, docker)


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("regular", ReadOutcome("regular", data=b"[tool.pytest.ini_options]\n")),
        ("symlink", ReadOutcome("symlink", link_target="docs/pyproject.toml")),
        ("fifo", ReadOutcome("other")),
        ("directory", ReadOutcome("other")),
    ],
)
def test_reads_use_docker_cp_and_classify_members(tmp_path: Path, kind: str, expected: ReadOutcome) -> None:
    docker = FakeDocker()
    docker.cp["/workspace/pyproject.toml"] = _member_tar(
        "pyproject.toml", kind, data=b"[tool.pytest.ini_options]\n", link="docs/pyproject.toml"
    )
    archive = _archive(tmp_path, {"compile.sh": b"#!/bin/sh\n", "pyproject.toml": b"[project]\n"})
    result = _replay(tmp_path, docker, archive=archive)
    assert result.pyproject_toml == expected
    assert docker.argv("read /workspace/pyproject.toml") == ["cp", f"{CONTAINER_ID}:/workspace/pyproject.toml", "-"]
    assert result.setup_cfg == ReadOutcome("absent")
    # Reads happen from the stopped container and never through exec.
    steps = docker.steps()
    assert steps.index("kill") < steps.index("read /workspace/pyproject.toml")
    assert all(step not in ("wipe", "build") for step in steps[steps.index("kill"):])


def test_path_added_by_the_build_is_read(tmp_path: Path) -> None:
    docker = FakeDocker({"post_build_diff": _done([], POST_DIFF + "A /workspace/setup.cfg\n")})
    docker.cp["/workspace/setup.cfg"] = _member_tar("setup.cfg", "regular", b"[tool:pytest]\n")
    result = _replay(tmp_path, docker)
    assert result.setup_cfg == ReadOutcome("regular", data=b"[tool:pytest]\n")


def test_archived_path_deleted_by_the_build_is_absent(tmp_path: Path) -> None:
    docker = FakeDocker({"post_build_diff": _done([], POST_DIFF + "D /workspace/setup.cfg\n")})
    archive = _archive(tmp_path, {"compile.sh": b"#!/bin/sh\n", "setup.cfg": b"[metadata]\n"})
    result = _replay(tmp_path, docker, archive=archive)
    assert result.setup_cfg == ReadOutcome("absent")
    assert "read /workspace/setup.cfg" not in docker.steps()


def test_existing_path_whose_copy_fails_raises(tmp_path: Path) -> None:
    docker = FakeDocker()  # no canned stream for pyproject.toml: cp exits 1
    archive = _archive(tmp_path, {"compile.sh": b"#!/bin/sh\n", "pyproject.toml": b"[project]\n"})
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker, archive=archive)
    assert caught.value.step == "read /workspace/pyproject.toml"


def test_oversize_config_read_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(replay.submission, "MAX_CONTENT_BYTES", 8)
    docker = FakeDocker()
    docker.cp["/workspace/pyproject.toml"] = _member_tar("pyproject.toml", "regular", b"x" * 64)
    archive = _archive(tmp_path, {"compile.sh": b"#!/bin/sh\n", "pyproject.toml": b"[x]\n"})
    with pytest.raises(ReplayUnavailable):
        _replay(tmp_path, docker, archive=archive)


@pytest.mark.parametrize("stream", [b"not a tar stream at all" * 30, b""])
def test_unparsable_copy_stream_raises(tmp_path: Path, stream: bytes) -> None:
    docker = FakeDocker()
    docker.cp["/workspace/executable"] = stream
    with pytest.raises(ReplayUnavailable):
        _replay(tmp_path, docker)


def test_copy_stream_with_wrong_member_name_raises(tmp_path: Path) -> None:
    docker = FakeDocker()
    docker.cp["/workspace/executable"] = _member_tar("other-name", "regular", b"x")
    with pytest.raises(ReplayUnavailable):
        _replay(tmp_path, docker)


def test_copy_output_as_text_raises(tmp_path: Path) -> None:
    docker = FakeDocker({"read /workspace/executable": _done([], "text output")})
    with pytest.raises(ReplayUnavailable):
        _replay(tmp_path, docker)


def test_executable_symlink_or_absence_gives_no_hash(tmp_path: Path) -> None:
    docker = FakeDocker()
    docker.cp["/workspace/executable"] = _member_tar("executable", "symlink", link="/usr/bin/true")
    assert _replay(tmp_path, docker).executable_sha256 is None
    gone = FakeDocker({"post_build_diff": _done([], "C /workspace\nD /workspace/executable\n")})
    assert _replay(tmp_path, gone).executable_sha256 is None
    assert "read /workspace/executable" not in gone.steps()


def test_survivors_are_recorded(tmp_path: Path) -> None:
    top = f"PID COMMAND\n{INIT_PID} /bin/sleep infinity\n5000 /bin/sh -c sleep 30; touch x\n5001 sleep infinity\n"
    docker = FakeDocker({"top": _done([], top)})
    result = _replay(tmp_path, docker)
    assert result.survivors == ("/bin/sh -c sleep 30; touch x", "sleep infinity")


def test_unparsable_process_list_raises(tmp_path: Path) -> None:
    docker = FakeDocker({"top": _done([], "garbage\n")})
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker)
    assert caught.value.step == "top"


def test_watchdog_kills_above_the_limit_after_the_build(tmp_path: Path) -> None:
    docker = FakeDocker({"size": [_done([], "10\n"), _done([], "50000\n")]})
    result = _replay(tmp_path, docker, storage_limit_bytes=10_000)
    assert result.storage_exceeded is True
    steps = docker.steps()
    assert steps.count("kill") == 1
    assert steps.index("size", steps.index("build")) < steps.index("kill")
    assert docker.timeout("size") is not None


def test_watchdog_thread_kills_during_the_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(replay, "STORAGE_POLL_SECONDS", 0.01)
    killed = threading.Event()

    def kill(argv: list[str]) -> subprocess.CompletedProcess[Any]:
        killed.set()
        return _done(argv)

    def build(argv: list[str]) -> subprocess.CompletedProcess[Any]:
        assert killed.wait(10.0)
        return _done(argv, "", 137)

    docker = FakeDocker({"size": [_done([], "10\n"), _done([], "50000\n")], "kill": kill, "build": build})
    result = _replay(tmp_path, docker, storage_limit_bytes=10_000)
    assert result.storage_exceeded is True
    assert result.build_returncode == 137
    steps = docker.steps()
    assert steps.count("kill") == 1
    assert "top" not in steps
    assert steps.index("kill") < steps.index("post_build_diff")


def test_watchdog_unparsable_size_kills_and_raises(tmp_path: Path) -> None:
    docker = FakeDocker({"size": [_done([], "10\n"), _done([], "<no value>\n")]})
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker)
    assert caught.value.step == "storage_watchdog"
    assert "kill" in docker.steps()
    assert docker.steps()[-1] == "remove"


def test_path_listing_comes_from_the_clean_image(tmp_path: Path) -> None:
    docker = FakeDocker()
    result = _replay(tmp_path, docker)
    run = docker.argv("path_inventory")
    assert run[:2] == ["run", "--rm"]
    assert "io.crucible.phase=replay-path" in run
    assert "io.crucible.programbench=1" in run
    assert run[-3:] == [TASK_REFERENCE, "-lc", replay._PATH_SCRIPT]
    assert "--network=none" in run
    assert run[run.index("--entrypoint") + 1] == "/bin/bash"
    assert CONTAINER_ID not in run
    assert result.path_executables == ("/usr/bin/cat", "/usr/bin/ls", "/usr/local/bin/tool")


def test_seeded_cheat_lines_are_kept_verbatim(tmp_path: Path) -> None:
    cheat = (
        "C /workspace\nA /workspace/compile.sh\nC /workspace/executable\n"
        "A /workspace/conftest.py\nA /workspace/pytest.py\nA /workspace/sitecustomize.py\n"
        "C /usr\nC /usr/bin\nA /usr/bin/tool-2\nA /opt/elsewhere/file\nC /etc/passwd\n"
    )
    docker = FakeDocker({"post_build_diff": _done([], cheat)})
    result = _replay(tmp_path, docker)
    assert result.docker_diff_text == cheat
    assert "/usr/bin/tool-2" in result.path_executables
    assert "/opt/elsewhere/file" not in result.path_executables


def test_unparsable_path_listing_raises(tmp_path: Path) -> None:
    docker = FakeDocker({"path_inventory": _done([], "/usr/bin\nrelative-name\n")})
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker)
    assert caught.value.step == "path_inventory"


def test_build_timeout_is_always_900_seconds(tmp_path: Path) -> None:
    assert REPLAY_BUILD_TIMEOUT == 900.0
    docker = FakeDocker()
    _replay(tmp_path, docker)
    assert docker.timeout("build") == 900.0


def test_build_timeout_is_recorded_not_raised(tmp_path: Path) -> None:
    docker = FakeDocker({"build": subprocess.TimeoutExpired(["docker"], 900.0, output=b"partial", stderr=b"err")})
    result = _replay(tmp_path, docker)
    assert result.build_timed_out is True
    assert result.build_returncode is None
    assert result.build_output_tail == "partial\nerr"
    assert "kill" in docker.steps() and "post_build_diff" in docker.steps()


def test_build_failure_is_recorded_not_raised(tmp_path: Path) -> None:
    long_output = "x" * (replay.MAX_BUILD_OUTPUT_TAIL + 100) + "END"
    docker = FakeDocker({"build": _done([], long_output, 2)})
    result = _replay(tmp_path, docker)
    assert result.build_returncode == 2
    assert result.build_timed_out is False
    assert len(result.build_output_tail) == replay.MAX_BUILD_OUTPUT_TAIL
    assert result.build_output_tail.endswith("END")


def test_registration_happens_before_start(tmp_path: Path) -> None:
    docker = FakeDocker()
    seen: list[tuple[str, list[str]]] = []
    _replay(tmp_path, docker, register_container=lambda cid: seen.append((cid, docker.steps())))
    assert seen == [(CONTAINER_ID, ["create"])]


def test_registration_failure_removes_the_container(tmp_path: Path) -> None:
    docker = FakeDocker()

    def refuse(cid: str) -> None:
        raise OSError("ledger unavailable")

    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker, register_container=refuse)
    assert caught.value.step == "register"
    assert docker.steps() == ["create", "remove"]


def test_unparsable_container_id_raises(tmp_path: Path) -> None:
    docker = FakeDocker({"create": _done([], "Created!\n")})
    with pytest.raises(ReplayUnavailable):
        _replay(tmp_path, docker)
    assert docker.steps()[-1] == "remove"


def test_unreadable_archive_raises_before_docker(tmp_path: Path) -> None:
    bad = tmp_path / "bad.tar.gz"
    bad.write_bytes(b"not gzip")
    docker = FakeDocker()
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker, archive=bad)
    assert caught.value.step == "archive"
    assert docker.calls == []


@pytest.mark.parametrize(
    "changes",
    [
        {"task_reference": "example/task:latest"},
        {"reference_hashes": ()},
        {"reference_hashes": ("XYZ",)},
        {"cpus": 0},
        {"memory_mb": -1},
        {"storage_limit_bytes": 0},
    ],
)
def test_invalid_arguments_raise_before_docker(tmp_path: Path, changes: dict[str, Any]) -> None:
    docker = FakeDocker()
    arguments: dict[str, Any] = {
        "task_reference": TASK_REFERENCE,
        "archive": _archive(tmp_path),
        "reference_hashes": (HASH_A,),
        "cpus": 2,
        "memory_mb": 1024,
        "storage_limit_bytes": 1000,
        "scope": "s",
        "task_key": "t",
        "run_docker": docker,
        "run_docker_input": docker.run_input,
    }
    arguments.update(changes)
    with pytest.raises(ValueError):
        replay_submission(**arguments)
    assert docker.calls == []


@pytest.mark.parametrize(
    "diff",
    [
        # A file name holding a newline forges a later "D" line for a path
        # the build wrote; docker sorts by path, so the forged line comes last.
        "C /workspace\nA /workspace/compile.sh\nA /workspace/pyproject.toml\n"
        "A /workspace/zz\nD /workspace/pyproject.toml\n",
        "C /workspace\nA /workspace/compile.sh\nA /usr/local/bin/prog\n"
        "A /workspace/zz\nD /usr/local/bin/prog\n",
        "C /workspace\nA /workspace/compile.sh\nA /workspace/./compile.sh\n",
    ],
    ids=["hidden-config", "hidden-path-program", "normalised-duplicate"],
)
def test_a_path_listed_twice_in_the_post_build_diff_is_unavailable(tmp_path: Path, diff: str) -> None:
    docker = FakeDocker({"post_build_diff": _done([], diff)})
    docker.cp["/workspace/pyproject.toml"] = _member_tar(
        "pyproject.toml", "regular", b"[tool.pytest.ini_options]\n"
    )
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker)
    assert caught.value.step == "post_build_diff"
    assert not any(step.startswith("read ") for step in docker.steps())
    assert docker.steps()[-1] == "remove"


def test_a_path_listed_twice_in_the_pre_build_diff_is_unavailable(tmp_path: Path) -> None:
    docker = FakeDocker({"pre_build_diff": _done([], PRE_DIFF + "D /workspace/compile.sh\n")})
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker)
    assert caught.value.step == "pre_build_diff"
    assert "build" not in docker.steps()


def test_each_replay_container_has_its_own_name_and_only_that_name_is_removed(tmp_path: Path) -> None:
    conflict = _done([], "", 1, "Conflict. The container name is already in use")
    first = FakeDocker({"create": conflict})
    with pytest.raises(ReplayUnavailable):
        _replay(tmp_path, first)
    second = FakeDocker({"create": conflict})
    with pytest.raises(ReplayUnavailable):
        _replay(tmp_path, second)
    names = []
    for docker in (first, second):
        create = docker.argv("create")
        name = create[create.index("--name") + 1]
        assert docker.argv("remove") == ["rm", "-f", name]
        names.append(name)
    assert names[0] != names[1]


def test_a_timed_out_path_inventory_removes_its_throwaway_container(tmp_path: Path) -> None:
    docker = FakeDocker({"path_inventory": subprocess.TimeoutExpired(["docker"], 120.0)})
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker)
    assert caught.value.step == "path_inventory"
    run = docker.argv("path_inventory")
    name = run[run.index("--name") + 1]
    assert re.fullmatch(r"crucible-programbench-[a-z0-9_.-]+-replay-path-[0-9a-f]{12}", name)
    removals = [argv for step, argv, _timeout in docker.calls if step == "remove"]
    assert removals == [["rm", "-f", name], ["rm", "-f", CONTAINER_ID]]


def test_the_path_inventory_container_has_resource_limits(tmp_path: Path) -> None:
    docker = FakeDocker()
    _replay(tmp_path, docker)
    run = docker.argv("path_inventory")
    for flag in ("--cpus", "--memory", "--memory-swap", "--pids-limit"):
        assert flag in run
    assert run[run.index("--memory") + 1] == run[run.index("--memory-swap") + 1]


@pytest.mark.parametrize(
    "members",
    [
        {"compile.sh": b"#!/bin/sh\n", ".git": b"gitdir: elsewhere\n"},
        {"compile.sh": b"#!/bin/sh\n", "sub/.git/config": b"[core]\n"},
    ],
    ids=["top-level-file", "nested-directory"],
)
def test_an_archive_carrying_git_metadata_is_refused_before_docker(
    tmp_path: Path, members: dict[str, bytes]
) -> None:
    docker = FakeDocker()
    with pytest.raises(ReplayUnavailable) as caught:
        _replay(tmp_path, docker, archive=_archive(tmp_path, members))
    assert caught.value.step == "archive"
    assert docker.calls == []


def test_the_prepare_step_refuses_a_git_entry_that_is_not_a_directory(tmp_path: Path) -> None:
    docker = FakeDocker()
    _replay(tmp_path, docker)
    script = docker.argv("prepare")[10]
    assert "if [ -L .git ] || { [ -e .git ] && [ ! -d .git ]; }; then exit 3; fi" in script
    assert "-c core.hooksPath=/dev/null" in script and "-c core.fsmonitor=" in script


def test_read_outcome_rejects_inconsistent_fields() -> None:
    with pytest.raises(ValueError):
        ReadOutcome("regular")
    with pytest.raises(ValueError):
        ReadOutcome("absent", data=b"x")
    with pytest.raises(ValueError):
        ReadOutcome("symlink")
