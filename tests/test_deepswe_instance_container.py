# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.deepswe.instance_container``.

Hermetic — uses ``monkeypatch`` against ``subprocess.run`` to fake
docker CLI invocations, and ``tmp_path`` for the host logs /
workspace dirs. No real docker daemon required.

Coverage:
- docker_available: True / False / not-on-PATH
- check_disk_headroom: pass / fail / env-var override
- pull_image: happy / failure
- setup_instance_container: happy path, resource limits, optional
  host_workspace bind, empty image fail, empty container_id fail
- teardown_instance_container: idempotent (None args, stop+rm,
  stop fails, image_rm fails)
- _run_docker error handling: non-zero rc, TimeoutExpired,
  FileNotFoundError (docker missing)
"""
from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from crucible.products.deepswe import instance_container as ic
from crucible.products.deepswe.dataset import DeepSWEInstance
from crucible.products.deepswe.git_safety import (
    hermetic_container_git_environment,
)


@pytest.fixture(autouse=True)
def _isolate_disk_check_override(monkeypatch):
    """CI's host-protection override must not mask disk-check unit tests."""
    monkeypatch.delenv("CRUCIBLE_DEEPSWE_SKIP_DISK_CHECK", raising=False)
    monkeypatch.setattr(
        ic,
        "resolve_immutable_image",
        lambda image, **kwargs: (
            image.split(":", 1)[0] + "@sha256:" + "a" * 64
        ),
    )
    # Every test reads the Rust toolchain pin afresh.
    monkeypatch.setattr(ic, "_RUST_TOOLCHAIN_PINS", {})
    # The image's PATH is read only where a test asks for it.
    monkeypatch.setattr(ic, "_image_path", lambda image: None)


_READ_IMAGE_PATH = ic._image_path


def _instance(
    *,
    task_id: str = "task-1",
    docker_image: str = "public.ecr.aws/d3j8x8q7/swe-bench-202605:extid",
    cpus: int = 2,
    memory_mb: int = 8192,
    language: str = "python",
) -> DeepSWEInstance:
    """Minimal DeepSWEInstance for container tests."""
    return DeepSWEInstance(
        task_id=task_id,
        ext_id="extid",
        repo="ex/ex",
        repository_url="https://github.com/ex/ex",
        language=language,
        category="feature_request",
        display_title="Title",
        display_description="Desc",
        base_commit_hash="cafebabe" * 5,
        docker_image=docker_image,
        cpus=cpus,
        memory_mb=memory_mb,
        storage_mb=20480,
        build_timeout_sec=1800.0,
        allow_internet=False,
        verifier_timeout_sec=1800.0,
        agent_timeout_sec=5400.0,
        instruction="instruction body",
    )


def _fake_subprocess(rc: int = 0, stdout: str = "", stderr: str = ""):
    """Build a fake subprocess.run that records the docker invocations
    it sees and returns a configurable CompletedProcess."""
    calls: list[list[str]] = []

    def _fake(args, **kwargs):
        calls.append(list(args))
        effective_stdout = stdout
        if (
            len(args) >= 5
            and args[:2] == ["docker", "inspect"]
            and "{{.State.Running}}" in args
            and rc == 0
        ):
            effective_stdout = "true\n"
        elif args[:3] == ["docker", "start", "-a"] and rc == 0:
            # The image's rustup, asked for its default toolchain.
            effective_stdout = "1.92.0-x86_64-unknown-linux-gnu (default)\n"
        return subprocess.CompletedProcess(
            args=args, returncode=rc, stdout=effective_stdout, stderr=stderr,
        )

    _fake.calls = calls  # type: ignore[attr-defined]
    return _fake


# ---------- docker_available ----------


def test_docker_available_true(monkeypatch):
    monkeypatch.setattr(subprocess, "run", _fake_subprocess(rc=0, stdout="25.0.0"))
    assert ic.docker_available() is True


def test_docker_available_false_on_rc(monkeypatch):
    monkeypatch.setattr(subprocess, "run", _fake_subprocess(rc=1))
    assert ic.docker_available() is False


def test_docker_available_false_on_missing_binary(monkeypatch):
    def _enoent(args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory: 'docker'")
    monkeypatch.setattr(subprocess, "run", _enoent)
    assert ic.docker_available() is False


def test_docker_available_false_on_timeout(monkeypatch):
    def _timeout(args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args, timeout=kwargs.get("timeout", 0))
    monkeypatch.setattr(subprocess, "run", _timeout)
    assert ic.docker_available() is False


# ---------- check_disk_headroom ----------


def test_check_disk_headroom_above_threshold(monkeypatch):
    """Plenty of disk → pass silently."""
    class _Usage:
        free = 100 * (1024 ** 3)  # 100 GB
    monkeypatch.setattr("crucible.products.deepswe.instance_container._disk_check_path",
                        lambda: "/")
    monkeypatch.setattr("crucible.products.deepswe.instance_container.shutil.disk_usage",
                        lambda _: _Usage())
    ic.check_disk_headroom(min_gb=10.0)  # no raise


def test_check_disk_headroom_below_threshold(monkeypatch):
    """Free disk below floor → raise InstanceContainerSetupError
    with reclaim guidance."""
    class _Usage:
        free = 5 * (1024 ** 3)  # 5 GB
    monkeypatch.setattr("crucible.products.deepswe.instance_container._disk_check_path",
                        lambda: "/")
    monkeypatch.setattr("crucible.products.deepswe.instance_container.shutil.disk_usage",
                        lambda _: _Usage())
    with pytest.raises(ic.InstanceContainerSetupError,
                       match=r"free disk 5\.0 GB on / is below"):
        ic.check_disk_headroom(min_gb=10.0)


def test_check_disk_headroom_env_var_override(monkeypatch):
    """CRUCIBLE_DEEPSWE_SKIP_DISK_CHECK=1 silently skips the
    check even when below threshold."""
    class _Usage:
        free = 1 * (1024 ** 3)  # 1 GB — way below
    monkeypatch.setattr("crucible.products.deepswe.instance_container._disk_check_path",
                        lambda: "/")
    monkeypatch.setattr("crucible.products.deepswe.instance_container.shutil.disk_usage",
                        lambda _: _Usage())
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_SKIP_DISK_CHECK", "1")
    ic.check_disk_headroom(min_gb=10.0)  # no raise


def test_check_disk_headroom_env_var_zero_keeps_check_on(monkeypatch):
    """=0 must NOT bypass the check (operator intuition trap —
    bare-presence truthiness would silently disable on =0)."""
    class _Usage:
        free = 1 * (1024 ** 3)
    monkeypatch.setattr("crucible.products.deepswe.instance_container._disk_check_path",
                        lambda: "/")
    monkeypatch.setattr("crucible.products.deepswe.instance_container.shutil.disk_usage",
                        lambda _: _Usage())
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_SKIP_DISK_CHECK", "0")
    with pytest.raises(ic.InstanceContainerSetupError):
        ic.check_disk_headroom(min_gb=10.0)


def test_disk_check_path_env_override(monkeypatch):
    """CRUCIBLE_DEEPSWE_DISK_CHECK_PATH wins over docker info / default."""
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_DISK_CHECK_PATH", "/data")
    assert ic._disk_check_path() == "/data"


def test_disk_check_path_falls_back_to_root_on_docker_failure(monkeypatch):
    """No env override + docker info failing → conservative ``/``."""
    monkeypatch.delenv("CRUCIBLE_DEEPSWE_DISK_CHECK_PATH", raising=False)

    def _boom(*a, **k):
        raise OSError("docker missing")

    monkeypatch.setattr(subprocess, "run", _boom)
    assert ic._disk_check_path() == "/"


# ---------- pull_image ----------


def test_pull_image_happy(monkeypatch):
    fake = _fake_subprocess(rc=0)
    monkeypatch.setattr(subprocess, "run", fake)
    ic.pull_image("public.ecr.aws/d3j8x8q7/swe-bench-202605:abc")
    assert fake.calls == [
        ["docker", "pull", "public.ecr.aws/d3j8x8q7/swe-bench-202605:abc"]
    ]


def test_pull_image_failure(monkeypatch):
    fake = _fake_subprocess(rc=1, stderr="manifest unknown")
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(ic.InstanceContainerSetupError,
                       match=r"deepswe_container\[pull\].*manifest unknown"):
        ic.pull_image("doesnotexist:latest")


# ---------- setup_instance_container ----------


def test_setup_happy_path(tmp_path: Path, monkeypatch):
    """Happy path: pull succeeds, run returns container_id. Verify
    the docker invocations carry --network=none, the logs bind-
    mount, and resource limits."""
    fake = _fake_subprocess(rc=0, stdout="abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)

    container_id = ic.setup_instance_container(
        _instance(),
        host_logs_dir=tmp_path / "logs",
    )
    assert container_id == "abc123"
    assert len(fake.calls) == 3  # pull + run + readiness inspect

    # First call: pull
    assert fake.calls[0][0:2] == ["docker", "pull"]
    # Second call: run
    run_args = fake.calls[1]
    assert run_args[0] == "docker"
    assert "run" in run_args
    assert "--network=none" in run_args
    assert "--read-only" in run_args
    assert run_args[run_args.index("--cap-drop") + 1] == "ALL"
    retained_capabilities = {
        run_args[index + 1]
        for index, argument in enumerate(run_args[:-1])
        if argument == "--cap-add"
    }
    assert retained_capabilities == {"SETUID", "SETGID", "KILL"}
    assert "no-new-privileges" in run_args
    assert "--pids-limit" in run_args
    assert "--ulimit" in run_args
    assert not any("nproc=" in argument for argument in run_args)
    assert "nofile=4096:4096" in run_args
    assert "--user" in run_args
    assert "--tmpfs" in run_args
    assert run_args[run_args.index("--entrypoint") + 1] == "/bin/sleep"
    assert "sleep" not in run_args
    assert run_args[-1] == "infinity"
    # Logs bind-mount
    assert any("-v" == a and ":/logs:rw" in run_args[i + 1]
               for i, a in enumerate(run_args[:-1]))
    # No /app bind-mount in this test
    assert not any(":/app:rw" in a for a in run_args)
    # Resource limits
    assert "--cpus" in run_args and "2" in run_args
    assert "--memory" in run_args and "8192m" in run_args


_IMAGE_ENV = [
    "PATH=/app/node_modules/.bin:/root/.cargo/bin:/root/.local/bin:"
    "/usr/local/bin:/usr/bin:/bin",
    "LANG=C.UTF-8",
]


def _image_env_subprocess(image_env: object = _IMAGE_ENV):
    """A docker fake that also answers the image environment inspect."""

    calls: list[list[str]] = []

    def _fake(args, **kwargs):  # noqa: ARG001
        calls.append(list(args))
        stdout = "abc123\n"
        if args[:3] == ["docker", "image", "inspect"]:
            stdout = (
                image_env if isinstance(image_env, str)
                else json.dumps(image_env)
            ) + "\n"
        elif args[:2] == ["docker", "inspect"]:
            stdout = "true\n"
        elif args[:3] == ["docker", "start", "-a"]:
            stdout = "1.92.0-x86_64-unknown-linux-gnu (default)\n"
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout=stdout, stderr="",
        )

    _fake.calls = calls  # type: ignore[attr-defined]
    return _fake


def _run_environment(run_args: list[str]) -> dict[str, str]:
    return dict(
        run_args[index + 1].split("=", 1)
        for index, argument in enumerate(run_args[:-1])
        if argument == "--env"
    )


def _start(kind: str, tmp_path: Path, **instance) -> str:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".git").mkdir()
    logs = tmp_path / "logs"
    if kind == "authoring":
        return ic.start_authoring_container(
            _instance(**instance), host_workspace=ws, host_logs_dir=logs,
        )
    if kind == "verifier":
        tests = tmp_path / "hidden"
        tests.mkdir()
        return ic.start_verifier_container(
            _instance(**instance), host_workspace=ws, host_logs_dir=logs,
            host_tests_dir=tests,
        )
    return ic.start_patch_render_container(
        _instance(**instance), host_workspace=ws,
    )


@pytest.mark.parametrize("kind", ["authoring", "verifier", "render"])
def test_non_root_container_names_the_user_and_drops_unsearchable_path(
    tmp_path: Path, monkeypatch, kind: str,
):
    monkeypatch.setattr(ic.os, "getuid", lambda: 1234)
    monkeypatch.setattr(ic, "_image_path", _READ_IMAGE_PATH)
    fake = _image_env_subprocess()
    monkeypatch.setattr(subprocess, "run", fake)

    assert _start(kind, tmp_path) == "abc123"

    actions = [call[1] for call in fake.calls]
    assert actions[:3] == ["pull", "image", "run"]
    inspect = fake.calls[1]
    assert inspect == [
        "docker", "image", "inspect", "--format", "{{json .Config.Env}}",
        "public.ecr.aws/d3j8x8q7/swe-bench-202605@sha256:" + "a" * 64,
    ]
    run_args = fake.calls[2]
    environment = _run_environment(run_args)
    assert environment["USER"] == "crucible"
    assert environment["LOGNAME"] == "crucible"
    # Only the entries under root's home go; the image's own order stays.
    assert environment["PATH"] == (
        "/app/node_modules/.bin:/usr/local/bin:/usr/bin:/bin"
    )
    assert environment["HOME"] == "/tmp/home"
    # The isolation is unchanged: non-root, offline, read-only, no caps.
    assert run_args[run_args.index("--user") + 1] == f"1234:{ic.os.getgid()}"
    assert "--network=none" in run_args
    assert "--read-only" in run_args
    assert run_args[run_args.index("--cap-drop") + 1] == "ALL"
    assert "no-new-privileges" in run_args
    # The grading and rendering lanes derive the same values from it.
    hermetic = hermetic_container_git_environment(
        [f"{key}={value}" for key, value in environment.items()],
        runtime_uid=1234,
    )
    assert hermetic["USER"] == hermetic["LOGNAME"] == "crucible"
    assert "/root/.cargo/bin" not in hermetic["PATH"].split(":")


def test_root_container_is_started_as_before(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(ic.os, "getuid", lambda: 0)

    def _no_image_read(image):
        raise AssertionError("a root container reads no image environment")

    monkeypatch.setattr(ic, "_image_path", _no_image_read)
    fake = _image_env_subprocess()
    monkeypatch.setattr(subprocess, "run", fake)

    _start("authoring", tmp_path)

    assert [call[1] for call in fake.calls] == ["pull", "run", "inspect"]
    environment = _run_environment(fake.calls[1])
    assert set(environment) == {"HOME", "PYTHONDONTWRITEBYTECODE"}


def test_non_root_container_keeps_a_searchable_image_path(
    tmp_path: Path, monkeypatch,
):
    monkeypatch.setattr(ic.os, "getuid", lambda: 1234)
    monkeypatch.setattr(ic, "_image_path", _READ_IMAGE_PATH)
    fake = _image_env_subprocess(["PATH=/usr/local/bin:/usr/bin:/bin"])
    monkeypatch.setattr(subprocess, "run", fake)

    _start("authoring", tmp_path)

    environment = _run_environment(fake.calls[2])
    # Docker keeps the image's PATH as it is; only the user name is added.
    assert "PATH" not in environment
    assert environment["USER"] == environment["LOGNAME"] == "crucible"


def test_non_root_container_without_image_env_adds_only_the_user_name(
    tmp_path: Path, monkeypatch,
):
    monkeypatch.setattr(ic.os, "getuid", lambda: 1234)
    monkeypatch.setattr(ic, "_image_path", _READ_IMAGE_PATH)
    fake = _image_env_subprocess("null")
    monkeypatch.setattr(subprocess, "run", fake)

    _start("authoring", tmp_path)

    environment = _run_environment(fake.calls[2])
    assert "PATH" not in environment
    assert environment["USER"] == "crucible"


@pytest.mark.parametrize("answer", ["not json", '{"PATH": "/usr/bin"}', '["PATH"]'])
def test_unreadable_image_environment_fails_setup(
    tmp_path: Path, monkeypatch, answer: str,
):
    monkeypatch.setattr(ic.os, "getuid", lambda: 1234)
    monkeypatch.setattr(ic, "_image_path", _READ_IMAGE_PATH)
    fake = _image_env_subprocess(answer)
    monkeypatch.setattr(subprocess, "run", fake)

    with pytest.raises(ic.InstanceContainerSetupError, match="image environment"):
        _start("authoring", tmp_path)
    assert not any(call[1] == "run" for call in fake.calls)


def test_non_root_rust_container_keeps_its_staged_path(
    tmp_path: Path, monkeypatch,
):
    monkeypatch.setattr(ic.os, "getuid", lambda: 1234)
    monkeypatch.setattr(ic, "_image_path", _READ_IMAGE_PATH)
    fake = _image_env_subprocess()
    monkeypatch.setattr(subprocess, "run", fake)

    _start("verifier", tmp_path, language="rust")

    # The staged PATH already leaves root's home out: no image read.
    assert not any(call[1] == "image" for call in fake.calls)
    run_args = next(call for call in fake.calls if call[1] == "run")
    paths = [
        run_args[index + 1]
        for index, argument in enumerate(run_args[:-1])
        if argument == "--env" and run_args[index + 1].startswith("PATH=")
    ]
    assert paths == [
        "PATH=/tmp/crucible-rust-immutable/cargo-bin:"
        "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    ]
    assert _run_environment(run_args)["USER"] == "crucible"


def test_setup_registers_run_before_readiness_via_authoring_wrapper(
    tmp_path: Path,
    monkeypatch,
):
    """The daemon reference is registered before any readiness-side work."""

    events: list[tuple[str, str]] = []

    def _fake(args, **kwargs):  # noqa: ARG001
        action = str(args[1])
        events.append(("docker", action))
        stdout = ""
        if action == "run":
            stdout = "authoring-abc123\n"
        elif action == "inspect":
            stdout = "true\n"
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout=stdout,
            stderr="",
        )

    def _register(reference: str) -> None:
        events.append(("register", reference))

    monkeypatch.setattr(subprocess, "run", _fake)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    (workspace / ".git").mkdir()

    assert ic.start_authoring_container(
        _instance(),
        host_workspace=workspace,
        host_logs_dir=tmp_path / "logs",
        register_container=_register,
    ) == "authoring-abc123"

    assert events == [
        ("docker", "pull"),
        ("docker", "run"),
        ("register", "authoring-abc123"),
        ("docker", "inspect"),
    ]


def test_setup_registration_failure_force_removes_before_readiness(
    tmp_path: Path,
    monkeypatch,
):
    calls: list[list[str]] = []

    def _fake(args, **kwargs):  # noqa: ARG001
        call = list(args)
        calls.append(call)
        stdout = "run-abc123\n" if call[1] == "run" else ""
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout=stdout,
            stderr="",
        )

    def _registration_failure(_reference: str) -> None:
        raise RuntimeError("registration journal unavailable")

    monkeypatch.setattr(subprocess, "run", _fake)

    with pytest.raises(
        ic.InstanceContainerSetupError,
        match="registration journal unavailable",
    ):
        ic.setup_instance_container(
            _instance(),
            host_logs_dir=tmp_path / "logs",
            register_container=_registration_failure,
        )

    assert calls[-1] == ["docker", "rm", "-f", "run-abc123"]
    assert not any(call[1] == "inspect" for call in calls)


def test_setup_registration_and_cleanup_failures_are_both_preserved(
    tmp_path: Path,
    monkeypatch,
):
    def _fake(args, **kwargs):  # noqa: ARG001
        action = args[1]
        if action == "run":
            return subprocess.CompletedProcess(
                args=args,
                returncode=0,
                stdout="run-abc123\n",
                stderr="",
            )
        if action == "rm":
            return subprocess.CompletedProcess(
                args=args,
                returncode=1,
                stdout="",
                stderr="daemon cleanup denied",
            )
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout="",
            stderr="",
        )

    def _registration_failure(_reference: str) -> None:
        raise RuntimeError("registration write failed")

    monkeypatch.setattr(subprocess, "run", _fake)

    with pytest.raises(ic.InstanceContainerSetupError) as exc_info:
        ic.setup_instance_container(
            _instance(),
            host_logs_dir=tmp_path / "logs",
            register_container=_registration_failure,
        )

    message = str(exc_info.value)
    assert "registration write failed" in message
    assert "force-remove cleanup also failed" in message
    assert "daemon cleanup denied" in message
    cleanup_error = exc_info.value.__cause__
    assert isinstance(cleanup_error, ic.InstanceContainerSetupError)
    assert isinstance(cleanup_error.__context__, RuntimeError)
    assert str(cleanup_error.__context__) == "registration write failed"


def test_setup_with_host_workspace(tmp_path: Path, monkeypatch):
    """``host_workspace`` set → /app bind-mount appears in docker
    run args."""
    fake = _fake_subprocess(rc=0, stdout="abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".git").mkdir()
    logs = tmp_path / "logs"

    ic.setup_instance_container(
        _instance(),
        host_logs_dir=logs,
        host_workspace=ws,
    )
    run_args = fake.calls[1]
    assert any(":/app:rw" in a for a in run_args)
    assert any(":/logs:rw" in a for a in run_args)
    assert "--memory-swap" in run_args
    assert "io.crucible.managed=true" in run_args


def test_rust_setup_stages_nonroot_toolchain_and_probes_exact_environment(
    tmp_path: Path,
    monkeypatch,
):
    fake = _fake_subprocess(rc=0, stdout="abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)

    container_id = ic.setup_instance_container(
        _instance(language="rust"),
        host_logs_dir=tmp_path / "logs",
    )

    assert container_id == "abc123"
    run_args = next(call for call in fake.calls if call[:2] == ["docker", "run"])
    assert "CARGO_HOME=/tmp/crucible-cargo-home" in run_args
    assert "RUSTUP_HOME=/tmp/crucible-rust-immutable/rustup" in run_args
    assert "CARGO_TARGET_DIR=/app/target" in run_args
    assert any(
        argument.startswith(
            "PATH=/tmp/crucible-rust-immutable/cargo-bin:"
        )
        for argument in run_args
    )
    assert run_args[run_args.index("--user") + 1] == (
        f"{ic.os.getuid()}:{ic.os.getgid()}"
    )

    immutable = next(
        call for call in fake.calls
        if "test -x /root/.cargo/bin/cargo" in call[-1]
    )
    assert immutable[1:4] == ["exec", "--user", "0:0"]
    assert "/root/.cargo" in immutable[-1]
    assert "/root/.rustup" in immutable[-1]
    assert "/root/.ssh" not in immutable[-1]
    mutable = next(
        call for call in fake.calls
        if "cp -R" in call[-1] and "/tmp/crucible-cargo-home" in call[-1]
    )
    runtime_user = f"{ic.os.getuid()}:{ic.os.getgid()}"
    assert mutable[1:4] == ["exec", "--user", runtime_user]
    probe = next(
        call for call in fake.calls if "cargo --version" in call[-1]
    )
    assert probe[1:4] == ["exec", "--user", runtime_user]
    assert "CARGO_HOME=/tmp/crucible-cargo-home" in probe
    assert "CARGO_TARGET_DIR=/app/target" in probe


def _rust_lanes(fake) -> tuple[list[str], list[str], dict[str, str]]:
    """The docker run arguments, the probe and the hermetic exec lane."""

    run_args = next(call for call in fake.calls if call[:2] == ["docker", "run"])
    probe = next(call for call in fake.calls if "cargo --version" in call[-1])
    container_env = [
        run_args[index + 1]
        for index, argument in enumerate(run_args)
        if argument == "--env"
    ]
    return run_args, probe, hermetic_container_git_environment(container_env)


def test_rust_environment_keeps_the_staged_download_cache(
    tmp_path: Path,
    monkeypatch,
):
    """Cargo >= 1.88 deletes downloads last used more than three months
    ago.  The staged Cargo home carries the image's last-use dates, so the
    first cargo command of a gate would delete most of them and the gate
    would then try to download offline.  The automatic clean is off in the
    container, the probe and the hermetic lane."""

    fake = _fake_subprocess(rc=0, stdout="abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)
    ic.setup_instance_container(
        _instance(language="rust"),
        host_logs_dir=tmp_path / "logs",
    )

    run_args, probe, hermetic = _rust_lanes(fake)
    assert "CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never" in run_args
    assert "CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never" in probe
    assert hermetic["CARGO_CACHE_AUTO_CLEAN_FREQUENCY"] == "never"


def test_rust_environment_keeps_cargo_offline(
    tmp_path: Path,
    monkeypatch,
):
    """The containers have no network; a cargo command the runner builds
    then fails fast on a missing crate instead of retrying the network."""

    fake = _fake_subprocess(rc=0, stdout="abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)
    ic.setup_instance_container(
        _instance(language="rust"),
        host_logs_dir=tmp_path / "logs",
    )

    run_args, probe, hermetic = _rust_lanes(fake)
    assert "CARGO_NET_OFFLINE=true" in run_args
    assert "CARGO_NET_OFFLINE=true" in probe
    assert hermetic["CARGO_NET_OFFLINE"] == "true"


def test_rust_environment_turns_husky_rs_hooks_off(
    tmp_path: Path,
    monkeypatch,
):
    """husky-rs's build script runs ``git config core.hooksPath``, which
    fails on the read-only ``.git`` of the authoring container.  Its own
    switch reaches every lane, also the commands the adversarial phase
    builds itself, which carry no override."""

    fake = _fake_subprocess(rc=0, stdout="abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)
    ic.setup_instance_container(
        _instance(language="rust"),
        host_logs_dir=tmp_path / "logs",
    )

    run_args, probe, hermetic = _rust_lanes(fake)
    assert "NO_HUSKY_HOOKS=1" in run_args
    assert "NO_HUSKY_HOOKS=1" in probe
    assert hermetic["NO_HUSKY_HOOKS"] == "1"


def _rust_pin_fake(*, answer: str = "1.92.0-x86_64-unknown-linux-gnu (default)\n",
                   answer_rc: int = 0):
    calls: list[list[str]] = []

    def fake(args, **kwargs):  # noqa: ARG001
        call = list(args)
        calls.append(call)
        stdout = "abc123\n"
        if call[:2] == ["docker", "inspect"] and "{{.State.Running}}" in call:
            stdout = "true\n"
        elif call[:2] == ["docker", "create"]:
            stdout = "rustprobe\n"
        elif call[:3] == ["docker", "start", "-a"]:
            if answer_rc:
                return subprocess.CompletedProcess(
                    args=args, returncode=answer_rc, stdout="",
                    stderr="rustup: no default toolchain",
                )
            stdout = answer
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout=stdout, stderr="",
        )

    fake.calls = calls  # type: ignore[attr-defined]
    return fake


@pytest.mark.parametrize("protect_git_metadata", [True, False])
def test_rust_setup_pins_the_image_default_toolchain_read_outside_app(
    tmp_path: Path,
    monkeypatch,
    protect_git_metadata: bool,
):
    """A rust-toolchain file in the checkout (a ``[toolchain] path``) would
    let a program of the model's own answer every cargo command.  Before the
    container starts, a registered, offline, read-only throwaway of the image
    asks its rustup for the default toolchain from ``/``; the value pins
    every lane and is recorded beside the image digest."""

    fake = _rust_pin_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    registered: list[str] = []
    ic.setup_instance_container(
        _instance(language="rust"),
        host_logs_dir=tmp_path / "logs",
        register_container=registered.append,
        protect_git_metadata=protect_git_metadata,
    )

    create = next(call for call in fake.calls if call[:2] == ["docker", "create"])
    assert "--network=none" in create and "--read-only" in create
    assert create[create.index("--cap-drop") + 1] == "ALL"
    assert create[create.index("--user") + 1] == "0:0"
    assert "cd / " in create[-1] and "rustup default" in create[-1]
    assert "/app" not in create[-1]
    assert registered[0] == "rustprobe"
    run_args, probe, hermetic = _rust_lanes(fake)
    assert fake.calls.index(["docker", "rm", "-f", "rustprobe"]) < (
        fake.calls.index(run_args)
    )
    pin = "RUSTUP_TOOLCHAIN=1.92.0-x86_64-unknown-linux-gnu"
    assert pin in run_args
    assert pin in probe
    assert hermetic["RUSTUP_TOOLCHAIN"] == "1.92.0-x86_64-unknown-linux-gnu"
    assert (
        "io.crucible.rust-toolchain=1.92.0-x86_64-unknown-linux-gnu"
        in run_args
    )


def test_rust_patch_renderer_is_pinned_too(tmp_path: Path, monkeypatch):
    fake = _rust_pin_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ic.start_patch_render_container(
        _instance(language="rust"), host_workspace=workspace,
    )
    run_args = next(call for call in fake.calls if call[:2] == ["docker", "run"])
    assert "RUSTUP_TOOLCHAIN=1.92.0-x86_64-unknown-linux-gnu" in run_args


@pytest.mark.parametrize(
    ("answer", "answer_rc"),
    [
        ("", 0),
        ("no default toolchain configured\n", 0),
        ("/app/forged (default)\n", 0),
        ("", 1),
    ],
)
def test_rust_setup_fails_closed_without_a_readable_default_toolchain(
    tmp_path: Path,
    monkeypatch,
    answer: str,
    answer_rc: int,
):
    fake = _rust_pin_fake(answer=answer, answer_rc=answer_rc)
    monkeypatch.setattr(subprocess, "run", fake)

    with pytest.raises(ic.RustToolchainUnavailable):
        ic.setup_instance_container(
            _instance(language="rust"),
            host_logs_dir=tmp_path / "logs",
            protect_git_metadata=True,
        )

    assert ["docker", "rm", "-f", "rustprobe"] in fake.calls
    assert not any(call[:2] == ["docker", "run"] for call in fake.calls)


@pytest.mark.parametrize("container", ["verifier", "renderer"])
def test_rust_pin_failure_after_authoring_is_an_ordinary_setup_error(
    tmp_path: Path,
    monkeypatch,
    container: str,
):
    """The toolchain status means a stop before Architect started: only the
    baseline and authoring containers raise it for an unreadable pin.  The
    verification container and the patch renderer start after Architect, so
    there the same failure is a setup error of that container, named."""

    fake = _rust_pin_fake(answer="", answer_rc=1)
    monkeypatch.setattr(subprocess, "run", fake)
    workspace = _workspace(tmp_path, "verifier")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    with pytest.raises(ic.InstanceContainerSetupError) as raised:
        if container == "verifier":
            ic.start_verifier_container(
                _instance(language="rust"),
                host_workspace=workspace,
                host_logs_dir=tmp_path / "logs",
                host_tests_dir=tests_dir,
            )
        else:
            ic.start_patch_render_container(
                _instance(language="rust"), host_workspace=workspace,
            )
    assert not isinstance(raised.value, ic.RustToolchainUnavailable)
    assert "Rust toolchain pin" in str(raised.value)
    assert ["docker", "rm", "-f", "rustprobe"] in fake.calls
    assert not any(call[:2] == ["docker", "run"] for call in fake.calls)


def test_rust_pin_is_read_once_per_image_digest(tmp_path: Path, monkeypatch):
    """The pin is a function of the immutable image.  Once the baseline read
    it, the verification container and the patch renderer of the same image
    start no throwaway (one failure point less after the hidden verifier's
    one-shot authority is consumed), and still carry the pin.  A failed
    read is not kept."""

    baseline = _workspace(tmp_path, "baseline")
    failing = _rust_pin_fake(answer="", answer_rc=1)
    monkeypatch.setattr(subprocess, "run", failing)
    with pytest.raises(ic.RustToolchainUnavailable):
        ic.start_authoring_container(
            _instance(language="rust"),
            host_workspace=baseline,
            host_logs_dir=tmp_path / "logs",
        )

    fake = _rust_pin_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    ic.start_authoring_container(
        _instance(language="rust"),
        host_workspace=baseline,
        host_logs_dir=tmp_path / "logs",
    )
    assert sum(call[:2] == ["docker", "create"] for call in fake.calls) == 1
    verifier = _workspace(tmp_path, "verifier")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    ic.start_verifier_container(
        _instance(language="rust"),
        host_workspace=verifier,
        host_logs_dir=tmp_path / "verifier-logs",
        host_tests_dir=tests_dir,
    )
    ic.start_patch_render_container(
        _instance(language="rust"), host_workspace=verifier,
    )
    assert sum(call[:2] == ["docker", "create"] for call in fake.calls) == 1
    runs = [call for call in fake.calls if call[:2] == ["docker", "run"]]
    assert len(runs) == 3
    for run_args in runs:
        assert "RUSTUP_TOOLCHAIN=1.92.0-x86_64-unknown-linux-gnu" in run_args


@pytest.mark.parametrize("language", ["go", "javascript"])
def test_staging_failure_with_failed_cleanup_is_not_a_rust_status(
    tmp_path: Path,
    monkeypatch,
    language: str,
):
    """A Go or JavaScript staging failure whose own cleanup also fails is a
    setup error of that container; the toolchain status belongs to Rust."""

    def fake(args, **kwargs):  # noqa: ARG001
        call = list(args)
        if call[:2] == ["docker", "inspect"] and "{{.State.Running}}" in call:
            stdout = "true\n"
        elif call[:2] == ["docker", "create"]:
            stdout = "probe\n"
        elif call[:3] == ["docker", "start", "-a"]:
            stdout = "present\n"
        elif call[:2] == ["docker", "exec"] or call[:4] == [
            "docker", "rm", "-f", "abc123",
        ]:
            return subprocess.CompletedProcess(
                args=args, returncode=1, stdout="", stderr="refused",
            )
        else:
            stdout = "abc123\n"
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout=stdout, stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(ic.InstanceContainerSetupError) as raised:
        ic.setup_instance_container(
            _instance(language=language),
            host_logs_dir=tmp_path / "logs",
        )
    assert "cleanup also failed" in str(raised.value)
    assert not isinstance(raised.value, ic.RustToolchainUnavailable)


def test_rust_bootstrap_failure_with_failed_cleanup_keeps_the_rust_status(
    tmp_path: Path,
    monkeypatch,
):
    inner = _rust_pin_fake()

    def fake(args, **kwargs):
        call = list(args)
        if call[:2] == ["docker", "exec"] or call[:4] == [
            "docker", "rm", "-f", "abc123",
        ]:
            return subprocess.CompletedProcess(
                args=args, returncode=1, stdout="", stderr="refused",
            )
        return inner(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(ic.RustToolchainUnavailable, match="cleanup also failed"):
        ic.setup_instance_container(
            _instance(language="rust"),
            host_logs_dir=tmp_path / "logs",
        )


def _workspace(tmp_path: Path, name: str = "candidate") -> Path:
    workspace = tmp_path / "workspaces" / name
    (workspace / ".git").mkdir(parents=True)
    (workspace / "target").mkdir()
    (workspace / "target" / "prebuilt").write_text("", encoding="ascii")
    return workspace


@pytest.mark.parametrize("name", ["baseline", "candidate"])
def test_rust_authoring_builds_outside_the_journaled_checkout(
    tmp_path: Path,
    monkeypatch,
    name: str,
):
    """Cargo rebuilds registry units in a fresh container; a rebuilt
    jemalloc-sys replaces a directory under ``target/`` that holds a
    ``.gitattributes``, which the mutation journal binds by identity.  The
    baseline and authoring containers therefore build into an empty host
    directory beside the checkout (on the quota-counted workspace disk),
    bound at a fixed path outside ``/app``; the checkout's own ``target/``
    is left as populated."""

    fake = _rust_pin_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    workspace = _workspace(tmp_path, name)
    ic.start_authoring_container(
        _instance(language="rust"),
        host_workspace=workspace,
        host_logs_dir=tmp_path / "logs",
    )

    run_args, probe, hermetic = _rust_lanes(fake)
    build_dir = workspace.parent / f"{name}.cargo-target"
    assert build_dir.is_dir() and not any(build_dir.iterdir())
    assert build_dir.stat().st_mode & 0o077 == 0
    assert f"{build_dir}:/cargo-target:rw" in run_args
    # /logs, /app, /app/.git and the build output: one mount more.
    assert run_args.count("-v") == 4
    targets = [a for a in run_args if a.startswith("CARGO_TARGET_DIR=")]
    assert targets == ["CARGO_TARGET_DIR=/cargo-target"]
    assert "CARGO_TARGET_DIR=/cargo-target" in probe
    assert hermetic["CARGO_TARGET_DIR"] == "/cargo-target"
    assert (workspace / "target" / "prebuilt").exists()


def test_rust_build_output_directory_starts_empty_on_a_retry(
    tmp_path: Path,
    monkeypatch,
):
    fake = _rust_pin_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    workspace = _workspace(tmp_path)
    stale = workspace.parent / "candidate.cargo-target" / "debug"
    stale.mkdir(parents=True)
    (stale / "old").write_text("", encoding="ascii")
    ic.start_authoring_container(
        _instance(language="rust"),
        host_workspace=workspace,
        host_logs_dir=tmp_path / "logs",
    )
    assert not any((workspace.parent / "candidate.cargo-target").iterdir())


@pytest.mark.parametrize("failing", ["remove", "mkdir"])
def test_rust_build_output_directory_failure_is_a_setup_error(
    tmp_path: Path,
    monkeypatch,
    failing: str,
):
    fake = _rust_pin_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    workspace = _workspace(tmp_path)

    def _refuse(*args, **kwargs):
        raise PermissionError("refused")

    if failing == "remove":
        monkeypatch.setattr(ic, "remove_rust_build_output_directory", _refuse)
    else:
        (workspace.parent / "candidate.cargo-target").write_text(
            "", encoding="ascii",
        )
        monkeypatch.setattr(ic, "remove_rust_build_output_directory",
                            lambda *args, **kwargs: None)
    with pytest.raises(ic.InstanceContainerSetupError):
        ic.start_authoring_container(
            _instance(language="rust"),
            host_workspace=workspace,
            host_logs_dir=tmp_path / "logs",
        )
    assert not any(call[:2] == ["docker", "run"] for call in fake.calls)


def test_rust_verifier_and_renderer_keep_their_mounts(
    tmp_path: Path,
    monkeypatch,
):
    fake = _rust_pin_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    workspace = _workspace(tmp_path, "verifier")
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    ic.start_verifier_container(
        _instance(language="rust"),
        host_workspace=workspace,
        host_logs_dir=tmp_path / "logs",
        host_tests_dir=tests_dir,
    )
    ic.start_patch_render_container(
        _instance(language="rust"), host_workspace=workspace,
    )
    for run_args in (call for call in fake.calls if call[:2] == ["docker", "run"]):
        assert not any("/cargo-target" in argument for argument in run_args)
        assert "CARGO_TARGET_DIR=/app/target" in run_args
    assert not (workspace.parent / "verifier.cargo-target").exists()


def test_python_authoring_has_no_build_output_mount(
    tmp_path: Path,
    monkeypatch,
):
    fake = _fake_subprocess(rc=0, stdout="abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)
    workspace = _workspace(tmp_path)
    ic.start_authoring_container(
        _instance(), host_workspace=workspace, host_logs_dir=tmp_path / "logs",
    )
    run_args = next(call for call in fake.calls if call[:2] == ["docker", "run"])
    assert not any("/cargo-target" in argument for argument in run_args)
    assert not (workspace.parent / "candidate.cargo-target").exists()


def test_remove_rust_build_output_directory(tmp_path: Path):
    workspace = _workspace(tmp_path)
    build_dir = workspace.parent / "candidate.cargo-target"
    (build_dir / "debug" / "deps").mkdir(parents=True)
    (build_dir / "debug" / "deps" / "lib.rlib").write_text("", encoding="ascii")
    os.chmod(build_dir / "debug" / "deps", 0o500)

    ic.remove_rust_build_output_directory(workspace)
    assert not build_dir.exists()
    assert (workspace / "target" / "prebuilt").exists()
    # Idempotent.
    ic.remove_rust_build_output_directory(workspace)


@pytest.mark.skipif(
    sys.platform != "linux" or os.geteuid() == 0,
    reason="POSIX modes; root bypasses them",
)
@pytest.mark.parametrize(
    ("top_mode", "sub_mode"), [(0o000, 0o700), (0o500, 0o700), (0o700, 0o000)],
)
def test_remove_rust_build_output_directory_restores_owner_access(
    tmp_path: Path,
    top_mode: int,
    sub_mode: int,
):
    """The runtime uid owns the bound directory, so anything running in the
    container can take the owner's access away from its top as well as
    from a directory below it; the removal gives it back first."""

    workspace = _workspace(tmp_path)
    build_dir = workspace.parent / "candidate.cargo-target"
    (build_dir / "debug" / "deps").mkdir(parents=True)
    (build_dir / "debug" / "deps" / "lib.rlib").write_text("", encoding="ascii")
    os.chmod(build_dir / "debug", sub_mode)
    os.chmod(build_dir, top_mode)

    ic.remove_rust_build_output_directory(workspace)
    assert not build_dir.exists()
    assert (workspace / "target" / "prebuilt").exists()


@pytest.mark.skipif(
    sys.platform != "linux" or os.geteuid() == 0,
    reason="POSIX modes; root bypasses them",
)
def test_remove_rust_build_output_directory_removes_a_deep_tree(tmp_path: Path):
    """Anything in the container can nest directories deeper than a
    recursive removal reaches; the removal still gets through them (or
    fails with an OSError, which the cleanup records)."""

    workspace = _workspace(tmp_path)
    build_dir = workspace.parent / "candidate.cargo-target"
    build_dir.mkdir()
    descriptor = os.open(build_dir, os.O_RDONLY)
    try:
        for _ in range(1100):
            os.mkdir("a", dir_fd=descriptor)
            deeper = os.open("a", os.O_RDONLY, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = deeper
    finally:
        os.close(descriptor)
    os.chmod(build_dir, 0o000)

    ic.remove_rust_build_output_directory(workspace)
    assert not build_dir.exists()
    assert (workspace / "target" / "prebuilt").exists()


@pytest.mark.skipif(
    sys.platform != "linux" or os.geteuid() == 0,
    reason="POSIX modes; root bypasses them",
)
def test_remove_rust_build_output_directory_raises_where_it_cannot(
    tmp_path: Path,
    monkeypatch,
):
    """A directory that cannot be listed or removed is an error, not a skip."""

    workspace = _workspace(tmp_path)
    build_dir = workspace.parent / "candidate.cargo-target"
    (build_dir / "debug").mkdir(parents=True)
    (build_dir / "debug" / "lib.rlib").write_text("", encoding="ascii")
    os.chmod(build_dir / "debug", 0o000)
    # As if a mode could not be given back (another owner, an attribute).
    monkeypatch.setattr(ic.os, "chmod", lambda *args, **kwargs: None)
    try:
        with pytest.raises(PermissionError):
            ic.remove_rust_build_output_directory(workspace)
    finally:
        monkeypatch.undo()
        os.chmod(build_dir / "debug", 0o700)


def test_non_rust_setup_does_not_ask_for_a_toolchain(
    tmp_path: Path,
    monkeypatch,
):
    fake = _rust_pin_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    ic.setup_instance_container(
        _instance(language="python"), host_logs_dir=tmp_path / "logs",
    )
    assert not any(call[:2] == ["docker", "create"] for call in fake.calls)
    run_args = next(call for call in fake.calls if call[:2] == ["docker", "run"])
    assert not any("RUSTUP_TOOLCHAIN" in argument for argument in run_args)


@pytest.mark.skipif(sys.platform != "linux", reason="GNU cp and POSIX modes")
def test_rust_cargo_seed_copy_keeps_execute_bits_and_stays_private(
    tmp_path: Path,
    monkeypatch,
):
    """Registry build scripts (jemalloc's ``*.sh``) keep their execute bit
    for the runtime uid; the staged Cargo home stays private to it."""

    real_run = subprocess.run
    fake = _fake_subprocess(rc=0, stdout="abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)
    ic.setup_instance_container(
        _instance(language="rust"),
        host_logs_dir=tmp_path / "logs",
    )
    mutable = next(
        call for call in fake.calls
        if "cp -R" in call[-1] and "/tmp/crucible-cargo-home" in call[-1]
    )

    seed = tmp_path / "seed"
    script = seed / "registry" / "src" / "jemalloc" / "private_symbols.sh"
    script.parent.mkdir(parents=True)
    script.write_text("#!/bin/sh\n", encoding="ascii")
    os.chmod(script, 0o755)
    source = seed / "registry" / "src" / "jemalloc" / "lib.rs"
    source.write_text("", encoding="ascii")
    os.chmod(source, 0o644)
    cargo_home = tmp_path / "cargo-home"
    (tmp_path / "app").mkdir()
    rendered = (
        mutable[-1]
        .replace("/tmp/crucible-rust-cargo-seed", str(seed))
        .replace("/tmp/crucible-cargo-home", str(cargo_home))
        .replace("/app/target", str(tmp_path / "app" / "target"))
    )
    real_run(["/bin/sh", "-c", rendered], check=True)

    staged = cargo_home / "registry" / "src" / "jemalloc"
    assert (staged / "private_symbols.sh").stat().st_mode & 0o777 == 0o700
    assert (staged / "lib.rs").stat().st_mode & 0o777 == 0o600
    assert cargo_home.stat().st_mode & 0o077 == 0


def test_rust_toolchain_probe_failure_removes_started_container(
    tmp_path: Path,
    monkeypatch,
):
    calls: list[list[str]] = []

    def fake(args, **kwargs):  # noqa: ARG001
        call = list(args)
        calls.append(call)
        if (
            call[:2] == ["docker", "inspect"]
            and "{{.State.Running}}" in call
        ):
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout="true\n", stderr="",
            )
        if call[:3] == ["docker", "start", "-a"]:
            return subprocess.CompletedProcess(
                args=args, returncode=0,
                stdout="1.92.0-x86_64-unknown-linux-gnu (default)\n",
                stderr="",
            )
        if "cargo --version" in call[-1]:
            return subprocess.CompletedProcess(
                args=args,
                returncode=127,
                stdout="",
                stderr="cargo: command not found",
            )
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout="abc123\n", stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake)

    with pytest.raises(
        ic.InstanceContainerSetupError,
        match=r"rust_toolchain_probe.*cargo: command not found",
    ):
        ic.setup_instance_container(
            _instance(language="rust"),
            host_logs_dir=tmp_path / "logs",
        )

    assert ["docker", "rm", "-f", "abc123"] in calls


def test_rust_patch_renderer_skips_large_toolchain_stage(
    tmp_path: Path,
    monkeypatch,
):
    fake = _fake_subprocess(rc=0, stdout="abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    assert ic.start_patch_render_container(
        _instance(language="rust"),
        host_workspace=workspace,
    ) == "abc123"

    assert not any(
        "test -x /root/.cargo/bin/cargo" in call[-1]
        for call in fake.calls
    )


def _go_fake(*, has_module_cache: bool = True, probe_rc: int = 0):
    calls: list[list[str]] = []

    def fake(args, **kwargs):  # noqa: ARG001
        call = list(args)
        calls.append(call)
        stdout = "abc123\n"
        if call[:2] == ["docker", "inspect"] and "{{.State.Running}}" in call:
            stdout = "true\n"
        elif call[:2] == ["docker", "create"]:
            stdout = "goprobe\n"
        elif call[:3] == ["docker", "start", "-a"]:
            stdout = "present\n" if has_module_cache else "absent\n"
        elif "go env GOMODCACHE" in call[-1] and probe_rc:
            return subprocess.CompletedProcess(
                args=args, returncode=probe_rc, stdout="",
                stderr="go: command not found",
            )
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout=stdout, stderr="",
        )

    fake.calls = calls  # type: ignore[attr-defined]
    return fake


def test_go_setup_stages_module_cache_for_runtime_user(
    tmp_path: Path,
    monkeypatch,
):
    fake = _go_fake()
    monkeypatch.setattr(subprocess, "run", fake)

    assert ic.setup_instance_container(
        _instance(language="go"),
        host_logs_dir=tmp_path / "logs",
    ) == "abc123"

    # The image is asked first, in a registered, offline, read-only
    # throwaway that is removed again, whether it has root's module cache.
    create = next(call for call in fake.calls if call[:2] == ["docker", "create"])
    assert "--network=none" in create and "--read-only" in create
    assert create[create.index("--cap-drop") + 1] == "ALL"
    assert "test -d /root/go/pkg/mod" in create[-1]
    assert ["docker", "start", "-a", "goprobe"] in fake.calls
    assert ["docker", "rm", "-f", "goprobe"] in fake.calls
    run_args = next(call for call in fake.calls if call[:2] == ["docker", "run"])
    assert fake.calls.index(run_args) > fake.calls.index(
        ["docker", "rm", "-f", "goprobe"],
    )
    assert "GOMODCACHE=/tmp/crucible-go-mod" in run_args
    assert "PATH=/tmp/crucible-go-immutable/bin:" + (
        "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    ) in run_args
    runtime_user = f"{ic.os.getuid()}:{ic.os.getgid()}"
    assert run_args[run_args.index("--user") + 1] == runtime_user
    assert "--network=none" in run_args and "--read-only" in run_args
    # No new mount: the logs bind stays the only one.
    assert run_args.count("-v") == 1
    assert "--mount" not in run_args
    assert run_args.count("--tmpfs") == 1

    seed = next(
        call for call in fake.calls
        if call[:2] == ["docker", "exec"] and "/root/go/pkg/mod" in call[-1]
    )
    assert seed[1:4] == ["exec", "--user", "0:0"]
    assert "/root/go/bin" in seed[-1]
    assert "/root/.ssh" not in seed[-1]
    copy = next(
        call for call in fake.calls
        if "/tmp/crucible-go-mod" in call[-1] and "cp -R" in call[-1]
    )
    assert copy[1:4] == ["exec", "--user", runtime_user]
    assert "go-rwx" in copy[-1]
    cleanup = fake.calls[fake.calls.index(copy) + 1]
    assert cleanup[1:4] == ["exec", "--user", "0:0"]
    # Go writes its cache read-only and root holds no CAP_DAC_OVERRIDE.
    assert "chmod -R u+w" in cleanup[-1] and "rm -rf" in cleanup[-1]
    assert cleanup[-1].index("chmod -R u+w") < cleanup[-1].index("rm -rf")
    probe = next(call for call in fake.calls if "go env GOMODCACHE" in call[-1])
    assert probe[1:4] == ["exec", "--user", runtime_user]
    assert "GOMODCACHE=/tmp/crucible-go-mod" in probe
    assert "go list" not in probe[-1]


def test_go_staging_turns_toolchain_telemetry_off_before_any_go_command(
    tmp_path: Path,
    monkeypatch,
):
    """With telemetry in its default mode, every ``go`` command may start a
    detached upload child that outlives its ``docker exec``; under the
    container's ``sleep`` it stays as a zombie, and the exec supervisor then
    refuses the gate's first command.  Go reads the mode only from its
    config file under the runtime ``HOME``, so the staging turns it off
    there before anything else runs ``go``, and the probe proves it."""

    fake = _go_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    ic.setup_instance_container(
        _instance(language="go"),
        host_logs_dir=tmp_path / "logs",
    )

    runtime_user = f"{ic.os.getuid()}:{ic.os.getgid()}"
    go_commands = [
        call for call in fake.calls
        if call[:2] == ["docker", "exec"]
        and ("go" in call or re.search(r"(^|[\s;&|(])go\s", call[-1]))
    ]
    assert go_commands, "the staging and the probe run go"
    assert go_commands[0] == [
        "docker", "exec", "--user", runtime_user, "abc123",
        "go", "telemetry", "off",
    ]
    probe = next(call for call in fake.calls if "go env GOMODCACHE" in call[-1])
    assert go_commands[1] == probe
    assert 'test "$(go env GOTELEMETRY)" = "off"' in probe[-1]


def test_go_runtime_environment_keeps_telemetry_child_off_under_any_home(
    tmp_path: Path,
    monkeypatch,
):
    """The mode file covers only ``go`` run with ``HOME=/tmp/home``; a project
    test or a command that sets its own HOME would start the upload child
    again.  x/telemetry starts no child when ``GO_TELEMETRY_CHILD=2``, so the
    staged Go environment carries it into the container, the probe and the
    hermetic lane."""

    fake = _go_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    ic.setup_instance_container(
        _instance(language="go"),
        host_logs_dir=tmp_path / "logs",
    )

    run_args = next(call for call in fake.calls if call[:2] == ["docker", "run"])
    assert "GO_TELEMETRY_CHILD=2" in run_args
    probe = next(call for call in fake.calls if "go env GOMODCACHE" in call[-1])
    assert "GO_TELEMETRY_CHILD=2" in probe
    container_env = [
        run_args[index + 1]
        for index, argument in enumerate(run_args)
        if argument == "--env"
    ]
    hermetic = hermetic_container_git_environment(container_env)
    assert hermetic["GO_TELEMETRY_CHILD"] == "2"


@pytest.mark.skipif(sys.platform != "linux", reason="GNU cp and POSIX modes")
def test_go_module_seed_copy_keeps_execute_bits_and_stays_private(
    tmp_path: Path,
    monkeypatch,
):
    """A module file that ships with its execute bit keeps it for the
    runtime uid; the staged cache stays private to it and the read-only
    seed can still be removed afterwards."""

    real_run = subprocess.run
    fake = _go_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    ic.setup_instance_container(
        _instance(language="go"),
        host_logs_dir=tmp_path / "logs",
    )
    copy = next(
        call for call in fake.calls
        if "/tmp/crucible-go-mod" in call[-1] and "cp -R" in call[-1]
    )
    cleanup = fake.calls[fake.calls.index(copy) + 1]

    seed = tmp_path / "seed"
    module = seed / "example.com" / "tool@v1.0.0"
    module.mkdir(parents=True)
    script = module / "gen.sh"
    script.write_text("#!/bin/sh\n", encoding="ascii")
    os.chmod(script, 0o555)
    source = module / "tool.go"
    source.write_text("package tool\n", encoding="ascii")
    os.chmod(source, 0o444)
    # Go leaves its module directories read-only.
    for directory in (module, module.parent):
        os.chmod(directory, 0o555)
    modcache = tmp_path / "go-mod"

    def _render(command: str) -> str:
        return (
            command
            .replace("/tmp/crucible-go-mod-seed", str(seed))
            .replace("/tmp/crucible-go-mod", str(modcache))
        )

    real_run(["/bin/sh", "-c", _render(copy[-1])], check=True)

    staged = modcache / "example.com" / "tool@v1.0.0"
    assert (staged / "gen.sh").stat().st_mode & 0o777 == 0o700
    assert (staged / "tool.go").stat().st_mode & 0o777 == 0o600
    assert all(
        path.stat().st_mode & 0o077 == 0
        for path in (modcache, *modcache.rglob("*"))
    )

    real_run(["/bin/sh", "-c", _render(cleanup[-1])], check=True)
    assert not seed.exists()


def test_go_setup_without_module_cache_starts_as_before(
    tmp_path: Path,
    monkeypatch,
):
    """An image without root's module cache gets the run arguments of
    before (no Go environment, so its own GOMODCACHE and PATH stay), and
    no staging or probe follows the run."""

    fake = _go_fake(has_module_cache=False)
    monkeypatch.setattr(subprocess, "run", fake)

    assert ic.setup_instance_container(
        _instance(language="go"),
        host_logs_dir=tmp_path / "logs",
    ) == "abc123"
    go_run = next(call for call in fake.calls if call[:2] == ["docker", "run"])

    plain = _go_fake()
    monkeypatch.setattr(subprocess, "run", plain)
    ic.setup_instance_container(
        _instance(language="python"),
        host_logs_dir=tmp_path / "logs",
    )
    python_run = next(call for call in plain.calls if call[:2] == ["docker", "run"])

    def _timeless(call: list[str]) -> list[str]:
        return [a for a in call if not a.startswith("io.crucible.started-ns=")]

    assert _timeless(go_run) == _timeless(python_run)
    assert not any(
        argument.startswith(("GOMODCACHE=", "PATH=")) for argument in go_run
    )
    assert fake.calls[fake.calls.index(go_run) + 1:] == [
        ["docker", "inspect", "--format", "{{.State.Running}}", "abc123"],
    ]


def test_go_probe_failure_removes_started_container(
    tmp_path: Path,
    monkeypatch,
):
    fake = _go_fake(probe_rc=127)
    monkeypatch.setattr(subprocess, "run", fake)

    with pytest.raises(
        ic.InstanceContainerSetupError,
        match=r"go_module_cache_probe.*go: command not found",
    ):
        ic.setup_instance_container(
            _instance(language="go"),
            host_logs_dir=tmp_path / "logs",
        )

    assert ["docker", "rm", "-f", "abc123"] in fake.calls


def test_go_patch_renderer_and_other_languages_skip_module_cache_stage(
    tmp_path: Path,
    monkeypatch,
):
    fake = _go_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    ic.start_patch_render_container(
        _instance(language="go"), host_workspace=workspace,
    )
    ic.setup_instance_container(
        _instance(language="python"), host_logs_dir=tmp_path / "logs",
    )

    assert not any("/root/go/pkg/mod" in call[-1] for call in fake.calls)
    assert not any(call[:2] == ["docker", "create"] for call in fake.calls)
    render_run = next(call for call in fake.calls if call[:2] == ["docker", "run"])
    assert not any(argument.startswith("GOMODCACHE=") for argument in render_run)
    python_run = [call for call in fake.calls if call[1:2] == ["run"]][-1]
    assert not any(argument.startswith("GOMODCACHE=") for argument in python_run)


_PNPM_TOOLS = "/root/.local/share/pnpm/.tools"
_COREPACK = "/root/.cache/node/corepack"


def _pnpm_fake(*, has_tools: bool = True, has_corepack: bool = False):
    calls: list[list[str]] = []

    def fake(args, **kwargs):  # noqa: ARG001
        call = list(args)
        calls.append(call)
        stdout = "abc123\n"
        if call[:2] == ["docker", "inspect"] and "{{.State.Running}}" in call:
            stdout = "true\n"
        elif call[:2] == ["docker", "exec"] and "if test -d" in call[-1]:
            present = (
                has_tools if _PNPM_TOOLS in call[-1] else has_corepack
            )
            stdout = "present\n" if present else "absent\n"
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout=stdout, stderr="",
        )

    fake.calls = calls  # type: ignore[attr-defined]
    return fake


def _timeless(call: list[str]) -> list[str]:
    return [a for a in call if not a.startswith("io.crucible.started-ns=")]


def _python_run_args(tmp_path: Path, monkeypatch) -> list[str]:
    plain = _pnpm_fake()
    monkeypatch.setattr(subprocess, "run", plain)
    ic.setup_instance_container(
        _instance(language="python"), host_logs_dir=tmp_path / "logs",
    )
    return next(call for call in plain.calls if call[:2] == ["docker", "run"])


@pytest.mark.parametrize("language", ["javascript", "typescript"])
@pytest.mark.parametrize(
    ("source", "destination", "has_tools", "has_corepack"),
    [
        (_PNPM_TOOLS, "/tmp/home/.local/share/pnpm/.tools", True, False),
        (_COREPACK, "/tmp/home/.cache/node/corepack", False, True),
    ],
)
def test_pnpm_setup_stages_root_package_manager_for_runtime_user(
    tmp_path: Path,
    monkeypatch,
    language: str,
    source: str,
    destination: str,
    has_tools: bool,
    has_corepack: bool,
):
    """A project that pins its package manager (``packageManager`` in
    package.json) makes the image's pnpm, or corepack's pnpm shim, switch to
    that version below a directory under HOME; the image filled it only
    under root's home, so the runtime uid would try to download it offline.
    Root makes a readable seed, the runtime uid copies it privately, the
    seed goes."""

    fake = _pnpm_fake(has_tools=has_tools, has_corepack=has_corepack)
    monkeypatch.setattr(subprocess, "run", fake)
    assert ic.setup_instance_container(
        _instance(language=language),
        host_logs_dir=tmp_path / "logs",
    ) == "abc123"
    run_args = next(call for call in fake.calls if call[:2] == ["docker", "run"])
    # No new mount and no new environment.
    assert _timeless(run_args) == _timeless(
        _python_run_args(tmp_path, monkeypatch)
    )

    staging = [
        call for call in fake.calls[fake.calls.index(run_args) + 2:]
        if source in call[-1] or destination in call[-1]
        or call[-1].startswith(("/bin/rm", "/bin/chmod"))
    ]
    runtime_user = f"{ic.os.getuid()}:{ic.os.getgid()}"
    assert [call[1:4] for call in staging] == [
        ["exec", "--user", "0:0"],
        ["exec", "--user", runtime_user],
        ["exec", "--user", "0:0"],
    ]
    seed, copy, cleanup = staging
    assert "/root/.ssh" not in seed[-1]
    assert "go-rwx" in copy[-1]
    assert "rm -rf" in cleanup[-1]


def test_pnpm_setup_without_root_package_manager_starts_as_before(
    tmp_path: Path,
    monkeypatch,
):
    fake = _pnpm_fake(has_tools=False, has_corepack=False)
    monkeypatch.setattr(subprocess, "run", fake)
    ic.setup_instance_container(
        _instance(language="typescript"), host_logs_dir=tmp_path / "logs",
    )
    run_args = next(call for call in fake.calls if call[:2] == ["docker", "run"])

    assert _timeless(run_args) == _timeless(
        _python_run_args(tmp_path, monkeypatch)
    )
    after = fake.calls[fake.calls.index(run_args) + 2:]
    # Only the two questions to the container; nothing is copied.
    assert [call[1:4] for call in after] == [["exec", "--user", "0:0"]] * 2
    assert not any("/tmp/home" in call[-1] for call in fake.calls)


def test_pnpm_patch_renderer_and_other_languages_skip_tools_stage(
    tmp_path: Path,
    monkeypatch,
):
    fake = _pnpm_fake()
    monkeypatch.setattr(subprocess, "run", fake)
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    ic.start_patch_render_container(
        _instance(language="typescript"), host_workspace=workspace,
    )
    ic.setup_instance_container(
        _instance(language="python"), host_logs_dir=tmp_path / "logs",
    )
    assert not any(
        "pnpm" in call[-1] or "corepack" in call[-1] for call in fake.calls
    )


@pytest.mark.skipif(sys.platform != "linux", reason="GNU cp and POSIX modes")
@pytest.mark.parametrize(
    ("source", "seed_name", "destination", "private_root"),
    [
        (
            _PNPM_TOOLS, "/tmp/crucible-pnpm-tools-seed",
            "/tmp/home/.local/share/pnpm/.tools", ".local/share/pnpm",
        ),
        (
            _COREPACK, "/tmp/crucible-corepack-seed",
            "/tmp/home/.cache/node/corepack", ".cache/node",
        ),
    ],
)
def test_pnpm_seed_copy_keeps_links_and_modes_and_stays_private(
    tmp_path: Path,
    monkeypatch,
    source: str,
    seed_name: str,
    destination: str,
    private_root: str,
):
    real_run = subprocess.run
    fake = _pnpm_fake(has_tools=True, has_corepack=True)
    monkeypatch.setattr(subprocess, "run", fake)
    ic.setup_instance_container(
        _instance(language="typescript"), host_logs_dir=tmp_path / "logs",
    )
    run_args = next(call for call in fake.calls if call[:2] == ["docker", "run"])
    seed_step, copy, cleanup = [
        call for call in fake.calls[fake.calls.index(run_args) + 2:]
        if source in call[-1] or destination in call[-1]
        or (call[-1].startswith(("/bin/rm", "/bin/chmod")) and seed_name in call[-1])
    ]

    root_dir = tmp_path / "root" / source.removeprefix("/root/")
    version = root_dir / "pnpm" / "9.15.9_tmp_7"
    (version / "bin").mkdir(parents=True)
    executable = version / "bin" / "pnpm"
    executable.write_text("#!/bin/sh\n", encoding="ascii")
    os.chmod(executable, 0o755)
    (version / "package.json").write_text("{}", encoding="ascii")
    os.chmod(version / "package.json", 0o644)
    (root_dir / "pnpm" / "9.15.9").symlink_to("9.15.9_tmp_7")
    # A directory without owner write: removing the seed must not need
    # CAP_DAC_OVERRIDE, which the container's root does not hold.
    locked = version / "locked"
    locked.mkdir()
    (locked / "file").write_text("", encoding="ascii")
    os.chmod(locked, 0o555)
    seed = tmp_path / "seed"
    home = tmp_path / "home"

    def _render(command: str) -> str:
        return (
            command
            .replace(source, str(root_dir))
            .replace(seed_name, str(seed))
            .replace("/tmp/home", str(home))
        )

    answer = real_run(
        ["/bin/sh", "-c", _render(seed_step[-1])],
        check=True, capture_output=True, text=True,
    )
    assert answer.stdout.strip() == "present"
    real_run(["/bin/sh", "-c", _render(copy[-1])], check=True)
    real_run(["/bin/sh", "-c", _render(cleanup[-1])], check=True)

    staged = home / destination.removeprefix("/tmp/home/") / "pnpm"
    assert os.readlink(staged / "9.15.9") == "9.15.9_tmp_7"
    assert (staged / "9.15.9" / "bin" / "pnpm").stat().st_mode & 0o777 == 0o700
    assert (staged / "9.15.9" / "package.json").stat().st_mode & 0o777 == 0o600
    private = home / private_root
    assert all(
        path.lstat().st_mode & 0o077 == 0
        for path in (private, *private.rglob("*"))
        if not path.is_symlink()
    )
    assert not seed.exists()
    assert "/bin/chmod -R u+w" in cleanup[-1]

    # Without the directory the root step answers "absent" and copies nothing.
    os.chmod(locked, 0o755)
    real_run(["/bin/rm", "-rf", str(tmp_path / "root")], check=True)
    answer = real_run(
        ["/bin/sh", "-c", _render(seed_step[-1])],
        check=True, capture_output=True, text=True,
    )
    assert answer.stdout.strip() == "absent"
    assert not seed.exists()


def test_setup_creates_missing_logs_dir(tmp_path: Path, monkeypatch):
    """host_logs_dir auto-creates if missing (idempotent setup
    against partial prior state). Also pre-creates the verifier/
    and artifacts/ subdirs that test.sh expects."""
    fake = _fake_subprocess(rc=0, stdout="abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)
    logs = tmp_path / "logs-new"
    assert not logs.exists()
    ic.setup_instance_container(_instance(), host_logs_dir=logs)
    assert logs.is_dir()
    # Step 5 (`echo 1 > /logs/verifier/reward.txt`) needs this:
    assert (logs / "verifier").is_dir()
    # Step 0 also pre-creates inside the container, but we pre-create
    # on host too in case the bind-mount lands before mkdir.
    assert (logs / "artifacts").is_dir()


def test_setup_with_host_tests_dir(tmp_path: Path, monkeypatch):
    """host_tests_dir → -v <path>:/tests:ro in docker run args.
    Required for any verify step — the verifier shell
    (/tests/test.sh) lives in the deep-swe clone, NOT in the
    image."""
    fake = _fake_subprocess(rc=0, stdout="abc\n")
    monkeypatch.setattr(subprocess, "run", fake)
    tests = tmp_path / "tests"
    tests.mkdir()
    ic.setup_instance_container(
        _instance(), host_logs_dir=tmp_path / "logs",
        host_tests_dir=tests,
    )
    run_args = fake.calls[1]
    assert any(f"{tests}:/tests:ro" in a for a in run_args)
    # No /solution mount in this test
    assert not any(":/solution:" in a for a in run_args)


def test_setup_with_host_solution_dir(tmp_path: Path, monkeypatch):
    """host_solution_dir → -v <path>:/solution:ro. ONLY used by
    the verifier pilot — passing this in cascade mode would be
    gold-solution leakage. The setup function accepts it but
    callers are responsible for the leakage check."""
    fake = _fake_subprocess(rc=0, stdout="abc\n")
    monkeypatch.setattr(subprocess, "run", fake)
    sol = tmp_path / "solution"
    sol.mkdir()
    ic.setup_instance_container(
        _instance(), host_logs_dir=tmp_path / "logs",
        host_solution_dir=sol,
    )
    run_args = fake.calls[1]
    assert any(f"{sol}:/solution:ro" in a for a in run_args)


def test_setup_host_tests_dir_missing_fails(tmp_path: Path):
    """host_tests_dir pointing at a non-directory fails fast with
    a message naming the expected source (deep-swe clone path)."""
    with pytest.raises(ic.InstanceContainerSetupError,
                       match="host_tests_dir.*not a directory"):
        ic.setup_instance_container(
            _instance(),
            host_logs_dir=tmp_path / "logs",
            host_tests_dir=tmp_path / "nonexistent",
        )


def test_setup_host_solution_dir_missing_mentions_leakage(tmp_path: Path):
    """host_solution_dir non-directory error message must call out
    the gold-solution-leakage risk so the operator notices if they
    accidentally passed it in cascade mode."""
    with pytest.raises(ic.InstanceContainerSetupError,
                       match="GOLD-SOLUTION LEAKAGE"):
        ic.setup_instance_container(
            _instance(),
            host_logs_dir=tmp_path / "logs",
            host_solution_dir=tmp_path / "nonexistent",
        )


def test_setup_with_container_name(tmp_path: Path, monkeypatch):
    """Explicit container_name → --name in docker run."""
    fake = _fake_subprocess(rc=0, stdout="abc\n")
    monkeypatch.setattr(subprocess, "run", fake)
    ic.setup_instance_container(
        _instance(), host_logs_dir=tmp_path / "logs",
        container_name="my-task",
    )
    run_args = fake.calls[1]
    assert "--name" in run_args and "my-task" in run_args


def test_setup_empty_image_fails(tmp_path: Path):
    """DeepSWEInstance with empty docker_image fails fast (would
    be a dataset-load-time bug, but defense in depth here)."""
    with pytest.raises(ic.InstanceContainerSetupError,
                       match="empty docker_image"):
        ic.setup_instance_container(
            _instance(docker_image=""),
            host_logs_dir=tmp_path / "logs",
        )


def test_setup_empty_container_id_fails(tmp_path: Path, monkeypatch):
    """docker run returned empty stdout — fail fast rather than
    silently propagate an empty id downstream."""
    monkeypatch.setattr(subprocess, "run", _fake_subprocess(rc=0, stdout="\n"))
    with pytest.raises(ic.InstanceContainerSetupError,
                       match="empty container_id"):
        ic.setup_instance_container(
            _instance(), host_logs_dir=tmp_path / "logs",
        )


def test_setup_pull_failure(tmp_path: Path, monkeypatch):
    """Pull failure surfaces from _run_docker as
    InstanceContainerSetupError; container is never started."""
    monkeypatch.setattr(subprocess, "run", _fake_subprocess(rc=1, stderr="bad image"))
    with pytest.raises(ic.InstanceContainerSetupError,
                       match=r"\[pull\]"):
        ic.setup_instance_container(
            _instance(), host_logs_dir=tmp_path / "logs",
        )


def test_setup_run_failure(tmp_path: Path, monkeypatch):
    """Pull succeeds but run fails — surfaces cleanly."""
    calls = [0]
    def _fake(args, **kwargs):
        calls[0] += 1
        if calls[0] == 1:
            # pull succeeds
            return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")
        # run fails
        return subprocess.CompletedProcess(
            args=args, returncode=125, stdout="",
            stderr="image specifies platform that does not match")
    monkeypatch.setattr(subprocess, "run", _fake)
    with pytest.raises(ic.InstanceContainerSetupError,
                       match=r"\[run\].*125"):
        ic.setup_instance_container(
            _instance(), host_logs_dir=tmp_path / "logs",
        )


@pytest.mark.parametrize(
    ("inspect_rc", "inspect_stdout", "inspect_stderr", "message"),
    [
        (0, "false\n", "", "not running"),
        (1, "", "Error: No such container: exited", "exited or vanished"),
    ],
)
def test_setup_fails_when_pid1_exits_before_readiness(
    tmp_path: Path,
    monkeypatch,
    inspect_rc: int,
    inspect_stdout: str,
    inspect_stderr: str,
    message: str,
):
    calls: list[list[str]] = []

    def _fake(args, **kwargs):
        calls.append(list(args))
        if args[1] == "pull":
            return subprocess.CompletedProcess(args, 0, stdout="", stderr="")
        if args[1] == "run":
            return subprocess.CompletedProcess(
                args, 0, stdout="short-lived-cid\n", stderr=""
            )
        return subprocess.CompletedProcess(
            args,
            inspect_rc,
            stdout=inspect_stdout,
            stderr=inspect_stderr,
        )

    monkeypatch.setattr(subprocess, "run", _fake)

    with pytest.raises(ic.InstanceContainerSetupError, match=message):
        ic.setup_instance_container(
            _instance(),
            host_logs_dir=tmp_path / "logs",
        )

    assert calls[-1] == [
        "docker", "inspect", "--format", "{{.State.Running}}",
        "short-lived-cid",
    ]


def test_setup_rejects_nonpositive_resource_caps(tmp_path: Path, monkeypatch):
    """Untrusted execution may never inherit host-wide resources."""
    fake = _fake_subprocess(rc=0, stdout="abc\n")
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(
        ic.InstanceContainerSetupError, match="non-positive",
    ):
        ic.setup_instance_container(
            _instance(cpus=0, memory_mb=0),
            host_logs_dir=tmp_path / "logs",
        )


def test_setup_rejects_nested_mount_roots_before_creating_logs(
    tmp_path: Path,
    monkeypatch,
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    logs = workspace / "attacker-logs"

    def _unexpected_docker(*args, **kwargs):
        raise AssertionError("overlap must fail before docker or log writes")

    monkeypatch.setattr(subprocess, "run", _unexpected_docker)

    with pytest.raises(ic.InstanceContainerSetupError, match="roots overlap"):
        ic.setup_instance_container(
            _instance(),
            host_logs_dir=logs,
            host_workspace=workspace,
        )

    assert not logs.exists()


def test_setup_rejects_resolved_alias_overlap_before_log_subdirs(
    tmp_path: Path,
    monkeypatch,
):
    shared = tmp_path / "shared"
    shared.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(shared, target_is_directory=True)

    def _unexpected_docker(*args, **kwargs):
        raise AssertionError("resolved overlap must fail before docker")

    monkeypatch.setattr(subprocess, "run", _unexpected_docker)

    with pytest.raises(ic.InstanceContainerSetupError, match="roots overlap"):
        ic.setup_instance_container(
            _instance(),
            host_logs_dir=alias,
            host_tests_dir=shared,
        )

    assert not (shared / "verifier").exists()
    assert not (shared / "artifacts").exists()


# ---------- start_authoring_container / start_verifier_container ----------


def test_start_authoring_container_no_tests_no_solution(tmp_path: Path, monkeypatch):
    """The authoring container mounts /app + /logs but NEVER /tests or
    /solution — leakage is structural, not policy. Verify the docker run
    args carry neither mount."""
    fake = _fake_subprocess(rc=0, stdout="auth123\n")
    monkeypatch.setattr(subprocess, "run", fake)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".git").mkdir()

    cid = ic.start_authoring_container(
        _instance(),
        host_workspace=ws,
        host_logs_dir=tmp_path / "logs",
    )
    assert cid == "auth123"
    run_args = fake.calls[1]
    assert any(":/app:rw" in a for a in run_args)
    assert any(":/app/.git:ro" in a for a in run_args)
    assert any(":/logs:rw" in a for a in run_args)
    # The whole point: no hidden tests, no gold solution.
    assert not any(":/tests:" in a for a in run_args)
    assert not any(":/solution:" in a for a in run_args)


def test_start_authoring_container_passes_name(tmp_path: Path, monkeypatch):
    fake = _fake_subprocess(rc=0, stdout="auth123\n")
    monkeypatch.setattr(subprocess, "run", fake)
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / ".git").mkdir()
    ic.start_authoring_container(
        _instance(),
        host_workspace=ws,
        host_logs_dir=tmp_path / "logs",
        container_name="auth-task-1",
    )
    run_args = fake.calls[1]
    assert "--name" in run_args and "auth-task-1" in run_args


def test_start_verifier_container_mounts_tests_not_solution(tmp_path: Path, monkeypatch):
    """The verifier container mounts /app + /logs + /tests:ro so
    test.sh can run, but STILL never mounts /solution."""
    fake = _fake_subprocess(rc=0, stdout="verify123\n")
    monkeypatch.setattr(subprocess, "run", fake)
    ws = tmp_path / "ws"
    ws.mkdir()
    tests = tmp_path / "tests"
    tests.mkdir()

    cid = ic.start_verifier_container(
        _instance(),
        host_workspace=ws,
        host_logs_dir=tmp_path / "logs",
        host_tests_dir=tests,
    )
    assert cid == "verify123"
    run_args = fake.calls[1]
    assert any(":/app:rw" in a for a in run_args)
    assert any(f"{tests}:/tests:ro" in a for a in run_args)
    assert not any(":/solution:" in a for a in run_args)


def test_start_verifier_container_requires_tests_dir():
    """``host_tests_dir`` is a required kwarg — omitting it is a
    TypeError at the call site, not a silent verify-without-tests."""
    with pytest.raises(TypeError):
        ic.start_verifier_container(  # type: ignore[call-arg]
            _instance(),
            host_workspace=Path("/tmp/ws"),
            host_logs_dir=Path("/tmp/logs"),
        )


def test_patch_renderer_cannot_mutate_live_workspace_or_git_index(
    tmp_path: Path,
    monkeypatch,
):
    """Renderer confinement is structural even for hostile Git config.

    ``/app`` is a read-only bind and the render command uses only an isolated
    index/object store in ``/tmp``. No hidden or solution mount is present.
    """

    fake = _fake_subprocess(rc=0, stdout="render123\n")
    monkeypatch.setattr(subprocess, "run", fake)
    workspace = tmp_path / "ws"
    workspace.mkdir()
    (workspace / ".git").mkdir()

    cid = ic.start_patch_render_container(
        _instance(),
        host_workspace=workspace,
    )

    assert cid == "render123"
    run_args = fake.calls[1]
    assert any(f"{workspace.resolve()}:/app:ro" == arg for arg in run_args)
    assert not any("/app/.git:" in arg for arg in run_args)
    assert not any("/app:rw" in arg for arg in run_args)
    assert not any("/logs:" in arg for arg in run_args)
    assert not any("/tests:" in arg or "/solution:" in arg for arg in run_args)


# ---------- teardown_instance_container ----------


def test_strict_stop_proves_auto_removed_container(monkeypatch):
    calls: list[list[str]] = []

    def _fake(args, **kwargs):
        calls.append(list(args))
        if args[1] == "stop":
            return subprocess.CompletedProcess(args, 0, stdout="abc123\n", stderr="")
        return subprocess.CompletedProcess(
            args,
            1,
            stdout="",
            stderr="Error: No such object: abc123",
        )

    monkeypatch.setattr(subprocess, "run", _fake)

    ic.stop_instance_container_strict("abc123")

    assert calls == [
        ["docker", "stop", "abc123"],
        ["docker", "inspect", "--format", "{{.State.Running}}", "abc123"],
    ]


def test_strict_stop_accepts_container_already_auto_removed(monkeypatch):
    fake = _fake_subprocess(
        rc=1,
        stderr="Error response from daemon: No such container: abc123",
    )
    monkeypatch.setattr(subprocess, "run", fake)

    ic.stop_instance_container_strict("abc123")

    assert fake.calls == [["docker", "stop", "abc123"]]


def test_strict_stop_fails_if_container_remains_running(monkeypatch):
    calls = [0]

    def _fake(args, **kwargs):
        calls[0] += 1
        stdout = "abc123\n" if calls[0] == 1 else "true\n"
        return subprocess.CompletedProcess(args, 0, stdout=stdout, stderr="")

    monkeypatch.setattr(subprocess, "run", _fake)

    with pytest.raises(ic.InstanceContainerSetupError, match="remains running"):
        ic.stop_instance_container_strict("abc123")


def test_capture_model_patch_uses_container_git_bytes(monkeypatch):
    observed: dict = {}
    real_popen = subprocess.Popen

    def _fake(args, **kwargs):
        observed["args"] = args
        observed["kwargs"] = kwargs
        return real_popen(
            [
                sys.executable,
                "-c",
                "import sys; sys.stdout.buffer.write(b'diff --git a/x b/x\\n')",
            ],
            **kwargs,
        )

    monkeypatch.setattr(subprocess, "Popen", _fake)
    monkeypatch.setattr(
        ic,
        "inspect_docker_container_environment",
        lambda _container_id: (
            "PATH=/image/bin:/usr/bin:/bin",
            "PROJECT_MODE=cuda",
            "GIT_CONFIG_COUNT=1",
            "GIT_CONFIG_KEY_0=alias.diff",
            "GIT_CONFIG_VALUE_0=!touch /app/owned",
            "BASH_ENV=/app/evil",
            "BASH_FUNC_git%%=() { touch /app/function-owned; }",
        ),
    )

    patch = ic.capture_model_patch_from_container(
        "abc123",
        base_commit="1" * 40,
    )

    assert patch == b"diff --git a/x b/x\n"
    assert observed["args"][:5] == [
        "docker", "exec", "--workdir", "/app", "abc123",
    ]
    assert observed["args"][-1] == "1" * 40
    args = observed["args"]
    assert args[5:8] == ["/usr/bin/env", "-i", "--"]
    assert "PROJECT_MODE=cuda" in args
    assert "HOME=/tmp/home" in args
    assert not any(argument.startswith("GIT_") for argument in args[8:])
    assert not any("BASH_ENV" in arg or "function-owned" in arg for arg in args)
    assert not any("!touch /app/owned" in arg for arg in args)
    render_script = args[args.index("/bin/sh") + 2]
    assert "git() {" in render_script
    assert "/usr/bin/git" in render_script
    assert "--git-dir=/app/.git" in render_script
    assert "--work-tree=/app" in render_script
    assert "GIT_CONFIG_NOSYSTEM=1" in render_script
    assert "core.hooksPath=/dev/null" in render_script
    assert "diff --no-ext-diff --no-textconv" in render_script
    assert "GIT_INDEX_FILE=\"$tmp/index\"" in render_script
    assert "GIT_OBJECT_DIRECTORY=\"$tmp/objects\"" in render_script
    assert "git read-tree \"$1\"" in render_script
    assert "git reset" not in render_script
    assert observed["kwargs"]["stdout"] is subprocess.PIPE
    assert observed["kwargs"]["stderr"] is subprocess.PIPE


def test_capture_model_patch_kills_oversize_stream_before_return(monkeypatch):
    real_popen = subprocess.Popen

    def _fake(_args, **kwargs):
        return real_popen(
            [
                sys.executable,
                "-c",
                "import sys; sys.stdout.buffer.write(b'x' * 65536)",
            ],
            **kwargs,
        )

    monkeypatch.setattr(subprocess, "Popen", _fake)
    monkeypatch.setattr(
        ic,
        "inspect_docker_container_environment",
        lambda _container_id: ("PATH=/usr/bin:/bin",),
    )

    with pytest.raises(ic.InstanceContainerSetupError, match="patch byte limit 8"):
        ic.capture_model_patch_from_container(
            "abc123",
            base_commit="1" * 40,
            max_bytes=8,
        )


def test_teardown_noop_on_none():
    """No container_id, no image → no-op (no subprocess calls).
    Defensive: caller's finally block may invoke teardown after a
    setup that never got to docker run."""
    # If subprocess.run were called here, it'd raise FileNotFoundError
    # because docker isn't on the test environment's PATH. The fact
    # that this test passes proves teardown short-circuited.
    ic.teardown_instance_container(None, None)


def test_teardown_stops_container(monkeypatch):
    """container_id only → docker stop only."""
    fake = _fake_subprocess(rc=0)
    monkeypatch.setattr(subprocess, "run", fake)
    ic.teardown_instance_container("abc123")
    assert fake.calls == [["docker", "stop", "abc123"]]


def test_teardown_stops_and_image_rm(monkeypatch):
    """Both container_id + image → stop then image rm in that order."""
    fake = _fake_subprocess(rc=0)
    monkeypatch.setattr(subprocess, "run", fake)
    ic.teardown_instance_container("abc123", "myimage:latest")
    assert fake.calls == [
        ["docker", "stop", "abc123"],
        ["docker", "image", "rm", "myimage:latest"],
    ]


def test_teardown_stop_failure_logged_not_raised(monkeypatch, caplog):
    """``docker stop`` failure is logged at WARN, NOT raised.
    Teardown failure shouldn't mask the original cascade outcome."""
    fake = _fake_subprocess(rc=1, stderr="no such container")
    monkeypatch.setattr(subprocess, "run", fake)
    with caplog.at_level("WARNING"):
        ic.teardown_instance_container("abc123")
    assert "stop failed" in caplog.text


def test_teardown_image_rm_failure_logged(monkeypatch, caplog):
    """``docker image rm`` failure (e.g. image still in use) is
    logged at INFO and continues — common during concurrent sweeps."""
    calls = [0]
    def _fake(args, **kwargs):
        calls[0] += 1
        if calls[0] == 1:
            return subprocess.CompletedProcess(args=args, returncode=0, stdout="", stderr="")
        return subprocess.CompletedProcess(
            args=args, returncode=1, stdout="",
            stderr="image is being used by running container")
    monkeypatch.setattr(subprocess, "run", _fake)
    with caplog.at_level("INFO"):
        ic.teardown_instance_container("abc123", "img:latest")
    assert "image_rm failed" in caplog.text


# ---------- populate_workspace_from_image ----------


def test_sanitize_workspace_history_prunes_descendants(tmp_path: Path):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=workspace, check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Crucible Test"],
        cwd=workspace, check=True,
    )
    source = workspace / "module.py"
    source.write_text("value = 'base'\n")
    subprocess.run(["git", "add", "module.py"], cwd=workspace, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=workspace, check=True)
    base = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=workspace, text=True,
    ).strip()
    source.write_text("value = 'gold'\n")
    subprocess.run(
        ["git", "commit", "-qam", "descendant fix"],
        cwd=workspace,
        check=True,
    )
    gold = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=workspace, text=True,
    ).strip()
    subprocess.run(
        ["git", "checkout", "--detach", base], cwd=workspace, check=True,
        capture_output=True,
    )

    ic._sanitize_workspace_history(workspace, base_commit=base)

    assert subprocess.check_output(
        ["git", "rev-list", "--count", "HEAD"],
        cwd=workspace,
        text=True,
    ).strip() == "1"
    assert subprocess.run(
        ["git", "cat-file", "-e", gold], cwd=workspace,
        capture_output=True,
    ).returncode != 0
    assert subprocess.check_output(
        ["git", "remote"], cwd=workspace, text=True,
    ).strip() == ""


def _checkout_with_descendant(tmp_path: Path) -> tuple[Path, str, str]:
    """Return a checkout detached at its base that still holds a descendant."""

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=workspace, check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Crucible Test"],
        cwd=workspace, check=True,
    )
    source = workspace / "module.py"
    source.write_text("value = 'base'\n")
    subprocess.run(["git", "add", "module.py"], cwd=workspace, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=workspace, check=True)
    base = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=workspace, text=True,
    ).strip()
    source.write_text("value = 'gold'\n")
    subprocess.run(
        ["git", "commit", "-qam", "descendant fix"],
        cwd=workspace,
        check=True,
    )
    descendant = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=workspace, text=True,
    ).strip()
    subprocess.run(
        ["git", "checkout", "--detach", base], cwd=workspace, check=True,
        capture_output=True,
    )
    return workspace, base, descendant


@pytest.mark.parametrize("length", (7, 39))
def test_sanitize_workspace_history_resolves_abbreviated_base_commit(
    tmp_path: Path,
    length: int,
):
    workspace, base, descendant = _checkout_with_descendant(tmp_path)

    resolved = ic._sanitize_workspace_history(
        workspace, base_commit=base[:length],
    )

    assert resolved == base
    assert (workspace / ".git" / "shallow").read_text() == base + "\n"
    assert subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=workspace, text=True,
    ).strip() == base
    assert subprocess.check_output(
        ["git", "rev-list", "--count", "HEAD"], cwd=workspace, text=True,
    ).strip() == "1"
    assert subprocess.run(
        ["git", "cat-file", "-e", descendant], cwd=workspace,
        capture_output=True,
    ).returncode != 0
    assert subprocess.check_output(
        ["git", "remote"], cwd=workspace, text=True,
    ).strip() == ""


def test_sanitize_workspace_history_returns_full_base_commit_unchanged(
    tmp_path: Path,
):
    workspace, base, _descendant = _checkout_with_descendant(tmp_path)

    assert ic._sanitize_workspace_history(workspace, base_commit=base) == base


def test_sanitize_workspace_history_takes_the_image_head_when_told_to(
    tmp_path: Path,
):
    """A caller that pins the image itself and has no commit to compare
    with: the checkout's own HEAD is the base commit, and the history is
    still reduced to that one commit."""

    workspace, base, descendant = _checkout_with_descendant(tmp_path)

    resolved = ic._sanitize_workspace_history(
        workspace, base_commit=None, base_commit_from_image=True,
    )

    assert resolved == base
    assert subprocess.check_output(
        ["git", "rev-list", "--count", "HEAD"], cwd=workspace, text=True,
    ).strip() == "1"
    assert subprocess.run(
        ["git", "cat-file", "-e", f"{descendant}^{{commit}}"],
        cwd=workspace, capture_output=True,
    ).returncode != 0


def test_sanitize_workspace_history_refuses_a_missing_pin_by_default(
    tmp_path: Path,
):
    workspace, _base, _descendant = _checkout_with_descendant(tmp_path)

    with pytest.raises(
        ic.InstanceContainerSetupError,
        match="does not match dataset base_commit",
    ):
        ic._sanitize_workspace_history(workspace, base_commit=None)


def test_sanitize_workspace_history_refuses_a_pin_beside_the_image_head(
    tmp_path: Path,
):
    workspace, base, _descendant = _checkout_with_descendant(tmp_path)

    with pytest.raises(ValueError, match="base_commit"):
        ic._sanitize_workspace_history(
            workspace, base_commit=base, base_commit_from_image=True,
        )


def test_sanitize_workspace_history_rejects_abbreviation_of_another_commit(
    tmp_path: Path,
):
    workspace, base, descendant = _checkout_with_descendant(tmp_path)
    assert descendant[:7] != base[:7]

    with pytest.raises(
        ic.InstanceContainerSetupError,
        match="does not match dataset base_commit",
    ):
        ic._sanitize_workspace_history(workspace, base_commit=descendant[:7])


def test_sanitize_workspace_history_rejects_ref_named_like_the_pin(
    tmp_path: Path,
):
    """A ref name is never a commit id, even when it points at HEAD."""

    workspace, base, _descendant = _checkout_with_descendant(tmp_path)
    pin = "0123abc" if not base.startswith("0123abc") else "abc0123"
    subprocess.run(["git", "tag", pin, base], cwd=workspace, check=True)
    assert subprocess.check_output(
        ["git", "rev-parse", "--verify", "--quiet", f"refs/tags/{pin}"],
        cwd=workspace,
        text=True,
    ).strip() == base

    with pytest.raises(
        ic.InstanceContainerSetupError,
        match="does not match dataset base_commit",
    ):
        ic._sanitize_workspace_history(workspace, base_commit=pin)


def _abbreviation_with_hex_letter(commit: str) -> str:
    """Return the shortest abbreviation of 12 or more characters with a letter.

    A commit id changes with the commit time and may start with digits only,
    which upper-casing leaves unchanged.
    """

    for length in range(12, len(commit)):
        if commit[:length] != commit[:length].upper():
            return commit[:length]
    raise AssertionError("commit id abbreviation holds no hexadecimal letter")


@pytest.mark.parametrize(
    ("commit", "expected"),
    (
        ("0123456789abcdef0123456789abcdef01234567", "0123456789ab"),
        (
            "012345678901234567890123456789abcdef0123",
            "012345678901234567890123456789a",
        ),
    ),
    ids=("letter_within_twelve", "twelve_leading_digits"),
)
def test_abbreviation_with_hex_letter_extends_past_leading_digits(
    commit: str,
    expected: str,
):
    abbreviation = _abbreviation_with_hex_letter(commit)

    assert abbreviation == expected
    assert abbreviation.upper() != abbreviation


@pytest.mark.parametrize(
    "malformed",
    ("six_characters", "upper_case", "not_hex", "longer_than_head", "empty"),
)
def test_sanitize_workspace_history_rejects_malformed_base_commit(
    tmp_path: Path,
    monkeypatch,
    malformed: str,
):
    workspace, base, _descendant = _checkout_with_descendant(tmp_path)
    lettered = _abbreviation_with_hex_letter(base)
    pin = {
        "six_characters": base[:6],
        "upper_case": lettered.upper(),
        "not_hex": base[:7] + "g",
        "longer_than_head": base + "0",
        "empty": "",
    }[malformed]
    if malformed == "upper_case":
        assert pin != lettered
        assert pin.lower() == lettered
    actual_run_git = ic._run_git
    calls: list[tuple[str, ...]] = []

    def _recording_run_git(path: Path, *args: str):
        calls.append(args)
        return actual_run_git(path, *args)

    monkeypatch.setattr(ic, "_run_git", _recording_run_git)

    with pytest.raises(
        ic.InstanceContainerSetupError,
        match="does not match dataset base_commit",
    ):
        ic._sanitize_workspace_history(workspace, base_commit=pin)

    # The pin is judged against the observed HEAD only; Git is never asked to
    # resolve a string that is not an exact prefix of it.
    assert calls == [("rev-parse", "HEAD")]


def test_sha256_head_is_a_full_commit_id_and_binds_an_equal_base_commit():
    # The two helpers only: a run through ``_sanitize_workspace_history``
    # would need a SHA-256 repository.
    head = "0123456789abcdef" * 4
    assert len(head) == 64

    assert ic.is_full_commit_id(head) is True
    assert ic._resolve_base_commit(base_commit=head, head=head) == head


def test_sanitize_replaces_local_config_before_first_host_git(
    tmp_path: Path,
    monkeypatch,
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.invalid"],
        cwd=workspace,
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Crucible Test"],
        cwd=workspace,
        check=True,
    )
    (workspace / "module.py").write_text("value = 'base'\n")
    subprocess.run(["git", "add", "module.py"], cwd=workspace, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=workspace, check=True)
    base = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=workspace, text=True,
    ).strip()
    subprocess.run(
        ["git", "config", "core.fsmonitor", "evil-fsmonitor"],
        cwd=workspace,
        check=True,
    )
    subprocess.run(
        ["git", "config", "filter.crucible.smudge", "evil-smudge"],
        cwd=workspace,
        check=True,
    )

    actual_run_git = ic._run_git
    calls: list[tuple[str, ...]] = []

    def _guarded_run_git(path: Path, *args: str):
        config = (path / ".git" / "config").read_text()
        assert "evil-fsmonitor" not in config
        assert "evil-smudge" not in config
        assert "fsmonitor = false" in config
        calls.append(args)
        return actual_run_git(path, *args)

    monkeypatch.setattr(ic, "_run_git", _guarded_run_git)

    ic._sanitize_workspace_history(workspace, base_commit=base)

    assert calls[0] == ("rev-parse", "HEAD")


@pytest.mark.parametrize("linked_name", ["config", "HEAD"])
def test_sanitize_rejects_git_metadata_symlinks_before_host_git(
    tmp_path: Path,
    monkeypatch,
    linked_name: str,
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    outside = tmp_path / f"outside-{linked_name}"
    outside.write_text("outside remains untouched\n")
    target = workspace / ".git" / linked_name
    target.unlink()
    target.symlink_to(outside)

    def _unexpected_git(*args, **kwargs):
        raise AssertionError("host Git ran before metadata validation")

    monkeypatch.setattr(ic, "_run_git", _unexpected_git)

    with pytest.raises(ic.InstanceContainerSetupError, match="symlink"):
        ic._sanitize_workspace_history(workspace, base_commit="0" * 40)
    assert outside.read_text() == "outside remains untouched\n"


@pytest.mark.parametrize("git_marker_kind", ["symlink", "file"])
def test_sanitize_requires_real_standalone_git_directory(
    tmp_path: Path,
    monkeypatch,
    git_marker_kind: str,
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    marker = workspace / ".git"
    if git_marker_kind == "symlink":
        outside_git = tmp_path / "outside-git"
        outside_git.mkdir()
        (outside_git / "HEAD").write_text("ref: refs/heads/main\n")
        marker.symlink_to(outside_git, target_is_directory=True)
    else:
        marker.write_text("gitdir: ../outside-git\n")

    def _unexpected_git(*args, **kwargs):
        raise AssertionError("host Git ran before .git validation")

    monkeypatch.setattr(ic, "_run_git", _unexpected_git)

    with pytest.raises(
        ic.InstanceContainerSetupError,
        match="real standalone directory",
    ):
        ic._sanitize_workspace_history(workspace, base_commit="0" * 40)


def test_sanitize_rejects_external_object_store_before_host_git(
    tmp_path: Path,
    monkeypatch,
):
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=workspace, check=True)
    alternates = workspace / ".git" / "objects" / "info" / "alternates"
    alternates.write_text(str(tmp_path / "outside-objects") + "\n")

    def _unexpected_git(*args, **kwargs):
        raise AssertionError("host Git ran before alternates validation")

    monkeypatch.setattr(ic, "_run_git", _unexpected_git)

    with pytest.raises(ic.InstanceContainerSetupError, match="redirects Git storage"):
        ic._sanitize_workspace_history(workspace, base_commit="0" * 40)


def test_run_git_strips_ambient_git_execution_configuration(
    tmp_path: Path,
    monkeypatch,
):
    observed: dict[str, Any] = {}
    monkeypatch.setenv("GIT_DIR", "/attacker/repo")
    monkeypatch.setenv("GIT_EXTERNAL_DIFF", "/attacker/diff")
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", "/attacker/system-config")
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")

    def _fake(args, **kwargs):
        observed["args"] = list(args)
        observed["env"] = dict(kwargs["env"])
        return subprocess.CompletedProcess(args, 0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake)

    result = ic._run_git(tmp_path, "rev-parse", "HEAD")

    assert result.stdout == "ok\n"
    assert observed["args"][0] == "git"
    assert "core.hooksPath=/dev/null" in observed["args"]
    assert "core.fsmonitor=false" in observed["args"]
    env = observed["env"]
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert env["GIT_CONFIG_GLOBAL"] == "/dev/null"
    assert env["GIT_ATTR_NOSYSTEM"] == "1"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert "GIT_DIR" not in env
    assert "GIT_EXTERNAL_DIFF" not in env
    assert "GIT_CONFIG_SYSTEM" not in env
    assert "GIT_CONFIG_COUNT" not in env


def test_populate_workspace_happy_path(tmp_path: Path, monkeypatch):
    """docker create → docker cp → docker rm sequence with all three
    docker calls succeeding. Workspace dir auto-creates if missing."""
    fake = _fake_subprocess(rc=0, stdout="throwaway_abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)

    ws = tmp_path / "ws-new"  # does not exist yet
    assert not ws.exists()
    monkeypatch.setattr(ic, "_sanitize_workspace_history", lambda *a, **k: None)
    ic.populate_workspace_from_image(
        "myimage:latest", ws, base_commit="cafebabe" * 5,
    )
    assert ws.is_dir()

    # Exactly three docker invocations in the right order.
    assert len(fake.calls) == 3
    assert fake.calls[0][:2] == ["docker", "create"]
    assert "--label" in fake.calls[0]
    assert "io.crucible.managed=true" in fake.calls[0]
    assert fake.calls[0][-1] == "myimage@sha256:" + "a" * 64
    assert fake.calls[1] == [
        "docker", "cp", "throwaway_abc123:/app/.", f"{ws}/",
    ]
    assert fake.calls[2] == ["docker", "rm", "throwaway_abc123"]


def test_populate_workspace_returns_resolved_base_commit(
    tmp_path: Path,
    monkeypatch,
):
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_subprocess(rc=0, stdout="throwaway_abc123\n"),
    )
    observed: dict[str, Any] = {}

    def _sanitize(workspace: Path, *, base_commit: str) -> str:
        observed["workspace"] = workspace
        observed["base_commit"] = base_commit
        return "f" * 40

    monkeypatch.setattr(ic, "_sanitize_workspace_history", _sanitize)
    workspace = tmp_path / "workspace"

    resolved = ic.populate_workspace_from_image(
        "myimage:latest", workspace, base_commit="fffffff",
    )

    assert resolved == "f" * 40
    assert observed == {"workspace": workspace, "base_commit": "fffffff"}


def test_populate_workspace_can_take_the_image_head_as_base_commit(
    tmp_path: Path,
    monkeypatch,
):
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_subprocess(rc=0, stdout="throwaway_abc123\n"),
    )
    observed: dict[str, Any] = {}

    def _sanitize(workspace: Path, **kwargs: Any) -> str:
        observed.update(kwargs)
        return "f" * 40

    monkeypatch.setattr(ic, "_sanitize_workspace_history", _sanitize)
    labels = ic.managed_container_labels(
        scope=str(tmp_path), task_id="a-task", phase="workspace-population",
    )

    resolved = ic.populate_workspace_from_image(
        "myimage:latest", tmp_path / "workspace",
        base_commit=None, base_commit_from_image=True, labels=labels,
    )

    assert resolved == "f" * 40
    assert observed == {"base_commit": None, "base_commit_from_image": True}


@pytest.mark.parametrize(
    "arguments",
    [
        # Without labels the throwaway would be labelled with the pin.
        {"base_commit": None, "base_commit_from_image": True},
        # Empty labels would leave the throwaway without managed labels.
        {"base_commit": None, "base_commit_from_image": True, "labels": {}},
        # A pin and the image's own HEAD cannot both be the base commit.
        {"base_commit": "f" * 40, "base_commit_from_image": True, "labels": {"a": "b"}},
    ],
)
def test_populate_workspace_refuses_an_unclear_base_commit_before_docker(
    arguments: dict[str, Any],
    tmp_path: Path,
    monkeypatch,
):
    fake = _fake_subprocess(rc=0, stdout="throwaway_abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)

    with pytest.raises(ValueError, match="base_commit"):
        ic.populate_workspace_from_image(
            "myimage:latest", tmp_path / "workspace", **arguments,
        )

    assert fake.calls == []
    assert not (tmp_path / "workspace").exists()


def test_populate_workspace_refuses_a_missing_pin_without_the_flag_before_docker(
    tmp_path: Path,
    monkeypatch,
):
    fake = _fake_subprocess(rc=0, stdout="throwaway_abc123\n")
    monkeypatch.setattr(subprocess, "run", fake)

    with pytest.raises(ic.InstanceContainerSetupError, match="no dataset base_commit"):
        ic.populate_workspace_from_image(
            "myimage:latest", tmp_path / "workspace",
            base_commit=None, labels={"a": "b"},
        )

    assert fake.calls == []
    assert not (tmp_path / "workspace").exists()


def test_populate_registers_create_before_copy(tmp_path: Path, monkeypatch):
    events: list[tuple[str, str]] = []

    def _fake(args, **kwargs):  # noqa: ARG001
        action = str(args[1])
        events.append(("docker", action))
        stdout = "throwaway-abc123\n" if action == "create" else ""
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout=stdout,
            stderr="",
        )

    def _register(reference: str) -> None:
        events.append(("register", reference))

    monkeypatch.setattr(subprocess, "run", _fake)
    monkeypatch.setattr(ic, "_sanitize_workspace_history", lambda *a, **k: None)

    ic.populate_workspace_from_image(
        "img:tag",
        tmp_path / "workspace",
        base_commit="cafebabe" * 5,
        register_container=_register,
    )

    assert events == [
        ("docker", "create"),
        ("register", "throwaway-abc123"),
        ("docker", "cp"),
        ("docker", "rm"),
    ]


def test_populate_registration_failure_force_removes_without_copy(
    tmp_path: Path,
    monkeypatch,
):
    calls: list[list[str]] = []

    def _fake(args, **kwargs):  # noqa: ARG001
        call = list(args)
        calls.append(call)
        stdout = "throwaway-abc123\n" if call[1] == "create" else ""
        return subprocess.CompletedProcess(
            args=args,
            returncode=0,
            stdout=stdout,
            stderr="",
        )

    def _registration_failure(_reference: str) -> None:
        raise RuntimeError("registration fsync failed")

    monkeypatch.setattr(subprocess, "run", _fake)

    with pytest.raises(
        ic.InstanceContainerSetupError,
        match="registration fsync failed",
    ):
        ic.populate_workspace_from_image(
            "img:tag",
            tmp_path / "workspace",
            base_commit="cafebabe" * 5,
            register_container=_registration_failure,
        )

    assert len(calls) == 2
    assert calls[0][:2] == ["docker", "create"]
    assert calls[1] == ["docker", "rm", "-f", "throwaway-abc123"]
    assert not any(call[1] == "cp" for call in calls)


def test_populate_workspace_custom_image_path(tmp_path: Path, monkeypatch):
    """``image_app_path`` overrides the default ``/app``."""
    fake = _fake_subprocess(rc=0, stdout="throwaway_xyz\n")
    monkeypatch.setattr(subprocess, "run", fake)

    ws = tmp_path / "ws"
    ws.mkdir()
    monkeypatch.setattr(ic, "_sanitize_workspace_history", lambda *a, **k: None)
    ic.populate_workspace_from_image(
        "img:tag", ws, base_commit="cafebabe" * 5,
        image_app_path="/testbed",
    )
    assert fake.calls[1] == [
        "docker", "cp", "throwaway_xyz:/testbed/.", f"{ws}/",
    ]


def _copy_with_hard_links(workspace: Path, outside: Path) -> dict[str, Any]:
    """Imitate ``docker cp`` of an image tree that shares inodes.

    A Cargo build output keeps one inode under three names; a second file
    shares its inode with a file outside the copy; a single-link file, a
    symbolic link and a FIFO must stay exactly as they are.
    """

    deps = workspace / "target" / "debug" / "deps"
    deps.mkdir(parents=True)
    binary = deps / "fd-0123"
    binary.write_bytes(b"\x7fELF build output")
    os.chmod(binary, 0o751)
    os.utime(binary, ns=(1_000_000_000, 2_000_000_000))
    os.link(binary, workspace / "target" / "debug" / "fd")
    os.link(binary, workspace / "target" / "debug" / "fd-alias")
    outside.write_bytes(b"shared with a file outside the copy")
    os.link(outside, workspace / "outside-alias.txt")
    single = workspace / "single.txt"
    single.write_text("one link", encoding="ascii")
    os.symlink("single.txt", workspace / "single-symlink")
    os.mkfifo(workspace / "fifo")
    directory_times = {
        workspace: (5_000_000_000, 6_000_000_000),
        workspace / "target": (7_000_000_000, 8_000_000_000),
        workspace / "target" / "debug": (9_000_000_000, 10_000_000_000),
        deps: (11_000_000_000, 12_000_000_000),
    }
    for directory, times in directory_times.items():
        os.utime(directory, ns=times)
    return {
        "directory_times": directory_times,
        "single_inode": single.lstat().st_ino,
        "symlink_inode": (workspace / "single-symlink").lstat().st_ino,
        "fifo_inode": (workspace / "fifo").lstat().st_ino,
    }


def _docker_cp_fake(workspace: Path, outside: Path, observed: dict[str, Any]):
    def _fake(args, **kwargs):  # noqa: ARG001
        if list(args[:2]) == ["docker", "cp"]:
            observed.update(_copy_with_hard_links(workspace, outside))
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout="throwaway_abc123\n", stderr="",
        )

    return _fake


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX hard links and FIFOs")
def test_populate_gives_every_hard_linked_file_its_own_inode(
    tmp_path: Path, monkeypatch,
):
    """The mutation journal refuses hard-linked files; the copy has none."""

    workspace = tmp_path / "ws"
    outside = tmp_path / "outside.bin"
    observed: dict[str, Any] = {}
    monkeypatch.setattr(
        subprocess, "run", _docker_cp_fake(workspace, outside, observed),
    )
    monkeypatch.setattr(ic, "_sanitize_workspace_history", lambda *a, **k: "f" * 40)

    assert ic.populate_workspace_from_image(
        "img:tag", workspace, base_commit="f" * 40,
    ) == "f" * 40

    regular = [
        path for path in workspace.rglob("*")
        if path.is_file() and not path.is_symlink()
    ]
    assert sorted(path.relative_to(workspace).as_posix() for path in regular) == [
        "outside-alias.txt",
        "single.txt",
        "target/debug/deps/fd-0123",
        "target/debug/fd",
        "target/debug/fd-alias",
    ]
    assert all(path.lstat().st_nlink == 1 for path in regular)
    for name in (
        "target/debug/deps/fd-0123", "target/debug/fd", "target/debug/fd-alias",
    ):
        status = (workspace / name).lstat()
        assert (workspace / name).read_bytes() == b"\x7fELF build output"
        assert status.st_mode & 0o7777 == 0o751
        assert status.st_mtime_ns == 2_000_000_000
    assert (workspace / "outside-alias.txt").read_bytes() == (
        b"shared with a file outside the copy"
    )
    assert outside.read_bytes() == b"shared with a file outside the copy"
    assert outside.lstat().st_nlink == 1
    assert (workspace / "single.txt").lstat().st_ino == observed["single_inode"]
    assert (workspace / "single-symlink").lstat().st_ino == (
        observed["symlink_inode"]
    )
    assert os.readlink(workspace / "single-symlink") == "single.txt"
    assert (workspace / "fifo").lstat().st_ino == observed["fifo_inode"]
    for directory, (_, mtime_ns) in observed["directory_times"].items():
        assert directory.lstat().st_mtime_ns == mtime_ns


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX hard links and FIFOs")
def test_populate_hard_link_replacement_is_atomic(tmp_path: Path, monkeypatch):
    """An interrupted replacement leaves the old file and no temporary."""

    workspace = tmp_path / "ws"
    outside = tmp_path / "outside.bin"
    monkeypatch.setattr(
        subprocess, "run", _docker_cp_fake(workspace, outside, {}),
    )
    monkeypatch.setattr(ic, "_sanitize_workspace_history", lambda *a, **k: "f" * 40)

    def _interrupted(source, destination):  # noqa: ARG001
        raise OSError("interrupted")

    monkeypatch.setattr(ic.os, "replace", _interrupted)

    with pytest.raises(ic.InstanceContainerSetupError, match="own inode"):
        ic.populate_workspace_from_image(
            "img:tag", workspace, base_commit="f" * 40,
        )

    names = sorted(
        path.relative_to(workspace).as_posix()
        for path in workspace.rglob("*")
    )
    assert names == [
        "fifo",
        "outside-alias.txt",
        "single-symlink",
        "single.txt",
        "target",
        "target/debug",
        "target/debug/deps",
        "target/debug/deps/fd-0123",
        "target/debug/fd",
        "target/debug/fd-alias",
    ]
    assert (workspace / "target" / "debug" / "fd").read_bytes() == (
        b"\x7fELF build output"
    )


def _populate_tree(tmp_path: Path, monkeypatch, build) -> Path:
    workspace = tmp_path / "ws"

    def _fake(args, **kwargs):  # noqa: ARG001
        if list(args[:2]) == ["docker", "cp"]:
            build(workspace)
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout="throwaway_abc123\n", stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _fake)
    monkeypatch.setattr(ic, "_sanitize_workspace_history", lambda *a, **k: "f" * 40)
    return workspace


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="POSIX hard links; owner permission bits bind a non-root uid only",
)
def test_populate_replaces_hard_links_in_read_only_places(
    tmp_path: Path, monkeypatch,
):
    """A linked pair in a read-only directory and a linked file without
    owner read permission (modes ``docker cp`` keeps from an image) get
    their own inodes; directory and file modes and times come back exact."""

    times: dict[Path, tuple[int, int]] = {}

    def _build(workspace: Path) -> None:
        locked = workspace / "locked"
        locked.mkdir(parents=True)
        (locked / "a").write_bytes(b"pair")
        os.link(locked / "a", locked / "b")
        os.utime(locked / "a", ns=(1_000_000_000, 2_000_000_000))
        secret = workspace / "secret"
        secret.write_bytes(b"write only")
        os.link(secret, workspace / "secret-alias")
        os.chmod(secret, 0o200)
        os.chmod(locked, 0o555)
        os.utime(locked, ns=(3_000_000_000, 4_000_000_000))
        os.utime(workspace, ns=(5_000_000_000, 6_000_000_000))
        times.update({
            locked: (3_000_000_000, 4_000_000_000),
            workspace: (5_000_000_000, 6_000_000_000),
        })

    workspace = _populate_tree(tmp_path, monkeypatch, _build)
    ic.populate_workspace_from_image("img:tag", workspace, base_commit="f" * 40)

    locked = workspace / "locked"
    assert locked.lstat().st_mode & 0o7777 == 0o555
    for name in ("a", "b"):
        status = (locked / name).lstat()
        assert status.st_nlink == 1
        assert status.st_mtime_ns == 2_000_000_000
    assert sorted(path.name for path in locked.iterdir()) == ["a", "b"]
    for name in ("secret", "secret-alias"):
        status = (workspace / name).lstat()
        assert status.st_nlink == 1
        assert status.st_mode & 0o7777 == 0o200
    os.chmod(workspace / "secret", 0o600)
    assert (workspace / "secret").read_bytes() == b"write only"
    for directory, (_, mtime_ns) in times.items():
        assert directory.lstat().st_mtime_ns == mtime_ns
    os.chmod(locked, 0o755)


@pytest.mark.skipif(
    sys.platform == "win32" or os.geteuid() == 0,
    reason="POSIX hard links; owner permission bits bind a non-root uid only",
)
def test_populate_refuses_a_directory_it_cannot_list(
    tmp_path: Path, monkeypatch,
):
    """No directory is skipped silently: links under it would survive."""

    def _build(workspace: Path) -> None:
        hidden = workspace / "hidden"
        hidden.mkdir(parents=True)
        (hidden / "a").write_bytes(b"pair")
        os.link(hidden / "a", hidden / "b")
        os.chmod(hidden, 0o311)

    workspace = _populate_tree(tmp_path, monkeypatch, _build)
    try:
        with pytest.raises(
            ic.InstanceContainerSetupError, match="cannot list directory",
        ):
            ic.populate_workspace_from_image(
                "img:tag", workspace, base_commit="f" * 40,
            )
    finally:
        os.chmod(workspace / "hidden", 0o755)


def test_populate_workspace_create_empty_id_fails(tmp_path: Path, monkeypatch):
    """``docker create`` returned an empty container id — fail
    fast rather than passing an empty string to ``docker cp``."""
    monkeypatch.setattr(subprocess, "run", _fake_subprocess(rc=0, stdout="\n"))
    with pytest.raises(ic.InstanceContainerSetupError,
                       match="docker create returned empty id"):
        ic.populate_workspace_from_image(
            "img:tag", tmp_path / "ws", base_commit="cafebabe" * 5,
        )


def test_populate_workspace_cp_failure_still_cleans_throwaway(
    tmp_path: Path, monkeypatch,
):
    """If ``docker cp`` fails, the throwaway container must STILL
    be ``docker rm``'d. Defends against zombie throwaways
    accumulating on a long sweep."""
    rms_seen: list[list[str]] = []
    cp_call_index = [0]

    def _fake(args, **kwargs):
        cp_call_index[0] += 1
        if cp_call_index[0] == 1:
            # create succeeds
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout="t_abc\n", stderr="",
            )
        if cp_call_index[0] == 2:
            # cp fails
            return subprocess.CompletedProcess(
                args=args, returncode=1, stdout="",
                stderr="permission denied",
            )
        # rm (cleanup) — observe the call
        rms_seen.append(list(args))
        return subprocess.CompletedProcess(
            args=args, returncode=0, stdout="", stderr="",
        )

    monkeypatch.setattr(subprocess, "run", _fake)
    with pytest.raises(ic.InstanceContainerSetupError, match=r"populate_cp"):
        ic.populate_workspace_from_image(
            "img:tag", tmp_path / "ws", base_commit="cafebabe" * 5,
        )
    # The throwaway rm DID fire even though cp raised.
    assert rms_seen == [["docker", "rm", "t_abc"]]


def test_populate_workspace_rm_failure_logged_not_raised(
    tmp_path: Path, monkeypatch, caplog,
):
    """If the final ``docker rm`` fails (e.g., the throwaway was
    already removed by a parallel reaper), the function should log
    + continue. The cp succeeded; the cleanup is best-effort."""
    cp_call_index = [0]

    def _fake(args, **kwargs):
        cp_call_index[0] += 1
        if cp_call_index[0] == 1:
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout="t_abc\n", stderr="",
            )
        if cp_call_index[0] == 2:
            return subprocess.CompletedProcess(
                args=args, returncode=0, stdout="", stderr="",
            )
        # rm fails
        return subprocess.CompletedProcess(
            args=args, returncode=1, stdout="",
            stderr="No such container: t_abc",
        )

    monkeypatch.setattr(subprocess, "run", _fake)
    monkeypatch.setattr(ic, "_sanitize_workspace_history", lambda *a, **k: None)
    with caplog.at_level("INFO"):
        ic.populate_workspace_from_image(
            "img:tag", tmp_path / "ws", base_commit="cafebabe" * 5,
        )
    assert "throwaway" in caplog.text and "rm failed" in caplog.text


# ---------- _run_docker error paths ----------


def test_run_docker_timeout_raises(monkeypatch):
    def _timeout(args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args, timeout=5)
    monkeypatch.setattr(subprocess, "run", _timeout)
    with pytest.raises(ic.InstanceContainerSetupError,
                       match="timed out after"):
        ic._run_docker(["pull", "foo"], step_name="pull", timeout=5)


def test_run_docker_missing_binary_raises(monkeypatch):
    def _enoent(args, **kwargs):
        raise FileNotFoundError(2, "No such file or directory: 'docker'")
    monkeypatch.setattr(subprocess, "run", _enoent)
    with pytest.raises(ic.InstanceContainerSetupError,
                       match="docker binary not found"):
        ic._run_docker(["ps"], step_name="ps")
