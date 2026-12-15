# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The container workspace path of the DeepSWE container code.

The container setup, Git safety, Rust toolchain, patch capture and
development gate code bind the task checkout at ``/app`` by default.  A
benchmark whose images keep the checkout elsewhere reuses that code with a
``workspace_destination``.  The ``*_default_*`` tests pin the exact output of
every changed function with the default, so DeepSWE keeps every command
line, environment, mount and script byte for byte; the others show that a
``/workspace`` destination changes nothing but that path, and that the
ProgramBench containment profiles pass the unchanged contained-exec checks.
An ``image_resolver`` names a locally built image: with it no pull and no
registry-digest resolution happens and Docker is given the resolver's answer;
without it every command line is the default one.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from crucible.common.benchmark_runtime import label_args
from crucible.common.runners import container_exec as containment
from crucible.products.deepswe import instance_container as ic
from crucible.products.deepswe.dataset import DeepSWEInstance
from crucible.products.deepswe.dev_verify_overrides import GoTestForm
from crucible.products.deepswe.git_safety import (
    CONTAINER_GIT_CONFIG,
    hermetic_container_git_exec_prefix,
    hermetic_container_git_shell_function,
)
from crucible.products.deepswe.runners import deepswe_dev_verify as dv
from crucible.products.deepswe.rust_toolchain import (
    RUST_CARGO_TARGET_DIR,
    environment_args,
)


_IMAGE = "registry.invalid/task:tag"
_DIGEST = "registry.invalid/task@sha256:" + "a" * 64
_TOOLCHAIN = "1.92.0-x86_64-unknown-linux-gnu"
_LABELS = {"io.crucible.managed": "true", "io.crucible.phase": "authoring"}
_CANONICAL_ID = "c" * 64

_SHELL_FUNCTION_AT_APP = (
    'git() {\n'
    '    if [ "$#" -gt 0 ] && [ "$1" = "diff" ]; then\n'
    '        shift\n'
    '        set -- diff --no-ext-diff --no-textconv "$@"\n'
    '    fi\n'
    '    GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_SYSTEM=/dev/null '
    'GIT_CONFIG_GLOBAL=/dev/null GIT_ATTR_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0 '
    'GIT_OPTIONAL_LOCKS=0 /usr/bin/git --git-dir=/app/.git --work-tree=/app '
    '-c core.hooksPath=/dev/null -c core.fsmonitor=false '
    '-c core.untrackedCache=false -c core.attributesFile=/dev/null '
    '-c core.excludesFile=/dev/null -c safe.directory=/app '
    '-c protocol.allow=never -c protocol.file.allow=never '
    '-c protocol.ext.allow=never "$@"\n'
    '}'
)
_RENDER_SCRIPT_TAIL = (
    "tmp=$(/usr/bin/mktemp -d /tmp/deepswe-render.XXXXXX); "
    "trap '/bin/rm -rf \"$tmp\"' EXIT; "
    "objects=$(git rev-parse --path-format=absolute --git-path objects); "
    "/bin/mkdir -p \"$tmp/objects\"; "
    "export GIT_INDEX_FILE=\"$tmp/index\"; "
    "export GIT_OBJECT_DIRECTORY=\"$tmp/objects\"; "
    "export GIT_ALTERNATE_OBJECT_DIRECTORIES=\"$objects\"; "
    "export GIT_OPTIONAL_LOCKS=0; "
    "git read-tree \"$1\"; "
    "git add -A -- .; "
    "git diff --cached --binary \"$1\""
)
_IMMUTABLE_STAGE = "\n".join((
    "set -eu",
    "test -x /root/.cargo/bin/cargo",
    "test -d /root/.rustup/toolchains",
    "/bin/rm -rf /tmp/crucible-rust-immutable /tmp/crucible-rust-cargo-seed",
    "/bin/mkdir -p /tmp/crucible-rust-immutable",
    "/bin/cp -a /root/.rustup /tmp/crucible-rust-immutable/rustup",
    "/bin/cp -a /root/.cargo /tmp/crucible-rust-cargo-seed",
    "/bin/mv /tmp/crucible-rust-cargo-seed/bin "
    "/tmp/crucible-rust-immutable/cargo-bin",
    "/bin/chmod -R a+rX,go-w /tmp/crucible-rust-immutable "
    "/tmp/crucible-rust-cargo-seed",
))
_MUTABLE_STAGE_AT_APP = "\n".join((
    "set -eu",
    "/bin/rm -rf /tmp/crucible-cargo-home",
    "/bin/mkdir -p /tmp/crucible-cargo-home /app/target",
    "/bin/cp -R --no-preserve=ownership "
    "/tmp/crucible-rust-cargo-seed/. /tmp/crucible-cargo-home/",
    "/bin/chmod -R u+rwX,go-rwx /tmp/crucible-cargo-home",
))
_CARGO_PROBE = (
    "set -eu; "
    'test "$(command -v cargo)" = '
    '"/tmp/crucible-rust-immutable/cargo-bin/cargo"; '
    "cargo --version >/dev/null; rustc --version >/dev/null"
)


@pytest.fixture(autouse=True)
def _hermetic_images(monkeypatch):
    monkeypatch.setattr(
        ic,
        "resolve_immutable_image",
        lambda image, **_kwargs: image.split(":", 1)[0] + "@sha256:" + "a" * 64,
    )
    monkeypatch.setattr(ic, "_RUST_TOOLCHAIN_PINS", {})
    monkeypatch.delenv("CRUCIBLE_DEEPSWE_SKIP_DISK_CHECK", raising=False)


def _instance(language: str = "python") -> DeepSWEInstance:
    return DeepSWEInstance(
        task_id="task-1",
        ext_id="extid",
        repo="ex/ex",
        repository_url="https://github.com/ex/ex",
        language=language,
        category="feature_request",
        display_title="Title",
        display_description="Desc",
        base_commit_hash="cafebabe" * 5,
        docker_image=_IMAGE,
        cpus=2,
        memory_mb=8192,
        storage_mb=20480,
        build_timeout_sec=1800.0,
        allow_internet=False,
        verifier_timeout_sec=1800.0,
        agent_timeout_sec=5400.0,
        instruction="instruction body",
    )


class _FakeDocker:
    """Answer the Docker CLI as a daemon would; pass every other command on.

    Host Git commands (workspace history isolation) run for real.  ``cp``
    materialises a one-commit repository standing in for the image's
    checkout, and records which image path it was asked to copy.
    """

    def __init__(self, real_run: Any) -> None:
        self.calls: list[list[str]] = []
        self.real_run = real_run
        self.base_commit = ""

    def __call__(self, args: Any, **kwargs: Any) -> subprocess.CompletedProcess:
        argv = [str(argument) for argument in args]
        if argv[:1] != ["docker"]:
            return self.real_run(args, **kwargs)
        self.calls.append(argv)
        action = argv[1]
        stdout = ""
        if action == "create":
            stdout = "probe-id\n"
        elif action == "start":
            stdout = f"{_TOOLCHAIN} (default)\n"
        elif action == "run":
            stdout = "cid-1\n"
        elif action == "inspect":
            stdout = "true\n"
        elif action == "image":
            # The one image read a container start makes: its environment.
            assert argv[2:5] == ["inspect", "--format", _IMAGE_ENV_FORMAT], argv
            stdout = json.dumps([f"PATH={_IMAGE_PATH}", "LANG=C.UTF-8"]) + "\n"
        elif action == "cp":
            self._materialise(Path(argv[3].rstrip("/")))
        return subprocess.CompletedProcess(argv, 0, stdout=stdout, stderr="")

    def _materialise(self, workspace: Path) -> None:
        def git(*arguments: str) -> str:
            return self.real_run(
                [
                    "git", "-c", "user.name=Test", "-c",
                    "user.email=test@example.invalid", *arguments,
                ],
                cwd=workspace, check=True, capture_output=True, text=True,
            ).stdout

        git("init", "-q")
        (workspace / "main.py").write_text("print('x')\n", encoding="ascii")
        git("add", "main.py")
        git("commit", "-qm", "base")
        self.base_commit = git("rev-parse", "HEAD").strip()


def _workspace(tmp_path: Path) -> tuple[Path, Path]:
    workspace = tmp_path / "ws" / "candidate"
    (workspace / ".git").mkdir(parents=True)
    logs = tmp_path / "logs"
    assert "/app" not in str(tmp_path) and "/workspace" not in str(tmp_path)
    return workspace.resolve(), logs.resolve()


def _security_args() -> list[str]:
    return [
        "--network=none",
        "--read-only",
        "--cap-drop", "ALL",
        "--cap-add", "SETUID",
        "--cap-add", "SETGID",
        "--cap-add", "KILL",
        "--security-opt", "no-new-privileges",
        "--pids-limit", "512",
        "--ulimit", "nofile=4096:4096",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "--entrypoint", "/bin/sleep",
        "--env", "HOME=/tmp/home",
        "--env", "PYTHONDONTWRITEBYTECODE=1",
        "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=4096m",
    ]


# A container that runs as a non-root uid gets a user name, and its PATH
# loses the entries under root's home, which that uid cannot search.  A root
# runtime gets neither and the image is not read.  The expectations below
# follow the uid the code under test sees, as ``--user`` already does.
_IMAGE_ENV_FORMAT = "{{json .Config.Env}}"
_IMAGE_PATH = "/root/.local/bin:/usr/local/bin:/usr/bin:/bin"
_SEARCHABLE_IMAGE_PATH = "/usr/local/bin:/usr/bin:/bin"


def _runtime_user_env(path: str | None = None) -> list[str]:
    """The ``docker run`` arguments that fit the image to the runtime uid.

    ``path`` is the searchable PATH of an image whose PATH is not staged
    (neither Rust nor Go); those lanes read the image first.
    """

    if os.getuid() == 0:
        return []
    arguments = ["--env", "USER=crucible", "--env", "LOGNAME=crucible"]
    if path is not None:
        arguments.extend(["--env", f"PATH={path}"])
    return arguments


def _image_environment_calls(image: str) -> list[list[str]]:
    """The image read that precedes ``docker run`` on an unstaged PATH."""

    if os.getuid() == 0:
        return []
    return [["docker", "image", "inspect", "--format", _IMAGE_ENV_FORMAT, image]]


def _exec_prefix(*entries: str) -> list[str]:
    """An ``env -i`` prefix of ``entries`` and the runtime user's names."""

    names = [] if os.getuid() == 0 else ["LOGNAME=crucible", "USER=crucible"]
    return [
        "/usr/bin/env", "-i", "--",
        *sorted([*entries, *names], key=lambda entry: entry.split("=", 1)[0]),
    ]


def _container_labels(*, rust: bool = False) -> list[str]:
    labels = {**_LABELS, "io.crucible.image-digest": _DIGEST}
    if rust:
        labels["io.crucible.rust-toolchain"] = _TOOLCHAIN
    return label_args(labels)


def _resources() -> list[str]:
    return [
        "--cpus", "2", "--memory", "8192m", "--memory-swap", "8192m",
        _DIGEST, "infinity",
    ]


def _rust_pin_calls() -> list[list[str]]:
    return [
        ["docker", "pull", _IMAGE],
        [
            "docker", "create", *_container_labels(),
            "--network=none", "--read-only", "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges", "--user", "0:0",
            "--workdir", "/", "--entrypoint", "/bin/sh", _DIGEST,
            "-c", "cd / && /root/.cargo/bin/rustup default",
        ],
        ["docker", "start", "-a", "probe-id"],
        ["docker", "rm", "-f", "probe-id"],
    ]


def _rust_stage_calls(target_dir: str) -> list[list[str]]:
    runtime_user = f"{os.getuid()}:{os.getgid()}"
    probe_environment = {
        "HOME": "/tmp/home",
        "LANG": "C.UTF-8",
        "CARGO_HOME": "/tmp/crucible-cargo-home",
        "RUSTUP_HOME": "/tmp/crucible-rust-immutable/rustup",
        "CARGO_TARGET_DIR": target_dir,
        "CARGO_CACHE_AUTO_CLEAN_FREQUENCY": "never",
        "CARGO_NET_OFFLINE": "true",
        "NO_HUSKY_HOOKS": "1",
        "PATH": (
            "/tmp/crucible-rust-immutable/cargo-bin:/usr/local/sbin:"
            "/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        ),
        "RUSTUP_TOOLCHAIN": _TOOLCHAIN,
    }
    return [
        [
            "docker", "exec", "--user", "0:0", "cid-1",
            "/bin/sh", "-c", _IMMUTABLE_STAGE,
        ],
        [
            "docker", "exec", "--user", runtime_user, "cid-1",
            "/bin/sh", "-c", _MUTABLE_STAGE_AT_APP,
        ],
        [
            "docker", "exec", "--user", "0:0", "cid-1",
            "/bin/rm", "-rf", "/tmp/crucible-rust-cargo-seed",
        ],
        [
            "docker", "exec", "--user", runtime_user, "cid-1",
            "/usr/bin/env", "-i", "--",
            *(
                f"{key}={probe_environment[key]}"
                for key in sorted(probe_environment)
            ),
            "/bin/sh", "-c", _CARGO_PROBE,
        ],
    ]


def _rust_environment(target_dir: str) -> list[str]:
    return [
        "--env", "CARGO_HOME=/tmp/crucible-cargo-home",
        "--env", "RUSTUP_HOME=/tmp/crucible-rust-immutable/rustup",
        "--env", f"CARGO_TARGET_DIR={target_dir}",
        "--env", "CARGO_CACHE_AUTO_CLEAN_FREQUENCY=never",
        "--env", "CARGO_NET_OFFLINE=true",
        "--env", "NO_HUSKY_HOOKS=1",
        "--env", (
            "PATH=/tmp/crucible-rust-immutable/cargo-bin:/usr/local/sbin:"
            "/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
        ),
        "--env", f"RUSTUP_TOOLCHAIN={_TOOLCHAIN}",
    ]


def _readiness() -> list[str]:
    return ["docker", "inspect", "--format", "{{.State.Running}}", "cid-1"]


def _run_lane(
    monkeypatch, start: Any, **kwargs: Any,
) -> list[list[str]]:
    fake = _FakeDocker(subprocess.run)
    monkeypatch.setattr(subprocess, "run", fake)
    assert start(**kwargs) == "cid-1"
    monkeypatch.setattr(subprocess, "run", fake.real_run)
    return fake.calls


def _at(calls: list[list[str]], path: str) -> list[list[str]]:
    return [[argument.replace("/app", path) for argument in call]
            for call in calls]


# ---------- the default output, pinned ----------


def test_default_shell_function_and_exec_prefix_are_unchanged():
    assert hermetic_container_git_shell_function() == _SHELL_FUNCTION_AT_APP
    assert hermetic_container_git_exec_prefix((
        "PATH=/app/bin:/usr/bin:/workspace/bin:/logs/x",
        "HOME=/root",
        "A=1",
    )) == _exec_prefix("A=1", "HOME=/tmp/home", "PATH=/usr/bin:/workspace/bin")
    assert dict(CONTAINER_GIT_CONFIG)["safe.directory"] == "/app"


def test_default_rust_environment_is_unchanged():
    assert RUST_CARGO_TARGET_DIR == "/app/target"
    assert list(environment_args(toolchain=_TOOLCHAIN)) == (
        _rust_environment("/app/target")
    )


def _rust_authoring_default(workspace: Path, logs: Path) -> list[list[str]]:
    build = workspace.parent / f"{workspace.name}.cargo-target"
    return [
        *_rust_pin_calls(),
        [
            "docker", "run", "-d", "--rm", *_container_labels(rust=True),
            *_security_args(),
            *_rust_environment("/cargo-target"),
            *_runtime_user_env(),
            "-v", f"{logs}:/logs:rw",
            "-v", f"{workspace}:/app:rw",
            "-v", f"{workspace}/.git:/app/.git:ro",
            "-v", f"{build}:/cargo-target:rw",
            *_resources(),
        ],
        _readiness(),
        *_rust_stage_calls("/cargo-target"),
    ]


def test_default_rust_authoring_container_is_unchanged(tmp_path, monkeypatch):
    workspace, logs = _workspace(tmp_path)
    calls = _run_lane(
        monkeypatch,
        ic.start_authoring_container,
        inst=_instance("rust"),
        host_workspace=workspace,
        host_logs_dir=logs,
        labels=_LABELS,
    )
    assert calls == _rust_authoring_default(workspace, logs)


def _rust_verification_default(
    workspace: Path, logs: Path,
) -> list[list[str]]:
    return [
        *_rust_pin_calls(),
        [
            "docker", "run", "-d", "--rm", *_container_labels(rust=True),
            *_security_args(),
            *_rust_environment("/app/target"),
            *_runtime_user_env(),
            "-v", f"{logs}:/logs:rw",
            "-v", f"{workspace}:/app:rw",
            *_resources(),
        ],
        _readiness(),
        *_rust_stage_calls("/app/target"),
    ]


def test_default_rust_in_checkout_target_lane_is_unchanged(
    tmp_path, monkeypatch,
):
    workspace, logs = _workspace(tmp_path)
    calls = _run_lane(
        monkeypatch,
        ic.setup_instance_container,
        inst=_instance("rust"),
        host_workspace=workspace,
        host_logs_dir=logs,
        labels=_LABELS,
    )
    assert calls == _rust_verification_default(workspace, logs)


def _render_default(workspace: Path) -> list[list[str]]:
    return [
        *_rust_pin_calls(),
        [
            "docker", "run", "-d", "--rm", *_container_labels(rust=True),
            *_security_args(),
            *_rust_environment("/app/target"),
            *_runtime_user_env(),
            "-v", f"{workspace}:/app:ro",
            *_resources(),
        ],
        _readiness(),
    ]


def test_default_patch_render_container_is_unchanged(tmp_path, monkeypatch):
    workspace, _logs = _workspace(tmp_path)
    calls = _run_lane(
        monkeypatch,
        ic.start_patch_render_container,
        inst=_instance("rust"),
        host_workspace=workspace,
        labels=_LABELS,
    )
    assert calls == _render_default(workspace)


def _capture(monkeypatch, **kwargs: Any) -> list[str]:
    observed: dict[str, Any] = {}
    real_popen = subprocess.Popen

    def _popen(args: Any, **popen_kwargs: Any) -> Any:
        observed["args"] = list(args)
        return real_popen(
            [sys.executable, "-c", "import sys; sys.stdout.write('diff')"],
            **popen_kwargs,
        )

    monkeypatch.setattr(subprocess, "Popen", _popen)
    monkeypatch.setattr(
        ic,
        "inspect_docker_container_environment",
        lambda _container_id: ("PATH=/usr/bin:/bin", "LANG=C.UTF-8"),
    )
    assert ic.capture_model_patch_from_container(
        "cid-1", base_commit="1" * 40, **kwargs,
    ) == b"diff"
    return observed["args"]


def _capture_default() -> list[str]:
    return [
        "docker", "exec", "--workdir", "/app", "cid-1",
        *_exec_prefix("HOME=/tmp/home", "LANG=C.UTF-8", "PATH=/usr/bin:/bin"),
        "/bin/sh", "-c",
        f"set -eu\n{_SHELL_FUNCTION_AT_APP}\n{_RENDER_SCRIPT_TAIL}",
        "deepswe-render-patch", "1" * 40,
    ]


def test_default_patch_capture_is_unchanged(monkeypatch):
    assert _capture(monkeypatch) == _capture_default()


class _FakeContainment:
    """Record each contained command; answer the gate-path scripts."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str, tuple[str, ...], Any]] = []

    def __call__(
        self, container_id: str, command: str, **kwargs: Any,
    ) -> tuple[int, str, str]:
        self.calls.append((
            container_id,
            command,
            tuple(sorted(kwargs)),
            kwargs.get("profile"),
        ))
        if command.startswith("set -- "):
            return 0, "absent\n", ""
        return 0, "1 passed in 0.10s\n", ""


def _gate(
    monkeypatch, command: str, **main_kwargs: Any,
) -> tuple[int, dict[str, Any], _FakeContainment]:
    fake = _FakeContainment()
    monkeypatch.setattr(dv, "run_contained_docker_exec", fake)
    parameters = {
        "deepswe_metadata": {
            "container_id": "cid-1",
            "language": "python",
            "dev_verify_command": command,
            dv.GATE_CREATED_PATHS_KEY: {
                "schema_version": dv.GATE_CREATED_PATHS_SCHEMA,
                "paths": ["build"],
            },
        },
    }
    out = io.StringIO()
    rc = dv.main(
        stdin=io.StringIO(json.dumps({"parameters": parameters})),
        stdout=out,
        **main_kwargs,
    )
    return rc, json.loads(out.getvalue()), fake


_PROBE_SCRIPT_AT_APP = "\n".join((
    "set -- /app build",
    'while [ "$#" -gt 0 ]; do',
    '  if [ -e "$1/$2" ] || [ -L "$1/$2" ]; then printf "present\\n";',
    '  else printf "absent\\n"; fi',
    "  shift 2",
    "done",
))


_REMOVAL_SCRIPT_AT_APP = "\n".join((
    "set -- /app build",
    "check() {",
    '  if [ -e "$1/$2" ] || [ -L "$1/$2" ]; then',
    '    resolved=$(readlink -f "$1") || exit 42',
    '    [ "$resolved" = "$1" ] || exit 44',
    "  fi",
    "}",
    "remove() {",
    '  if [ ! -e "$1/$2" ] && [ ! -L "$1/$2" ]; then',
    '    printf "absent\\n"; return 0',
    "  fi",
    '  rm -rf -- "$1/$2" || exit 45',
    '  if [ -e "$1/$2" ] || [ -L "$1/$2" ]; then exit 46; fi',
    '  printf "removed\\n"',
    "}",
    "each() {",
    "  action=$1; shift",
    '  while [ "$#" -gt 0 ]; do "$action" "$1" "$2"; shift 2; done',
    "}",
    'each check "$@"',
    'each remove "$@"',
))


def test_default_gate_runs_in_app_with_the_deepswe_profile(monkeypatch):
    rc, payload, fake = _gate(monkeypatch, "cd /app && pytest -q")

    assert rc == 0
    assert payload["values"]["tests_passed"] == 1.0
    assert [(call[0], call[1], call[2], call[3]) for call in fake.calls] == [
        ("cid-1", _PROBE_SCRIPT_AT_APP, ("cleanup_timeout", "timeout"), None),
        ("cid-1", "cd /app && pytest -q", ("cleanup_timeout", "timeout"), None),
        ("cid-1", _REMOVAL_SCRIPT_AT_APP, ("cleanup_timeout", "timeout"), None),
    ]


# ---------- the same functions at /workspace ----------


def test_workspace_shell_function_and_exec_prefix_differ_only_by_path():
    assert hermetic_container_git_shell_function(
        workspace_destination="/workspace",
    ) == _SHELL_FUNCTION_AT_APP.replace("/app", "/workspace")
    assert hermetic_container_git_exec_prefix(
        ("PATH=/workspace/bin:/usr/bin:/app/bin:/logs/x", "HOME=/root", "A=1"),
        workspace_destination="/workspace",
    ) == _exec_prefix("A=1", "HOME=/tmp/home", "PATH=/usr/bin:/app/bin")


def test_container_git_config_names_only_the_workspace():
    from crucible.products.deepswe.git_safety import container_git_config

    assert container_git_config() == CONTAINER_GIT_CONFIG
    changed = container_git_config("/workspace")
    assert [key for key, _value in changed] == [
        key for key, _value in CONTAINER_GIT_CONFIG
    ]
    assert [
        (key, value) for key, value in changed
        if (key, value) not in CONTAINER_GIT_CONFIG
    ] == [("safe.directory", "/workspace")]


def test_cargo_target_dir_follows_the_workspace():
    from crucible.products.deepswe.rust_toolchain import cargo_target_dir

    assert cargo_target_dir() == RUST_CARGO_TARGET_DIR
    assert cargo_target_dir("/workspace") == "/workspace/target"


@pytest.mark.parametrize(
    ("start", "language", "expected"),
    [
        ("authoring", "rust", _rust_authoring_default),
        ("verification", "rust", _rust_verification_default),
    ],
)
def test_workspace_containers_differ_only_by_path(
    tmp_path, monkeypatch, start, language, expected,
):
    workspace, logs = _workspace(tmp_path)
    function = (
        ic.start_authoring_container if start == "authoring"
        else ic.setup_instance_container
    )
    calls = _run_lane(
        monkeypatch,
        function,
        inst=_instance(language),
        host_workspace=workspace,
        host_logs_dir=logs,
        labels=_LABELS,
        workspace_destination="/workspace",
    )
    assert calls == _at(expected(workspace, logs), "/workspace")
    assert not any("/app" in argument for call in calls for argument in call)


def test_workspace_render_and_capture_differ_only_by_path(
    tmp_path, monkeypatch,
):
    workspace, _logs = _workspace(tmp_path)
    calls = _run_lane(
        monkeypatch,
        ic.start_patch_render_container,
        inst=_instance("rust"),
        host_workspace=workspace,
        labels=_LABELS,
        workspace_destination="/workspace",
    )
    assert calls == _at(_render_default(workspace), "/workspace")
    assert _capture(monkeypatch, workspace_destination="/workspace") == (
        _at([_capture_default()], "/workspace")[0]
    )


@pytest.mark.parametrize(
    "destination",
    [
        "", "app", "/", "/app/", "/app//x", "/a/../app", "/./app", "/.app",
        "/-app", "/app x", "/app;x", "/ap$p", "/proc", "/sys/x", "/dev",
        "/etc", "/usr/src/app", "/bin", "/lib", "/opt", "/opt/pb", "/tmp",
        "/tmp/home", "/logs", "/logs/x", "/tests", "/solution",
        "/cargo-target", "/" + "a" * 300,
    ],
)
def test_unsafe_workspace_destinations_are_refused_before_docker(
    tmp_path, monkeypatch, destination,
):
    from crucible.products.deepswe.rust_toolchain import (
        validate_workspace_destination,
    )

    with pytest.raises(ValueError):
        validate_workspace_destination(destination)
    workspace, logs = _workspace(tmp_path)
    fake = _FakeDocker(subprocess.run)
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(ValueError):
        ic.start_authoring_container(
            _instance(),
            host_workspace=workspace,
            host_logs_dir=logs,
            workspace_destination=destination,
        )
    with pytest.raises(ValueError):
        ic.capture_model_patch_from_container(
            "cid-1", base_commit="1" * 40, workspace_destination=destination,
        )
    with pytest.raises(ValueError):
        hermetic_container_git_shell_function(
            workspace_destination=destination,
        )
    assert fake.calls == []


@pytest.mark.parametrize("destination", ["/app", "/workspace", "/testbed"])
def test_ordinary_workspace_destinations_are_accepted(destination):
    from crucible.products.deepswe.rust_toolchain import (
        validate_workspace_destination,
    )

    assert validate_workspace_destination(destination) == destination


def test_a_profile_mount_inside_or_around_the_workspace_is_refused():
    from crucible.products.deepswe.rust_toolchain import (
        validate_workspace_destination,
    )

    for other in ("/workspace", "/workspace/out", "/srv"):
        with pytest.raises(ValueError):
            validate_workspace_destination(
                "/workspace" if other != "/srv" else "/srv/workspace",
                other_mounts=(other,),
            )
    assert validate_workspace_destination(
        "/workspace", other_mounts=(None, "/out"),
    ) == "/workspace"


# ---------- the development gate at /workspace ----------


def test_gate_takes_its_workspace_and_profile_from_the_caller(monkeypatch):
    from crucible.common.runners.container_exec import (
        DEEPSWE_EXEC_PROFILE,
        PROGRAMBENCH_EXEC_PROFILE,
    )

    rc, payload, fake = _gate(
        monkeypatch,
        "cd /workspace && pytest -q",
        profile=PROGRAMBENCH_EXEC_PROFILE,
    )

    assert rc == 0
    assert payload["values"]["tests_passed"] == 1.0
    keys = ("cleanup_timeout", "profile", "timeout")
    assert [(call[0], call[1], call[2], call[3]) for call in fake.calls] == [
        (
            "cid-1",
            _PROBE_SCRIPT_AT_APP.replace("/app", "/workspace"),
            keys,
            PROGRAMBENCH_EXEC_PROFILE,
        ),
        ("cid-1", "cd /workspace && pytest -q", keys, PROGRAMBENCH_EXEC_PROFILE),
        (
            "cid-1",
            _REMOVAL_SCRIPT_AT_APP.replace("/app", "/workspace"),
            keys,
            PROGRAMBENCH_EXEC_PROFILE,
        ),
    ]
    # The registered runner's default is untouched by that call.
    rc, _payload, fake = _gate(monkeypatch, "cd /app && pytest -q")
    assert rc == 0
    assert all(call[3] is None for call in fake.calls)
    assert DEEPSWE_EXEC_PROFILE.workspace_destination == "/app"
    assert dv._CONTAINER_WORKSPACE == "/app"


@pytest.mark.parametrize(
    "change",
    [
        {"dev_verify_command": None},
        {"baseline_container_id": "base-1"},
        {"top": {"breach_observations": True}},
        {"top": {dv.DECLARED_VERIFICATION_SURFACE_KEY: {}}},
        # A plan's recorded build settings make the runner render and run
        # its own Go form once more per setting, and that form addresses
        # /app.
        {
            "language": "go",
            "dev_verify_command": GoTestForm().gate_command(),
            "top": {dv.PLAN_BUILD_SETTINGS_KEY: {
                "schema_version": dv.PLAN_BUILD_SETTINGS_SCHEMA,
                "settings": ["integration"],
            }},
        },
        # A base evidence request plays the command on the clean base, a
        # DeepSWE container at /app.
        {"top": {dv.FLAKY_BASE_EVIDENCE_REQUEST_KEY: {}}},
    ],
)
def test_gate_on_another_workspace_refuses_app_bound_lanes(
    monkeypatch, change,
):
    from crucible.common.runners.container_exec import (
        PROGRAMBENCH_EXEC_PROFILE,
    )

    fake = _FakeContainment()
    monkeypatch.setattr(dv, "run_contained_docker_exec", fake)
    metadata: dict[str, Any] = {
        "container_id": "cid-1",
        "language": "python",
        "dev_verify_command": "cd /workspace && pytest -q",
    }
    parameters: dict[str, Any] = {"deepswe_metadata": metadata}
    for key, value in change.items():
        if key == "top":
            parameters.update(value)
        elif value is None:
            metadata.pop(key)
        else:
            metadata[key] = value
    out = io.StringIO()
    rc = dv.main(
        stdin=io.StringIO(json.dumps({"parameters": parameters})),
        stdout=out,
        profile=PROGRAMBENCH_EXEC_PROFILE,
    )

    assert rc == 2
    payload = json.loads(out.getvalue())
    assert payload["values"][
        "dev_verify_runner_configuration_unavailable"
    ] == 1.0
    assert fake.calls == []


# ---------- the ProgramBench containment profiles ----------


def _bind(destination: str, source: str, rw: bool) -> dict[str, Any]:
    return {
        "Destination": destination, "Source": source,
        "RW": rw, "Type": "bind",
    }


def _inspect(
    mounts: list[dict[str, Any]],
    *,
    phase: str,
    env: list[str] | None = None,
) -> str:
    return json.dumps([{
        "Id": _CANONICAL_ID,
        "State": {"Running": True},
        "Config": {
            "User": "1000:1000",
            "Entrypoint": ["/bin/sleep"],
            "Cmd": ["infinity"],
            "Labels": {
                "io.crucible.managed": "true",
                "io.crucible.phase": phase,
            },
            "Env": env or [],
        },
        "HostConfig": {
            "CapDrop": ["ALL"],
            "CapAdd": ["CAP_KILL", "CAP_SETGID", "CAP_SETUID"],
            "SecurityOpt": ["no-new-privileges"],
            "NetworkMode": "none",
            "ReadonlyRootfs": True,
            "Privileged": False,
            "PidMode": "",
            "IpcMode": "private",
            "UTSMode": "",
            "UsernsMode": "",
            "CgroupnsMode": "private",
            "Devices": [],
            "DeviceRequests": None,
            "PidsLimit": 512,
            "Tmpfs": {"/tmp": "rw,exec,nosuid,nodev,size=4096m"},
        },
        "Mounts": mounts,
    }])


def _validate(monkeypatch, payload: str, profile: Any) -> Any:
    monkeypatch.setattr(
        containment,
        "_run_docker",
        lambda *_args, **_kwargs: subprocess.CompletedProcess(
            [], 0, stdout=payload, stderr="",
        ),
    )
    return containment._validate_source_container(
        "candidate", deadline=time.monotonic() + 1, profile=profile,
    )


_EXEC_MOUNTS = [
    _bind("/workspace", "/host/ws", True),
    _bind("/workspace/.git", "/host/ws/.git", False),
    _bind("/logs", "/host/logs", True),
]
_REF_MOUNTS = [
    _bind("/workspace", "/host/scratch", True),
    _bind("/workspace/.git", "/host/scratch/.git", False),
]


def test_programbench_exec_profile_is_accepted(monkeypatch):
    profile = containment.PROGRAMBENCH_EXEC_PROFILE

    assert profile.workspace_destination == "/workspace"
    assert profile.git_destination == "/workspace/.git"
    assert profile.logs_destination == "/logs"
    assert _validate(
        monkeypatch, _inspect(_EXEC_MOUNTS, phase="authoring"), profile,
    ) == (1000, 1000, _CANONICAL_ID, Path("/host/ws"), Path("/host/logs"))
    assert _validate(
        monkeypatch,
        _inspect(
            [*_EXEC_MOUNTS, _bind("/cargo-target", "/host/ws.cargo-target", True)],
            phase="authoring",
            env=["CARGO_TARGET_DIR=/cargo-target"],
        ),
        profile,
    ) == (1000, 1000, _CANONICAL_ID, Path("/host/ws"), Path("/host/logs"))


def test_programbench_reference_profile_is_accepted(monkeypatch):
    profile = containment.PROGRAMBENCH_REF_PROFILE

    assert profile.workspace_destination == "/workspace"
    assert profile.logs_destination is None
    assert profile.build_output_destination is None
    assert _validate(
        monkeypatch, _inspect(_REF_MOUNTS, phase="reference-probe"), profile,
    ) == (1000, 1000, _CANONICAL_ID, Path("/host/scratch"), None)


@pytest.mark.parametrize(
    ("profile_name", "mounts", "phase"),
    [
        # The workspace's Git bind is required in every profile.
        ("PROGRAMBENCH_REF_PROFILE", _REF_MOUNTS[:1], "reference-probe"),
        # The reference container has no logs and no build output mount.
        (
            "PROGRAMBENCH_REF_PROFILE",
            [*_REF_MOUNTS, _bind("/logs", "/host/logs", True)],
            "reference-probe",
        ),
        # Each profile admits only its own container phase and workspace.
        ("PROGRAMBENCH_REF_PROFILE", _REF_MOUNTS, "authoring"),
        ("PROGRAMBENCH_EXEC_PROFILE", _EXEC_MOUNTS, "reference-probe"),
        (
            "PROGRAMBENCH_EXEC_PROFILE",
            [
                _bind("/app", "/host/ws", True),
                _bind("/app/.git", "/host/ws/.git", False),
                _bind("/logs", "/host/logs", True),
            ],
            "authoring",
        ),
        ("DEEPSWE_EXEC_PROFILE", _EXEC_MOUNTS, "authoring"),
    ],
)
def test_programbench_profiles_refuse_other_topologies(
    monkeypatch, profile_name, mounts, phase,
):
    with pytest.raises(containment.ExecContainmentError):
        _validate(
            monkeypatch,
            _inspect(mounts, phase=phase),
            getattr(containment, profile_name),
        )


# ---------- population, authoring and capture at /workspace ----------


def _mounts_from_run(run_args: list[str]) -> list[dict[str, Any]]:
    mounts = []
    for index, argument in enumerate(run_args[:-1]):
        if argument == "-v":
            source, destination, mode = run_args[index + 1].rsplit(":", 2)
            mounts.append(_bind(destination, source, mode == "rw"))
    return mounts


def test_workspace_population_authoring_and_capture_at_workspace(
    tmp_path, monkeypatch,
):
    from crucible.common.runners.container_exec import (
        PROGRAMBENCH_EXEC_PROFILE,
    )

    fake = _FakeDocker(subprocess.run)
    monkeypatch.setattr(subprocess, "run", fake)
    workspace = (tmp_path / "ws" / "candidate").resolve()
    logs = (tmp_path / "logs").resolve()

    # The pin is the commit the image carries: read once after the copy.
    pinned: dict[str, str] = {}
    real_sanitize = ic._sanitize_workspace_history

    def _sanitize(path: Path, *, base_commit: str) -> str:
        pinned["base"] = fake.base_commit
        return real_sanitize(path, base_commit=fake.base_commit)

    monkeypatch.setattr(ic, "_sanitize_workspace_history", _sanitize)
    base = ic.populate_workspace_from_image(
        _IMAGE, workspace, base_commit="unused",
        image_app_path="/workspace",
    )
    assert base == pinned["base"]
    assert (workspace / ".git").is_dir()
    assert ["docker", "cp", "probe-id:/workspace/.", f"{workspace}/"] in (
        fake.calls
    )

    population_calls = len(fake.calls)
    assert ic.start_authoring_container(
        _instance(),
        host_workspace=workspace,
        host_logs_dir=logs,
        labels=_LABELS,
        workspace_destination=PROGRAMBENCH_EXEC_PROFILE.workspace_destination,
    ) == "cid-1"
    run_args = next(
        call for call in fake.calls[population_calls:]
        if call[:2] == ["docker", "run"]
    )
    assert _mounts_from_run(run_args) == [
        _bind("/logs", str(logs), True),
        _bind("/workspace", str(workspace), True),
        _bind("/workspace/.git", f"{workspace}/.git", False),
    ]
    # The container is fitted to the runtime uid at /workspace as at /app.
    fitted = _runtime_user_env(_SEARCHABLE_IMAGE_PATH)
    start = run_args.index("-v") - len(fitted)
    assert run_args[start:start + len(fitted)] == fitted
    # The unchanged contained-exec checks accept the container just built.
    phase = next(
        argument.split("=", 1)[1] for argument in run_args
        if argument.startswith("io.crucible.phase=")
    )
    assert _validate(
        monkeypatch,
        _inspect(_mounts_from_run(run_args), phase=phase),
        PROGRAMBENCH_EXEC_PROFILE,
    )[3] == workspace

    capture = _capture(monkeypatch, workspace_destination="/workspace")
    assert capture[:5] == ["docker", "exec", "--workdir", "/workspace", "cid-1"]
    script = capture[capture.index("/bin/sh") + 2]
    assert "--git-dir=/workspace/.git" in script
    assert "--work-tree=/workspace" in script
    assert "safe.directory=/workspace" in script
    for call in [*fake.calls, capture]:
        assert not any("/app" in argument for argument in call), call


# ---------- boundaries of the workspace seam ----------


def test_the_gate_runs_only_under_an_authoring_exec_profile(monkeypatch):
    """Candidate test commands never run in another kind of container."""

    rogue = containment.ContainerExecProfile(
        name="rogue",
        workspace_destination="/srv/x",
        git_destination="/srv/x/.git",
        logs_destination="/srv/logs",
        allowed_phases=frozenset({"authoring", "reference-probe"}),
        helper_cache_env="CRUCIBLE_PROGRAMBENCH_HELPER_DIR",
    )
    for profile in (containment.PROGRAMBENCH_REF_PROFILE, rogue):
        rc, payload, fake = _gate(
            monkeypatch, "cd /workspace && pytest -q", profile=profile,
        )
        assert rc == 2, profile.name
        assert payload["values"][
            "dev_verify_runner_configuration_unavailable"
        ] == 1.0
        assert fake.calls == []


def test_the_gate_refuses_metadata_naming_another_workspace(monkeypatch):
    fake = _FakeContainment()
    monkeypatch.setattr(dv, "run_contained_docker_exec", fake)
    for profile, named in (
        (containment.DEEPSWE_EXEC_PROFILE, "/workspace"),
        (containment.PROGRAMBENCH_EXEC_PROFILE, "/app"),
    ):
        parameters = {
            "deepswe_metadata": {
                "container_id": "cid-1",
                "language": "python",
                "dev_verify_command": "pytest -q",
                "workspace_destination": named,
            },
        }
        out = io.StringIO()
        rc = dv.main(
            stdin=io.StringIO(json.dumps({"parameters": parameters})),
            stdout=out,
            profile=profile,
        )
        assert rc == 2
        assert json.loads(out.getvalue())["values"][
            "dev_verify_runner_configuration_unavailable"
        ] == 1.0
    assert fake.calls == []


def test_a_root_mount_overlaps_every_workspace():
    from crucible.products.deepswe.rust_toolchain import (
        validate_workspace_destination,
    )

    with pytest.raises(ValueError):
        validate_workspace_destination("/workspace", other_mounts=("/",))


@pytest.mark.parametrize("source", ["/", "/proc/../etc", "relative", "/proc"])
def test_population_refuses_an_unsafe_image_path_before_docker(
    tmp_path, monkeypatch, source,
):
    fake = _FakeDocker(subprocess.run)
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(ValueError):
        ic.populate_workspace_from_image(
            _IMAGE, tmp_path / "ws", base_commit="c", image_app_path=source,
        )
    assert fake.calls == []


def test_tier_tool_workdir_follows_the_named_workspace():
    from crucible.workflows import tier

    assert tier._authoring_container_workdir(None) == "/app"
    assert tier._authoring_container_workdir(
        {"deepswe_metadata": {"container_id": "cid-1"}},
    ) == "/app"
    assert tier._authoring_container_workdir(
        {"swebench_metadata": {"container_id": "cid-1"}},
    ) == "/testbed"
    assert tier._authoring_container_workdir(
        {
            "deepswe_metadata": {
                "container_id": "cid-1",
                "workspace_destination": "/workspace",
            },
        },
    ) == "/workspace"
    with pytest.raises(ValueError):
        tier._authoring_container_workdir(
            {
                "deepswe_metadata": {
                    "container_id": "cid-1",
                    "workspace_destination": "/tmp",
                },
            },
        )


# ---------- a locally built image named through an image resolver ----------


_LOCAL_ID = "sha256:" + "d" * 64


def _population_default(workspace: Path) -> list[list[str]]:
    labels = label_args({**_LABELS, "io.crucible.phase": "workspace-population"})
    return [
        ["docker", "create", *labels, _DIGEST],
        ["docker", "cp", "probe-id:/app/.", f"{workspace}/"],
        ["docker", "rm", "probe-id"],
    ]


def _populate(
    monkeypatch, workspace: Path, **kwargs: Any,
) -> tuple[str, _FakeDocker]:
    fake = _FakeDocker(subprocess.run)
    monkeypatch.setattr(subprocess, "run", fake)
    real_sanitize = ic._sanitize_workspace_history

    def _sanitize(path: Path, *, base_commit: str) -> str:
        return real_sanitize(path, base_commit=fake.base_commit)

    monkeypatch.setattr(ic, "_sanitize_workspace_history", _sanitize)
    base = ic.populate_workspace_from_image(
        _IMAGE,
        workspace,
        base_commit="unused",
        labels={**_LABELS, "io.crucible.phase": "workspace-population"},
        **kwargs,
    )
    monkeypatch.setattr(subprocess, "run", fake.real_run)
    assert base == fake.base_commit
    return base, fake


def test_default_population_is_unchanged(tmp_path, monkeypatch):
    workspace = (tmp_path / "ws" / "candidate").resolve()
    _base, fake = _populate(monkeypatch, workspace)
    assert fake.calls == _population_default(workspace)


def test_explicit_none_resolver_is_the_default(tmp_path, monkeypatch):
    workspace = (tmp_path / "ws" / "candidate").resolve()
    _base, fake = _populate(monkeypatch, workspace, image_resolver=None)
    assert fake.calls == _population_default(workspace)

    other = tmp_path / "other"
    other.mkdir()
    workspace, logs = _workspace(other)
    for function, expected in (
        (ic.start_authoring_container, _rust_authoring_default),
        (ic.setup_instance_container, _rust_verification_default),
    ):
        monkeypatch.setattr(ic, "_RUST_TOOLCHAIN_PINS", {})
        calls = _run_lane(
            monkeypatch,
            function,
            inst=_instance("rust"),
            host_workspace=workspace,
            host_logs_dir=logs,
            labels=_LABELS,
            image_resolver=None,
        )
        assert calls == expected(workspace, logs)


class _Resolver:
    """Answer an image name with a fixed value and record each question."""

    def __init__(self, answer: object = _LOCAL_ID) -> None:
        self.asked: list[str] = []
        self.answer = answer

    def __call__(self, image: str) -> str:
        self.asked.append(image)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer  # type: ignore[return-value]


def _no_registry(monkeypatch) -> None:
    def _refuse(*_args: Any, **_kwargs: Any) -> str:
        raise AssertionError("registry resolution must not run")

    monkeypatch.setattr(ic, "resolve_immutable_image", _refuse)
    monkeypatch.setattr(ic, "pull_image", _refuse)


def _with_local_id(calls: list[list[str]]) -> list[list[str]]:
    """The default calls without the pull, naming the local image id."""

    return [
        [argument.replace(_DIGEST, _LOCAL_ID) for argument in call]
        for call in calls
        if call[:2] != ["docker", "pull"]
    ]


def _assert_no_registry_use(calls: list[list[str]]) -> None:
    for call in calls:
        assert call[1] != "pull", call
        if call[1:3] == ["image", "inspect"]:
            # Only the resolved image's environment may be read, locally.
            assert call[3:] == ["--format", _IMAGE_ENV_FORMAT, _LOCAL_ID], call
        assert not any(_DIGEST in argument for argument in call), call
        assert _IMAGE not in call, call


def test_resolver_population_creates_from_the_resolved_image(
    tmp_path, monkeypatch,
):
    _no_registry(monkeypatch)
    resolver = _Resolver()
    workspace = (tmp_path / "ws" / "candidate").resolve()
    _base, fake = _populate(monkeypatch, workspace, image_resolver=resolver)

    assert resolver.asked == [_IMAGE]
    assert fake.calls == _with_local_id(_population_default(workspace))
    assert fake.calls[0][-1] == _LOCAL_ID
    _assert_no_registry_use(fake.calls)


@pytest.mark.parametrize(
    ("start", "expected"),
    [
        ("authoring", _rust_authoring_default),
        ("verification", _rust_verification_default),
    ],
)
def test_resolver_container_runs_the_resolved_image_without_a_pull(
    tmp_path, monkeypatch, start, expected,
):
    _no_registry(monkeypatch)
    resolver = _Resolver()
    workspace, logs = _workspace(tmp_path)
    calls = _run_lane(
        monkeypatch,
        (
            ic.start_authoring_container if start == "authoring"
            else ic.setup_instance_container
        ),
        inst=_instance("rust"),
        host_workspace=workspace,
        host_logs_dir=logs,
        labels=_LABELS,
        image_resolver=resolver,
    )

    assert resolver.asked == [_IMAGE]
    assert calls == _with_local_id(expected(workspace, logs))
    _assert_no_registry_use(calls)
    # The toolchain probe and the task container both use the answer, and
    # the container's digest label records it.
    create = next(call for call in calls if call[1] == "create")
    run = next(call for call in calls if call[1] == "run")
    assert create[create.index("-c") - 1] == _LOCAL_ID
    assert run[-2:] == [_LOCAL_ID, "infinity"]
    assert f"io.crucible.image-digest={_LOCAL_ID}" in run
    # A local id is not a registry pin and is never cached as one.
    assert ic._RUST_TOOLCHAIN_PINS == {}


@pytest.mark.parametrize("start", ["authoring", "verification"])
def test_resolver_answers_never_touch_the_rust_pin_cache(
    tmp_path, monkeypatch, start,
):
    # A resolver may answer with any reference, even one shaped like a
    # registry pin. The process-wide cache holds only pins read through the
    # registry path, so a resolver run neither reads nor writes it.
    _no_registry(monkeypatch)
    pinned = "other/repo@sha256:" + "b" * 64
    stale = {pinned: "stale-toolchain"}
    monkeypatch.setattr(ic, "_RUST_TOOLCHAIN_PINS", dict(stale))
    resolver = _Resolver(pinned)
    workspace, logs = _workspace(tmp_path)
    calls = _run_lane(
        monkeypatch,
        (
            ic.start_authoring_container if start == "authoring"
            else ic.setup_instance_container
        ),
        inst=_instance("rust"),
        host_workspace=workspace,
        host_logs_dir=logs,
        labels=_LABELS,
        image_resolver=resolver,
    )

    assert resolver.asked == [_IMAGE]
    # The toolchain is read from the resolved image, not from the cache.
    create = next(call for call in calls if call[1] == "create")
    assert create[create.index("-c") - 1] == pinned
    run = next(call for call in calls if call[1] == "run")
    assert f"io.crucible.rust-toolchain={_TOOLCHAIN}" in run
    assert "io.crucible.rust-toolchain=stale-toolchain" not in run
    assert ic._RUST_TOOLCHAIN_PINS == stale

    # Without the stale entry, nothing is cached either.
    monkeypatch.setattr(ic, "_RUST_TOOLCHAIN_PINS", {})
    _run_lane(
        monkeypatch,
        (
            ic.start_authoring_container if start == "authoring"
            else ic.setup_instance_container
        ),
        inst=_instance("rust"),
        host_workspace=workspace,
        host_logs_dir=logs,
        labels=_LABELS,
        image_resolver=_Resolver(pinned),
    )
    assert ic._RUST_TOOLCHAIN_PINS == {}


@pytest.mark.parametrize("runtime_uid", [0, 1234])
def test_resolver_authoring_container_at_workspace(
    tmp_path, monkeypatch, runtime_uid,
):
    # Both shapes are pinned whatever uid the tests run as: a root runtime
    # reads no image and gets no user name; a non-root one reads the
    # resolved image, locally, and gets the name and the searchable PATH.
    monkeypatch.setattr(ic.os, "getuid", lambda: runtime_uid)
    _no_registry(monkeypatch)
    resolver = _Resolver()
    workspace, logs = _workspace(tmp_path)
    calls = _run_lane(
        monkeypatch,
        ic.start_authoring_container,
        inst=_instance(),
        host_workspace=workspace,
        host_logs_dir=logs,
        labels=_LABELS,
        workspace_destination="/workspace",
        image_resolver=resolver,
    )

    assert resolver.asked == [_IMAGE]
    assert _image_environment_calls(_LOCAL_ID) == (
        [] if runtime_uid == 0 else [[
            "docker", "image", "inspect", "--format",
            "{{json .Config.Env}}", _LOCAL_ID,
        ]]
    )
    assert _runtime_user_env(_SEARCHABLE_IMAGE_PATH) == (
        [] if runtime_uid == 0 else [
            "--env", "USER=crucible", "--env", "LOGNAME=crucible",
            "--env", "PATH=/usr/local/bin:/usr/bin:/bin",
        ]
    )
    _assert_no_registry_use(calls)
    assert calls == [
        *_image_environment_calls(_LOCAL_ID),
        [
            "docker", "run", "-d", "--rm",
            *label_args({**_LABELS, "io.crucible.image-digest": _LOCAL_ID}),
            *_security_args(),
            *_runtime_user_env(_SEARCHABLE_IMAGE_PATH),
            "-v", f"{logs}:/logs:rw",
            "-v", f"{workspace}:/workspace:rw",
            "-v", f"{workspace}/.git:/workspace/.git:ro",
            "--cpus", "2", "--memory", "8192m", "--memory-swap", "8192m",
            _LOCAL_ID, "infinity",
        ],
        _readiness(),
    ]


@pytest.mark.parametrize(
    "answer",
    [
        ValueError("image id changed"),
        ic.ImmutableImageError("labels differ"),
        "",
        "-v",
        "--privileged",
        "sha256:abc def",
        "sha256:abc\n",
        "sha256:abc\x00",
        None,
        42,
    ],
)
def test_a_refused_or_unusable_resolution_stops_before_docker(
    tmp_path, monkeypatch, answer,
):
    _no_registry(monkeypatch)
    resolver = _Resolver(answer)
    workspace, logs = _workspace(tmp_path)
    fake = _FakeDocker(subprocess.run)
    monkeypatch.setattr(subprocess, "run", fake)
    with pytest.raises(ic.InstanceContainerSetupError):
        ic.start_authoring_container(
            _instance("rust"),
            host_workspace=workspace,
            host_logs_dir=logs,
            labels=_LABELS,
            image_resolver=resolver,
        )
    with pytest.raises(ic.InstanceContainerSetupError):
        ic.setup_instance_container(
            _instance(),
            host_workspace=workspace,
            host_logs_dir=logs,
            labels=_LABELS,
            image_resolver=resolver,
        )
    with pytest.raises(ic.InstanceContainerSetupError):
        ic.populate_workspace_from_image(
            _IMAGE,
            tmp_path / "population",
            base_commit="c",
            image_resolver=resolver,
        )
    assert resolver.asked == [_IMAGE, _IMAGE, _IMAGE]
    assert fake.calls == []
