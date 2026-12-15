# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Host-Git safety boundary for image-derived DeepSWE checkouts.

DeepSWE workspaces originate in benchmark images.  Their working-tree bytes
are benchmark input, but image-provided Git metadata is not trusted execution
configuration: local config, hooks, fsmonitor commands, filters, alternates,
or metadata symlinks must never make a host-side Git probe execute code or
escape the copied object store.
"""

from __future__ import annotations

import json
import os
import posixpath
import re
import shlex
import stat
import subprocess
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path

from .rust_toolchain import (
    DEFAULT_WORKSPACE_DESTINATION,
    GO_BIN,
    RUST_BUILD_TARGET_DIR,
    RUST_CARGO_BIN,
    validate_workspace_destination,
)


class GitMetadataSafetyError(RuntimeError):
    """Image-derived Git metadata is unsafe for host-side Git."""


class ContainerGitEnvironmentError(RuntimeError):
    """A managed container's inherited environment cannot be made safe."""


_SAFE_GIT_CONFIG = b"""\
[core]
\trepositoryformatversion = 0
\tfilemode = true
\tbare = false
\tlogallrefupdates = false
\thooksPath = /dev/null
\tfsmonitor = false
\tuntrackedCache = false
[protocol "file"]
\tallow = never
[protocol "ext"]
\tallow = never
"""

GIT_SAFE_OPTIONS: tuple[str, ...] = (
    "-c", "core.hooksPath=/dev/null",
    "-c", "core.fsmonitor=false",
    "-c", "core.untrackedCache=false",
    "-c", "protocol.file.allow=never",
    "-c", "protocol.ext.allow=never",
)


CONTAINER_GIT_CONFIG: tuple[tuple[str, str], ...] = (
    ("core.hooksPath", "/dev/null"),
    ("core.fsmonitor", "false"),
    ("core.untrackedCache", "false"),
    ("core.attributesFile", "/dev/null"),
    ("core.excludesFile", "/dev/null"),
    ("safe.directory", "/app"),
    ("protocol.allow", "never"),
    ("protocol.file.allow", "never"),
    ("protocol.ext.allow", "never"),
)


def container_git_config(
    workspace_destination: str = DEFAULT_WORKSPACE_DESTINATION,
) -> tuple[tuple[str, str], ...]:
    """Return ``CONTAINER_GIT_CONFIG`` with ``safe.directory`` naming the
    container path of the checkout; the default reproduces it exactly."""

    validate_workspace_destination(workspace_destination)
    return tuple(
        (key, workspace_destination if key == "safe.directory" else value)
        for key, value in CONTAINER_GIT_CONFIG
    )


_CONTAINER_GIT_COMMAND_ENV: tuple[tuple[str, str], ...] = (
    ("GIT_CONFIG_NOSYSTEM", "1"),
    ("GIT_CONFIG_SYSTEM", "/dev/null"),
    ("GIT_CONFIG_GLOBAL", "/dev/null"),
    ("GIT_ATTR_NOSYSTEM", "1"),
    ("GIT_TERMINAL_PROMPT", "0"),
    ("GIT_OPTIONAL_LOCKS", "0"),
)

_CONTAINER_ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_UNSAFE_SHELL_ENV = frozenset({
    "BASH_ENV",
    "BASHOPTS",
    "CDPATH",
    "ENV",
    "GLOBIGNORE",
    "PROMPT_COMMAND",
    "PS4",
    "SHELLOPTS",
})
_DEFAULT_CONTAINER_PATH = (
    "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
)
_WRITABLE_OR_AUTHORITY_MOUNTS = (
    "/app",
    "/logs",
    "/tests",
    "/solution",
    "/tmp",
    RUST_BUILD_TARGET_DIR,
)
# Task images are built as root, while managed containers run as the host's
# non-root uid, which has no entry in the image's user database.  Tools that
# ask for the current user's name (``getpass.getuser``) read these variables
# first, so a fixed name keeps them working.
CONTAINER_USER_NAME = "crucible"
# Root's home is not searchable by another uid in the task images, and a PATH
# lookup that meets an unsearchable directory reports EACCES instead of
# ENOENT for a program that does not exist anywhere.
_RUNTIME_UNSEARCHABLE_HOME = "/root"


def _under_runtime_unsearchable_home(entry: str) -> bool:
    """Whether a lookup in ``entry`` searches root's home on the way.

    Lexical, as the kernel resolves it: ``/root/../usr/bin`` also needs
    search permission on ``/root``.
    """

    if not entry.startswith("/"):
        return False
    home = _RUNTIME_UNSEARCHABLE_HOME.strip("/").split("/")
    current: list[str] = []
    for part in entry.split("/"):
        if part in ("", "."):
            continue
        if current == home:
            return True
        if part == "..":
            current = current[:-1]
        else:
            current.append(part)
    return current == home


def runtime_user_path(value: str, *, runtime_uid: int) -> str:
    """Drop the PATH entries a non-root runtime uid cannot search.

    Entries under root's home are left out; every other entry keeps its
    place.  A root runtime keeps ``value`` unchanged.
    """

    if runtime_uid == 0:
        return value
    kept = [
        entry for entry in value.split(":")
        if not _under_runtime_unsearchable_home(entry)
    ]
    return ":".join(kept) or _DEFAULT_CONTAINER_PATH


def runtime_user_environment(*, runtime_uid: int) -> dict[str, str]:
    """Return the user-name variables for a non-root runtime uid.

    A root runtime has its own user database entry and gets none.
    """

    if runtime_uid == 0:
        return {}
    return {"USER": CONTAINER_USER_NAME, "LOGNAME": CONTAINER_USER_NAME}


def _hermetic_container_path(
    value: str,
    workspace_destination: str = DEFAULT_WORKSPACE_DESTINATION,
) -> str:
    # The checkout is writable by candidate code wherever it is mounted.
    excluded_roots = (
        workspace_destination,
        *_WRITABLE_OR_AUTHORITY_MOUNTS[1:],
    )
    safe: list[str] = []
    for entry in value.split(":"):
        if not entry.startswith("/"):
            continue
        normalized = "/" + posixpath.normpath(entry).lstrip("/")
        # The Rust and Go bootstraps create these exact root-owned executable
        # directories from immutable image bytes.  Mutable Cargo and Go module
        # state lives in separate /tmp directories and is never executable
        # PATH authority.
        if normalized in (RUST_CARGO_BIN, GO_BIN):
            if normalized not in safe:
                safe.append(normalized)
            continue
        if any(
            normalized == root or normalized.startswith(root + "/")
            for root in excluded_roots
        ):
            continue
        if normalized not in safe:
            safe.append(normalized)
    return ":".join(safe) or _DEFAULT_CONTAINER_PATH


def _container_environment_mapping(
    inherited: Mapping[str, str] | Iterable[str],
) -> dict[str, str]:
    if isinstance(inherited, Mapping):
        entries = inherited.items()
    else:
        parsed: list[tuple[str, str]] = []
        for entry in inherited:
            if not isinstance(entry, str) or "=" not in entry:
                raise ContainerGitEnvironmentError(
                    "container environment entries must be KEY=VALUE strings"
                )
            key, value = entry.split("=", 1)
            parsed.append((key, value))
        entries = parsed

    result: dict[str, str] = {}
    for key, value in entries:
        if not isinstance(key, str) or not isinstance(value, str):
            raise ContainerGitEnvironmentError(
                "container environment keys and values must be strings"
            )
        if not _CONTAINER_ENV_NAME.fullmatch(key):
            # This also rejects Bash's exported-function encoding
            # (``BASH_FUNC_name%%``) and option-shaped env assignments.
            continue
        result[key] = value
    return result


def hermetic_container_git_environment(
    inherited: Mapping[str, str] | Iterable[str],
    *,
    runtime_uid: int | None = None,
    workspace_destination: str = DEFAULT_WORKSPACE_DESTINATION,
) -> dict[str, str]:
    """Return the shared safe environment for in-container Git authority.

    Non-dangerous image environment is retained so task runtimes keep their
    dependency/toolchain configuration. Ambient Git controls, shell startup
    injection, and exported Bash functions are discarded. Repository identity
    and Git configuration are deliberately *not* exported here: the trusted
    harness receives those only through a non-exported ``git()`` wrapper, so
    nested project tests retain normal Git semantics for their own temp repos.

    ``runtime_uid`` is the uid the command runs as, by default this
    process's uid, which managed containers are started with.  For a
    non-root uid the user-name variables are set and PATH entries it cannot
    search are left out (``runtime_user_environment``, ``runtime_user_path``).

    ``PATH`` entries below ``workspace_destination``, the container path of
    the checkout, are dropped like those below the other writable mounts.
    """

    validate_workspace_destination(workspace_destination)
    if runtime_uid is None:
        runtime_uid = os.getuid()
    source = _container_environment_mapping(inherited)
    env = {
        key: value
        for key, value in source.items()
        if not key.startswith("GIT_")
        and not key.startswith("BASH_FUNC_")
        and key not in _UNSAFE_SHELL_ENV
    }
    env["PATH"] = _hermetic_container_path(
        runtime_user_path(
            env.get("PATH", _DEFAULT_CONTAINER_PATH), runtime_uid=runtime_uid,
        ),
        workspace_destination,
    )
    env["HOME"] = "/tmp/home"
    env.update(runtime_user_environment(runtime_uid=runtime_uid))
    return env


def hermetic_container_git_exec_prefix(
    inherited: Mapping[str, str] | Iterable[str],
    *,
    workspace_destination: str = DEFAULT_WORKSPACE_DESTINATION,
) -> list[str]:
    """Build an ``env -i`` argv prefix for a hermetic container command."""

    env = hermetic_container_git_environment(
        inherited, workspace_destination=workspace_destination,
    )
    return [
        "/usr/bin/env",
        "-i",
        "--",
        *(f"{key}={env[key]}" for key in sorted(env)),
    ]


def hermetic_container_git_shell_function(
    *,
    workspace_destination: str = DEFAULT_WORKSPACE_DESTINATION,
) -> str:
    """Return the non-exported Git authority wrapper used by B/C and tests.

    The wrapper names ``workspace_destination``, the container path of the
    checkout, as its work tree, Git directory and only safe directory.
    """

    assignments = " ".join(
        f"{key}={shlex.quote(value)}"
        for key, value in _CONTAINER_GIT_COMMAND_ENV
    )
    command = [
        "/usr/bin/git",
        f"--git-dir={workspace_destination}/.git",
        f"--work-tree={workspace_destination}",
    ]
    for key, value in container_git_config(workspace_destination):
        command.extend(("-c", f"{key}={value}"))
    rendered_command = " ".join(shlex.quote(part) for part in command)
    return (
        "git() {\n"
        '    if [ "$#" -gt 0 ] && [ "$1" = "diff" ]; then\n'
        "        shift\n"
        '        set -- diff --no-ext-diff --no-textconv "$@"\n'
        "    fi\n"
        f'    {assignments} {rendered_command} "$@"\n'
        "}"
    )


def inspect_docker_container_environment(container_id: str) -> tuple[str, ...]:
    """Read a container's configured environment without executing in it."""

    if not isinstance(container_id, str) or not container_id.strip():
        raise ContainerGitEnvironmentError("container id must be non-empty")
    try:
        result = subprocess.run(
            [
                "docker",
                "inspect",
                "--format",
                "{{json .Config.Env}}",
                "--",
                container_id,
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ContainerGitEnvironmentError(
            f"cannot inspect container environment: {exc}"
        ) from exc
    if result.returncode != 0:
        raise ContainerGitEnvironmentError(
            "cannot inspect container environment: "
            f"{(result.stderr or '')[-1000:]}"
        )
    try:
        payload = json.loads(result.stdout)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ContainerGitEnvironmentError(
            "container environment inspect returned invalid JSON"
        ) from exc
    if payload is None:
        return ()
    if not isinstance(payload, list) or not all(
        isinstance(entry, str) and "=" in entry for entry in payload
    ):
        raise ContainerGitEnvironmentError(
            "container environment inspect returned an invalid shape"
        )
    return tuple(payload)


def sanitized_git_env(**overrides: str) -> dict[str, str]:
    """Return a per-subprocess environment with ambient Git policy removed."""

    env = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith("GIT_")
    }
    env.update({
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ATTR_NOSYSTEM": "1",
        "GIT_TERMINAL_PROMPT": "0",
    })
    env.update(overrides)
    return env


def git_argv(*args: str) -> list[str]:
    """Build a Git argv with non-executable local facilities disabled."""

    return ["git", *GIT_SAFE_OPTIONS, *args]


def _validate_git_tree(git_dir: Path) -> None:
    """Reject links and special files anywhere in image-provided ``.git``."""

    try:
        root_stat = git_dir.lstat()
    except FileNotFoundError as exc:
        raise GitMetadataSafetyError(
            f"copied workspace has no .git directory: {git_dir}"
        ) from exc
    if not stat.S_ISDIR(root_stat.st_mode):
        raise GitMetadataSafetyError(
            "copied workspace .git must be a real standalone directory"
        )

    stack = [git_dir]
    while stack:
        directory = stack.pop()
        try:
            with os.scandir(directory) as entries:
                for entry in entries:
                    entry_stat = entry.stat(follow_symlinks=False)
                    mode = entry_stat.st_mode
                    if stat.S_ISLNK(mode):
                        raise GitMetadataSafetyError(
                            "image-derived .git contains a symlink: "
                            f"{Path(entry.path).relative_to(git_dir)}"
                        )
                    if stat.S_ISDIR(mode):
                        stack.append(Path(entry.path))
                    elif not stat.S_ISREG(mode):
                        raise GitMetadataSafetyError(
                            "image-derived .git contains a special file: "
                            f"{Path(entry.path).relative_to(git_dir)}"
                        )
        except GitMetadataSafetyError:
            raise
        except OSError as exc:
            raise GitMetadataSafetyError(
                f"cannot validate image-derived Git metadata: {exc}"
            ) from exc


def _reject_external_git_directories(git_dir: Path) -> None:
    """Reject Git controls that redirect metadata/object resolution."""

    forbidden = (
        git_dir / "commondir",
        git_dir / "gitdir",
        git_dir / "objects" / "info" / "alternates",
        git_dir / "objects" / "info" / "http-alternates",
    )
    for path in forbidden:
        if os.path.lexists(path):
            raise GitMetadataSafetyError(
                "image-derived checkout redirects Git storage through "
                f"{path.relative_to(git_dir)}"
            )


def _replace_local_config(git_dir: Path) -> None:
    """Atomically replace, rather than parse, untrusted local Git config."""

    config = git_dir / "config"
    if os.path.lexists(config):
        mode = config.lstat().st_mode
        if not stat.S_ISREG(mode):
            raise GitMetadataSafetyError(
                "image-derived .git/config must be a regular file"
            )

    fd, temporary_name = tempfile.mkstemp(
        prefix=".crucible-safe-config-",
        dir=git_dir,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb", closefd=True) as stream:
            stream.write(_SAFE_GIT_CONFIG)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(temporary, 0o600)
        os.replace(temporary, config)
        try:
            directory_fd = os.open(git_dir, os.O_RDONLY | os.O_DIRECTORY)
        except OSError:
            return
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        temporary.unlink(missing_ok=True)


def sanitize_copied_git_metadata(workspace: Path) -> Path:
    """Validate and neutralize copied Git metadata without invoking Git.

    This function must be the first operation after ``docker cp``.  It uses
    only no-follow filesystem operations, rejects external Git stores, and
    replaces local config before any host Git executable can read it.
    """

    workspace = Path(workspace)
    try:
        workspace_stat = workspace.lstat()
    except FileNotFoundError as exc:
        raise GitMetadataSafetyError(
            f"copied workspace does not exist: {workspace}"
        ) from exc
    if not stat.S_ISDIR(workspace_stat.st_mode):
        raise GitMetadataSafetyError(
            "copied workspace must be a real directory, not a link"
        )

    git_dir = workspace / ".git"
    _validate_git_tree(git_dir)
    _reject_external_git_directories(git_dir)
    _replace_local_config(git_dir)
    return git_dir


__all__ = [
    "CONTAINER_GIT_CONFIG",
    "CONTAINER_USER_NAME",
    "ContainerGitEnvironmentError",
    "GIT_SAFE_OPTIONS",
    "GitMetadataSafetyError",
    "container_git_config",
    "git_argv",
    "hermetic_container_git_environment",
    "hermetic_container_git_exec_prefix",
    "hermetic_container_git_shell_function",
    "inspect_docker_container_environment",
    "runtime_user_environment",
    "runtime_user_path",
    "sanitize_copied_git_metadata",
    "sanitized_git_env",
]
