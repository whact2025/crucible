# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Non-root Rust toolchain paths for isolated DeepSWE containers.

DeepSWE's Rust images install rustup under ``/root`` while Crucible runs
benchmark commands as the host uid.  The container bootstrap copies only the
Rust toolchain and Cargo state into its private ``/tmp`` tmpfs.  Executable
toolchain bytes remain root-owned; mutable Cargo registry/cache state belongs
to the runtime uid.  These fixed paths are shared by container setup and every
runner environment so visible and hidden verification cannot drift.

The Go module cache that DeepSWE's Go images download as root below
``/root/go`` is staged the same way, and its paths live here for the same
reason.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable

# Where the task checkout is bind-mounted in a container.  DeepSWE images
# carry it at /app; another benchmark can reuse the same container, Git and
# toolchain code with its own path, passed as ``workspace_destination``.
DEFAULT_WORKSPACE_DESTINATION = "/app"
RUST_IMMUTABLE_ROOT = "/tmp/crucible-rust-immutable"
RUST_CARGO_BIN = f"{RUST_IMMUTABLE_ROOT}/cargo-bin"
RUSTUP_HOME = f"{RUST_IMMUTABLE_ROOT}/rustup"
RUST_CARGO_HOME = "/tmp/crucible-cargo-home"
# Keep compilation output on the quota-governed workspace disk.  A Rust image
# can carry nearly 2 GiB of toolchain/cache state and /tmp is deliberately
# capped, so placing target/ there can exhaust the isolation tmpfs.
RUST_CARGO_TARGET_DIR = "/app/target"
# The baseline and authoring containers build into an empty host directory
# outside the journaled checkout, bound here: a rebuild replaces directories
# below target/ that the mutation journal binds by identity.
RUST_BUILD_TARGET_DIR = "/cargo-target"
GO_IMMUTABLE_ROOT = "/tmp/crucible-go-immutable"
GO_BIN = f"{GO_IMMUTABLE_ROOT}/bin"
GO_MODCACHE = "/tmp/crucible-go-mod"

_SYSTEM_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

_WORKSPACE_SEGMENT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
_MAX_WORKSPACE_DESTINATION_LENGTH = 255
# A checkout bound at, inside or around one of these would shadow the
# image's system files, a fixed container mount, or the private tmpfs that
# carries the staged toolchains.
_RESERVED_CONTAINER_ROOTS = (
    "/bin",
    "/boot",
    "/dev",
    "/etc",
    "/lib",
    "/lib32",
    "/lib64",
    "/libx32",
    "/logs",
    "/opt",
    "/proc",
    "/root",
    "/run",
    "/sbin",
    "/solution",
    "/sys",
    "/tests",
    "/tmp",
    "/usr",
    "/var",
    RUST_BUILD_TARGET_DIR,
)


def validate_workspace_destination(
    value: object,
    *,
    other_mounts: Iterable[str | None] = (),
) -> str:
    """Return ``value`` when it is a safe container path for the checkout.

    The path must be absolute, already normalised POSIX, made of plain
    segments (letters, digits, ``.``, ``_`` and ``-``, not starting with a
    dot or dash), and must neither be ``/`` nor equal, lie inside or contain
    a system directory, a fixed container mount, or any of ``other_mounts``.
    The value is interpolated into shell text and Docker arguments, so
    anything else is refused rather than quoted.
    """

    if (
        not isinstance(value, str)
        or not value.startswith("/")
        or len(value) > _MAX_WORKSPACE_DESTINATION_LENGTH
        or posixpath.normpath(value) != value
        or value == "/"
        or not all(
            _WORKSPACE_SEGMENT_RE.fullmatch(segment)
            for segment in value[1:].split("/")
        )
    ):
        raise ValueError(
            "workspace destination must be an absolute, normalised path of "
            f"plain segments: {value!r}"
        )
    for root in (*_RESERVED_CONTAINER_ROOTS, *other_mounts):
        if root is None:
            continue
        if (
            value == root
            or value.startswith(root.rstrip("/") + "/")
            or root.startswith(value + "/")
        ):
            raise ValueError(
                f"workspace destination {value!r} overlaps the reserved "
                f"container path {root!r}"
            )
    return value


def cargo_target_dir(
    workspace_destination: str = DEFAULT_WORKSPACE_DESTINATION,
) -> str:
    """Return Cargo's in-checkout target directory for a workspace path.

    For the default workspace this is ``RUST_CARGO_TARGET_DIR``.
    """

    return f"{workspace_destination}/target"


def runtime_environment(
    *,
    toolchain: str | None = None,
    target_dir: str = RUST_CARGO_TARGET_DIR,
) -> dict[str, str]:
    """Return the exact staged Rust environment used by all runner lanes.

    ``toolchain`` is the image's default toolchain, read at setup from
    outside the checkout; as ``RUSTUP_TOOLCHAIN`` it outranks any
    rust-toolchain file in ``/app``.
    """

    # Cargo >= 1.88 deletes downloads last used more than three months ago;
    # the staged Cargo home keeps the image's last-use dates, so the first
    # cargo command would delete most of them and later ones would try to
    # download offline.  husky-rs's build script (a dev-dependency of some
    # tasks) writes Git config, which is read-only in the authoring
    # container; NO_HUSKY_HOOKS is its own switch and nothing else reads it.
    # The containers have no network: offline, a missing crate fails fast.
    environment = {
        "CARGO_HOME": RUST_CARGO_HOME,
        "RUSTUP_HOME": RUSTUP_HOME,
        "CARGO_TARGET_DIR": target_dir,
        "CARGO_CACHE_AUTO_CLEAN_FREQUENCY": "never",
        "CARGO_NET_OFFLINE": "true",
        "NO_HUSKY_HOOKS": "1",
        "PATH": f"{RUST_CARGO_BIN}:{_SYSTEM_PATH}",
    }
    if toolchain is not None:
        environment["RUSTUP_TOOLCHAIN"] = toolchain
    return environment


def environment_args(
    *,
    toolchain: str | None = None,
    target_dir: str = RUST_CARGO_TARGET_DIR,
) -> tuple[str, ...]:
    """Render deterministic ``docker run/exec --env`` arguments."""

    return tuple(
        argument
        for key, value in runtime_environment(
            toolchain=toolchain, target_dir=target_dir,
        ).items()
        for argument in ("--env", f"{key}={value}")
    )


def go_runtime_environment() -> dict[str, str]:
    """Return the exact staged Go environment used by all runner lanes."""

    # x/telemetry's internal "started by a child" value: a go command run
    # with it starts no detached upload child, whatever HOME it runs under
    # (that child would outlive its exec as a zombie under the container's
    # sleep).  ``go telemetry off`` stays the documented setting for HOME.
    return {
        "GO_TELEMETRY_CHILD": "2",
        "GOMODCACHE": GO_MODCACHE,
        "PATH": f"{GO_BIN}:{_SYSTEM_PATH}",
    }


def go_environment_args() -> tuple[str, ...]:
    """Render deterministic ``docker run/exec --env`` arguments for Go."""

    return tuple(
        argument
        for key, value in go_runtime_environment().items()
        for argument in ("--env", f"{key}={value}")
    )


__all__ = [
    "DEFAULT_WORKSPACE_DESTINATION",
    "GO_BIN",
    "GO_IMMUTABLE_ROOT",
    "GO_MODCACHE",
    "RUST_BUILD_TARGET_DIR",
    "RUST_CARGO_BIN",
    "RUST_CARGO_HOME",
    "RUST_CARGO_TARGET_DIR",
    "RUST_IMMUTABLE_ROOT",
    "RUSTUP_HOME",
    "cargo_target_dir",
    "environment_args",
    "go_environment_args",
    "go_runtime_environment",
    "runtime_environment",
    "validate_workspace_destination",
]
