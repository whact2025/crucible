# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Docker steps for ProgramBench tasks that are not workflow orchestration.

Three kinds of container serve one task, and the reference program and
model-written code are never in the same one:

- The derived reference image. ``derive_reference_image`` runs a constant,
  harness-owned recipe as root on the pinned task image, before any model
  code exists: it moves the reference program out of ``/workspace`` to
  ``REF_TARGET_PATH``, copies the documentation tree without ``.git`` to
  ``REF_PRISTINE_PATH`` and installs the probe driver at ``REF_DRIVER_PATH``,
  all root-owned and not writable by anyone else. The result is committed
  as a local image and checked in a second throwaway container (owners,
  modes, the measured hashes, and that neither ``/workspace/executable`` nor
  the driver's staging file is left). A local image has no registry digest,
  so its pin is the typed ``DerivedReferenceImage``, whose ``resolver``
  re-reads the image id and labels at every use.
- The reference-probe container (``start_reference_probe_container``),
  started through the ordinary task container setup from the derived image
  with the topology ``PROGRAMBENCH_REF_PROFILE`` admits. Only the driver runs
  there.
- The gate container (``start_gate_container``), the authoring topology
  ``PROGRAMBENCH_EXEC_PROFILE`` admits, from the task image itself; the bind
  at ``/workspace`` hides the image's reference program.

Files the driver needs inside a container are staged by root into a fresh
directory ``/tmp/pb-<32 random hex>`` made under ``set -eu`` with a plain
``mkdir`` (so a directory that already exists, perhaps made by the
candidate, stops the staging), then made read-only and checked with
``stat``; any other owner or mode is ``ProbeBatchUnavailable``.
``run_probe_batch`` runs the driver through the contained exec and reads
its one result document from standard output; a non-zero exit, a timeout or
anything that is not exactly one driver document for the staged specs is
``ProbeBatchUnavailable`` and never evidence.

Every function takes the Docker runner as a parameter. A runner is called
with the Docker command-line arguments WITHOUT the leading ``docker`` and a
keyword ``timeout``, and returns a ``subprocess.CompletedProcess`` whose
output is bytes (text is accepted too); ``default_run_docker`` and
``default_run_docker_input`` run the real client. No command string here
comes from task metadata or from a model: scripts are constants and every
variable part is passed as a separate, validated argument.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import math
import os
import re
import secrets
import shlex
import shutil
import socket
import stat
import subprocess
import tarfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from crucible.common.benchmark_runtime import (
    _pid_is_owner,
    canonical_fingerprint,
    label_args,
    managed_container_labels,
    managed_container_name,
)
from crucible.common.runners.container_exec import (
    PROGRAMBENCH_EXEC_PROFILE,
    PROGRAMBENCH_REF_PROFILE,
    ContainerExecProfile,
    ExecContainmentError,
    run_contained_docker_exec,
)
from crucible.products.deepswe import instance_container
from crucible.products.programbench import probe_driver
from crucible.products.programbench.tree import (
    TREE_WALK_REFUSALS,
    copy_tree_nofollow,
    make_owner_writable,
    tree_digest_nofollow,
)

# ---------- paths and labels ----------

REF_DRIVER_PATH = "/opt/pb-driver/probe_driver.py"
REF_TARGET_PATH = "/opt/pb-ref/executable"
REF_PRISTINE_PATH = "/opt/pb-pristine"
DRIVER_STAGING_PATH = "/pb-driver.staged"
WORKSPACE_DESTINATION = "/workspace"
STAGING_PREFIX = "/tmp/pb-"
PROBE_SCRATCH_PATH = "/tmp/pb-scratch"
SPECS_NAME = "specs.json"

PROGRAMBENCH_LABEL = "io.crucible.programbench"
RECIPE_LABEL = "io.crucible.programbench.recipe"
SOURCE_LABEL = "io.crucible.programbench.source"
SCOPE_LABEL = "io.crucible.scope"
TASK_LABEL = "io.crucible.task"
_OWNER_LABELS = (
    "io.crucible.owner-host",
    "io.crucible.owner-pid",
    "io.crucible.owner-start",
)

PHASE_DERIVE = "reference-derive"
PHASE_VERIFY = "reference-verify"
PHASE_EXPORT = "reference-export"
PHASE_REFERENCE_PROBE = "reference-probe"
PHASE_AUTHORING = "authoring"
CONTAINER_LANGUAGE = "programbench"
CONTAINER_NAME_PREFIX = "crucible-programbench"
THROWAWAY_MEMORY = "2g"

DERIVE_STEP_TIMEOUT = 600.0
"""Seconds for each Docker step of the derivation and its verification."""
DOCKER_STEP_TIMEOUT = 60.0
"""Seconds for a short Docker step (inspect, create, cp, rm, staging)."""
MAX_STAGED_FILE_BYTES = probe_driver.MAX_BATCH_DOCUMENT_BYTES
MAX_STAGED_TREE_BYTES = probe_driver.MAX_PRISTINE_BYTES
MAX_STAGED_TREE_ENTRIES = probe_driver.MAX_PRISTINE_ENTRIES
MAX_DRIVER_BYTES = 4 * 1024 * 1024

# The recipe of the derived image. It runs as root in a throwaway container
# from the pinned task image, with no network and before any model code
# exists. The reference program leaves /workspace (the reference-probe
# container binds a host directory there, and the gate never sees this
# image); the documentation tree is copied without .git to a world-readable,
# root-owned directory; the driver, copied to DRIVER_STAGING_PATH before the
# container starts, is installed root-owned and read-only.
RECIPE = (
    "set -eu; "
    "install -d -o 0 -g 0 -m 0711 /opt/pb-ref; "
    "mv /workspace/executable /opt/pb-ref/executable; "
    "install -d -o 0 -g 0 -m 0755 /opt/pb-pristine; "
    "cp -a /workspace/. /opt/pb-pristine/; "
    "rm -rf /opt/pb-pristine/.git; "
    "chown -R 0:0 /opt/pb-pristine; "
    "chmod -R a+rX,go-w /opt/pb-pristine; "
    "install -d -o 0 -g 0 -m 0755 /opt/pb-driver; "
    "install -o 0 -g 0 -m 0444 /pb-driver.staged /opt/pb-driver/probe_driver.py; "
    "rm -f /pb-driver.staged; "
    "chmod 0555 /opt/pb-driver"
)

# The check of a derived image, run as root in a second throwaway. Each line
# of its output is compared with what the recipe must have produced.
VERIFY_SCRIPT = "\n".join((
    "set -eu",
    'stat -c "%u %g %a" /opt/pb-ref /opt/pb-ref/executable /opt/pb-driver '
    "/opt/pb-driver/probe_driver.py /opt/pb-pristine",
    "sha256sum /opt/pb-ref/executable /opt/pb-driver/probe_driver.py",
    "for p in /workspace/executable /pb-driver.staged "
    "/opt/pb-pristine/executable; do "
    'if [ -e "$p" ] || [ -L "$p" ]; then echo "present $p"; '
    'else echo "absent $p"; fi; done',
))

_VERIFY_STATS = (
    ("/opt/pb-ref", "711"),
    (REF_TARGET_PATH, "111"),
    ("/opt/pb-driver", "555"),
    (REF_DRIVER_PATH, "444"),
    (REF_PRISTINE_PATH, "755"),
)
_VERIFY_ABSENT = (
    "/workspace/executable",
    DRIVER_STAGING_PATH,
    REF_PRISTINE_PATH + "/executable",
)

# Staging scripts, run as root with ``docker exec -i -u 0``. ``$1`` is the
# fresh directory and ``$2`` the file name; both are generated or validated
# here. ``mkdir`` without ``-p`` under ``set -eu`` fails when the name
# exists, so a directory made by anyone else is never used.
STAGE_FILE_SCRIPT = (
    "set -eu; umask 022; "
    'mkdir "$1"; '
    'cat > "$1/$2.part"; '
    'chmod 0444 "$1/$2.part"; '
    'mv "$1/$2.part" "$1/$2"; '
    'chmod 0555 "$1"; '
    'stat -c "%u %g %a" "$1"; '
    'stat -c "%u %g %a %s" "$1/$2"'
)
STAGE_TREE_SCRIPT = (
    "set -eu; umask 022; "
    'mkdir "$1"; '
    'tar -x --no-same-owner -f - -C "$1"; '
    'chmod -R a+rX,go-w "$1"; '
    'chmod 0555 "$1"; '
    'stat -c "%u %g %a" "$1"'
)

_IMAGE_ID_RE = re.compile(r"sha256:[0-9a-f]{64}")
_HEX64_RE = re.compile(r"[0-9a-f]{64}")
_SOURCE_REFERENCE_RE = re.compile(r"[^@\s]+@sha256:[0-9a-f]{64}")
_CONTAINER_REF_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_LISTED_CONTAINER_RE = re.compile(r"[0-9a-f]{12,64}")
_STAGED_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")
_STAGED_DIR_RE = re.compile(r"/tmp/pb-[0-9a-f]{32}")
_CONTAINER_PATH_RE = re.compile(r"(?:/[A-Za-z0-9_.-]+)+")
_LABEL_VALUE_RE = re.compile(r"[A-Za-z0-9@:._/+-]+")


# ---------- runners ----------


class RunDocker(Protocol):
    """Run the Docker client with ``argv`` (without ``docker``)."""

    def __call__(
        self, argv: list[str], *, timeout: float | None = None,
    ) -> subprocess.CompletedProcess[Any]: ...


class RunDockerInput(Protocol):
    """Run the Docker client with ``argv`` and ``data`` on its stdin."""

    def __call__(
        self, argv: list[str], data: bytes, *, timeout: float | None = None,
    ) -> subprocess.CompletedProcess[Any]: ...


def default_run_docker(
    argv: list[str], *, timeout: float | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run ``docker <argv>`` with no input; output is captured as bytes.

    A timeout raises ``subprocess.TimeoutExpired`` and a missing client
    ``OSError``; the callers here turn both into their own refusal.

    The client runs in a session of its own. A terminal's Ctrl-C or hangup
    reaches the whole foreground process group; a task's clean-up defers
    one such signal for this process, and a client in the same group would
    still die in the middle of its kill or removal. On an interrupt of this
    process, ``subprocess.run`` kills the client itself."""

    return subprocess.run(
        ["docker", *argv],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        timeout=timeout,
        check=False,
        start_new_session=True,
    )


def default_run_docker_input(
    argv: list[str], data: bytes, *, timeout: float | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run ``docker <argv>`` with ``data`` on standard input, in a session
    of its own (see ``default_run_docker``)."""

    return subprocess.run(
        ["docker", *argv],
        input=data,
        capture_output=True,
        timeout=timeout,
        check=False,
        start_new_session=True,
    )


# ---------- errors ----------


class ProgramBenchContainerError(RuntimeError):
    """A Docker step of a ProgramBench task failed or answered unexpectedly."""


class ReferenceImageError(ProgramBenchContainerError):
    """The derived reference image could not be made, checked or used."""


class ProbeBatchUnavailable(RuntimeError):
    """A probe batch produced no evidence: a staging check failed, the driver
    exited non-zero or timed out, or its output was not one result document
    for the staged specs."""


# ---------- small helpers ----------


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, str):
        return value
    raise ProgramBenchContainerError("a Docker runner returned output of an unexpected type")


def _tail(result: subprocess.CompletedProcess[Any]) -> str:
    return _text(result.stderr)[-500:].strip()


def _call(
    run_docker: RunDocker,
    argv: list[str],
    *,
    timeout: float,
    step: str,
    error: type[Exception],
) -> subprocess.CompletedProcess[Any]:
    """Run one Docker step; a timeout, an OS error or a non-zero exit raises
    ``error``."""

    try:
        result = run_docker(argv, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise error(f"docker step {step} timed out") from exc
    except OSError as exc:
        raise error(f"docker step {step} could not run: {exc}") from exc
    if result.returncode != 0:
        raise error(
            f"docker step {step} exited with {result.returncode}: {_tail(result)}"
        )
    return result


def _call_input(
    run_docker_input: RunDockerInput,
    argv: list[str],
    data: bytes,
    *,
    timeout: float,
    step: str,
    error: type[Exception],
) -> subprocess.CompletedProcess[Any]:
    try:
        result = run_docker_input(argv, data, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        raise error(f"docker step {step} timed out") from exc
    except OSError as exc:
        raise error(f"docker step {step} could not run: {exc}") from exc
    if result.returncode != 0:
        raise error(
            f"docker step {step} exited with {result.returncode}: {_tail(result)}"
        )
    return result


def _require_container(container_id: object) -> str:
    if not isinstance(container_id, str) or not _CONTAINER_REF_RE.fullmatch(container_id):
        raise ValueError("container id must be a plain Docker reference")
    return container_id


def _require_container_path(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or not _CONTAINER_PATH_RE.fullmatch(value)
        or any(part in (".", "..") for part in value.split("/"))
    ):
        raise ValueError(f"{label} must be a plain absolute container path")
    return value


def _hash_label(value: str) -> str:
    return canonical_fingerprint(value).split(":", 1)[1]


def task_labels(*, scope: str, task_key: str, phase: str) -> dict[str, str]:
    """Labels of every container this module starts for one task: the
    managed-container labels plus ``io.crucible.programbench=1``, by which
    ``kill_task_containers`` finds them."""

    labels = dict(managed_container_labels(scope=scope, task_id=task_key, phase=phase))
    labels[PROGRAMBENCH_LABEL] = "1"
    return labels


def throwaway_name(*, scope: str, task_key: str, phase: str) -> str:
    """The managed container name of ``phase`` with a random suffix. A
    throwaway container carries it so that, when the Docker client times out
    and leaves it behind, it can be removed by a name no other call shares."""

    managed = managed_container_name(
        prefix=CONTAINER_NAME_PREFIX, scope=scope, task_id=task_key, phase=phase,
    )
    return f"{managed}-{secrets.token_hex(6)}"


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def recipe_sha256(*, source_reference: str, driver_sha256: str) -> str:
    """sha256 of the canonical recipe: the script text, the driver's hash and
    the source image reference."""

    payload = json.dumps(
        {
            "driver_sha256": driver_sha256,
            "script": RECIPE,
            "source_reference": source_reference,
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("ascii")
    return _sha256(payload)


# ---------- the task adapter ----------


@dataclass(frozen=True)
class ProgramBenchContainerTask:
    """What the task container setup reads from a task.

    ``task_id`` is the key the container labels carry (the task key, never a
    dataset string), so ``kill_task_containers`` must be given the same
    value. ``language`` stays neutral: no language-specific toolchain
    staging runs in these containers."""

    task_id: str
    docker_image: str
    cpus: int
    memory_mb: int
    storage_mb: int
    language: str = CONTAINER_LANGUAGE


# ---------- the derived reference image ----------


@dataclass(frozen=True)
class DerivedReferenceImage:
    """The pin of a locally committed reference image.

    ``source_reference`` is the task image (``repo@sha256:...``),
    ``image_id`` the local id (``sha256:<64 hex>``), ``recipe_sha256`` the
    hash of the recipe that made it, ``reference_sha256`` and
    ``driver_sha256`` the hashes measured inside the image, and
    ``pristine_digest`` the no-follow digest of the exported documentation
    tree (empty until ``export_pristine_tree`` has run; a caller records it
    with ``dataclasses.replace``). ``run_docker`` is the runner ``resolver``
    uses; it takes no part in equality."""

    source_reference: str
    image_id: str
    recipe_sha256: str
    reference_sha256: str
    driver_sha256: str
    pristine_digest: str = ""
    run_docker: RunDocker = field(
        default=default_run_docker, compare=False, repr=False,
    )

    def resolver(self, image: str) -> str:
        """Return ``image_id`` when ``image`` is that id and the local image
        still has that id and this pin's labels; raise otherwise."""

        if image != self.image_id or not _IMAGE_ID_RE.fullmatch(self.image_id):
            raise ReferenceImageError(
                f"image {image!r} is not the derived reference image"
            )
        result = _call(
            self.run_docker,
            [
                "image", "inspect", "--format",
                "{{json .Id}}\n{{json .Config.Labels}}", self.image_id,
            ],
            timeout=DOCKER_STEP_TIMEOUT,
            step="image inspect",
            error=ReferenceImageError,
        )
        image_id, labels = _parse_image_identity(_text(result.stdout))
        if image_id != self.image_id:
            raise ReferenceImageError("the derived reference image changed its id")
        expected = {
            PROGRAMBENCH_LABEL: "1",
            RECIPE_LABEL: self.recipe_sha256,
            SOURCE_LABEL: self.source_reference,
        }
        for key, value in expected.items():
            if labels.get(key) != value:
                raise ReferenceImageError(
                    f"the derived reference image label {key} changed"
                )
        return self.image_id


def _parse_image_identity(text: str) -> tuple[str, dict[str, str]]:
    first, separator, second = text.strip().partition("\n")
    if not separator:
        raise ReferenceImageError("image inspect returned an unexpected shape")
    try:
        image_id = json.loads(first)
        labels = json.loads(second)
    except json.JSONDecodeError as exc:
        raise ReferenceImageError("image inspect returned invalid JSON") from exc
    if not isinstance(image_id, str) or not isinstance(labels, dict):
        raise ReferenceImageError("image inspect returned an unexpected shape")
    return image_id, {str(key): str(value) for key, value in labels.items()}


def _driver_archive(driver_bytes: bytes) -> bytes:
    """A tar stream holding only the staging file, root-owned, mode 0400."""

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        info = tarfile.TarInfo(DRIVER_STAGING_PATH.lstrip("/"))
        info.size = len(driver_bytes)
        info.mode = 0o400
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.mtime = 0
        archive.addfile(info, io.BytesIO(driver_bytes))
    return buffer.getvalue()


def _image_label_changes(
    labels: Mapping[str, str], *, recipe: str, source_reference: str,
) -> list[str]:
    image_labels = {
        PROGRAMBENCH_LABEL: "1",
        SCOPE_LABEL: labels[SCOPE_LABEL],
        TASK_LABEL: labels[TASK_LABEL],
        RECIPE_LABEL: recipe,
        SOURCE_LABEL: source_reference,
    }
    for key in _OWNER_LABELS:
        image_labels[key] = labels[key]
    changes: list[str] = []
    for key, value in sorted(image_labels.items()):
        if not _LABEL_VALUE_RE.fullmatch(value):
            raise ReferenceImageError(f"label {key} has a value that cannot be committed")
        changes.extend(["--change", f"LABEL {key}={value}"])
    return changes


def _check_verify_output(text: str, *, driver_sha256: str) -> str:
    """Compare the verification output with the recipe's result; return the
    measured reference hash."""

    lines = text.splitlines()
    expected_count = len(_VERIFY_STATS) + 2 + len(_VERIFY_ABSENT)
    if len(lines) != expected_count:
        raise ReferenceImageError(
            f"derived image verification printed {len(lines)} lines, "
            f"expected {expected_count}"
        )
    for line, (path, mode) in zip(lines, _VERIFY_STATS, strict=False):
        parts = line.split(" ")
        if len(parts) != 3:
            raise ReferenceImageError(f"unreadable stat line for {path}")
        if parts[:2] != ["0", "0"]:
            raise ReferenceImageError(f"{path} has owner {parts[0]}:{parts[1]}, expected 0:0")
        if parts[2] != mode:
            raise ReferenceImageError(f"{path} has mode {parts[2]}, expected {mode}")
    hashes: dict[str, str] = {}
    offset = len(_VERIFY_STATS)
    for line, path in zip(lines[offset:offset + 2], (REF_TARGET_PATH, REF_DRIVER_PATH), strict=True):
        digest, separator, named = line.partition("  ")
        if not separator or named != path or not _HEX64_RE.fullmatch(digest):
            raise ReferenceImageError(f"unreadable hash line for {path}")
        hashes[path] = digest
    if hashes[REF_DRIVER_PATH] != driver_sha256:
        raise ReferenceImageError("the installed driver's hash differs from the staged bytes")
    for line, path in zip(lines[offset + 2:], _VERIFY_ABSENT, strict=True):
        if line == f"present {path}":
            raise ReferenceImageError(f"{path} is left in the derived image")
        if line != f"absent {path}":
            raise ReferenceImageError(f"unreadable presence line for {path}")
    return hashes[REF_TARGET_PATH]


def derive_reference_image(
    *,
    source_reference: str,
    task_key: str,
    scope: str,
    driver_bytes: bytes,
    run_docker: RunDocker,
    run_docker_input: RunDockerInput,
) -> DerivedReferenceImage:
    """Make, commit and verify the derived reference image (module docstring).

    Any failed step, any output other than the recipe's result, and any
    hash other than the staged driver's raises ``ReferenceImageError``; the
    throwaway container is always removed, and a committed image that fails
    verification is removed too."""

    if not isinstance(source_reference, str) or not _SOURCE_REFERENCE_RE.fullmatch(source_reference):
        raise ValueError("source_reference must be repo@sha256:<64 hex>")
    if type(driver_bytes) is not bytes or not driver_bytes or len(driver_bytes) > MAX_DRIVER_BYTES:
        raise ValueError("driver_bytes must be the non-empty driver file")
    driver_sha256 = _sha256(driver_bytes)
    recipe = recipe_sha256(source_reference=source_reference, driver_sha256=driver_sha256)
    labels = task_labels(scope=scope, task_key=task_key, phase=PHASE_DERIVE)
    changes = _image_label_changes(labels, recipe=recipe, source_reference=source_reference)

    create_name = throwaway_name(scope=scope, task_key=task_key, phase=PHASE_DERIVE)
    # Until docker create reports an id, the container is known by its unique
    # name, so a create whose client timed out is still removed.
    container_id: str | None = create_name
    image_id: str | None = None
    try:
        created = _call(
            run_docker,
            [
                "create", "--name", create_name, *label_args(labels),
                "--network=none", "--user", "0:0",
                "--cpus", "2", "--memory", THROWAWAY_MEMORY,
                "--memory-swap", THROWAWAY_MEMORY, "--pids-limit", "256",
                "--entrypoint", "/bin/sh", source_reference, "-c", RECIPE,
            ],
            timeout=DERIVE_STEP_TIMEOUT,
            step="create",
            error=ReferenceImageError,
        )
        reported = _text(created.stdout).strip()
        if not _CONTAINER_REF_RE.fullmatch(reported):
            raise ReferenceImageError("docker create returned no container id")
        container_id = reported
        _call_input(
            run_docker_input,
            ["cp", "-", f"{container_id}:/"],
            _driver_archive(driver_bytes),
            timeout=DERIVE_STEP_TIMEOUT,
            step="cp",
            error=ReferenceImageError,
        )
        _call(
            run_docker, ["start", "-a", container_id],
            timeout=DERIVE_STEP_TIMEOUT, step="start", error=ReferenceImageError,
        )
        committed = _call(
            run_docker, ["commit", *changes, container_id],
            timeout=DERIVE_STEP_TIMEOUT, step="commit", error=ReferenceImageError,
        )
        committed_id = _text(committed.stdout).strip()
        if not _IMAGE_ID_RE.fullmatch(committed_id):
            raise ReferenceImageError("docker commit returned no image id")
        image_id = committed_id
        verified_id: str = committed_id
        inspected = _call(
            run_docker, ["image", "inspect", "--format", "{{.Id}}", committed_id],
            timeout=DOCKER_STEP_TIMEOUT, step="image inspect", error=ReferenceImageError,
        )
        if _text(inspected.stdout).strip() != committed_id:
            raise ReferenceImageError("the committed image reports another id")
        _call(
            run_docker, ["rm", "-f", container_id],
            timeout=DOCKER_STEP_TIMEOUT, step="rm", error=ReferenceImageError,
        )
        container_id = None
    except BaseException:
        _cleanup_derivation(run_docker, container_id, image_id)
        raise

    verify_name = throwaway_name(scope=scope, task_key=task_key, phase=PHASE_VERIFY)
    try:
        verified = _call(
            run_docker,
            [
                "run", "--rm", "--name", verify_name,
                *label_args(task_labels(scope=scope, task_key=task_key, phase=PHASE_VERIFY)),
                "--network=none", "--user", "0:0",
                "--cpus", "2", "--memory", THROWAWAY_MEMORY,
                "--memory-swap", THROWAWAY_MEMORY, "--pids-limit", "256",
                "--entrypoint", "/bin/sh", verified_id, "-c", VERIFY_SCRIPT,
            ],
            timeout=DERIVE_STEP_TIMEOUT,
            step="verify",
            error=ReferenceImageError,
        )
        reference_sha256 = _check_verify_output(
            _text(verified.stdout), driver_sha256=driver_sha256,
        )
    except BaseException:
        # A verify run whose client timed out may still be running and hold
        # the image; it goes first, by its unique name, then the image.
        _cleanup_derivation(run_docker, verify_name, verified_id)
        raise
    return DerivedReferenceImage(
        source_reference=source_reference,
        image_id=verified_id,
        recipe_sha256=recipe,
        reference_sha256=reference_sha256,
        driver_sha256=driver_sha256,
        run_docker=run_docker,
    )


def _cleanup_derivation(
    run_docker: RunDocker, container_id: str | None, image_id: str | None,
) -> None:
    """Remove what a failed derivation left; the original error is the one
    raised, so a cleanup failure is not raised over it."""

    if container_id is not None:
        try:
            run_docker(["rm", "-f", container_id], timeout=DOCKER_STEP_TIMEOUT)
        except (OSError, subprocess.TimeoutExpired):
            pass
    if image_id is not None:
        try:
            run_docker(["image", "rm", image_id], timeout=DOCKER_STEP_TIMEOUT)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _make_read_only(root: Path) -> None:
    """Files 0444 (0555 when the owner may execute), directories 0555; links
    are left alone and never followed."""

    for directory, subdirectories, files in os.walk(root, topdown=False, followlinks=False):
        for name in files:
            path = os.path.join(directory, name)
            info = os.lstat(path)
            if stat.S_ISREG(info.st_mode):
                os.chmod(path, 0o555 if info.st_mode & stat.S_IXUSR else 0o444)
        for name in subdirectories:
            path = os.path.join(directory, name)
            if stat.S_ISDIR(os.lstat(path).st_mode):
                os.chmod(path, 0o555)
    os.chmod(root, 0o555)


def _remove_tree(path: Path) -> None:
    if os.path.lexists(path):
        make_owner_writable(path)
        shutil.rmtree(path)


def export_pristine_tree(
    derived: DerivedReferenceImage,
    destination: Path,
    *,
    scope: str,
    task_key: str,
    run_docker: RunDocker,
) -> str:
    """Copy the derived image's ``REF_PRISTINE_PATH`` to the new directory
    ``destination``; return its ``tree_digest_nofollow``.

    The copy comes out of a created, never started container and passes
    through ``copy_tree_nofollow``, which refuses special files, hard links
    and links that are absolute or leave the tree. A top-level
    ``executable`` is refused (the reference program must not reach the
    candidate's side), and so is any regular file, at any depth, whose
    content hash is the measured ``derived.reference_sha256`` (a copy of the
    program kept elsewhere in the documentation tree), and so is a digest
    other than a non-empty
    ``derived.pristine_digest``. The tree is made read-only (files 0444 or
    0555, directories 0555). On any refusal no destination is left."""

    destination = Path(destination)
    if os.path.lexists(destination):
        raise ValueError("the pristine destination must not exist")
    if not destination.parent.is_dir():
        raise ValueError("the pristine destination's parent must be a directory")
    if not isinstance(derived.reference_sha256, str) or not _HEX64_RE.fullmatch(derived.reference_sha256):
        raise ValueError("the derived image carries no measured reference hash")
    image = dataclasses.replace(derived, run_docker=run_docker).resolver(derived.image_id)
    staging = destination.parent / f".{destination.name}.export-{secrets.token_hex(8)}"
    name = throwaway_name(scope=scope, task_key=task_key, phase=PHASE_EXPORT)
    try:
        created = _call(
            run_docker,
            [
                "create", "--name", name,
                *label_args(task_labels(scope=scope, task_key=task_key, phase=PHASE_EXPORT)),
                "--network=none", "--entrypoint", "/bin/true", image,
            ],
            timeout=DOCKER_STEP_TIMEOUT, step="create", error=ReferenceImageError,
        )
        container_id = _text(created.stdout).strip()
        if not _CONTAINER_REF_RE.fullmatch(container_id):
            raise ReferenceImageError("docker create returned no container id")
    except BaseException:
        # The name is unique to this call: a create whose client timed out or
        # whose answer was unreadable is removed without touching anything
        # else.
        _cleanup_derivation(run_docker, name, None)
        raise
    try:
        try:
            _call(
                run_docker,
                ["cp", f"{container_id}:{REF_PRISTINE_PATH}/.", str(staging)],
                timeout=DERIVE_STEP_TIMEOUT, step="cp", error=ReferenceImageError,
            )
        finally:
            _call(
                run_docker, ["rm", "-f", container_id],
                timeout=DOCKER_STEP_TIMEOUT, step="rm", error=ReferenceImageError,
            )
        if not staging.is_dir() or staging.is_symlink():
            raise ReferenceImageError("the exported pristine tree is not a directory")
        if os.path.lexists(staging / probe_driver.TARGET_NAME):
            raise ReferenceImageError("the pristine tree holds a top-level executable")
        try:
            copy_tree_nofollow(
                staging, destination,
                exclude_top=frozenset(), max_bytes=MAX_STAGED_TREE_BYTES,
            )
        except TREE_WALK_REFUSALS as exc:
            raise ReferenceImageError(f"the pristine tree was refused: {exc}") from exc
    finally:
        _remove_tree(staging)
    try:
        if _holds_file_with_hash(destination, derived.reference_sha256):
            raise ReferenceImageError(
                "the pristine tree holds a copy of the reference program"
            )
        _make_read_only(destination)
        try:
            digest = tree_digest_nofollow(destination)
        except TREE_WALK_REFUSALS as exc:
            raise ReferenceImageError(f"the pristine tree digest was refused: {exc}") from exc
        if derived.pristine_digest and digest != derived.pristine_digest:
            raise ReferenceImageError("the pristine tree differs from the recorded digest")
    except BaseException:
        _remove_tree(destination)
        raise
    return digest


def _holds_file_with_hash(root: Path, sha256_hex: str) -> bool:
    """Whether a regular file below ``root`` has the content hash
    ``sha256_hex``; links are neither followed nor read."""

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    for directory, _subdirectories, files in os.walk(root, followlinks=False):
        for name in files:
            path = os.path.join(directory, name)
            if not stat.S_ISREG(os.lstat(path).st_mode):
                continue
            digest = hashlib.sha256()
            descriptor = os.open(path, flags)
            try:
                while chunk := os.read(descriptor, 1024 * 1024):
                    digest.update(chunk)
            finally:
                os.close(descriptor)
            if digest.hexdigest() == sha256_hex:
                return True
    return False


# ---------- containers ----------


def start_reference_probe_container(
    *,
    derived: DerivedReferenceImage,
    task: ProgramBenchContainerTask,
    host_workspace: Path,
    scope: str,
    register_container: Callable[[str], None] | None,
) -> str:
    """Start one reference-probe container from the derived image; return
    its id.

    The topology is exactly what ``PROGRAMBENCH_REF_PROFILE`` admits:
    ``host_workspace`` (which must hold a ``.git`` directory) at
    ``/workspace`` read-write, its ``.git`` read-only, no logs and no build
    output mount, phase ``reference-probe``. No pull happens; the derived
    pin is checked by its resolver. A caller starts a fresh one for every
    batch."""

    adapter = dataclasses.replace(task, docker_image=derived.image_id)
    return instance_container.setup_instance_container(
        adapter,  # type: ignore[arg-type]
        host_logs_dir=None,
        host_workspace=host_workspace,
        labels=task_labels(scope=scope, task_key=task.task_id, phase=PHASE_REFERENCE_PROBE),
        register_container=register_container,
        protect_git_metadata=True,
        workspace_destination=WORKSPACE_DESTINATION,
        image_resolver=derived.resolver,
    )


def start_gate_container(
    *,
    task: ProgramBenchContainerTask,
    host_workspace: Path,
    host_logs_dir: Path,
    scope: str,
    register_container: Callable[[str], None] | None,
) -> str:
    """Start the gate container from the task image; return its id.

    The authoring topology ``PROGRAMBENCH_EXEC_PROFILE`` admits:
    ``/workspace`` read-write with its ``.git`` read-only and ``/logs``,
    phase ``authoring``. The derived image is never used here, because it
    holds the reference program."""

    return instance_container.start_authoring_container(
        task,  # type: ignore[arg-type]
        host_workspace=host_workspace,
        host_logs_dir=host_logs_dir,
        labels=task_labels(scope=scope, task_key=task.task_id, phase=PHASE_AUTHORING),
        register_container=register_container,
        workspace_destination=WORKSPACE_DESTINATION,
    )


# ---------- root staging ----------


def _fresh_staging_dir() -> str:
    return STAGING_PREFIX + secrets.token_hex(16)


def stage_root_file(
    container_id: str, data: bytes, *, name: str, run_docker_input: RunDockerInput,
) -> str:
    """Write ``data`` as ``<fresh dir>/<name>`` inside the container as root;
    return the full path.

    The file is 0444 and its directory 0555, both owned by root, which the
    ``stat`` output must report exactly (and the file's size must be
    ``len(data)``); anything else, or a failed step, raises
    ``ProbeBatchUnavailable``."""

    _require_container(container_id)
    if not isinstance(name, str) or not _STAGED_NAME_RE.fullmatch(name):
        raise ValueError("a staged file name must be a plain file name")
    if type(data) is not bytes or len(data) > MAX_STAGED_FILE_BYTES:
        raise ValueError(f"staged data must be bytes of at most {MAX_STAGED_FILE_BYTES}")
    directory = _fresh_staging_dir()
    result = _call_input(
        run_docker_input,
        [
            "exec", "-i", "-u", "0", container_id,
            "/bin/sh", "-c", STAGE_FILE_SCRIPT, "sh", directory, name,
        ],
        data,
        timeout=DOCKER_STEP_TIMEOUT,
        step="stage file",
        error=ProbeBatchUnavailable,
    )
    expected = f"0 0 555\n0 0 444 {len(data)}\n"
    if _text(result.stdout) != expected:
        raise ProbeBatchUnavailable("the staged file does not have root ownership and a read-only mode")
    return f"{directory}/{name}"


def _tree_archive(source: Path) -> bytes:
    """A tar stream of ``source``'s contents: directories, regular files and
    links only, owned by root, without following any link."""

    if source.is_symlink() or not source.is_dir():
        raise ProbeBatchUnavailable("the tree to stage is not a directory")
    buffer = io.BytesIO()
    total = 0
    entries = 0
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for directory, dirs, files in os.walk(source, followlinks=False):
            dirs.sort()
            for name in sorted([*dirs, *files]):
                path = os.path.join(directory, name)
                relative = os.path.relpath(path, source).replace(os.sep, "/")
                info = os.lstat(path)
                entries += 1
                if entries > MAX_STAGED_TREE_ENTRIES:
                    raise ProbeBatchUnavailable("the tree to stage has too many entries")
                member = tarfile.TarInfo(relative)
                member.uid = member.gid = 0
                member.uname = member.gname = ""
                member.mtime = 0
                if stat.S_ISLNK(info.st_mode):
                    member.type = tarfile.SYMTYPE
                    member.linkname = os.readlink(path)
                    member.mode = 0o777
                    archive.addfile(member)
                elif stat.S_ISDIR(info.st_mode):
                    member.type = tarfile.DIRTYPE
                    member.mode = 0o755
                    archive.addfile(member)
                elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    total += info.st_size
                    if total > MAX_STAGED_TREE_BYTES:
                        raise ProbeBatchUnavailable("the tree to stage is too large")
                    with open(path, "rb") as handle:
                        content = handle.read(info.st_size + 1)
                    if len(content) != info.st_size:
                        raise ProbeBatchUnavailable("a file changed while the tree was staged")
                    member.size = len(content)
                    member.mode = 0o755 if info.st_mode & stat.S_IXUSR else 0o644
                    archive.addfile(member, io.BytesIO(content))
                else:
                    raise ProbeBatchUnavailable(
                        f"the tree to stage holds a special file or a hard link: {relative!r}"
                    )
    return buffer.getvalue()


def stage_root_tree(
    container_id: str, source: Path, *, run_docker_input: RunDockerInput,
) -> str:
    """Copy the host tree ``source`` into a fresh root-owned directory inside
    the container; return that directory.

    The tree travels as a tar stream on standard input; it is extracted by
    root without the archive's owners, made not writable by group and
    others, and the directory made 0555. The ``stat`` output must report
    exactly ``0 0 555``, else ``ProbeBatchUnavailable``."""

    _require_container(container_id)
    data = _tree_archive(Path(source))
    directory = _fresh_staging_dir()
    result = _call_input(
        run_docker_input,
        [
            "exec", "-i", "-u", "0", container_id,
            "/bin/sh", "-c", STAGE_TREE_SCRIPT, "sh", directory,
        ],
        data,
        timeout=DERIVE_STEP_TIMEOUT,
        step="stage tree",
        error=ProbeBatchUnavailable,
    )
    if _text(result.stdout) != "0 0 555\n":
        raise ProbeBatchUnavailable("the staged tree does not have root ownership and a read-only mode")
    return directory


# ---------- the probe batch ----------


def _assert_git_bind(
    container_id: str, profile: ContainerExecProfile, run_docker: RunDocker,
) -> None:
    """The driver's ``--workdir`` checks only the identity of ``.git``; the
    read-only bind of the workspace's ``.git`` is asserted here from the
    container's own mount list."""

    result = _call(
        run_docker,
        ["container", "inspect", "--format", "{{json .Mounts}}", container_id],
        timeout=DOCKER_STEP_TIMEOUT,
        step="container inspect",
        error=ProbeBatchUnavailable,
    )
    try:
        mounts = json.loads(_text(result.stdout))
    except json.JSONDecodeError as exc:
        raise ProbeBatchUnavailable("container inspect returned invalid JSON") from exc
    if not isinstance(mounts, list):
        raise ProbeBatchUnavailable("container inspect returned no mount list")

    def only(destination: str) -> dict[str, Any]:
        found = [
            mount for mount in mounts
            if isinstance(mount, dict) and mount.get("Destination") == destination
        ]
        if len(found) != 1:
            raise ProbeBatchUnavailable(f"the container has no single mount at {destination}")
        return found[0]

    workspace = only(profile.workspace_destination)
    git = only(profile.git_destination)
    if workspace.get("Type") != "bind" or workspace.get("RW") is not True:
        raise ProbeBatchUnavailable("the workspace is not a writable bind")
    source = workspace.get("Source")
    if (
        git.get("Type") != "bind"
        or git.get("RW") is not False
        or not isinstance(source, str)
        or git.get("Source") != source.rstrip("/") + "/.git"
    ):
        raise ProbeBatchUnavailable("the workspace's .git is not a read-only bind of its own .git")


def _check_document(raw: bytes, *, spec_hashes: list[str], repeats: int) -> None:
    def no_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in pairs:
            if key in out:
                raise ProbeBatchUnavailable("the driver output repeats a key")
            out[key] = value
        return out

    try:
        payload = json.loads(raw.decode("ascii"), object_pairs_hook=no_duplicates)
    except (UnicodeDecodeError, ValueError, RecursionError) as exc:
        raise ProbeBatchUnavailable("the driver output is not one JSON document") from exc
    if not isinstance(payload, dict):
        raise ProbeBatchUnavailable("the driver output is not a result document")
    try:
        canonical = probe_driver.serialise_result(payload)
    except (TypeError, ValueError) as exc:
        raise ProbeBatchUnavailable("the driver output is not a result document") from exc
    if canonical != raw:
        raise ProbeBatchUnavailable("the driver output is not exactly one result document")
    if payload.get("format") != probe_driver.RESULT_FORMAT:
        raise ProbeBatchUnavailable("the driver output has another format")
    if payload.get("repeats") != repeats or payload.get("link_target") is not True:
        raise ProbeBatchUnavailable("the driver output does not describe the requested run")
    results = payload.get("results")
    if not isinstance(results, list) or [
        item.get("spec_hash") if isinstance(item, dict) else None for item in results
    ] != spec_hashes:
        raise ProbeBatchUnavailable("the driver output does not answer the staged specs")


def probe_command(
    *, driver: str, target: str, pristine: str, workdir: str, specs: str, repeats: int,
) -> str:
    """The one command a probe batch runs; every path is quoted."""

    return (
        f"rm -rf {PROBE_SCRATCH_PATH} && mkdir -m 0700 {PROBE_SCRATCH_PATH} && "
        f"exec python3 -I -B {shlex.quote(driver)} run"
        f" --target {shlex.quote(target)}"
        f" --pristine {shlex.quote(pristine)}"
        f" --workdir {shlex.quote(workdir)}"
        f" --scratch-root {PROBE_SCRATCH_PATH}"
        f" --specs {shlex.quote(specs)}"
        f" --out - --repeats {repeats} --link-target"
    )


def run_probe_batch(
    container_id: str,
    spec_bytes: bytes,
    *,
    repeats: int,
    profile: ContainerExecProfile,
    driver: str,
    target: str,
    pristine: str,
    timeout: float,
    run_docker: RunDocker,
    run_docker_input: RunDockerInput,
) -> bytes:
    """Run one driver batch in a running ProgramBench container; return the
    result document's bytes.

    The specs are checked on the host and staged by root; the workspace's
    read-only ``.git`` bind is asserted from the container's mounts before
    ``--workdir`` is passed; the driver runs through the contained exec with
    ``profile``. Any failure of these steps, a non-zero driver exit, a
    timeout, or output that is not exactly one canonical driver document
    for these specs, ``repeats`` and ``--link-target`` raises
    ``ProbeBatchUnavailable``."""

    _require_container(container_id)
    if profile not in (PROGRAMBENCH_REF_PROFILE, PROGRAMBENCH_EXEC_PROFILE):
        raise ValueError("a probe batch runs only under a ProgramBench profile")
    if type(repeats) is not int or repeats not in (1, 2):
        raise ValueError("repeats must be 1 or 2")
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(float(timeout))
        or timeout <= 0
    ):
        raise ValueError("timeout must be a positive number of seconds")
    driver = _require_container_path(driver, "driver")
    target = _require_container_path(target, "target")
    pristine = _require_container_path(pristine, "pristine")
    if type(spec_bytes) is not bytes:
        raise ValueError("spec_bytes must be bytes")
    try:
        specs = probe_driver.load_wire_batch(spec_bytes)
    except probe_driver.DriverRefusal as exc:
        raise ProbeBatchUnavailable(f"the specs are not a valid batch: {exc}") from exc
    spec_hashes = [spec.spec_hash for spec in specs]

    _assert_git_bind(container_id, profile, run_docker)
    staged_specs = stage_root_file(
        container_id, spec_bytes, name=SPECS_NAME, run_docker_input=run_docker_input,
    )
    command = probe_command(
        driver=driver,
        target=target,
        pristine=pristine,
        workdir=profile.workspace_destination,
        specs=staged_specs,
        repeats=repeats,
    )
    try:
        returncode, stdout, _stderr = run_contained_docker_exec(
            container_id, command, timeout=float(timeout), profile=profile,
        )
    except (ExecContainmentError, OSError) as exc:
        raise ProbeBatchUnavailable(f"the driver could not be run: {exc}") from exc
    if returncode != 0:
        raise ProbeBatchUnavailable(f"the driver exited with {returncode}")
    if not isinstance(stdout, str):
        raise ProbeBatchUnavailable("the driver output is not text")
    try:
        raw = stdout.encode("ascii")
    except UnicodeEncodeError as exc:
        raise ProbeBatchUnavailable("the driver output is not ASCII") from exc
    _check_document(raw, spec_hashes=spec_hashes, repeats=repeats)
    return raw


# ---------- teardown ----------


def _running_task_containers(
    scope: str, task_key: str, run_docker: RunDocker, *, all_states: bool = False
) -> list[str]:
    result = _call(
        run_docker,
        [
            "ps", *(["-a"] if all_states else []), "-q", "--no-trunc",
            "--filter", f"label={SCOPE_LABEL}={_hash_label(scope)}",
            "--filter", f"label={TASK_LABEL}={_hash_label(task_key)}",
            "--filter", f"label={PROGRAMBENCH_LABEL}=1",
        ],
        timeout=DOCKER_STEP_TIMEOUT,
        step="ps",
        error=ProgramBenchContainerError,
    )
    listed = [line.strip() for line in _text(result.stdout).splitlines() if line.strip()]
    for container_id in listed:
        if not _LISTED_CONTAINER_RE.fullmatch(container_id):
            raise ProgramBenchContainerError("docker ps listed something that is not a container id")
    return listed


def kill_task_containers(scope: str, task_key: str, *, run_docker: RunDocker) -> tuple[str, ...]:
    """Kill every running container labelled with this scope, this task and
    ``io.crucible.programbench=1``, whoever started it; return their ids.

    A kill that fails is accepted only when the container is no longer
    running afterwards; otherwise ``ProgramBenchContainerError``."""

    listed = _running_task_containers(scope, task_key, run_docker)
    killed: list[str] = []
    failed: list[str] = []
    for container_id in listed:
        try:
            result = run_docker(["kill", container_id], timeout=DOCKER_STEP_TIMEOUT)
        except (OSError, subprocess.TimeoutExpired):
            failed.append(container_id)
            continue
        if result.returncode == 0:
            killed.append(container_id)
        else:
            failed.append(container_id)
    if failed:
        still = set(_running_task_containers(scope, task_key, run_docker))
        alive = [container_id for container_id in failed if container_id in still]
        if alive:
            raise ProgramBenchContainerError(
                f"{len(alive)} task container(s) could not be killed"
            )
    return tuple(killed)


def remove_task_containers(scope: str, task_key: str, *, run_docker: RunDocker) -> tuple[str, ...]:
    """Remove every container labelled with this scope, this task and
    ``io.crucible.programbench=1``, running or stopped, with its anonymous
    volumes; return the removed ids.

    ``kill_task_containers`` sees only running containers, so a container
    whose own removal failed after it stopped would otherwise stay on the
    host. A removal that fails is accepted only when the container is no
    longer listed afterwards; otherwise ``ProgramBenchContainerError``."""

    listed = _running_task_containers(scope, task_key, run_docker, all_states=True)
    removed: list[str] = []
    failed: list[str] = []
    for container_id in listed:
        try:
            result = run_docker(["rm", "-f", "-v", container_id], timeout=DOCKER_STEP_TIMEOUT)
        except (OSError, subprocess.TimeoutExpired):
            failed.append(container_id)
            continue
        if result.returncode == 0:
            removed.append(container_id)
        else:
            failed.append(container_id)
    if failed:
        still = set(_running_task_containers(scope, task_key, run_docker, all_states=True))
        left = [container_id for container_id in failed if container_id in still]
        if left:
            raise ProgramBenchContainerError(
                f"{len(left)} task container(s) could not be removed"
            )
    return tuple(removed)


def _image_absent(image_id: str, run_docker: RunDocker) -> bool:
    try:
        result = run_docker(
            ["image", "inspect", "--format", "{{.Id}}", image_id],
            timeout=DOCKER_STEP_TIMEOUT,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode != 0 and "no such image" in _text(result.stderr).lower()


def remove_derived_image(derived: DerivedReferenceImage, *, run_docker: RunDocker) -> None:
    """``docker image rm`` of the derived image. An image that is already
    gone is accepted; any other failure raises ``ReferenceImageError``."""

    if not _IMAGE_ID_RE.fullmatch(derived.image_id):
        raise ValueError("the derived image id is not a local image id")
    _remove_image(derived.image_id, run_docker)


def _remove_image(image_id: str, run_docker: RunDocker) -> None:
    try:
        result = run_docker(["image", "rm", image_id], timeout=DOCKER_STEP_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ReferenceImageError(f"docker image rm could not run: {exc}") from exc
    if result.returncode != 0 and not _image_absent(image_id, run_docker):
        raise ReferenceImageError(
            f"docker image rm exited with {result.returncode}: {_tail(result)}"
        )


def reconcile_derived_images(scope: str, *, run_docker: RunDocker) -> tuple[str, ...]:
    """Remove this scope's derived images whose owner process on this host is
    dead (the owner rule of the orphan-container reconciliation); images of
    a live owner or of another host are kept. Return the removed ids."""

    # A derived image has no tag, and Docker lists an untagged image only
    # among all images (-a); without it this listing is empty.
    listed = _call(
        run_docker,
        [
            "image", "ls", "-a", "-q", "--no-trunc",
            "--filter", f"label={PROGRAMBENCH_LABEL}=1",
            "--filter", f"label={SCOPE_LABEL}={_hash_label(scope)}",
        ],
        timeout=DOCKER_STEP_TIMEOUT,
        step="image ls",
        error=ReferenceImageError,
    )
    removed: list[str] = []
    seen: set[str] = set()
    for line in _text(listed.stdout).splitlines():
        image_id = line.strip()
        if not image_id or image_id in seen:
            continue
        seen.add(image_id)
        if not _IMAGE_ID_RE.fullmatch(image_id):
            raise ReferenceImageError("docker image ls listed something that is not an image id")
        inspected = _call(
            run_docker,
            ["image", "inspect", "--format", "{{json .Config.Labels}}", image_id],
            timeout=DOCKER_STEP_TIMEOUT,
            step="image inspect",
            error=ReferenceImageError,
        )
        try:
            labels = json.loads(_text(inspected.stdout).strip())
            owner_host = labels.get("io.crucible.owner-host")
            owner_pid = int(labels.get("io.crucible.owner-pid", "0"))
            owner_start = labels.get("io.crucible.owner-start")
        except (AttributeError, TypeError, ValueError, json.JSONDecodeError):
            # Ownership that cannot be read cannot be proven live.
            owner_host, owner_pid, owner_start = socket.gethostname(), 0, None
        if owner_host != socket.gethostname() or _pid_is_owner(
            owner_pid, str(owner_start) if owner_start is not None else None,
        ):
            continue
        _remove_image(image_id, run_docker)
        removed.append(image_id)
    return tuple(removed)


__all__ = [
    "CONTAINER_LANGUAGE",
    "CONTAINER_NAME_PREFIX",
    "DRIVER_STAGING_PATH",
    "DerivedReferenceImage",
    "PROBE_SCRATCH_PATH",
    "PROGRAMBENCH_LABEL",
    "ProbeBatchUnavailable",
    "ProgramBenchContainerError",
    "ProgramBenchContainerTask",
    "RECIPE",
    "RECIPE_LABEL",
    "REF_DRIVER_PATH",
    "REF_PRISTINE_PATH",
    "REF_TARGET_PATH",
    "ReferenceImageError",
    "RunDocker",
    "RunDockerInput",
    "SOURCE_LABEL",
    "STAGING_PREFIX",
    "VERIFY_SCRIPT",
    "WORKSPACE_DESTINATION",
    "default_run_docker",
    "default_run_docker_input",
    "derive_reference_image",
    "export_pristine_tree",
    "kill_task_containers",
    "probe_command",
    "recipe_sha256",
    "reconcile_derived_images",
    "remove_derived_image",
    "remove_task_containers",
    "run_probe_batch",
    "stage_root_file",
    "stage_root_tree",
    "start_gate_container",
    "start_reference_probe_container",
    "task_labels",
    "throwaway_name",
]
