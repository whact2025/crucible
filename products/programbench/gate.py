# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The ProgramBench differential probe gate.

The gate is the development check of a ProgramBench task. It builds the
candidate tree in a container of its own, replays every recorded reference
probe round against the candidate's ``./executable`` with the probe driver,
compares the observations with the reference's, and reports the result in the
KPI protocol of a ``dev_verify`` runner. No command string comes from task
metadata or from a model: the gate runs only the fixed build command, a fixed
``/tmp`` clear and the packaged probe driver.

``main(stdin, stdout, *, profile, containers=None)`` reads BenchConfig JSON on
``stdin``; its ``parameters.deepswe_metadata`` carries the gate input
(``GATE_INPUT_SCHEMA``, below). The working directory of the process is the
authoring workspace. ``main`` refuses any ``profile`` other than
``PROGRAMBENCH_EXEC_PROFILE`` and any ``workspace_destination`` other than that
profile's workspace. The registered runner module passes the profile;
``containers`` replaces the Docker side (tests pass a scripted object).

One run (``run_gate``):

1. Each reference round is read, checked against its recorded sha256 and
   parsed; the corpus is every spec hash in round order. The packaged driver
   is read and its sha256 checked, and the pristine tree's digest is checked.
2. ``.pb/obs`` in the workspace is restored from the reference rounds.
3. The previous ``<gate_root>/current`` is removed. The workspace is copied
   without following links to ``current/src``, leaving out the top-level
   ``.git``, ``.pb``, ``executable`` and the verification step's build lock
   file; a tree the copy refuses (an absolute
   or escaping link, a hard link, a special file, too much content) is the
   verdict ``build_failed``. ``src`` is copied again to ``current/ws``, which
   gets a fresh Git repository with one empty commit (the container's
   read-only ``.git`` bind needs it), and ``current/logs`` is created.
4. A gate container starts with ``ws`` at ``/workspace`` and ``logs`` at
   ``/logs``; the authoring workspace is never mounted.
5. ``cd /workspace && bash ./compile.sh`` runs as one contained exec. A
   missing ``compile.sh``, a non-zero exit or a missing regular
   ``./executable`` is ``build_failed``.
6. The host moves ``ws/executable`` to ``logs/target-<random>/`` and empties
   ``ws`` except ``.git``, so every probe starts in the same empty working
   directory as on the reference side. The driver and the pristine tree are
   staged root-owned and read-only in fresh directories below ``/tmp``.
7. For each reference round, in order: ``/tmp`` is cleared of every entry the
   container user owns (the root-owned staged directories stay), then ONE
   driver exec runs that round's specs once
   against the candidate. A failed driver run, output that is not exactly one
   driver document, a driver hash other than the expected one or a failed
   staging step is no evidence: the verdict is ``unavailable``.
8. ``differential.compare`` decides ``match``, ``mismatch`` or ``no_probes``.
9. ``.pb/gate/diff-latest.md`` is written in the workspace
   (``restore_gate_files``), the run's evidence goes to
   ``<evidence_dir>/<seq>/``, and for ``match`` and ``mismatch`` the source
   copy becomes the best-candidate snapshot ``best_dir`` when it ranks at
   least as high as the best so far (``match`` above ``mismatch``, then fewer
   mismatched specs; ties go to the later run), with ``BEST_RECORD_NAME`` in
   ``evidence_dir`` recording it.
10. The container is removed and ``current`` deleted.

Exit codes: 0 for ``match`` only; 1 for ``mismatch``, ``no_probes`` and
``build_failed`` (the implementer may retry); 2 for ``unavailable``, with
``dev_verify_infrastructure_unavailable`` and a specific flag set. The tail in
``raw_output`` is at most ``differential.TAIL_MAX_CHARS`` characters and ends
with one fixed verdict line. Nothing is ever written to stderr: the caller
appends stderr after the tail and keeps only the end of the text.
"""

from __future__ import annotations

import errno
import functools
import hashlib
import json
import math
import os
import posixpath
import re
import secrets
import stat
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, NoReturn, Protocol, TypeVar

from crucible.common.runners.container_exec import (
    CONTAINMENT_NOT_STARTED_RC,
    CONTAINMENT_UNUSABLE_RC,
    PROGRAMBENCH_EXEC_PROFILE,
    ContainerExecProfile,
)
from crucible.products.programbench import differential, observations, tree
from crucible.products.programbench.differential import DifferentialError, Verdict
from crucible.products.programbench.observations import (
    ObservationBatch,
    ObservationError,
    quote_untrusted,
    untrusted_lines,
)
from crucible.products.programbench.probe_spec import ProbeSpecError, serialise_batch
from crucible.products.programbench.submission import MAX_CONTENT_BYTES

GATE_RUNNER_MODULE = "crucible.products.programbench.runners.programbench_gate"
GATE_INPUT_SCHEMA = "crucible.programbench.gate-input.v1"
GATE_EVIDENCE_SCHEMA = "crucible.programbench.gate-evidence.v1"
BEST_RECORD_NAME = "best.json"
GATE_METADATA_KEY = "programbench_gate"
GATE_DIRECTORY = ".pb/gate"
DIFF_REPORT_NAME = "diff-latest.md"

BUILD_COMMAND = "cd /workspace && bash ./compile.sh"
# The clear runs as the container user, which can never own a root-owned
# entry: the staged driver and pristine directories and the contained exec's
# own helper directory are root-owned and kept, every entry the container user
# made goes, whatever its name. Its directories are first made removable by
# their owner, so a mode the candidate set cannot stop the clear; ``-type d``
# never matches a link, and ``chmod -R`` does not follow links it meets.
CLEAR_TMP_COMMAND = (
    "find /tmp -mindepth 1 -maxdepth 1 ! -user 0 -type d -exec chmod -R u+rwx {} + && "
    "find /tmp -mindepth 1 -maxdepth 1 ! -user 0 -exec rm -rf {} +"
)
CLEAR_TMP_TIMEOUT_SECONDS = 120.0
DRIVER_STAGED_NAME = "probe_driver.py"
# The build lock is the file the verification step holds in the workspace
# while the gate runs; it is not part of the candidate.
BUILD_LOCK_NAME = ".crucible_build.lock"
EXCLUDED_TOP = frozenset({".git", ".pb", "executable", BUILD_LOCK_NAME})
MAX_DRIVER_BYTES = 4 * 1024 * 1024
MAX_BUILD_OUTPUT_TAIL_BYTES = 8 * 1024
MAX_EVIDENCE_SEQ = 999_999

VERDICT_BUILD_FAILED = "build_failed"
VERDICT_UNAVAILABLE = "unavailable"
BUILD_FAILED_LINE = (
    "VERDICT: build_failed - the candidate did not build into a regular "
    "./executable; this is not a pass. Fix the build and run the gate again."
)
UNAVAILABLE_LINE = (
    "VERDICT: unavailable - the gate could not produce evidence; this is not "
    "a pass and says nothing about the candidate."
)

INFRASTRUCTURE_FLAG = "dev_verify_infrastructure_unavailable"
FLAG_PROTOCOL = "dev_verify_runner_protocol_unavailable"
FLAG_CONFIGURATION = "dev_verify_runner_configuration_unavailable"
FLAG_CONTAINER = "dev_verify_container_unavailable"
FLAG_CONTAINMENT = "dev_verify_containment_unavailable"
FLAG_INPUT = "programbench_gate_input_unavailable"
FLAG_HOST = "programbench_gate_host_unavailable"
FLAG_OBSERVATIONS = "programbench_gate_observations_unavailable"
FLAG_STAGING = "programbench_gate_staging_unavailable"
FLAG_DRIVER = "programbench_gate_driver_unavailable"
FLAG_DRIVER_HASH = "programbench_gate_driver_hash_unavailable"
FLAG_OUTPUT = "programbench_gate_output_unavailable"
FLAG_DEADLINE = "programbench_gate_deadline_unavailable"

# Return codes of a contained exec that mean the command never ran or its
# completion could not be attested: no statement about the build. The
# contained exec never passes a command's own 122 through (it reports such a
# command as unusable), so 122 always means that nothing ran.
_INFRASTRUCTURE_RCS = frozenset({CONTAINMENT_NOT_STARTED_RC, CONTAINMENT_UNUSABLE_RC})
# 127 is also what a shell returns for a missing command, so it means that the
# contained exec itself could not run only together with one of its own
# diagnostics: Docker or the helper compiler missing on the host, the helper
# not staged, or the helper unable to start the shell.
_CONTAINMENT_EXECUTABLE_FAILURE = re.compile(
    r"(?:docker not on PATH|cc is required to build the static exec supervisor|"
    r"cannot stage static exec supervisor|crucible supervisor: exec)",
    re.IGNORECASE,
)
# The contained exec's answer when the time left was not positive.
_NO_EXECUTION_WINDOW = "contained command has no execution window"
MAX_LABEL_SCOPE_CHARS = 4096

_SHA256_HEX = re.compile(r"[0-9a-f]{64}\Z")
_TREE_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
_IMMUTABLE_IMAGE = re.compile(r"[^\s@]+@sha256:[0-9a-f]{64}\Z")
_SEQ_NAME = re.compile(r"[0-9]{4,6}\Z")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,255}\Z")
_GATE_KEYS = frozenset(
    {
        "schema",
        "task_image",
        "pristine_dir",
        "pristine_digest",
        "gate_root",
        "evidence_dir",
        "best_dir",
        "reference_rounds",
        "driver_path",
        "driver_sha256",
        "cpus",
        "memory_mb",
        "storage_mb",
        "label_scope",
        "deadline_monotonic",
        "build_timeout_seconds",
        "batch_timeout_seconds",
    }
)
_ROUND_KEYS = frozenset({"round", "path", "sha256"})

_T = TypeVar("_T")


# ---------- errors ----------


class GateInputError(ValueError):
    """The gate input is malformed; nothing was run."""


class GateDestinationRefused(GateInputError):
    """The gate input names a workspace other than the profile's."""


class GateUnavailable(RuntimeError):
    """The gate could not produce evidence. ``flag`` names the KPI flag set
    beside ``dev_verify_infrastructure_unavailable``."""

    def __init__(self, flag: str, detail: str) -> None:
        self.flag = flag
        self.detail = detail
        super().__init__(f"{flag}: {detail}")


class GateFilesRefused(RuntimeError):
    """``.pb`` or ``.pb/gate`` in the workspace cannot be written safely."""


class _BuildFailed(Exception):
    def __init__(self, reason: str, output: bytes = b"", returncode: int | None = None) -> None:
        self.reason = reason
        self.output = output
        self.returncode = returncode
        super().__init__(reason)


# ---------- input ----------


@dataclass(frozen=True)
class ReferenceRound:
    """One reference observation round: its number, file and sha256."""

    round: int
    path: Path
    sha256: str


@dataclass(frozen=True)
class GateInput:
    """The validated gate metadata (``GATE_INPUT_SCHEMA``)."""

    container_id: str
    workspace_destination: str
    logs_dir: str
    task_id: str
    task_image: str
    pristine_dir: Path
    pristine_digest: str
    gate_root: Path
    evidence_dir: Path
    best_dir: Path
    reference_rounds: tuple[ReferenceRound, ...]
    driver_path: Path
    driver_sha256: str
    cpus: int
    memory_mb: int
    storage_mb: int
    label_scope: str
    deadline_monotonic: float
    build_timeout_seconds: float
    batch_timeout_seconds: float


def _refuse(message: str) -> NoReturn:
    raise GateInputError(message)


def _text(value: object, label: str) -> str:
    if type(value) is not str or not value or "\0" in value:
        _refuse(f"{label} must be a non-empty string")
    return value


def _absolute(value: object, label: str) -> Path:
    text = _text(value, label)
    if not text.startswith("/") or posixpath.normpath(text) != text or text == "/":
        _refuse(f"{label} must be a normalised absolute path")
    return Path(text)


def _integer(value: object, low: int, high: int, label: str) -> int:
    if type(value) is not int or not low <= value <= high:
        _refuse(f"{label} must be an integer from {low} to {high}")
    return value


def _seconds(value: object, label: str, *, positive: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _refuse(f"{label} must be a finite number")
    number = float(value)
    if not math.isfinite(number):
        _refuse(f"{label} must be a finite number")
    if positive and number <= 0:
        _refuse(f"{label} must be positive")
    return number


def _hex(value: object, label: str) -> str:
    text = _text(value, label)
    if not _SHA256_HEX.match(text):
        _refuse(f"{label} must be 64 lowercase hex digits")
    return text


def parse_gate_input(parameters: dict[str, Any], profile: ContainerExecProfile) -> GateInput:
    """Validate the runner parameters' ``deepswe_metadata`` (closed key set
    for the gate block). Raises ``GateInputError``."""

    metadata = parameters.get("deepswe_metadata")
    if type(metadata) is not dict:
        _refuse("deepswe_metadata must be an object")
    destination = metadata.get("workspace_destination")
    if destination != profile.workspace_destination:
        raise GateDestinationRefused(
            f"metadata names workspace {destination!r}, but the gate's workspace "
            f"is {profile.workspace_destination!r}"
        )
    gate = metadata.get(GATE_METADATA_KEY)
    if type(gate) is not dict:
        _refuse(f"deepswe_metadata.{GATE_METADATA_KEY} must be an object")
    keys = set(gate)
    if keys != _GATE_KEYS:
        missing = sorted(_GATE_KEYS - keys)
        extra = sorted(str(key) for key in keys - _GATE_KEYS)
        _refuse(f"gate input keys differ: missing {missing}, unknown {extra}")
    if gate["schema"] != GATE_INPUT_SCHEMA:
        _refuse(f"gate input schema must be {GATE_INPUT_SCHEMA!r}")
    task_image = _text(gate["task_image"], "task_image")
    if not _IMMUTABLE_IMAGE.match(task_image):
        _refuse("task_image must be a repository@sha256 reference")
    pristine_digest = _text(gate["pristine_digest"], "pristine_digest")
    if not _TREE_DIGEST.match(pristine_digest):
        _refuse("pristine_digest must be sha256:<64 hex>")
    gate_root = _absolute(gate["gate_root"], "gate_root")
    evidence_dir = _absolute(gate["evidence_dir"], "evidence_dir")
    best_dir = _absolute(gate["best_dir"], "best_dir")
    if evidence_dir != gate_root / "evidence" or best_dir != gate_root / "best":
        _refuse("evidence_dir and best_dir must be gate_root/evidence and gate_root/best")
    raw_rounds = gate["reference_rounds"]
    if type(raw_rounds) is not list or not 1 <= len(raw_rounds) <= observations.MAX_ROUNDS:
        _refuse("reference_rounds must be a non-empty list")
    rounds: list[ReferenceRound] = []
    for index, item in enumerate(raw_rounds):
        label = f"reference_rounds[{index}]"
        if type(item) is not dict or set(item) != _ROUND_KEYS:
            _refuse(f"{label} must be an object with keys {sorted(_ROUND_KEYS)}")
        number = _integer(item["round"], 1, observations.MAX_ROUNDS, f"{label}.round")
        if rounds and number <= rounds[-1].round:
            _refuse("reference_rounds must be in strictly increasing round order")
        rounds.append(
            ReferenceRound(
                round=number,
                path=_absolute(item["path"], f"{label}.path"),
                sha256=_hex(item["sha256"], f"{label}.sha256"),
            )
        )
    # The scope only ever reaches Docker hashed into labels and names, so any
    # printable text is accepted (a workflow uses its resolved spec path).
    label_scope = _text(gate["label_scope"], "label_scope")
    if len(label_scope) > MAX_LABEL_SCOPE_CHARS or any(
        ord(character) < 32 or ord(character) == 127 for character in label_scope
    ):
        _refuse(f"label_scope must be at most {MAX_LABEL_SCOPE_CHARS} printable characters")
    task_id = _text(metadata.get("task_id"), "task_id")
    if not _LABEL.match(task_id):
        _refuse("task_id holds characters outside [A-Za-z0-9_.:-]")
    return GateInput(
        container_id=_text(metadata.get("container_id"), "container_id"),
        workspace_destination=destination,
        logs_dir=_text(metadata.get("logs_dir"), "logs_dir"),
        task_id=task_id,
        task_image=task_image,
        pristine_dir=_absolute(gate["pristine_dir"], "pristine_dir"),
        pristine_digest=pristine_digest,
        gate_root=gate_root,
        evidence_dir=evidence_dir,
        best_dir=best_dir,
        reference_rounds=tuple(rounds),
        driver_path=_absolute(gate["driver_path"], "driver_path"),
        driver_sha256=_hex(gate["driver_sha256"], "driver_sha256"),
        cpus=_integer(gate["cpus"], 1, 1024, "cpus"),
        memory_mb=_integer(gate["memory_mb"], 64, 16 * 1024 * 1024, "memory_mb"),
        storage_mb=_integer(gate["storage_mb"], 1, 1024 * 1024 * 1024, "storage_mb"),
        label_scope=label_scope,
        deadline_monotonic=_seconds(gate["deadline_monotonic"], "deadline_monotonic", positive=False),
        build_timeout_seconds=_seconds(gate["build_timeout_seconds"], "build_timeout_seconds"),
        batch_timeout_seconds=_seconds(gate["batch_timeout_seconds"], "batch_timeout_seconds"),
    )


# ---------- the container side ----------


class GateContainers(Protocol):
    """What the gate needs from Docker. Every method may raise; the gate
    turns any exception into the verdict ``unavailable``."""

    def init_repository(self, path: Path) -> None:
        """Make ``path`` a Git repository with one empty commit."""

    def start(
        self,
        *,
        task_id: str,
        image: str,
        cpus: int,
        memory_mb: int,
        storage_mb: int,
        host_workspace: Path,
        host_logs_dir: Path,
        scope: str,
    ) -> str:
        """Start the gate container and return its id."""

    def exec(self, container_id: str, command: str, *, timeout: float) -> tuple[int, str, str]:
        """Run ``command`` as the container user under the gate's profile;
        return ``(returncode, stdout, stderr)``."""

    def stage_file(self, container_id: str, data: bytes, *, name: str) -> str:
        """Stage ``data`` root-owned and read-only; return its full path."""

    def stage_tree(self, container_id: str, source: Path) -> str:
        """Stage the tree ``source`` root-owned and read-only; return its
        directory."""

    def probe(
        self,
        container_id: str,
        spec_bytes: bytes,
        *,
        driver: str,
        target: str,
        pristine: str,
        timeout: float,
    ) -> bytes:
        """Run the staged driver once over ``spec_bytes``; return the driver
        document from stdout."""

    def teardown(self, container_id: str) -> None:
        """Stop and remove the container."""


class DockerGateContainers:
    """``GateContainers`` over ``products.programbench.containers`` and the
    contained exec, bound to one profile."""

    def __init__(self, profile: ContainerExecProfile) -> None:
        self.profile = profile

    def init_repository(self, path: Path) -> None:
        environment = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "LC_ALL": "C",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
        }
        identity = [
            "-c", "user.name=crucible-gate",
            "-c", "user.email=gate@invalid",
            "-c", "commit.gpgsign=false",
            "-c", "core.hooksPath=" + os.devnull,
        ]
        for argv in (
            ["git", "init", "-q", os.fspath(path)],
            ["git", "-C", os.fspath(path), *identity, "commit", "-q", "--allow-empty", "-m", "gate"],
        ):
            completed = subprocess.run(
                argv,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                env=environment,
                timeout=60,
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(f"git exited with {completed.returncode}")

    def start(
        self,
        *,
        task_id: str,
        image: str,
        cpus: int,
        memory_mb: int,
        storage_mb: int,
        host_workspace: Path,
        host_logs_dir: Path,
        scope: str,
    ) -> str:
        from crucible.products.programbench import containers

        task = containers.ProgramBenchContainerTask(
            task_id=task_id,
            docker_image=image,
            cpus=cpus,
            memory_mb=memory_mb,
            storage_mb=storage_mb,
        )
        return containers.start_gate_container(
            task=task,
            host_workspace=host_workspace,
            host_logs_dir=host_logs_dir,
            scope=scope,
            register_container=None,
        )

    def exec(self, container_id: str, command: str, *, timeout: float) -> tuple[int, str, str]:
        from crucible.common.runners.container_exec import run_contained_docker_exec

        return run_contained_docker_exec(container_id, command, timeout=timeout, profile=self.profile)

    def stage_file(self, container_id: str, data: bytes, *, name: str) -> str:
        from crucible.products.programbench import containers

        return containers.stage_root_file(
            container_id, data, name=name, run_docker_input=containers.default_run_docker_input
        )

    def stage_tree(self, container_id: str, source: Path) -> str:
        from crucible.products.programbench import containers

        return containers.stage_root_tree(
            container_id, source, run_docker_input=containers.default_run_docker_input
        )

    def probe(
        self,
        container_id: str,
        spec_bytes: bytes,
        *,
        driver: str,
        target: str,
        pristine: str,
        timeout: float,
    ) -> bytes:
        from crucible.products.programbench import containers

        return containers.run_probe_batch(
            container_id,
            spec_bytes,
            repeats=1,
            profile=self.profile,
            driver=driver,
            target=target,
            pristine=pristine,
            timeout=timeout,
            run_docker=containers.default_run_docker,
            run_docker_input=containers.default_run_docker_input,
        )

    def teardown(self, container_id: str) -> None:
        from crucible.products.deepswe.instance_container import teardown_instance_container

        teardown_instance_container(container_id)


# ---------- outcome ----------


@dataclass(frozen=True)
class GateOutcome:
    """One gate run: its verdict, exit code, KPI values and tail."""

    verdict: str
    returncode: int
    values: dict[str, float]
    raw_output: str
    seq: str | None = None
    flag: str | None = None


@dataclass
class _Run:
    """What one run collected, for the report and the evidence."""

    restore_changed: bool | None = None
    build_returncode: int | None = None
    build_output: bytes = b""
    candidate_batches: list[tuple[int, ObservationBatch]] = field(default_factory=list)


def _verdict_line(verdict: str) -> str:
    if verdict == VERDICT_BUILD_FAILED:
        return BUILD_FAILED_LINE
    if verdict == VERDICT_UNAVAILABLE:
        return UNAVAILABLE_LINE
    return differential.VERDICT_LINES[Verdict(verdict)]


def _output_lines(output: bytes, max_lines: int) -> list[str]:
    tail = output[-MAX_BUILD_OUTPUT_TAIL_BYTES:]
    lines, _more = untrusted_lines(tail, 10_000, 150)
    return ["    out| " + line for line in lines[-max_lines:]]


def _build_failed_tail(reason: str, output: bytes) -> str:
    head = [f"programbench gate: build failed: {reason}"]
    body = _output_lines(output, 40)
    if body:
        head.append("build output, last lines, escaped:")
    lines = head + body
    while len("\n".join(lines + [BUILD_FAILED_LINE])) > differential.TAIL_MAX_CHARS and len(lines) > 1:
        lines.pop(len(head))
    return "\n".join(lines + [BUILD_FAILED_LINE])


def _build_failed_report(reason: str, output: bytes) -> str:
    lines = [
        "# ProgramBench gate",
        "",
        "Verdict: build_failed",
        "",
        f"Reason: {reason}",
        "",
    ]
    body = _output_lines(output, 200)
    if body:
        lines += ["Build output, last lines, escaped:", ""] + body
    else:
        lines.append("The build wrote no output.")
    return "\n".join(lines) + "\n"


def _unavailable_text(detail: str) -> str:
    return "programbench gate: unavailable: " + detail[:2000] + "\n" + UNAVAILABLE_LINE


def _unavailable_report(detail: str) -> str:
    return (
        "# ProgramBench gate\n\nVerdict: unavailable\n\n"
        "The gate could not produce evidence; this is not a pass and says "
        "nothing about the candidate.\n\nDetail: " + detail[:2000] + "\n"
    )


def _values_for(verdict: str, result: differential.DifferentialResult | None) -> dict[str, float]:
    returncode = 0 if verdict == Verdict.MATCH.value else 1
    values: dict[str, float] = {
        "returncode": float(returncode),
        "tests_total": 0.0,
        "tests_passed": 0.0,
        "tests_failed": 0.0,
        "programbench_mismatched": 0.0,
        "programbench_excluded_nondeterministic": 0.0,
        "programbench_excluded_not_run": 0.0,
        "programbench_specs_in_corpus": 0.0,
        "programbench_build_failed": 1.0 if verdict == VERDICT_BUILD_FAILED else 0.0,
    }
    if result is not None:
        values.update(
            {
                "tests_total": float(result.comparable),
                "tests_passed": float(result.matched),
                "tests_failed": float(result.mismatched),
                "programbench_mismatched": float(result.mismatched),
                "programbench_excluded_nondeterministic": float(result.excluded_nondeterministic),
                "programbench_excluded_not_run": float(result.excluded_not_run),
                "programbench_specs_in_corpus": float(result.specs_in_corpus),
            }
        )
    return values


def _unavailable_values(flag: str) -> dict[str, float]:
    return {"returncode": 2.0, INFRASTRUCTURE_FLAG: 1.0, flag: 1.0}


# ---------- host filesystem ----------


def _real_directory_or_absent(path: Path) -> bool:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode):
        raise GateUnavailable(FLAG_HOST, f"{path.name} is not a real directory")
    return True


def _remove_tree(path: Path) -> None:
    """Remove ``path`` (a real directory) and everything below it without
    following a link."""

    if not _real_directory_or_absent(path):
        return
    tree.make_owner_writable(path)
    tree.empty_directory_except(path, keep=frozenset())
    os.rmdir(path)


def _read_bounded(path: Path, limit: int) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise OSError(errno.EINVAL, "not a regular file")
        chunks: list[bytes] = []
        remaining = limit + 1
        while remaining > 0:
            chunk = os.read(descriptor, min(remaining, 1 << 20))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
    finally:
        os.close(descriptor)
    data = b"".join(chunks)
    if len(data) > limit:
        raise OSError(errno.EFBIG, "file exceeds its bound")
    return data


def _write_new(path: Path, data: bytes) -> None:
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    descriptor = os.open(path, flags, 0o644)
    try:
        view = memoryview(data)
        while view:
            written = os.write(descriptor, view)
            view = view[written:]
    finally:
        os.close(descriptor)


def _dumps(payload: Any) -> bytes:
    return (json.dumps(payload, sort_keys=True, indent=2, ensure_ascii=True) + "\n").encode("ascii")


def _real_directory(
    parent_fd: int, name: str, restorer: Any, label: str
) -> int:
    try:
        info: os.stat_result | None = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except FileNotFoundError:
        info = None
    if info is None:
        os.mkdir(name, 0o755, dir_fd=parent_fd)
        restorer.created.append(label)
    elif not stat.S_ISDIR(info.st_mode):
        raise GateFilesRefused(f"{label} exists but is not a real directory; refusing")
    descriptor, repaired = observations._open_directory(parent_fd, name)
    if repaired and info is not None:
        restorer.rewritten.append(label)
    return descriptor


def restore_gate_files(workspace: Path, report_text: str) -> bool:
    """Make ``<workspace>/.pb/gate`` hold exactly ``diff-latest.md`` with
    ``report_text``; return whether anything was created, rewritten or
    removed.

    No link is followed: the file is written under a new name and renamed
    into place, entries that do not belong below ``.pb/gate`` are removed
    (links unlinked, not followed), and the call is refused with
    ``GateFilesRefused`` when ``.pb`` or ``.pb/gate`` is a symlink or not a
    directory, or when the report exceeds ``differential.REPORT_MAX_BYTES``."""

    data = report_text.encode("utf-8")
    if len(data) > differential.REPORT_MAX_BYTES:
        raise GateFilesRefused("the report exceeds its size bound")
    restorer = observations._Restorer()
    try:
        flags = observations._dir_flags()
        workspace_fd = os.open(os.fspath(workspace), flags & ~getattr(os, "O_NOFOLLOW", 0))
        try:
            pb_fd = _real_directory(workspace_fd, ".pb", restorer, ".pb")
            try:
                gate_fd = _real_directory(pb_fd, "gate", restorer, GATE_DIRECTORY)
                try:
                    restorer.sync(gate_fd, GATE_DIRECTORY, {DIFF_REPORT_NAME: data})
                finally:
                    os.close(gate_fd)
            finally:
                os.close(pb_fd)
        finally:
            os.close(workspace_fd)
    except (OSError, ObservationError) as exc:
        raise GateFilesRefused(f"cannot write {GATE_DIRECTORY}: {type(exc).__name__}") from None
    return bool(restorer.created or restorer.rewritten or restorer.removed)


# ---------- the run ----------


def _guard(flag: str, label: str, action: Callable[[], _T]) -> _T:
    """Run one step; any failure other than a typed verdict is no evidence."""

    try:
        return action()
    except (GateUnavailable, _BuildFailed):
        raise
    except Exception as exc:  # noqa: BLE001 - every failure is fail-closed
        raise GateUnavailable(
            flag, f"{label} failed: {type(exc).__name__} {quote_untrusted(str(exc), 300)}"
        ) from None


def _exec(
    containers: GateContainers, container_id: str, command: str, *, timeout: float
) -> tuple[int, str, str]:
    """One contained exec whose answer must be ``(returncode, stdout,
    stderr)``; any other shape raises, so the step becomes unavailable."""

    answer: object = containers.exec(container_id, command, timeout=timeout)
    if (
        type(answer) is not tuple
        or len(answer) != 3
        or type(answer[0]) is not int
        or not isinstance(answer[1], str)
        or not isinstance(answer[2], str)
    ):
        raise TypeError("the contained exec gave no (returncode, stdout, stderr) answer")
    return answer[0], answer[1], answer[2]


def _remaining(params: GateInput, now: Callable[[], float], cap: float, step: str) -> float:
    left = params.deadline_monotonic - now()
    if not left > 0:
        raise GateUnavailable(FLAG_DEADLINE, f"the task deadline passed before {step}")
    return min(cap, left)


def _load_rounds(params: GateInput) -> tuple[list[ObservationBatch], tuple[str, ...]]:
    batches: list[ObservationBatch] = []
    order: list[str] = []
    seen: set[str] = set()
    for item in params.reference_rounds:
        raw = _guard(
            FLAG_INPUT,
            f"reading reference round {item.round}",
            functools.partial(_read_bounded, item.path, observations.MAX_DOCUMENT_BYTES),
        )
        if hashlib.sha256(raw).hexdigest() != item.sha256:
            raise GateUnavailable(FLAG_INPUT, f"reference round {item.round} does not match its sha256")
        batch = _guard(
            FLAG_INPUT,
            f"parsing reference round {item.round}",
            functools.partial(observations.batch_from_bytes, raw),
        )
        if batch.side != "reference":
            raise GateUnavailable(FLAG_INPUT, f"round {item.round} is not a reference batch")
        if batch.driver_sha256 != params.driver_sha256:
            raise GateUnavailable(FLAG_DRIVER_HASH, f"round {item.round} was observed with another driver")
        for observation in batch.observations:
            if observation.spec_hash in seen:
                raise GateUnavailable(FLAG_INPUT, f"round {item.round} repeats a spec of an earlier round")
            seen.add(observation.spec_hash)
            order.append(observation.spec_hash)
        batches.append(batch)
    if len(order) > differential.MAX_CORPUS_SPECS:
        raise GateUnavailable(FLAG_INPUT, "the reference rounds hold more specs than a corpus may")
    return batches, tuple(order)


def _check_inputs(params: GateInput, workspace: Path) -> bytes:
    for label, path in (("workspace", workspace), ("gate_root", params.gate_root)):
        try:
            info = os.lstat(path)
        except OSError:
            raise GateUnavailable(FLAG_HOST, f"{label} does not exist") from None
        if not stat.S_ISDIR(info.st_mode):
            raise GateUnavailable(FLAG_HOST, f"{label} is not a real directory")
    driver = _guard(
        FLAG_INPUT, "reading the probe driver", lambda: _read_bounded(params.driver_path, MAX_DRIVER_BYTES)
    )
    if hashlib.sha256(driver).hexdigest() != params.driver_sha256:
        raise GateUnavailable(FLAG_DRIVER_HASH, "the packaged probe driver does not match driver_sha256")
    digest = _guard(
        FLAG_INPUT,
        "fingerprinting the pristine tree",
        lambda: tree.tree_digest_nofollow(params.pristine_dir),
    )
    if digest != params.pristine_digest:
        raise GateUnavailable(FLAG_INPUT, "the pristine tree does not match pristine_digest")
    return driver


def _prepare_copies(params: GateInput, workspace: Path, containers: GateContainers) -> Path:
    current = params.gate_root / "current"
    _guard(FLAG_HOST, "removing the previous gate copy", lambda: _remove_tree(current))
    _guard(FLAG_HOST, "creating the gate copy", lambda: os.mkdir(current, 0o755))
    source = current / "src"
    try:
        tree.copy_tree_nofollow(workspace, source, exclude_top=EXCLUDED_TOP, max_bytes=MAX_CONTENT_BYTES)
    except tree.TREE_WALK_REFUSALS as exc:
        if isinstance(exc, tree.TreeCopyRefused):
            reason = (
                f"the candidate tree was refused: rule {exc.rule.value} at "
                f"{quote_untrusted(exc.path, 300)}"
            )
        else:
            reason = "the candidate tree changed while it was copied"
        raise _BuildFailed(reason) from None
    except Exception as exc:  # noqa: BLE001 - every failure is fail-closed
        raise GateUnavailable(FLAG_HOST, f"copying the candidate tree failed: {type(exc).__name__}") from None
    _guard(
        FLAG_HOST,
        "copying the build tree",
        lambda: tree.copy_tree_nofollow(source, current / "ws", exclude_top=frozenset(), max_bytes=MAX_CONTENT_BYTES),
    )
    _guard(FLAG_HOST, "initialising the build repository", lambda: containers.init_repository(current / "ws"))
    _guard(FLAG_HOST, "creating the logs directory", lambda: os.mkdir(current / "logs", 0o755))
    return current


def _collect_executable(current: Path, profile: ContainerExecProfile) -> str:
    """Move the built executable out of the build tree, empty the tree, and
    return the executable's path inside the container."""

    ws = current / "ws"
    try:
        info = os.lstat(ws / "executable")
    except FileNotFoundError:
        raise _BuildFailed("the build left no ./executable") from None
    except OSError as exc:
        raise GateUnavailable(FLAG_HOST, f"inspecting ./executable failed: {type(exc).__name__}") from None
    if not stat.S_ISREG(info.st_mode):
        raise _BuildFailed("./executable is not a regular file")
    name = "target-" + secrets.token_hex(16)

    def move() -> None:
        os.mkdir(current / "logs" / name, 0o755)
        os.rename(ws / "executable", current / "logs" / name / "executable")
        moved = os.lstat(current / "logs" / name / "executable")
        if not stat.S_ISREG(moved.st_mode) or moved.st_ino != info.st_ino:
            raise OSError(errno.EINVAL, "the executable changed while it was moved")

    _guard(FLAG_HOST, "moving ./executable", move)

    def empty() -> None:
        tree.make_owner_writable(ws)
        tree.empty_directory_except(ws, keep=frozenset({".git"}))

    _guard(FLAG_HOST, "emptying the build tree", empty)
    logs = profile.logs_destination or "/logs"
    return f"{logs}/{name}/executable"


def _probe_rounds(
    params: GateInput,
    containers: GateContainers,
    container_id: str,
    references: list[ObservationBatch],
    *,
    driver: str,
    target: str,
    pristine: str,
    now: Callable[[], float],
    run: _Run,
) -> list[ObservationBatch]:
    candidates: list[ObservationBatch] = []
    for item, reference in zip(params.reference_rounds, references, strict=True):
        specs = tuple(observation.spec for observation in reference.observations)
        spec_bytes = _guard(
            FLAG_INPUT, "serialising the round's specs", functools.partial(serialise_batch, specs)
        )
        clear_timeout = _remaining(params, now, CLEAR_TMP_TIMEOUT_SECONDS, "clearing /tmp")
        rc, _out, _err = _guard(
            FLAG_CONTAINMENT,
            "clearing /tmp",
            functools.partial(_exec, containers, container_id, CLEAR_TMP_COMMAND, timeout=clear_timeout),
        )
        if rc != 0:
            raise GateUnavailable(FLAG_CONTAINMENT, f"clearing /tmp exited with {rc}")
        probe_timeout = _remaining(params, now, params.batch_timeout_seconds, f"probe round {item.round}")
        document: object = _guard(
            FLAG_DRIVER,
            f"probe round {item.round}",
            functools.partial(
                containers.probe,
                container_id,
                spec_bytes,
                driver=driver,
                target=target,
                pristine=pristine,
                timeout=probe_timeout,
            ),
        )
        if type(document) is not bytes:
            raise GateUnavailable(FLAG_OUTPUT, f"probe round {item.round} returned no document")
        try:
            batch = observations.batch_from_driver_result(document, specs, side="candidate")
        except (ObservationError, ProbeSpecError) as exc:
            raise GateUnavailable(
                FLAG_OUTPUT, f"probe round {item.round} output is not a driver document: {exc}"[:600]
            ) from None
        if batch.driver_sha256 != params.driver_sha256:
            raise GateUnavailable(FLAG_DRIVER_HASH, f"probe round {item.round} ran another driver")
        if (
            batch.repeats != 1
            or batch.link_target != reference.link_target
            or batch.detail_bytes != reference.detail_bytes
        ):
            raise GateUnavailable(
                FLAG_OUTPUT, f"probe round {item.round} ran with options other than the reference's"
            )
        candidates.append(batch)
        run.candidate_batches.append((item.round, batch))
    return candidates


def _contained_build(
    params: GateInput,
    profile: ContainerExecProfile,
    containers: GateContainers,
    current: Path,
    driver_bytes: bytes,
    references: list[ObservationBatch],
    now: Callable[[], float],
    run: _Run,
) -> list[ObservationBatch]:
    _remaining(params, now, params.build_timeout_seconds, "starting the gate container")
    container_id = _guard(
        FLAG_CONTAINER,
        "starting the gate container",
        lambda: containers.start(
            task_id=params.task_id,
            image=params.task_image,
            cpus=params.cpus,
            memory_mb=params.memory_mb,
            storage_mb=params.storage_mb,
            host_workspace=current / "ws",
            host_logs_dir=current / "logs",
            scope=params.label_scope,
        ),
    )
    try:
        timeout = _remaining(params, now, params.build_timeout_seconds, "the build")
        rc, out, err = _guard(
            FLAG_CONTAINMENT,
            "the build",
            lambda: _exec(containers, container_id, BUILD_COMMAND, timeout=timeout),
        )
        run.build_returncode = rc
        run.build_output = (out + err).encode("utf-8", errors="replace")
        if rc in _INFRASTRUCTURE_RCS:
            raise GateUnavailable(FLAG_CONTAINMENT, f"the build exec did not run to an attested end (rc {rc})")
        if rc == 127 and _CONTAINMENT_EXECUTABLE_FAILURE.search(err):
            raise GateUnavailable(FLAG_CONTAINMENT, "the contained exec could not be run (rc 127)")
        if rc == 124 and not out and err.strip() == _NO_EXECUTION_WINDOW:
            raise GateUnavailable(FLAG_DEADLINE, "no time was left to start the build")
        if rc == 124:
            raise _BuildFailed("the build timed out", run.build_output, rc)
        if rc != 0:
            raise _BuildFailed(f"./compile.sh exited with {rc}", run.build_output, rc)
        target = _collect_executable(current, profile)
        driver = _guard(
            FLAG_STAGING,
            "staging the probe driver",
            lambda: containers.stage_file(container_id, driver_bytes, name=DRIVER_STAGED_NAME),
        )
        pristine = _guard(
            FLAG_STAGING,
            "staging the pristine tree",
            lambda: containers.stage_tree(container_id, params.pristine_dir),
        )
        for label, value in (("driver", driver), ("pristine", pristine)):
            if type(value) is not str or not value.startswith("/tmp/pb-"):
                raise GateUnavailable(FLAG_STAGING, f"the staged {label} path is not a fresh /tmp/pb- path")
        return _probe_rounds(
            params,
            containers,
            container_id,
            references,
            driver=driver,
            target=target,
            pristine=pristine,
            now=now,
            run=run,
        )
    finally:
        try:
            containers.teardown(container_id)
        except Exception:  # noqa: BLE001 - the workflow also removes containers by label
            pass


def _next_seq(evidence_dir: Path) -> str:
    if not _real_directory_or_absent(evidence_dir):
        os.mkdir(evidence_dir, 0o755)
    numbers = [int(name) for name in os.listdir(evidence_dir) if _SEQ_NAME.match(name)]
    number = max(numbers, default=0) + 1
    if number > MAX_EVIDENCE_SEQ:
        raise OSError(errno.ENOSPC, "too many gate runs")
    seq = f"{number:04d}"
    os.mkdir(evidence_dir / seq, 0o755)
    return seq


def _write_evidence(
    params: GateInput,
    seq: str,
    *,
    verdict: str,
    returncode: int,
    result: differential.DifferentialResult | None,
    report: str,
    tail: str,
    flag: str | None,
    run: _Run,
) -> None:
    directory = params.evidence_dir / seq
    candidate_files = []
    for number, batch in run.candidate_batches:
        name = f"candidate-round-{number:04d}.json"
        _write_new(directory / name, batch.canonical_bytes())
        candidate_files.append({"round": number, "file": name, "identity": batch.identity})
    if run.build_returncode is not None:
        _write_new(directory / "build-output.txt", "\n".join(_output_lines(run.build_output, 400)).encode("utf-8"))
    _write_new(directory / "report.md", report.encode("utf-8"))
    _write_new(directory / "tail.txt", tail.encode("utf-8"))
    record = {
        "schema": GATE_EVIDENCE_SCHEMA,
        "seq": seq,
        "verdict": verdict,
        "returncode": returncode,
        "unavailable_flag": flag,
        "counts": None if result is None else result.counts(),
        "build_returncode": run.build_returncode,
        "observations_restore_changed": run.restore_changed,
        "candidate_batches": candidate_files,
        "reference_rounds": [
            {"round": item.round, "sha256": item.sha256} for item in params.reference_rounds
        ],
        "driver_sha256": params.driver_sha256,
    }
    _write_new(directory / "outcome.json", _dumps(record))


def _rank(verdict: str, mismatched: int) -> tuple[int, int]:
    return (2, 0) if verdict == Verdict.MATCH.value else (1, -mismatched)


def _best_rank(params: GateInput) -> tuple[int, int] | None:
    try:
        raw = _read_bounded(params.evidence_dir / BEST_RECORD_NAME, 64 * 1024)
        record = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, UnicodeError):
        return None
    if type(record) is not dict:
        return None
    verdict = record.get("verdict")
    mismatched = record.get("mismatched")
    if verdict not in (Verdict.MATCH.value, Verdict.MISMATCH.value):
        return None
    if type(mismatched) is not int or mismatched < 0:
        return None
    return _rank(verdict, mismatched)


def _keep_best(params: GateInput, seq: str, verdict: str, mismatched: int) -> bool:
    """Make the run's source copy the best snapshot when it ranks at least
    as high as the recorded best; return whether it did."""

    best_exists = os.path.lexists(params.best_dir)
    previous = _best_rank(params)
    rank = _rank(verdict, mismatched)
    if previous is None and best_exists and verdict != Verdict.MATCH.value:
        # A snapshot whose record cannot be read cannot be ranked; only a
        # match, which nothing outranks, may replace it.
        return False
    if previous is not None and rank < previous:
        return False
    source = params.gate_root / "current" / "src"
    # Everything that can fail without moving a tree happens first: the
    # digest of the new snapshot and its record under a temporary name.
    digest = tree.tree_digest_nofollow(source)
    record = {"seq": seq, "verdict": verdict, "mismatched": mismatched, "tree_digest": digest}
    pending = params.evidence_dir / f".{BEST_RECORD_NAME}.{secrets.token_hex(8)}.tmp"
    _write_new(pending, _dumps(record))
    retired = params.gate_root / f"best-retired-{secrets.token_hex(8)}"
    moved_old = False
    placed = False
    try:
        if best_exists:
            os.rename(params.best_dir, retired)
            moved_old = True
        os.rename(source, params.best_dir)
        placed = True
        os.replace(pending, params.evidence_dir / BEST_RECORD_NAME)
    except BaseException:
        # Put the previous snapshot back so it stays beside its own record;
        # the original failure is the one raised.
        for undo in (
            (lambda: os.rename(params.best_dir, source)) if placed else None,
            (lambda: os.rename(retired, params.best_dir)) if moved_old else None,
            lambda: os.unlink(pending),
        ):
            if undo is None:
                continue
            try:
                undo()
            except OSError:
                pass
        raise
    try:
        info = os.lstat(retired)
    except FileNotFoundError:
        return True
    if stat.S_ISDIR(info.st_mode):
        _remove_tree(retired)
    else:
        os.unlink(retired)
    return True


def run_gate(
    params: GateInput,
    workspace: Path,
    *,
    profile: ContainerExecProfile,
    containers: GateContainers,
    now: Callable[[], float],
) -> GateOutcome:
    """One gate run (module docstring). Never raises for a candidate or
    Docker failure: those are verdicts."""

    if profile != PROGRAMBENCH_EXEC_PROFILE:
        raise GateInputError(f"profile {profile.name!r} is not the ProgramBench gate profile")
    if params.workspace_destination != profile.workspace_destination:
        raise GateInputError("the gate input names another workspace destination")
    run = _Run()
    result: differential.DifferentialResult | None = None
    flag: str | None = None
    copies_made = False
    try:
        driver_bytes = _check_inputs(params, workspace)
        references, corpus = _load_rounds(params)
        report = _guard(
            FLAG_OBSERVATIONS,
            "restoring .pb/obs",
            lambda: observations.restore_observations(workspace, references),
        )
        run.restore_changed = report.changed
        copies_made = True
        current = _prepare_copies(params, workspace, containers)
        compile_script = current / "ws" / "compile.sh"
        if not os.path.lexists(compile_script):
            raise _BuildFailed("the tree has no ./compile.sh at its top")
        candidates = _contained_build(
            params, profile, containers, current, driver_bytes, references, now, run
        )
        try:
            result = differential.compare(references, candidates, corpus)
        except DifferentialError as exc:
            raise GateUnavailable(FLAG_OUTPUT, f"the observations cannot be compared: {exc}") from None
        verdict = result.verdict.value
        tail = differential.render_gate_tail(result)
        report_text = differential.render_diff_report(result)
    except _BuildFailed as failed:
        verdict = VERDICT_BUILD_FAILED
        output = failed.output or run.build_output
        tail = _build_failed_tail(failed.reason, output)
        report_text = _build_failed_report(failed.reason, output)
    except GateUnavailable as unavailable:
        verdict = VERDICT_UNAVAILABLE
        flag = unavailable.flag
        tail = _unavailable_text(unavailable.detail)
        report_text = _unavailable_report(unavailable.detail)
    except Exception as exc:  # noqa: BLE001 - any other failure is no evidence
        # Converted here, so the report, the evidence and the removal of the
        # gate copy below still happen.
        detail = f"the gate failed unexpectedly: {type(exc).__name__}"
        verdict = VERDICT_UNAVAILABLE
        flag = FLAG_HOST
        tail = _unavailable_text(detail)
        report_text = _unavailable_report(detail)
    if verdict in (VERDICT_BUILD_FAILED, VERDICT_UNAVAILABLE) and now() >= params.deadline_monotonic:
        # A run that ended without a judged verdict after the task deadline
        # is a deadline stop, whatever cut it: a retriable build failure
        # here would send the implementer another call after the deadline.
        # Judged verdicts stand. The reason the run ended is kept.
        ended = tail.splitlines()[0] if tail else verdict
        detail = f"the task deadline passed before the gate run ended; it ended with: {ended}"
        report_text = _unavailable_report(detail) + "\n" + report_text
        verdict = VERDICT_UNAVAILABLE
        flag = FLAG_DEADLINE
        tail = _unavailable_text(detail)

    def demote(unavailable: GateUnavailable) -> None:
        # A run whose report, snapshot or evidence cannot be written is no
        # evidence; an earlier unavailable reason is kept.
        nonlocal verdict, flag, tail
        if verdict != VERDICT_UNAVAILABLE:
            verdict = VERDICT_UNAVAILABLE
            flag = unavailable.flag
            tail = _unavailable_text(unavailable.detail)

    seq: str | None = None
    try:
        try:
            restore_gate_files(workspace, report_text)
        except GateFilesRefused as exc:
            demote(GateUnavailable(FLAG_OBSERVATIONS, str(exc)))
        try:
            seq = _guard(FLAG_HOST, "numbering the gate evidence", lambda: _next_seq(params.evidence_dir))
            if result is not None and verdict in (Verdict.MATCH.value, Verdict.MISMATCH.value):
                mismatched = result.mismatched
                numbered = seq
                _guard(
                    FLAG_HOST,
                    "keeping the best candidate",
                    lambda: _keep_best(params, numbered, verdict, mismatched),
                )
        except GateUnavailable as unavailable:
            demote(unavailable)
        if seq is not None:
            numbered = seq
            returncode = 2 if verdict == VERDICT_UNAVAILABLE else (0 if verdict == Verdict.MATCH.value else 1)
            try:
                _guard(
                    FLAG_HOST,
                    "writing the gate evidence",
                    lambda: _write_evidence(
                        params,
                        numbered,
                        verdict=verdict,
                        returncode=returncode,
                        result=result,
                        report=report_text,
                        tail=tail,
                        flag=flag,
                        run=run,
                    ),
                )
            except GateUnavailable as unavailable:
                demote(unavailable)
    finally:
        if copies_made:
            try:
                _remove_tree(params.gate_root / "current")
            except Exception:  # noqa: BLE001 - the next run removes it before copying
                pass

    if verdict == VERDICT_UNAVAILABLE:
        return GateOutcome(
            verdict=verdict,
            returncode=2,
            values=_unavailable_values(flag or FLAG_HOST),
            raw_output=tail,
            seq=seq,
            flag=flag or FLAG_HOST,
        )
    returncode = 0 if verdict == Verdict.MATCH.value else 1
    return GateOutcome(
        verdict=verdict,
        returncode=returncode,
        values=_values_for(verdict, result),
        raw_output=tail,
        seq=seq,
    )


# ---------- reading the evidence back ----------

EVIDENCE_REPORT_NAMES = ("outcome.json", "report.md", "tail.txt", "build-output.txt")
"""The files of one run that describe it; each is small and bounded."""
EVIDENCE_KIND_RECORD = "record"
EVIDENCE_KIND_REPORT = "report"
EVIDENCE_KIND_BATCH = "batch"
EVIDENCE_KIND_OTHER = "other"
EVIDENCE_VERDICTS = frozenset(
    {*(verdict.value for verdict in Verdict), VERDICT_BUILD_FAILED, VERDICT_UNAVAILABLE}
)
MAX_EVIDENCE_ENTRIES = 100_000
"""Bound on the entries ``evidence_copy_order`` lists; more is an error."""
MAX_EVIDENCE_RECORD_BYTES = 64 * 1024
_CANDIDATE_BATCH_NAME = re.compile(r"candidate-round-[0-9]{4}\.json\Z")


@dataclass(frozen=True)
class EvidenceFile:
    """One entry of the evidence directory: its path relative to that
    directory, its kind (``record``, ``report``, ``batch`` or ``other``) and
    the run it belongs to."""

    relative: str
    kind: str
    seq: str | None = None


def _lstat_or_none(path: Path) -> os.stat_result | None:
    try:
        return os.lstat(path)
    except FileNotFoundError:
        return None


def evidence_copy_order(evidence_dir: Path) -> tuple[EvidenceFile, ...]:
    """The evidence in the order a byte-capped copy must keep it.

    First the best-snapshot record, then the report files of every run
    (newest run first), then the candidate batches (newest run first, rounds
    in order), so that a cap only ever drops batches, the largest and least
    needed files. Anything the gate never writes (another name, a link, a
    special file, a nested directory) comes last as ``other``, for the caller
    to list as omitted. Nothing is followed or read. An absent directory has
    no entries; more than ``MAX_EVIDENCE_ENTRIES`` entries, or an evidence
    path that is not a real directory, raise ``OSError``."""

    root = Path(evidence_dir)
    info = _lstat_or_none(root)
    if info is None:
        return ()
    if not stat.S_ISDIR(info.st_mode):
        raise OSError(errno.ENOTDIR, "the gate evidence is not a real directory")
    counted = 0

    def count() -> None:
        nonlocal counted
        counted += 1
        if counted > MAX_EVIDENCE_ENTRIES:
            raise OSError(errno.E2BIG, "the gate evidence holds too many entries")

    records: list[EvidenceFile] = []
    others: list[EvidenceFile] = []
    runs: list[str] = []
    for name in sorted(os.listdir(root)):
        count()
        entry = os.lstat(root / name)
        if name == BEST_RECORD_NAME and stat.S_ISREG(entry.st_mode):
            records.append(EvidenceFile(name, EVIDENCE_KIND_RECORD))
        elif _SEQ_NAME.match(name) and stat.S_ISDIR(entry.st_mode):
            runs.append(name)
        else:
            others.append(EvidenceFile(name, EVIDENCE_KIND_OTHER))
    reports: list[EvidenceFile] = []
    batches: list[EvidenceFile] = []
    for seq in sorted(runs, key=int, reverse=True):
        names = sorted(os.listdir(root / seq))
        present = set()
        for name in names:
            count()
            entry = os.lstat(root / seq / name)
            relative = f"{seq}/{name}"
            if not stat.S_ISREG(entry.st_mode):
                others.append(EvidenceFile(relative, EVIDENCE_KIND_OTHER, seq))
            elif name in EVIDENCE_REPORT_NAMES:
                present.add(name)
            elif _CANDIDATE_BATCH_NAME.match(name):
                batches.append(EvidenceFile(relative, EVIDENCE_KIND_BATCH, seq))
            else:
                others.append(EvidenceFile(relative, EVIDENCE_KIND_OTHER, seq))
        reports.extend(
            EvidenceFile(f"{seq}/{name}", EVIDENCE_KIND_REPORT, seq)
            for name in EVIDENCE_REPORT_NAMES
            if name in present
        )
    return (*records, *reports, *batches, *others)


def _evidence_json(path: Path) -> dict[str, Any] | None:
    try:
        raw = _read_bounded(path, MAX_EVIDENCE_RECORD_BYTES)
        value = json.loads(raw.decode("utf-8"))
    except (OSError, ValueError, UnicodeError, RecursionError):
        return None
    return value if type(value) is dict else None


def _best_record(evidence_dir: Path) -> dict[str, Any] | None:
    record = _evidence_json(evidence_dir / BEST_RECORD_NAME)
    if record is None or set(record) != {"seq", "verdict", "mismatched", "tree_digest"}:
        return None
    seq, verdict = record["seq"], record["verdict"]
    mismatched, digest = record["mismatched"], record["tree_digest"]
    if (
        type(seq) is not str
        or not _SEQ_NAME.match(seq)
        or verdict not in (Verdict.MATCH.value, Verdict.MISMATCH.value)
        or type(mismatched) is not int
        or mismatched < 0
        or type(digest) is not str
        or not _TREE_DIGEST.match(digest)
    ):
        return None
    return {"seq": seq, "verdict": verdict, "mismatched": mismatched, "tree_digest": digest}


def evidence_summary(evidence_dir: Path) -> dict[str, Any]:
    """What the gate runs of one task concluded, from their evidence.

    ``runs`` counts the numbered run directories; ``verdicts`` counts each
    run's verdict from its ``outcome.json`` (the gate's own evidence record,
    checked for its schema, its sequence number and a known verdict);
    ``unreadable`` lists the runs whose record is missing or invalid; ``best``
    is the best-snapshot record when it is well formed, else ``None``. Links
    are never followed and every read is bounded."""

    root = Path(evidence_dir)
    verdicts: dict[str, int] = {}
    unreadable: list[str] = []
    runs = 0
    seqs: list[str] = []
    info = _lstat_or_none(root)
    if info is not None and stat.S_ISDIR(info.st_mode):
        for name in sorted(os.listdir(root)):
            entry = _lstat_or_none(root / name)
            if entry is not None and _SEQ_NAME.match(name) and stat.S_ISDIR(entry.st_mode):
                seqs.append(name)
    for seq in sorted(seqs, key=int):
        runs += 1
        record = _evidence_json(root / seq / "outcome.json")
        verdict = None if record is None else record.get("verdict")
        if (
            record is None
            or record.get("schema") != GATE_EVIDENCE_SCHEMA
            or record.get("seq") != seq
            or verdict not in EVIDENCE_VERDICTS
        ):
            unreadable.append(seq)
            continue
        verdicts[str(verdict)] = verdicts.get(str(verdict), 0) + 1
    return {
        "runs": runs,
        "verdicts": dict(sorted(verdicts.items())),
        "unreadable": unreadable,
        "best": _best_record(root),
    }


# ---------- the runner protocol ----------


def _emit(stdout: Any, *, values: dict[str, float], raw_output: str, verdict: str, started: float) -> None:
    payload = {
        "values": values,
        "wall_seconds": time.monotonic() - started,
        "raw_output": raw_output,
        "programbench_verdict": verdict,
    }
    stdout.write(json.dumps(payload, sort_keys=True))
    stdout.write("\n")
    stdout.flush()


def _emit_unavailable(stdout: Any, flag: str, detail: str, started: float) -> int:
    _emit(
        stdout,
        values=_unavailable_values(flag),
        raw_output=_unavailable_text(detail),
        verdict=VERDICT_UNAVAILABLE,
        started=started,
    )
    return 2


def _read_config(stdin: Any) -> dict[str, Any]:
    raw = stdin.read()
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8")
    config = json.loads(raw)
    if type(config) is not dict:
        raise ValueError("BenchConfig must be an object")
    parameters = config.get("parameters")
    if type(parameters) is not dict:
        raise ValueError("BenchConfig parameters must be an object")
    return parameters


def main(
    stdin: Any = None,
    stdout: Any = None,
    *,
    profile: ContainerExecProfile,
    containers: GateContainers | None = None,
) -> int:
    """Read BenchConfig JSON on ``stdin``, run the gate on the workspace in
    the working directory, write one KPI JSON object on ``stdout`` and return
    the exit code (module docstring). Writes nothing to stderr."""

    started = time.monotonic()
    stdin_obj = stdin if stdin is not None else sys.stdin
    stdout_obj = stdout if stdout is not None else sys.stdout
    try:
        parameters = _read_config(stdin_obj)
    except (OSError, RecursionError, TypeError, UnicodeError, ValueError) as exc:
        return _emit_unavailable(
            stdout_obj, FLAG_PROTOCOL, f"BenchConfig stdin is not usable: {type(exc).__name__}", started
        )
    role = parameters.get("role", "dev_verify")
    if role not in ("dev_verify", "verify"):
        return _emit_unavailable(
            stdout_obj, FLAG_PROTOCOL, f"unsupported runner role {quote_untrusted(str(role), 60)}", started
        )
    if profile != PROGRAMBENCH_EXEC_PROFILE:
        name = getattr(profile, "name", type(profile).__name__)
        return _emit_unavailable(
            stdout_obj,
            FLAG_CONFIGURATION,
            f"profile {quote_untrusted(str(name), 80)} is not the ProgramBench gate profile",
            started,
        )
    try:
        params = parse_gate_input(parameters, profile)
    except GateInputError as exc:
        flag = FLAG_CONFIGURATION if isinstance(exc, GateDestinationRefused) else FLAG_PROTOCOL
        return _emit_unavailable(stdout_obj, flag, f"gate input refused: {exc}"[:2000], started)
    try:
        workspace = Path.cwd()
        outcome = run_gate(
            params,
            workspace,
            profile=profile,
            containers=containers if containers is not None else DockerGateContainers(profile),
            now=time.monotonic,
        )
    except Exception as exc:  # noqa: BLE001 - a gate never ends without its KPI line
        return _emit_unavailable(
            stdout_obj, FLAG_HOST, f"the gate failed: {type(exc).__name__}", started
        )
    _emit(
        stdout_obj,
        values=outcome.values,
        raw_output=outcome.raw_output,
        verdict=outcome.verdict,
        started=started,
    )
    return outcome.returncode


__all__ = [
    "BEST_RECORD_NAME",
    "BUILD_COMMAND",
    "CLEAR_TMP_COMMAND",
    "DIFF_REPORT_NAME",
    "DockerGateContainers",
    "EVIDENCE_KIND_BATCH",
    "EVIDENCE_KIND_OTHER",
    "EVIDENCE_KIND_RECORD",
    "EVIDENCE_KIND_REPORT",
    "EVIDENCE_REPORT_NAMES",
    "EVIDENCE_VERDICTS",
    "EvidenceFile",
    "GATE_INPUT_SCHEMA",
    "GATE_RUNNER_MODULE",
    "GateContainers",
    "GateDestinationRefused",
    "GateFilesRefused",
    "GateInput",
    "GateInputError",
    "GateOutcome",
    "GateUnavailable",
    "MAX_EVIDENCE_ENTRIES",
    "ReferenceRound",
    "evidence_copy_order",
    "evidence_summary",
    "main",
    "parse_gate_input",
    "restore_gate_files",
    "run_gate",
]
