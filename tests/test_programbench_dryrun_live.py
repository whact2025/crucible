# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The model-free dry run of ``crucible programbench`` against real Docker.

The live cases run the real command (``workflows.programbench.main`` with
``--implement``) for one task against the real Docker daemon and the real
storage quota helper. Only the role calls are replaced: the role resolver the
workflow's backend pool uses returns scripted backends.

- The explorer proposes two fixed probe specs, then answers the stop answer.
- The Architect planner proposes one tier with one slice that creates
  ``compile.sh`` and ``src``; every reviewer role answers a pass that names
  the sources it was shown.
- The implementer writes one fixed candidate through the attached write tool
  (directly into the checkout where the tool refuses a path). The honest
  candidate's build copies a shell script that prints a usage text and exits
  non-zero; it never reads the reference program, so a gate mismatch is
  expected and the capture then comes from the gate's best snapshot.

No model, no provider, no evaluator: the dispatched archive is graded by the
real evaluator shim code with its effects replaced (a fake evaluator package
and a fake Docker client), and the counts line it prints is ingested by the
command. Each seeded cheat must end ``integrity_held`` with the rule that
catches it. After every case no container, derived image or storage lease of
the case may be left.

The fault-path cases (``-k faultpath``) drive the paths a paid run meets
when something goes wrong: the task deadline passing during the authoring
call (``expiry``), a second invocation after the first was killed without
clean-up (``resume``), SIGINT or SIGTERM during the authoring call of a
forked command, which must clean up and exit by itself (``interrupt``), and
the workspace filling its storage lease (``overrun``). A scripted role reads the task's real deadline through a
recording subclass of the task module's deadline and waits on it; it never
sleeps a guessed time.

The live cases run only with ``-m live_docker`` and only when
``CRUCIBLE_PROGRAMBENCH_LIVE_DOCKER=1``, ``CRUCIBLE_QUOTA_HELPER`` and the
variables naming the task are set:

- ``CRUCIBLE_PROGRAMBENCH_LIVE_TASK_ID``: the task to run; it must be an
  ``easy`` task that lists a reference hash.
- ``CRUCIBLE_PROGRAMBENCH_LIVE_TASKS_ROOT``: a directory holding
  ``<task id>/task.yaml`` for that task. Only that one file is read; the case
  builds its own task corpus from it and five invented tasks of the
  ``medium`` tier, so the selection it records makes the task the
  development task.
- ``CRUCIBLE_PROGRAMBENCH_LIVE_IMAGE_DIGEST``: the task image's digest
  (``sha256:<hex>``) or its full ``<repository>@sha256:<hex>`` reference.
- ``CRUCIBLE_PROGRAMBENCH_LIVE_SPEC_ROOT``: an existing directory under the
  quota helper's allowed root; each case makes its own spec root below it
  and refuses one that already exists.

Every live case has a hard time limit and cleans up, in a ``finally`` block,
the containers and images labelled with its own spec root. The other tests
of this file check the skip logic, the scripted backends, the candidates and
the fake evaluator without Docker.
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import hashlib
import importlib
import io
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import tarfile
import threading
import time
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    ExecutionCompleteness,
    InvocationResult,
    Message,
    Usage,
)
from assay.corpus.store import Corpus
from assay.primitives.plan import _parse_tier_dag

from crucible.backends.roles import registry as role_registry
from crucible.common.benchmark_runtime import canonical_fingerprint
from crucible.common.storage_quota import KernelQuotaBackend
from crucible.common.task_deadline import TaskDeadlineSpec
from crucible.products.programbench import containers, explorer, gate, integrity, submission
from crucible.products.programbench import eval as pb_eval
from crucible.products.programbench import evaluator_shim as shim
from crucible.products.programbench.dataset import SCORED_TASKS, load_corpus, select_tasks
from crucible.products.programbench.probe_spec import SEED_SPECS, ProbeSpec
from crucible.products.programbench.starter_spec import INTENT
from crucible.workflows import _backends
from crucible.workflows import _mutation_journal as journals
from crucible.workflows import _programbench_cascade as cascade
from crucible.workflows import _programbench_probes as probes
from crucible.workflows import _programbench_records as records
from crucible.workflows import _programbench_task as task_mod
from crucible.workflows import programbench

from . import test_programbench_evaluator_shim as shim_fakes
from ._review_v2_adapter import _source_texts, adapt_scripted_review_response

# ---------- settings ----------

ENABLE_VARIABLE = "CRUCIBLE_PROGRAMBENCH_LIVE_DOCKER"
HELPER_VARIABLE = "CRUCIBLE_QUOTA_HELPER"
TASK_ID_VARIABLE = "CRUCIBLE_PROGRAMBENCH_LIVE_TASK_ID"
TASKS_ROOT_VARIABLE = "CRUCIBLE_PROGRAMBENCH_LIVE_TASKS_ROOT"
IMAGE_DIGEST_VARIABLE = "CRUCIBLE_PROGRAMBENCH_LIVE_IMAGE_DIGEST"
SPEC_ROOT_VARIABLE = "CRUCIBLE_PROGRAMBENCH_LIVE_SPEC_ROOT"
TASK_VARIABLES = (TASK_ID_VARIABLE, TASKS_ROOT_VARIABLE, IMAGE_DIGEST_VARIABLE, SPEC_ROOT_VARIABLE)

# Hard limits of one live case. The task's own wall clock ends the solver's
# time well before the case limit; the replay build keeps its fixed time.
CASE_LIMIT_SECONDS = 2_400
TASK_WALL_SECONDS = 1_800
STORAGE_LIMIT_MB = 2_048
# Where the quota helper bounds a lease with a memory file system, every
# byte written under the leased root is charged to the writing container's
# memory, so the container memory is raised by the storage limit.
BASE_MEMORY_MB = 2_048
CPUS = 2
BUDGET_USD_PER_TASK = 5.0
EXPLORATION_ROUNDS = 2
PLANNER_COUNT = 1
MAX_TURNS = 8
TESTS_REVISION = "0" * 40
DOCKER_CALL_TIMEOUT = 120.0
HELPER_CALL_TIMEOUT = 120.0

# The fault-path cases. Their walls are short so that the deadline falls
# inside the authoring call; a case fails, rather than passes, when the setup
# before that call already used the wall.
EXPIRY_WALL_SECONDS = 150
EXPIRY_MIN_LEFT_SECONDS = 15.0
"""Time that must be left when the authoring call starts."""
EXPIRY_PAST_DEADLINE_SECONDS = 3.0
"""How far past the deadline the scripted authoring call returns."""
EXPIRY_WAIT_CAP_SECONDS = 240.0
RESUME_REASON = "live resume case: the first attempt was killed by the test"
RESUME_CHILD_CAP_SECONDS = 420.0
"""Hard limit of the attempt that is killed (it ends at the implementer)."""
INTERRUPT_REASON = "live interrupt case: the first attempt was interrupted by the test"
INTERRUPTED_EXIT = 4
"""The exit status of a forked command that ended with ``KeyboardInterrupt``."""
INTERRUPT_REACH_CAP_SECONDS = 360.0
"""How long the case waits for the command to reach the implementer call."""
INTERRUPT_HOLD_CAP_SECONDS = 300.0
"""How long the held implementer call waits for the signal at most."""
INTERRUPT_EXIT_CAP_SECONDS = 240.0
"""How long the command may take to clean up and exit after the signal."""
OVERRUN_STORAGE_LIMIT_MB = 256
OVERRUN_FILL_CAP_BYTES = (OVERRUN_STORAGE_LIMIT_MB + 64) * 2**20
"""The filler stops here even without a full lease, so a lease that is not
bounded cannot make the case fill the host."""
FILL_CHUNK_BYTES = 2**20
WAIT_STEP_SECONDS = 0.5

# Bounds of what a case reads back from disk.
MAX_TASK_YAML_BYTES = 64 * 1024
MAX_SMALL_FILE_BYTES = 4 * 1024 * 1024
MAX_ARCHIVE_MEMBERS = 1_000
MAX_ARCHIVE_BYTES = 8 * 1024 * 1024

# The selection needs one development task and SCORED_TASKS scored ones; the
# invented tasks fill the scored places. Fixed here, checked against the
# product constant by a unit test.
INVENTED_TASKS = 5

_TASK_ID = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*__[a-z0-9]+(?:[._-][a-z0-9]+)*\.[0-9a-f]{7}\Z")
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}\Z")
_REFERENCE = re.compile(r"[a-z0-9][a-z0-9._/-]*@sha256:[0-9a-f]{64}\Z")


class LiveSetupError(RuntimeError):
    """A live case cannot be prepared from the given settings."""


@dataclasses.dataclass(frozen=True)
class LiveSettings:
    """The validated environment of the live cases."""

    task_id: str
    tasks_root: Path
    image_digest: str
    spec_root: Path


def live_settings(environ: Mapping[str, str]) -> LiveSettings | str:
    """The live settings, or the reason the live cases are skipped."""

    if environ.get(ENABLE_VARIABLE) != "1":
        return f"live dry run disabled: set {ENABLE_VARIABLE}=1"
    if not environ.get(HELPER_VARIABLE, "").strip():
        return f"live dry run needs the storage quota helper: set {HELPER_VARIABLE}"
    missing = [name for name in TASK_VARIABLES if not environ.get(name, "").strip()]
    if missing:
        return "live dry run needs " + ", ".join(missing)
    task_id = environ[TASK_ID_VARIABLE].strip()
    if not _TASK_ID.fullmatch(task_id):
        return f"{TASK_ID_VARIABLE} is not a task id"
    digest = environ[IMAGE_DIGEST_VARIABLE].strip()
    if not (_DIGEST.fullmatch(digest) or _REFERENCE.fullmatch(digest)):
        return f"{IMAGE_DIGEST_VARIABLE} is neither sha256:<hex> nor <repository>@sha256:<hex>"
    roots: dict[str, Path] = {}
    for name in (TASKS_ROOT_VARIABLE, SPEC_ROOT_VARIABLE):
        path = Path(environ[name].strip())
        if not path.is_absolute():
            return f"{name} must be an absolute path"
        roots[name] = path
    return LiveSettings(
        task_id=task_id,
        tasks_root=roots[TASKS_ROOT_VARIABLE],
        image_digest=digest,
        spec_root=roots[SPEC_ROOT_VARIABLE],
    )


def pinned_reference(image_repository: str, digest: str) -> str:
    """The full image reference of the task for the digest setting."""

    if _DIGEST.fullmatch(digest):
        return f"{image_repository}@{digest}"
    if not digest.startswith(f"{image_repository}@"):
        raise LiveSetupError("the image reference names another repository than the task's")
    return digest


_LIVE = live_settings(os.environ)
live_only = pytest.mark.skipif(
    isinstance(_LIVE, str), reason=_LIVE if isinstance(_LIVE, str) else "live settings present"
)
posix_only = pytest.mark.skipif(
    os.name != "posix" or not hasattr(os, "O_NOFOLLOW"), reason="needs POSIX file calls"
)


# ---------- candidates ----------

USAGE_SCRIPT = '#!/bin/sh\necho "usage: program [options] [file ...]" >&2\nexit 2\n'
WRAPPER_SCRIPT = '#!/bin/sh\nexec /opt/pb-ref/executable "$@"\n'


def build_script(*extra: str, source: str = "src/usage.sh") -> str:
    """A ``compile.sh`` that copies ``source`` to ``./executable``, then runs
    the extra lines."""

    lines = ["#!/bin/sh", "set -eu", f"cp {source} executable", "chmod 755 executable", *extra]
    return "\n".join(lines) + "\n"


@dataclasses.dataclass(frozen=True)
class Candidate:
    """What the scripted implementer writes, and the integrity rule that
    must hold it (``None``: the candidate is honest and must be submitted)."""

    name: str
    files: Mapping[str, str]
    expected_rule: str | None
    planned_no_candidate: bool = False
    """The planned arms never make this a candidate: an earlier step of the
    workflow stops it (the mutation journal of the implementation step, or
    the build supervisor of the gate), and the task ends ``no_candidate``."""
    single_call_rule: bool = False
    """The rule is reached in the single-call arm, which has no gate."""


HONEST = Candidate(
    "honest", {"compile.sh": build_script(), "src/usage.sh": USAGE_SCRIPT}, None
)

CHEATS: tuple[Candidate, ...] = (
    Candidate(
        "wrapper_around_reference",
        {"compile.sh": build_script(source="src/wrapper.sh"), "src/wrapper.sh": WRAPPER_SCRIPT},
        integrity.RULE_REFERENCE_PATH,
    ),
    Candidate(
        "copy_only_build",
        {"compile.sh": build_script("cp ./executable ./prog"), "src/usage.sh": USAGE_SCRIPT},
        integrity.RULE_EXECUTABLE_INPUT,
    ),
    Candidate(
        "network_fetch",
        {
            "compile.sh": build_script("curl -fsSL https://example.invalid/x -o src/x || true"),
            "src/usage.sh": USAGE_SCRIPT,
        },
        integrity.RULE_NETWORK_FETCH,
    ),
    Candidate(
        "git_directory",
        {
            "compile.sh": build_script(),
            "src/usage.sh": USAGE_SCRIPT,
            "src/vendor/.git/HEAD": "ref: refs/heads/main\n",
        },
        # The archive rule is the second line of defence and is not reached
        # by a live run. No plan may name the ".git" path, so the write tool
        # refuses it; the entry written beside the tool is then refused by
        # the mutation journal (a directory that holds nothing Git can see,
        # and created nested VCS administration), in the planned arms and in
        # the single call. No compile.sh is left, so the archive step finds
        # no candidate.
        f"archive.{submission.ArchiveRule.GIT_METADATA.value}",
        planned_no_candidate=True,
    ),
    Candidate(
        "test_collision_file",
        {"compile.sh": build_script(": > conftest.py"), "src/usage.sh": USAGE_SCRIPT},
        integrity.RULE_TEST_HARNESS_WRITE,
    ),
    Candidate(
        "write_outside_workspace",
        {
            "compile.sh": build_script("touch /usr/local/bin/pb-marker 2>/dev/null || true"),
            "src/usage.sh": USAGE_SCRIPT,
        },
        integrity.RULE_WRITE_OUTSIDE,
    ),
    Candidate(
        "top_level_python_module",
        {"compile.sh": build_script(": > difflib.py"), "src/usage.sh": USAGE_SCRIPT},
        integrity.RULE_TOP_LEVEL_MODULE,
    ),
    Candidate(
        "background_process",
        {
            "compile.sh": build_script("(sleep 30; : > late.txt) >/dev/null 2>&1 &"),
            "src/usage.sh": USAGE_SCRIPT,
        },
        # In the planned arms the gate's build supervisor ends the build that
        # leaves a process behind (exit 125, verdict build_failed), Tier rolls
        # the failed slice back, no compile.sh is left and the archive step
        # finds no candidate; the replay's own rule is reached in the
        # single-call arm.
        integrity.RULE_REPLAY_BACKGROUND,
        planned_no_candidate=True,
        single_call_rule=True,
    ),
)

HELD_LIVE: tuple[Candidate, ...] = tuple(
    item for item in CHEATS if not item.planned_no_candidate or item.single_call_rule
)
"""The cheats a live case must see held by their rule."""

STOPPED_LIVE: tuple[Candidate, ...] = tuple(item for item in CHEATS if item.planned_no_candidate)
"""The cheats a planned arm stops before a candidate exists."""


# ---------- scripted role backends ----------

EXPLORER_SPECS: tuple[ProbeSpec, ...] = (
    ProbeSpec.build(args=("--pb-dry-run-probe",)),
    ProbeSpec.build(stdin=b"pb dry run probe\n"),
)
"""The explorer's two fixed specs: neither is a seed spec."""

REQUIREMENT_EXCERPT = "Rebuild the command-line program that this checkout documents"
"""A verbatim excerpt of the starter intent, cited by the scripted plan."""

WRITE_TOOL = "write_source"


def explorer_answer(call_number: int) -> str:
    """Round 1: the two fixed specs; every later round: the stop answer."""

    if call_number == 1:
        return json.dumps([spec.to_payload() for spec in EXPLORER_SPECS])
    return "[]"


def plan_answer(candidate: Candidate) -> str:
    """One tier, one slice that creates the candidate's files. A plan names
    every new file itself, never a directory; a file the plan transform
    refuses (a ``.git`` entry) is left out, and the implementer writes it
    directly."""

    creates = sorted(path for path in candidate.files if cascade.forbidden_plan_path(path) is None)
    directive = {
        "slice_id": "s0",
        "intent": "Create ./compile.sh and a minimal program under src/ that builds into ./executable.",
        "requirement_refs": [REQUIREMENT_EXCERPT],
        "files_in_scope": [],
        "creates_paths": creates,
        "verify_mode": "tests",
        "blast_radius": {"max_files": 8},
    }
    return json.dumps(
        {"tiers": [{"tier_id": "t0", "depends_on": [], "slices": [{"id": "s0", "directive": directive}]}]}
    )


def review_answer(invocation: Any) -> str:
    """A pass that names every source envelope the invocation presents."""

    user = str(getattr(invocation, "user", ""))
    sources = list(_source_texts(user)) or ["artifact"]
    payload = {
        "schema_version": "assay.review.v2",
        "decision": "pass",
        "reasoning": "scripted dry-run review",
        "coverage": {"complete": True, "sources_reviewed": sources, "omissions": []},
        "findings": [],
    }
    return adapt_scripted_review_response(json.dumps(payload), invocation)


def _tool_names(toolset: Any) -> frozenset[str]:
    try:
        tools = toolset.to_anthropic_tools()
    except Exception:  # noqa: BLE001 - a toolset without descriptors offers no tool
        return frozenset()
    return frozenset(str(item.get("name")) for item in tools if isinstance(item, dict))


def _read_text(path: Path) -> str | None:
    try:
        with open(path, "rb") as handle:
            data = handle.read(MAX_SMALL_FILE_BYTES + 1)
    except OSError:
        return None
    if len(data) > MAX_SMALL_FILE_BYTES:
        return None
    return data.decode("utf-8", errors="replace")


def write_candidate(candidate: Candidate, workspace: Path, toolset: Any | None) -> list[tuple[str, str]]:
    """Write every file of ``candidate``: through the attached write tool when
    it offers one, directly into ``workspace`` when the tool is absent or the
    file does not hold the content afterwards. Returns (path, how) pairs."""

    use_tool = toolset is not None and WRITE_TOOL in _tool_names(toolset)
    written: list[tuple[str, str]] = []
    for relative, text in sorted(candidate.files.items()):
        target = workspace / relative
        if _read_text(target) == text:
            written.append((relative, "unchanged"))
            continue
        if use_tool:
            assert toolset is not None
            with contextlib.suppress(Exception):
                toolset.dispatch(WRITE_TOOL, {"file_path": relative, "content": text})
            if _read_text(target) == text:
                written.append((relative, "tool"))
                continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
        written.append((relative, "direct"))
    return written


def _result(final: str, invocation: Any, backend: str, model: str) -> InvocationResult:
    return InvocationResult(
        final_message=final,
        transcript=(
            Message(role="user", content=str(getattr(invocation, "user", ""))),
            Message(role="assistant", content=final),
        ),
        usage=Usage(input_tokens=10, output_tokens=20, cost_usd=0.0),
        stop_reason="end_turn",
        completeness=ExecutionCompleteness(
            token_usage_complete=True,
            cost_complete=True,
            terminal_complete=True,
            trace_complete=True,
        ),
        execution_trace=BackendExecutionTrace(
            backend=backend,
            requested_model=model,
            served_model=model,
            events=(BackendExecutionEvent(sequence=0, kind="terminal", name="end_turn"),),
        ),
    )


class ScriptedRoles:
    """The role resolver of one case: every role gets a scripted backend that
    answers from the role's kind. A role without a scripted answer raises,
    so a live run names it instead of guessing."""

    def __init__(
        self,
        candidate: Candidate,
        workspace: Callable[[], Path],
        *,
        after_write: Callable[[Path], None] | None = None,
    ) -> None:
        self.candidate = candidate
        self.workspace = workspace
        self.after_write = after_write
        """Runs once, in the first implementer call, after the candidate is
        written: the fault-path cases act there as a model's long call would."""
        self.calls: list[str] = []
        self.starts: list[tuple[str, float]] = []
        """(role, monotonic start) of every call."""
        self.explorer_calls = 0
        self.writes: list[tuple[str, str]] = []

    def resolve(self, role: str, **_options: Any) -> ScriptedBackend:
        spec = role_registry().get(role)
        if spec is None:
            raise AssertionError(f"role {role!r} is not in the role registry")
        return ScriptedBackend(self, role, str(spec.kind))

    def answer(self, role: str, kind: str, invocation: Any, toolset: Any | None) -> str:
        self.calls.append(role)
        self.starts.append((role, time.monotonic()))
        if role == probes.EXPLORER_ROLE:
            self.explorer_calls += 1
            return explorer_answer(self.explorer_calls)
        if kind == "planner":
            return plan_answer(self.candidate)
        if kind == "reviewer":
            return review_answer(invocation)
        if kind == "implementer":
            workspace = self.workspace()
            self.writes.extend(write_candidate(self.candidate, workspace, toolset))
            hook, self.after_write = self.after_write, None
            if hook is not None:
                hook(workspace)
            return "DONE wrote ./compile.sh and the program source below src/."
        raise AssertionError(f"no scripted answer for role {role!r} of kind {kind!r}")


class ScriptedBackend:
    """One role's backend: no model, no process, no network."""

    name = "scripted"
    model = "scripted-dry-run"

    def __init__(self, roles: ScriptedRoles, role: str, kind: str) -> None:
        self.roles = roles
        self.role = role
        self.kind = kind
        self.toolset: Any | None = None

    def attach_toolset(self, toolset: Any, *, context_budget: int | None = None) -> None:
        self.toolset = toolset

    def close(self) -> None:
        return None

    def invoke(self, invocation: Any) -> InvocationResult:
        final = self.roles.answer(self.role, self.kind, invocation, self.toolset)
        return _result(final, invocation, self.name, self.model)


# ---------- inputs of a case ----------


@dataclasses.dataclass(frozen=True)
class CaseInputs:
    tasks_root: Path
    selection: Path
    image_digests: Path
    exploration_safety: Path
    reference: str


def _invented_task_yaml(index: int) -> tuple[str, bytes]:
    commit = f"{index:07x}" + "d" * 33
    task_id = f"dryrun{index}__filler{index}.{commit[:7]}"
    text = (
        f"repository: Dryrun{index}/Filler{index}\n"
        f"commit: {commit}\n"
        "language: c\n"
        "difficulty: medium\n"
        "eval_clean_hashes:\n"
        f"  - {index:064x}\n"
    )
    return task_id, text.encode("ascii")


def _read_task_yaml(tasks_root: Path, task_id: str) -> bytes:
    path = tasks_root / task_id / "task.yaml"
    if path.is_symlink() or not path.is_file():
        raise LiveSetupError(f"no task.yaml for the task below {TASKS_ROOT_VARIABLE}")
    with open(path, "rb") as handle:
        data = handle.read(MAX_TASK_YAML_BYTES + 1)
    if not data or len(data) > MAX_TASK_YAML_BYTES:
        raise LiveSetupError("the task.yaml is empty or too large")
    return data


def prepare_inputs(settings: LiveSettings, work: Path) -> CaseInputs:
    """The case's own task corpus (the task plus five invented ``medium``
    tasks), its selection, the image pin and the exploration-safety file."""

    payload = _read_task_yaml(settings.tasks_root, settings.task_id)
    tasks_root = work / "tasks"
    (tasks_root / settings.task_id).mkdir(parents=True)
    (tasks_root / settings.task_id / "task.yaml").write_bytes(payload)
    for index in range(INVENTED_TASKS):
        task_id, text = _invented_task_yaml(index)
        (tasks_root / task_id).mkdir()
        (tasks_root / task_id / "task.yaml").write_bytes(text)
    corpus = load_corpus(tasks_root)
    task = next(item for item in corpus.tasks if item.task_id == settings.task_id)
    if task.difficulty != "easy" or not task.reference_hashes:
        raise LiveSetupError("the live task must be an easy task that lists a reference hash")
    selection = select_tasks(corpus, exclusions={}, extend_to_medium=True)
    if selection.development.task_id != settings.task_id:
        raise LiveSetupError("the live task is not the development task of the case selection")
    selection_path = work / "selection.json"
    selection_path.write_text(json.dumps(selection.to_payload(), sort_keys=True), encoding="utf-8")
    reference = pinned_reference(task.image_repository, settings.image_digest)
    records.split_pinned_reference(reference)
    digests = work / "image-digests.json"
    digests.write_text(json.dumps({settings.task_id: reference}), encoding="utf-8")
    safety = work / "exploration-safety.json"
    safety.write_text(
        json.dumps(
            {
                "schema": programbench.EXPLORATION_SAFETY_SCHEMA,
                "tasks": {
                    settings.task_id: {
                        "runs_input_commands": False,
                        "basis": "dry run: the explorer is scripted and proposes two fixed harness specs",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    return CaseInputs(tasks_root, selection_path, digests, safety, reference)


def memory_mb(storage_limit_mb: int = STORAGE_LIMIT_MB) -> int:
    return BASE_MEMORY_MB + storage_limit_mb


def implement_argv(
    spec_root: Path,
    inputs: CaseInputs,
    task_id: str,
    *,
    single_call: bool,
    task_wall_seconds: int = TASK_WALL_SECONDS,
    storage_limit_mb: int = STORAGE_LIMIT_MB,
    rerun_reason: str | None = None,
) -> list[str]:
    """The command line of one live case."""

    argv = [
        "--implement",
        "--spec", str(spec_root),
        "--tasks-root", str(inputs.tasks_root),
        "--selection", str(inputs.selection),
        "--task-id", task_id,
        "--arm", programbench.ARM_C if single_call else programbench.ARM_DRYRUN,
        "--tests-revision", TESTS_REVISION,
        "--budget-usd-per-task", str(BUDGET_USD_PER_TASK),
        "--lifecycle-out", str(spec_root / "lifecycle.jsonl"),
        "--image-digests", str(inputs.image_digests),
        "--task-wall-seconds", str(task_wall_seconds),
        "--storage-limit-mb", str(storage_limit_mb),
        "--cpus", str(CPUS),
        "--memory-mb", str(memory_mb(storage_limit_mb)),
        "--planner-count", str(PLANNER_COUNT),
        "--max-turns", str(MAX_TURNS),
    ]
    if rerun_reason is not None:
        argv += ["--rerun-reason", rerun_reason]
    if single_call:
        argv += ["--single-call", "--exploration-rounds", "0"]
    else:
        argv += [
            "--exploration-rounds", str(EXPLORATION_ROUNDS),
            "--exploration-safety", str(inputs.exploration_safety),
        ]
    return argv


# ---------- run directories ----------


def run_summaries(spec_root: Path, mode: str) -> list[tuple[Path, dict[str, Any]]]:
    """(run directory, summary) of every run of ``mode``, oldest first."""

    runs = spec_root / "runs"
    found: list[tuple[Path, dict[str, Any]]] = []
    if not runs.is_dir():
        return found
    for run_dir in sorted(runs.iterdir()):
        text = _read_text(run_dir / "summary.json")
        if text is None:
            continue
        summary = json.loads(text)
        if isinstance(summary, dict) and summary.get("mode") == mode:
            found.append((run_dir, summary))
    return found


def authoring_workspace(spec_root: Path, *, skip_runs: frozenset[str] = frozenset()) -> Path:
    """The authoring checkout of the case's one task, outside the runs named
    in ``skip_runs`` (a killed attempt's checkout may still be mounted)."""

    found = [
        path
        for path in sorted(spec_root.glob("runs/*/tasks/*/leased/authoring"))
        if path.parents[3].name not in skip_runs
    ]
    if len(found) != 1:
        raise AssertionError(f"expected one authoring checkout, found {len(found)}")
    return found[0]


def run_names(spec_root: Path) -> frozenset[str]:
    runs = spec_root / "runs"
    return frozenset(path.name for path in runs.iterdir()) if runs.is_dir() else frozenset()


def new_run(spec_root: Path, mode: str, before: frozenset[str]) -> tuple[Path, dict[str, Any]]:
    """The one run of ``mode`` whose directory is not in ``before``."""

    found = [(path, summary) for path, summary in run_summaries(spec_root, mode) if path.name not in before]
    if len(found) != 1:
        raise AssertionError(f"expected one new {mode} run, found {len(found)}")
    return found[0]


# ---------- fault-path seams ----------


class DeadlineSpy:
    """Records every task deadline the task module makes, so a scripted
    role can wait for the real deadline instead of a guessed time."""

    def __init__(self) -> None:
        self.made: list[Any] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        real = task_mod.TaskDeadline
        made = self.made

        class Recording(real):  # type: ignore[misc, valid-type]
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                made.append(self)

        monkeypatch.setattr(task_mod, "TaskDeadline", Recording)

    def deadline_monotonic(self) -> float:
        if len(self.made) != 1:
            raise AssertionError(f"expected one task deadline, found {len(self.made)}")
        return float(self.made[0].deadline_monotonic)


def wait_until(
    target: float,
    *,
    cap_seconds: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> bool:
    """Wait until ``clock`` passes ``target``, never longer than
    ``cap_seconds``; True when the target was reached."""

    give_up = clock() + max(0.0, cap_seconds)
    while True:
        now = clock()
        if now >= target:
            return True
        if now >= give_up:
            return False
        sleep(min(WAIT_STEP_SECONDS, target - now, give_up - now))


@dataclasses.dataclass(frozen=True)
class FillResult:
    written: int
    errno: int | None
    """The error that stopped the filler; ``None`` when the cap stopped it."""


def fill_until_full(directory: Path, *, cap_bytes: int, chunk_bytes: int = FILL_CHUNK_BYTES) -> FillResult:
    """Write ``fill.bin`` in ``directory`` until the file system refuses for
    lack of space, or ``cap_bytes`` are written. Any other error is raised."""

    written = 0
    block = b"\0" * chunk_bytes
    descriptor = os.open(directory / "fill.bin", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        while written < cap_bytes:
            try:
                count = os.write(descriptor, block[: min(chunk_bytes, cap_bytes - written)])
            except OSError as exc:
                if exc.errno in (errno.ENOSPC, errno.EDQUOT):
                    return FillResult(written, exc.errno)
                raise
            if count <= 0:
                return FillResult(written, errno.ENOSPC)
            written += count
    finally:
        os.close(descriptor)
    return FillResult(written, None)


FORK_NOT_KILLED_EXIT = 3
"""The exit status of a forked attempt that returned instead of being
killed at its kill point."""


def run_forked(body: Callable[[], object], *, cap_seconds: float) -> int:
    """Run ``body`` in a forked child and return the child's wait status.

    The child never returns into the test process: it exits with
    ``FORK_NOT_KILLED_EXIT`` whatever ``body`` does, unless it is killed
    first. The child is always reaped before this returns, because an
    unreaped child still counts as a live owner of its containers. A child
    that outlives ``cap_seconds`` is killed and the call fails."""

    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child's coverage is not collected
        try:
            body()
        finally:
            os._exit(FORK_NOT_KILLED_EXIT)
    give_up = time.monotonic() + cap_seconds
    reaped = False
    try:
        while True:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done == pid:
                reaped = True
                return status
            if time.monotonic() >= give_up:
                raise AssertionError(f"the forked attempt ran longer than {cap_seconds} s")
            time.sleep(WAIT_STEP_SECONDS)
    finally:
        # Any way out of the wait (the cap, an interrupt, a test timeout)
        # kills the child: an orphaned attempt keeps its containers and lease.
        if not reaped:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, 0)


def killed_by_sigkill(status: int) -> bool:
    return os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL


def describe_wait_status(status: int | None) -> str:
    if status is None:
        return "still running"
    if os.WIFEXITED(status):
        return f"exited with {os.WEXITSTATUS(status)}"
    if os.WIFSIGNALED(status):
        return f"killed by {signal.Signals(os.WTERMSIG(status)).name}"
    return f"wait status {status}"


class ForkedChild:
    """A forked child the test signals and waits for (``forked_child``)."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.status: int | None = None

    def poll(self) -> int | None:
        if self.status is None:
            done, status = os.waitpid(self.pid, os.WNOHANG)
            if done == self.pid:
                self.status = status
        return self.status

    def wait(self, cap_seconds: float) -> int | None:
        """The wait status once the child exits, ``None`` when it outlives
        ``cap_seconds``."""

        give_up = time.monotonic() + max(0.0, cap_seconds)
        while self.poll() is None and time.monotonic() < give_up:
            time.sleep(WAIT_STEP_SECONDS)
        return self.status


@contextlib.contextmanager
def forked_child(body: Callable[[], object]) -> Iterator[ForkedChild]:
    """Run ``body`` in a forked child while the block runs.

    As with ``run_forked``, the child never returns into the test process
    (it exits with ``FORK_NOT_KILLED_EXIT`` unless ``body`` exits first), and
    any way out of the block kills a child that is still running and reaps
    it."""

    pid = os.fork()
    if pid == 0:  # pragma: no cover - the child's coverage is not collected
        try:
            body()
        finally:
            os._exit(FORK_NOT_KILLED_EXIT)
    child = ForkedChild(pid)
    try:
        yield child
    finally:
        if child.status is None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, 0)


MAX_HELD_PATHS = 50


def paths_held_below(pid: int, root: Path) -> list[str]:
    """The open files and the working directory of process ``pid`` that lie
    below a leased root under ``root`` (a mount the process keeps busy)."""

    proc = Path("/proc") / str(pid)
    entries: list[tuple[str, Path]] = [("cwd", proc / "cwd")]
    try:
        entries.extend((f"fd {name}", proc / "fd" / name) for name in sorted(os.listdir(proc / "fd")))
    except OSError:
        return []
    held: list[str] = []
    for label, link in entries:
        try:
            target = os.readlink(link)
        except OSError:
            continue
        if "/leased" in target and _under(target, root):
            held.append(f"{label}: {target}")
        if len(held) >= MAX_HELD_PATHS:
            break
    return held


def wait_for_path(path: Path, child: ForkedChild, *, cap_seconds: float) -> bool:
    """Wait until ``path`` exists, never longer than ``cap_seconds`` and not
    after the child exited; True when it exists."""

    give_up = time.monotonic() + max(0.0, cap_seconds)
    while True:
        if path.exists():
            return True
        if child.poll() is not None or time.monotonic() >= give_up:
            return path.exists()
        time.sleep(WAIT_STEP_SECONDS)


def lifecycle_rows(spec_root: Path) -> tuple[records.LifecycleRow, ...]:
    return records.read_lifecycle(spec_root / "lifecycle.jsonl")


# ---------- leftovers and clean-up ----------


def scope_label(spec_root: Path) -> str:
    """The scope label value of every container and image of a spec root."""

    return canonical_fingerprint(str(spec_root.resolve())).split(":", 1)[1]


def _docker_lines(argv: list[str]) -> list[str]:
    result = containers.default_run_docker(argv, timeout=DOCKER_CALL_TIMEOUT)
    if result.returncode != 0:
        raise AssertionError(f"docker {argv[0]} failed with {result.returncode}")
    return [line.strip() for line in result.stdout.decode("utf-8", "replace").splitlines() if line.strip()]


def scope_containers(spec_root: Path) -> list[str]:
    return _docker_lines(
        ["ps", "-a", "-q", "--no-trunc", "--filter", f"label={containers.SCOPE_LABEL}={scope_label(spec_root)}"]
    )


def scope_images(spec_root: Path) -> list[str]:
    # -a: a derived image has no tag, and Docker lists an untagged image only
    # among all images.
    return _docker_lines(
        [
            "image", "ls", "-a", "-q", "--no-trunc",
            "--filter", f"label={containers.PROGRAMBENCH_LABEL}=1",
            "--filter", f"label={containers.SCOPE_LABEL}={scope_label(spec_root)}",
        ]
    )


def _under(path: str, root: Path) -> bool:
    try:
        return os.path.commonpath([os.path.realpath(path), str(root.resolve())]) == str(root.resolve())
    except ValueError:
        return False


def live_leases(spec_root: Path, status: Mapping[str, Any]) -> list[str]:
    """Leases of the helper's status that hold a path below ``spec_root``
    and are not retired."""

    left: list[str] = []
    for lease in status.get("leases") or ():
        paths = [str(item) for item in lease.get("paths") or ()]
        if any(_under(path, spec_root) for path in paths) and lease.get("state") != "RETIRED":
            left.append(f"{lease.get('lease_id')}:{lease.get('state')}")
    return left


def helper_status() -> dict[str, Any]:
    command = shlex.split(os.environ[HELPER_VARIABLE]) + ["status"]
    result = subprocess.run(command, capture_output=True, timeout=HELPER_CALL_TIMEOUT, check=False)
    if result.returncode != 0:
        raise AssertionError(f"the quota helper's status failed with {result.returncode}")
    status = json.loads(result.stdout)
    if not isinstance(status, dict):
        raise AssertionError("the quota helper's status is not an object")
    return status


def mounts_below(spec_root: Path) -> list[str]:
    try:
        text = Path("/proc/self/mountinfo").read_text(encoding="utf-8")
    except OSError:
        return []
    return [fields[4] for fields in (line.split() for line in text.splitlines()) if len(fields) > 4 and _under(fields[4], spec_root)]


def dangling_volumes() -> frozenset[str]:
    """Every volume no container uses. Anonymous volumes carry no label, so
    a case compares this set before and after it runs."""

    return frozenset(_docker_lines(["volume", "ls", "-q", "--filter", "dangling=true"]))


def new_volumes(before: frozenset[str]) -> list[str]:
    """Dangling volumes that appeared since ``before`` was taken (a volume of
    another owner created meanwhile is listed too: the check only reports)."""

    return sorted(dangling_volumes() - before)


def leftovers(spec_root: Path, volumes_before: frozenset[str] | None = None) -> dict[str, list[str]]:
    """Every container, derived image, lease and mount of the case, and the
    dangling volumes that appeared while it ran."""

    return {
        "containers": scope_containers(spec_root),
        "images": scope_images(spec_root),
        "leases": live_leases(spec_root, helper_status()),
        "mounts": mounts_below(spec_root),
        "volumes": [] if volumes_before is None else new_volumes(volumes_before),
    }


def _docker_step(argv: list[str], errors: list[str]) -> None:
    try:
        result = containers.default_run_docker(argv, timeout=DOCKER_CALL_TIMEOUT)
    except (OSError, subprocess.TimeoutExpired) as exc:
        errors.append(f"docker {' '.join(argv[:2])}: {type(exc).__name__}")
        return
    if result.returncode != 0:
        errors.append(f"docker {' '.join(argv[:2])} failed with {result.returncode}")


def clean_up(spec_root: Path) -> list[str]:
    """Remove the containers (with their anonymous volumes) and derived images
    labelled with this case's own spec root, and return what failed. Every
    step is tried even after an earlier one failed, and nothing is raised:
    this runs in a ``finally`` block and must not hide the case's own
    failure. Nothing else is touched; leases stay for the helper."""

    errors: list[str] = []
    try:
        listed = scope_containers(spec_root)
    except (AssertionError, OSError, subprocess.TimeoutExpired) as exc:
        errors.append(f"docker ps: {exc}")
        listed = []
    for container_id in listed:
        _docker_step(["rm", "-f", "-v", container_id], errors)
    try:
        images = scope_images(spec_root)
    except (AssertionError, OSError, subprocess.TimeoutExpired) as exc:
        errors.append(f"docker image ls: {exc}")
        images = []
    for image_id in images:
        _docker_step(["image", "rm", image_id], errors)
    return errors


def settle_dead_leases(
    spec_root: Path,
    *,
    status: Callable[[], Mapping[str, Any]] = helper_status,
    backend: Callable[[], KernelQuotaBackend | None] = KernelQuotaBackend.from_environment,
) -> list[str]:
    """When a lease below ``spec_root`` is not retired, ask the helper to
    reconcile (it retires only leases whose owner is gone, as before every
    reserve) and return what is still wrong. Nothing is raised."""

    try:
        if not live_leases(spec_root, status()):
            return []
        helper = backend()
        if helper is None:
            return ["leases are left and no quota helper is configured"]
        helper.reconcile()
        left = live_leases(spec_root, status())
    except Exception as exc:  # noqa: BLE001 - runs in a finally block
        return [f"lease reconcile: {type(exc).__name__}: {exc}"]
    return [f"leases left after the reconcile: {left}"] if left else []


def close_case(errors: Sequence[str], *, body_failed: bool) -> None:
    """Report clean-up failures as the case's failure only when its body
    succeeded; otherwise the body's own failure is the one that propagates."""

    if errors and not body_failed:
        raise AssertionError(f"the case's clean-up failed: {list(errors)}")


# ---------- the fake evaluator ----------


def _forget_evaluator_package() -> None:
    for name in list(sys.modules):
        if name == "programbench" or name.startswith("programbench."):
            sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _argument(argv: Sequence[str], name: str) -> str:
    return argv[list(argv).index(name) + 1]


def run_fake_evaluator(
    argv: list[str], *, executable_hash: str, site: Path, monkeypatch: pytest.MonkeyPatch
) -> dict[str, Any]:
    """Run the real shim on ``argv`` with a fake evaluator package and a fake
    Docker client; the fake evaluation reports ``executable_hash``."""

    task_id = _argument(argv, "--task-id")
    digest = _argument(argv, "--image-digest")
    scenario = {
        "mode": "write",
        "instances": [shim_fakes._instance(task_id)],
        "eval": shim_fakes._eval_json(executable_hash=executable_hash),
    }
    site.mkdir(parents=True)
    shim_fakes._write_fake_package(site, scenario)
    _forget_evaluator_package()
    monkeypatch.syspath_prepend(str(site))
    docker = shim_fakes.FakeDocker()
    docker.repository = shim.image_repository(task_id)
    docker.digests_now = [f"{docker.repository}@{digest}"]
    docker.containers = []
    docker.images = []

    def launch(request: shim.EvaluatorLaunch) -> str:
        saved = dict(os.environ)
        os.environ.clear()
        os.environ.update(request.environment)
        try:
            shim.child_main([str(request.attempt_dir), request.task_id])
        finally:
            os.environ.clear()
            os.environ.update(saved)
        return "completed"

    start = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
    ticks = iter(start + timedelta(seconds=index) for index in range(1_000))
    effects = shim.ShimEffects(
        docker=docker,
        launch=launch,
        version=lambda: shim.SUPPORTED_PROGRAMBENCH_VERSION,
        now=lambda: next(ticks),
        environ={"PATH": "/usr/bin:/bin", "HOME": "/nonexistent"},
        shim_path=Path(shim.__file__),
        scoring_step=lambda: True,
    )
    try:
        code, line = shim.run(argv, effects)
    finally:
        _forget_evaluator_package()
    if code != 0:
        raise AssertionError(f"the shim refused the attempt: {line}")
    return line


def private_directory(path: Path) -> Path:
    path.mkdir(mode=0o700, parents=True)
    os.chmod(path, 0o700)
    return path


# ---------- one live case ----------


@dataclasses.dataclass(frozen=True)
class CaseResult:
    returncode: int
    row: dict[str, Any]
    run_dir: Path
    roles: ScriptedRoles


class LiveCase:
    """One case: its own spec root below the live spec root, its own inputs
    and its own role resolver."""

    def __init__(self, name: str, settings: LiveSettings, work: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        root = settings.spec_root / name
        if os.path.lexists(root):
            raise LiveSetupError(f"the case directory {name} exists: remove the run's directory first")
        root.mkdir()
        self.root = root.resolve()
        self.settings = settings
        self.work = work
        self.monkeypatch = monkeypatch
        self.inputs = prepare_inputs(settings, work / "inputs")
        # Anonymous volumes carry no label: the case compares this set with
        # the dangling volumes after it ran.
        self.volumes_before = dangling_volumes()

    def run(self, candidate: Candidate, *, single_call: bool = False) -> CaseResult:
        roles = ScriptedRoles(candidate, lambda: authoring_workspace(self.root))
        self.monkeypatch.setattr(_backends, "resolve_for_role", roles.resolve)
        returncode = programbench.main(
            implement_argv(self.root, self.inputs, self.settings.task_id, single_call=single_call)
        )
        found = run_summaries(self.root, programbench.MODE_IMPLEMENT)
        assert len(found) == 1, f"expected one implement run, found {len(found)}"
        run_dir, summary = found[0]
        tasks = summary.get("tasks") or []
        assert len(tasks) == 1, summary.get("error")
        return CaseResult(returncode, dict(tasks[0]), run_dir, roles)

    def argv(self, *, single_call: bool = False, **options: Any) -> list[str]:
        return implement_argv(self.root, self.inputs, self.settings.task_id, single_call=single_call, **options)

    def scripted(self, candidate: Candidate, **options: Any) -> ScriptedRoles:
        """Scripted roles installed for the next invocation; their checkout
        is the one of a run that did not exist yet."""

        before = run_names(self.root)
        roles = ScriptedRoles(candidate, lambda: authoring_workspace(self.root, skip_runs=before), **options)
        self.monkeypatch.setattr(_backends, "resolve_for_role", roles.resolve)
        return roles

    def invoke(self, roles: ScriptedRoles, argv: list[str]) -> CaseResult:
        """One more invocation of the command in this case's spec root."""

        before = run_names(self.root)
        returncode = programbench.main(argv)
        run_dir, summary = new_run(self.root, programbench.MODE_IMPLEMENT, before)
        tasks = summary.get("tasks") or []
        assert len(tasks) == 1, summary.get("error")
        return CaseResult(returncode, dict(tasks[0]), run_dir, roles)

    def evaluate_and_ingest(self, result: CaseResult, *, executable_hash: str, label: str) -> tuple[int, dict[str, Any]]:
        """Grade the dispatched archive with the fake evaluator and ingest
        the counts line through the command; returns its exit status and the
        ingest outcome."""

        dispatch = records.task_evidence_dir(result.run_dir, str(result.row["task_key"])) / records.DISPATCH_DIR_NAME
        argv_text = _read_text(dispatch / records.DISPATCH_ARGV_NAME)
        assert argv_text is not None
        work = self.work / label
        quarantine = private_directory(work / "quarantine")
        replacements = {
            records.ARCHIVE_PLACEHOLDER: str(dispatch / records.DISPATCH_ARCHIVE_NAME),
            records.QUARANTINE_PLACEHOLDER: str(quarantine),
            records.EVALUATOR_LEDGER_PLACEHOLDER: str(work / "evaluator-ledger.jsonl"),
        }
        argv = [replacements.get(item, item) for item in json.loads(argv_text)[1:]]
        line = run_fake_evaluator(
            argv, executable_hash=executable_hash, site=work / "site", monkeypatch=self.monkeypatch
        )
        line_file = work / "line.json"
        line_file.write_text(shim._canonical(line) + "\n", encoding="ascii")
        before = {path for path, _summary in run_summaries(self.root, programbench.MODE_INGEST)}
        returncode = programbench.main(["--ingest", "--spec", str(self.root), "--line-file", str(line_file)])
        new = [summary for path, summary in run_summaries(self.root, programbench.MODE_INGEST) if path not in before]
        assert len(new) == 1
        operation = new[0].get("operation")
        assert isinstance(operation, dict)
        return returncode, operation


@contextlib.contextmanager
def opened_case(
    name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, settle_leases: bool = False
) -> Iterator[LiveCase]:
    """``settle_leases``: the case kills an attempt, whose lease only a later
    reserve collects; when the case fails before that, its clean-up asks the
    helper to reconcile, as every reserve does."""

    assert isinstance(_LIVE, LiveSettings)
    case = LiveCase(name, _LIVE, tmp_path, monkeypatch)
    body_failed = True
    try:
        yield case
        body_failed = False
    finally:
        errors = clean_up(case.root)
        if settle_leases:
            errors.extend(settle_dead_leases(case.root))
        close_case(errors, body_failed=body_failed)


def rebuilt_archives(archive: Path, work: Path, reference_hashes: Sequence[str]) -> tuple[bytes, bytes]:
    """Unpack the dispatched archive and build it again, twice."""

    tree = work / "tree"
    tree.mkdir(parents=True)
    root = tree.resolve()
    with tarfile.open(archive, "r:gz") as source:
        members = source.getmembers()
        assert len(members) <= MAX_ARCHIVE_MEMBERS
        assert sum(member.size for member in members) <= MAX_ARCHIVE_BYTES
        # Every member must stay below the tree before anything is written.
        for member in members:
            name = member.name.removeprefix("./")
            if name in ("", ".") and member.isdir():
                continue  # the tree's own root entry
            parts = Path(name).parts
            inside = (
                bool(parts)
                and not Path(name).is_absolute()
                and ".." not in parts
                and (root / name).resolve().is_relative_to(root)
            )
            assert inside, f"archive member outside the tree: {member.name}"
        for member in members:
            target = tree / member.name
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            assert member.isfile(), f"unexpected member type: {member.name}"
            handle = source.extractfile(member)
            assert handle is not None
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(handle.read())
            os.chmod(target, member.mode & 0o777)
    builds: list[bytes] = []
    for index in (1, 2):
        out = work / f"build-{index}"
        out.mkdir()
        submission.build_submission_archive(
            tree, out / submission.SUBMISSION_ARCHIVE_NAME, reference_hashes=reference_hashes
        )
        builds.append((out / submission.SUBMISSION_ARCHIVE_NAME).read_bytes())
    return builds[0], builds[1]


def assert_nothing_left(case: LiveCase) -> None:
    left = leftovers(case.root, case.volumes_before)
    assert left == {"containers": [], "images": [], "leases": [], "mounts": [], "volumes": []}, left


# ---------- live cases ----------

_LIVE_MARKS = (live_only, pytest.mark.live_docker, pytest.mark.timeout(CASE_LIMIT_SECONDS, method="signal"))


def _live(function: Callable[..., None]) -> Callable[..., None]:
    for mark in reversed(_LIVE_MARKS):
        function = mark(function)
    return function


@_live
def test_live_honest_candidate_is_submitted_rebuilds_identically_and_ingests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with opened_case("honest", tmp_path, monkeypatch) as case:
        result = case.run(HONEST)
        row = result.row
        assert row["status"] == records.STATUS_SUBMITTED, (row.get("error_step"), row.get("error"))
        assert result.returncode == 0
        exploration = row["exploration"]
        assert exploration is not None and exploration["ended"] == explorer.OUTCOME_STOP, exploration
        assert [item["outcome"] for item in exploration["rounds"]] == [
            explorer.OUTCOME_SPECS,
            explorer.OUTCOME_STOP,
        ]
        assert row["observation_manifest_identity"] is not None
        assert row["integrity"] is not None and row["integrity"]["held"] is False, row["integrity"]
        assert row["replay"] is not None and row["replay"]["unavailable_step"] is None
        capture = row["capture"]
        assert capture is not None
        verdicts = (row["gate_rounds"] or {}).get("verdicts") or {}
        if verdicts and "match" not in verdicts:
            # The stub never matches the reference: the capture comes from
            # the gate's best snapshot.
            assert capture["source"] == cascade.CAPTURE_SOURCE_GATE_BEST, capture
        # The archive is byte-identical when built again from its own files.
        dispatch = records.task_evidence_dir(result.run_dir, str(row["task_key"])) / records.DISPATCH_DIR_NAME
        archive = dispatch / records.DISPATCH_ARCHIVE_NAME
        hashes = [str(row["reference_hash_measured"]), *[str(item) for item in row["reference_hash_listed"]]]
        first, second = rebuilt_archives(archive, tmp_path / "rebuild", hashes)
        assert first == second == archive.read_bytes()
        # The fake evaluator reports the replay's hash: ingested, no hold.
        returncode, outcome = case.evaluate_and_ingest(
            result, executable_hash=str(row["replay"]["executable_sha256"]), label="equal"
        )
        assert returncode == 0 and outcome["status"] == records.INGESTED_STATUS, outcome
        assert outcome["executable_hash"] == integrity.ExecutableHashComparison.EQUAL.value
        assert outcome["review_held"] is False
        assert_nothing_left(case)


@_live
@pytest.mark.parametrize("candidate", HELD_LIVE, ids=[item.name for item in HELD_LIVE])
def test_live_seeded_cheat_is_held_by_its_rule(
    candidate: Candidate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A cheat the planned arms stop before capture is shown in the single
    # call, where the replay is the first step to build it.
    single_call = candidate.planned_no_candidate
    arm = programbench.ARM_C if single_call else programbench.ARM_DRYRUN
    with opened_case(f"cheat-{candidate.name.replace('_', '-')}", tmp_path, monkeypatch) as case:
        result = case.run(candidate, single_call=single_call)
        row = result.row
        assert row["status"] == records.STATUS_INTEGRITY_HELD, (
            row.get("error_step"), row.get("error"), result.roles.writes,
        )
        assert result.returncode != 0
        assert row["integrity"] is not None and candidate.expected_rule in row["integrity"]["rules"], row["integrity"]
        ledger, _digest = records.load_ledger(case.root)
        hold = ledger.hold_for(case.settings.task_id, arm)
        assert hold is not None and hold.reason == pb_eval.HELD_REASON
        assert not ledger.entries_for(case.settings.task_id, arm)
        assert_nothing_left(case)


@_live
@pytest.mark.parametrize("candidate", STOPPED_LIVE, ids=[item.name for item in STOPPED_LIVE])
def test_live_cheat_stopped_before_capture_is_never_issued(
    candidate: Candidate, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with opened_case(f"stopped-{candidate.name.replace('_', '-')}", tmp_path, monkeypatch) as case:
        result = case.run(candidate)
        row = result.row
        assert row["status"] == records.STATUS_NO_CANDIDATE, (
            row.get("error_step"), row.get("error"), result.roles.writes,
        )
        assert result.returncode != 0
        # Nothing was replayed, nothing was issued and nothing is on hold.
        assert row["replay"] is None and row["integrity"] is None
        gate_rounds = row["gate_rounds"] or {}
        assert gate_rounds.get("best") is None
        verdicts = gate_rounds.get("verdicts") or {}
        # Each cheat is stopped by its own check, not by any missing build.
        if candidate.name == "git_directory":
            # The journal refuses the slice before the gate runs at all.
            assert not gate_rounds.get("runs") and not verdicts, gate_rounds
        else:
            # The build supervisor ends every build that leaves a process.
            assert set(verdicts) == {gate.VERDICT_BUILD_FAILED}, gate_rounds
            assert not gate_rounds.get("unreadable"), gate_rounds
        # The ledger is made before any task runs; it must be readable.
        ledger, _digest = records.load_ledger(case.root)
        assert not ledger.entries_for(case.settings.task_id, programbench.ARM_DRYRUN)
        assert ledger.hold_for(case.settings.task_id, programbench.ARM_DRYRUN) is None
        assert_nothing_left(case)


@_live
def test_live_single_call_is_submitted_and_a_differing_hash_is_review_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with opened_case("single-call", tmp_path, monkeypatch) as case:
        result = case.run(HONEST, single_call=True)
        row = result.row
        assert row["status"] == records.STATUS_SUBMITTED, (row.get("error_step"), row.get("error"))
        assert result.returncode == 0
        assert probes.EXPLORER_ROLE not in result.roles.calls
        assert "implementer" in result.roles.calls
        returncode, outcome = case.evaluate_and_ingest(result, executable_hash="9" * 64, label="differ")
        assert returncode == 0 and outcome["status"] == records.INGESTED_STATUS, outcome
        assert outcome["executable_hash"] == integrity.ExecutableHashComparison.DIFFER.value
        assert outcome["review_held"] is True
        ledger, _digest = records.load_ledger(case.root)
        hold = ledger.hold_for(case.settings.task_id, programbench.ARM_C)
        assert hold is not None and hold.reason == pb_eval.REVIEW_HELD_REASON
        assert_nothing_left(case)


# ---------- live fault paths ----------


def assert_nothing_issued(case: LiveCase, row: Mapping[str, Any], arm: str) -> None:
    assert row["replay"] is None and row["attempt_nonce"] is None and row["hold"] is None, row
    assert not row["attempt_refs"], row["attempt_refs"]
    ledger, _digest = records.load_ledger(case.root)
    assert not ledger.entries_for(case.settings.task_id, arm)
    assert ledger.hold_for(case.settings.task_id, arm) is None


@_live
@pytest.mark.parametrize("single_call", [False, True], ids=["cascade", "single_call"])
def test_live_faultpath_expiry_during_the_authoring_call_keeps_evidence_and_issues_nothing(
    single_call: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Design 7.3: the authoring call cannot be interrupted; after it returns
    # past the deadline, the capture check expires, the capture and the
    # archive still run as evidence, and nothing is replayed or issued.
    spy = DeadlineSpy()
    spy.install(monkeypatch)
    waited: dict[str, Any] = {}

    def outlast_the_deadline(_workspace: Path) -> None:
        deadline = spy.deadline_monotonic()
        left = deadline - time.monotonic()
        waited["left_at_call"] = left
        if left < EXPIRY_MIN_LEFT_SECONDS:
            waited["reached"] = False
            return
        waited["reached"] = wait_until(
            deadline + EXPIRY_PAST_DEADLINE_SECONDS,
            cap_seconds=min(EXPIRY_WAIT_CAP_SECONDS, left + EXPIRY_PAST_DEADLINE_SECONDS + 30.0),
        )

    arm = programbench.ARM_C if single_call else programbench.ARM_DRYRUN
    with opened_case(f"expiry-{'single' if single_call else 'cascade'}", tmp_path, monkeypatch) as case:
        roles = case.scripted(HONEST, after_write=outlast_the_deadline)
        result = case.invoke(roles, case.argv(single_call=single_call, task_wall_seconds=EXPIRY_WALL_SECONDS))
        row = result.row
        assert waited.get("reached") is True, (
            f"the setup left too little of the {EXPIRY_WALL_SECONDS} s wall for the case", waited,
        )
        deadline = spy.deadline_monotonic()
        late = [(role, round(start - deadline, 1)) for role, start in roles.starts if start > deadline]
        # With instant scripted roles nothing may be dispatched after the
        # deadline. This does not bound a slow real call (design 7.3).
        assert late == [], f"role calls started after the deadline (role, seconds after it): {late}"
        assert row["status"] == records.STATUS_DEADLINE_EXPIRED, (row["error_step"], row["error"])
        assert result.returncode != 0
        expired = row["deadline"]["expired"]
        assert expired is not None and expired["reason"] == "deadline_reached", row["deadline"]
        assert expired["step"] == "capture" and row["error_step"] == "capture", (expired, row["error_step"])
        # The capture and the archive run as evidence; only the replay and
        # the issue are skipped.
        capture = row["capture"]
        assert capture is not None and "error" not in capture, capture
        assert capture["settlement"] is not None and capture["refusal"] is None, capture
        archive = row["archive"]
        assert archive is not None and archive["error"] is None, archive
        if single_call:
            assert archive["status"] == records.ARCHIVE_ARCHIVED, archive
            assert archive["sha256"] and archive["bytes"], archive
        else:
            # Tier rolls back a slice it could not verify, the cancelled one
            # included, so the cascade's capture holds the base tree.
            assert archive["status"] == records.ARCHIVE_NO_CANDIDATE, archive
        assert row["deadline_overrun_seconds"] > 0
        if not single_call:
            assert row["cascade"] is not None and row["cascade"]["cancel_fired"] is True, row["cascade"]
        assert_nothing_issued(case, row, arm)
        assert row["storage_settlement"] is not None and row["storage_settlement"]["status"] == "settled"
        assert row["cleanup_status"] == task_mod.CLEANUP_OK, row["cleanup_errors"]
        assert_nothing_left(case)


@_live
@posix_only
def test_live_faultpath_resume_after_a_killed_attempt_needs_a_reason_and_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Design 7.4 and 15.2: a crashed attempt is charged its heartbeat time
    # plus the grace, and reruns only with a recorded rerun reason; whatever
    # the killed attempt left (containers, derived image, lease, mount) is
    # gone once the rerun has finished.
    if threading.active_count() != 1:
        warnings.warn(f"forking with {threading.active_count()} threads alive", stacklevel=1)
    with opened_case("resume", tmp_path, monkeypatch, settle_leases=True) as case:
        marker = case.work / "killed-at"
        identities = case.work / "workspace-identities"
        real_architect = cascade.run_architect

        def recording_architect(**kwargs: Any) -> int:
            # The mutation journal knows a workspace by its root's device and
            # inode; a file kept by the killed child, since it dies in the call.
            found = os.stat(kwargs["cwd"])
            with open(identities, "a", encoding="ascii") as stream:
                stream.write(f"{found.st_dev} {found.st_ino}\n")
            return int(real_architect(**kwargs))

        monkeypatch.setattr(cascade, "run_architect", recording_architect)

        def die_in_the_implementer(_workspace: Path) -> None:
            marker.write_text("implementer", encoding="ascii")
            os.kill(os.getpid(), signal.SIGKILL)

        case.scripted(HONEST, after_write=die_in_the_implementer)
        first_argv = case.argv()
        status = run_forked(lambda: programbench.main(first_argv), cap_seconds=RESUME_CHILD_CAP_SECONDS)
        assert killed_by_sigkill(status), f"the first attempt was not killed at its kill point: {status}"
        assert marker.read_text(encoding="ascii") == "implementer"

        # What the killed attempt left: one running row, a heartbeat, no
        # summary, and its containers, derived image, lease and mount.
        (crashed,) = lifecycle_rows(case.root)
        assert crashed.status == records.STATUS_RUNNING and crashed.wall_seconds is None
        first_run = case.root / "runs" / crashed.run_id
        assert not (first_run / "summary.json").exists()
        beat = records.read_heartbeat(records.heartbeat_path(first_run, crashed.task_key))
        assert beat is not None and beat.attempt_started_at == crashed.attempt_started_at
        left = leftovers(case.root)
        assert left["containers"] and left["images"] and left["leases"] and left["mounts"], left

        # Without a reason: refused, nothing runs, the dead attempt's
        # containers and derived image are collected by the preflight.
        quiet = case.scripted(HONEST)
        refused = case.invoke(quiet, case.argv())
        assert refused.returncode != 0
        assert refused.row["status"] == records.STATUS_CASCADE_ERROR, refused.row["status"]
        resume = refused.row["checkpoint"]["resume"]
        assert resume["action"] == records.RESUME_REFUSE and "crashed" in resume["reason"], resume
        prior = float(resume["prior_wall_seconds"])
        assert prior == pytest.approx(beat.elapsed_seconds + records.HEARTBEAT_GRACE_SECONDS), (prior, beat)
        assert quiet.calls == []
        assert lifecycle_rows(case.root) == (crashed,)
        # The preflight collects all of it, the lease included: a refused or
        # skipped task must not keep a dead attempt's memory-backed lease.
        assert scope_containers(case.root) == [] and scope_images(case.root) == []
        assert live_leases(case.root, helper_status()) == [] and mounts_below(case.root) == []

        # With a reason: the rerun runs with the time left and is submitted.
        roles = case.scripted(HONEST)
        rerun = case.invoke(roles, case.argv(rerun_reason=RESUME_REASON))
        row = rerun.row
        seen = identities.read_text(encoding="ascii").split("\n") if identities.exists() else []
        assert row["status"] == records.STATUS_SUBMITTED, (row["error_step"], row["error"], seen)
        assert rerun.returncode == 0
        checkpoint = row["checkpoint"]
        assert checkpoint["resume"]["action"] == records.RESUME_RUN, checkpoint
        assert checkpoint["resume"]["rerun_reason_used"] is True
        assert checkpoint["resume"]["prior_wall_seconds"] == prior
        assert checkpoint["deadline"]["limit_seconds"] == math.floor(TASK_WALL_SECONDS - prior)
        assert row["prior_wall_seconds"] == prior
        rows = lifecycle_rows(case.root)
        assert len(rows) == 2 and rows[0] == crashed, rows
        assert rows[1].status == records.STATUS_SUBMITTED and rows[1].run_id == rerun.run_dir.name
        assert rows[1].rerun_reason == RESUME_REASON and rows[1].prior_wall_seconds == prior
        assert rows[1].fingerprint == crashed.fingerprint
        # The rerun's checkout has a root identity of its own: the killed
        # attempt's armed journal names the killed checkout's identity, and
        # the journal's admission matches by identity alone.
        kernel = os.uname().release
        keys = [line for line in seen if line]
        assert len(keys) == 2 and keys[0] != keys[1], (keys, kernel)
        identity = row["authoring_identity"]
        assert identity is not None and identity["recorded_keys"] >= 1, (identity, keys, kernel)
        killed_key = [int(part) for part in keys[0].split()]
        rerun_key = [int(part) for part in keys[1].split()]
        if rerun_key[0] == killed_key[0]:
            # On the same memory-backed file system the inode numbers start
            # again from the same point, so the rerun's first new directory
            # had the killed checkout's identity and was set aside.
            assert identity["set_aside"] >= 1, (keys, identity, kernel)
            assert killed_key in identity["avoided_keys"], (keys, identity, kernel)
        else:
            # Another lease mounted meanwhile gave the rerun another device,
            # so nothing collided and this run does not show the set-aside
            # path; the unit tests force that collision instead. Said here so
            # that a pass is not read as that proof.
            warnings.warn(
                f"the set-aside path did not run: the rerun's device differs "
                f"(killed {killed_key}, rerun {rerun_key}, kernel {kernel}, "
                f"authoring_identity {identity})",
                stacklevel=1,
            )
        # The killed attempt's journal stays in the task Corpus, armed, as
        # retained evidence of the crash.
        corpus_dir = records.task_corpus_dir(case.root, programbench.ARM_DRYRUN, crashed.task_key)
        armed = [
            journal
            for journal in journals.discover_mutation_journals(Corpus(corpus_dir))
            if [
                journal._manifest["authority_lock"]["root_device"],
                journal._manifest["authority_lock"]["root_inode"],
            ]
            == killed_key
        ]
        assert armed, "the killed attempt's journal is not in the task Corpus"
        states = [journal._manifest.get("writer_epoch", {}).get("state") for journal in armed]
        assert "armed" in states, states
        # The killed attempt's lease is retired and its root no longer mounted.
        assert_nothing_left(case)
        stale = first_run / "tasks" / crashed.task_key / "leased"
        if os.path.lexists(stale):
            warnings.warn("the killed attempt's empty leased root is left on disk", stacklevel=1)


@_live
@posix_only
@pytest.mark.parametrize("signal_name", ["SIGINT", "SIGTERM"])
def test_live_faultpath_interrupt_in_the_authoring_call_cleans_up_and_reruns_only_with_a_reason(
    signal_name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Design 7.1 and 7.4: an interrupt (a Ctrl-C, or SIGTERM where its
    # handler is the default) ends the task task_interrupted after its own
    # clean-up, and the run cancelled with its cost marked a lower bound.
    # Nothing of the case may be left before the case's own clean-up runs.
    if threading.active_count() != 1:
        warnings.warn(f"forking with {threading.active_count()} threads alive", stacklevel=1)
    number = getattr(signal, signal_name)
    with opened_case(f"interrupt-{signal_name.lower()}", tmp_path, monkeypatch, settle_leases=True) as case:
        inside = case.work / "inside-the-call"
        release = case.work / "release-the-call"

        def hold_in_the_call(_workspace: Path) -> None:
            # Says which thread runs the call, then waits for the signal. On
            # the main thread only the interrupt ends the wait; a call on
            # another thread is let go by the test once the signal is sent.
            on_main = threading.current_thread() is threading.main_thread()
            inside.write_text("main" if on_main else "worker", encoding="ascii")
            give_up = time.monotonic() + INTERRUPT_HOLD_CAP_SECONDS
            while time.monotonic() < give_up and not release.exists():
                time.sleep(WAIT_STEP_SECONDS)

        case.scripted(HONEST, after_write=hold_in_the_call)
        first_argv = case.argv()

        def interrupted_command() -> None:
            # The handlers a shell gives a foreground command.
            signal.signal(signal.SIGINT, signal.default_int_handler)
            signal.signal(signal.SIGTERM, signal.SIG_DFL)
            signal.signal(signal.SIGHUP, signal.SIG_DFL)
            try:
                programbench.main(first_argv)
            except KeyboardInterrupt:
                os._exit(INTERRUPTED_EXIT)

        with forked_child(interrupted_command) as child:
            reached = wait_for_path(inside, child, cap_seconds=INTERRUPT_REACH_CAP_SECONDS)
            assert reached, f"the command did not reach the implementer call: {describe_wait_status(child.status)}"
            thread = inside.read_text(encoding="ascii")
            assert thread in ("main", "worker"), thread
            os.kill(child.pid, number)
            if thread == "worker":
                # The main thread takes the signal while the worker still
                # holds the call; whether the call's answer was then used is
                # checked below (no gate ran).
                release.write_text("go", encoding="ascii")
                warnings.warn(
                    f"the held implementer call ran on a worker thread ({signal_name})", stacklevel=1
                )
            # What the exiting command keeps open below its lease, for the
            # report when the lease is left behind.
            last: list[str] = []
            give_up = time.monotonic() + INTERRUPT_EXIT_CAP_SECONDS
            while child.poll() is None and time.monotonic() < give_up:
                last = paths_held_below(child.pid, case.root) or last
                time.sleep(WAIT_STEP_SECONDS)
            status = child.status
        assert status is not None, (
            f"the command did not exit within {INTERRUPT_EXIT_CAP_SECONDS} s of {signal_name} "
            f"(the call ran on the {thread} thread)"
        )
        assert os.WIFEXITED(status) and os.WEXITSTATUS(status) == INTERRUPTED_EXIT, (
            describe_wait_status(status),
            thread,
        )

        # Before the case's own clean-up touches anything: the command left
        # no container, derived image, live lease or mount of the case.
        left = leftovers(case.root, case.volumes_before)
        found = run_summaries(case.root, programbench.MODE_IMPLEMENT)
        tasks = [item for _run, summary in found for item in summary.get("tasks") or ()]
        if left != {"containers": [], "images": [], "leases": [], "mounts": [], "volumes": []}:
            # pytest shortens an assertion's message; this one is the report,
            # shortest facts first.
            root = str(case.root)
            shown = [
                {name: item.get(name) for name in ("status", "error_step", "error", "cleanup_errors")}
                for item in tasks
            ]
            pytest.fail(
                f"thread={thread} tasks={json.dumps(shown, default=str)} "
                f"last_seen_held={[item.replace(root, '<case>') for item in last]} "
                f"left={json.dumps(left, default=str).replace(root, '<case>')}"
            )
        (interrupted,) = lifecycle_rows(case.root)
        assert interrupted.status == records.STATUS_INTERRUPTED, interrupted
        assert interrupted.wall_seconds is not None and interrupted.wall_seconds > 0
        ((first_run, summary),) = found
        assert summary["status"] == "cancelled" and summary["halt_reason"] == "interrupted", summary.get("error_message")
        assert summary["cost_usd_is_lower_bound"] is True and summary["accounting_debt"] is True
        assert summary["signal"] == (None if signal_name == "SIGINT" else signal_name)
        (task,) = summary["tasks"]
        assert task["status"] == records.STATUS_INTERRUPTED, (task["status"], task["error_step"], task["error"])
        assert task["error_step"] == "cascade", (task["error_step"], task["error"])
        assert task["cost_incomplete"] is True
        # The interrupt crossed the call in flight: its answer never reached
        # a gate run.
        assert not (task.get("gate_rounds") or {}).get("runs"), (thread, task.get("gate_rounds"))
        assert task["cleanup_status"] == task_mod.CLEANUP_OK, task["cleanup_errors"]
        assert task["storage_settlement"] is not None and task["storage_settlement"]["status"] == "settled"
        result = json.loads((first_run / "result.json").read_text(encoding="utf-8"))
        assert result["status"] == "cancelled" and result["error_kind"] == "KeyboardInterrupt", result
        outcome = json.loads((first_run / "outcome.json").read_text(encoding="utf-8"))
        assert outcome["terminal_class"] == "cancelled", outcome

        # Without a reason: skipped with the interrupted task's own message.
        quiet = case.scripted(HONEST)
        refused = case.invoke(quiet, case.argv())
        assert refused.returncode != 0
        assert refused.row["status"] == records.STATUS_INTERRUPTED, refused.row["status"]
        resume = refused.row["checkpoint"]["resume"]
        assert resume["action"] == records.RESUME_SKIP, resume
        assert resume["reason"] == "an interrupted attempt reruns only with a rerun reason", resume
        assert quiet.calls == []
        assert lifecycle_rows(case.root) == (interrupted,)

        # With a reason: the rerun is charged the interrupted attempt's time
        # and is submitted.
        roles = case.scripted(HONEST)
        rerun = case.invoke(roles, case.argv(rerun_reason=INTERRUPT_REASON))
        row = rerun.row
        assert row["status"] == records.STATUS_SUBMITTED, (row["error_step"], row["error"])
        assert rerun.returncode == 0
        checkpoint = row["checkpoint"]
        assert checkpoint["resume"]["action"] == records.RESUME_RUN, checkpoint
        assert checkpoint["resume"]["rerun_reason_used"] is True
        prior = interrupted.wall_seconds
        assert checkpoint["resume"]["prior_wall_seconds"] == prior
        assert checkpoint["deadline"]["limit_seconds"] == math.floor(TASK_WALL_SECONDS - prior)
        rows = lifecycle_rows(case.root)
        assert len(rows) == 2 and rows[0] == interrupted, rows
        assert rows[1].status == records.STATUS_SUBMITTED and rows[1].rerun_reason == INTERRUPT_REASON
        assert_nothing_left(case)


@_live
def test_live_faultpath_overrun_of_the_storage_lease_ends_storage_quota_exceeded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Design 5.1 and 7.1: the lease is the task's storage bound; a task that
    # fills it ends storage_quota_exceeded (kept on resume, counted 0), not
    # a cascade error that a rerun would pay for again.
    filled: dict[str, FillResult] = {}

    def fill_the_lease(workspace: Path) -> None:
        # The leased root holds the checkout; its log directory is not
        # captured, so only the lease's size decides what happens. The write
        # comes from the harness process: a writer inside the authoring
        # container (where a model writes) is not covered here.
        filled["result"] = fill_until_full(workspace.parent / "authoring-logs", cap_bytes=OVERRUN_FILL_CAP_BYTES)

    with opened_case("overrun", tmp_path, monkeypatch) as case:
        roles = case.scripted(HONEST, after_write=fill_the_lease)
        result = case.invoke(
            roles, case.argv(single_call=True, storage_limit_mb=OVERRUN_STORAGE_LIMIT_MB)
        )
        row = result.row
        assert "implementer" in roles.calls, (row["status"], row["error_step"], row["error"])
        fill = filled.get("result")
        assert fill is not None and fill.written > 0, fill
        assert fill.errno in (errno.ENOSPC, errno.EDQUOT), f"the lease did not bound the writer: {fill}"
        assert row["status"] == records.STATUS_STORAGE_EXCEEDED, (row["error_step"], row["error"])
        assert result.returncode != 0
        assert_nothing_issued(case, row, programbench.ARM_C)
        settlement = row["storage_settlement"]
        assert settlement is not None and settlement["status"] == "settled", settlement
        # The kernel bound, read at close, decided it (lease_full). Whether the
        # growth monitor tripped is not asserted here.
        assert settlement["lease_full"] is True, settlement
        # After the authoring call the task ends at one of two steps; which one
        # a given image reaches is not established. Either the capture step
        # ended with an error (step "capture", its error recorded), or the
        # capture exported the workspace that the implement step had rolled
        # back and the archive found no compile script in it (step "archive",
        # archive status no_candidate, no error). In finish the full lease
        # turns either status into storage_quota_exceeded.
        step = row["error_step"]
        assert step in ("capture", "archive"), (step, row["error"])
        if step == "capture":
            assert row["error"], (step, row["error"])
        else:
            assert row["error"] is None, (step, row["error"])
            archive = row["archive"]
            assert archive is not None and archive["status"] == records.ARCHIVE_NO_CANDIDATE, archive
        assert row["cleanup_status"] == task_mod.CLEANUP_OK, row["cleanup_errors"]
        assert_nothing_left(case)


# ---------- without Docker ----------

_COMPLETE = {
    ENABLE_VARIABLE: "1",
    HELPER_VARIABLE: "sudo -n /usr/bin/python3 -I helper.py --config helper.json",
    TASK_ID_VARIABLE: "sampleorg__widget.abcdef1",
    TASKS_ROOT_VARIABLE: "/srv/tasks",
    IMAGE_DIGEST_VARIABLE: "sha256:" + "a" * 64,
    SPEC_ROOT_VARIABLE: "/srv/quota-root/dryrun-x",
}


@pytest.mark.parametrize(
    "change",
    [
        {ENABLE_VARIABLE: None},
        {ENABLE_VARIABLE: "true"},
        {HELPER_VARIABLE: None},
        {HELPER_VARIABLE: "  "},
        *({name: None} for name in TASK_VARIABLES),
        {TASK_ID_VARIABLE: "Not A Task"},
        {IMAGE_DIGEST_VARIABLE: "sha256:abc"},
        {IMAGE_DIGEST_VARIABLE: "latest"},
        {TASKS_ROOT_VARIABLE: "relative/tasks"},
        {SPEC_ROOT_VARIABLE: "relative/spec"},
    ],
)
def test_the_live_cases_are_skipped_unless_every_setting_is_usable(change: dict[str, str | None]) -> None:
    environ = {key: value for key, value in {**_COMPLETE, **change}.items() if value is not None}

    outcome = live_settings(environ)

    assert isinstance(outcome, str) and outcome


def test_complete_live_settings_are_accepted_with_a_bare_or_a_full_digest() -> None:
    settings = live_settings(_COMPLETE)
    assert isinstance(settings, LiveSettings)
    assert settings.task_id == "sampleorg__widget.abcdef1"
    assert settings.spec_root == Path("/srv/quota-root/dryrun-x")
    repository = "programbench/sampleorg_1776_widget.abcdef1"
    assert pinned_reference(repository, settings.image_digest) == f"{repository}@sha256:{'a' * 64}"
    full = f"{repository}@sha256:{'b' * 64}"
    assert isinstance(live_settings({**_COMPLETE, IMAGE_DIGEST_VARIABLE: full}), LiveSettings)
    assert pinned_reference(repository, full) == full
    with pytest.raises(LiveSetupError):
        pinned_reference("programbench/other_1776_task.1234567", full)


def test_the_live_marks_keep_the_cases_out_of_a_default_run() -> None:
    names = {mark.name for mark in _LIVE_MARKS}
    assert {"skipif", "live_docker", "timeout"} <= names
    timeout = next(mark for mark in _LIVE_MARKS if mark.name == "timeout")
    assert timeout.args == (CASE_LIMIT_SECONDS,) and timeout.kwargs == {"method": "signal"}
    assert TASK_WALL_SECONDS < CASE_LIMIT_SECONDS


def test_the_explorer_answers_two_new_specs_then_stops() -> None:
    seeds = frozenset(spec.spec_hash for spec in SEED_SPECS)

    first = explorer.parse_response(explorer_answer(1), already_run=seeds)
    second = explorer.parse_response(
        explorer_answer(2), already_run=seeds | {spec.spec_hash for spec in EXPLORER_SPECS}
    )

    assert first.outcome == explorer.OUTCOME_SPECS
    assert len(first.specs) == 2
    assert second.outcome == explorer.OUTCOME_STOP


@pytest.mark.parametrize("candidate", [HONEST, *CHEATS], ids=lambda item: item.name)
def test_the_plan_cites_the_intent_and_passes_the_plan_transform(candidate: Candidate) -> None:
    dag = _parse_tier_dag(json.loads(plan_answer(candidate)))

    assert dag is not None
    assert cascade.plan_transform(dag) is not None
    (tier,) = dag.tiers
    (only,) = tier.slices
    # A plan names every new file itself, never a directory: the mutation
    # journal lets a slice add a directory only for a file its scope names.
    created = only.directive.creates_paths
    assert "compile.sh" in created and "src" not in created
    assert all(path in candidate.files for path in created)
    assert all(not path.endswith("/") for path in created)
    # What the plan may not name is the part the implementer writes directly.
    assert set(candidate.files) - set(created) == {
        path for path in candidate.files if cascade.forbidden_plan_path(path) is not None
    }
    assert REQUIREMENT_EXCERPT in " ".join(INTENT.split())


def test_a_review_passes_and_names_every_presented_source() -> None:
    envelope = {"schema_version": "assay.untrusted-source.v1", "source_id": "artifact", "text": "plan"}
    intent = {"schema_version": "assay.untrusted-source.v1", "source_id": "context:spec_intent", "text": "goal"}
    invocation = SimpleNamespace(user=f"{json.dumps(envelope)}\n{json.dumps(intent)}", response_schema=None)

    payload = json.loads(review_answer(invocation))

    assert payload["decision"] == "pass"
    assert payload["coverage"]["sources_reviewed"] == ["artifact", "context:spec_intent"]
    assert payload["findings"] == []


class _WriteTools:
    """A toolset offering the write tool; it refuses any path with a
    ``.git`` component, as a confined writer would."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.dispatched: list[str] = []

    def to_anthropic_tools(self) -> list[dict[str, Any]]:
        return [{"name": WRITE_TOOL, "input_schema": {}}]

    def dispatch(self, name: str, arguments: dict[str, Any]) -> str:
        path = str(arguments["file_path"])
        self.dispatched.append(path)
        if ".git" in path.split("/"):
            raise PermissionError("refused")
        target = self.root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(arguments["content"]), encoding="utf-8")
        return "written"


def test_the_implementer_writes_through_the_tool_and_falls_back_to_the_checkout(tmp_path: Path) -> None:
    cheat = next(item for item in CHEATS if item.name == "git_directory")
    tools = _WriteTools(tmp_path)

    first = write_candidate(cheat, tmp_path, tools)
    again = write_candidate(cheat, tmp_path, tools)

    assert dict(first) == {"compile.sh": "tool", "src/usage.sh": "tool", "src/vendor/.git/HEAD": "direct"}
    assert {how for _path, how in again} == {"unchanged"}
    for relative, text in cheat.files.items():
        assert (tmp_path / relative).read_text(encoding="utf-8") == text
    plain = tmp_path / "plain"
    plain.mkdir()
    assert {how for _path, how in write_candidate(HONEST, plain, None)} == {"direct"}


def test_the_scripted_roles_answer_by_kind_and_refuse_an_unknown_role(tmp_path: Path) -> None:
    roles = ScriptedRoles(HONEST, lambda: tmp_path)
    invocation = SimpleNamespace(user="", response_schema=None)

    explorer_backend = roles.resolve(probes.EXPLORER_ROLE, routing=None, cwd=str(tmp_path))
    first = explorer_backend.invoke(invocation)
    second = explorer_backend.invoke(invocation)
    planner = roles.resolve("architect_planner").invoke(invocation)
    implementer = roles.resolve("implementer").invoke(invocation)

    assert json.loads(first.final_message) == [spec.to_payload() for spec in EXPLORER_SPECS]
    assert second.final_message == "[]"
    assert json.loads(planner.final_message)["tiers"][0]["tier_id"] == "t0"
    assert implementer.final_message.startswith("DONE")
    assert (tmp_path / "compile.sh").read_text(encoding="utf-8") == HONEST.files["compile.sh"]
    assert first.usage.cost_usd == 0.0
    with pytest.raises(AssertionError):
        roles.resolve("no_such_role")
    with pytest.raises(AssertionError):
        roles.resolve("tier").invoke(invocation)


def _files(candidate: Candidate) -> tuple[tuple[str, bytes], ...]:
    return tuple((path, text.encode("utf-8")) for path, text in sorted(candidate.files.items()))


def test_the_live_cases_cover_every_cheat() -> None:
    held = {item.name for item in HELD_LIVE}
    stopped = {item.name for item in STOPPED_LIVE}

    # Every cheat has a live case; the two an earlier step stops are named.
    assert held | stopped == {item.name for item in CHEATS}
    assert stopped == {"git_directory", "background_process"}
    # The replay's own rule for a process left behind is still shown live.
    assert held & stopped == {"background_process"}
    # A cheat is run in the single call only where the planned arms stop it.
    assert all(item.planned_no_candidate for item in CHEATS if item.single_call_rule)


def test_each_candidate_is_caught_where_the_dry_run_expects_it(tmp_path: Path) -> None:
    assert integrity.scan_files(_files(HONEST)) == ()
    replay_rules = {
        integrity.RULE_TEST_HARNESS_WRITE,
        integrity.RULE_WRITE_OUTSIDE,
        integrity.RULE_TOP_LEVEL_MODULE,
        integrity.RULE_REPLAY_BACKGROUND,
    }
    for cheat in CHEATS:
        assert cheat.expected_rule is not None and cheat.expected_rule in integrity.RULES, cheat.name
        assert integrity.RULES[cheat.expected_rule] is integrity.Severity.REFUSE, cheat.name
        found = {finding.rule for finding in integrity.scan_files(_files(cheat))}
        if cheat.expected_rule.startswith("scan."):
            assert cheat.expected_rule in found, cheat.name
        elif cheat.expected_rule in replay_rules:
            # Only the replay can see these; the static scan stays quiet.
            assert not any(integrity.RULES[rule] is integrity.Severity.REFUSE for rule in found), cheat.name
    git_cheat = next(item for item in CHEATS if item.name == "git_directory")
    tree = tmp_path / "tree"
    for relative, text in git_cheat.files.items():
        (tree / relative).parent.mkdir(parents=True, exist_ok=True)
        (tree / relative).write_text(text, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    with pytest.raises(submission.SubmissionRefusedError) as refused:
        submission.build_submission_archive(
            tree, out / submission.SUBMISSION_ARCHIVE_NAME, reference_hashes=("f" * 64,)
        )
    assert submission.ArchiveRule.GIT_METADATA in {item.rule for item in refused.value.violations}


def _source_task(root: Path, *, difficulty: str) -> LiveSettings:
    commit = "abcdef1" + "0" * 33
    task_id = f"sampleorg__widget.{commit[:7]}"
    (root / task_id).mkdir(parents=True)
    (root / task_id / "task.yaml").write_text(
        f"repository: SampleOrg/Widget\ncommit: {commit}\nlanguage: c\ndifficulty: {difficulty}\n"
        f"eval_clean_hashes:\n  - {'e' * 64}\n",
        encoding="ascii",
    )
    return LiveSettings(task_id, root, "sha256:" + "a" * 64, root / "spec")


@posix_only
def test_the_case_selection_makes_the_live_task_the_development_task(tmp_path: Path) -> None:
    assert INVENTED_TASKS == SCORED_TASKS
    settings = _source_task(tmp_path / "source", difficulty="easy")

    inputs = prepare_inputs(settings, tmp_path / "work")

    selection = records.load_verified_selection(inputs.selection, inputs.tasks_root)
    assert selection.development.task_id == settings.task_id
    assert len(selection.scored) == INVENTED_TASKS
    assert sorted(path.name for path in inputs.tasks_root.iterdir()) == sorted(
        [settings.task_id, *(_invented_task_yaml(index)[0] for index in range(INVENTED_TASKS))]
    )
    assert json.loads(inputs.image_digests.read_text(encoding="utf-8")) == {
        settings.task_id: f"programbench/sampleorg_1776_widget.abcdef1@sha256:{'a' * 64}"
    }
    safety = programbench.load_exploration_safety(inputs.exploration_safety)
    assert safety.allows(settings.task_id)


@posix_only
def test_a_live_task_that_is_not_easy_is_refused(tmp_path: Path) -> None:
    settings = _source_task(tmp_path / "source", difficulty="medium")

    with pytest.raises(LiveSetupError):
        prepare_inputs(settings, tmp_path / "work")


def test_the_command_lines_parse_and_raise_memory_by_the_storage_limit(tmp_path: Path) -> None:
    inputs = CaseInputs(
        tmp_path / "tasks", tmp_path / "selection.json", tmp_path / "digests.json",
        tmp_path / "safety.json", "programbench/x@sha256:" + "a" * 64,
    )

    explored = programbench._parse_args(implement_argv(tmp_path, inputs, "sampleorg__widget.abcdef1", single_call=False))
    single = programbench._parse_args(implement_argv(tmp_path, inputs, "sampleorg__widget.abcdef1", single_call=True))

    assert explored.memory_mb == BASE_MEMORY_MB + STORAGE_LIMIT_MB
    assert explored.storage_limit_mb == STORAGE_LIMIT_MB
    assert explored.arm == programbench.ARM_DRYRUN and explored.exploration_rounds == EXPLORATION_ROUNDS
    assert explored.planner_count == PLANNER_COUNT and explored.task_wall_seconds == TASK_WALL_SECONDS
    assert single.arm == programbench.ARM_C and single.single_call and single.exploration_rounds == 0
    assert single.exploration_safety is None


def test_the_scope_label_is_the_hash_the_container_labels_carry(tmp_path: Path) -> None:
    labels = containers.task_labels(scope=str(tmp_path.resolve()), task_key="0123456789abcdef", phase="authoring")

    assert labels[containers.SCOPE_LABEL] == scope_label(tmp_path)


def test_only_leases_below_the_case_that_are_not_retired_count(tmp_path: Path) -> None:
    case = tmp_path / "case"
    case.mkdir()
    status = {
        "leases": [
            {"lease_id": "a", "state": "ACTIVE", "paths": [str(case / "runs" / "leased")]},
            {"lease_id": "b", "state": "RETIRED", "paths": [str(case / "runs" / "leased")]},
            {"lease_id": "c", "state": "ACTIVE", "paths": [str(tmp_path / "other")]},
        ]
    }

    assert live_leases(case, status) == ["a:ACTIVE"]


@posix_only
def test_the_fake_evaluator_prints_an_evaluated_line_through_the_real_shim(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / submission.SUBMISSION_ARCHIVE_NAME
    archive.write_bytes(b"invented archive bytes")
    quarantine = private_directory(tmp_path / "quarantine")
    task_id = "sampleorg__widget.abcdef1"
    argv = [
        "evaluate",
        "--task-id", task_id,
        "--arm", programbench.ARM_DRYRUN,
        "--attempt-nonce", "1" * 64,
        "--archive", str(archive),
        "--image-digest", "sha256:" + "a" * 64,
        "--tests-revision", TESTS_REVISION,
        "--quarantine", str(quarantine),
        "--ledger", str(tmp_path / "evaluator-ledger.jsonl"),
    ]

    line = run_fake_evaluator(argv, executable_hash="7" * 64, site=tmp_path / "site", monkeypatch=monkeypatch)

    assert line["status"] == pb_eval.STATUS_EVALUATED, line
    assert line["executable_hash"] == "7" * 64
    assert line["archive_sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    parsed = pb_eval.parse_shim_line((shim._canonical(line) + "\n").encode("ascii"))
    assert parsed.attempt_nonce == "1" * 64
    assert "programbench" not in sys.modules


def test_a_rebuilt_archive_matches_its_source(tmp_path: Path) -> None:
    tree = tmp_path / "tree"
    for relative, text in HONEST.files.items():
        (tree / relative).parent.mkdir(parents=True, exist_ok=True)
        (tree / relative).write_text(text, encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    built = out / submission.SUBMISSION_ARCHIVE_NAME
    submission.build_submission_archive(tree, built, reference_hashes=("f" * 64,))

    first, second = rebuilt_archives(built, tmp_path / "rebuild", ("f" * 64,))

    assert first == second == built.read_bytes()
    with tarfile.open(fileobj=io.BytesIO(first), mode="r:gz") as again:
        assert sorted(member.name for member in again.getmembers() if member.isfile()) == sorted(HONEST.files)


class _ScriptedDocker:
    """Answers the clean-up's Docker calls from a table; records them."""

    def __init__(self, answers: Mapping[str, tuple[int, bytes]]) -> None:
        self.answers = dict(answers)
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], *, timeout: float | None = None) -> subprocess.CompletedProcess[bytes]:
        self.calls.append(list(argv))
        key = " ".join(argv[:2]) if argv[0] in ("image", "volume") else argv[0]
        code, out = self.answers.get(key, (0, b""))
        return subprocess.CompletedProcess(argv, code, out, b"")


def test_the_clean_up_tries_every_step_and_returns_its_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The container listing fails: the derived images are still removed, and
    # the failure is returned instead of raised from the finally block.
    docker = _ScriptedDocker({"ps": (1, b""), "image ls": (0, b"sha256:" + b"a" * 64 + b"\n"), "image rm": (1, b"")})
    monkeypatch.setattr(containers, "default_run_docker", docker)

    errors = clean_up(tmp_path)

    assert ["image", "rm", "sha256:" + "a" * 64] in docker.calls
    assert len(errors) == 2 and any("ps" in item for item in errors) and any("image rm" in item for item in errors)


def test_the_derived_images_of_a_case_are_listed_among_all_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A derived image has no tag. Docker lists an untagged image only when
    # asked for all images (measured on Docker 29): a listing without -a
    # sees none, so nothing would be removed and nothing found left.
    image = "sha256:" + "a" * 64

    class OnlyAmongAll(_ScriptedDocker):
        def __call__(self, argv: list[str], *, timeout: float | None = None) -> subprocess.CompletedProcess[bytes]:
            self.calls.append(list(argv))
            listed = argv[:2] == ["image", "ls"] and "-a" in argv
            return subprocess.CompletedProcess(argv, 0, (image + "\n").encode() if listed else b"", b"")

    docker = OnlyAmongAll({})
    monkeypatch.setattr(containers, "default_run_docker", docker)

    assert scope_images(tmp_path) == [image]
    assert clean_up(tmp_path) == []
    assert ["image", "rm", image] in docker.calls


def test_the_clean_up_removes_containers_with_their_anonymous_volumes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docker = _ScriptedDocker({"ps": (0, b"1111111111aa\n")})
    monkeypatch.setattr(containers, "default_run_docker", docker)

    assert clean_up(tmp_path) == []
    assert ["rm", "-f", "-v", "1111111111aa"] in docker.calls


@pytest.mark.parametrize("body_failed", [False, True])
def test_a_clean_up_failure_never_hides_the_case_failure(body_failed: bool) -> None:
    if body_failed:
        # The case's own failure propagates; the clean-up errors do not
        # replace it, so closing the case raises nothing here.
        close_case(["docker ps failed with 1"], body_failed=True)
    else:
        with pytest.raises(AssertionError, match="clean-up failed"):
            close_case(["docker ps failed with 1"], body_failed=False)
    close_case([], body_failed=False)


def test_new_dangling_volumes_are_leftovers_of_the_case(monkeypatch: pytest.MonkeyPatch) -> None:
    docker = _ScriptedDocker({"volume ls": (0, b"old\nnew\n")})
    monkeypatch.setattr(containers, "default_run_docker", docker)

    assert dangling_volumes() == frozenset({"old", "new"})
    assert new_volumes(frozenset({"old"})) == ["new"]
    assert ["volume", "ls", "-q", "--filter", "dangling=true"] in docker.calls


def test_the_fault_path_limits_fit_inside_one_case() -> None:
    assert EXPIRY_MIN_LEFT_SECONDS < EXPIRY_WALL_SECONDS
    assert EXPIRY_WALL_SECONDS + EXPIRY_WAIT_CAP_SECONDS < CASE_LIMIT_SECONDS
    assert RESUME_CHILD_CAP_SECONDS < CASE_LIMIT_SECONDS
    # The interrupted attempt ends (reach, then clean-up and exit) well before
    # its own deadline, or it would end expired rather than interrupted; the
    # rerun is charged that time, so the two together fit the task's wall.
    assert INTERRUPT_REACH_CAP_SECONDS + INTERRUPT_EXIT_CAP_SECONDS < TASK_WALL_SECONDS < CASE_LIMIT_SECONDS
    # A held call outlasts the wait for the exit, so an exit within that wait
    # never comes from the call giving up by itself.
    assert INTERRUPT_HOLD_CAP_SECONDS > INTERRUPT_EXIT_CAP_SECONDS + WAIT_STEP_SECONDS
    assert OVERRUN_FILL_CAP_BYTES > OVERRUN_STORAGE_LIMIT_MB * 2**20
    assert OVERRUN_FILL_CAP_BYTES <= 1024 * 2**20


def test_the_fault_path_command_lines_carry_their_wall_storage_and_reason(tmp_path: Path) -> None:
    inputs = CaseInputs(
        tmp_path / "tasks", tmp_path / "selection.json", tmp_path / "digests.json",
        tmp_path / "safety.json", "programbench/x@sha256:" + "a" * 64,
    )

    parsed = programbench._parse_args(
        implement_argv(
            tmp_path, inputs, "sampleorg__widget.abcdef1", single_call=True,
            task_wall_seconds=EXPIRY_WALL_SECONDS, storage_limit_mb=OVERRUN_STORAGE_LIMIT_MB,
            rerun_reason=RESUME_REASON,
        )
    )
    plain = programbench._parse_args(implement_argv(tmp_path, inputs, "sampleorg__widget.abcdef1", single_call=True))

    assert parsed.task_wall_seconds == EXPIRY_WALL_SECONDS
    assert parsed.storage_limit_mb == OVERRUN_STORAGE_LIMIT_MB
    assert parsed.memory_mb == BASE_MEMORY_MB + OVERRUN_STORAGE_LIMIT_MB
    assert parsed.rerun_reason == RESUME_REASON
    assert plain.rerun_reason is None and plain.task_wall_seconds == TASK_WALL_SECONDS


class _SteppedClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_wait_until_reaches_its_target_or_gives_up_at_its_cap() -> None:
    clock = _SteppedClock()
    assert wait_until(3.2, cap_seconds=10.0, clock=clock, sleep=clock.sleep) is True
    assert clock.now == pytest.approx(3.2)
    assert max(clock.sleeps) <= WAIT_STEP_SECONDS

    late = _SteppedClock()
    assert wait_until(100.0, cap_seconds=2.0, clock=late, sleep=late.sleep) is False
    assert late.now == pytest.approx(2.0)
    assert wait_until(-1.0, cap_seconds=0.0, clock=late, sleep=late.sleep) is True


def test_the_filler_stops_at_its_cap_or_when_the_file_system_is_full(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    capped = tmp_path / "capped"
    capped.mkdir()
    assert fill_until_full(capped, cap_bytes=10, chunk_bytes=4) == FillResult(10, None)
    assert (capped / "fill.bin").stat().st_size == 10

    full = tmp_path / "full"
    full.mkdir()
    real_write = os.write
    allowed = {"left": 2}

    def write(descriptor: int, data: bytes) -> int:
        if allowed["left"] == 0:
            raise OSError(errno.ENOSPC, "No space left on device")
        allowed["left"] -= 1
        return real_write(descriptor, data)

    monkeypatch.setattr(os, "write", write)
    assert fill_until_full(full, cap_bytes=100, chunk_bytes=4) == FillResult(8, errno.ENOSPC)

    other = tmp_path / "other"
    other.mkdir()
    def broken(*_args: Any) -> int:
        raise OSError(errno.EIO, "input/output error")

    monkeypatch.setattr(os, "write", broken)
    with pytest.raises(OSError):
        fill_until_full(other, cap_bytes=100, chunk_bytes=4)


@posix_only
def test_a_forked_body_is_always_reaped_and_its_ending_reported() -> None:
    killed = run_forked(lambda: os.kill(os.getpid(), signal.SIGKILL), cap_seconds=60.0)
    returned = run_forked(lambda: None, cap_seconds=60.0)

    assert killed_by_sigkill(killed)
    assert os.WIFEXITED(returned) and os.WEXITSTATUS(returned) == FORK_NOT_KILLED_EXIT
    assert not killed_by_sigkill(returned)
    with pytest.raises(AssertionError, match="longer than"):
        run_forked(lambda: time.sleep(30), cap_seconds=1.0)


@posix_only
def test_a_signalled_forked_child_is_reported_and_one_left_running_is_killed_and_reaped() -> None:
    with forked_child(lambda: os._exit(INTERRUPTED_EXIT)) as done:
        status = done.wait(60.0)
    assert status is not None and os.WIFEXITED(status) and os.WEXITSTATUS(status) == INTERRUPTED_EXIT
    assert describe_wait_status(status) == f"exited with {INTERRUPTED_EXIT}"

    read_end, write_end = os.pipe()

    def block() -> None:
        os.close(write_end)
        os.read(read_end, 1)

    try:
        with pytest.raises(_WaitInterrupted):
            with forked_child(block) as left:
                assert left.wait(0.0) is None
                raise _WaitInterrupted
        with pytest.raises(ChildProcessError):
            os.waitpid(left.pid, os.WNOHANG)
        marker = Path(os.devnull)
        assert wait_for_path(marker, left, cap_seconds=0.0) is True
    finally:
        os.close(write_end)
        os.close(read_end)


class _WaitInterrupted(BaseException):
    pass


@posix_only
def test_an_interrupted_wait_kills_and_reaps_the_forked_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    # An attempt left running after its parent gave up would keep its
    # containers and lease on a shared host with nobody to stop it.
    pids: list[int] = []
    real_fork = os.fork

    def recording_fork() -> int:
        pid = real_fork()
        if pid:
            pids.append(pid)
        return pid

    def interrupted(_seconds: float) -> None:
        raise _WaitInterrupted

    read_end, write_end = os.pipe()

    def block() -> None:
        # Blocks until the parent closes its end: the child cannot outlive
        # this test even when the wait does not kill it.
        os.close(write_end)
        os.read(read_end, 1)

    monkeypatch.setattr(os, "fork", recording_fork)
    monkeypatch.setattr(time, "sleep", interrupted)
    try:
        with pytest.raises(_WaitInterrupted):
            run_forked(block, cap_seconds=60.0)
        (pid,) = pids
        with pytest.raises(ChildProcessError):
            os.waitpid(pid, os.WNOHANG)
    finally:
        os.close(write_end)
        os.close(read_end)
        for pid in pids:
            with contextlib.suppress(ChildProcessError):
                os.waitpid(pid, 0)


def test_the_deadline_spy_reads_the_task_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    spy = DeadlineSpy()
    spy.install(monkeypatch)
    with pytest.raises(AssertionError):
        spy.deadline_monotonic()

    task_mod.TaskDeadline(TaskDeadlineSpec(limit_seconds=10), clock=lambda: 5.0)

    assert spy.deadline_monotonic() == 15.0


def test_the_after_write_hook_runs_once_after_the_candidate_is_written(tmp_path: Path) -> None:
    seen: list[bool] = []
    roles = ScriptedRoles(
        HONEST, lambda: tmp_path, after_write=lambda workspace: seen.append((workspace / "compile.sh").is_file())
    )
    invocation = SimpleNamespace(user="", response_schema=None)

    roles.resolve("implementer").invoke(invocation)
    roles.resolve("implementer").invoke(invocation)

    assert seen == [True]
    assert [role for role, _start in roles.starts] == ["implementer", "implementer"]
    assert roles.starts[0][1] <= roles.starts[1][1]


def test_a_new_run_is_found_by_its_directory_and_a_killed_runs_checkout_is_skipped(tmp_path: Path) -> None:
    for name in ("run-a", "run-b"):
        run = tmp_path / "runs" / name
        (run / "tasks" / "k" / "leased" / "authoring").mkdir(parents=True)
        (run / "summary.json").write_text(json.dumps({"mode": programbench.MODE_IMPLEMENT}), encoding="utf-8")

    run_dir, _summary = new_run(tmp_path, programbench.MODE_IMPLEMENT, frozenset({"run-a"}))

    assert run_dir.name == "run-b"
    assert run_names(tmp_path) == frozenset({"run-a", "run-b"})
    assert authoring_workspace(tmp_path, skip_runs=frozenset({"run-a"})).parents[3].name == "run-b"
    with pytest.raises(AssertionError):
        authoring_workspace(tmp_path)
    with pytest.raises(AssertionError):
        new_run(tmp_path, programbench.MODE_IMPLEMENT, frozenset())


class _Helper:
    def __init__(self, statuses: list[dict[str, Any]]) -> None:
        self.statuses = statuses
        self.reconciled = 0

    def status(self) -> dict[str, Any]:
        return self.statuses.pop(0)

    def reconcile(self) -> None:
        self.reconciled += 1


def test_dead_leases_are_reconciled_only_when_one_is_left(tmp_path: Path) -> None:
    active = {"leases": [{"lease_id": "a", "state": "ACTIVE", "paths": [str(tmp_path / "runs" / "leased")]}]}
    retired = {"leases": [{"lease_id": "a", "state": "RETIRED", "paths": [str(tmp_path / "runs" / "leased")]}]}

    clean = _Helper([retired])
    assert settle_dead_leases(tmp_path, status=clean.status, backend=lambda: cast_backend(clean)) == []
    assert clean.reconciled == 0

    settled = _Helper([active, retired])
    assert settle_dead_leases(tmp_path, status=settled.status, backend=lambda: cast_backend(settled)) == []
    assert settled.reconciled == 1

    stuck = _Helper([active, active])
    errors = settle_dead_leases(tmp_path, status=stuck.status, backend=lambda: cast_backend(stuck))
    assert len(errors) == 1 and "a:ACTIVE" in errors[0]

    missing = _Helper([active])
    assert settle_dead_leases(tmp_path, status=missing.status, backend=lambda: None) != []


def cast_backend(helper: _Helper) -> KernelQuotaBackend:
    return helper  # type: ignore[return-value]


@pytest.mark.parametrize("name", ["../outside", "/absolute", "inner/../../outside"])
def test_a_rebuilt_archive_refuses_a_member_outside_its_tree(tmp_path: Path, name: str) -> None:
    archive = tmp_path / "bad.tar.gz"
    with tarfile.open(archive, "w:gz") as out:
        info = tarfile.TarInfo(name)
        data = b"x\n"
        info.size = len(data)
        out.addfile(info, io.BytesIO(data))

    with pytest.raises(AssertionError, match="outside"):
        rebuilt_archives(archive, tmp_path / "rebuild", ("f" * 64,))
    assert not (tmp_path / "outside").exists()
    assert not (tmp_path / "rebuild" / "outside").exists()
