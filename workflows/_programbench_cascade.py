# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Authoring a ProgramBench candidate and capturing it once.

Arm B runs the Architect cascade with a fixed set of arguments
(``architect_kwargs``); arm C makes one implementer call
(``run_single_call``). Both write into the authoring checkout through the
cascade's path-confined tools inside the authoring container; no role runs a
command. Role wall caps, the gate timeout and the backend deadline are cut to
the time left on the task deadline when the call starts, and a timer sets the
Architect's cancel event at the deadline.

Every plan candidate passes ``plan_transform`` first: a slice may not name a
path the submission archive refuses by name or that belongs to the workflow
(``.pb``, ``.git``, ``eval``, the pytest configuration names, a top-level
``executable``, a top-level Python module or package marker).

Capture happens once (``capture_candidate``): the authoring container is
stopped and proven quiescent, the mutation-journal settlement is proven on
the checkout, the capture source is chosen by a deterministic rule (the
workspace after a successful authoring call, else the gate's best snapshot
when its digest checks out, else the workspace as left), and the source is
exported into the leased ``candidate-tree`` by a walk that never follows a
link. The archive is built from that export, never from the Git checkout.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import stat
import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from assay.corpus.store import Corpus
from assay.types.dag import ImplementationDirective, TierDAG

from crucible.common.benchmark_runtime import canonical_fingerprint
from crucible.common.task_deadline import TaskDeadline
from crucible.products.deepswe.instance_container import stop_instance_container_strict
from crucible.products.deepswe.mutation_settlement import (
    TIER_MUTATION_SETTLEMENT_SCHEMA,
    DeepSWEArchitectCheckpointHook,
)
from crucible.products.deepswe.spec_synthesis import DEEPSWE_REVIEW_POLICY
from crucible.products.programbench import differential, gate, starter_spec, submission, tree
from crucible.products.programbench.tree import TreeCopyReport
from crucible.workflows import _outcome
from crucible.workflows._benchmark_planning import (
    BENCHMARK_PLANNING_BUDGET_SHARE,
    BenchmarkPlanningPolicy,
)
from crucible.workflows._development_budget import (
    DevelopmentBudgetLedger,
    DevelopmentBudgetPolicy,
)
from crucible.workflows._programbench_probes import ReferenceRound, require_time
from crucible.workflows._run import write_atomic_bytes
from crucible.workflows.architect import run_architect
from crucible.workflows.deepswe import (
    DEFAULT_PLANNER_TOOL_CALL_LIMIT,
    DEFAULT_PLANNER_TOOL_CALL_TRANCHES,
    DEFAULT_PLANNER_TOOL_RESULT_BYTES,
    _deepswe_development_budget_policy,
    _single_call_development_budget_policy,
)
from crucible.workflows.implement import run_implement
from crucible.workflows.tier import attest_mutation_journal_settlement

MAX_PATCH_BYTES = 64 * 1024 * 1024
"""Bound on the captured workspace patch in every settlement proof."""

WORKSPACE_DESTINATION = "/workspace"
AUTHORING_DIRECTORY = "authoring"
"""Name of the authoring checkout's directory under the leased root."""
CRITIC_RUBRIC = "plan_critic"
BUILD_RETRIES = 2
IMPLEMENTER_READ_CALL_LIMIT = 96
GATE_VERIFY_CAP_SECONDS = 3_600.0
GATE_BUILD_TIMEOUT_SECONDS = 900
GATE_BATCH_TIMEOUT_SECONDS = 1_200

CAPTURE_TIER_ID = "__programbench_capture__"
SINGLE_CALL_TIER_ID = "__programbench_single_call__"
SINGLE_CALL_SLICE_ID = "single-call"
# ``src/`` with its separator: the mutation journal lets a slice add a
# directory only below a scope root that covers it recursively, and a root
# that does not exist yet is recursive only when written this way.
SINGLE_CALL_CREATES_PATHS = ("compile.sh", "src/")
SINGLE_CALL_WALL_CAP_SECONDS = 10_800.0
SINGLE_CALL_READ_CALL_LIMIT = 96
SINGLE_CALL_MARKER_NAME = "single_call_started.json"
SINGLE_CALL_MARKER_SCHEMA = "crucible.programbench.single-call-started.v1"

CAPTURE_EXCLUDE_TOP = frozenset({".git", ".pb"})
CAPTURE_SOURCE_WORKSPACE = "workspace"
CAPTURE_SOURCE_GATE_BEST = "gate_best"
CAPTURE_SOURCE_WORKSPACE_AFTER_FAILURE = "workspace_after_failure"

RESERVED_TOP_LEVEL = frozenset({".pb", ".git", "eval"})
"""First path components no slice may name: the workflow's probe and gate
files, version-control metadata and the directory the hidden tests use."""

MAX_ERROR_CHARS = 2_000
_MAX_BEST_RECORD_BYTES = 64 * 1024
_MAX_RUN_SUMMARY_BYTES = 16 * 1024 * 1024
_MAX_TIER_SUMMARIES = 256
_BEST_KEYS = frozenset({"seq", "verdict", "mismatched", "tree_digest"})
_BEST_SEQ = re.compile(r"[0-9]{4,6}\Z")
_BEST_VERDICTS = frozenset({differential.Verdict.MATCH.value, differential.Verdict.MISMATCH.value})
_SHA256_HEX = re.compile(r"[0-9a-f]{64}\Z")


class CaptureSettlementError(RuntimeError):
    """The authoring container or the checkout could not be proven settled;
    nothing may be captured."""


class CascadeBudgetExhausted(ValueError):
    """Exploration left no budget for authoring."""


class PlanPathRefused(ValueError):
    """A plan candidate names a path no slice may write."""


class TaskDeadlineCheckpointStop(RuntimeError):
    """The task deadline passed while a tier ran: no later tier may start."""


@dataclass
class DeadlineCheckpointHook:
    """The Architect checkpoint hook with the task deadline added.

    Every checkpoint goes to ``inner`` first, so each tier's settlement
    attestation is always taken. After a tier checkpoint, once the deadline's
    cancel event is set, it raises ``TaskDeadlineCheckpointStop``: Architect
    records a failing tier hook, halts its walk over the tiers and returns
    non-zero, so no later tier starts after the deadline. The final
    checkpoint is passed through unchanged."""

    inner: Callable[[Any], Mapping[str, Any] | None]
    cancel_event: threading.Event

    def __call__(self, checkpoint: Any) -> Mapping[str, Any] | None:
        result = self.inner(checkpoint)
        if checkpoint.kind == "tier" and self.cancel_event.is_set():
            raise TaskDeadlineCheckpointStop("the task deadline passed; no later tier starts")
        return result


class _Timer(Protocol):
    daemon: bool

    def start(self) -> None: ...

    def cancel(self) -> None: ...


TimerFactory = Callable[[float, Callable[[], None]], _Timer]


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS]


def architect_operation_id(task_key: str) -> str:
    """The saga operation id of one task's Architect child."""

    return f"programbench-architect-{task_key}"


def single_call_operation_id(task_key: str) -> str:
    """The saga operation id of one task's single implementer call."""

    return f"programbench-single-call-{task_key}"


def capture_operation_id(task_key: str) -> str:
    return f"programbench-capture-{task_key}"


# ---------- plan transform ----------


CHECKOUT_ALIASES = frozenset({AUTHORING_DIRECTORY, WORKSPACE_DESTINATION.strip("/")})
"""First components write authority may strip as a name of the checkout
itself (``tools/_paths._context_relative`` strips one equal to the checkout
directory's name): the authoring directory's host name and the container
path's last component."""


def forbidden_plan_path(path: object) -> str | None:
    """The rule a slice path breaks, or ``None`` when a slice may name it.

    A path may be relative to the checkout or start with ``/workspace/`` (the
    checkout's container path). Anything else that is absolute, a path with
    ``..`` or a backslash, and the checkout root itself are refused too.
    Write authority treats a first component naming the checkout itself as
    an alias of the checkout root, so a path that starts with one is judged
    both as written and with that component removed."""

    rule = _forbidden_plan_path(path)
    if rule is not None or type(path) is not str:
        return rule
    text = path.strip()
    if text.startswith(WORKSPACE_DESTINATION + "/"):
        text = text[len(WORKSPACE_DESTINATION) + 1 :]
    components = [part for part in text.split("/") if part not in ("", ".")]
    if len(components) > 1 and components[0] in CHECKOUT_ALIASES:
        return _forbidden_plan_path("/".join(components[1:]))
    return None


def _forbidden_plan_path(path: object) -> str | None:
    if type(path) is not str or not path.strip():
        return "not_a_path"
    text = path.strip()
    if "\\" in text or "\0" in text:
        return "unsafe_path"
    if text == WORKSPACE_DESTINATION or text == WORKSPACE_DESTINATION + "/":
        return "checkout_root"
    if text.startswith(WORKSPACE_DESTINATION + "/"):
        text = text[len(WORKSPACE_DESTINATION) + 1 :]
    elif text.startswith("/"):
        return "absolute_path"
    components = [part for part in text.split("/") if part not in ("", ".")]
    if not components:
        return "checkout_root"
    if ".." in components:
        return "parent_reference"
    if components[0] in RESERVED_TOP_LEVEL:
        return "reserved_top_level"
    if ".git" in components:
        return "git_metadata"
    if any(part in submission.TEST_HARNESS_NAMES for part in components):
        return "test_harness_collision"
    if len(components) == 1 and components[0] == "executable":
        return "top_level_executable"
    if len(components) == 1 and submission.is_python_module_name(components[0]):
        return "top_level_python_module"
    if len(components) == 2 and submission.is_package_marker_name(components[1]):
        return "top_level_python_package"
    return None


def plan_transform(candidate: TierDAG) -> TierDAG:
    """Refuse a plan candidate in which any slice names a forbidden path in
    ``files_in_scope``, ``creates_paths`` or a mutation region; return it
    unchanged otherwise."""

    for tier_item in candidate.tiers:
        for slice_item in tier_item.slices:
            directive = slice_item.directive
            paths = (
                *directive.files_in_scope,
                *directive.creates_paths,
                *(region.file for region in directive.mutation_regions),
            )
            for path in paths:
                rule = forbidden_plan_path(path)
                if rule is not None:
                    shown = path[:200] if isinstance(path, str) else type(path).__name__
                    raise PlanPathRefused(
                        f"slice {str(slice_item.id)[:100]!r} names {shown!r}: {rule}"
                    )
    return candidate


# ---------- the Architect call ----------


@dataclass(frozen=True)
class CascadeInputs:
    """Everything one task's Architect call is built from. ``leased`` is the
    task's leased root; the authoring checkout, its logs and the gate's
    directories are fixed names below it."""

    args: argparse.Namespace
    run_dir: Path
    task_key: str
    task_corpus_dir: Path
    leased: Path
    authoring_cid: str
    base_commit: str
    task_image: str
    pristine_digest: str
    reference_rounds: tuple[ReferenceRound, ...]
    driver_path: Path
    driver_sha256: str
    cpus: int
    memory_mb: int
    storage_mb: int
    label_scope: str
    deadline: TaskDeadline
    task_budget_usd: float
    exploration_cost_usd: float
    execution_fingerprint: str

    @property
    def authoring_ws(self) -> Path:
        return self.leased / AUTHORING_DIRECTORY

    @property
    def authoring_logs(self) -> Path:
        return self.leased / "authoring-logs"

    @property
    def gate_root(self) -> Path:
        return self.leased / "gate"


def gate_metadata(inputs: CascadeInputs) -> dict[str, object]:
    """The runner metadata the gate reads (``deepswe_metadata``). Every value
    is a path, digest or number the workflow made; none is a command."""

    gate_root = inputs.gate_root
    return {
        "container_id": inputs.authoring_cid,
        "workspace_destination": WORKSPACE_DESTINATION,
        "logs_dir": str(inputs.authoring_logs),
        "task_id": inputs.task_key,
        gate.GATE_METADATA_KEY: {
            "schema": gate.GATE_INPUT_SCHEMA,
            "task_image": inputs.task_image,
            "pristine_dir": str(inputs.leased / "pristine"),
            "pristine_digest": inputs.pristine_digest,
            "gate_root": str(gate_root),
            "evidence_dir": str(gate_root / "evidence"),
            "best_dir": str(gate_root / "best"),
            "reference_rounds": [item.to_payload() for item in inputs.reference_rounds],
            "driver_path": str(inputs.driver_path),
            "driver_sha256": inputs.driver_sha256,
            "cpus": inputs.cpus,
            "memory_mb": inputs.memory_mb,
            "storage_mb": inputs.storage_mb,
            "label_scope": inputs.label_scope,
            "deadline_monotonic": inputs.deadline.deadline_monotonic,
            "build_timeout_seconds": GATE_BUILD_TIMEOUT_SECONDS,
            "batch_timeout_seconds": GATE_BATCH_TIMEOUT_SECONDS,
        },
    }


def shrink_role_walls(policy: DevelopmentBudgetPolicy, remaining: float) -> DevelopmentBudgetPolicy:
    """The same policy with every role's wall seconds cut to ``remaining``."""

    if not 0 < remaining < float("inf"):
        raise ValueError("remaining must be finite and positive")
    return dataclasses.replace(
        policy,
        roles=tuple(
            dataclasses.replace(item, max_wall_seconds=min(item.max_wall_seconds, remaining))
            for item in policy.roles
        ),
    )


def _deadline_seconds(value: Any, remaining: float) -> float | None:
    """The operator's backend deadline cut to ``remaining``; ``None`` keeps
    the backend's own."""

    if value is None:
        return None
    return min(float(value), remaining)


def planner_tool_call_tranches(planner_count: int) -> tuple[int, ...] | None:
    """DeepSWE's tranche rule applied to the fixed planner tool-call limit."""

    if planner_count > 1:
        return (DEFAULT_PLANNER_TOOL_CALL_LIMIT,)
    if DEFAULT_PLANNER_TOOL_CALL_LIMIT == sum(DEFAULT_PLANNER_TOOL_CALL_TRANCHES):
        return DEFAULT_PLANNER_TOOL_CALL_TRANCHES
    return None


def architect_kwargs(
    inputs: CascadeInputs,
    *,
    remaining: float,
    verify_timeout_s: float,
    cancel_event: threading.Event,
) -> dict[str, object]:
    """The exact keyword arguments of the Architect call; every other
    argument keeps ``run_architect``'s default."""

    args = inputs.args
    budget = float(inputs.task_budget_usd) - float(inputs.exploration_cost_usd)
    if not budget > 0:
        raise CascadeBudgetExhausted("exploration left no budget for authoring")
    planner_count = int(args.planner_count)
    return {
        "spec": inputs.task_corpus_dir,
        "cwd": str(inputs.authoring_ws),
        "backend_config": args.backend_config,
        "budget_usd": budget,
        "max_turns": args.max_turns,
        "planner_count": planner_count,
        "planning_policy": BenchmarkPlanningPolicy(
            planner_count=planner_count,
            planning_budget_share=BENCHMARK_PLANNING_BUDGET_SHARE,
            execution_fingerprint=inputs.execution_fingerprint,
        ),
        "development_budget_policy": shrink_role_walls(
            _deepswe_development_budget_policy(budget, planner_count=planner_count), remaining
        ),
        "critic_rubric": CRITIC_RUBRIC,
        "planner_tool_call_limit": DEFAULT_PLANNER_TOOL_CALL_LIMIT,
        "planner_tool_result_bytes": DEFAULT_PLANNER_TOOL_RESULT_BYTES,
        "planner_tool_call_tranches": planner_tool_call_tranches(planner_count),
        "include_review": True,
        "review_policy": DEEPSWE_REVIEW_POLICY,
        "enable_source_tools": True,
        "restart": True,
        "fresh_lineage": True,
        "breach_policy": None,
        "breach_issue_text": None,
        "extra_parameters": {"deepswe_metadata": gate_metadata(inputs)},
        "checkpoint_hook": DeadlineCheckpointHook(
            DeepSWEArchitectCheckpointHook(
                task_id=inputs.task_key,
                ext_id=inputs.task_key,
                expected_base_commit=inputs.base_commit,
                max_patch_bytes=MAX_PATCH_BYTES,
            ),
            cancel_event,
        ),
        "impl_system_prompt": starter_spec.IMPL_SYSTEM_PROMPT,
        "persistent_workspace": True,
        "plan_candidate_transform": plan_transform,
        "verify_timeout_s": verify_timeout_s,
        "build_retries": BUILD_RETRIES,
        "implementer_read_call_limit": IMPLEMENTER_READ_CALL_LIMIT,
        "backend_limit_mode": getattr(args, "backend_limit_mode", None),
        "backend_limit_deadline_seconds": _deadline_seconds(
            getattr(args, "backend_limit_deadline_seconds", None), remaining
        ),
        "orchestration_cancel_event": cancel_event,
    }


@dataclass(frozen=True)
class CascadeResult:
    """What the Architect call left. A non-zero ``returncode`` is not an
    error (capture still runs); ``error`` (an exception from the call) or
    ``child_error`` (an unreadable child outcome) is."""

    operation_id: str
    returncode: int | None
    error: str | None
    child_status: str | None
    child_terminal_class: str | None
    child_error: str | None
    rollback_applied: bool | None
    budget_usd: float
    cancel_fired: bool

    @property
    def status(self) -> str | None:
        """``cascade_error`` when the call failed, else ``None``."""

        return "cascade_error" if self.error or self.child_error else None

    def to_payload(self) -> dict[str, object]:
        return {
            "operation_id": self.operation_id,
            "returncode": self.returncode,
            "error": self.error,
            "child_status": self.child_status,
            "child_terminal_class": self.child_terminal_class,
            "child_error": self.child_error,
            "rollback_applied": self.rollback_applied,
            "budget_usd": self.budget_usd,
            "cancel_fired": self.cancel_fired,
        }


def _read_small_file(path: Path, limit: int) -> bytes | None:
    """A regular file's bytes, read without following a link; ``None`` when
    it is absent, not regular or larger than ``limit``."""

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(path, flags)
    except OSError:
        return None
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            return None
        data = b""
        while len(data) <= limit:
            chunk = os.read(descriptor, limit + 1 - len(data))
            if not chunk:
                return data
            data += chunk
        return None
    finally:
        os.close(descriptor)


def _json_object(raw: bytes | None) -> dict[str, Any] | None:
    if raw is None:
        return None
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def _tier_rollback_applied(architect_run_dir: Path) -> bool | None:
    """Whether any Tier child of the Architect run rolled a slice back;
    ``None`` when no Tier summary says."""

    summary = _json_object(_read_small_file(architect_run_dir / "summary.json", _MAX_RUN_SUMMARY_BYTES))
    if summary is None:
        return None
    results = summary.get("tier_results")
    if not isinstance(results, list):
        return None
    found: bool | None = None
    for item in results[:_MAX_TIER_SUMMARIES]:
        run_dir = item.get("run_dir") if isinstance(item, dict) else None
        if not isinstance(run_dir, str) or not run_dir:
            continue
        tier_summary = _json_object(
            _read_small_file(Path(run_dir) / "summary.json", _MAX_RUN_SUMMARY_BYTES)
        )
        value = None if tier_summary is None else tier_summary.get("rollback_applied")
        if isinstance(value, bool):
            found = bool(found) or value
    return found


def run_cascade(
    inputs: CascadeInputs, *, timer_factory: TimerFactory = threading.Timer
) -> CascadeResult:
    """Run the Architect cascade for one task as a saga child of the task's
    run. Raises ``TaskDeadlineReached`` before the call when no time is
    left and ``CascadeBudgetExhausted`` when exploration used the budget."""

    remaining = require_time(inputs.deadline.check("cascade"))
    verify_timeout_s = require_time(inputs.deadline.bound("gate", GATE_VERIFY_CAP_SECONDS))
    cancel_event = threading.Event()
    kwargs = architect_kwargs(
        inputs, remaining=remaining, verify_timeout_s=verify_timeout_s, cancel_event=cancel_event
    )
    operation_id = architect_operation_id(inputs.task_key)
    timer = timer_factory(remaining, cancel_event.set)
    timer.daemon = True
    returncode: int | None = None
    error: str | None = None
    timer.start()
    try:
        with _outcome.child_operation(
            inputs.run_dir, operation_id=operation_id, workflow="architect"
        ):
            returncode = int(run_architect(**kwargs))
    except Exception as exc:  # noqa: BLE001 - recorded as the task's cascade error
        error = _error_text(exc)
    finally:
        timer.cancel()
    child_status: str | None = None
    child_class: str | None = None
    child_error: str | None = None
    rollback: bool | None = None
    try:
        outcome = _outcome.child_outcome(inputs.run_dir, operation_id)
        child_status = outcome.detail_status
        child_class = outcome.terminal_class.value
        rollback = _tier_rollback_applied(_outcome.child_run_dir(inputs.run_dir, operation_id))
    except Exception as exc:  # noqa: BLE001 - an unreadable child fails closed
        child_error = _error_text(exc)
    return CascadeResult(
        operation_id=operation_id,
        returncode=returncode,
        error=error,
        child_status=child_status,
        child_terminal_class=child_class,
        child_error=child_error,
        rollback_applied=rollback,
        budget_usd=float(inputs.task_budget_usd) - float(inputs.exploration_cost_usd),
        cancel_fired=cancel_event.is_set(),
    )


# ---------- settlement ----------


def validate_settlement(
    value: object,
    *,
    workspace: Path,
    tier_id: str,
    operation_id: str,
    task_key: str,
    base_commit: str,
    max_patch_bytes: int,
) -> dict[str, Any]:
    """Check one settlement attestation of the authoring checkout: its own
    digest, the identity it was asked for echoed back, no journal left, a
    complete recovery and a well-formed workspace patch binding."""

    if not isinstance(value, dict):
        raise CaptureSettlementError("the settlement attestation is missing")
    attestation = dict(value)
    digest = attestation.pop("attestation_sha256", None)
    if (
        digest != canonical_fingerprint(attestation)
        or attestation.get("schema_version") != TIER_MUTATION_SETTLEMENT_SCHEMA
        or attestation.get("settled") is not True
        or attestation.get("tier_id") != tier_id
        or attestation.get("operation_id") != operation_id
        or attestation.get("task_id") != task_key
        or attestation.get("ext_id") != task_key
        or Path(str(attestation.get("workspace", ""))).resolve() != workspace.resolve()
        or attestation.get("base_commit") != base_commit
        or attestation.get("max_patch_bytes") != max_patch_bytes
        or attestation.get("remaining_journal_manifests") != []
        or attestation.get("registry_clear") is not True
    ):
        raise CaptureSettlementError("the settlement identity or proof is invalid")
    recovery = attestation.get("journal_recovery")
    if not isinstance(recovery, dict) or recovery.get("failures") != []:
        raise CaptureSettlementError("the settlement recovery is incomplete")
    patch_sha = attestation.get("workspace_patch_sha256")
    patch_bytes = attestation.get("workspace_patch_bytes")
    files = attestation.get("workspace_files_modified")
    if (
        not isinstance(patch_sha, str)
        or _SHA256_HEX.match(patch_sha) is None
        or isinstance(patch_bytes, bool)
        or not isinstance(patch_bytes, int)
        or patch_bytes < 0
        or not isinstance(files, list)
        or not all(isinstance(path, str) for path in files)
        or not isinstance(attestation.get("spec_version"), int)
        or not isinstance(attestation.get("spec_hash"), str)
    ):
        raise CaptureSettlementError("the settlement workspace binding is invalid")
    if attestation.get("tier_run_id") is not None or attestation.get("tier_run_artifacts") != {}:
        raise CaptureSettlementError("the settlement names an unexpected child run")
    return dict(value)


_BOUND_FIELDS = (
    "workspace_patch_sha256",
    "workspace_patch_bytes",
    "workspace_files_modified",
    "spec_version",
    "spec_hash",
)


# ---------- capture ----------


@dataclass(frozen=True)
class CaptureSource:
    """Where the candidate is exported from and why. ``best_refused`` says
    why the gate's best snapshot was not used (``absent`` when none exists);
    it is ``None`` when the snapshot was used or not considered."""

    kind: str
    path: Path
    gate_seq: str | None = None
    gate_verdict: str | None = None
    mismatched: int | None = None
    rollback_applied: bool | None = None
    best_refused: str | None = None

    def to_payload(self) -> dict[str, object]:
        return {
            "source": self.kind,
            "gate_seq": self.gate_seq,
            "gate_verdict": self.gate_verdict,
            "mismatched": self.mismatched,
            "rollback_applied": self.rollback_applied,
            "best_refused": self.best_refused,
        }


def _usable_best(leased: Path) -> tuple[dict[str, Any] | None, str | None]:
    best_dir = leased / "gate" / "best"
    try:
        listed = os.lstat(best_dir)
    except FileNotFoundError:
        return None, "absent"
    if not stat.S_ISDIR(listed.st_mode):
        return None, "not_a_directory"
    record = _json_object(
        _read_small_file(leased / "gate" / "evidence" / gate.BEST_RECORD_NAME, _MAX_BEST_RECORD_BYTES)
    )
    if record is None or set(record) != _BEST_KEYS:
        return None, "record_unreadable"
    seq = record["seq"]
    verdict = record["verdict"]
    mismatched = record["mismatched"]
    digest = record["tree_digest"]
    if (
        not isinstance(seq, str)
        or _BEST_SEQ.match(seq) is None
        or verdict not in _BEST_VERDICTS
        or type(mismatched) is not int
        or mismatched < 0
        or not isinstance(digest, str)
    ):
        return None, "record_invalid"
    try:
        measured = tree.tree_digest_nofollow(best_dir)
    except (*tree.TREE_WALK_REFUSALS, OSError):
        return None, "digest_refused"
    if measured != digest:
        return None, "digest_mismatch"
    return record, None


def select_capture_source(
    *, leased: Path, authoring_returncode: int | None, rollback_applied: bool | None
) -> CaptureSource:
    """The deterministic capture source rule: the workspace after a
    successful authoring call; otherwise the gate's best snapshot when its
    digest equals the recorded one; otherwise the workspace as left."""

    authoring = leased / AUTHORING_DIRECTORY
    if authoring_returncode == 0:
        return CaptureSource(kind=CAPTURE_SOURCE_WORKSPACE, path=authoring)
    record, refused = _usable_best(leased)
    if record is not None:
        return CaptureSource(
            kind=CAPTURE_SOURCE_GATE_BEST,
            path=leased / "gate" / "best",
            gate_seq=record["seq"],
            gate_verdict=record["verdict"],
            mismatched=record["mismatched"],
            rollback_applied=rollback_applied,
        )
    return CaptureSource(
        kind=CAPTURE_SOURCE_WORKSPACE_AFTER_FAILURE,
        path=authoring,
        rollback_applied=rollback_applied,
        best_refused=refused,
    )


@dataclass(frozen=True)
class CaptureResult:
    """The capture: its source, the settlement proof, and either the export
    (``tree``, ``report``) or the walk's refusal (``refusal``), which the
    archive step turns into integrity findings."""

    source: CaptureSource
    settlement: dict[str, Any]
    tree: Path | None
    report: TreeCopyReport | None
    refusal: BaseException | None

    @property
    def refusal_rule(self) -> str | None:
        if self.refusal is None:
            return None
        rule = getattr(self.refusal, "rule", None)
        if rule is None:
            return "tree_changed"
        return str(getattr(rule, "value", rule))

    @property
    def refusal_path(self) -> str | None:
        if self.refusal is None:
            return None
        path = getattr(self.refusal, "path", None)
        return path if isinstance(path, str) else None

    def to_payload(self) -> dict[str, object]:
        return {
            **self.source.to_payload(),
            "settlement": {
                "patch_sha256": self.settlement.get("workspace_patch_sha256"),
                "patch_bytes": self.settlement.get("workspace_patch_bytes"),
                "files_modified": len(self.settlement.get("workspace_files_modified") or ()),
                "spec_version": self.settlement.get("spec_version"),
            },
            "files": None if self.report is None else self.report.files,
            "bytes": None if self.report is None else self.report.bytes,
            "links": None if self.report is None else self.report.links,
            "refusal": (
                None
                if self.refusal is None
                else {"rule": self.refusal_rule, "path": self.refusal_path}
            ),
        }


def capture_candidate(
    *,
    task_corpus: Corpus,
    leased: Path,
    task_key: str,
    base_commit: str,
    authoring_cid: str | None,
    authoring_returncode: int | None,
    rollback_applied: bool | None,
    prior_attestation: Mapping[str, Any] | None = None,
    prior_attestation_required: bool = False,
) -> CaptureResult:
    """Stop the authoring container, prove settlement, choose the source and
    export it once into ``<leased>/candidate-tree``.

    ``prior_attestation`` is the authoring call's own final settlement (the
    single call's); when given, the capture's proof must bind the same
    workspace patch and Spec. Raises ``CaptureSettlementError`` when anything
    cannot be proven; a refused export is returned, not raised."""

    authoring = leased / AUTHORING_DIRECTORY
    if authoring_cid is not None:
        try:
            stop_instance_container_strict(authoring_cid)
        except Exception as exc:
            raise CaptureSettlementError(
                f"the authoring container was not proven stopped: {_error_text(exc)}"
            ) from exc
    try:
        attestation = attest_mutation_journal_settlement(
            corpus=task_corpus,
            cwd=authoring,
            tier_id=CAPTURE_TIER_ID,
            operation_id=capture_operation_id(task_key),
            task_id=task_key,
            ext_id=task_key,
            expected_base_commit=base_commit,
            max_patch_bytes=MAX_PATCH_BYTES,
        )
    except Exception as exc:
        raise CaptureSettlementError(f"settlement failed: {_error_text(exc)}") from exc
    settlement = validate_settlement(
        attestation,
        workspace=authoring,
        tier_id=CAPTURE_TIER_ID,
        operation_id=capture_operation_id(task_key),
        task_key=task_key,
        base_commit=base_commit,
        max_patch_bytes=MAX_PATCH_BYTES,
    )
    if prior_attestation is None and prior_attestation_required:
        raise CaptureSettlementError("the authoring call's settlement is unproven")
    if prior_attestation is not None and any(
        prior_attestation.get(name) != settlement.get(name) for name in _BOUND_FIELDS
    ):
        raise CaptureSettlementError("the workspace changed after the authoring settlement")
    source = select_capture_source(
        leased=leased,
        authoring_returncode=authoring_returncode,
        rollback_applied=rollback_applied,
    )
    destination = leased / "candidate-tree"
    if os.path.lexists(destination):
        raise CaptureSettlementError("a candidate export already exists")
    try:
        report = tree.copy_tree_nofollow(
            source.path,
            destination,
            exclude_top=CAPTURE_EXCLUDE_TOP,
            max_bytes=submission.MAX_CONTENT_BYTES,
        )
    except tree.TREE_WALK_REFUSALS as exc:
        return CaptureResult(
            source=source, settlement=settlement, tree=None, report=None, refusal=exc
        )
    return CaptureResult(
        source=source, settlement=settlement, tree=destination, report=report, refusal=None
    )


# ---------- single call ----------


@dataclass(frozen=True)
class SingleCallResult:
    """What the one implementer call left. ``refused`` names a refusal
    before the call (no call was made); ``attestation`` is the call's final
    settlement proof, ``None`` with ``attestation_error`` when unproven."""

    operation_id: str
    returncode: int | None
    error: str | None
    refused: str | None
    attestation: dict[str, Any] | None
    attestation_error: str | None
    wall_cap_seconds: float
    development_budget: dict[str, Any] | None

    @property
    def status(self) -> str | None:
        """``setup_failed`` for a refusal before the call that leaves the
        task re-runnable; ``cascade_error`` for an earlier started call or an
        exception; ``None`` otherwise."""

        if self.refused == "single_call_start_marker_unwritable":
            return "setup_failed"
        if self.refused is not None or self.error is not None:
            return "cascade_error"
        return None

    def to_payload(self) -> dict[str, object]:
        return {
            "operation_id": self.operation_id,
            "returncode": self.returncode,
            "error": self.error,
            "refused": self.refused,
            "settled": self.attestation is not None,
            "attestation_error": self.attestation_error,
            "wall_cap_seconds": self.wall_cap_seconds,
            "development_budget": self.development_budget,
        }


def single_call_marker_path(task_corpus_dir: Path) -> Path:
    """The durable "call started" marker beside the per-task Corpus."""

    return Path(task_corpus_dir).parent / SINGLE_CALL_MARKER_NAME


def single_call_directive(intent: str) -> ImplementationDirective:
    """The plan-less directive of the one call: the build script at the top
    and every source below ``src``, which the call creates (the trailing
    separator makes that root recursive before the directory exists)."""

    return ImplementationDirective(
        slice_id=SINGLE_CALL_SLICE_ID,
        intent=intent,
        files_in_scope=(),
        creates_paths=SINGLE_CALL_CREATES_PATHS,
        verify_mode="tests",
        blast_radius={},
    )


def single_call_budget_policy(task_budget_usd: float, wall_cap: float) -> DevelopmentBudgetPolicy:
    """DeepSWE's one-call policy with the call's wall seconds cut to
    ``wall_cap``."""

    return shrink_role_walls(_single_call_development_budget_policy(task_budget_usd), wall_cap)


def run_single_call(
    *,
    args: argparse.Namespace,
    run_dir: Path,
    task_corpus: Corpus,
    authoring_ws: Path,
    authoring_cid: str,
    deadline: TaskDeadline,
    task_budget_usd: float,
    task_key: str,
    base_commit: str,
) -> SingleCallResult:
    """Make the one implementer call of arm C as a saga child of the task's
    run, then prove the checkout's settlement. A marker written before the
    call makes a later attempt refuse instead of calling again."""

    wall_cap = require_time(deadline.bound("single_call", SINGLE_CALL_WALL_CAP_SECONDS))
    operation_id = single_call_operation_id(task_key)
    spec_dir = Path(task_corpus.spec_dir)
    marker = single_call_marker_path(spec_dir)

    def refused(reason: str, error: str | None = None) -> SingleCallResult:
        return SingleCallResult(
            operation_id=operation_id,
            returncode=None,
            error=error,
            refused=reason,
            attestation=None,
            attestation_error=None,
            wall_cap_seconds=wall_cap,
            development_budget=None,
        )

    if os.path.lexists(marker):
        return refused("single_call_already_started")
    spec = task_corpus.latest_spec()
    if spec is None:
        return refused("single_call_spec_missing")
    ledger = DevelopmentBudgetLedger(single_call_budget_policy(task_budget_usd, wall_cap))
    namespace = argparse.Namespace(
        spec=spec_dir,
        slice_id=SINGLE_CALL_SLICE_ID,
        backend_config=args.backend_config,
        max_turns=args.max_turns,
        budget_usd=task_budget_usd,
        backend_limit_mode=getattr(args, "backend_limit_mode", None),
        backend_limit_deadline_seconds=_deadline_seconds(
            getattr(args, "backend_limit_deadline_seconds", None), wall_cap
        ),
        diagnostic_cost_policy=None,
        # As in DeepSWE's single call: a reply cut at the output limit costs
        # one turn of the one call instead of ending it (bounded inside
        # max_turns by the backend).
        output_limit_continuation=True,
    )
    try:
        write_atomic_bytes(
            marker,
            json.dumps(
                {
                    "schema_version": SINGLE_CALL_MARKER_SCHEMA,
                    "task_key": task_key,
                    "operation_id": operation_id,
                },
                sort_keys=True,
            ).encode("ascii")
            + b"\n",
        )
    except OSError as exc:
        return refused("single_call_start_marker_unwritable", _error_text(exc))
    returncode: int | None = None
    error: str | None = None
    try:
        with _outcome.child_operation(run_dir, operation_id=operation_id, workflow="implement"):
            returncode = int(
                run_implement(
                    namespace,
                    cwd=authoring_ws,
                    directive=single_call_directive(spec.intent),
                    system_prompt=starter_spec.IMPL_SYSTEM_PROMPT,
                    development_budget_ledger=ledger,
                    container_id=authoring_cid,
                    container_workdir=WORKSPACE_DESTINATION,
                    read_call_limit=SINGLE_CALL_READ_CALL_LIMIT,
                )
            )
    except Exception as exc:  # noqa: BLE001 - recorded as the task's cascade error
        error = _error_text(exc)
    attestation: dict[str, Any] | None = None
    attestation_error: str | None = None
    try:
        attestation = validate_settlement(
            attest_mutation_journal_settlement(
                corpus=task_corpus,
                cwd=authoring_ws,
                tier_id=SINGLE_CALL_TIER_ID,
                operation_id=operation_id,
                task_id=task_key,
                ext_id=task_key,
                expected_base_commit=base_commit,
                max_patch_bytes=MAX_PATCH_BYTES,
            ),
            workspace=authoring_ws,
            tier_id=SINGLE_CALL_TIER_ID,
            operation_id=operation_id,
            task_key=task_key,
            base_commit=base_commit,
            max_patch_bytes=MAX_PATCH_BYTES,
        )
    except Exception as exc:  # noqa: BLE001 - capture then fails closed
        attestation_error = _error_text(exc)
    return SingleCallResult(
        operation_id=operation_id,
        returncode=returncode,
        error=error,
        refused=None,
        attestation=attestation,
        attestation_error=attestation_error,
        wall_cap_seconds=wall_cap,
        development_budget=ledger.to_summary(),
    )


__all__ = [
    "CAPTURE_SOURCE_GATE_BEST",
    "CAPTURE_SOURCE_WORKSPACE",
    "CAPTURE_SOURCE_WORKSPACE_AFTER_FAILURE",
    "MAX_PATCH_BYTES",
    "CaptureResult",
    "CaptureSettlementError",
    "CaptureSource",
    "CascadeBudgetExhausted",
    "CascadeInputs",
    "CascadeResult",
    "DeadlineCheckpointHook",
    "PlanPathRefused",
    "SingleCallResult",
    "TaskDeadlineCheckpointStop",
    "architect_kwargs",
    "architect_operation_id",
    "capture_candidate",
    "forbidden_plan_path",
    "gate_metadata",
    "plan_transform",
    "run_cascade",
    "run_single_call",
    "select_capture_source",
    "single_call_directive",
    "single_call_marker_path",
    "single_call_operation_id",
    "validate_settlement",
]
