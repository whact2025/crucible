# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Run ProgramBench tasks: probe the reference, author with the cascade, replay, and dispatch to the external evaluator.

One command with mutually exclusive modes:

``--list``
    Print the verified selection (development task first, then the scored
    tasks). No run is opened.
``--dry-run``
    Print the settings and the steps each selected task would take. No
    Docker, no model.
``--implement``
    Run the selected tasks serially under one run: each task is probed,
    authored (arm B and ``dryrun`` with the Architect cascade, arm C with one
    implementer call), captured once, replayed and then held or issued as
    one attempt in the evaluation ledger, with a dispatch bundle for the
    external evaluator. The routing is frozen once per run; any route that
    lets an adapter take in project instruction files refuses the run.
``--ingest``
    Bind one evaluator counts line to its attempt.
``--freeze {selection,cascade}``
    Record a frozen settings document in the ledger.
``--report OUT``
    Write the paired suite report from the ledger.

The command never runs the evaluator: grading happens on another host and
its counts line comes back through ``--ingest``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import hashlib
import logging
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from assay import Spec
from assay.corpus.runs import RunHandle, RunResult
from assay.corpus.store import Corpus
from assay.types.spec import ProjectContext

from crucible.backends.config import (
    BackendRouting,
    bind_routing_snapshot,
    load_routing,
    routing_feature_fingerprint,
    routing_fingerprint,
    routing_source_fingerprint,
)
from crucible.common.benchmark_runtime import canonical_fingerprint
from crucible.common.storage_quota import KernelQuotaBackend
from crucible.common.task_deadline import (
    MAX_TASK_LIMIT_SECONDS,
    TaskDeadlineExpired,
    TaskDeadlineSpec,
)
from crucible.products.deepswe.instance_container import (
    check_disk_headroom,
    docker_available,
    reconcile_orphans,
)
from crucible.products.programbench import containers
from crucible.products.programbench import eval as pb_eval
from crucible.products.programbench.dataset import ProgramBenchSelection, ProgramBenchTask
from crucible.workflows import _outcome
from crucible.workflows import _programbench_cascade as cascade
from crucible.workflows import _programbench_probes as probes
from crucible.workflows import _programbench_records as records
from crucible.workflows import _programbench_signals as signals
from crucible.workflows import _programbench_task as task_mod
from crucible.workflows._args import (
    add_backend_limit_args,
    nonnegative_budget_arg,
    positive_budget_arg,
    positive_int_arg,
    validate_backend_limit_args,
)
from crucible.workflows._plan_competition import DEFAULT_PLANNER_COUNT, planner_count_arg
from crucible.workflows._run import FailureTerminal, open_run_with_capture
from crucible.workflows.deepswe import (
    _deepswe_development_budget_policy,
    _single_call_development_budget_policy,
)

logger = logging.getLogger(__name__)

WORKFLOW = "programbench"
PROJECT_NAME = "programbench"
PROJECT_REPO_URL = "https://programbench.invalid/"

MODE_LIST = "list"
MODE_DRY_RUN = "dry_run"
MODE_IMPLEMENT = "implement"
MODE_INGEST = "ingest"
MODE_FREEZE = "freeze"
MODE_REPORT = "report"

ARM_B = "B"
ARM_C = "C"
ARM_DRYRUN = "dryrun"
ARMS = (ARM_B, ARM_C, ARM_DRYRUN)

DEFAULT_EXPLORATION_ROUNDS = probes.MAX_EXPLORATION_ROUNDS
DEFAULT_TASK_WALL_SECONDS = 21_600
DEFAULT_STORAGE_LIMIT_MB = 8_192
DEFAULT_CPUS = 8
DEFAULT_MEMORY_MB = 16_384
DEFAULT_MAX_TURNS = 90

EXPLORATION_SAFETY_SCHEMA = "crucible.programbench.exploration-safety.v1"
SETTINGS_SCHEMA = "crucible.programbench.run-settings.v1"
ROUTING_RULE = "no_trusted_project_instructions"
PRICING_IDENTITY_UNBOUND = records.PRICING_IDENTITY_UNBOUND
"""Why ``pricing_identity`` is ``None`` in the settings and every task
fingerprint; the run summary states it beside the settings, and a report
run's outcome states it beside the report."""
CUT_REPLY_RULE = (
    "tier:first-call,incomplete-terminal-recovery,build-retry;"
    "single-call:whole-call"
)
"""A readable name, in the run settings, for the calls that ask to go on
after a reply cut at the reply limit. Asking is the OpenAI-compatible
backend's opt-in and has that backend's bounds: three consecutive cut
replies without a tool call (not counted while an implementer's latest write
is outstanding after the first third of its turns), the last turn and the
budget cap end the call.
In the cascade the rule is the tier workflow's own: its first implementer
call for a slice, its incomplete-terminal recovery call and its
build-feedback retries ask, and no other cascade call does. The single call
asks for its whole call. What a call gets without asking is the backend's:
write-only turns while an implementer's latest write is not accepted, then
the max-turns signal; a planner draft may keep a finished forced answer, and
a review cut this way is asked once more. A test pins the name against the
tier's call sites, so that the name changes when the rule does."""
TRUSTED_INSTRUCTIONS_KEY = "trusted_project_instructions"

MAX_INPUT_FILE_BYTES = 1024 * 1024
_MAX_ERROR_CHARS = 2_000
_REASON = re.compile(r"[\x20-\x7e]{1,200}\Z")

# Run statuses.
STATUS_COMPLETE = "programbench_complete"
STATUS_LIST_COMPLETE = "complete"
STATUS_DRY_RUN_COMPLETE = "dry_run_complete"
STATUS_TASKS_FAILED = "tasks_failed"
STATUS_RETRYABLE_TASKS_FAILED = "retryable_tasks_failed"
STATUS_AGGREGATE_REACHED = "aggregate_budget_reached"
STATUS_AGGREGATE_EXCEEDED = "aggregate_budget_exceeded"
STATUS_COST_INCOMPLETE = "cost_incomplete"
STATUS_ROUTING_REFUSED = "programbench_routing_refused"
STATUS_DATASET_MISSING = "dataset_missing"
STATUS_DATASET_INVALID = "dataset_invalid"
STATUS_NO_TASKS_MATCHED = "no_tasks_matched"
STATUS_SETUP_ERROR = "setup_error"
STATUS_RUNTIME_REQUIRED = "container_runtime_required"
STATUS_PREFLIGHT_FAILED = "container_preflight_failed"

RETRYABLE_TASK_STATUSES = (
    records.STATUS_STORAGE_UNAVAILABLE,
    records.STATUS_SETUP_FAILED,
    records.STATUS_LEASE_BUSY,
)
LATER_TASK_STATUSES = (
    records.STATUS_DEADLINE_EXPIRED,
    records.STATUS_STORAGE_EXCEEDED,
    records.STATUS_BUDGET_EXHAUSTED,
    records.STATUS_INTEGRITY_HELD,
    records.STATUS_NO_CANDIDATE,
)

RUN_STATUSES = frozenset(
    {
        STATUS_COMPLETE,
        records.STATUS_CLEANUP_FAILED,
        STATUS_TASKS_FAILED,
        STATUS_RETRYABLE_TASKS_FAILED,
        STATUS_AGGREGATE_REACHED,
        STATUS_AGGREGATE_EXCEEDED,
        STATUS_COST_INCOMPLETE,
        *LATER_TASK_STATUSES,
        STATUS_LIST_COMPLETE,
        STATUS_DRY_RUN_COMPLETE,
        records.INGESTED_STATUS,
        records.INGEST_REFUSED_STATUS,
        records.FREEZE_RECORDED_STATUS,
        records.REPORT_WRITTEN_STATUS,
        STATUS_DATASET_MISSING,
        STATUS_DATASET_INVALID,
        STATUS_NO_TASKS_MATCHED,
        STATUS_ROUTING_REFUSED,
        STATUS_SETUP_ERROR,
        STATUS_RUNTIME_REQUIRED,
        STATUS_PREFLIGHT_FAILED,
    }
)
"""Every status a ProgramBench run can end with."""

REF_LIST_KEYS = (
    "observation_batch_refs",
    "submission_archive_refs",
    "integrity_report_refs",
    "attempt_refs",
)

TASK_STEPS = (
    "storage_lease",
    "pull",
    "derive_reference",
    "pristine",
    "populate",
    "task_corpus",
    "seed_survey",
    "exploration",
    "materialise",
    "authoring_container",
    "cascade_or_single_call",
    "capture",
    "archive",
    "replay",
    "issue",
    "storage_close",
    "teardown",
)


class ProgramBenchInputError(ValueError):
    """An input file of the command is refused."""


def _utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


# ---------- arguments ----------


def _reason_arg(value: str) -> str:
    if not _REASON.fullmatch(value):
        raise argparse.ArgumentTypeError("must be 1 to 200 printable ASCII characters")
    return value


def _exploration_rounds_arg(value: str) -> int:
    rounds = int(value)
    if not 0 <= rounds <= probes.MAX_EXPLORATION_ROUNDS:
        raise argparse.ArgumentTypeError(
            f"must be from 0 to {probes.MAX_EXPLORATION_ROUNDS}"
        )
    return rounds


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="crucible programbench",
        description=(__doc__ or "").splitlines()[0],
    )
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--list", action="store_true", dest="list_only",
        help="Print the verified selection and exit.",
    )
    mode.add_argument(
        "--dry-run", action="store_true",
        help="Print the settings and planned steps per task; no Docker, no model.",
    )
    mode.add_argument(
        "--implement", action="store_true",
        help="Run the selected tasks serially under one run.",
    )
    mode.add_argument(
        "--ingest", action="store_true",
        help="Bind one evaluator counts line (--line-file) to its attempt.",
    )
    mode.add_argument(
        "--freeze", choices=("selection", "cascade"), default=None,
        help="Record a frozen settings document (--settings-file) in the ledger.",
    )
    mode.add_argument(
        "--report", type=Path, default=None, metavar="OUT",
        help="Write the paired suite report from the ledger to OUT.",
    )
    p.add_argument(
        "--spec", required=True, type=Path,
        help="Workspace spec root: the ledger, the per-task Corpora and the runs live below it.",
    )
    p.add_argument("--tasks-root", type=Path, default=None, help="Directory of the task files.")
    p.add_argument(
        "--selection", type=Path, default=None,
        help="Selection record; recomputed from --tasks-root and refused on any difference.",
    )
    p.add_argument(
        "--task-id", action="append", default=[],
        help="A selected task to run or list; repeatable.",
    )
    p.add_argument("--arm", choices=ARMS, default=None, help="Arm label of this run.")
    p.add_argument(
        "--tests-revision", default=None,
        help="Revision of the hidden tests the attempts are issued against.",
    )
    p.add_argument(
        "--budget-usd-per-task", type=positive_budget_arg, default=None,
        help="USD cap of one task (exploration and authoring together).",
    )
    p.add_argument(
        "--budget-usd", type=nonnegative_budget_arg, default=None,
        help="Aggregate USD budget of the run; no task starts once it is spent.",
    )
    p.add_argument(
        "--lifecycle-out", type=Path, default=None,
        help="Lifecycle JSONL: one row per attempt, read again on resume.",
    )
    p.add_argument(
        "--single-call", action="store_true", dest="single_call",
        help="Author with one implementer call (required for arm C, refused otherwise).",
    )
    p.add_argument(
        "--image-digests", type=Path, default=None,
        help="JSON object mapping each task id to its full repo@sha256 image reference.",
    )
    p.add_argument(
        "--exploration-rounds", type=_exploration_rounds_arg, default=None,
        help=(
            f"Explorer rounds per task, 0 to {probes.MAX_EXPLORATION_ROUNDS} "
            f"(default {DEFAULT_EXPLORATION_ROUNDS}; 0 with --single-call)."
        ),
    )
    p.add_argument(
        "--exploration-safety", type=Path, default=None,
        help="Exploration-safety file; required when --exploration-rounds is above 0.",
    )
    p.add_argument(
        "--task-wall-seconds", type=positive_int_arg, default=DEFAULT_TASK_WALL_SECONDS,
        help=f"Wall-clock limit of one task (default {DEFAULT_TASK_WALL_SECONDS}).",
    )
    p.add_argument(
        "--storage-limit-mb", type=positive_int_arg, default=DEFAULT_STORAGE_LIMIT_MB,
        help=f"Storage lease of one task in MiB (default {DEFAULT_STORAGE_LIMIT_MB}).",
    )
    p.add_argument(
        "--cpus", type=positive_int_arg, default=DEFAULT_CPUS,
        help=f"CPUs of each task container (default {DEFAULT_CPUS}).",
    )
    p.add_argument(
        "--memory-mb", type=positive_int_arg, default=DEFAULT_MEMORY_MB,
        help=f"Memory of each task container in MiB (default {DEFAULT_MEMORY_MB}).",
    )
    p.add_argument(
        "--planner-count", type=planner_count_arg, default=DEFAULT_PLANNER_COUNT,
        help=f"Independent plans per task (default {DEFAULT_PLANNER_COUNT}).",
    )
    p.add_argument(
        "--max-turns", type=positive_int_arg, default=DEFAULT_MAX_TURNS,
        help=f"Turn limit of every planner and implementer invocation (default {DEFAULT_MAX_TURNS}).",
    )
    p.add_argument(
        "--backend-config", type=Path, default=None,
        help="Backend routing YAML overriding discovery.",
    )
    add_backend_limit_args(p)
    p.add_argument(
        "--rerun-reason", type=_reason_arg, default=None,
        help="Recorded reason that lets a cascade_error task, or a drifted one, run again.",
    )
    p.add_argument(
        "--skip-disk-check", action="store_true",
        help="Skip the free-disk floor checks.",
    )
    p.add_argument("--line-file", type=Path, default=None, help="The evaluator counts line (--ingest).")
    p.add_argument(
        "--settings-file", type=Path, default=None, help="The settings document (--freeze).",
    )
    p.add_argument(
        "--arms", nargs="+", choices=pb_eval.ARMS, default=None,
        help="Arms the report compares (--report).",
    )
    p.add_argument("--usage-file", type=Path, default=None, help="Usage rows for the report.")
    return p


def _require(p: argparse.ArgumentParser, args: argparse.Namespace, mode: str, names: Sequence[str]) -> None:
    for name in names:
        value = getattr(args, name.lstrip("-").replace("-", "_"))
        if value is None or value == []:
            p.error(f"{mode} requires {name}")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = _build_parser()
    args = p.parse_args(argv)
    validate_backend_limit_args(p, args)
    if args.diagnostic_cost_policy is not None:
        p.error("--diagnostic-cost-policy is not supported by programbench")
    if args.list_only:
        args.mode = MODE_LIST
        _require(p, args, "--list", ("--tasks-root", "--selection"))
    elif args.dry_run:
        args.mode = MODE_DRY_RUN
        _require(p, args, "--dry-run", ("--tasks-root", "--selection"))
    elif args.implement:
        args.mode = MODE_IMPLEMENT
        _require(
            p,
            args,
            "--implement",
            (
                "--tasks-root",
                "--selection",
                "--task-id",
                "--arm",
                "--tests-revision",
                "--budget-usd-per-task",
                "--lifecycle-out",
            ),
        )
        if args.arm == ARM_C and not args.single_call:
            p.error("arm C requires --single-call")
        if args.single_call and args.arm != ARM_C:
            p.error("--single-call is only for arm C")
        if args.single_call:
            if args.exploration_rounds not in (None, 0):
                p.error("--single-call runs no exploration; --exploration-rounds must be 0")
            args.exploration_rounds = 0
        elif args.exploration_rounds is None:
            args.exploration_rounds = DEFAULT_EXPLORATION_ROUNDS
        if args.exploration_rounds > 0 and args.exploration_safety is None:
            p.error("--exploration-rounds above 0 requires --exploration-safety")
        if args.task_wall_seconds > MAX_TASK_LIMIT_SECONDS:
            p.error(f"--task-wall-seconds must be at most {MAX_TASK_LIMIT_SECONDS}")
        if not str(args.tests_revision).strip():
            p.error("--tests-revision must not be empty")
    elif args.ingest:
        args.mode = MODE_INGEST
        _require(p, args, "--ingest", ("--line-file",))
    elif args.freeze is not None:
        args.mode = MODE_FREEZE
        _require(p, args, "--freeze", ("--settings-file", "--selection", "--tasks-root"))
    else:
        args.mode = MODE_REPORT
        _require(p, args, "--report", ("--arms",))
    for field in (
        "spec",
        "tasks_root",
        "selection",
        "lifecycle_out",
        "image_digests",
        "exploration_safety",
        "backend_config",
        "line_file",
        "settings_file",
        "report",
        "usage_file",
    ):
        value = getattr(args, field, None)
        if value is not None:
            setattr(args, field, Path(value).expanduser().resolve())
    return args


# ---------- inputs ----------


def _read_input(path: Path, *, label: str) -> bytes:
    try:
        return records.read_bounded(path, limit=MAX_INPUT_FILE_BYTES)
    except FileNotFoundError:
        raise ProgramBenchInputError(f"the {label} file does not exist") from None
    except records.ProgramBenchRecordError as exc:
        raise ProgramBenchInputError(f"the {label} file is refused: {exc}") from None


@dataclasses.dataclass(frozen=True)
class ExplorationSafety:
    """The per-task statements of the exploration-safety file and its sha256.

    A task may be explored only when its entry exists and says the program
    starts no command named in its input."""

    allowed: Mapping[str, bool]
    sha256: str

    def allows(self, task_id: str) -> bool:
        return self.allowed.get(task_id, False) is True


def load_exploration_safety(path: Path) -> ExplorationSafety:
    """Read ``{"schema": EXPLORATION_SAFETY_SCHEMA, "tasks": {<task id>:
    {"runs_input_commands": bool, "basis": str}}}``, refusing anything else."""

    data = _read_input(path, label="exploration-safety")
    try:
        payload = records.strict_json(data, label="exploration-safety file")
    except records.ProgramBenchRecordError as exc:
        raise ProgramBenchInputError(str(exc)) from None
    if (
        type(payload) is not dict
        or set(payload) != {"schema", "tasks"}
        or payload["schema"] != EXPLORATION_SAFETY_SCHEMA
        or type(payload["tasks"]) is not dict
    ):
        raise ProgramBenchInputError("the exploration-safety file does not have its schema")
    allowed: dict[str, bool] = {}
    for task_id, entry in payload["tasks"].items():
        if (
            type(entry) is not dict
            or set(entry) != {"runs_input_commands", "basis"}
            or type(entry["runs_input_commands"]) is not bool
            or type(entry["basis"]) is not str
            or not entry["basis"].strip()
            or len(entry["basis"]) > _MAX_ERROR_CHARS
        ):
            raise ProgramBenchInputError("an exploration-safety entry does not have its fields")
        allowed[task_id] = entry["runs_input_commands"] is False
    return ExplorationSafety(allowed=allowed, sha256=hashlib.sha256(data).hexdigest())


def load_image_digests(path: Path) -> dict[str, str]:
    """Read a JSON object mapping task ids to full ``repo@sha256:<hex>``
    references."""

    data = _read_input(path, label="image-digests")
    try:
        payload = records.strict_json(data, label="image-digests file")
    except records.ProgramBenchRecordError as exc:
        raise ProgramBenchInputError(str(exc)) from None
    if type(payload) is not dict:
        raise ProgramBenchInputError("the image-digests file must be a JSON object")
    pins: dict[str, str] = {}
    for task_id, reference in payload.items():
        if type(reference) is not str:
            raise ProgramBenchInputError("an image-digests entry must be a string")
        try:
            records.split_pinned_reference(reference)
        except records.ProgramBenchRecordError as exc:
            raise ProgramBenchInputError(str(exc)) from None
        pins[task_id] = reference
    return pins


def trusted_instruction_routes(routing: BackendRouting) -> tuple[str, ...]:
    """Names of the routes whose adapter takes in project instruction files.

    A role inherits the default's ``extra`` unless it sets its own, so the
    default is checked as well as every role."""

    found: list[str] = []
    candidates = [("default", routing.default), *sorted(routing.roles.items())]
    for name, config in candidates:
        extra = getattr(config, "extra", None) or {}
        if isinstance(extra, Mapping) and extra.get(TRUSTED_INSTRUCTIONS_KEY) is True:
            found.append(name)
    return tuple(found)


def _ordered_tasks(selection: ProgramBenchSelection) -> tuple[ProgramBenchTask, ...]:
    return (selection.development, *selection.scored)


def _role_of(selection: ProgramBenchSelection, task: ProgramBenchTask) -> str:
    return "development" if task.task_id == selection.development.task_id else "scored"


def select_requested(
    selection: ProgramBenchSelection, task_ids: Sequence[str]
) -> tuple[ProgramBenchTask, ...] | None:
    """The requested tasks in selection order, or ``None`` when any requested
    id is not a selected task. An empty request selects every task."""

    ordered = _ordered_tasks(selection)
    if not task_ids:
        return ordered
    known = {task.task_id for task in ordered}
    if any(task_id not in known for task_id in task_ids):
        return None
    wanted = set(task_ids)
    return tuple(task for task in ordered if task.task_id in wanted)


def _development_policy_digest(args: argparse.Namespace) -> str:
    budget = float(args.budget_usd_per_task)
    if args.single_call:
        policy = _single_call_development_budget_policy(budget)
    else:
        policy = _deepswe_development_budget_policy(budget, planner_count=int(args.planner_count))
    return canonical_fingerprint(dataclasses.asdict(policy))


def run_settings(
    args: argparse.Namespace,
    *,
    selection: ProgramBenchSelection,
    safety: ExplorationSafety | None,
    routing_identity: str | None,
    driver_sha256: str,
) -> dict[str, Any]:
    """The frozen settings of an implement run (the summary's ``settings``,
    also bound into every task fingerprint)."""

    return {
        "schema": SETTINGS_SCHEMA,
        "arm": args.arm,
        "single_call": bool(args.single_call),
        "deadline": TaskDeadlineSpec(limit_seconds=int(args.task_wall_seconds)).to_dict(),
        "breach": False,
        "planner_count": int(args.planner_count),
        "max_turns": int(args.max_turns),
        "cut_reply_rule": CUT_REPLY_RULE,
        "exploration_rounds": int(args.exploration_rounds),
        "exploration_share": probes.EXPLORATION_SHARE,
        "exploration_safety_sha256": None if safety is None else safety.sha256,
        "routing_rule": ROUTING_RULE,
        "routing_fingerprint": routing_identity,
        "storage_limit_mb": int(args.storage_limit_mb),
        "cpus": int(args.cpus),
        "memory_mb": int(args.memory_mb),
        "budget_usd_per_task": float(args.budget_usd_per_task),
        "backend_limit_mode": args.backend_limit_mode,
        "backend_limit_deadline_seconds": args.backend_limit_deadline_seconds,
        "driver_sha256": driver_sha256,
        "shim_sha256": pb_eval.shim_file_sha256(),
        "tests_revision": str(args.tests_revision),
        "selection_identity": selection.identity_sha256,
        "max_patch_bytes": cascade.MAX_PATCH_BYTES,
        "max_gate_evidence_bytes": task_mod.MAX_GATE_EVIDENCE_BYTES,
        "pricing_identity": None,
        "pricing_identity_unbound": PRICING_IDENTITY_UNBOUND,
    }


# ---------- corpus and run files ----------


def _open_or_create_corpus(spec_dir: Path) -> Corpus:
    """Open the workspace Corpus, publishing a version-0 root Spec when it
    has none (per-task Corpora live below it and anchor on it)."""

    spec_dir.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(spec_dir)
    if corpus.latest_spec() is None:
        corpus.put_spec(
            Spec(
                version=0,
                parent=None,
                root=None,
                schema_version=1,
                project_context=ProjectContext(
                    project=PROJECT_NAME,
                    repo_url=PROJECT_REPO_URL,
                    base_commit="0" * 40,
                    branch=None,
                    submodule_path=None,
                    runners={},
                ),
                execution=None,
                intent="ProgramBench workflow root spec (auto-synthesized).",
                constraints=(),
                done_criteria=(),
                plan_policy=None,
            )
        )
    return corpus


def derive_run_status(
    task_summaries: Sequence[Mapping[str, Any]], halt_reason: str | None
) -> str:
    """The run status: ``programbench_complete`` when every task is
    ``submitted`` and nothing halted the loop; otherwise the first present
    of: a failed clean-up, a cascade error or an interrupted task, a retryable task failure, an
    aggregate budget halt, incomplete cost accounting, then the task
    statuses in the order of ``LATER_TASK_STATUSES``."""

    statuses = [str(item.get("status")) for item in task_summaries]
    cleanup_failed = any(
        item.get("cleanup_status") == task_mod.CLEANUP_FAILED
        or item.get("status") == records.STATUS_CLEANUP_FAILED
        for item in task_summaries
    )
    if (
        halt_reason is None
        and statuses
        and all(status == records.STATUS_SUBMITTED for status in statuses)
        and not cleanup_failed
    ):
        return STATUS_COMPLETE
    if cleanup_failed:
        return records.STATUS_CLEANUP_FAILED
    if records.STATUS_CASCADE_ERROR in statuses or records.STATUS_INTERRUPTED in statuses:
        return STATUS_TASKS_FAILED
    if any(status in RETRYABLE_TASK_STATUSES for status in statuses):
        return STATUS_RETRYABLE_TASKS_FAILED
    if halt_reason in (STATUS_AGGREGATE_REACHED, STATUS_AGGREGATE_EXCEEDED):
        return halt_reason
    if halt_reason == STATUS_COST_INCOMPLETE or any(
        item.get("cost_incomplete") is True for item in task_summaries
    ):
        return STATUS_COST_INCOMPLETE
    for status in LATER_TASK_STATUSES:
        if status in statuses:
            return status
    return STATUS_TASKS_FAILED


def _emit_summary(
    handle: RunHandle,
    args: argparse.Namespace,
    task_summaries: Sequence[Mapping[str, Any]],
    status: str,
    *,
    halt_reason: str | None = None,
    settings: Mapping[str, Any] | None = None,
    error: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> None:
    """Write ``summary.json``. Every task's record refs are lifted to the
    top-level ``*_refs`` lists, which the run outcome collects."""

    handle.write_summary(
        _summary_payload(
            args, task_summaries, status, halt_reason=halt_reason, settings=settings, error=error, extra=extra
        )
    )


def _summary_payload(
    args: argparse.Namespace,
    task_summaries: Sequence[Mapping[str, Any]],
    status: str,
    *,
    halt_reason: str | None = None,
    settings: Mapping[str, Any] | None = None,
    error: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    refs: dict[str, list[str]] = {key: [] for key in REF_LIST_KEYS}
    for item in task_summaries:
        for key in REF_LIST_KEYS:
            values = item.get(key)
            if isinstance(values, list):
                refs[key].extend(value for value in values if isinstance(value, str))
    cost_total = 0.0
    for item in task_summaries:
        value = item.get("cost_usd")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            cost_total += float(value)
    payload: dict[str, Any] = {
        "workflow": WORKFLOW,
        "status": status,
        "mode": getattr(args, "mode", None),
        "arm": getattr(args, "arm", None),
        "settings": None if settings is None else dict(settings),
        "halt_reason": halt_reason,
        "error": error,
        "cost_total_usd": cost_total,
        "cost_incomplete": any(item.get("cost_incomplete") is True for item in task_summaries),
        **{key: list(dict.fromkeys(values)) for key, values in refs.items()},
        "tasks": [dict(item) for item in task_summaries],
    }
    if extra:
        payload.update(extra)
    return payload


def _finalize(
    handle: RunHandle,
    status: str,
    *,
    cost_usd: float = 0.0,
    error: BaseException | str | None = None,
) -> None:
    error_text = None if error is None else str(error)[:_MAX_ERROR_CHARS]
    error_kind: str | None = None
    if status == records.STATUS_DEADLINE_EXPIRED:
        error_kind = TaskDeadlineExpired.error_kind
    elif isinstance(error, BaseException):
        error_kind = type(error).__name__
    handle.finalize(
        RunResult(
            status=status,
            duration_s=handle.elapsed_s,
            cost_usd=cost_usd,
            error_kind=error_kind,
            error_message=error_text,
        )
    )


def _finalize_early(
    handle: RunHandle,
    args: argparse.Namespace,
    *,
    status: str,
    error: BaseException | str | None,
    settings: Mapping[str, Any] | None = None,
) -> int:
    """Publish the summary, a terminal event and the result of a run that
    ended before any task started."""

    text = None if error is None else str(error)[:_MAX_ERROR_CHARS]
    _emit_summary(handle, args, [], status, halt_reason=status, settings=settings, error=text)
    handle.write_event({"phase": "terminal", "status": status, "error": text})
    _finalize(handle, status, error=error)
    return 2 if status in (STATUS_ROUTING_REFUSED, STATUS_RUNTIME_REQUIRED) else 1


# ---------- implement ----------


@dataclasses.dataclass
class _RunProgress:
    """What an implement run has done so far, kept where the run's terminal
    can read it when an exception (an interrupt, a termination signal turned
    into one) ends the run before its summary is written."""

    args: argparse.Namespace | None = None
    rows: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    settings: Mapping[str, Any] | None = None
    tasks_selected: int | None = None

    def cost_usd(self) -> float:
        """The known spend: the sum of the task rows' costs."""

        return sum(
            float(row["cost_usd"])
            for row in self.rows
            if isinstance(row.get("cost_usd"), (int, float)) and not isinstance(row.get("cost_usd"), bool)
        )

    def terminal(self, exc: BaseException) -> FailureTerminal:
        """The run's terminal after ``exc``: ``cancelled`` for an interrupt,
        ``failed`` otherwise, with the task rows so far. The cost is always a
        lower bound (a task may have been cut in the middle), and it carries
        accounting debt when a row's cost is incomplete; an interrupted task
        that had called a model always marks its cost incomplete."""

        interrupted = isinstance(exc, KeyboardInterrupt)
        status = "cancelled" if interrupted else "failed"
        selected = self.tasks_selected
        payload = _summary_payload(
            self.args if self.args is not None else argparse.Namespace(),
            self.rows,
            status,
            halt_reason="interrupted" if interrupted else "exception",
            settings=self.settings,
            extra={
                "tasks_selected": selected,
                "tasks_not_started": None if selected is None else selected - len(self.rows),
            },
        )
        # The generic terminal owns these fields.
        payload.pop("workflow", None)
        payload.pop("status", None)
        payload.update(
            {
                "cost_usd_is_lower_bound": True,
                "accounting_debt": bool(payload.get("cost_incomplete")),
                "signal": signals.received_signal(),
            }
        )
        return FailureTerminal(status=status, summary_fields=payload)


def _skeleton_row(
    task: ProgramBenchTask, arm: str, status: str, *, budget_usd: float, error: str | None
) -> dict[str, Any]:
    """The summary row of a task that ran no attempt (skipped, refused, a
    busy lease, a failed checkpoint): every task summary key, with the
    attempt's fields empty, so every row of ``summary.tasks`` has one
    shape."""

    return task_mod.TaskSummary(
        task_id=task.task_id,
        task_key=records.task_key(task.task_id),
        arm=arm,
        status=status,
        result_status=status,
        error=error,
        budget_usd=budget_usd,
        reference_hash_listed=tuple(task.reference_hashes),
        container_uid=None,
    ).to_payload()


def _raised_task_row(exc: BaseException, task: ProgramBenchTask, arm: str, budget_usd: float) -> dict[str, Any]:
    """The summary row of a task an exception ended: from the checkpoint
    outcome the exception carries once the task's final lifecycle row was
    written, else a row whose cost is unknown."""

    outcome = signals.attached(exc, signals.CHECKPOINT_ATTRIBUTE)
    if isinstance(outcome, records.CheckpointOutcome) and outcome.summary is not None:
        row = dict(outcome.summary.to_payload())
        row["checkpoint"] = outcome.to_payload()
        return row
    status = records.STATUS_INTERRUPTED if isinstance(exc, KeyboardInterrupt) else records.STATUS_CASCADE_ERROR
    row = _skeleton_row(task, arm, status, budget_usd=budget_usd, error=f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS])
    # The attempt may have paid for calls no summary recorded.
    row["cost_incomplete"] = True
    return row


def _implement_serial(
    args: argparse.Namespace,
    handle: RunHandle,
    tasks: Sequence[ProgramBenchTask],
    *,
    spec_root: Path,
    pins: Mapping[str, str],
    safety: ExplorationSafety | None,
    inputs: task_mod.FingerprintInputs,
    progress: _RunProgress | None = None,
) -> tuple[str, list[dict[str, Any]], str | None]:
    """The serial task loop. Returns the run status, the task summaries and
    the halt reason.

    The rows are kept in ``progress`` as they are made. An exception from a
    task that is not a record or file error (an interrupt) adds the task's
    row, from the summary and checkpoint the exception carries or, without
    them, a row with an incomplete cost, and then propagates.

    Before each task the aggregate budget is checked; the task's budget is
    the smaller of the per-task cap and what is left of the aggregate. Each
    task runs under its lease and the resume rules
    (``execute_task_with_checkpoint``); a busy lease is the task status
    ``task_lease_busy`` and the loop goes on. After each task the loop halts
    on incomplete cost accounting and on an aggregate overshoot."""

    deadline_spec = TaskDeadlineSpec(limit_seconds=int(args.task_wall_seconds))
    summaries: list[dict[str, Any]] = progress.rows if progress is not None else []
    spent = 0.0
    halt_reason: str | None = None
    for index, task in enumerate(tasks, 1):
        per_task = float(args.budget_usd_per_task)
        if args.budget_usd is not None:
            left = float(args.budget_usd) - spent
            if left <= 0:
                halt_reason = STATUS_AGGREGATE_REACHED
                handle.write_event(
                    {"phase": "halt", "reason": halt_reason, "spent_usd": spent, "index": index}
                )
                break
            per_task = min(per_task, left)
        pin = pins.get(task.task_id)
        fingerprint = task_mod.attempt_fingerprint(task, image_digest_pin=pin, inputs=inputs)
        try:
            outcome = records.execute_task_with_checkpoint(
                args=args,
                run_dir=handle.run_dir,
                spec_root=spec_root,
                task=task,
                arm=args.arm,
                image_digest_pin=pin,
                task_budget_usd=per_task,
                deadline_spec=deadline_spec,
                exploration_allowed=safety is not None and safety.allows(task.task_id),
                fingerprint=fingerprint,
                run_task=task_mod.run_programbench_task,
            )
        except (records.ProgramBenchRecordError, OSError, ValueError) as exc:
            row = _skeleton_row(
                task,
                args.arm,
                records.STATUS_CASCADE_ERROR,
                budget_usd=per_task,
                error=f"checkpoint: {type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS],
            )
            summaries.append(row)
            handle.write_event(
                {"phase": "halt", "reason": "task_checkpoint_failed", "index": index}
            )
            halt_reason = "task_checkpoint_failed"
            break
        except BaseException as exc:  # noqa: BLE001 - recorded, then re-raised
            summaries.append(_raised_task_row(exc, task, args.arm, per_task))
            phase = "interrupted" if isinstance(exc, KeyboardInterrupt) else "task_raised"
            with contextlib.suppress(Exception):
                handle.write_event({"phase": phase, "index": index, "status": summaries[-1].get("status")})
            raise
        if outcome.summary is not None:
            row = dict(outcome.summary.to_payload())
        else:
            row = _skeleton_row(task, args.arm, outcome.status, budget_usd=per_task, error=None)
        row["checkpoint"] = outcome.to_payload()
        summaries.append(row)
        cost = row.get("cost_usd")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            spent += float(cost)
        handle.write_event(
            {
                "phase": "task_complete",
                "index": index,
                "status": row.get("status"),
                "cost_usd": row.get("cost_usd"),
            }
        )
        if row.get("cost_incomplete") is True:
            halt_reason = STATUS_COST_INCOMPLETE
            break
        if args.budget_usd is not None and spent > float(args.budget_usd):
            halt_reason = STATUS_AGGREGATE_EXCEEDED
            break
    status = derive_run_status(summaries, halt_reason)
    return status, summaries, halt_reason


def _collect_dead_attempts(
    scope: str,
    *,
    quota_backend: Callable[[], KernelQuotaBackend | None] | None = None,
) -> None:
    """Collect what attempts of this spec root whose process is gone left:
    their containers, their derived images, then their storage leases.

    An attempt killed without clean-up keeps a lease whose memory-backed
    mount holds the task's files. A later invocation that refuses or skips
    the task never reserves a lease, and only a reserve would otherwise ask
    the helper to reconcile; so the preflight asks too. The helper retires
    only leases whose owner is gone. The containers go first, because a
    running container keeps the lease's mount busy. The helper reconciles
    every dead-owner lease on the host, not only this spec root's; its
    failure stops the run before any task. The backend is resolved when the
    preflight runs, so a replaced ``KernelQuotaBackend.from_environment``
    is honoured."""

    reconcile_orphans(scope)
    containers.reconcile_derived_images(scope, run_docker=containers.default_run_docker)
    backend = (quota_backend or KernelQuotaBackend.from_environment)()
    if backend is not None:
        backend.reconcile()


def _run_implement_mode(args: argparse.Namespace) -> int:
    """The implement run.

    SIGTERM and SIGHUP interrupt it as a Ctrl-C does, where their handler is
    the default. An interrupt ends the task in flight ``task_interrupted``
    after its clean-up, and the run ``cancelled`` with the rows so far and a
    lower-bound cost (``_RunProgress.terminal``)."""

    spec_root = Path(args.spec)
    corpus = _open_or_create_corpus(spec_root)
    progress = _RunProgress(args=args)
    signals.forget_received()
    with signals.termination_as_interrupt(), open_run_with_capture(
        corpus,
        WORKFLOW,
        provenance_root=None,
        failure_cost_usd=progress.cost_usd,
        failure_terminal=progress.terminal,
    ) as handle:
        try:
            selection = records.load_verified_selection(args.selection, args.tasks_root)
        except FileNotFoundError as exc:
            return _finalize_early(handle, args, status=STATUS_DATASET_MISSING, error=exc)
        except (records.ProgramBenchRecordError, ValueError, OSError) as exc:
            return _finalize_early(handle, args, status=STATUS_DATASET_INVALID, error=exc)
        tasks = select_requested(selection, args.task_id)
        if not tasks:
            return _finalize_early(
                handle, args, status=STATUS_NO_TASKS_MATCHED,
                error="a requested task id is not in the selection",
            )
        progress.tasks_selected = len(tasks)
        try:
            records.create_ledger(spec_root, corpus, selection)
            pins = {} if args.image_digests is None else load_image_digests(args.image_digests)
            safety = (
                load_exploration_safety(args.exploration_safety)
                if args.exploration_rounds > 0
                else None
            )
            routing = load_routing(config_path=args.backend_config, spec_dir=args.spec)
            args.routing_fingerprint = routing_fingerprint(routing)
            _outcome.record_provenance_inputs(
                handle.run_dir,
                backend_routing=args.routing_fingerprint,
                backend_features=routing_feature_fingerprint(routing),
                backend_routing_source_sha256=routing_source_fingerprint(routing),
            )
            driver_sha256 = hashlib.sha256(task_mod.driver_bytes()).hexdigest()
            settings = run_settings(
                args,
                selection=selection,
                safety=safety,
                routing_identity=args.routing_fingerprint,
                driver_sha256=driver_sha256,
            )
            inputs = task_mod.FingerprintInputs(
                settings=settings,
                driver_sha256=driver_sha256,
                development_budget_digest=_development_policy_digest(args),
                pricing_identity=None,
                routing_fingerprint=args.routing_fingerprint,
                source_fingerprint=records.source_files_fingerprint(),
            )
        except (ProgramBenchInputError, records.ProgramBenchRecordError, OSError, TypeError, ValueError) as exc:
            return _finalize_early(handle, args, status=STATUS_SETUP_ERROR, error=exc)
        progress.settings = settings
        refused = trusted_instruction_routes(routing)
        if refused:
            return _finalize_early(
                handle,
                args,
                status=STATUS_ROUTING_REFUSED,
                error=(
                    "routes that take in project instruction files are refused: "
                    + ", ".join(refused)
                ),
                settings=settings,
            )
        args.programbench_fingerprint_inputs = inputs
        if not docker_available():
            return _finalize_early(
                handle, args, status=STATUS_RUNTIME_REQUIRED,
                error="Docker is unavailable", settings=settings,
            )
        scope = str(spec_root.resolve())
        try:
            _collect_dead_attempts(scope)
            if not args.skip_disk_check:
                check_disk_headroom()
        except Exception as exc:  # noqa: BLE001 - every preflight failure stops the run
            return _finalize_early(
                handle, args, status=STATUS_PREFLIGHT_FAILED, error=exc, settings=settings
            )
        with bind_routing_snapshot(routing):
            status, summaries, halt_reason = _implement_serial(
                args, handle, tasks, spec_root=spec_root, pins=pins, safety=safety, inputs=inputs,
                progress=progress,
            )
        handle.write_event({"phase": "terminal", "status": status, "halt_reason": halt_reason})
        _emit_summary(
            handle,
            args,
            summaries,
            status,
            halt_reason=halt_reason,
            settings=settings,
            extra={"tasks_selected": len(tasks), "tasks_not_started": len(tasks) - len(summaries)},
        )
        cost = sum(
            float(item["cost_usd"])
            for item in summaries
            if isinstance(item.get("cost_usd"), (int, float)) and not isinstance(item.get("cost_usd"), bool)
        )
        _finalize(handle, status, cost_usd=cost)
        return 0 if status == STATUS_COMPLETE else 1


# ---------- the other modes ----------


def _load_selection_or_report(args: argparse.Namespace) -> ProgramBenchSelection | None:
    try:
        return records.load_verified_selection(args.selection, args.tasks_root)
    except (FileNotFoundError, records.ProgramBenchRecordError, ValueError, OSError) as exc:
        logger.error("programbench: the selection is refused: %s", exc)
        return None


def _list_mode(args: argparse.Namespace) -> int:
    selection = _load_selection_or_report(args)
    if selection is None:
        return 2
    tasks = select_requested(selection, args.task_id)
    if tasks is None:
        logger.error("programbench: a requested task id is not in the selection")
        return 1
    for task in tasks:
        print(
            f"{task.task_id}\t{_role_of(selection, task)}\t{task.language}\t"
            f"{task.difficulty or '-'}"
        )
    return 0


def _dry_run_mode(args: argparse.Namespace) -> int:
    selection = _load_selection_or_report(args)
    if selection is None:
        return 2
    tasks = select_requested(selection, args.task_id)
    if tasks is None:
        logger.error("programbench: a requested task id is not in the selection")
        return 1
    print(f"# ProgramBench dry-run plan: {len(tasks)} task(s), selection {selection.identity_sha256}")
    print(
        "# settings: "
        + ", ".join(
            f"{name}={getattr(args, name)}"
            for name in (
                "arm",
                "exploration_rounds",
                "task_wall_seconds",
                "storage_limit_mb",
                "cpus",
                "memory_mb",
                "planner_count",
            )
        )
    )
    print("# steps: " + " ".join(TASK_STEPS))
    for task in tasks:
        print(f"{task.task_id}\t{_role_of(selection, task)}\t{task.image}\t{task.language}")
    return 0


def _single_operation_mode(
    args: argparse.Namespace,
    operation: str,
) -> int:
    """Run ingest, freeze or report inside one run of the workspace Corpus."""

    spec_root = Path(args.spec)
    corpus = _open_or_create_corpus(spec_root)
    with open_run_with_capture(corpus, WORKFLOW, provenance_root=None) as handle:
        outcome: dict[str, Any] | None = None
        error: BaseException | None = None
        status = STATUS_SETUP_ERROR
        now = _utc_now
        try:
            if operation == MODE_INGEST:
                try:
                    line = records.read_bounded(args.line_file, limit=records.MAX_LINE_BYTES)
                except (FileNotFoundError, records.ProgramBenchRecordError) as exc:
                    status = records.INGEST_REFUSED_STATUS
                    outcome = {"status": status, "error": str(exc)[:_MAX_ERROR_CHARS]}
                else:
                    ingested = records.ingest_line(
                        spec_root, corpus, line, now=now, run_id=handle.run_dir.name
                    )
                    status, outcome = ingested.status, ingested.to_payload()
            elif operation == MODE_FREEZE:
                selection = records.load_verified_selection(args.selection, args.tasks_root)
                settings = _read_input(args.settings_file, label="settings")
                frozen = records.record_freeze(
                    spec_root, corpus, kind=args.freeze, settings_bytes=settings,
                    selection=selection, now=now,
                )
                status, outcome = frozen.status, frozen.to_payload()
            else:
                usage = None if args.usage_file is None else _read_input(args.usage_file, label="usage")
                written = records.write_suite_report(
                    spec_root, arms=tuple(args.arms), out_path=args.report, now=now, usage_bytes=usage
                )
                status, outcome = written.status, written.to_payload()
        except (
            ProgramBenchInputError,
            records.ProgramBenchRecordError,
            pb_eval.ProgramBenchEvalError,
            FileNotFoundError,
            OSError,
            ValueError,
        ) as exc:
            error = exc
            status = STATUS_SETUP_ERROR
        _emit_summary(
            handle,
            args,
            [],
            status,
            error=None if error is None else str(error)[:_MAX_ERROR_CHARS],
            extra={"operation": outcome},
        )
        handle.write_event({"phase": "terminal", "status": status})
        _finalize(handle, status, error=error)
        success = status in (
            records.INGESTED_STATUS,
            records.FREEZE_RECORDED_STATUS,
            records.REPORT_WRITTEN_STATUS,
        )
        return 0 if success else 1


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.mode == MODE_LIST:
        return _list_mode(args)
    if args.mode == MODE_DRY_RUN:
        return _dry_run_mode(args)
    if args.mode == MODE_IMPLEMENT:
        return _run_implement_mode(args)
    return _single_operation_mode(args, args.mode)


__all__ = [
    "EXPLORATION_SAFETY_SCHEMA",
    "RUN_STATUSES",
    "ExplorationSafety",
    "derive_run_status",
    "load_exploration_safety",
    "load_image_digests",
    "main",
    "run_settings",
    "select_requested",
    "trusted_instruction_routes",
]


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
