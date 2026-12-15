# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Reference probes of one ProgramBench task: seed survey and exploration.

Only workflow code chooses what runs beside the reference program, and only
the probe driver runs anything. A model role (the explorer) may propose
probe specs as data; ``explorer.parse_response`` validates the data, and this
module runs the specs through the driver in a FRESH reference-probe container
per batch (so state a spec leaves in a container never reaches a later
batch), torn down before the result is parsed.

Every batch is persisted twice under the same canonical bytes: as a record in
the per-task Corpus and as ``<evidence>/obs/round-NNNN.json``. Round numbers
follow the observation files a role reads: the seed batch is round 1 and
exploration round ``n`` is round ``n + 1``. Later steps (the observation
files in the authoring checkout, the gate's reference rounds) are always
derived from the persisted files, re-read and re-parsed on every use, never
from memory.

Exploration ends deterministically on the first answer that is not a usable
batch: an empty list or nothing new (``stop``), an answer that does not parse
or a failed role call (``invalid``), or a batch that could not be observed
(``unavailable``: the answer is recorded, no observations are). An invalid
answer is never retried.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import stat
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from assay.corpus.store import Corpus
from assay.types.invocation import Invocation
from assay.types.policy import BackendPolicy

from crucible.common.benchmark_runtime import canonical_fingerprint
from crucible.common.runners.container_exec import PROGRAMBENCH_REF_PROFILE
from crucible.common.task_deadline import TaskDeadline, TaskDeadlineExpired
from crucible.products.deepswe.instance_container import (
    ContainerRegistrationCallback,
    teardown_instance_container,
)
from crucible.products.programbench import (
    containers,
    explorer,
    observations,
    probe_spec,
    starter_spec,
    tree,
)
from crucible.products.programbench.dataset import ProgramBenchTask
from crucible.products.programbench.observations import (
    ObservationBatch,
    ObservationManifest,
    RestoreReport,
)
from crucible.products.programbench.probe_spec import ProbeSpec
from crucible.tools._context import ToolContext
from crucible.tools.source import build_source_tools
from crucible.workflows import _programbench_records as records
from crucible.workflows._backends import backend_pool
from crucible.workflows._development_budget import (
    DevelopmentBudgetLedger,
    DevelopmentBudgetPolicy,
    RoleAllocation,
)
from crucible.workflows._run import write_atomic_bytes

EXPLORER_ROLE = "programbench_explorer"
EXPLORATION_SHARE = 0.10
"""Share of the per-task budget the explorer may spend (at most 0.40)."""
MAX_EXPLORATION_ROUNDS = 6
EXPLORER_MAX_TURNS = 24
EXPLORER_OUTPUT_TOKENS_PER_ROUND = 32_768
EXPLORER_CALL_CAP_SECONDS = 1_800.0
SEED_BATCH_CAP_SECONDS = 600.0
EXPLORE_BATCH_CAP_SECONDS = 1_200.0
REFERENCE_REPEATS = 2
SEED_ROUND = 1

OBSERVATION_KIND = records.KIND_OBSERVATIONS
EXPLORER_KIND = records.KIND_EXPLORER
OBSERVED_LIFECYCLE = records.LIFECYCLE_OBSERVED
EXPLORED_LIFECYCLE = records.LIFECYCLE_EXPLORED
EVIDENCE_OBS_DIRECTORY = "obs"
ENDED_ROUNDS_EXHAUSTED = "rounds_exhausted"
MAX_ERROR_CHARS = explorer.MAX_ERROR_CHARACTERS

_GIT_TIMEOUT_SECONDS = 60.0
_GIT_IDENTITY = ("-c", "user.name=crucible", "-c", "user.email=crucible")
_ROUND_FILE_PREFIX = "round-"
_ROUND_FILE_SUFFIX = ".json"
_READ_CHUNK = 1024 * 1024


class TaskDeadlineReached(Exception):
    """The task's wall clock ended it before a step could start."""

    def __init__(self, expired: TaskDeadlineExpired) -> None:
        super().__init__(expired.error_message)
        self.expired = expired


class ProbeSetupError(RuntimeError):
    """A probe step failed without producing evidence of the reference's
    behaviour. ``step`` names the step."""

    def __init__(self, step: str, message: str) -> None:
        super().__init__(f"{step}: {message}"[:MAX_ERROR_CHARS])
        self.step = step


class ReferenceDriverMismatch(RuntimeError):
    """A batch was produced by a driver other than the one in the image."""


def require_time(value: float | TaskDeadlineExpired) -> float:
    """Return the remaining seconds of a deadline check or bound, or raise
    ``TaskDeadlineReached`` for an expiry."""

    if isinstance(value, TaskDeadlineExpired):
        raise TaskDeadlineReached(value)
    return value


@dataclass(frozen=True)
class ProbeContext:
    """Everything the probe steps of one task need.

    ``probe_ws`` is the host directory bound at ``/workspace`` in each
    reference-probe container (inside the task's leased root, so the probes'
    working area is bounded); ``authoring_ws`` is the authoring checkout whose
    ``.pb/obs`` the roles read; ``evidence`` is the task's unleased evidence
    directory. ``run_id`` names the run. ``stamp`` is the attempt's record
    stamp: every round is committed through ``_programbench_records`` with
    it, so its records carry the attempt's checkpoint fingerprint like every
    other record of the task. ``args``, ``log_dir`` and ``task`` are needed
    only for exploration: the backend pool reads the routing from ``args``,
    binds it to the provenance manifest in ``log_dir`` (so ``log_dir`` is the
    command's run directory) and writes its logs there, and every explorer
    prompt is checked against ``task`` before it is sent."""

    task_key: str
    scope: str
    derived: containers.DerivedReferenceImage
    container_task: containers.ProgramBenchContainerTask
    probe_ws: Path
    authoring_ws: Path
    evidence: Path
    corpus: Corpus
    deadline: TaskDeadline
    run_docker: Callable[..., subprocess.CompletedProcess[Any]]
    run_docker_input: Callable[..., subprocess.CompletedProcess[Any]]
    run_id: str
    register_container: ContainerRegistrationCallback | None = None
    args: argparse.Namespace | None = None
    log_dir: Path | None = None
    task: ProgramBenchTask | None = None
    stamp: records.RecordStamp | None = None


@dataclass(frozen=True)
class ReferenceRound:
    """One persisted reference batch: round number, evidence file, sha256 hex
    of the file's bytes (the batch's canonical bytes)."""

    round: int
    path: Path
    sha256: str

    def to_payload(self) -> dict[str, object]:
        return {"round": self.round, "path": str(self.path), "sha256": self.sha256}


@dataclass(frozen=True)
class ExplorationRound:
    """One recorded exploration round: the explorer's round record and the
    Corpus refs of that record and (for a ``specs`` round) of its
    observations."""

    record: explorer.ExplorerRoundRecord
    record_ref: str
    observations_ref: str | None

    def to_payload(self) -> dict[str, object]:
        """Summary form; the answer text stays in the Corpus record."""

        record = self.record
        return {
            "round": record.round_number,
            "observation_round": record.observation_round,
            "outcome": record.outcome,
            "spec_count": len(record.spec_hashes),
            "error": record.error,
            "container_id": record.container_id,
            "usage": dict(record.usage),
            "record_ref": self.record_ref,
            "observations_ref": self.observations_ref,
        }


@dataclass(frozen=True)
class ExplorationResult:
    """The rounds of one exploration and why it ended: ``stop``,
    ``invalid``, ``unavailable`` or ``rounds_exhausted``. ``cost_usd`` is the
    explorer ledger's settled plus reserved spend (an upper bound)."""

    rounds: tuple[ExplorationRound, ...]
    ended: str
    cost_usd: float
    development_budget: dict[str, Any]

    @property
    def observation_refs(self) -> tuple[str, ...]:
        return tuple(item.observations_ref for item in self.rounds if item.observations_ref)

    @property
    def record_refs(self) -> tuple[str, ...]:
        return tuple(item.record_ref for item in self.rounds)

    def to_payload(self) -> dict[str, object]:
        return {
            "allowed": True,
            "ended": self.ended,
            "cost_usd": self.cost_usd,
            "rounds": [item.to_payload() for item in self.rounds],
        }


def exploration_budget_policy(
    task_budget_usd: float, *, rounds: int, remaining_seconds: float
) -> DevelopmentBudgetPolicy:
    """The explorer's own budget: one allocation for ``rounds`` calls, apart
    from the Architect's, whose wall seconds never exceed the task's
    remaining time."""

    if type(rounds) is not int or not 1 <= rounds <= MAX_EXPLORATION_ROUNDS:
        raise ValueError(f"exploration rounds must be 1..{MAX_EXPLORATION_ROUNDS}")
    budget = float(task_budget_usd)
    remaining = float(remaining_seconds)
    if not 0 < budget < float("inf"):
        raise ValueError("the task budget must be finite and positive")
    if not 0 < remaining < float("inf"):
        raise ValueError("the remaining time must be finite and positive")
    return DevelopmentBudgetPolicy(
        task_budget_usd=budget,
        planning_review_cap_usd=EXPLORATION_SHARE * budget,
        implementation_verifier_reserve_usd=0.50 * budget,
        contingency_usd=0.10 * budget,
        roles=(
            RoleAllocation(
                role=EXPLORER_ROLE,
                group="planning_review",
                max_calls=rounds,
                max_output_tokens=rounds * EXPLORER_OUTPUT_TOKENS_PER_ROUND,
                max_wall_seconds=min(rounds * EXPLORER_CALL_CAP_SECONDS, remaining),
                max_cost_usd=EXPLORATION_SHARE * budget,
            ),
        ),
        release_unused_planning_authority=False,
    )


def exploration_cost_settled(ledger: DevelopmentBudgetLedger) -> float:
    """Settled plus still reserved spend of the explorer ledger, so the
    Architect's budget is never computed from an amount that may still grow."""

    authority = ledger.to_summary()["task_authority"]
    return float(authority["settled_spend_usd"]) + float(authority["reserved_usd"])


def manifest_identity(manifest: ObservationManifest) -> str:
    """The identity of the materialised observation files."""

    return canonical_fingerprint(manifest.to_payload())


# ---------- persisted rounds ----------


def _obs_dir(ctx: ProbeContext) -> Path:
    return ctx.evidence / EVIDENCE_OBS_DIRECTORY


def _round_name(round_number: int) -> str:
    return f"{_ROUND_FILE_PREFIX}{round_number:04d}"


def _round_path(ctx: ProbeContext, round_number: int) -> Path:
    return _obs_dir(ctx) / f"{_round_name(round_number)}{_ROUND_FILE_SUFFIX}"


def _read_regular_file(path: Path, limit: int) -> bytes:
    """Read a regular file without following a link, at most ``limit`` bytes."""

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    descriptor = os.open(path, flags)
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise ProbeSetupError("observations", f"{path.name} is not a regular file")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(descriptor, _READ_CHUNK)
            if not chunk:
                return b"".join(chunks)
            total += len(chunk)
            if total > limit:
                raise ProbeSetupError("observations", f"{path.name} exceeds {limit} bytes")
            chunks.append(chunk)
    finally:
        os.close(descriptor)


def _load_rounds(ctx: ProbeContext) -> list[tuple[ReferenceRound, ObservationBatch]]:
    directory = _obs_dir(ctx)
    try:
        listed = os.lstat(directory)
    except FileNotFoundError:
        return []
    if not stat.S_ISDIR(listed.st_mode):
        raise ProbeSetupError("observations", "the observation evidence is not a directory")
    names = sorted(os.listdir(directory))
    expected = [f"{_round_name(index)}{_ROUND_FILE_SUFFIX}" for index in range(1, len(names) + 1)]
    if names != expected:
        raise ProbeSetupError(
            "observations", "the observation evidence holds other files than rounds 1..N"
        )
    loaded: list[tuple[ReferenceRound, ObservationBatch]] = []
    for index, name in enumerate(names, start=1):
        path = directory / name
        raw = _read_regular_file(path, observations.MAX_DOCUMENT_BYTES)
        try:
            batch = observations.batch_from_bytes(raw)
        except observations.ObservationError as exc:
            raise ProbeSetupError("observations", f"round {index}: {exc}") from exc
        if batch.side != "reference":
            raise ProbeSetupError("observations", f"round {index} is not a reference batch")
        if batch.driver_sha256 != ctx.derived.driver_sha256:
            raise ProbeSetupError("observations", f"round {index} names another driver")
        loaded.append((ReferenceRound(index, path, hashlib.sha256(raw).hexdigest()), batch))
    return loaded


def load_reference_batches(ctx: ProbeContext) -> tuple[ObservationBatch, ...]:
    """Every persisted reference batch, in round order, re-read and checked."""

    return tuple(batch for _round, batch in _load_rounds(ctx))


def reference_rounds(ctx: ProbeContext) -> tuple[ReferenceRound, ...]:
    """Round number, file and sha256 of every persisted reference batch (the
    gate's reference input)."""

    return tuple(item for item, _batch in _load_rounds(ctx))


def _stamp(ctx: ProbeContext) -> records.RecordStamp:
    if ctx.stamp is None:
        raise ProbeSetupError("records", "the attempt's record stamp is missing")
    return ctx.stamp


def _persist_batch(
    ctx: ProbeContext, batch: ObservationBatch, *, round_number: int, container_id: str
) -> str:
    """Commit the batch record (the batch's canonical bytes, through the
    task's record helpers), then write its evidence file. The evidence file
    is what later steps read, so it is written last."""

    path = _round_path(ctx, round_number)
    if os.path.lexists(path):
        raise ProbeSetupError("observations", f"round {round_number} is already persisted")
    raw = batch.canonical_bytes()
    refs = records.record_observations(
        ctx.corpus,
        _stamp(ctx),
        round_number=round_number,
        batch_bytes=raw,
        container_id=container_id,
        spec_count=len(batch.observations),
    )
    write_atomic_bytes(path, raw)
    return refs.measurement_ref


# ---------- reference-probe containers ----------


def _remove_tree(path: Path) -> None:
    """Remove ``path`` without following any link inside or at it."""

    try:
        listed = os.lstat(path)
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(listed.st_mode):
        os.unlink(path)
        return
    tree.make_owner_writable(path)
    tree.empty_directory_except(path, keep=frozenset())
    os.rmdir(path)


def _git(workspace: Path, *arguments: str) -> None:
    # No system or user configuration (hooks, templates, signing) applies.
    environment = {
        "PATH": os.environ.get("PATH", os.defpath),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "LC_ALL": "C",
    }
    completed = subprocess.run(
        ["git", *_GIT_IDENTITY, *arguments],
        cwd=str(workspace),
        env=environment,
        capture_output=True,
        timeout=_GIT_TIMEOUT_SECONDS,
        check=False,
    )
    if completed.returncode != 0:
        raise ProbeSetupError("probe_workspace", "git could not prepare the probe workspace")


def _reset_probe_workspace(workspace: Path) -> None:
    """A fresh probe working area: empty, a new repository, one empty commit
    (the container profile requires ``<workspace>/.git``)."""

    _remove_tree(workspace)
    workspace.mkdir(parents=True)
    _git(workspace, "-c", "init.defaultBranch=main", "init", "-q")
    _git(workspace, "-c", "commit.gpgsign=false", "commit", "-q", "--allow-empty", "-m", "probe")


def _fresh_reference_container(ctx: ProbeContext) -> str:
    """Start a new reference-probe container on a freshly reset workspace."""

    _reset_probe_workspace(ctx.probe_ws)
    return containers.start_reference_probe_container(
        derived=ctx.derived,
        task=ctx.container_task,
        host_workspace=ctx.probe_ws,
        scope=ctx.scope,
        register_container=ctx.register_container,
    )


def _observe(
    ctx: ProbeContext, specs: Sequence[ProbeSpec], *, timeout: float
) -> tuple[ObservationBatch, str]:
    """Run ``specs`` against the reference in a fresh container, torn down
    before the result is parsed; return the batch and the container id."""

    spec_bytes = probe_spec.serialise_batch(specs)
    container_id: str | None = None
    try:
        container_id = _fresh_reference_container(ctx)
        document = containers.run_probe_batch(
            container_id,
            spec_bytes,
            repeats=REFERENCE_REPEATS,
            profile=PROGRAMBENCH_REF_PROFILE,
            driver=containers.REF_DRIVER_PATH,
            target=containers.REF_TARGET_PATH,
            pristine=containers.REF_PRISTINE_PATH,
            timeout=timeout,
            run_docker=ctx.run_docker,
            run_docker_input=ctx.run_docker_input,
        )
    finally:
        if container_id is not None:
            teardown_instance_container(container_id)
    batch = observations.batch_from_driver_result(document, specs, side="reference")
    if batch.driver_sha256 != ctx.derived.driver_sha256:
        raise ReferenceDriverMismatch("the batch was produced by another driver")
    return batch, container_id


def _error_text(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:MAX_ERROR_CHARS] or type(exc).__name__


# ---------- seed survey ----------


def run_seed_survey(ctx: ProbeContext) -> ObservationBatch:
    """Observe the fixed seed specs on the reference and persist them as
    round 1. Raises ``ProbeSetupError`` for any failure (no model was
    called) and ``TaskDeadlineReached`` on expiry."""

    require_time(ctx.deadline.check("seed_survey"))
    if _load_rounds(ctx):
        raise ProbeSetupError("seed_survey", "observations are already persisted for this task")
    timeout = require_time(ctx.deadline.bound("seed_survey", SEED_BATCH_CAP_SECONDS))
    specs = probe_spec.SEED_SPECS
    try:
        batch, container_id = _observe(ctx, specs, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - every failure ends setup closed
        # A batch cut off by the task deadline is an expiry, recorded as
        # one; a batch cut by its own cap while time is left is not.
        expired = ctx.deadline.check("seed_survey_batch")
        if isinstance(expired, TaskDeadlineExpired):
            raise TaskDeadlineReached(expired) from exc
        raise ProbeSetupError("seed_survey", _error_text(exc)) from exc
    _persist_batch(ctx, batch, round_number=SEED_ROUND, container_id=container_id)
    return batch


# ---------- exploration ----------


def _usage(result: Any) -> dict[str, float]:
    usage = getattr(result, "usage", None)
    figures: dict[str, float] = {}
    for name in ("cost_usd", "output_tokens"):
        value = getattr(usage, name, None)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
            figures[name] = float(value)
    return figures


def _invocation(
    round_number: int, rounds_left: int, already_run: int, *, timeout: float
) -> Invocation:
    """One explorer call. Its policy bounds the call's wall time by
    ``timeout`` (the ``explore_call_N`` bound: the cap or the task's time
    left, whichever is smaller), and a failed call is never retried."""

    return Invocation(
        system=explorer.SYSTEM_PROMPT,
        user=explorer.user_prompt(
            round_number=round_number, rounds_left=rounds_left, already_run=already_run
        ),
        tools=None,
        max_turns=EXPLORER_MAX_TURNS,
        budget_usd=None,
        policy=BackendPolicy(
            retry_budget=1,
            timeout_seconds=float(timeout),
            on_cancellation="convert_to_backend_error",
            on_max_turns="raise",
        ),
        response_schema=probe_spec.batch_response_schema(),
    )


def _explorer_toolset(workspace: Path) -> Any:
    """Read-only source tools rooted at the authoring checkout: the role can
    read the documentation and ``.pb/obs`` and nothing outside."""

    return build_source_tools(ToolContext(workspace_root=workspace, repo_root=workspace))


def _record_round(
    ctx: ProbeContext,
    record: explorer.ExplorerRoundRecord,
    *,
    observations_ref: str | None,
) -> ExplorationRound:
    # Exploration round n is named after the observation round it feeds
    # (n + 1); the content is the whole round record.
    usage = dict(record.usage)
    refs = records.record_explorer_round(
        ctx.corpus,
        _stamp(ctx),
        round_number=record.round_number + 1,
        response_bytes=record.canonical_bytes(),
        outcome=record.outcome,
        spec_count=len(record.spec_hashes),
        cost_usd=usage.get("cost_usd"),
    )
    return ExplorationRound(
        record=record, record_ref=refs.measurement_ref, observations_ref=observations_ref
    )


def run_exploration(
    ctx: ProbeContext, *, rounds: int, ledger: DevelopmentBudgetLedger
) -> ExplorationResult:
    """Up to ``rounds`` explorer calls, each followed (for a usable answer)
    by one reference batch in a fresh container. The caller decides whether
    the task may be explored at all (its exploration-safety entry). Raises
    ``TaskDeadlineReached`` on expiry; the rounds recorded before stand."""

    if type(rounds) is not int or not 1 <= rounds <= MAX_EXPLORATION_ROUNDS:
        raise ValueError(f"exploration rounds must be 1..{MAX_EXPLORATION_ROUNDS}")
    if ctx.args is None or ctx.log_dir is None:
        raise ValueError("exploration needs the run arguments and a log directory")
    task = ctx.task
    if task is None:
        raise ValueError("exploration needs the task to check every explorer prompt against")
    _stamp(ctx)
    ledger.require_role(EXPLORER_ROLE)
    batches = list(load_reference_batches(ctx))
    if not batches:
        raise ProbeSetupError("exploration", "the seed survey has not been persisted")
    hashes: set[str] = {item.spec_hash for batch in batches for item in batch.observations}
    recorded: list[ExplorationRound] = []
    ended = ENDED_ROUNDS_EXHAUSTED
    with backend_pool(
        ctx.args,
        ctx.log_dir,
        cwd=str(ctx.authoring_ws),
        development_budget_ledger=ledger,
    ) as pool:
        backend = pool.get(
            EXPLORER_ROLE,
            toolset=_explorer_toolset(ctx.authoring_ws),
            capability="read_only",
            native_shell=False,
        )
        for number in range(1, rounds + 1):
            require_time(ctx.deadline.check(f"explore_round_{number}"))
            # The role reads exactly the recorded observations.
            observations.restore_observations(ctx.authoring_ws, batches)
            call_seconds = require_time(
                ctx.deadline.bound(f"explore_call_{number}", EXPLORER_CALL_CAP_SECONDS)
            )
            invocation = _invocation(number, rounds - number, len(hashes), timeout=call_seconds)
            # No task identifier may reach the role; a hit ends exploration
            # before the call (the caller records it as a cascade error).
            starter_spec.assert_no_task_identifiers(
                task,
                {"explorer_system": invocation.system, "explorer_user": invocation.user},
            )
            response: str | None = None
            usage: dict[str, float] = {}
            try:
                result = backend.invoke(invocation)
            except Exception as exc:  # noqa: BLE001 - a failed call ends exploration
                parsed = explorer.ExplorerRound(
                    outcome=explorer.OUTCOME_INVALID,
                    error=f"role call failed: {_error_text(exc)}"[:MAX_ERROR_CHARS],
                )
            else:
                usage = _usage(result)
                final_message = getattr(result, "final_message", None)
                response = final_message if isinstance(final_message, str) else None
                failure = getattr(result, "error", None)
                if failure is not None:
                    parsed = explorer.ExplorerRound(
                        outcome=explorer.OUTCOME_INVALID,
                        error=f"role call failed: {type(failure).__name__}",
                    )
                else:
                    parsed = explorer.parse_response(response, already_run=frozenset(hashes))
            if parsed.outcome != explorer.OUTCOME_SPECS:
                record = explorer.round_record(
                    round_number=number, response=response, parsed=parsed, usage=usage
                )
                recorded.append(_record_round(ctx, record, observations_ref=None))
                ended = parsed.outcome
                break
            bound = ctx.deadline.bound(f"explore_batch_{number}", EXPLORE_BATCH_CAP_SECONDS)
            if isinstance(bound, TaskDeadlineExpired):
                # A paid answer that came back after the deadline is kept
                # (response, usage, the expiry) before the task ends.
                record = explorer.round_record(
                    round_number=number,
                    response=response,
                    parsed=parsed,
                    unavailable_error=bound.error_message,
                    usage=usage,
                )
                recorded.append(_record_round(ctx, record, observations_ref=None))
                raise TaskDeadlineReached(bound)
            timeout = bound
            try:
                batch, container_id = _observe(ctx, parsed.specs, timeout=timeout)
            except Exception as exc:  # noqa: BLE001 - no evidence: exploration ends
                record = explorer.round_record(
                    round_number=number,
                    response=response,
                    parsed=parsed,
                    unavailable_error=_error_text(exc),
                    usage=usage,
                )
                recorded.append(_record_round(ctx, record, observations_ref=None))
                ended = explorer.OUTCOME_UNAVAILABLE
                break
            observations_ref = _persist_batch(
                ctx, batch, round_number=number + 1, container_id=container_id
            )
            batches.append(batch)
            hashes.update(parsed.spec_hashes)
            record = explorer.round_record(
                round_number=number,
                response=response,
                parsed=parsed,
                container_id=container_id,
                usage=usage,
            )
            recorded.append(_record_round(ctx, record, observations_ref=observations_ref))
    return ExplorationResult(
        rounds=tuple(recorded),
        ended=ended,
        cost_usd=exploration_cost_settled(ledger),
        development_budget=ledger.to_summary(),
    )


# ---------- observation files in the authoring checkout ----------


def finish_probing(ctx: ProbeContext) -> ObservationManifest:
    """Write ``.pb/obs`` in the authoring checkout from the persisted rounds
    and return its manifest, checked against the manifest the records alone
    give."""

    require_time(ctx.deadline.check("materialise"))
    batches = load_reference_batches(ctx)
    if not batches:
        raise ProbeSetupError("materialise", "no observations are persisted")
    try:
        manifest = observations.materialise(ctx.authoring_ws, batches)
    except observations.ObservationError as exc:
        raise ProbeSetupError("materialise", str(exc)) from exc
    if manifest != observations.build_manifest(batches):
        raise ProbeSetupError("materialise", "the written files differ from the records")
    return manifest


def restore_probing(ctx: ProbeContext) -> RestoreReport:
    """Rewrite ``.pb/obs`` from the persisted rounds (once before capture),
    so the checkout holds exactly the recorded observations."""

    return observations.restore_observations(ctx.authoring_ws, load_reference_batches(ctx))


__all__ = [
    "EXPLORATION_SHARE",
    "EXPLORER_ROLE",
    "ExplorationResult",
    "ExplorationRound",
    "ProbeContext",
    "ProbeSetupError",
    "ReferenceDriverMismatch",
    "ReferenceRound",
    "TaskDeadlineReached",
    "exploration_budget_policy",
    "exploration_cost_settled",
    "finish_probing",
    "load_reference_batches",
    "manifest_identity",
    "reference_rounds",
    "require_time",
    "restore_probing",
    "run_exploration",
    "run_seed_survey",
]
