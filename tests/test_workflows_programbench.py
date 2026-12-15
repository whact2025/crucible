# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for the ``crucible programbench`` command and its per-task module.

Every Docker touch, every model role and every authoring call is replaced by
a fake under its own name; the ledger, the per-task Corpus, the archive and
the integrity records are real and live in a temporary directory. Clocks are
injected, so nothing waits on real time. Every task, repository, commit and
hash below is invented.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import errno
import hashlib
import json
import os
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator, Literal, cast

import pytest
from assay.corpus.store import Corpus
from assay.primitives.plan import _planner_user_message

from crucible.common.benchmark_runtime import TaskLeaseBusy
from crucible.common.storage_quota import (
    StorageQuotaBackendUnavailable,
    StorageQuotaCleanupError,
    StorageQuotaExceeded,
)
from crucible.common.task_deadline import TaskDeadline, TaskDeadlineSpec
from crucible.products.programbench import (
    containers,
    gate,
    integrity,
    replay,
    submission,
    tree,
)
from crucible.products.programbench.dataset import (
    ProgramBenchSelection,
    ProgramBenchTask,
    task_identifiers_in_text,
)
from crucible.workflows import _outcome
from crucible.workflows import _programbench_cascade as cascade
from crucible.workflows import _programbench_probes as probes
from crucible.workflows import _programbench_records as records
from crucible.workflows import _programbench_task as task_mod
from crucible.workflows import programbench as wf

_COMMIT = "1234567" + "a" * 33
_DIGEST = "sha256:" + "a" * 64
_REFERENCE = "registry.invalid/sample@" + _DIGEST
_MEASURED = "e" * 64
_LISTED = "c" * 64
_REVISION = "f" * 40
_RUN = "20260101T000000Z_programbench_0a1b2c3d"
_IMAGE_ID = "sha256:" + "d" * 64
_PRISTINE = "sha256:" + "0" * 64
_MANIFEST = "sha256:" + "5" * 64
# Captured before any test replaces it: the seed-survey tests run the real
# function over a replaced probe batch.
_REAL_SEED_SURVEY = probes.run_seed_survey


def _task(index: int) -> ProgramBenchTask:
    commit = f"{index:07x}" + "a" * 33 if index else _COMMIT
    return ProgramBenchTask(
        task_id=f"sampleorg{index}__widget{index}.{commit[:7]}",
        repository=f"SampleOrg{index}/Widget{index}",
        commit=commit,
        language="c",
        difficulty="easy",
        reference_hashes=(_LISTED,),
        task_yaml_sha256=f"{index:064x}",
    )


DEV = _task(0)
SCORED = tuple(_task(index) for index in range(1, 6))
SELECTION = ProgramBenchSelection(
    development=DEV,
    scored=SCORED,
    excluded=(),
    tiers=("easy",),
    corpus_identity_sha256="a" * 64,
    identity_sha256="b" * 64,
)


class FakeNow:
    """An aware UTC clock that moves one second per call."""

    def __init__(self) -> None:
        self.moment = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def __call__(self) -> datetime:
        self.moment += timedelta(seconds=1)
        return self.moment


class FakeClock:
    """A monotonic clock that only moves when a test moves it."""

    def __init__(self) -> None:
        self.value = 100.0

    def __call__(self) -> float:
        return self.value


class FakeQuota:
    """Records the lease's enter, release and retire and what existed then."""

    enter_error: BaseException | None = None
    exit_error: BaseException | None = None

    def __init__(self, recorder: "Recorder", paths: Any, *, limit_bytes: int, on_exceeded: Any, require_kernel: bool) -> None:
        assert require_kernel is True
        self.recorder = recorder
        self.paths = tuple(paths)
        self.limit_bytes = limit_bytes
        self.on_exceeded = on_exceeded
        self.exceeded = False
        recorder.quota = self

    def __enter__(self) -> "FakeQuota":
        leased = Path(self.paths[0])
        self.recorder.event("quota_enter")
        self.recorder.leased_empty_at_enter = leased.is_dir() and not any(leased.iterdir())
        if self.enter_error is not None:
            raise self.enter_error
        return self

    def __exit__(self, *_exc: Any) -> Literal[False]:
        self.recorder.event("quota_exit")
        evidence = self.recorder.evidence
        self.recorder.logs_copied_at_exit = (
            evidence is not None and (evidence / "logs" / "authoring" / "run.log").is_file()
        )
        if self.exit_error is not None:
            raise self.exit_error
        return False

    def retire_kernel_lease(self) -> None:
        self.recorder.event("retire")
        self.recorder.leased_present_at_retire = os.path.lexists(self.paths[0])
        return None


class Recorder:
    def __init__(self) -> None:
        self.events: list[str] = []
        self.calls: dict[str, list[Any]] = {}
        self.quota: FakeQuota | None = None
        self.evidence: Path | None = None
        self.leased_empty_at_enter: bool | None = None
        self.logs_copied_at_exit: bool | None = None
        self.leased_present_at_retire: bool | None = None

    def event(self, name: str) -> None:
        self.events.append(name)

    def call(self, name: str, value: Any = None) -> None:
        self.events.append(name)
        self.calls.setdefault(name, []).append(value)

    def index(self, name: str) -> int:
        return self.events.index(name)


def _derived() -> containers.DerivedReferenceImage:
    return containers.DerivedReferenceImage(
        source_reference=_REFERENCE,
        image_id=_IMAGE_ID,
        recipe_sha256="7" * 64,
        reference_sha256=_MEASURED,
        driver_sha256="8" * 64,
    )


def _populate_tree(workspace: Path) -> None:
    (workspace / ".git").mkdir()
    (workspace / "README.md").write_text("# documentation\n")
    (workspace / "docs").mkdir()
    (workspace / "docs" / "guide.md").write_text("usage\n")
    (workspace / "executable").write_text("left over\n")
    (workspace / "conftest.py").write_text("\n")
    (workspace / "tool.py").write_text("\n")
    (workspace / "pkg").mkdir()
    (workspace / "pkg" / "__init__.py").write_text("\n")
    (workspace / "eval").mkdir()
    (workspace / "eval" / "x").write_text("\n")


def _write_candidate(leased: Path, *, with_compile: bool = True) -> Path:
    destination = leased / "candidate-tree"
    (destination / "src").mkdir(parents=True)
    (destination / "src" / "main.c").write_text("int main(void) { return 0; }\n")
    if with_compile:
        script = destination / "compile.sh"
        script.write_text("#!/bin/sh\nset -eu\ncc -O2 -o executable src/main.c\n")
        script.chmod(0o755)
    return destination


def _replay_result(**changes: Any) -> replay.ReplayResult:
    fields: dict[str, Any] = dict(
        build_returncode=0,
        build_timed_out=False,
        build_output_tail="built",
        survivors=(),
        storage_exceeded=False,
        docker_diff_text="C /workspace\nA /workspace/executable\n",
        pre_build_diff_text="A /workspace/compile.sh\n",
        pyproject_toml=replay.ReadOutcome("absent"),
        setup_cfg=replay.ReadOutcome("absent"),
        executable_sha256="9" * 64,
        path_executables=(),
    )
    fields.update(changes)
    return replay.ReplayResult(**fields)


@contextlib.contextmanager
def _no_lease(*_args: Any, **_kwargs: Any) -> Iterator[None]:
    yield


class Env:
    """A spec root with a ledger, run arguments and every fake installed."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, arm: str = "dryrun") -> None:
        self.tmp_path = tmp_path
        self.monkeypatch = monkeypatch
        self.spec_root = tmp_path / "spec"
        self.run_dir = self.spec_root / "runs" / _RUN
        self.run_dir.mkdir(parents=True)
        self.workspace_corpus = wf._open_or_create_corpus(self.spec_root)
        records.create_ledger(self.spec_root, self.workspace_corpus, SELECTION)
        self.recorder = Recorder()
        self.key = records.task_key(DEV.task_id)
        self.leased = self.run_dir / "tasks" / self.key / "leased"
        self.evidence = records.task_evidence_dir(self.run_dir, self.key)
        self.recorder.evidence = self.evidence
        self.clock = FakeClock()
        self.now = FakeNow()
        self.arm = arm
        self.args = argparse.Namespace(
            arm=arm,
            single_call=arm == "C",
            storage_limit_mb=64,
            cpus=2,
            memory_mb=1024,
            exploration_rounds=0 if arm == "C" else 1,
            tests_revision=_REVISION,
            lifecycle_out=tmp_path / "lifecycle.jsonl",
            rerun_reason=None,
            skip_disk_check=True,
            backend_config=None,
            backend_limit_mode=None,
            backend_limit_deadline_seconds=None,
            max_turns=5,
            planner_count=3,
            programbench_fingerprint_inputs=task_mod.FingerprintInputs(
                settings={"arm": arm},
                driver_sha256="8" * 64,
                development_budget_digest="sha256:" + "3" * 64,
                pricing_identity=None,
                routing_fingerprint="sha256:" + "4" * 64,
                source_fingerprint="sha256:" + "6" * 64,
            ),
        )
        self.replay_outcome: replay.ReplayResult | BaseException = _replay_result()
        self.capture_refusal: BaseException | None = None
        self.capture_with_compile = True
        self.cascade_error: str | None = None
        self.install()

    # ----- fakes -----

    def install(self) -> None:
        mp = self.monkeypatch
        rec = self.recorder
        mp.setattr(task_mod, "_monotonic", self.clock)
        mp.setattr(task_mod, "_utc_now", self.now)

        def quota(paths: Any, **kwargs: Any) -> FakeQuota:
            return FakeQuota(rec, paths, **kwargs)

        mp.setattr(task_mod, "DirectoryGrowthQuota", quota)

        def pull(image: str) -> str:
            rec.call("pull", image)
            return _REFERENCE

        mp.setattr(task_mod, "pull_image", pull)

        def derive(**kwargs: Any) -> containers.DerivedReferenceImage:
            rec.call("derive", kwargs)
            return _derived()

        mp.setattr(containers, "derive_reference_image", derive)

        def export(derived: Any, destination: Path, **kwargs: Any) -> str:
            rec.call("pristine", destination)
            destination.mkdir()
            (destination / "README.md").write_text("# documentation\n")
            return _PRISTINE

        mp.setattr(containers, "export_pristine_tree", export)

        def populate(image: str, workspace: Path, **kwargs: Any) -> str:
            rec.call("populate", {"image": image, **kwargs})
            _populate_tree(workspace)
            return _COMMIT

        mp.setattr(task_mod, "populate_workspace_from_image", populate)

        def seed(ctx: probes.ProbeContext) -> None:
            probes.require_time(ctx.deadline.check("seed_survey"))
            rec.call("seed_survey", ctx)

        mp.setattr(probes, "run_seed_survey", seed)

        def explore(ctx: probes.ProbeContext, *, rounds: int, ledger: Any) -> probes.ExplorationResult:
            rec.call("exploration", rounds)
            return probes.ExplorationResult(rounds=(), ended="stop", cost_usd=0.0, development_budget={})

        mp.setattr(probes, "run_exploration", explore)

        def finish(ctx: probes.ProbeContext) -> object:
            probes.require_time(ctx.deadline.check("materialise"))
            rec.call("materialise")
            return object()

        mp.setattr(probes, "finish_probing", finish)
        mp.setattr(probes, "manifest_identity", lambda _manifest: _MANIFEST)
        mp.setattr(probes, "reference_rounds", lambda _ctx: ())
        mp.setattr(probes, "restore_probing", lambda _ctx: rec.call("restore_probing"))

        def start(inst: Any, **kwargs: Any) -> str:
            rec.call("authoring_container", {"inst": inst, **kwargs})
            (kwargs["host_logs_dir"] / "run.log").write_text("log line\n")
            return "authoring-cid"

        mp.setattr(task_mod, "start_authoring_container", start)

        def run_cascade(inputs: cascade.CascadeInputs, **_kwargs: Any) -> cascade.CascadeResult:
            probes.require_time(inputs.deadline.check("cascade"))
            rec.call("cascade", inputs)
            evidence = inputs.leased / "gate" / "evidence" / "0001"
            evidence.mkdir(parents=True)
            (evidence / "report.md").write_text("verdict: match\n")
            return cascade.CascadeResult(
                operation_id=cascade.architect_operation_id(inputs.task_key),
                returncode=0,
                error=self.cascade_error,
                child_status="architect_complete",
                child_terminal_class="succeeded",
                child_error=None,
                rollback_applied=None,
                budget_usd=inputs.task_budget_usd,
                cancel_fired=False,
            )

        mp.setattr(cascade, "run_cascade", run_cascade)
        mp.setattr(records, "child_cost", lambda *_args: ({"total_usd": 0.25}, None, None))

        def capture(**kwargs: Any) -> cascade.CaptureResult:
            rec.call("capture", kwargs)
            if kwargs["prior_attestation_required"] and kwargs["prior_attestation"] is None:
                raise cascade.CaptureSettlementError("the authoring call's settlement is unproven")
            leased = kwargs["leased"]
            destination = _write_candidate(leased, with_compile=self.capture_with_compile)
            source = cascade.CaptureSource(kind=cascade.CAPTURE_SOURCE_WORKSPACE, path=leased / "authoring")
            if self.capture_refusal is not None:
                return cascade.CaptureResult(
                    source=source, settlement={}, tree=None, report=None, refusal=self.capture_refusal
                )
            return cascade.CaptureResult(
                source=source,
                settlement={"workspace_patch_sha256": "0" * 64, "workspace_patch_bytes": 1},
                tree=destination,
                report=tree.TreeCopyReport(files=2, bytes=64, links=0),
                refusal=None,
            )

        mp.setattr(cascade, "capture_candidate", capture)

        def replay_submission(**kwargs: Any) -> replay.ReplayResult:
            rec.call("replay", kwargs)
            outcome = self.replay_outcome
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        mp.setattr(replay, "replay_submission", replay_submission)
        mp.setattr(task_mod, "teardown_instance_container", lambda cid, image=None: rec.call("teardown", cid))

        def kill(scope: str, key: str, *, run_docker: Any) -> tuple[str, ...]:
            rec.call("kill", key)
            return ()

        mp.setattr(containers, "kill_task_containers", kill)

        def remove_containers(scope: str, key: str, *, run_docker: Any) -> tuple[str, ...]:
            rec.call("remove_containers", key)
            return ()

        mp.setattr(containers, "remove_task_containers", remove_containers)
        mp.setattr(containers, "remove_derived_image", lambda derived, *, run_docker: rec.call("remove_image"))
        mp.setattr(task_mod, "check_disk_headroom", lambda: rec.call("disk_headroom"))

        real_update = records.update_ledger
        real_commit = records.commit_task_record
        real_hold_or_issue = records.hold_or_issue

        def update_ledger(*args: Any, **kwargs: Any) -> Any:
            rec.event("ledger_update")
            return real_update(*args, **kwargs)

        def commit_task_record(*args: Any, **kwargs: Any) -> Any:
            rec.event(f"commit:{kwargs['name']}")
            return real_commit(*args, **kwargs)

        def hold_or_issue(**kwargs: Any) -> Any:
            rec.call("hold_or_issue", kwargs)
            return real_hold_or_issue(**kwargs)

        mp.setattr(records, "update_ledger", update_ledger)
        mp.setattr(records, "commit_task_record", commit_task_record)
        mp.setattr(records, "hold_or_issue", hold_or_issue)

    # ----- running -----

    def run_task(self, *, exploration_allowed: bool = False, limit: int = 1000) -> task_mod.TaskSummary:
        return task_mod.run_programbench_task(
            args=self.args,
            run_dir=self.run_dir,
            spec_root=self.spec_root,
            task=DEV,
            arm=self.arm,
            image_digest_pin=None,
            task_budget_usd=5.0,
            deadline_spec=TaskDeadlineSpec(limit_seconds=limit),
            prior_wall_seconds=0.0,
            exploration_allowed=exploration_allowed,
            run_docker=cast(Any, lambda *_args, **_kwargs: None),
        )

    def ledger(self) -> Any:
        ledger, _digest = records.load_ledger(self.spec_root)
        return ledger


@pytest.fixture()
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    return Env(tmp_path, monkeypatch)


# ---------- the whole task ----------


def test_a_task_runs_every_step_in_order_and_issues_one_attempt(env: Env) -> None:
    summary = env.run_task()

    assert summary.status == records.STATUS_SUBMITTED, summary.error
    events = env.recorder.events
    order = [
        "quota_enter",
        "pull",
        "derive",
        "pristine",
        "populate",
        "seed_survey",
        "materialise",
        "authoring_container",
        "cascade",
        "restore_probing",
        "capture",
        "replay",
        "hold_or_issue",
        "teardown",
        "kill",
        "remove_containers",
        "quota_exit",
        "retire",
        "remove_image",
    ]
    positions = [env.recorder.index(name) for name in order]
    assert positions == sorted(positions)
    # The lease is taken on an empty root, before anything is pulled.
    assert env.recorder.leased_empty_at_enter is True
    # Ledger first, then the attempt record.
    assert events.index("ledger_update") < events.index("commit:attempt")
    ledger = env.ledger()
    (entry,) = ledger.entries_for(DEV.task_id, "dryrun")
    assert entry.attempt.image_digest == _DIGEST
    assert summary.attempt_nonce == entry.attempt.nonce
    dispatch = env.evidence / records.DISPATCH_DIR_NAME
    assert (dispatch / records.DISPATCH_ATTEMPT_NAME).is_file()
    assert json.loads((dispatch / records.DISPATCH_IMAGE_NAME).read_text()) == {"image_reference": _REFERENCE}
    # The checkout's refused top-level names are gone; .pb is excluded.
    assert summary.upstream_removed == ("conftest.py", "eval", "executable", "pkg", "tool.py")
    authoring_exclude = env.recorder.calls["populate"][0]
    assert authoring_exclude["image"] == _IMAGE_ID
    assert authoring_exclude["image_app_path"] == "/workspace"
    assert authoring_exclude["image_resolver"] is not None
    # The image's checkout is not at the commit the task lists: the image is
    # pinned by its id, and its own HEAD is taken as found.
    assert authoring_exclude["base_commit"] is None
    assert authoring_exclude["base_commit_from_image"] is True
    # The authoring container runs the TASK image at /workspace.
    started = env.recorder.calls["authoring_container"][0]
    assert started["inst"].docker_image == _REFERENCE
    assert started["workspace_destination"] == "/workspace"
    assert started["image_resolver"] is None
    # Exploration was not allowed for this task.
    assert "exploration" not in env.recorder.calls
    assert summary.exploration == {"allowed": False, "reason": task_mod.EXPLORATION_REFUSED}
    # Storage: copied out before release, emptied and removed before retire.
    assert env.recorder.logs_copied_at_exit is True
    assert env.recorder.leased_present_at_retire is False
    assert not os.path.lexists(env.leased)
    assert summary.cleanup_status == task_mod.CLEANUP_OK
    assert summary.storage_settlement is not None
    assert summary.storage_settlement["status"] == task_mod.SETTLEMENT_SETTLED
    # Refs are lifted, costs counted, the gate evidence recorded.
    assert summary.attempt_refs and summary.submission_archive_refs and summary.integrity_report_refs
    assert summary.cost_usd == pytest.approx(0.25)
    assert summary.gate_rounds is not None and summary.gate_rounds["runs"] == 1
    assert (env.evidence / "gate" / "0001" / "report.md").is_file()
    assert summary.observation_manifest_identity == _MANIFEST


def test_the_task_summary_has_its_frozen_keys_and_is_json(env: Env) -> None:
    payload = env.run_task().to_payload()

    assert tuple(payload) == task_mod.TASK_SUMMARY_KEYS
    for key in (
        "task_id",
        "status",
        "image_reference",
        "image_digest",
        "derived_image_id",
        "reference_hash_measured",
        "reference_hash_listed",
        "container_uid",
        "probe_scratch_fs",
        "upstream_removed",
        "deadline",
        "attempt_started_at",
        "prior_wall_seconds",
        "wall_seconds",
        "deadline_overrun_seconds",
        "seed_batch_ref",
        "exploration",
        "observation_manifest_identity",
        "gate_rounds",
        "cascade",
        "capture",
        "archive",
        "integrity",
        "replay",
        "attempt_nonce",
        "hold",
        "storage_settlement",
        "cleanup_status",
        "costs",
        *wf.REF_LIST_KEYS,
    ):
        assert key in payload
    json.dumps(payload, allow_nan=False)


def test_exploration_runs_only_with_a_safety_entry(env: Env) -> None:
    summary = env.run_task(exploration_allowed=True)

    assert summary.status == records.STATUS_SUBMITTED
    assert env.recorder.calls["exploration"] == [1]
    assert summary.exploration is not None and summary.exploration["allowed"] is True


def test_an_unavailable_replay_holds_the_task_and_dispatches_nothing(env: Env) -> None:
    env.replay_outcome = replay.ReplayUnavailable("post_build_diff", "timeout")

    summary = env.run_task()

    assert summary.status == records.STATUS_INTEGRITY_HELD
    assert summary.hold is not None
    assert env.ledger().hold_for(DEV.task_id, "dryrun") is not None
    assert not env.ledger().entries_for(DEV.task_id, "dryrun")
    assert not (env.evidence / records.DISPATCH_DIR_NAME).exists()
    assert summary.integrity is not None and "replay.unavailable" in summary.integrity["rules"]


@pytest.mark.parametrize("name", ["Widget0", "widget0", "widget0-2.1"])
def test_the_program_on_path_is_found_in_either_spelling(env: Env, name: str) -> None:
    # No task field names the program: the repository's last component does,
    # in its own letter case, and the task id carries it in lower case. The
    # PATH match is case-sensitive, so both spellings are looked for.
    env.replay_outcome = _replay_result(path_executables=(f"/usr/local/bin/{name}", "/usr/bin/cc"))

    summary = env.run_task()

    assert summary.integrity is not None
    assert integrity.RULE_PROGRAM_ON_PATH in summary.integrity["rules"]


def test_the_gate_evidence_is_copied_reports_first_and_counted(env: Env) -> None:
    # A cap that holds the reports and the newest batch only: the older
    # batch is listed with its sha256, never copied.
    env.monkeypatch.setattr(task_mod, "MAX_GATE_EVIDENCE_BYTES", 4096)
    real_cascade = cascade.run_cascade
    old_batch = b"o" * 3800

    def cascade_with_runs(inputs: cascade.CascadeInputs, **kwargs: Any) -> cascade.CascadeResult:
        # The gate's own root exists before the Architect starts.
        assert (inputs.leased / "gate").is_dir()
        result = real_cascade(inputs, **kwargs)
        evidence = inputs.leased / "gate" / "evidence"
        for seq, verdict, batch in (("0002", "mismatch", old_batch), ("0003", "match", b"n" * 500)):
            run = evidence / seq
            run.mkdir()
            (run / "outcome.json").write_text(
                json.dumps({"schema": gate.GATE_EVIDENCE_SCHEMA, "seq": seq, "verdict": verdict})
            )
            (run / "tail.txt").write_text(f"verdict {verdict}\n")
            (run / "candidate-round-0001.json").write_bytes(batch)
        return result

    env.monkeypatch.setattr(cascade, "run_cascade", cascade_with_runs)

    summary = env.run_task()

    assert summary.status == records.STATUS_SUBMITTED, summary.error
    copied = env.evidence / "gate"
    assert (copied / "0002" / "outcome.json").is_file() and (copied / "0002" / "tail.txt").is_file()
    assert (copied / "0003" / "candidate-round-0001.json").is_file()
    assert not (copied / "0002" / "candidate-round-0001.json").exists()
    assert summary.storage_settlement is not None
    gate_copy = summary.storage_settlement["copy_out"]["gate"]
    assert gate_copy["omitted_batches"] == [
        {"path": "0002/candidate-round-0001.json", "sha256": hashlib.sha256(old_batch).hexdigest()}
    ]
    assert summary.gate_rounds is not None
    assert summary.gate_rounds["runs"] == 3
    assert summary.gate_rounds["verdicts"] == {"match": 1, "mismatch": 1}
    assert summary.gate_rounds["unreadable"] == ["0001"]


def test_a_refused_export_is_held_without_a_replay(env: Env) -> None:
    env.capture_refusal = tree.TreeCopyRefused(submission.ArchiveRule.SYMLINK_ABSOLUTE, "link")

    summary = env.run_task()

    assert summary.status == records.STATUS_INTEGRITY_HELD
    assert "replay" not in env.recorder.calls
    assert env.ledger().hold_for(DEV.task_id, "dryrun") is not None


def test_a_tree_without_a_build_script_is_no_candidate(env: Env) -> None:
    env.capture_with_compile = False

    summary = env.run_task()

    assert summary.status == records.STATUS_NO_CANDIDATE
    assert "hold_or_issue" not in env.recorder.calls
    assert not env.ledger().entries_for(DEV.task_id, "dryrun")


def _raise(exc: BaseException) -> Any:
    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise exc

    return fail


@pytest.mark.parametrize(
    ("target", "attribute", "status"),
    [
        (task_mod, "pull_image", records.STATUS_SETUP_FAILED),
        (containers, "derive_reference_image", records.STATUS_SETUP_FAILED),
        (containers, "export_pristine_tree", records.STATUS_SETUP_FAILED),
        (task_mod, "populate_workspace_from_image", records.STATUS_SETUP_FAILED),
        (probes, "run_seed_survey", records.STATUS_SETUP_FAILED),
        (probes, "finish_probing", records.STATUS_SETUP_FAILED),
        (task_mod, "start_authoring_container", records.STATUS_SETUP_FAILED),
        (cascade, "capture_candidate", records.STATUS_CASCADE_ERROR),
    ],
)
def test_each_failure_point_has_its_status(env: Env, target: Any, attribute: str, status: str) -> None:
    error = cascade.CaptureSettlementError("refused") if attribute == "capture_candidate" else RuntimeError("refused")
    env.monkeypatch.setattr(target, attribute, _raise(error))

    summary = env.run_task()

    assert summary.status == status
    assert "hold_or_issue" not in env.recorder.calls
    assert not os.path.lexists(env.leased)
    assert summary.cleanup_status == task_mod.CLEANUP_OK
    assert "remove_image" in env.recorder.events or attribute in ("pull_image", "derive_reference_image")


@pytest.mark.parametrize(
    ("target", "attribute"),
    [
        (probes, "finish_probing"),
        (task_mod, "start_authoring_container"),
        (probes, "reference_rounds"),
    ],
)
def test_a_failure_after_the_explorer_ran_is_a_cascade_error(env: Env, target: Any, attribute: str) -> None:
    env.monkeypatch.setattr(target, attribute, _raise(RuntimeError("refused")))

    summary = env.run_task(exploration_allowed=True)

    # A paid role already ran: the task is not retryable without a reason.
    assert env.recorder.calls["exploration"] == [1]
    assert summary.status == records.STATUS_CASCADE_ERROR
    assert summary.status not in records.RETRYABLE_TASK_STATUSES
    assert "hold_or_issue" not in env.recorder.calls


def test_a_failed_bundle_after_the_ledger_issue_still_reports_submitted(env: Env) -> None:
    env.monkeypatch.setattr(records, "write_dispatch_bundle", _raise(OSError("disk full")))

    summary = env.run_task()

    (entry,) = env.ledger().entries_for(DEV.task_id, "dryrun")
    # The ledger is the authority: the attempt is issued, the summary says so.
    assert summary.status == records.STATUS_SUBMITTED
    assert summary.attempt_nonce == entry.attempt.nonce
    assert summary.error is not None and "disk full" in summary.error


def test_the_checkout_is_rerooted_on_a_commit_that_names_no_task(env: Env) -> None:
    summary = env.run_task()

    assert summary.status == records.STATUS_SUBMITTED, summary.error
    base = summary.base_commit
    assert base is not None and len(base) == 40 and base != _COMMIT
    assert task_identifiers_in_text(base, DEV) == ()
    assert env.recorder.calls["cascade"][0].base_commit == base
    assert env.recorder.calls["capture"][0]["base_commit"] == base
    corpus = Corpus(records.task_corpus_dir(env.spec_root, "dryrun", env.key))
    spec = corpus.latest_spec()
    assert spec is not None and spec.project_context.base_commit == base
    assert task_identifiers_in_text(_planner_user_message(spec), DEV) == ()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_prepared_checkout_is_one_neutral_commit_and_drops_nested_refusals(tmp_path: Path) -> None:
    def make(root: Path) -> Path:
        workspace = root / "authoring"
        workspace.mkdir(parents=True)
        _populate_tree(workspace)
        (workspace / ".git" / "HEAD").write_text(_COMMIT + "\n")
        (workspace / "docs" / "tests").mkdir()
        (workspace / "docs" / "tests" / "conftest.py").write_text("\n")
        (workspace / "docs" / "tox.ini").write_text("[tox]\n")
        (workspace / "vendor").mkdir()
        (workspace / "vendor" / ".git").write_text("gitdir: ../.git/modules/vendor\n")
        (workspace / "vendor" / "lib.c").write_text("int x;\n")
        (workspace / "docs" / "absolute").symlink_to("/etc/hostname")
        (workspace / "docs" / "escape").symlink_to("../../outside")
        (workspace / "docs" / "inside").symlink_to("guide.md")
        return workspace

    first = make(tmp_path / "one")
    prepared = task_mod._prepare_authoring_checkout(first)

    assert prepared.removed == (
        "conftest.py",
        "docs/absolute",
        "docs/escape",
        "docs/tests/conftest.py",
        "docs/tox.ini",
        "eval",
        "executable",
        "pkg",
        "tool.py",
        "vendor/.git",
    )
    assert (first / "docs" / "inside").is_symlink()
    assert (first / "vendor" / "lib.c").is_file()
    assert len(prepared.base_commit) == 40 and prepared.base_commit != _COMMIT
    git = ["git", "-C", str(first)]
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
    assert head.stdout.strip() == prepared.base_commit
    count = subprocess.run([*git, "rev-list", "--count", "--all"], capture_output=True, text=True, check=True)
    assert count.stdout.strip() == "1"
    log = subprocess.run([*git, "log", "--format=%an%n%ae%n%s"], capture_output=True, text=True, check=True)
    assert task_identifiers_in_text(log.stdout, DEV) == ()
    tracked = subprocess.run([*git, "ls-files"], capture_output=True, text=True, check=True)
    assert "docs/guide.md" in tracked.stdout.splitlines()
    status = subprocess.run([*git, "status", "--porcelain"], capture_output=True, text=True, check=True)
    assert status.stdout == ""
    assert "/.pb/" in (first / ".git" / "info" / "exclude").read_text().splitlines()
    assert (first / ".pb" / "obs").is_dir() and (first / ".pb" / "gate").is_dir()
    hooks = first / ".git" / "hooks"
    assert not hooks.exists() or not any(hooks.iterdir())
    # The same tree gives the same commit: a resumed attempt binds the same Spec.
    second = make(tmp_path / "two")
    assert task_mod._prepare_authoring_checkout(second).base_commit == prepared.base_commit


def test_a_linked_project_file_after_the_build_is_a_finding(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate-tree"
    candidate.mkdir()
    (candidate / "gen.toml").write_text("[project]\nname = 'x'\n")

    read, finding = task_mod._read_project_file(
        candidate, "pyproject.toml", replay.ReadOutcome("symlink", link_target="gen.toml")
    )

    # The build may have rewritten the target: the pre-build bytes prove nothing.
    assert read is None
    assert finding is not None and finding.rule == integrity.RULE_TEST_HARNESS_WRITE


def _arm_c_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Env, list[int]]:
    env = Env(tmp_path, monkeypatch, arm="C")
    calls: list[int] = []

    def run_implement(namespace: argparse.Namespace, **kwargs: Any) -> int:
        calls.append(1)
        return 0

    monkeypatch.setattr(cascade, "run_implement", run_implement)
    monkeypatch.setattr(_outcome, "child_operation", lambda *_args, **_kwargs: contextlib.nullcontext())
    monkeypatch.setattr(cascade, "attest_mutation_journal_settlement", _raise(RuntimeError("journal")))
    marker = cascade.single_call_marker_path(records.task_corpus_dir(env.spec_root, "C", env.key))
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}\n")
    return env, calls


def test_a_run_wide_reason_never_removes_another_attempts_call_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, calls = _arm_c_env(tmp_path, monkeypatch)
    env.args.rerun_reason = "an unrelated task lost its host"

    summary = env.run_task()

    # This task's resume did not use the reason: the consumed marker stands.
    assert calls == []
    assert summary.status == records.STATUS_CASCADE_ERROR
    assert summary.cascade is not None and summary.cascade["refused"] == "single_call_already_started"


def test_a_reason_this_task_used_removes_its_call_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, calls = _arm_c_env(tmp_path, monkeypatch)
    env.args.rerun_reason = "the host lost its network during the call"
    env.args.programbench_rerun_reason_used = True

    env.run_task()

    assert calls == [1]


def test_a_skipped_task_row_has_every_summary_key(env: Env) -> None:
    @contextlib.contextmanager
    def busy(*_args: Any, **_kwargs: Any) -> Iterator[None]:
        raise TaskLeaseBusy("held elsewhere")
        yield  # pragma: no cover

    real = records.execute_task_with_checkpoint
    env.monkeypatch.setattr(
        records, "execute_task_with_checkpoint", lambda **kwargs: real(lease=busy, **kwargs)
    )

    _status, summaries, _halt = wf._implement_serial(
        _loop_args(env, budget_usd=None),
        FakeHandle(env.run_dir),  # type: ignore[arg-type]
        (DEV,),
        spec_root=env.spec_root,
        pins={},
        safety=None,
        inputs=env.args.programbench_fingerprint_inputs,
    )

    (row,) = summaries
    assert set(task_mod.TASK_SUMMARY_KEYS) <= set(row)
    assert row["status"] == records.STATUS_LEASE_BUSY
    json.dumps(row, allow_nan=False)


def test_the_summary_start_is_the_lifecycle_rows_start(env: Env) -> None:
    outcome = records.execute_task_with_checkpoint(
        args=env.args,
        run_dir=env.run_dir,
        spec_root=env.spec_root,
        task=DEV,
        arm="dryrun",
        image_digest_pin=None,
        task_budget_usd=5.0,
        deadline_spec=TaskDeadlineSpec(limit_seconds=1000),
        exploration_allowed=False,
        fingerprint="sha256:" + "1" * 64,
        run_task=task_mod.run_programbench_task,
        clock=env.clock,
        now=env.now,
        lease=_no_lease,
    )

    (row,) = records.read_lifecycle(env.args.lifecycle_out)
    assert outcome.summary is not None
    assert outcome.summary.to_payload()["attempt_started_at"] == row.attempt_started_at


def test_a_cascade_exception_is_a_cascade_error_without_capture(env: Env) -> None:
    env.cascade_error = "RuntimeError: boom"

    summary = env.run_task()

    assert summary.status == records.STATUS_CASCADE_ERROR
    assert "capture" not in env.recorder.calls
    assert summary.cascade is not None and summary.cascade["error"] == "RuntimeError: boom"


def test_exploration_that_used_the_budget_is_budget_exhausted(env: Env) -> None:
    env.monkeypatch.setattr(cascade, "run_cascade", _raise(cascade.CascadeBudgetExhausted("none left")))

    summary = env.run_task()

    assert summary.status == records.STATUS_BUDGET_EXHAUSTED


def test_no_quota_helper_stops_the_task_before_any_pull(env: Env) -> None:
    FakeQuota.enter_error = StorageQuotaBackendUnavailable("no helper")
    try:
        summary = env.run_task()
    finally:
        FakeQuota.enter_error = None

    assert summary.status == records.STATUS_STORAGE_UNAVAILABLE
    assert "pull" not in env.recorder.calls
    assert not os.path.lexists(env.leased)


def _expiring(target: str, clock: FakeClock) -> type[TaskDeadline]:
    class ExpiringDeadline(TaskDeadline):
        def check(self, step: str) -> Any:
            if step == target:
                clock.value += 1_000_000.0
            return super().check(step)

    return ExpiringDeadline


@pytest.mark.parametrize(
    "step",
    [
        "storage_lease",
        "pull",
        "derive_reference",
        "pristine",
        "populate",
        "seed_survey",
        "materialise",
        "authoring_container",
        "cascade",
        "capture",
        "archive",
    ],
)
def test_expiry_at_each_check_ends_the_task_without_an_attempt(env: Env, step: str) -> None:
    env.monkeypatch.setattr(task_mod, "TaskDeadline", _expiring(step, env.clock))

    summary = env.run_task()

    assert summary.status == records.STATUS_DEADLINE_EXPIRED
    assert summary.error_step == step
    assert "hold_or_issue" not in env.recorder.calls
    ledger = env.ledger()
    assert not ledger.entries_for(DEV.task_id, "dryrun")
    assert ledger.hold_for(DEV.task_id, "dryrun") is None
    assert not os.path.lexists(env.leased)
    assert summary.deadline_overrun_seconds > 0
    if step in ("capture", "archive"):
        # Capture and the archive still run as evidence; the replay does not.
        assert "capture" in env.recorder.calls
        assert summary.archive is not None and summary.archive["status"] == records.ARCHIVE_ARCHIVED
        assert "replay" not in env.recorder.calls


def test_a_replay_that_ends_after_the_deadline_still_issues_the_attempt(env: Env) -> None:
    # Solver time ends at the capture: a candidate captured in time is
    # replayed with its full build time and issued; the overrun is recorded.
    real_replay = replay.replay_submission

    def slow_replay(**kwargs: Any) -> replay.ReplayResult:
        result = real_replay(**kwargs)
        env.clock.value += 5_000.0
        return result

    env.monkeypatch.setattr(replay, "replay_submission", slow_replay)

    summary = env.run_task(limit=1000)

    assert summary.status == records.STATUS_SUBMITTED, summary.error
    assert summary.deadline_overrun_seconds >= 4_000.0
    (entry,) = env.ledger().entries_for(DEV.task_id, "dryrun")
    assert summary.attempt_nonce == entry.attempt.nonce
    assert summary.deadline is not None and summary.deadline["expired"] is None


def test_a_held_archive_after_the_deadline_passed_is_still_held(env: Env) -> None:
    env.capture_refusal = tree.TreeCopyRefused(submission.ArchiveRule.SYMLINK_ABSOLUTE, "link")
    real_build = records.build_archive

    def slow_build(**kwargs: Any) -> Any:
        outcome = real_build(**kwargs)
        env.clock.value += 5_000.0
        return outcome

    env.monkeypatch.setattr(records, "build_archive", slow_build)

    summary = env.run_task(limit=1000)

    assert summary.status == records.STATUS_INTEGRITY_HELD, summary.error
    assert env.ledger().hold_for(DEV.task_id, "dryrun") is not None


def test_a_capture_that_fails_after_the_deadline_expired_ends_as_deadline_expired(env: Env) -> None:
    # The expiry found at the capture check decides the status; the capture
    # then only gathers evidence, so its failure is recorded, not reported
    # as the task's status.
    env.monkeypatch.setattr(task_mod, "TaskDeadline", _expiring("capture", env.clock))
    env.monkeypatch.setattr(
        cascade, "capture_candidate", _raise(cascade.CaptureSettlementError("settlement refused"))
    )

    summary = env.run_task()

    assert summary.status == records.STATUS_DEADLINE_EXPIRED, (summary.error_step, summary.error)
    assert summary.error_step == "capture"
    assert summary.capture is not None and "settlement refused" in str(summary.capture["error"])
    assert "replay" not in env.recorder.calls and "hold_or_issue" not in env.recorder.calls


def test_a_capture_failure_before_the_deadline_is_a_cascade_error(env: Env) -> None:
    env.monkeypatch.setattr(
        cascade, "capture_candidate", _raise(cascade.CaptureSettlementError("settlement refused"))
    )

    summary = env.run_task()

    assert summary.status == records.STATUS_CASCADE_ERROR
    assert summary.error_step == "capture"


@pytest.mark.parametrize("expires", [True, False], ids=["after_the_deadline", "in_time"])
def test_a_seed_batch_cut_by_the_deadline_ends_deadline_expired_with_the_expiry(
    env: Env, expires: bool
) -> None:
    env.monkeypatch.setattr(probes, "run_seed_survey", _REAL_SEED_SURVEY)

    def observe(_ctx: Any, _specs: Any, *, timeout: float) -> Any:
        if expires:
            env.clock.value += 2_000.0
        raise RuntimeError("the probe batch timed out")

    env.monkeypatch.setattr(probes, "_observe", observe)

    summary = env.run_task()

    assert "cascade" not in env.recorder.calls and "hold_or_issue" not in env.recorder.calls
    assert summary.deadline is not None
    if expires:
        assert summary.status == records.STATUS_DEADLINE_EXPIRED, (summary.error_step, summary.error)
        assert summary.error_step == "seed_survey_batch"
        assert summary.deadline["expired"] is not None
        assert summary.deadline["expired"]["step"] == "seed_survey_batch"
    else:
        assert summary.status == records.STATUS_SETUP_FAILED
        assert summary.error_step == "seed_survey"
        assert summary.deadline["expired"] is None


def _late(run: Any, clock: FakeClock) -> Any:
    def late(*args: Any, **kwargs: Any) -> Any:
        result = run(*args, **kwargs)
        clock.value += 2_000.0
        return result

    return late


def test_a_cascade_error_after_the_deadline_still_captures_and_ends_deadline_expired(env: Env) -> None:
    env.cascade_error = "RuntimeError: boom"
    env.monkeypatch.setattr(cascade, "run_cascade", _late(cascade.run_cascade, env.clock))

    summary = env.run_task()

    assert summary.status == records.STATUS_DEADLINE_EXPIRED, (summary.error_step, summary.error)
    assert summary.error_step == "cascade_result"
    assert "capture" in env.recorder.calls
    assert "hold_or_issue" not in env.recorder.calls and "replay" not in env.recorder.calls
    assert summary.cascade is not None and summary.cascade["error"] == "RuntimeError: boom"
    assert summary.archive is not None


def test_an_architect_stopped_at_a_tier_checkpoint_after_the_deadline_is_captured_as_evidence(
    env: Env,
) -> None:
    real = cascade.run_cascade

    def stopped(inputs: cascade.CascadeInputs, **kwargs: Any) -> cascade.CascadeResult:
        result = real(inputs, **kwargs)
        env.clock.value += 2_000.0
        # The deadline hook halted the walk: Architect returns 1, no error.
        return dataclasses.replace(result, returncode=1, cancel_fired=True)

    env.monkeypatch.setattr(cascade, "run_cascade", stopped)

    summary = env.run_task()

    assert summary.status == records.STATUS_DEADLINE_EXPIRED, (summary.error_step, summary.error)
    assert summary.error_step == "capture"
    assert "capture" in env.recorder.calls
    assert "hold_or_issue" not in env.recorder.calls


def _single_call_result(*, error: str | None, refused: str | None = None) -> cascade.SingleCallResult:
    return cascade.SingleCallResult(
        operation_id=cascade.single_call_operation_id("key"),
        returncode=None,
        error=error,
        refused=refused,
        attestation=None,
        attestation_error=None,
        wall_cap_seconds=100.0,
        development_budget=None,
    )


@pytest.mark.parametrize("expires", [True, False], ids=["after_the_deadline", "in_time"])
def test_a_single_call_error_after_the_deadline_captures_and_fails_closed_as_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, expires: bool
) -> None:
    env, _calls = _arm_c_env(tmp_path, monkeypatch)

    def errored(**_kwargs: Any) -> cascade.SingleCallResult:
        if expires:
            env.clock.value += 2_000.0
        return _single_call_result(error="RuntimeError: provider dropped the call")

    monkeypatch.setattr(cascade, "run_single_call", errored)

    summary = env.run_task()

    assert "hold_or_issue" not in env.recorder.calls and "replay" not in env.recorder.calls
    if expires:
        assert summary.status == records.STATUS_DEADLINE_EXPIRED, (summary.error_step, summary.error)
        assert summary.error_step == "cascade_result"
        # No settlement proof of the call: the capture fails closed, and its
        # failure is kept as evidence under the expiry.
        assert "capture" in env.recorder.calls
        assert summary.capture is not None and "unproven" in str(summary.capture["error"])
    else:
        assert summary.status == records.STATUS_CASCADE_ERROR
        assert summary.error_step == "single_call"
        assert "capture" not in env.recorder.calls


def test_a_refusal_before_the_single_call_is_not_turned_into_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env, _calls = _arm_c_env(tmp_path, monkeypatch)

    def refused(**_kwargs: Any) -> cascade.SingleCallResult:
        env.clock.value += 2_000.0
        return _single_call_result(error=None, refused="single_call_already_started")

    monkeypatch.setattr(cascade, "run_single_call", refused)

    summary = env.run_task()

    assert summary.status == records.STATUS_CASCADE_ERROR
    assert summary.error_step == "single_call"
    assert "capture" not in env.recorder.calls


@pytest.mark.parametrize("expires", [True, False], ids=["after_the_deadline", "in_time"])
def test_an_archive_that_raises_keeps_its_error_and_the_expiry(env: Env, expires: bool) -> None:
    if expires:
        env.monkeypatch.setattr(task_mod, "TaskDeadline", _expiring("capture", env.clock))
    env.monkeypatch.setattr(records, "build_archive", _raise(OSError("no space left")))

    summary = env.run_task()

    assert "hold_or_issue" not in env.recorder.calls and "replay" not in env.recorder.calls
    if expires:
        assert summary.status == records.STATUS_DEADLINE_EXPIRED, (summary.error_step, summary.error)
        assert summary.error_step == "capture"
        assert summary.archive is not None and str(summary.archive["error"]).startswith("OSError")
    else:
        assert summary.status == records.STATUS_CASCADE_ERROR
        assert summary.error_step == "archive"
        assert summary.error is not None and summary.error.startswith("OSError")


class _FirstKeyCollides:
    """A recorded-key set whose first lookup collides."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.hit: list[tuple[int, int]] = []

    def __contains__(self, key: object) -> bool:
        if not self.hit:
            self.hit.append(cast(tuple[int, int], key))
            return True
        return key in self.hit

    def __len__(self) -> int:
        return self.size


class _AlwaysCollides:
    def __len__(self) -> int:
        return 2

    def __contains__(self, key: object) -> bool:
        return True


def test_a_recorded_identity_is_avoided_and_the_set_aside_directory_is_recorded(env: Env) -> None:
    stale = _FirstKeyCollides(size=3)
    seen: list[Path] = []
    env.monkeypatch.setattr(task_mod, "recorded_workspace_root_keys", lambda path: seen.append(path) or stale)

    summary = env.run_task()

    assert seen == [records.task_corpus_dir(env.spec_root, "dryrun", env.key)]
    assert summary.status == records.STATUS_SUBMITTED, (summary.error_step, summary.error)
    assert summary.authoring_identity == {
        "recorded_keys": 3,
        "set_aside": 1,
        "avoided_keys": [list(stale.hit[0])],
    }
    # The set-aside directory went with the leased root.
    assert not os.path.lexists(env.leased)
    assert summary.cleanup_status == task_mod.CLEANUP_OK


def test_identities_that_keep_colliding_end_setup_failed_before_any_model_call(env: Env) -> None:
    env.monkeypatch.setattr(task_mod, "recorded_workspace_root_keys", lambda _path: _AlwaysCollides())

    summary = env.run_task(exploration_allowed=True)

    assert summary.status == records.STATUS_SETUP_FAILED
    assert summary.error_step == "populate"
    for step in ("populate", "seed_survey", "exploration", "cascade"):
        assert step not in env.recorder.calls
    assert summary.cost_usd == 0.0
    assert not os.path.lexists(env.leased)


def test_an_expiry_at_populate_ends_the_task_before_the_identity_reader_runs(env: Env) -> None:
    # The reader walks every journal of the task Corpus; its time belongs to
    # the task, so the populate check must come first.
    read: list[Path] = []
    env.monkeypatch.setattr(task_mod, "TaskDeadline", _expiring("populate", env.clock))
    env.monkeypatch.setattr(
        task_mod, "recorded_workspace_root_keys", lambda path: read.append(path) or frozenset()
    )

    summary = env.run_task()

    assert summary.status == records.STATUS_DEADLINE_EXPIRED
    assert summary.error_step == "populate"
    assert read == []
    assert summary.authoring_identity is None


def test_a_reader_that_fails_ends_setup_failed_at_populate(env: Env) -> None:
    env.monkeypatch.setattr(
        task_mod, "recorded_workspace_root_keys", _raise(RuntimeError("journal inventory refused"))
    )

    summary = env.run_task(exploration_allowed=True)

    assert summary.status == records.STATUS_SETUP_FAILED
    assert summary.error_step == "populate"
    assert summary.error is not None and "journal inventory refused" in summary.error
    assert "populate" not in env.recorder.calls and "exploration" not in env.recorder.calls


def test_a_first_attempt_records_no_set_aside(env: Env) -> None:
    summary = env.run_task()

    assert summary.authoring_identity == {"recorded_keys": 0, "set_aside": 0, "avoided_keys": []}


def test_the_overrun_is_measured_when_the_task_ends_not_after_its_clean_up(env: Env) -> None:
    # A clean-up that takes long does not turn into a deadline overrun; its
    # time is reported on its own.
    env.monkeypatch.setattr(
        task_mod,
        "teardown_instance_container",
        lambda cid, image=None: setattr(env.clock, "value", env.clock.value + 5_000.0),
    )

    summary = env.run_task(limit=1000)

    assert summary.status == records.STATUS_SUBMITTED, summary.error
    assert summary.deadline_overrun_seconds == 0.0
    assert summary.cleanup_seconds >= 5_000.0
    assert summary.wall_seconds >= summary.cleanup_seconds


def test_a_stopped_task_container_left_behind_fails_the_clean_up(env: Env) -> None:
    env.monkeypatch.setattr(
        containers,
        "remove_task_containers",
        _raise(containers.ProgramBenchContainerError("1 task container(s) could not be removed")),
    )

    summary = env.run_task()

    assert summary.result_status == records.STATUS_SUBMITTED
    assert summary.status == records.STATUS_CLEANUP_FAILED
    assert summary.cleanup_status == task_mod.CLEANUP_FAILED
    assert any(item.startswith("remove:") for item in summary.cleanup_errors), summary.cleanup_errors


def test_gate_evidence_that_could_not_be_copied_out_is_a_record_error(env: Env) -> None:
    def refuse(_source: Path) -> Any:
        raise OSError(errno.ENOTDIR, "not a directory")

    env.monkeypatch.setattr(gate, "evidence_copy_order", refuse)

    summary = env.run_task()

    assert summary.status == records.STATUS_SUBMITTED, summary.error
    assert any(item.startswith("gate copy-out:") for item in summary.record_errors), summary.record_errors


def test_single_call_uses_the_directive_and_workspace_and_fails_closed_unsettled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = Env(tmp_path, monkeypatch, arm="C")
    seen: dict[str, Any] = {}

    def run_implement(namespace: argparse.Namespace, **kwargs: Any) -> int:
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(cascade, "run_implement", run_implement)
    monkeypatch.setattr(_outcome, "child_operation", lambda *_args, **_kwargs: contextlib.nullcontext())
    monkeypatch.setattr(cascade, "attest_mutation_journal_settlement", _raise(RuntimeError("journal")))

    summary = env.run_task()

    directive = seen["directive"]
    assert directive.creates_paths == ("compile.sh", "src/")
    assert directive.files_in_scope == ()
    assert seen["container_workdir"] == "/workspace"
    assert seen["container_id"] == "authoring-cid"
    assert Path(seen["cwd"]) == env.leased / "authoring"
    assert seen["read_call_limit"] == 96
    assert "exploration" not in env.recorder.calls
    assert summary.exploration == {"allowed": False, "reason": task_mod.EXPLORATION_NOT_IN_ARM}
    # The call's own settlement was not proven: capture refuses.
    assert env.recorder.calls["capture"][0]["prior_attestation_required"] is True
    assert summary.status == records.STATUS_CASCADE_ERROR
    assert not env.ledger().entries_for(DEV.task_id, "C")


# ---------- storage close-out ----------


@pytest.mark.parametrize("free_bytes, expected", [(0, "storage_quota_exceeded"), (32 * 2**20, "cascade_error")])
def test_a_lease_left_full_ends_storage_quota_exceeded_not_a_cascade_error(
    env: Env, free_bytes: int, expected: str
) -> None:
    # A lease bounded by the kernel never lets the growth pass the limit: the
    # writer gets "no space" first, the monitor never trips, and the step
    # that hit the bound fails. A lease found full when the task closes is
    # the task's storage overrun (kept on resume, counted 0), not an error a
    # rerun with a reason would pay for again. Room left keeps the error.
    def full_capture(**_kwargs: Any) -> cascade.CaptureResult:
        raise OSError(errno.ENOSPC, "No space left on device")

    env.monkeypatch.setattr(cascade, "capture_candidate", full_capture)
    env.monkeypatch.setattr(task_mod, "_lease_free_bytes", lambda _leased: free_bytes, raising=False)

    summary = env.run_task()

    assert summary.status == expected, (summary.error_step, summary.error)
    assert summary.result_status == expected
    assert summary.error_step == "capture"
    assert summary.storage_settlement is not None
    assert summary.storage_settlement["status"] == task_mod.SETTLEMENT_SETTLED
    assert summary.storage_settlement["lease_full"] is (free_bytes == 0)
    assert summary.attempt_nonce is None
    assert not env.ledger().entries_for(DEV.task_id, "dryrun")


def test_a_lease_is_full_when_less_than_its_margin_is_free() -> None:
    limit = 8192 * 2**20
    margin = task_mod.lease_full_margin_bytes(limit)

    assert task_mod.lease_full_margin_bytes(1) == task_mod.LEASE_FULL_MIN_FREE_BYTES
    assert task_mod.LEASE_FULL_MIN_FREE_BYTES <= margin < limit // 10
    assert task_mod._lease_is_full(margin - 1, limit) is True
    assert task_mod._lease_is_full(margin, limit) is False
    # A free space that cannot be read never makes a lease full.
    assert task_mod._lease_is_full(None, limit) is False


def test_a_full_lease_is_read_before_the_close_out_empties_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Once emptied, every lease reads as having room: a reading taken after
    # the removal would never find the lease full.
    def free_while_filled(root: Path) -> int:
        return 0 if any(Path(root).iterdir()) else 2**40

    monkeypatch.setattr(task_mod, "_lease_free_bytes", free_while_filled)
    quota, _recorder = _quota(tmp_path, None)
    leased = tmp_path / "leased"
    (leased / "authoring").mkdir(parents=True)
    (leased / "authoring" / "fill").write_bytes(b"x")

    settlement = task_mod._close_task_storage(quota, leased, tmp_path / "evidence", limit_bytes=256 * 2**20)

    assert settlement.status == task_mod.SETTLEMENT_SETTLED
    assert settlement.lease_full is True


def test_the_free_space_of_a_lease_is_what_an_unprivileged_writer_can_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Reserved blocks and the preferred block size do not count: only the
    # available fragments do.
    found = SimpleNamespace(f_bavail=3, f_bfree=1000, f_frsize=4096, f_bsize=65536)
    monkeypatch.setattr(task_mod.os, "statvfs", lambda _path: found, raising=False)
    assert task_mod._lease_free_bytes(tmp_path) == 3 * 4096
    monkeypatch.setattr(task_mod.os, "statvfs", _raise(OSError(errno.ENOENT, "gone")), raising=False)
    assert task_mod._lease_free_bytes(tmp_path) is None


def test_a_lease_full_at_close_outranks_an_expiry(env: Env) -> None:
    # Both statuses are kept on resume and count 0; the storage overrun is
    # reported, as for a tripped lease, and the expiry stays in the record.
    env.monkeypatch.setattr(task_mod, "TaskDeadline", _expiring("capture", env.clock))
    env.monkeypatch.setattr(task_mod, "_lease_free_bytes", lambda _leased: 0)

    summary = env.run_task()

    assert summary.status == records.STATUS_STORAGE_EXCEEDED, (summary.error_step, summary.error)
    assert summary.error_step == "capture"
    assert summary.deadline is not None and summary.deadline["expired"] is not None
    assert summary.storage_settlement is not None and summary.storage_settlement["lease_full"] is True


def _settle(tmp_path: Path, quota: FakeQuota | None) -> task_mod.StorageSettlement:
    leased = tmp_path / "leased"
    (leased / "pristine").mkdir(parents=True)
    (leased / "pristine" / "doc").write_text("x")
    (leased / "pristine" / "doc").chmod(0o444)
    (leased / "pristine").chmod(0o555)
    return task_mod._close_task_storage(quota, leased, tmp_path / "evidence")


def _quota(tmp_path: Path, error: BaseException | None) -> tuple[FakeQuota, Recorder]:
    recorder = Recorder()
    quota = FakeQuota(recorder, (tmp_path / "leased",), limit_bytes=1, on_exceeded=None, require_kernel=True)
    quota.exit_error = error
    return quota, recorder


@pytest.mark.parametrize(
    "error",
    [StorageQuotaCleanupError("cleanup"), StorageQuotaBackendUnavailable("backend")],
)
def test_a_failed_release_leaves_the_paths_and_skips_retire(tmp_path: Path, error: BaseException) -> None:
    quota, recorder = _quota(tmp_path, error)

    settlement = _settle(tmp_path, quota)

    assert settlement.status == task_mod.SETTLEMENT_FAILED
    assert "retire" not in recorder.events
    assert settlement.left_paths == (str(tmp_path / "leased"),)


def test_an_exceeded_release_is_recorded_and_the_close_out_goes_on(tmp_path: Path) -> None:
    quota, recorder = _quota(tmp_path, StorageQuotaExceeded("over"))

    settlement = _settle(tmp_path, quota)

    assert settlement.status == task_mod.SETTLEMENT_SETTLED
    assert settlement.storage_exceeded is True
    assert recorder.events == ["quota_exit", "retire"]
    assert not os.path.lexists(tmp_path / "leased")


def test_a_busy_root_is_removed_after_the_retire(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    quota, recorder = _quota(tmp_path, None)
    leased = tmp_path / "leased"
    real_rmdir = os.rmdir
    busy = {"left": 1}

    def rmdir(path: Any, *args: Any, **kwargs: Any) -> None:
        if Path(path) == leased and busy["left"]:
            busy["left"] -= 1
            raise OSError(errno.EBUSY, "busy")
        real_rmdir(path, *args, **kwargs)

    monkeypatch.setattr(os, "rmdir", rmdir)

    settlement = _settle(tmp_path, quota)

    assert settlement.status == task_mod.SETTLEMENT_SETTLED
    assert settlement.leased_root_is_mount_point is True
    assert recorder.leased_present_at_retire is True
    assert not os.path.lexists(leased)


def test_a_failed_clean_up_keeps_the_result_beside_cleanup_failed(env: Env) -> None:
    def quota(paths: Any, **kwargs: Any) -> FakeQuota:
        made = FakeQuota(env.recorder, paths, **kwargs)
        made.exit_error = StorageQuotaCleanupError("cleanup")
        return made

    env.monkeypatch.setattr(task_mod, "DirectoryGrowthQuota", quota)

    summary = env.run_task()

    assert summary.status == records.STATUS_CLEANUP_FAILED
    assert summary.result_status == records.STATUS_SUBMITTED
    assert summary.cleanup_status == task_mod.CLEANUP_FAILED


# ---------- resume and lifecycle ----------


def test_the_lifecycle_row_is_written_and_a_dispatched_task_is_not_rerun(env: Env) -> None:
    common = dict(
        args=env.args,
        run_dir=env.run_dir,
        spec_root=env.spec_root,
        task=DEV,
        arm="dryrun",
        image_digest_pin=None,
        task_budget_usd=5.0,
        deadline_spec=TaskDeadlineSpec(limit_seconds=1000),
        exploration_allowed=False,
        fingerprint="sha256:" + "1" * 64,
        clock=env.clock,
        now=env.now,
        lease=_no_lease,
    )
    seen: list[tuple[str, bool]] = []

    def run_task(**kwargs: Any) -> task_mod.TaskSummary:
        # The running row and the heartbeat exist before the attempt starts.
        (running,) = records.read_lifecycle(env.args.lifecycle_out)
        beat = records.heartbeat_path(env.run_dir, env.key)
        seen.append((running.status, beat.is_file()))
        return task_mod.run_programbench_task(**kwargs)

    first = records.execute_task_with_checkpoint(run_task=run_task, **common)
    assert first.status == records.STATUS_SUBMITTED
    assert seen == [(records.STATUS_RUNNING, True)]
    (row,) = records.read_lifecycle(env.args.lifecycle_out)
    assert row.status == records.STATUS_SUBMITTED

    second = records.execute_task_with_checkpoint(run_task=_raise(AssertionError("rerun")), **common)
    assert second.status == records.STATUS_SUBMITTED
    assert second.decision is not None and second.decision.from_ledger is True


def test_a_cascade_error_is_not_rerun_without_a_reason(env: Env) -> None:
    env.cascade_error = "RuntimeError: boom"
    common = dict(
        args=env.args,
        run_dir=env.run_dir,
        spec_root=env.spec_root,
        task=DEV,
        arm="dryrun",
        image_digest_pin=None,
        task_budget_usd=5.0,
        deadline_spec=TaskDeadlineSpec(limit_seconds=1000),
        exploration_allowed=False,
        fingerprint="sha256:" + "1" * 64,
        clock=env.clock,
        now=env.now,
        lease=_no_lease,
    )
    first = records.execute_task_with_checkpoint(run_task=task_mod.run_programbench_task, **common)
    assert first.status == records.STATUS_CASCADE_ERROR

    second = records.execute_task_with_checkpoint(run_task=_raise(AssertionError("rerun")), **common)
    assert second.status == records.STATUS_CASCADE_ERROR
    assert second.summary is None


# ---------- the run loop ----------


class FakeHandle:
    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir
        self.events: list[dict[str, Any]] = []
        self.summary: dict[str, Any] | None = None

    def write_event(self, payload: dict[str, Any]) -> None:
        self.events.append(payload)

    def write_summary(self, payload: dict[str, Any]) -> None:
        self.summary = payload


class StubSummary:
    def __init__(self, task: ProgramBenchTask, status: str, cost: float) -> None:
        self.status = status
        self.task = task
        self.cost = cost

    def to_payload(self) -> dict[str, Any]:
        return {
            "task_id": self.task.task_id,
            "status": self.status,
            "cost_usd": self.cost,
            "cost_incomplete": False,
            "cleanup_status": task_mod.CLEANUP_OK,
            "attempt_refs": ["sha256:" + "9" * 64],
        }


def _loop_args(env: Env, *, budget_usd: float | None, per_task: float = 5.0) -> argparse.Namespace:
    args = env.args
    args.task_wall_seconds = 1000
    args.budget_usd_per_task = per_task
    args.budget_usd = budget_usd
    return args


def _stub_execute(
    monkeypatch: pytest.MonkeyPatch, outcomes: dict[str, tuple[str, float]], budgets: list[float]
) -> None:
    def execute(**kwargs: Any) -> records.CheckpointOutcome:
        task = kwargs["task"]
        budgets.append(kwargs["task_budget_usd"])
        status, cost = outcomes[task.task_id]
        if status == records.STATUS_LEASE_BUSY:
            return records.CheckpointOutcome(status, None, None, None, None, None, 0.0)
        return records.CheckpointOutcome(status, None, StubSummary(task, status, cost), "a" * 32, None, None, 1.0)

    monkeypatch.setattr(records, "execute_task_with_checkpoint", execute)


def test_a_busy_lease_is_task_lease_busy_and_the_loop_goes_on(env: Env) -> None:
    real = records.execute_task_with_checkpoint

    @contextlib.contextmanager
    def busy(*_args: Any, **_kwargs: Any) -> Iterator[None]:
        raise TaskLeaseBusy("held elsewhere")
        yield  # pragma: no cover

    def execute(**kwargs: Any) -> records.CheckpointOutcome:
        if kwargs["task"] is DEV:
            return real(lease=busy, **kwargs)
        task = kwargs["task"]
        return records.CheckpointOutcome(
            records.STATUS_SUBMITTED, None, StubSummary(task, records.STATUS_SUBMITTED, 0.0), "b" * 32, None, None, 1.0
        )

    env.monkeypatch.setattr(records, "execute_task_with_checkpoint", execute)
    handle = FakeHandle(env.run_dir)

    status, summaries, halt = wf._implement_serial(
        _loop_args(env, budget_usd=None),
        handle,  # type: ignore[arg-type]
        (DEV, SCORED[0]),
        spec_root=env.spec_root,
        pins={},
        safety=None,
        inputs=env.args.programbench_fingerprint_inputs,
    )

    assert [item["status"] for item in summaries] == [records.STATUS_LEASE_BUSY, records.STATUS_SUBMITTED]
    assert halt is None
    assert status == wf.STATUS_RETRYABLE_TASKS_FAILED


def test_the_aggregate_budget_halts_after_an_overshoot(env: Env) -> None:
    budgets: list[float] = []
    _stub_execute(
        env.monkeypatch,
        {task.task_id: (records.STATUS_SUBMITTED, 3.0) for task in (DEV, *SCORED)},
        budgets,
    )

    status, summaries, halt = wf._implement_serial(
        _loop_args(env, budget_usd=4.0),
        FakeHandle(env.run_dir),  # type: ignore[arg-type]
        (DEV, SCORED[0], SCORED[1]),
        spec_root=env.spec_root,
        pins={},
        safety=None,
        inputs=env.args.programbench_fingerprint_inputs,
    )

    assert budgets == [4.0, 1.0]
    assert len(summaries) == 2
    assert halt == status == wf.STATUS_AGGREGATE_EXCEEDED


def test_a_spent_aggregate_budget_starts_no_further_task(env: Env) -> None:
    budgets: list[float] = []
    _stub_execute(
        env.monkeypatch,
        {task.task_id: (records.STATUS_SUBMITTED, 3.0) for task in (DEV, *SCORED)},
        budgets,
    )

    status, summaries, halt = wf._implement_serial(
        _loop_args(env, budget_usd=3.0),
        FakeHandle(env.run_dir),  # type: ignore[arg-type]
        (DEV, SCORED[0]),
        spec_root=env.spec_root,
        pins={},
        safety=None,
        inputs=env.args.programbench_fingerprint_inputs,
    )

    assert budgets == [3.0]
    assert len(summaries) == 1
    assert halt == status == wf.STATUS_AGGREGATE_REACHED


def test_every_task_submitted_is_programbench_complete(env: Env) -> None:
    budgets: list[float] = []
    _stub_execute(
        env.monkeypatch,
        {task.task_id: (records.STATUS_SUBMITTED, 1.0) for task in (DEV, *SCORED)},
        budgets,
    )

    status, summaries, halt = wf._implement_serial(
        _loop_args(env, budget_usd=None),
        FakeHandle(env.run_dir),  # type: ignore[arg-type]
        (DEV, SCORED[0]),
        spec_root=env.spec_root,
        pins={},
        safety=None,
        inputs=env.args.programbench_fingerprint_inputs,
    )

    assert status == wf.STATUS_COMPLETE and halt is None and len(summaries) == 2


# ---------- run status and summary ----------


def _row(status: str, **changes: Any) -> dict[str, Any]:
    return {"status": status, "cleanup_status": task_mod.CLEANUP_OK, "cost_incomplete": False, **changes}


@pytest.mark.parametrize(
    ("rows", "halt", "expected"),
    [
        ([_row("submitted"), _row("submitted")], None, "programbench_complete"),
        ([_row("submitted", cleanup_status="failed"), _row("cascade_error")], None, "cleanup_failed"),
        ([_row("cascade_error"), _row("setup_failed")], None, "tasks_failed"),
        ([_row("setup_failed"), _row("integrity_held")], None, "retryable_tasks_failed"),
        ([_row("storage_quota_unavailable")], None, "retryable_tasks_failed"),
        ([_row("task_lease_busy"), _row("submitted")], None, "retryable_tasks_failed"),
        ([_row("submitted")], "aggregate_budget_reached", "aggregate_budget_reached"),
        ([_row("submitted", cost_incomplete=True)], "cost_incomplete", "cost_incomplete"),
        ([_row("integrity_held"), _row("task_deadline_expired")], None, "task_deadline_expired"),
        ([_row("no_candidate"), _row("storage_quota_exceeded")], None, "storage_quota_exceeded"),
        ([_row("no_candidate"), _row("budget_exhausted")], None, "budget_exhausted"),
        ([_row("no_candidate"), _row("integrity_held")], None, "integrity_held"),
        ([_row("no_candidate"), _row("submitted")], None, "no_candidate"),
    ],
)
def test_the_run_status_follows_the_fixed_order(rows: list[dict[str, Any]], halt: str | None, expected: str) -> None:
    assert wf.derive_run_status(rows, halt) == expected


def test_every_run_status_is_classified() -> None:
    for status in sorted(wf.RUN_STATUSES):
        assert _outcome.classify_terminal_status(status) is not _outcome.TerminalClass.CONTRACT_ERROR, status


def test_every_task_status_that_becomes_a_run_status_is_classified() -> None:
    for status in sorted(records.TASK_STATUSES):
        derived = wf.derive_run_status([_row(status)], None)
        assert derived in wf.RUN_STATUSES
        assert _outcome.classify_terminal_status(derived) is not _outcome.TerminalClass.CONTRACT_ERROR


def test_the_summary_lifts_task_refs_to_the_top(tmp_path: Path) -> None:
    handle = FakeHandle(tmp_path)
    args = argparse.Namespace(mode="implement", arm="dryrun")
    ref = "sha256:" + "9" * 64
    rows = [
        _row("submitted", attempt_refs=[ref], cost_usd=1.5),
        _row("integrity_held", integrity_report_refs=[ref], cost_usd=0.5),
    ]

    wf._emit_summary(handle, args, rows, "integrity_held", halt_reason=None, settings={"breach": False})  # type: ignore[arg-type]

    payload = handle.summary
    assert payload is not None
    assert payload["workflow"] == "programbench"
    assert payload["status"] == "integrity_held"
    assert payload["attempt_refs"] == [ref]
    assert payload["integrity_report_refs"] == [ref]
    assert payload["cost_total_usd"] == pytest.approx(2.0)
    assert payload["settings"] == {"breach": False}
    assert len(payload["tasks"]) == 2


# ---------- the command ----------


def test_a_route_with_trusted_project_instructions_refuses_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    routing = SimpleNamespace(
        default=SimpleNamespace(extra={}),
        roles={"programbench_explorer": SimpleNamespace(extra={"trusted_project_instructions": True})},
    )
    monkeypatch.setattr(records, "load_verified_selection", lambda *_args: SELECTION)
    monkeypatch.setattr(wf, "load_routing", lambda **_kwargs: routing)
    monkeypatch.setattr(wf, "routing_fingerprint", lambda _routing: "sha256:" + "4" * 64)
    monkeypatch.setattr(wf, "routing_feature_fingerprint", lambda _routing: "sha256:" + "4" * 64)
    monkeypatch.setattr(wf, "routing_source_fingerprint", lambda _routing: None)
    monkeypatch.setattr(_outcome, "record_provenance_inputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(records, "source_files_fingerprint", lambda **_kwargs: "sha256:" + "6" * 64)
    monkeypatch.setattr(wf, "docker_available", _raise(AssertionError("no Docker check after a refusal")))
    monkeypatch.setattr(task_mod, "run_programbench_task", _raise(AssertionError("no task after a refusal")))
    spec = tmp_path / "spec"

    rc = wf.main(
        [
            "--implement",
            "--spec", str(spec),
            "--tasks-root", str(tmp_path / "tasks"),
            "--selection", str(tmp_path / "selection.json"),
            "--task-id", DEV.task_id,
            "--arm", "dryrun",
            "--tests-revision", _REVISION,
            "--budget-usd-per-task", "5",
            "--lifecycle-out", str(tmp_path / "lifecycle.jsonl"),
            "--exploration-rounds", "0",
        ]
    )

    assert rc == 2
    (summary_path,) = sorted(spec.glob("runs/*/summary.json"))
    summary = json.loads(summary_path.read_text())
    assert summary["status"] == wf.STATUS_ROUTING_REFUSED
    assert summary["tasks"] == []
    assert "programbench_explorer" in summary["error"]
    assert summary["settings"]["routing_rule"] == wf.ROUTING_RULE
    assert summary["settings"]["breach"] is False
    result = json.loads((summary_path.parent / "result.json").read_text())
    assert result["status"] == wf.STATUS_ROUTING_REFUSED


def test_trusted_instruction_routes_checks_the_default_too() -> None:
    routing = SimpleNamespace(default=SimpleNamespace(extra={"trusted_project_instructions": True}), roles={})
    assert wf.trusted_instruction_routes(routing) == ("default",)  # type: ignore[arg-type]
    clean = SimpleNamespace(default=SimpleNamespace(extra={}), roles={"planner": SimpleNamespace(extra=None)})
    assert wf.trusted_instruction_routes(clean) == ()  # type: ignore[arg-type]


_IMPLEMENT = [
    "--implement",
    "--spec", "spec",
    "--tasks-root", "tasks",
    "--selection", "selection.json",
    "--task-id", DEV.task_id,
    "--tests-revision", _REVISION,
    "--budget-usd-per-task", "5",
    "--lifecycle-out", "lifecycle.jsonl",
]


@pytest.mark.parametrize(
    "extra",
    [
        ["--arm", "C"],
        ["--arm", "B", "--single-call"],
        ["--arm", "B"],
        ["--arm", "C", "--single-call", "--exploration-rounds", "2"],
        ["--arm", "B", "--exploration-rounds", "7", "--exploration-safety", "safety.json"],
    ],
)
def test_implement_arguments_are_refused(extra: list[str]) -> None:
    with pytest.raises(SystemExit):
        wf._parse_args([*_IMPLEMENT, *extra])


def test_single_call_forces_zero_exploration_rounds() -> None:
    args = wf._parse_args([*_IMPLEMENT, "--arm", "C", "--single-call"])
    assert args.exploration_rounds == 0
    explored = wf._parse_args([*_IMPLEMENT, "--arm", "B", "--exploration-safety", "safety.json"])
    assert explored.exploration_rounds == wf.DEFAULT_EXPLORATION_ROUNDS


def test_the_settings_say_the_pricing_is_not_bound() -> None:
    # DeepSWE's pricing identity binds DeepSWE's own role set (its breach
    # roles, not the explorer), so it cannot be reused unchanged; the
    # fingerprint carries no pricing identity and the settings say so.
    args = wf._parse_args([*_IMPLEMENT, "--arm", "C", "--single-call"])
    settings = wf.run_settings(
        args,
        selection=SELECTION,
        safety=None,
        routing_identity="sha256:" + "4" * 64,
        driver_sha256="8" * 64,
    )

    assert settings["pricing_identity"] is None
    assert settings["pricing_identity_unbound"] == wf.PRICING_IDENTITY_UNBOUND
    assert "role" in wf.PRICING_IDENTITY_UNBOUND


@pytest.mark.parametrize(
    "arm_arguments",
    [
        ["--arm", "C", "--single-call"],
        ["--arm", "B", "--exploration-safety", "safety.json"],
    ],
)
def test_run_settings_name_the_cut_reply_rule_the_code_has(
    arm_arguments: list[str],
) -> None:
    """The settings of both arms carry a readable name for the calls that
    ask to go on after a reply cut at the reply limit, and the name is true
    of the code: the tier sets the opt-in at the three call sites the name
    lists and at no other (its two helpers pass the caller's value on), and
    the single call asks for it itself. The pinned list of opt-in users in
    test_workflows_implement_transaction.py guards the other modules."""

    import inspect

    from crucible.workflows import tier as tier_workflow

    args = wf._parse_args([*_IMPLEMENT, *arm_arguments])
    settings = wf.run_settings(
        args,
        selection=SELECTION,
        safety=None,
        routing_identity="sha256:" + "4" * 64,
        driver_sha256="8" * 64,
    )

    assert settings["cut_reply_rule"] == wf.CUT_REPLY_RULE
    assert wf.CUT_REPLY_RULE == (
        "tier:first-call,incomplete-terminal-recovery,build-retry;"
        "single-call:whole-call"
    )
    tier_source = Path(tier_workflow.__file__).read_text(encoding="utf-8")
    assert tier_source.count("output_limit_continuation=True") == 3
    # Every other keyword use is a helper passing its own parameter on.
    assert tier_source.count("output_limit_continuation=") == 5
    assert tier_source.count(
        "output_limit_continuation=output_limit_continuation"
    ) == 2
    for anchor in (
        'phase="initial_implementer"',
        '__incomplete_terminal_retry_1"',
        '__build_retry_{build_attempt}"',
    ):
        assert tier_source.count(anchor) == 1
        start = tier_source.index(anchor)
        call_rest = tier_source[start:tier_source.index("\n", start + 350)]
        assert "output_limit_continuation=True" in call_rest
    assert "output_limit_continuation=True" in inspect.getsource(
        cascade.run_single_call
    )


def test_modes_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit):
        wf._parse_args(["--list", "--ingest", "--spec", "spec"])
    with pytest.raises(SystemExit):
        wf._parse_args(["--spec", "spec"])


def test_the_frozen_option_names_exist() -> None:
    options = set(wf._build_parser()._option_string_actions)
    for name in (
        "--list", "--dry-run", "--implement", "--ingest", "--freeze", "--report",
        "--spec", "--tasks-root", "--selection", "--task-id", "--arm", "--tests-revision",
        "--budget-usd-per-task", "--lifecycle-out", "--single-call", "--budget-usd",
        "--image-digests", "--exploration-rounds", "--exploration-safety",
        "--task-wall-seconds", "--storage-limit-mb", "--cpus", "--memory-mb",
        "--planner-count", "--max-turns", "--backend-config", "--backend-limit-mode",
        "--backend-limit-deadline-seconds", "--rerun-reason", "--skip-disk-check",
        "--line-file", "--settings-file", "--arms", "--usage-file",
    ):
        assert name in options, name


def test_the_module_docstring_first_line_is_frozen() -> None:
    assert (wf.__doc__ or "").splitlines()[0] == (
        "Run ProgramBench tasks: probe the reference, author with the cascade, "
        "replay, and dispatch to the external evaluator."
    )


def _safety(tmp_path: Path, payload: Any) -> Path:
    path = tmp_path / "safety.json"
    path.write_text(json.dumps(payload))
    return path


def test_the_exploration_safety_file_allows_only_a_false_entry(tmp_path: Path) -> None:
    path = _safety(
        tmp_path,
        {
            "schema": wf.EXPLORATION_SAFETY_SCHEMA,
            "tasks": {
                DEV.task_id: {"runs_input_commands": False, "basis": "manual, options section"},
                SCORED[0].task_id: {"runs_input_commands": True, "basis": "an exec option"},
            },
        },
    )

    safety = wf.load_exploration_safety(path)

    assert safety.allows(DEV.task_id) is True
    assert safety.allows(SCORED[0].task_id) is False
    assert safety.allows(SCORED[1].task_id) is False
    assert len(safety.sha256) == 64


@pytest.mark.parametrize(
    "payload",
    [
        {"schema": "other", "tasks": {}},
        {"schema": wf.EXPLORATION_SAFETY_SCHEMA, "tasks": {"t": {"runs_input_commands": 0, "basis": "x"}}},
        {"schema": wf.EXPLORATION_SAFETY_SCHEMA, "tasks": {"t": {"runs_input_commands": False}}},
        {"schema": wf.EXPLORATION_SAFETY_SCHEMA, "tasks": {"t": {"runs_input_commands": False, "basis": " "}}},
        {"schema": wf.EXPLORATION_SAFETY_SCHEMA, "tasks": [], "extra": 1},
    ],
)
def test_a_malformed_exploration_safety_file_is_refused(tmp_path: Path, payload: Any) -> None:
    with pytest.raises(wf.ProgramBenchInputError):
        wf.load_exploration_safety(_safety(tmp_path, payload))


def test_image_digests_hold_full_references(tmp_path: Path) -> None:
    path = tmp_path / "digests.json"
    path.write_text(json.dumps({DEV.task_id: _REFERENCE}))
    assert wf.load_image_digests(path) == {DEV.task_id: _REFERENCE}
    path.write_text(json.dumps({DEV.task_id: "registry.invalid/sample:latest"}))
    with pytest.raises(wf.ProgramBenchInputError):
        wf.load_image_digests(path)


def test_a_pinned_image_must_equal_the_pulled_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(task_mod, "pull_image", lambda _image: _REFERENCE)

    pinned = task_mod._pin_task_image(DEV, _REFERENCE)

    assert pinned.digest == _DIGEST
    with pytest.raises(task_mod.ProgramBenchTaskError):
        task_mod._pin_task_image(DEV, "registry.invalid/sample@sha256:" + "b" * 64)


def test_select_requested_refuses_an_unknown_task() -> None:
    assert wf.select_requested(SELECTION, [SCORED[1].task_id, DEV.task_id]) == (DEV, SCORED[1])
    assert wf.select_requested(SELECTION, ["unknown__task.0000000"]) is None


class _ReconcilingHelper:
    def __init__(self, events: list[str], error: BaseException | None = None) -> None:
        self.events = events
        self.error = error

    def reconcile(self) -> None:
        self.events.append("lease reconcile")
        if self.error is not None:
            raise self.error


def test_the_implement_preflight_collects_a_dead_attempts_lease_after_its_containers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A killed attempt leaves containers, a derived image and a memory-backed
    # lease. An invocation that refuses or skips the task never reserves a
    # lease, so the preflight is the only step that can collect it; the
    # containers go first, because they hold the lease's mount.
    events: list[str] = []
    monkeypatch.setattr(wf, "reconcile_orphans", lambda scope: events.append(f"containers {scope}"))
    monkeypatch.setattr(
        containers, "reconcile_derived_images", lambda scope, *, run_docker: events.append(f"images {scope}")
    )
    helper = _ReconcilingHelper(events)

    wf._collect_dead_attempts("/spec", quota_backend=lambda: helper)

    assert events == ["containers /spec", "images /spec", "lease reconcile"]
    events.clear()
    wf._collect_dead_attempts("/spec", quota_backend=lambda: None)
    assert events == ["containers /spec", "images /spec"]
    failing = _ReconcilingHelper(events, StorageQuotaBackendUnavailable("helper refused"))
    with pytest.raises(StorageQuotaBackendUnavailable):
        wf._collect_dead_attempts("/spec", quota_backend=lambda: failing)


def _implement_through_the_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, events: list[str], helper: _ReconcilingHelper
) -> tuple[int, dict[str, Any]]:
    clean = SimpleNamespace(default=SimpleNamespace(extra={}), roles={})
    monkeypatch.setattr(records, "load_verified_selection", lambda *_args: SELECTION)
    monkeypatch.setattr(wf, "load_routing", lambda **_kwargs: clean)
    monkeypatch.setattr(wf, "routing_fingerprint", lambda _routing: "sha256:" + "4" * 64)
    monkeypatch.setattr(wf, "routing_feature_fingerprint", lambda _routing: "sha256:" + "4" * 64)
    monkeypatch.setattr(wf, "routing_source_fingerprint", lambda _routing: None)
    monkeypatch.setattr(_outcome, "record_provenance_inputs", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(records, "source_files_fingerprint", lambda **_kwargs: "sha256:" + "6" * 64)
    monkeypatch.setattr(wf, "docker_available", lambda: True)
    monkeypatch.setattr(wf, "check_disk_headroom", _raise(AssertionError("the disk check is skipped")))
    monkeypatch.setattr(wf, "reconcile_orphans", lambda _scope: events.append("containers"))
    monkeypatch.setattr(
        containers, "reconcile_derived_images", lambda _scope, *, run_docker: events.append("images")
    )
    # Patched on the class, as a harness would: the preflight must resolve
    # the helper when it runs, not when the module was imported.
    monkeypatch.setattr(wf.KernelQuotaBackend, "from_environment", lambda: helper)

    def tasks(*_args: Any, **_kwargs: Any) -> tuple[str, list[dict[str, Any]], None]:
        events.append("tasks")
        return wf.STATUS_COMPLETE, [], None

    monkeypatch.setattr(wf, "_implement_serial", tasks)
    monkeypatch.setattr(wf, "bind_routing_snapshot", lambda _routing: contextlib.nullcontext())
    spec = tmp_path / "spec"
    rc = wf.main(
        [
            "--implement",
            "--spec", str(spec),
            "--tasks-root", str(tmp_path / "tasks"),
            "--selection", str(tmp_path / "selection.json"),
            "--task-id", DEV.task_id,
            "--arm", "dryrun",
            "--tests-revision", _REVISION,
            "--budget-usd-per-task", "5",
            "--lifecycle-out", str(tmp_path / "lifecycle.jsonl"),
            "--exploration-rounds", "0",
            "--skip-disk-check",
        ]
    )
    (summary_path,) = sorted(spec.glob("runs/*/summary.json"))
    return rc, json.loads(summary_path.read_text())


def test_an_implement_run_collects_dead_attempts_before_any_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    _implement_through_the_preflight(tmp_path, monkeypatch, events, _ReconcilingHelper(events))

    assert events == ["containers", "images", "lease reconcile", "tasks"]


def test_a_failed_lease_reconcile_stops_the_run_before_any_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []
    failing = _ReconcilingHelper(events, StorageQuotaBackendUnavailable("helper refused"))

    rc, summary = _implement_through_the_preflight(tmp_path, monkeypatch, events, failing)

    assert rc != 0
    assert summary["status"] == wf.STATUS_PREFLIGHT_FAILED
    assert "helper refused" in summary["error"]
    assert summary["tasks"] == []
    assert events == ["containers", "images", "lease reconcile"]


def test_the_task_corpus_is_the_per_task_corpus(env: Env) -> None:
    env.run_task()

    corpus = Corpus(records.task_corpus_dir(env.spec_root, "dryrun", env.key))
    latest = corpus.latest_spec()
    assert latest is not None
    assert latest.project_context.project == "programbench"
