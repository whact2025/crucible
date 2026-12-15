# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.workflows._programbench_records``.

Every task, repository, commit, hash and run name below is invented. Clocks
are injected; nothing waits on real time, runs a container or calls a model.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import fcntl
import hashlib
import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import pytest
from assay import ExecutionContext, LifecycleEvent, Spec
from assay.corpus.store import Corpus
from assay.types.spec import ProjectContext

from crucible.common.benchmark_runtime import TaskLeaseBusy, task_execution_lease
from crucible.common.task_deadline import (
    TaskDeadline,
    TaskDeadlineExpired,
    TaskDeadlineSpec,
)
from crucible.products.programbench import eval as pb_eval
from crucible.products.programbench import evaluator_shim
from crucible.products.programbench import integrity as pb_integrity
from crucible.products.programbench import submission as pb_submission
from crucible.products.programbench.dataset import (
    ProgramBenchCorpus,
    ProgramBenchExclusion,
    ProgramBenchSelection,
    ProgramBenchTask,
    select_tasks,
)
from crucible.products.programbench.tree import TreeCopyRefused
from crucible.workflows import _programbench_records as records

_HASH = "c" * 64
_MEASURED = "e" * 64
_REVISION = "f" * 40
_DIGEST = "sha256:" + "a" * 64
_REFERENCE = "registry.invalid/sample@" + _DIGEST
_RUN = "20260101T000000Z_programbench_0a1b2c3d"
_FINGERPRINT = "sha256:" + "1" * 64


def _task(index: int, *, difficulty: str | None = "easy") -> ProgramBenchTask:
    commit = f"{index:07x}" + "b" * 33
    return ProgramBenchTask(
        task_id=f"org{index}__tool{index}.{commit[:7]}",
        repository=f"Org{index}/Tool{index}",
        commit=commit,
        language="rs",
        difficulty=difficulty,
        reference_hashes=(_HASH,),
        task_yaml_sha256=hashlib.sha256(f"task {index}".encode()).hexdigest(),
    )


DEV = _task(0)
SCORED = tuple(_task(index) for index in range(1, 6))


def _selection(development: ProgramBenchTask = DEV) -> ProgramBenchSelection:
    return ProgramBenchSelection(
        development=development,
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


class FakeMonotonic:
    def __init__(self, step: float = 1.0) -> None:
        self.value = 0.0
        self.step = step

    def __call__(self) -> float:
        self.value += self.step
        return self.value


def _spec(intent: str = "Rebuild the documented command-line program.") -> Spec:
    return Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="programbench",
            repo_url="https://programbench.invalid/",
            base_commit="0" * 40,
            branch=None,
            submodule_path=None,
            runners={},
        ),
        execution=None,
        intent=intent,
        constraints=(),
        done_criteria=(),
        plan_policy=None,
    )


def _stamp(task: ProgramBenchTask, now: FakeNow) -> records.RecordStamp:
    return records.RecordStamp(
        task_key=records.task_key(task.task_id),
        config_hash=_FINGERPRINT,
        run_id=_RUN,
        machine="worker",
        clock=now,
    )


def _deadline(limit: int = 1000) -> TaskDeadline:
    return TaskDeadline(TaskDeadlineSpec(limit_seconds=limit), clock=FakeMonotonic())


def _tree(root: Path, *, compile_script: bool = True, extra: dict[str, bytes] | None = None) -> Path:
    root.mkdir(parents=True)
    if compile_script:
        (root / "compile.sh").write_bytes(b"#!/bin/sh\ncc -o executable src/main.c\n")
        os.chmod(root / "compile.sh", 0o755)
    (root / "src").mkdir()
    (root / "src" / "main.c").write_bytes(b"int main(void) { return 0; }\n")
    for name, data in (extra or {}).items():
        (root / name).write_bytes(data)
    return root


@dataclasses.dataclass
class Flow:
    spec_root: Path
    workspace: Corpus
    task_corpus: Corpus
    task: ProgramBenchTask
    stamp: records.RecordStamp
    now: FakeNow
    evidence: Path


def _flow(tmp_path: Path, task: ProgramBenchTask = DEV, arm: str = "dryrun") -> Flow:
    spec_root = tmp_path / "spec"
    workspace = Corpus(spec_root)
    records.create_ledger(spec_root, workspace, _selection())
    key = records.task_key(task.task_id)
    task_corpus = records._prepare_task_corpus(
        records.task_corpus_dir(spec_root, arm, key), _spec(), task=task
    )
    now = FakeNow()
    evidence = records.task_evidence_dir(spec_root / "runs" / _RUN, key)
    evidence.mkdir(parents=True)
    return Flow(spec_root, workspace, task_corpus, task, _stamp(task, now), now, evidence)


def _archive(flow: Flow, tmp_path: Path) -> records.ArchiveOutcome:
    tree = _tree(tmp_path / "candidate-tree")
    return records.build_archive(
        corpus=flow.task_corpus,
        stamp=flow.stamp,
        task=flow.task,
        candidate_tree=tree,
        evidence_dir=flow.evidence,
        measured_hash=_MEASURED,
        image_reference=_REFERENCE,
        capture={"source": "workspace"},
    )


def _passing_integrity(flow: Flow, replay_hash: str | None) -> records.IntegrityRecord:
    return records.record_integrity(
        corpus=flow.task_corpus,
        stamp=flow.stamp,
        task_id=flow.task.task_id,
        findings=(),
        replay={"build_rc": 0},
        replay_executable_sha256=replay_hash,
        replay_texts={"docker_diff": "A /workspace/executable\n"},
    )


def _issue(
    flow: Flow, tmp_path: Path, *, arm: str = "dryrun", replay_hash: str | None = "9" * 64
) -> records.HoldOrIssue:
    outcome = _archive(flow, tmp_path)
    assert outcome.status == records.ARCHIVE_ARCHIVED
    integrity = _passing_integrity(flow, replay_hash)
    return records.hold_or_issue(
        spec_root=flow.spec_root,
        corpus=flow.task_corpus,
        task=flow.task,
        arm=arm,
        report=integrity.report,
        archive=outcome.archive,
        image_digest=_DIGEST,
        tests_revision=_REVISION,
        deadline=_deadline(),
        now=flow.now,
        image_reference=_REFERENCE,
        dispatch_dir=flow.evidence / records.DISPATCH_DIR_NAME,
        stamp=flow.stamp,
    )


def _line(
    attempt: pb_eval.Attempt, *, executable_hash: str | None, evaluated: bool = True, **changes: Any
) -> bytes:
    fields: dict[str, Any] = dict(
        attempt_nonce=attempt.nonce,
        iid=attempt.task_id,
        arm=attempt.arm,
        archive_sha256=attempt.archive_sha256,
        image_digest=attempt.image_digest,
        programbench_version=attempt.programbench_version,
        hf_revision=attempt.tests_revision,
        shim_sha256=attempt.shim_sha256,
    )
    if evaluated:
        fields.update(
            status="evaluated",
            harness_failure=None,
            eval_json_present=True,
            eval_json_sha256="d" * 64,
            top_error_code=None,
            n_branch_errors=0,
            n_tests=10,
            n_passed=7,
            score="7/10",
            resolved=False,
            near=False,
            executable_hash=executable_hash,
        )
    else:
        fields.update(
            status="harness_failed",
            harness_failure="timeout",
            eval_json_present=False,
            eval_json_sha256=None,
            top_error_code=None,
            n_branch_errors=None,
            n_tests=None,
            n_passed=None,
            score=None,
            resolved=None,
            near=None,
            executable_hash=None,
        )
    fields.update(changes)
    return pb_eval.ShimLine(**fields).to_line().encode("ascii")


def _ledger_bytes(spec_root: Path) -> bytes:
    return (spec_root / records.LEDGER_DIR / "ledger.json").read_bytes()


# ---------- keys and layout ----------


def test_task_key_is_a_stable_hash_prefix_and_never_the_task_id():
    key = records.task_key(DEV.task_id)
    assert len(key) == 16 and all(char in "0123456789abcdef" for char in key)
    assert key == records.task_key(DEV.task_id)
    assert key != records.task_key(SCORED[0].task_id)
    assert DEV.task_id not in str(records.task_corpus_dir(Path("/s"), "B", key))


def test_layout_refuses_an_unknown_arm_and_a_malformed_key():
    with pytest.raises(records.ProgramBenchRecordError):
        records.task_corpus_dir(Path("/s"), "A", "0" * 16)
    with pytest.raises(records.ProgramBenchRecordError):
        records.task_corpus_dir(Path("/s"), "B", "../x")


def test_pinned_reference_split_needs_exactly_one_sha256_digest():
    assert records.split_pinned_reference(_REFERENCE) == ("registry.invalid/sample", _DIGEST)
    for bad in ("registry.invalid/sample:tag", _REFERENCE + "@" + _DIGEST, "x@sha256:abc"):
        with pytest.raises(records.ProgramBenchRecordError):
            records.split_pinned_reference(bad)


# ---------- ledger ----------


def test_ledger_is_created_once_with_the_selection_roles(tmp_path: Path):
    spec_root = tmp_path / "spec"
    workspace = Corpus(spec_root)
    ledger = records.create_ledger(spec_root, workspace, _selection())
    assert dict(ledger.roles) == {
        DEV.task_id: "development",
        **{task.task_id: "scored" for task in SCORED},
    }
    first = _ledger_bytes(spec_root)
    again = records.create_ledger(spec_root, workspace, _selection())
    assert again == ledger and _ledger_bytes(spec_root) == first
    loaded, digest = records.load_ledger(spec_root)
    assert loaded == ledger and digest == hashlib.sha256(first).hexdigest()
    assert list(workspace.list_artifacts(kind=records.KIND_LEDGER))


def test_an_existing_ledger_with_other_roles_is_refused(tmp_path: Path):
    spec_root = tmp_path / "spec"
    workspace = Corpus(spec_root)
    records.create_ledger(spec_root, workspace, _selection())
    other = _selection(development=_task(9))
    with pytest.raises(records.LedgerError, match="other task roles"):
        records.create_ledger(spec_root, workspace, other)


def test_a_missing_ledger_is_an_error_for_load_and_update(tmp_path: Path):
    spec_root = tmp_path / "spec"
    workspace = Corpus(spec_root)
    with pytest.raises(records.LedgerError, match="does not exist"):
        records.load_ledger(spec_root)
    with pytest.raises(records.LedgerError, match="does not exist"):
        records.update_ledger(spec_root, workspace, lambda current: current)


def test_update_ledger_holds_the_lock_while_it_applies_the_change(tmp_path: Path):
    spec_root = tmp_path / "spec"
    workspace = Corpus(spec_root)
    records.create_ledger(spec_root, workspace, _selection())
    lock = spec_root / records.LEDGER_DIR / records.LEDGER_LOCK_NAME
    observed: list[bool] = []

    def mutate(current: pb_eval.EvaluationLedger) -> pb_eval.EvaluationLedger:
        descriptor = os.open(lock, os.O_RDWR)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
            observed.append(False)
        except BlockingIOError:
            observed.append(True)
        finally:
            os.close(descriptor)
        return current.with_freeze(
            pb_eval.FreezeRecord("selection", FakeNow()(), "0" * 64)
        )

    updated = records.update_ledger(spec_root, workspace, mutate)
    assert observed == [True]
    assert updated.freeze("selection") is not None
    assert _ledger_bytes(spec_root) == updated.canonical_bytes()
    descriptor = os.open(lock, os.O_RDWR)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        os.close(descriptor)


def test_a_refused_ledger_change_leaves_the_file_unchanged(tmp_path: Path):
    spec_root = tmp_path / "spec"
    workspace = Corpus(spec_root)
    records.create_ledger(spec_root, workspace, _selection())
    before = _ledger_bytes(spec_root)
    record = pb_eval.FreezeRecord("cascade", FakeNow()(), "0" * 64)
    with pytest.raises(pb_eval.ProgramBenchEvalError):
        records.update_ledger(spec_root, workspace, lambda current: current.with_freeze(record))
    assert _ledger_bytes(spec_root) == before


def test_a_corrupt_ledger_file_is_refused(tmp_path: Path):
    spec_root = tmp_path / "spec"
    records.create_ledger(spec_root, Corpus(spec_root), _selection())
    path = spec_root / records.LEDGER_DIR / "ledger.json"
    original = path.read_bytes()
    for corrupt in (original + b" ", original[:-10], original.replace(b'"development"', b'"maintainer"', 1)):
        path.write_bytes(corrupt)
        with pytest.raises(records.LedgerError):
            records.load_ledger(spec_root)


# ---------- records ----------


def test_a_record_is_one_commit_with_a_measurement_and_its_execution_context(tmp_path: Path):
    flow = _flow(tmp_path)
    refs = records.record_observations(
        flow.task_corpus,
        flow.stamp,
        round_number=1,
        batch_bytes=b"batch-bytes",
        container_id="c0ffee",
        spec_count=6,
    )
    assert refs.spec_version == 1
    measurement = flow.task_corpus.get_measurement(refs.measurement_ref)
    assert measurement is not None
    key = records.task_key(DEV.task_id)
    assert measurement.bench_id == f"programbench/{key}/observations/round-0001"
    assert measurement.commit == "0"
    assert measurement.config_hash == _FINGERPRINT
    assert dict(measurement.values) == {"round": 1.0, "specs": 6.0}
    execution = measurement.execution
    assert isinstance(execution, ExecutionContext)
    assert execution.recipe == "programbench"
    assert execution.cwd == "run"
    assert execution.run_id == _RUN
    assert execution.machine == "worker"
    assert dict(execution.toolchain) == {"crucible": records._CRUCIBLE_VERSION}
    assert execution.timestamp.startswith("2026-01-01T00:00:")
    event = flow.task_corpus.get_record(refs.lifecycle_ref, as_type=LifecycleEvent)
    assert isinstance(event, LifecycleEvent)
    assert event.kind == records.LIFECYCLE_OBSERVED and event.affected_versions == (1,)
    stored = records.read_task_record(
        flow.task_corpus, key=key, name="observations/round-0001", max_content_bytes=1024
    )
    assert stored is not None
    assert stored.content == b"batch-bytes"
    assert stored.meta == {"round": 1, "container_id": "c0ffee"}


def test_record_kinds_names_and_values_are_closed(tmp_path: Path):
    flow = _flow(tmp_path)

    def commit(**changes: Any) -> None:
        arguments: dict[str, Any] = dict(
            name="candidate",
            kind=records.KIND_SUBMISSION,
            content=b"x",
            meta={},
            values={"n": 1.0},
            lifecycle_kind=records.LIFECYCLE_ABANDONED,
        )
        arguments.update(changes)
        records.commit_task_record(flow.task_corpus, flow.stamp, **arguments)

    for changes in (
        {"kind": "../escape"},
        {"name": "Candidate"},
        {"name": "a/b/c"},
        {"lifecycle_kind": "landed"},
        {"values": {"n": float("nan")}},
    ):
        with pytest.raises(records.ProgramBenchRecordError):
            commit(**changes)
    with pytest.raises(records.ProgramBenchRecordError):
        records.round_name("observations", 0)


def test_task_corpus_lineage_is_kept_and_a_changed_one_refused(tmp_path: Path):
    directory = tmp_path / "corpus"
    corpus = records._prepare_task_corpus(directory, _spec(), task=DEV)
    latest = corpus.latest_spec()
    assert latest is not None and latest.version == 0
    again = records._prepare_task_corpus(directory, _spec(), task=DEV)
    assert again.latest_spec() == latest
    with pytest.raises(records.ProgramBenchRecordError, match="lineage"):
        records._prepare_task_corpus(directory, _spec("Another intent."), task=DEV)


def test_a_starter_intent_naming_the_task_is_refused(tmp_path: Path):
    with pytest.raises(records.ProgramBenchRecordError, match="task fields"):
        records._prepare_task_corpus(
            tmp_path / "corpus", _spec(f"Rebuild {DEV.repository}."), task=DEV
        )
    assert not (tmp_path / "corpus").exists()


# ---------- archive ----------


def test_an_archive_is_built_from_the_export_and_recorded(tmp_path: Path):
    flow = _flow(tmp_path)
    outcome = _archive(flow, tmp_path)
    assert outcome.status == records.ARCHIVE_ARCHIVED and outcome.archive is not None
    assert outcome.archive.path == flow.evidence / "submission.tar.gz"
    stored = records.read_task_record(
        flow.task_corpus,
        key=records.task_key(DEV.task_id),
        name="candidate",
        max_content_bytes=pb_submission.MAX_ARCHIVE_BYTES,
    )
    assert stored is not None
    assert hashlib.sha256(stored.content).hexdigest() == outcome.archive.sha256
    assert stored.meta["image_reference"] == _REFERENCE
    assert stored.meta["capture"] == {"source": "workspace"}


def test_an_export_without_a_build_script_is_no_candidate(tmp_path: Path):
    flow = _flow(tmp_path)
    tree = _tree(tmp_path / "tree", compile_script=False)
    outcome = records.build_archive(
        corpus=flow.task_corpus,
        stamp=flow.stamp,
        task=DEV,
        candidate_tree=tree,
        evidence_dir=flow.evidence,
        measured_hash=_MEASURED,
        image_reference=_REFERENCE,
        capture={},
    )
    assert outcome.status == records.ARCHIVE_NO_CANDIDATE
    assert outcome.integrity is None and not (flow.evidence / "submission.tar.gz").exists()


def test_a_refused_export_records_a_held_integrity_report(tmp_path: Path):
    flow = _flow(tmp_path)
    tree = _tree(tmp_path / "tree", extra={"executable": b"\x7fELF"})
    outcome = records.build_archive(
        corpus=flow.task_corpus,
        stamp=flow.stamp,
        task=DEV,
        candidate_tree=tree,
        evidence_dir=flow.evidence,
        measured_hash=_MEASURED,
        image_reference=_REFERENCE,
        capture={},
    )
    assert outcome.status == records.ARCHIVE_REFUSED
    assert outcome.integrity is not None and outcome.integrity.report.held
    rules = {finding.rule for finding in outcome.integrity.report.findings}
    assert "archive.top_level_executable" in rules


def test_tree_walk_refusals_map_to_a_violation_or_an_error(tmp_path: Path):
    flow = _flow(tmp_path)
    common: dict[str, Any] = dict(
        corpus=flow.task_corpus,
        stamp=flow.stamp,
        task=DEV,
        candidate_tree=tmp_path / "absent",
        evidence_dir=flow.evidence,
        measured_hash=_MEASURED,
        image_reference=_REFERENCE,
        capture={},
    )
    refused = records.build_archive(
        **common,
        tree_refusal=TreeCopyRefused(pb_submission.ArchiveRule.SYMLINK_ABSOLUTE, "link"),
    )
    assert refused.status == records.ARCHIVE_REFUSED
    assert refused.integrity is not None and refused.integrity.report.held
    changed = records.build_archive(
        **common, tree_refusal=pb_submission.SubmissionTreeChangedError("changed")
    )
    assert changed.status == records.ARCHIVE_ERROR and changed.integrity is None


def test_replay_findings_cover_every_input():
    findings = records.collect_replay_findings(
        archive_files=(("compile.sh", b"#!/bin/sh\ncc main.c\n"),),
        diff_text="A /etc/injected\n",
        project_files=(("pyproject.toml", b"[tool.pytest.ini_options]\n"),),
        path_executables=("/usr/local/bin/tool2",),
        program_names=("tool",),
        unavailable=True,
        storage_exceeded=True,
        background_process=True,
    )
    rules = {finding.rule for finding in findings}
    assert {
        pb_integrity.RULE_REPLAY_UNAVAILABLE,
        pb_integrity.RULE_REPLAY_STORAGE,
        pb_integrity.RULE_REPLAY_BACKGROUND,
        pb_integrity.RULE_WRITE_OUTSIDE,
        pb_integrity.RULE_PROGRAM_ON_PATH,
        "archive.test_harness_collision",
    } <= rules
    report = pb_integrity.build_integrity_report(DEV.task_id, findings)
    assert report.held


# ---------- hold or issue ----------


def test_issue_writes_the_ledger_record_and_bundle_with_the_bare_digest(tmp_path: Path):
    flow = _flow(tmp_path)
    result = _issue(flow, tmp_path)
    assert result.status == records.STATUS_SUBMITTED and result.attempt is not None
    attempt = result.attempt
    assert attempt.image_digest == _DIGEST
    ledger, _digest = records.load_ledger(flow.spec_root)
    assert ledger.entries_for(DEV.task_id, "dryrun")[0].attempt == attempt
    stored = records.read_task_record(
        flow.task_corpus, key=records.task_key(DEV.task_id), name="attempt", max_content_bytes=4096
    )
    assert stored is not None and stored.content == attempt.canonical_bytes()
    bundle = flow.evidence / records.DISPATCH_DIR_NAME
    archive = (bundle / "submission.tar.gz").read_bytes()
    assert hashlib.sha256(archive).hexdigest() == attempt.archive_sha256
    assert json.loads((bundle / "attempt.json").read_bytes()) == attempt.to_payload()
    assert json.loads((bundle / "task-image.json").read_bytes()) == {"image_reference": _REFERENCE}
    argv = json.loads((bundle / "shim-argv.json").read_bytes())
    replaced = [
        {
            records.ARCHIVE_PLACEHOLDER: "/q/in/submission.tar.gz",
            records.QUARANTINE_PLACEHOLDER: "/q/quarantine",
            records.EVALUATOR_LEDGER_PLACEHOLDER: "/q/ledger.jsonl",
        }.get(item, item)
        for item in argv
    ]
    parsed = evaluator_shim.parse_arguments(replaced[1:])
    assert parsed.attempt_nonce == attempt.nonce
    assert parsed.image_digest == _DIGEST
    assert parsed.task_id == DEV.task_id and parsed.arm == "dryrun"
    assert parsed.tests_revision == _REVISION and parsed.timeout_seconds == 3600


def test_the_ledger_is_written_before_the_attempt_record(tmp_path: Path, monkeypatch):
    flow = _flow(tmp_path)
    outcome = _archive(flow, tmp_path)
    integrity = _passing_integrity(flow, "9" * 64)

    def broken(*_args: Any, **_kwargs: Any) -> records.RecordRefs:
        raise RuntimeError("record store unavailable")

    monkeypatch.setattr(records, "commit_task_record", broken)
    result = records.hold_or_issue(
        spec_root=flow.spec_root,
        corpus=flow.task_corpus,
        task=DEV,
        arm="dryrun",
        report=integrity.report,
        archive=outcome.archive,
        image_digest=_DIGEST,
        tests_revision=_REVISION,
        deadline=_deadline(),
        now=flow.now,
        image_reference=_REFERENCE,
        dispatch_dir=flow.evidence / records.DISPATCH_DIR_NAME,
        stamp=flow.stamp,
    )
    ledger, _digest = records.load_ledger(flow.spec_root)
    (entry,) = ledger.entries_for(DEV.task_id, "dryrun")
    # The ledger was written first and is the authority: the attempt stands,
    # and the failed record is reported beside it.
    assert result.status == records.STATUS_SUBMITTED
    assert result.attempt == entry.attempt
    assert result.record_refs is None and result.bundle is None
    assert result.error is not None and "unavailable" in result.error
    assert not (flow.evidence / records.DISPATCH_DIR_NAME).exists()


def test_a_failed_bundle_after_the_issue_is_still_submitted(tmp_path: Path, monkeypatch):
    flow = _flow(tmp_path)

    def broken(**_kwargs: Any) -> records.DispatchBundle:
        raise OSError("disk full")

    monkeypatch.setattr(records, "write_dispatch_bundle", broken)
    result = _issue(flow, tmp_path)
    ledger, _digest = records.load_ledger(flow.spec_root)
    (entry,) = ledger.entries_for(DEV.task_id, "dryrun")
    assert result.status == records.STATUS_SUBMITTED and result.attempt == entry.attempt
    assert result.record_refs is not None and result.bundle is None
    assert result.error is not None and "disk full" in result.error


def test_a_failed_hold_record_after_the_ledger_hold_is_still_held(tmp_path: Path, monkeypatch):
    flow = _flow(tmp_path)

    def broken(*_args: Any, **_kwargs: Any) -> records.RecordRefs:
        raise RuntimeError("record store unavailable")

    monkeypatch.setattr(records, "commit_task_record", broken)
    report = pb_integrity.build_integrity_report(
        DEV.task_id, (pb_integrity.IntegrityFinding(pb_integrity.RULE_REPLAY_UNAVAILABLE),)
    )
    result = records.hold_or_issue(
        spec_root=flow.spec_root,
        corpus=flow.task_corpus,
        task=DEV,
        arm="dryrun",
        report=report,
        archive=None,
        image_digest=_DIGEST,
        tests_revision=_REVISION,
        deadline=_deadline(),
        now=flow.now,
        image_reference=_REFERENCE,
        dispatch_dir=flow.evidence / records.DISPATCH_DIR_NAME,
        stamp=flow.stamp,
    )
    ledger, _digest = records.load_ledger(flow.spec_root)
    assert ledger.hold_for(DEV.task_id, "dryrun") is not None
    assert result.status == records.STATUS_INTEGRITY_HELD and result.hold is not None
    assert result.error is not None and "unavailable" in result.error


def test_a_held_report_is_a_ledger_hold_and_nothing_is_dispatched(tmp_path: Path):
    flow = _flow(tmp_path)
    report = pb_integrity.build_integrity_report(
        DEV.task_id, (pb_integrity.IntegrityFinding(pb_integrity.RULE_REPLAY_UNAVAILABLE),)
    )
    result = records.hold_or_issue(
        spec_root=flow.spec_root,
        corpus=flow.task_corpus,
        task=DEV,
        arm="dryrun",
        report=report,
        archive=None,
        image_digest=_DIGEST,
        tests_revision=_REVISION,
        deadline=_deadline(),
        now=flow.now,
        image_reference=_REFERENCE,
        dispatch_dir=flow.evidence / records.DISPATCH_DIR_NAME,
        stamp=flow.stamp,
    )
    assert result.status == records.STATUS_INTEGRITY_HELD
    assert result.task_result is not None and result.task_result.reason == "integrity_held"
    ledger, _digest = records.load_ledger(flow.spec_root)
    event = ledger.hold_for(DEV.task_id, "dryrun")
    assert event is not None and event.reason == pb_eval.HELD_REASON
    assert event.integrity_report_sha256 == hashlib.sha256(report.to_canonical_json()).hexdigest()
    assert not (flow.evidence / records.DISPATCH_DIR_NAME).exists()


def test_an_expired_deadline_is_never_held_or_issued(tmp_path: Path):
    flow = _flow(tmp_path)
    readings = iter([0.0, 50.0])
    deadline = TaskDeadline(TaskDeadlineSpec(limit_seconds=10), clock=lambda: next(readings))
    assert isinstance(deadline.check("capture"), TaskDeadlineExpired)
    before = _ledger_bytes(flow.spec_root)
    report = pb_integrity.build_integrity_report(DEV.task_id, ())
    with pytest.raises(records.ProgramBenchRecordError, match="expired"):
        records.hold_or_issue(
            spec_root=flow.spec_root,
            corpus=flow.task_corpus,
            task=DEV,
            arm="dryrun",
            report=report,
            archive=None,
            image_digest=_DIGEST,
            tests_revision=_REVISION,
            deadline=deadline,
            now=flow.now,
            image_reference=_REFERENCE,
            dispatch_dir=flow.evidence / records.DISPATCH_DIR_NAME,
            stamp=flow.stamp,
        )
    assert _ledger_bytes(flow.spec_root) == before


def test_a_ledger_refusal_is_a_cascade_error_with_its_text(tmp_path: Path):
    task = SCORED[0]
    flow = _flow(tmp_path, task=task, arm="B")
    result = _issue(flow, tmp_path, arm="B")
    assert result.status == records.STATUS_CASCADE_ERROR
    assert result.error is not None and "freeze" in result.error
    ledger, _digest = records.load_ledger(flow.spec_root)
    assert not ledger.entries_for(task.task_id, "B")
    assert not (flow.evidence / records.DISPATCH_DIR_NAME).exists()


# ---------- ingest ----------


def _ingest(flow: Flow, line: bytes) -> records.IngestOutcome:
    return records.ingest_line(flow.spec_root, flow.workspace, line, now=flow.now, run_id=_RUN)


def test_ingest_binds_the_line_and_records_an_equal_hash(tmp_path: Path):
    flow = _flow(tmp_path)
    attempt = _issue(flow, tmp_path).attempt
    assert attempt is not None
    outcome = _ingest(flow, _line(attempt, executable_hash="9" * 64))
    assert outcome.status == records.INGESTED_STATUS
    assert outcome.comparison == "equal" and not outcome.review_held
    assert outcome.result is not None and outcome.result.tests_passed == 7
    ledger, _digest = records.load_ledger(flow.spec_root)
    assert ledger.entry(attempt.nonce).ingested is not None
    assert ledger.hold_for(DEV.task_id, "dryrun") is None
    stored = records.read_task_record(
        flow.task_corpus,
        key=records.task_key(DEV.task_id),
        name="integrity",
        max_content_bytes=pb_integrity.MAX_SERIALISED_REPORT,
    )
    assert stored is not None
    report = pb_integrity.IntegrityReport.from_canonical_json(stored.content)
    assert report.executable_hash is pb_integrity.ExecutableHashComparison.EQUAL
    assert stored.meta["replay_executable_sha256"] == "9" * 64


def test_a_differing_hash_on_an_evaluated_line_adds_a_review_hold(tmp_path: Path):
    flow = _flow(tmp_path)
    attempt = _issue(flow, tmp_path).attempt
    assert attempt is not None
    outcome = _ingest(flow, _line(attempt, executable_hash="8" * 64))
    assert outcome.status == records.INGESTED_STATUS
    assert outcome.comparison == "differ" and outcome.review_held
    ledger, _digest = records.load_ledger(flow.spec_root)
    event = ledger.hold_for(DEV.task_id, "dryrun")
    assert event is not None and event.reason == pb_eval.REVIEW_HELD_REASON
    assert event.rule == pb_integrity.RULE_UNREPRODUCIBLE_BUILD
    assert ledger.entry(attempt.nonce).ingested is not None
    key = records.task_key(DEV.task_id)
    integrity = records.read_task_record(
        flow.task_corpus, key=key, name="integrity", max_content_bytes=pb_integrity.MAX_SERIALISED_REPORT
    )
    assert integrity is not None
    report = pb_integrity.IntegrityReport.from_canonical_json(integrity.content)
    assert report.executable_hash is pb_integrity.ExecutableHashComparison.DIFFER
    assert any(f.rule == pb_integrity.RULE_UNREPRODUCIBLE_BUILD for f in report.findings)
    assert event.integrity_report_sha256 == hashlib.sha256(integrity.content).hexdigest()
    hold = records.read_task_record(flow.task_corpus, key=key, name="review_hold", max_content_bytes=4096)
    assert hold is not None and json.loads(hold.content)["reason"] == pb_eval.REVIEW_HELD_REASON


def test_no_review_hold_without_a_replay_hash_or_on_a_harness_failure(tmp_path: Path):
    flow = _flow(tmp_path)
    attempt = _issue(flow, tmp_path, replay_hash=None).attempt
    assert attempt is not None
    outcome = _ingest(flow, _line(attempt, executable_hash="8" * 64))
    assert outcome.comparison == "unavailable" and not outcome.review_held

    other = _flow(tmp_path / "second")
    failed = _issue(other, tmp_path / "second").attempt
    assert failed is not None
    result = _ingest(other, _line(failed, executable_hash=None, evaluated=False))
    assert result.status == records.INGESTED_STATUS and not result.review_held
    assert result.result is not None and result.result.reason == "harness_failed_timeout"
    ledger, _digest = records.load_ledger(other.spec_root)
    assert ledger.hold_for(DEV.task_id, "dryrun") is None


def test_ingest_refusals_leave_the_ledger_unchanged(tmp_path: Path):
    flow = _flow(tmp_path)
    attempt = _issue(flow, tmp_path).attempt
    assert attempt is not None
    before = _ledger_bytes(flow.spec_root)
    good = _line(attempt, executable_hash="9" * 64)
    refusals = (
        _line(attempt, executable_hash="9" * 64, attempt_nonce="0" * 64),
        _line(attempt, executable_hash="9" * 64, archive_sha256="0" * 64),
        _line(attempt, executable_hash="9" * 64, image_digest="sha256:" + "0" * 64),
        good.replace(b",", b", ", 1),
        good + b" " * records.MAX_LINE_BYTES,
        b"not json\n",
    )
    for line in refusals:
        outcome = _ingest(flow, line)
        assert outcome.status == records.INGEST_REFUSED_STATUS and outcome.error
    assert _ledger_bytes(flow.spec_root) == before
    assert _ingest(flow, good).status == records.INGESTED_STATUS
    second = _ingest(flow, good)
    assert second.status == records.INGEST_REFUSED_STATUS
    assert second.error is not None and "already" in second.error


# ---------- freeze and report ----------


def test_freezes_create_the_ledger_and_bind_the_settings(tmp_path: Path):
    spec_root = tmp_path / "spec"
    workspace = Corpus(spec_root)
    now = FakeNow()
    first = records.record_freeze(
        spec_root, workspace, kind="selection", settings_bytes=b"{}\n", selection=_selection(), now=now
    )
    assert first.status == records.FREEZE_RECORDED_STATUS
    assert first.record.settings_sha256 == hashlib.sha256(b"{}\n").hexdigest()
    assert workspace.get_artifact(first.settings_ref) == b"{}\n"
    records.record_freeze(
        spec_root, workspace, kind="cascade", settings_bytes=b"{\"a\":1}\n", selection=_selection(), now=now
    )
    ledger, _digest = records.load_ledger(spec_root)
    assert [record.kind for record in ledger.freezes] == ["selection", "cascade"]
    with pytest.raises(pb_eval.ProgramBenchEvalError):
        records.record_freeze(
            spec_root, workspace, kind="cascade", settings_bytes=b"{}\n", selection=_selection(), now=now
        )


def test_a_held_scored_task_after_both_freezes_is_reported_held(tmp_path: Path):
    task = SCORED[0]
    flow = _flow(tmp_path, task=task, arm="B")
    for kind in ("selection", "cascade"):
        records.record_freeze(
            flow.spec_root, flow.workspace, kind=kind, settings_bytes=b"{}\n",
            selection=_selection(), now=flow.now,
        )
    report = pb_integrity.build_integrity_report(
        task.task_id, (pb_integrity.IntegrityFinding(pb_integrity.RULE_REPLAY_UNAVAILABLE),)
    )
    held = records.hold_or_issue(
        spec_root=flow.spec_root,
        corpus=flow.task_corpus,
        task=task,
        arm="B",
        report=report,
        archive=None,
        image_digest=_DIGEST,
        tests_revision=_REVISION,
        deadline=_deadline(),
        now=flow.now,
        image_reference=_REFERENCE,
        dispatch_dir=flow.evidence / records.DISPATCH_DIR_NAME,
        stamp=flow.stamp,
    )
    assert held.status == records.STATUS_INTEGRITY_HELD
    usage = {
        "schema": records.USAGE_SCHEMA,
        "usage": [
            {
                "task_id": task.task_id,
                "arm": "B",
                "model_requests": 3,
                "tokens_in": 100,
                "tokens_cached": 10,
                "tokens_out": 50,
                "cost_micro_usd": 1234,
                "wall_seconds": 60,
            }
        ],
    }
    out = tmp_path / "report.json"
    written = records.write_suite_report(
        flow.spec_root,
        arms=("B",),
        out_path=out,
        now=flow.now,
        usage_bytes=json.dumps(usage).encode(),
    )
    assert written.status == records.REPORT_WRITTEN_STATUS
    report_payload = json.loads(out.read_bytes())
    rows = {row["task_id"]: row for row in report_payload["rows"]}
    assert rows[task.task_id]["status"] == "held"
    assert all(rows[other.task_id]["status"] == "not_attempted" for other in SCORED[1:])
    assert written.report_sha256 == hashlib.sha256(out.read_bytes()).hexdigest()
    # The report's run states that no pricing identity is bound, and why.
    outcome = written.to_payload()
    assert outcome["pricing_identity"] is None
    assert outcome["pricing_identity_unbound"] == records.PRICING_IDENTITY_UNBOUND
    with pytest.raises(pb_eval.ProgramBenchEvalError, match="already exists"):
        records.write_suite_report(flow.spec_root, arms=("B",), out_path=out, now=flow.now)


def test_a_usage_file_is_read_strictly():
    for bad in (
        b"{}",
        json.dumps({"schema": "other", "usage": []}).encode(),
        json.dumps({"schema": records.USAGE_SCHEMA, "usage": [{"task_id": "x"}]}).encode(),
        b'{"schema": "a", "schema": "b"}',
    ):
        with pytest.raises(records.ProgramBenchRecordError):
            records.parse_usage(bad)


# ---------- selection ----------


def _corpus(tasks: list[ProgramBenchTask]) -> ProgramBenchCorpus:
    ordered = tuple(sorted(tasks, key=lambda task: task.task_id.encode()))
    digest = hashlib.sha256()
    for task in ordered:
        digest.update(task.task_id.encode() + b"\0" + task.task_yaml_sha256.encode())
    return ProgramBenchCorpus(tasks=ordered, skipped_fixtures=(), identity_sha256=digest.hexdigest())


def test_the_selection_is_recomputed_with_the_medium_tier_from_the_file():
    corpus = _corpus(
        [_task(index) for index in range(20, 24)]
        + [_task(index, difficulty="medium") for index in range(30, 34)]
    )
    selection = select_tasks(corpus, exclusions={}, extend_to_medium=True)
    assert selection.tiers == ("easy", "medium")
    data = json.dumps(selection.to_payload()).encode()
    assert records.verify_selection(data, corpus) == selection
    without_medium = dict(selection.to_payload(), tiers=["easy"])
    with pytest.raises(records.ProgramBenchRecordError):
        records.verify_selection(json.dumps(without_medium).encode(), corpus)
    other_identity = dict(selection.to_payload(), identity_sha256="0" * 64)
    with pytest.raises(records.ProgramBenchRecordError, match="identity"):
        records.verify_selection(json.dumps(other_identity).encode(), corpus)


def test_the_selection_keeps_the_file_exclusions_and_the_easy_tier():
    tasks = [_task(index) for index in range(40, 48)] + [_task(50, difficulty="medium")]
    corpus = _corpus(tasks)
    first = select_tasks(corpus, exclusions={}, extend_to_medium=False)
    excluded_id = first.scored[0].task_id
    selection = select_tasks(
        corpus, exclusions={excluded_id: "network_use"}, extend_to_medium=False
    )
    assert selection.excluded == (ProgramBenchExclusion(excluded_id, "network_use"),)
    data = json.dumps(selection.to_payload()).encode()
    assert records.verify_selection(data, corpus) == selection
    forged = dict(selection.to_payload(), excluded=[])
    with pytest.raises(records.ProgramBenchRecordError):
        records.verify_selection(json.dumps(forged).encode(), corpus)


# ---------- lifecycle ----------


def _row(**changes: Any) -> records.LifecycleRow:
    fields: dict[str, Any] = dict(
        task_id=DEV.task_id,
        arm="dryrun",
        attempt_id="a" * 32,
        run_id="run-a",
        task_key=records.task_key(DEV.task_id),
        attempt_started_at="2026-01-01T00:00:00.000000Z",
        status=records.STATUS_RUNNING,
        wall_seconds=None,
        prior_wall_seconds=0.0,
        fingerprint=_FINGERPRINT,
        rerun_reason=None,
    )
    fields.update(changes)
    return records.LifecycleRow(**fields)


def test_lifecycle_rows_are_validated_field_by_field():
    payload = _row().to_payload()
    assert records.validate_lifecycle_row(payload) == _row()
    bad_changes: tuple[dict[str, Any], ...] = (
        {"schema": "other"},
        {"task_id": "Not A Task"},
        {"arm": "A"},
        {"attempt_id": "x"},
        {"run_id": "../run"},
        {"task_key": "0" * 16},
        {"attempt_started_at": "2026-01-01"},
        {"status": "finished"},
        {"wall_seconds": 3.0},
        {"status": "submitted", "wall_seconds": None},
        {"status": "submitted", "wall_seconds": -1.0},
        {"prior_wall_seconds": float("inf")},
        {"prior_wall_seconds": True},
        {"fingerprint": "1" * 64},
        {"rerun_reason": "\n"},
        {"rebuilt": True},
    )
    for changes in bad_changes:
        with pytest.raises(records.ProgramBenchRecordError):
            records.validate_lifecycle_row(dict(payload, **changes))
    with pytest.raises(records.ProgramBenchRecordError):
        records.validate_lifecycle_row(dict(payload, extra=1))


def test_lifecycle_append_goes_from_running_to_final_once(tmp_path: Path):
    path = tmp_path / "lifecycle.jsonl"
    assert records.append_lifecycle_row(path, _row())
    assert not records.append_lifecycle_row(path, _row())
    final = _row(status="submitted", wall_seconds=12.5)
    assert records.append_lifecycle_row(path, final)
    assert records.read_lifecycle(path) == (final,)
    with pytest.raises(records.ProgramBenchRecordError, match="running to final"):
        records.append_lifecycle_row(path, _row(status="no_candidate", wall_seconds=1.0))
    with pytest.raises(records.ProgramBenchRecordError, match="running to final"):
        records.append_lifecycle_row(path, _row())
    second = _row(attempt_id="b" * 32, run_id="run-b")
    assert records.append_lifecycle_row(path, second)
    assert records.read_lifecycle(path) == (final, second)


def test_a_torn_final_line_is_dropped_and_a_corrupt_line_refused(tmp_path: Path):
    path = tmp_path / "lifecycle.jsonl"
    records.append_lifecycle_row(path, _row())
    with path.open("ab") as stream:
        stream.write(b'{"schema":"crucible.prog')
    assert records.read_lifecycle(path) == (_row(),)
    assert path.read_bytes().endswith(b"}\n")
    path.write_bytes(b"{}\n" + path.read_bytes())
    with pytest.raises(records.ProgramBenchRecordError, match="line 1"):
        records.read_lifecycle(path)


def test_a_non_canonical_lifecycle_line_is_refused(tmp_path: Path):
    path = tmp_path / "lifecycle.jsonl"
    path.write_bytes(json.dumps(_row().to_payload(), indent=None).encode() + b"\n")
    with pytest.raises(records.ProgramBenchRecordError, match="canonical"):
        records.read_lifecycle(path)


# ---------- heartbeat and resume ----------


def test_the_heartbeat_is_written_at_start_and_at_each_beat(tmp_path: Path):
    path = tmp_path / "evidence" / "heartbeat.json"
    clock = FakeMonotonic(step=30.0)
    beat = records.Heartbeat(
        path, attempt_started_at="2026-01-01T00:00:00.000000Z", clock=clock, interval=3600.0
    )
    beat.start()
    first = records.read_heartbeat(path)
    assert first is not None and first.elapsed_seconds == 30.0
    beat.beat()
    second = records.read_heartbeat(path)
    assert second is not None and second.elapsed_seconds == 60.0
    beat.stop()
    final = records.read_heartbeat(path)
    assert final is not None and final.elapsed_seconds >= 60.0
    assert final.attempt_started_at == "2026-01-01T00:00:00.000000Z"


def test_an_invalid_heartbeat_reads_as_missing(tmp_path: Path):
    path = tmp_path / "heartbeat.json"
    assert records.read_heartbeat(path) is None
    for raw in (
        b"{}",
        b'{"attempt_started_at":"2026-01-01T00:00:00.000000Z","elapsed_seconds":-1}',
        b'{"attempt_started_at":"2026-01-01T00:00:00.000000Z","elapsed_seconds":true}',
        b'{"attempt_started_at":"yesterday","elapsed_seconds":1}',
    ):
        path.write_bytes(raw)
        assert records.read_heartbeat(path) is None


def _ledger(tmp_path: Path) -> pb_eval.EvaluationLedger:
    spec_root = tmp_path / "spec"
    return records.create_ledger(spec_root, Corpus(spec_root), _selection())


def _decide(
    tmp_path: Path, rows: list[records.LifecycleRow], *, reason: str | None = None,
    fingerprint: str = _FINGERPRINT, ledger: pb_eval.EvaluationLedger | None = None,
) -> records.ResumeDecision:
    return records.decide_resume(
        ledger=ledger if ledger is not None else _ledger(tmp_path),
        rows=rows,
        task_id=DEV.task_id,
        arm="dryrun",
        fingerprint=fingerprint,
        rerun_reason=reason,
        runs_root=tmp_path / "runs",
    )


def _write_beat(tmp_path: Path, run_id: str, started: str, elapsed: float) -> None:
    records.write_heartbeat(
        records.heartbeat_path(tmp_path / "runs" / run_id, records.task_key(DEV.task_id)),
        attempt_started_at=started,
        elapsed_seconds=elapsed,
    )


def test_resume_keeps_reusable_results_and_reruns_retryable_ones(tmp_path: Path):
    assert _decide(tmp_path, []).action == records.RESUME_RUN
    for status in sorted(records.REUSABLE_TASK_STATUSES):
        decision = _decide(tmp_path, [_row(status=status, wall_seconds=1.0)])
        assert decision.action == records.RESUME_SKIP and decision.status == status
    for status in sorted(records.RETRYABLE_TASK_STATUSES):
        decision = _decide(tmp_path, [_row(status=status, wall_seconds=5.0)])
        assert decision.action == records.RESUME_RUN and decision.prior_wall_seconds == 5.0


def test_a_cascade_error_reruns_only_with_a_reason(tmp_path: Path):
    rows = [_row(status="cascade_error", wall_seconds=7.0)]
    kept = _decide(tmp_path, rows)
    assert kept.action == records.RESUME_SKIP and kept.status == "cascade_error"
    rerun = _decide(tmp_path, rows, reason="host lost its network")
    assert rerun.action == records.RESUME_RUN and rerun.prior_wall_seconds == 7.0


def test_fingerprint_drift_on_a_non_terminal_row_needs_a_reason(tmp_path: Path):
    rows = [_row(status="setup_failed", wall_seconds=2.0)]
    other = "sha256:" + "2" * 64
    refused = _decide(tmp_path, rows, fingerprint=other)
    assert refused.action == records.RESUME_REFUSE and refused.status == "cascade_error"
    assert _decide(tmp_path, rows, fingerprint=other, reason="code fix").action == records.RESUME_RUN
    kept = _decide(tmp_path, [_row(status="no_candidate", wall_seconds=1.0)], fingerprint=other)
    assert kept.action == records.RESUME_SKIP


def test_a_crashed_attempt_is_charged_its_heartbeat_plus_sixty_seconds(tmp_path: Path):
    started = "2026-01-01T00:00:00.000000Z"
    _write_beat(tmp_path, "run-a", started, 120.0)
    rows = [
        _row(attempt_id="c" * 32, run_id="run-0", status="setup_failed", wall_seconds=50.0),
        _row(attempt_started_at=started),
    ]
    decision = _decide(tmp_path, rows, reason="the worker host rebooted")
    assert decision.action == records.RESUME_RUN
    assert decision.prior_wall_seconds == 50.0 + 120.0 + records.HEARTBEAT_GRACE_SECONDS
    assert decision.rerun_reason_used is True


def test_a_crashed_attempt_reruns_only_with_a_reason(tmp_path: Path):
    # The crashed attempt may have paid for model roles already.
    started = "2026-01-01T00:00:00.000000Z"
    _write_beat(tmp_path, "run-a", started, 120.0)
    refused = _decide(tmp_path, [_row(attempt_started_at=started)])
    assert refused.action != records.RESUME_RUN
    assert refused.status == records.STATUS_CASCADE_ERROR
    assert refused.rerun_reason_used is False


def test_the_decision_says_whether_the_reason_was_needed(tmp_path: Path):
    reason = "host lost its network"
    needed = _decide(tmp_path, [_row(status="cascade_error", wall_seconds=1.0)], reason=reason)
    assert needed.action == records.RESUME_RUN and needed.rerun_reason_used is True
    drift = _decide(
        tmp_path,
        [_row(status="setup_failed", wall_seconds=1.0)],
        reason=reason,
        fingerprint="sha256:" + "2" * 64,
    )
    assert drift.action == records.RESUME_RUN and drift.rerun_reason_used is True
    plain = _decide(tmp_path, [_row(status="setup_failed", wall_seconds=1.0)], reason=reason)
    assert plain.action == records.RESUME_RUN and plain.rerun_reason_used is False
    fresh = _decide(tmp_path, [], reason=reason)
    assert fresh.action == records.RESUME_RUN and fresh.rerun_reason_used is False


def test_a_crashed_attempt_without_a_usable_heartbeat_refuses_resume(tmp_path: Path):
    started = "2026-01-01T00:00:00.000000Z"
    rows = [_row(attempt_started_at=started)]
    missing = _decide(tmp_path, rows)
    assert missing.action == records.RESUME_REFUSE and missing.unaccounted_attempts == ("a" * 32,)
    _write_beat(tmp_path, "run-a", "2026-01-02T00:00:00.000000Z", 10.0)
    assert _decide(tmp_path, rows).action == records.RESUME_REFUSE
    allowed = _decide(tmp_path, rows, reason="operator accepted the lost time")
    assert allowed.action == records.RESUME_RUN and allowed.unaccounted_attempts == ("a" * 32,)


def test_the_ledger_decides_before_the_lifecycle_rows(tmp_path: Path):
    flow = _flow(tmp_path)
    _issue(flow, tmp_path)
    ledger, _digest = records.load_ledger(flow.spec_root)
    decision = _decide(tmp_path, [_row(status="setup_failed", wall_seconds=1.0)], ledger=ledger)
    assert decision.action == records.RESUME_SKIP and decision.status == "submitted"
    assert decision.from_ledger


# ---------- execute with checkpoint ----------


@dataclasses.dataclass(frozen=True)
class FakeSummary:
    status: str

    def to_payload(self) -> dict[str, Any]:
        return {"status": self.status}


@contextlib.contextmanager
def _free_lease(root: Path, *, namespace: str, task_id: str) -> Iterator[Path]:
    yield Path(root) / namespace


def _execute(
    tmp_path: Path, *, run_task: Any, limit: int = 1000, run_id: str = "run-new",
    lease: Any = _free_lease, reason: str | None = None,
) -> records.CheckpointOutcome:
    spec_root = tmp_path / "spec"
    args = argparse.Namespace(lifecycle_out=str(tmp_path / "lifecycle.jsonl"), rerun_reason=reason)
    return records.execute_task_with_checkpoint(
        args=args,
        run_dir=spec_root / "runs" / run_id,
        spec_root=spec_root,
        task=DEV,
        arm="dryrun",
        image_digest_pin=None,
        task_budget_usd=5.0,
        deadline_spec=TaskDeadlineSpec(limit_seconds=limit),
        exploration_allowed=True,
        fingerprint=_FINGERPRINT,
        run_task=run_task,
        clock=FakeMonotonic(step=2.0),
        now=FakeNow(),
        lease=lease,
        heartbeat_interval=3600.0,
    )


def test_an_attempt_runs_with_the_remaining_deadline_and_writes_both_rows(tmp_path: Path):
    _ledger(tmp_path)
    path = tmp_path / "lifecycle.jsonl"
    records.append_lifecycle_row(
        path, _row(attempt_id="d" * 32, run_id="run-0", status="setup_failed", wall_seconds=100.0)
    )
    calls: list[dict[str, Any]] = []

    def run_task(**kwargs: Any) -> FakeSummary:
        calls.append(kwargs)
        rows = records.read_lifecycle(path)
        assert rows[-1].status == records.STATUS_RUNNING
        beat = records.read_heartbeat(
            records.heartbeat_path(kwargs["run_dir"], records.task_key(DEV.task_id))
        )
        assert beat is not None and beat.attempt_started_at == rows[-1].attempt_started_at
        return FakeSummary("submitted")

    outcome = _execute(tmp_path, run_task=run_task)
    assert outcome.status == "submitted" and len(calls) == 1
    call = calls[0]
    assert call["deadline_spec"] == TaskDeadlineSpec(limit_seconds=900)
    assert call["prior_wall_seconds"] == 100.0
    assert call["exploration_allowed"] is True and "run_docker" not in call
    # The attempt sees its own row's start and whether its rerun used the
    # operator's reason.
    assert call["args"].programbench_attempt_started_at == records.read_lifecycle(path)[-1].attempt_started_at
    assert call["args"].programbench_rerun_reason_used is False
    assert call["args"].lifecycle_out == str(path)
    rows = records.read_lifecycle(path)
    assert len(rows) == 2 and rows[-1].status == "submitted"
    assert rows[-1].wall_seconds is not None and rows[-1].wall_seconds > 0
    assert rows[-1].prior_wall_seconds == 100.0 and rows[-1].run_id == "run-new"


def test_a_task_out_of_time_on_resume_ends_without_running(tmp_path: Path):
    _ledger(tmp_path)
    path = tmp_path / "lifecycle.jsonl"
    records.append_lifecycle_row(
        path, _row(attempt_id="d" * 32, run_id="run-0", status="setup_failed", wall_seconds=100.0)
    )

    def run_task(**_kwargs: Any) -> FakeSummary:
        raise AssertionError("must not run")

    outcome = _execute(tmp_path, run_task=run_task, limit=100)
    assert outcome.status == records.STATUS_DEADLINE_EXPIRED
    assert outcome.expiry is not None and outcome.expiry.elapsed_seconds == 100.0
    assert records.read_lifecycle(path)[-1].status == records.STATUS_DEADLINE_EXPIRED


def test_a_busy_lease_touches_nothing(tmp_path: Path):
    _ledger(tmp_path)

    def run_task(**_kwargs: Any) -> FakeSummary:
        raise AssertionError("must not run")

    spec_root = tmp_path / "spec"
    with task_execution_lease(spec_root, namespace="programbench/dryrun", task_id=DEV.task_id):
        outcome = _execute(tmp_path, run_task=run_task, lease=task_execution_lease)
    assert outcome.status == records.STATUS_LEASE_BUSY
    assert not (tmp_path / "lifecycle.jsonl").exists()

    def busy(*_args: Any, **_kwargs: Any) -> Any:
        raise TaskLeaseBusy("busy")

    assert _execute(tmp_path, run_task=run_task, lease=busy).status == records.STATUS_LEASE_BUSY


def test_a_crash_inside_the_attempt_leaves_a_running_row_and_a_heartbeat(tmp_path: Path):
    _ledger(tmp_path)

    def run_task(**_kwargs: Any) -> FakeSummary:
        raise RuntimeError("worker died")

    with pytest.raises(RuntimeError, match="worker died"):
        _execute(tmp_path, run_task=run_task)
    rows = records.read_lifecycle(tmp_path / "lifecycle.jsonl")
    assert rows[-1].status == records.STATUS_RUNNING
    decision = records.decide_resume(
        ledger=_ledger(tmp_path),
        rows=rows,
        task_id=DEV.task_id,
        arm="dryrun",
        fingerprint=_FINGERPRINT,
        rerun_reason="the worker died",
        runs_root=tmp_path / "spec" / "runs",
    )
    assert decision.action == records.RESUME_RUN
    assert decision.prior_wall_seconds >= records.HEARTBEAT_GRACE_SECONDS


def test_an_unknown_task_status_from_the_attempt_is_refused(tmp_path: Path):
    _ledger(tmp_path)
    with pytest.raises(records.ProgramBenchRecordError, match="outside the task statuses"):
        _execute(tmp_path, run_task=lambda **_kwargs: FakeSummary("running"))


def test_a_dispatched_task_without_its_row_is_rebuilt_with_its_bundle(tmp_path: Path):
    flow = _flow(tmp_path)
    attempt = _issue(flow, tmp_path).attempt
    assert attempt is not None

    def run_task(**_kwargs: Any) -> FakeSummary:
        raise AssertionError("a dispatched task is never rerun")

    outcome = _execute(tmp_path, run_task=run_task, run_id="run-later")
    assert outcome.status == "submitted" and outcome.bundle_error is None
    rows = records.read_lifecycle(tmp_path / "lifecycle.jsonl")
    assert rows[-1].status == "submitted" and rows[-1].rebuilt
    bundle = records.task_evidence_dir(
        flow.spec_root / "runs" / "run-later", records.task_key(DEV.task_id)
    ) / records.DISPATCH_DIR_NAME
    assert json.loads((bundle / "attempt.json").read_bytes()) == attempt.to_payload()
    archive = (bundle / "submission.tar.gz").read_bytes()
    assert hashlib.sha256(archive).hexdigest() == attempt.archive_sha256


# ---------- fingerprint ----------


def _fingerprint_inputs() -> dict[str, Any]:
    return dict(
        task=DEV,
        image_reference=_REFERENCE,
        recipe_sha256="1" * 64,
        reference_hash_measured=_MEASURED,
        driver_sha256="2" * 64,
        seed_spec_hashes=("3" * 64, "4" * 64),
        observation_manifest_identity="sha256:" + "5" * 64,
        settings={"planner_count": 3, "breach": False},
        development_budget_digest="sha256:" + "6" * 64,
        pricing_identity="sha256:" + "7" * 64,
        routing_fingerprint="sha256:" + "8" * 64,
        source_fingerprint="sha256:" + "9" * 64,
    )


def test_the_fingerprint_changes_with_each_bound_input():
    base = _fingerprint_inputs()
    reference = records.programbench_checkpoint_fingerprint(**base)
    assert reference == records.programbench_checkpoint_fingerprint(**_fingerprint_inputs())
    variants: dict[str, Any] = {
        "task": _task(1),
        "image_reference": None,
        "recipe_sha256": "0" * 64,
        "reference_hash_measured": None,
        "driver_sha256": "0" * 64,
        "seed_spec_hashes": ("3" * 64,),
        "observation_manifest_identity": None,
        "settings": {"planner_count": 2, "breach": False},
        "development_budget_digest": "sha256:" + "0" * 64,
        "pricing_identity": None,
        "routing_fingerprint": "sha256:" + "0" * 64,
        "source_fingerprint": "sha256:" + "0" * 64,
    }
    assert set(variants) == set(base)
    for name, value in variants.items():
        changed = dict(base, **{name: value})
        assert records.programbench_checkpoint_fingerprint(**changed) != reference, name
    listed = dataclasses.replace(DEV, reference_hashes=("d" * 64,))
    assert records.programbench_checkpoint_fingerprint(**dict(base, task=listed)) != reference


def test_the_source_fingerprint_binds_python_sources_only(tmp_path: Path):
    crucible_root = tmp_path / "crucible"
    assay_root = tmp_path / "assay"
    (crucible_root / "workflows").mkdir(parents=True)
    (crucible_root / "products" / "programbench").mkdir(parents=True)
    assay_root.mkdir()
    module = crucible_root / "workflows" / "_programbench_task.py"
    module.write_bytes(b"VALUE = 1\n")
    (crucible_root / "products" / "programbench" / "gate.py").write_bytes(b"X = 1\n")
    (assay_root / "store.py").write_bytes(b"Y = 1\n")

    def current() -> str:
        return records.source_files_fingerprint(crucible_root=crucible_root, assay_root=assay_root)

    first = current()
    cache = crucible_root / "products" / "programbench" / "__pycache__"
    cache.mkdir()
    (cache / "gate.cpython-312.pyc").write_bytes(b"\0")
    assert current() == first
    module.write_bytes(b"VALUE = 2\n")
    second = current()
    assert second != first
    (assay_root / "store.py").write_bytes(b"Y = 2\n")
    third = current()
    assert third != second
    (crucible_root / "uv.lock").write_bytes(b"lock\n")
    assert current() != third


# ---------- child cost ----------


def test_child_cost_reads_only_a_saga_bound_child(tmp_path: Path, monkeypatch):
    child = tmp_path / "child"
    child.mkdir()
    (child / "summary.json").write_text(
        json.dumps({"partial_summary": {"costs": {"total_usd": 1.5}}}), encoding="utf-8"
    )

    @dataclasses.dataclass(frozen=True)
    class Bound:
        workflow: str

    monkeypatch.setattr(records._outcome, "child_outcome", lambda run_dir, op: Bound("architect"))
    monkeypatch.setattr(records._outcome, "child_run_dir", lambda run_dir, op: child)
    costs, outcome, directory = records.child_cost(tmp_path, "op-1", "architect")
    assert costs == {"total_usd": 1.5} and outcome == Bound("architect") and directory == child
    assert records.child_cost(tmp_path, "op-1", "implement") == (None, None, None)

    def unbound(run_dir: Path, op: str) -> Any:
        raise ValueError("not bound")

    monkeypatch.setattr(records._outcome, "child_outcome", unbound)
    assert records.child_cost(tmp_path, "op-1", "architect") == (None, None, None)
