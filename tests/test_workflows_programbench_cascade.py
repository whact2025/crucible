# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.workflows._programbench_cascade``.

``run_architect``, ``run_implement``, the saga child binding, the container
stop and the settlement proof are replaced by fakes; the deadline runs on an
injected clock and the deadline timer is a recording fake. Capture source
selection and the export walk run on small trees in a temporary directory.
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import json
import os
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from assay import Spec
from assay.corpus.store import Corpus
from assay.types.dag import ImplementationDirective, Slice, Tier, TierDAG
from assay.types.spec import ProjectContext

from crucible.common.benchmark_runtime import canonical_fingerprint
from crucible.common.task_deadline import TaskDeadline, TaskDeadlineSpec
from crucible.products.deepswe.mutation_settlement import TIER_MUTATION_SETTLEMENT_SCHEMA
from crucible.products.deepswe.spec_synthesis import DEEPSWE_REVIEW_POLICY
from crucible.products.programbench import starter_spec, tree
from crucible.tools._context import ToolContext
from crucible.tools._paths import _write_is_authorized
from crucible.workflows import _outcome
from crucible.workflows import _programbench_cascade as cascade
from crucible.workflows._benchmark_planning import (
    BENCHMARK_PLANNING_BUDGET_SHARE,
    BenchmarkPlanningPolicy,
)
from crucible.workflows._development_budget import DevelopmentBudgetPolicy, RoleAllocation
from crucible.workflows._programbench_probes import ReferenceRound, TaskDeadlineReached
from crucible.workflows.architect import run_architect

_POSIX = os.name == "posix" and hasattr(os, "O_NOFOLLOW") and os.open in os.supports_dir_fd
posix_only = pytest.mark.skipif(not _POSIX, reason="needs POSIX descriptor-relative calls")

TASK_KEY = "0123456789abcdef"
BASE = "b" * 40
FINGERPRINT = "sha256:" + "f" * 64
IMAGE = "registry.invalid/task@sha256:" + "1" * 64


class FakeClock:
    def __init__(self) -> None:
        self.now = 500.0

    def __call__(self) -> float:
        return self.now


@dataclass
class FakeHook:
    task_id: str
    ext_id: str
    expected_base_commit: str
    max_patch_bytes: int


class FakeTimer:
    instances: list[FakeTimer] = []

    def __init__(self, interval: float, function: Any) -> None:
        self.interval = interval
        self.function = function
        self.daemon = False
        self.started = False
        self.cancelled = False
        FakeTimer.instances.append(self)

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True


def _args(**overrides: Any) -> argparse.Namespace:
    values: dict[str, Any] = {
        "planner_count": 3,
        "max_turns": 40,
        "backend_config": Path("/config/routing.yaml"),
        "backend_limit_mode": None,
        "backend_limit_deadline_seconds": None,
    }
    values.update(overrides)
    return argparse.Namespace(**values)


def _inputs(tmp_path: Path, clock: FakeClock, **overrides: Any) -> cascade.CascadeInputs:
    leased = tmp_path / "leased"
    values: dict[str, Any] = {
        "args": _args(),
        "run_dir": tmp_path / "run",
        "task_key": TASK_KEY,
        "task_corpus_dir": tmp_path / "task" / "corpus",
        "leased": leased,
        "authoring_cid": "authoring-cid",
        "base_commit": BASE,
        "task_image": IMAGE,
        "pristine_digest": "sha256:" + "2" * 64,
        "reference_rounds": (
            ReferenceRound(1, tmp_path / "evidence" / "obs" / "round-0001.json", "3" * 64),
            ReferenceRound(2, tmp_path / "evidence" / "obs" / "round-0002.json", "4" * 64),
        ),
        "driver_path": tmp_path / "driver" / "probe_driver.py",
        "driver_sha256": "5" * 64,
        "cpus": 8,
        "memory_mb": 16_384,
        "storage_mb": 8_192,
        "label_scope": "scope-1",
        "deadline": TaskDeadline(TaskDeadlineSpec(limit_seconds=21_600), clock=clock),
        "task_budget_usd": 100.0,
        "exploration_cost_usd": 4.0,
        "execution_fingerprint": FINGERPRINT,
    }
    values.update(overrides)
    return cascade.CascadeInputs(**values)


def _small_policy(budget: float) -> DevelopmentBudgetPolicy:
    return DevelopmentBudgetPolicy(
        task_budget_usd=budget,
        planning_review_cap_usd=0.4 * budget,
        implementation_verifier_reserve_usd=0.5 * budget,
        contingency_usd=0.1 * budget,
        roles=(
            RoleAllocation("architect_planner", "planning_review", 6, 1_000, 3_600.0, 0.4 * budget),
            RoleAllocation("implementer", "implementation_verifier", 12, 1_000, 10_800.0, budget),
            RoleAllocation("diff_scope", "implementation_verifier", 3, 1_000, 600.0, 0.5 * budget),
        ),
        release_unused_planning_authority=True,
    )


@pytest.fixture
def fakes(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    recorded: dict[str, Any] = {"policy_calls": []}

    def fake_policy(budget: float, *, planner_count: int) -> DevelopmentBudgetPolicy:
        recorded["policy_calls"].append((budget, planner_count))
        return _small_policy(budget)

    monkeypatch.setattr(cascade, "_deepswe_development_budget_policy", fake_policy)
    monkeypatch.setattr(cascade, "DeepSWEArchitectCheckpointHook", FakeHook)
    return recorded


# ---------- the frozen Architect call ----------


def test_architect_kwargs_golden(tmp_path: Path, fakes: dict[str, Any]) -> None:
    clock = FakeClock()
    inputs = _inputs(tmp_path, clock)
    event = threading.Event()
    kwargs = cascade.architect_kwargs(
        inputs, remaining=2_000.0, verify_timeout_s=1_999.0, cancel_event=event
    )
    leased = tmp_path / "leased"
    expected_policy = dataclasses.replace(
        _small_policy(96.0),
        roles=tuple(
            dataclasses.replace(item, max_wall_seconds=min(item.max_wall_seconds, 2_000.0))
            for item in _small_policy(96.0).roles
        ),
    )
    golden: dict[str, object] = {
        "spec": tmp_path / "task" / "corpus",
        "cwd": str(leased / "authoring"),
        "backend_config": Path("/config/routing.yaml"),
        "budget_usd": 96.0,
        "max_turns": 40,
        "planner_count": 3,
        "planning_policy": BenchmarkPlanningPolicy(
            planner_count=3,
            planning_budget_share=BENCHMARK_PLANNING_BUDGET_SHARE,
            execution_fingerprint=FINGERPRINT,
        ),
        "development_budget_policy": expected_policy,
        "critic_rubric": "plan_critic",
        "planner_tool_call_limit": 32,
        "planner_tool_result_bytes": 262_144,
        "planner_tool_call_tranches": (32,),
        "include_review": True,
        "review_policy": DEEPSWE_REVIEW_POLICY,
        "enable_source_tools": True,
        "restart": True,
        "fresh_lineage": True,
        "breach_policy": None,
        "breach_issue_text": None,
        "extra_parameters": {
            "deepswe_metadata": {
                "container_id": "authoring-cid",
                "workspace_destination": "/workspace",
                "logs_dir": str(leased / "authoring-logs"),
                "task_id": TASK_KEY,
                "programbench_gate": {
                    "schema": "crucible.programbench.gate-input.v1",
                    "task_image": IMAGE,
                    "pristine_dir": str(leased / "pristine"),
                    "pristine_digest": "sha256:" + "2" * 64,
                    "gate_root": str(leased / "gate"),
                    "evidence_dir": str(leased / "gate" / "evidence"),
                    "best_dir": str(leased / "gate" / "best"),
                    "reference_rounds": [
                        {
                            "round": 1,
                            "path": str(tmp_path / "evidence" / "obs" / "round-0001.json"),
                            "sha256": "3" * 64,
                        },
                        {
                            "round": 2,
                            "path": str(tmp_path / "evidence" / "obs" / "round-0002.json"),
                            "sha256": "4" * 64,
                        },
                    ],
                    "driver_path": str(tmp_path / "driver" / "probe_driver.py"),
                    "driver_sha256": "5" * 64,
                    "cpus": 8,
                    "memory_mb": 16_384,
                    "storage_mb": 8_192,
                    "label_scope": "scope-1",
                    "deadline_monotonic": 500.0 + 21_600,
                    "build_timeout_seconds": 900,
                    "batch_timeout_seconds": 1_200,
                },
            }
        },
        "checkpoint_hook": cascade.DeadlineCheckpointHook(
            FakeHook(
                task_id=TASK_KEY,
                ext_id=TASK_KEY,
                expected_base_commit=BASE,
                max_patch_bytes=64 * 1024 * 1024,
            ),
            event,
        ),
        "impl_system_prompt": starter_spec.IMPL_SYSTEM_PROMPT,
        "persistent_workspace": True,
        "plan_candidate_transform": cascade.plan_transform,
        "verify_timeout_s": 1_999.0,
        "build_retries": 2,
        "implementer_read_call_limit": 96,
        "backend_limit_mode": None,
        "backend_limit_deadline_seconds": None,
        "orchestration_cancel_event": event,
    }
    assert kwargs == golden
    assert list(kwargs) == list(golden)
    assert kwargs["orchestration_cancel_event"] is event
    assert fakes["policy_calls"] == [(96.0, 3)]
    assert set(kwargs) <= set(inspect.signature(run_architect).parameters)


def test_architect_kwargs_cut_backend_deadline_and_single_planner_tranches(
    tmp_path: Path, fakes: dict[str, Any]
) -> None:
    inputs = _inputs(
        tmp_path,
        FakeClock(),
        args=_args(
            planner_count=1,
            backend_limit_mode="enforce",
            backend_limit_deadline_seconds=9_000.0,
        ),
    )
    kwargs = cascade.architect_kwargs(
        inputs, remaining=700.0, verify_timeout_s=700.0, cancel_event=threading.Event()
    )
    assert kwargs["planner_tool_call_tranches"] == (24, 4, 4)
    assert kwargs["backend_limit_mode"] == "enforce"
    assert kwargs["backend_limit_deadline_seconds"] == 700.0
    policy = kwargs["development_budget_policy"]
    assert isinstance(policy, DevelopmentBudgetPolicy)
    assert max(item.max_wall_seconds for item in policy.roles) == 700.0


def test_architect_kwargs_refuse_an_exhausted_budget(tmp_path: Path, fakes: dict[str, Any]) -> None:
    inputs = _inputs(tmp_path, FakeClock(), exploration_cost_usd=100.0)
    with pytest.raises(cascade.CascadeBudgetExhausted):
        cascade.architect_kwargs(
            inputs, remaining=10.0, verify_timeout_s=10.0, cancel_event=threading.Event()
        )


@contextmanager
def _fake_child_operation(parent: Any, *, operation_id: str, workflow: str) -> Iterator[None]:
    _fake_child_operation.calls.append((operation_id, workflow))  # type: ignore[attr-defined]
    yield


def _install_saga(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *, outcome: Any) -> None:
    _fake_child_operation.calls = []  # type: ignore[attr-defined]
    monkeypatch.setattr(_outcome, "child_operation", _fake_child_operation)

    def child_outcome(parent: Any, operation_id: str) -> Any:
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    child = tmp_path / "child-run"
    tier_run = tmp_path / "tier-run"
    child.mkdir()
    tier_run.mkdir()
    (tier_run / "summary.json").write_text(json.dumps({"rollback_applied": True}))
    (child / "summary.json").write_text(
        json.dumps({"tier_results": [{"run_dir": str(tier_run)}, {"run_dir": None}]})
    )
    monkeypatch.setattr(_outcome, "child_outcome", child_outcome)
    monkeypatch.setattr(_outcome, "child_run_dir", lambda parent, operation_id: child)


def test_run_cascade_bounds_the_call_and_reads_the_child(
    tmp_path: Path, fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    inputs = _inputs(tmp_path, clock)
    clock.now += 21_600 - 1_500
    seen: dict[str, Any] = {}

    def fake_architect(**kwargs: Any) -> int:
        seen.update(kwargs)
        assert FakeTimer.instances[-1].started
        return 1

    monkeypatch.setattr(cascade, "run_architect", fake_architect)
    _install_saga(
        monkeypatch,
        tmp_path,
        outcome=SimpleNamespace(
            detail_status="tier_failed",
            terminal_class=SimpleNamespace(value="permanent_failure"),
        ),
    )
    FakeTimer.instances = []
    result = cascade.run_cascade(inputs, timer_factory=FakeTimer)
    assert result.returncode == 1
    assert result.status is None
    assert result.error is None and result.child_error is None
    assert result.child_status == "tier_failed"
    assert result.child_terminal_class == "permanent_failure"
    assert result.rollback_applied is True
    assert result.budget_usd == 96.0
    assert result.operation_id == f"programbench-architect-{TASK_KEY}"
    assert _fake_child_operation.calls == [  # type: ignore[attr-defined]
        (f"programbench-architect-{TASK_KEY}", "architect")
    ]
    (timer,) = FakeTimer.instances
    assert timer.interval == pytest.approx(1_500.0)
    assert timer.daemon and timer.started and timer.cancelled
    assert seen["verify_timeout_s"] == pytest.approx(1_500.0)
    assert max(item.max_wall_seconds for item in seen["development_budget_policy"].roles) == (
        pytest.approx(1_500.0)
    )
    timer.function()
    assert seen["orchestration_cancel_event"].is_set()
    assert json.dumps(result.to_payload())


def test_run_cascade_exception_is_a_cascade_error(
    tmp_path: Path, fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(**kwargs: Any) -> int:
        raise RuntimeError("tier exploded")

    monkeypatch.setattr(cascade, "run_architect", broken)
    _install_saga(monkeypatch, tmp_path, outcome=ValueError("no terminal child"))
    FakeTimer.instances = []
    result = cascade.run_cascade(_inputs(tmp_path, FakeClock()), timer_factory=FakeTimer)
    assert result.status == "cascade_error"
    assert result.returncode is None
    assert result.error is not None and "tier exploded" in result.error
    assert result.child_error is not None
    assert FakeTimer.instances[0].cancelled


def test_run_cascade_after_expiry_calls_nothing(
    tmp_path: Path, fakes: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    clock = FakeClock()
    inputs = _inputs(tmp_path, clock)
    clock.now += 21_600
    monkeypatch.setattr(cascade, "run_architect", lambda **kwargs: pytest.fail("called"))
    with pytest.raises(TaskDeadlineReached) as caught:
        cascade.run_cascade(inputs, timer_factory=FakeTimer)
    assert caught.value.expired.step == "cascade"


# ---------- plan transform ----------


def _plan(*paths: str, creates: tuple[str, ...] = ()) -> TierDAG:
    directive = ImplementationDirective(
        slice_id="s1",
        intent="build",
        files_in_scope=tuple(paths),
        creates_paths=creates,
        verify_mode="tests",
        blast_radius={},
    )
    return TierDAG(tiers=(Tier(tier_id="t1", slices=(Slice(id="s1", directive=directive),), depends_on=()),))


@pytest.mark.parametrize(
    ("path", "rule"),
    [
        (".pb", "reserved_top_level"),
        (".pb/obs/index.md", "reserved_top_level"),
        ("/workspace/.pb/gate/diff-latest.md", "reserved_top_level"),
        (".git/config", "reserved_top_level"),
        ("src/vendor/.git/HEAD", "git_metadata"),
        ("eval", "reserved_top_level"),
        ("eval/tests/test_x.py", "reserved_top_level"),
        ("executable", "top_level_executable"),
        ("./executable", "top_level_executable"),
        ("conftest.py", "test_harness_collision"),
        ("src/conftest.py", "test_harness_collision"),
        ("pytest.ini", "test_harness_collision"),
        (".pytest.ini", "test_harness_collision"),
        ("pytest.toml", "test_harness_collision"),
        (".pytest.toml", "test_harness_collision"),
        ("tox.ini", "test_harness_collision"),
        ("difflib.py", "top_level_python_module"),
        ("helper.pyc", "top_level_python_module"),
        ("ext.abi3.so", "top_level_python_module"),
        ("pkg/__init__.py", "top_level_python_package"),
        ("/workspace/pkg/__init__.so", "top_level_python_package"),
        ("../outside", "parent_reference"),
        ("/etc/passwd", "absolute_path"),
        (".", "checkout_root"),
        ("/workspace", "checkout_root"),
        ("src\\main.c", "unsafe_path"),
    ],
)
def test_plan_transform_refuses_forbidden_paths(path: str, rule: str) -> None:
    assert cascade.forbidden_plan_path(path) == rule
    with pytest.raises(cascade.PlanPathRefused):
        cascade.plan_transform(_plan(path))
    with pytest.raises(cascade.PlanPathRefused):
        cascade.plan_transform(_plan("src/main.c", creates=(path,)))


@pytest.mark.parametrize(
    "path",
    [
        "authoring/.pb/obs",
        "authoring/.pb",
        "authoring/conftest.py",
        "authoring/eval/x",
        "authoring/executable",
        "authoring/x.py",
        "authoring/pkg/__init__.py",
        "authoring/.git/config",
        "/workspace/authoring/.pb/obs",
        "workspace/.pb/obs",
        "workspace/executable",
    ],
)
def test_plan_transform_refuses_a_path_behind_the_checkout_alias(path: str) -> None:
    # Write authority strips a first component equal to the checkout's
    # directory name, so the plan check judges the stripped path as well.
    assert cascade.forbidden_plan_path(path) is not None
    with pytest.raises(cascade.PlanPathRefused):
        cascade.plan_transform(_plan("src/main.c", creates=(path,)))


def test_every_path_write_authority_grants_under_a_reserved_name_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "leased" / "authoring"
    root.mkdir(parents=True)
    for scope in ("authoring/.pb/obs", "authoring/conftest.py", "authoring/eval"):
        context = ToolContext(workspace_root=root, repo_root=root, write_scope=(scope,))
        stripped = scope.split("/", 1)[1]
        granted = _write_is_authorized(context, stripped)
        assert granted == stripped
        assert cascade.forbidden_plan_path(scope) is not None, scope


@pytest.mark.parametrize(
    "path",
    ["compile.sh", "src", "src/main.c", "src/x.py", "src/pkg/__init__.py", "/workspace/src/a.c", "docs/notes.md", "pkg",
     "authoring/src/main.c", "workspace/src/a.c"],
)
def test_plan_transform_keeps_allowed_paths(path: str) -> None:
    assert cascade.forbidden_plan_path(path) is None
    plan = _plan(path, creates=("compile.sh",))
    assert cascade.plan_transform(plan) is plan


# ---------- settlement and capture ----------


def _attestation(
    workspace: Path,
    *,
    tier_id: str = cascade.CAPTURE_TIER_ID,
    operation_id: str = f"programbench-capture-{TASK_KEY}",
    **changes: Any,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "schema_version": TIER_MUTATION_SETTLEMENT_SCHEMA,
        "settled": True,
        "tier_id": tier_id,
        "operation_id": operation_id,
        "task_id": TASK_KEY,
        "ext_id": TASK_KEY,
        "workspace": str(workspace),
        "base_commit": BASE,
        "max_patch_bytes": cascade.MAX_PATCH_BYTES,
        "remaining_journal_manifests": [],
        "registry_clear": True,
        "journal_recovery": {"failures": []},
        "workspace_patch_sha256": "a" * 64,
        "workspace_patch_bytes": 10,
        "workspace_files_modified": ["compile.sh"],
        "spec_version": 1,
        "spec_hash": "sha256:" + "c" * 64,
        "tier_run_id": None,
        "tier_run_artifacts": {},
    }
    body.update(changes)
    return {**body, "attestation_sha256": canonical_fingerprint(body)}


def _workspace(leased: Path) -> Path:
    authoring = leased / "authoring"
    (authoring / "src").mkdir(parents=True)
    (authoring / ".git").mkdir()
    (authoring / ".git" / "HEAD").write_text("ref")
    (authoring / ".pb" / "obs").mkdir(parents=True)
    (authoring / ".pb" / "obs" / "index.md").write_text("obs")
    (authoring / "compile.sh").write_text("#!/bin/sh\n")
    (authoring / "src" / "main.c").write_text("int main(void){return 0;}\n")
    return authoring


def _best(leased: Path, *, digest: str | None = None, **record: Any) -> Path:
    best = leased / "gate" / "best"
    best.mkdir(parents=True)
    (best / "compile.sh").write_text("#!/bin/sh\necho best\n")
    evidence = leased / "gate" / "evidence"
    evidence.mkdir(parents=True)
    value = {
        "seq": "0003",
        "verdict": "mismatch",
        "mismatched": 2,
        "tree_digest": digest if digest is not None else tree.tree_digest_nofollow(best),
    }
    value.update(record)
    (evidence / "best.json").write_text(json.dumps(value))
    return best


@posix_only
def test_capture_source_rule(tmp_path: Path) -> None:
    leased = tmp_path / "leased"
    _workspace(leased)
    absent = cascade.select_capture_source(leased=leased, authoring_returncode=1, rollback_applied=True)
    assert absent.kind == "workspace_after_failure"
    assert absent.best_refused == "absent"
    assert absent.rollback_applied is True
    _best(leased)
    success = cascade.select_capture_source(leased=leased, authoring_returncode=0, rollback_applied=None)
    assert success.kind == "workspace" and success.path == leased / "authoring"
    best = cascade.select_capture_source(leased=leased, authoring_returncode=1, rollback_applied=False)
    assert best.kind == "gate_best"
    assert best.path == leased / "gate" / "best"
    assert (best.gate_seq, best.gate_verdict, best.mismatched) == ("0003", "mismatch", 2)
    none_rc = cascade.select_capture_source(leased=leased, authoring_returncode=None, rollback_applied=None)
    assert none_rc.kind == "gate_best"


@posix_only
@pytest.mark.parametrize(
    ("setup", "reason"),
    [
        ({"digest": "sha256:" + "0" * 64}, "digest_mismatch"),
        ({"verdict": "build_failed"}, "record_invalid"),
        ({"mismatched": -1}, "record_invalid"),
        ({"seq": "../x"}, "record_invalid"),
        ({"extra": 1}, "record_unreadable"),
    ],
)
def test_capture_source_refuses_an_unproven_best(
    tmp_path: Path, setup: dict[str, Any], reason: str
) -> None:
    leased = tmp_path / "leased"
    _workspace(leased)
    _best(leased, **setup)
    source = cascade.select_capture_source(leased=leased, authoring_returncode=2, rollback_applied=None)
    assert source.kind == "workspace_after_failure"
    assert source.best_refused == reason


@posix_only
def test_capture_source_refuses_a_linked_best(tmp_path: Path) -> None:
    leased = tmp_path / "leased"
    _workspace(leased)
    real = _best(leased)
    moved = tmp_path / "elsewhere"
    real.rename(moved)
    real.symlink_to(moved)
    source = cascade.select_capture_source(leased=leased, authoring_returncode=1, rollback_applied=None)
    assert source.best_refused == "not_a_directory"


@pytest.fixture
def settlement(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {"stopped": [], "calls": [], "answer": None, "stop_error": None}

    def stop(container_id: str) -> None:
        if state["stop_error"] is not None:
            raise state["stop_error"]
        state["stopped"].append(container_id)

    def attest(**kwargs: Any) -> Any:
        state["calls"].append(kwargs)
        if state["answer"] is not None:
            return state["answer"]
        return _attestation(Path(kwargs["cwd"]), tier_id=kwargs["tier_id"], operation_id=kwargs["operation_id"])

    monkeypatch.setattr(cascade, "stop_instance_container_strict", stop)
    monkeypatch.setattr(cascade, "attest_mutation_journal_settlement", attest)
    return state


@posix_only
def test_capture_exports_the_workspace_once_with_the_frozen_settlement(
    tmp_path: Path, settlement: dict[str, Any]
) -> None:
    leased = tmp_path / "leased"
    authoring = _workspace(leased)
    corpus = object()
    result = cascade.capture_candidate(
        task_corpus=corpus,  # type: ignore[arg-type]
        leased=leased,
        task_key=TASK_KEY,
        base_commit=BASE,
        authoring_cid="authoring-cid",
        authoring_returncode=0,
        rollback_applied=None,
    )
    assert settlement["stopped"] == ["authoring-cid"]
    assert settlement["calls"] == [
        {
            "corpus": corpus,
            "cwd": authoring,
            "tier_id": "__programbench_capture__",
            "operation_id": f"programbench-capture-{TASK_KEY}",
            "task_id": TASK_KEY,
            "ext_id": TASK_KEY,
            "expected_base_commit": BASE,
            "max_patch_bytes": 64 * 1024 * 1024,
        }
    ]
    exported = leased / "candidate-tree"
    assert result.tree == exported
    assert result.source.kind == "workspace"
    assert result.refusal is None
    assert sorted(entry.name for entry in exported.iterdir()) == ["compile.sh", "src"]
    assert result.report is not None and result.report.files == 2
    payload = result.to_payload()
    assert payload["source"] == "workspace"
    assert payload["settlement"] == {
        "patch_sha256": "a" * 64,
        "patch_bytes": 10,
        "files_modified": 1,
        "spec_version": 1,
    }
    with pytest.raises(cascade.CaptureSettlementError):
        cascade.capture_candidate(
            task_corpus=corpus,  # type: ignore[arg-type]
            leased=leased,
            task_key=TASK_KEY,
            base_commit=BASE,
            authoring_cid=None,
            authoring_returncode=0,
            rollback_applied=None,
        )


@posix_only
def test_capture_after_a_failed_cascade_uses_the_best_snapshot(
    tmp_path: Path, settlement: dict[str, Any]
) -> None:
    leased = tmp_path / "leased"
    _workspace(leased)
    _best(leased)
    result = cascade.capture_candidate(
        task_corpus=object(),  # type: ignore[arg-type]
        leased=leased,
        task_key=TASK_KEY,
        base_commit=BASE,
        authoring_cid="authoring-cid",
        authoring_returncode=1,
        rollback_applied=True,
    )
    assert result.source.kind == "gate_best"
    assert (leased / "candidate-tree" / "compile.sh").read_text() == "#!/bin/sh\necho best\n"
    assert not (leased / "candidate-tree" / "src").exists()


@posix_only
@pytest.mark.parametrize(
    "change",
    [
        {"remaining_journal_manifests": ["manifest.json"]},
        {"settled": False},
        {"base_commit": "c" * 40},
        {"max_patch_bytes": 1},
        {"tier_id": "other"},
        {"journal_recovery": {"failures": ["x"]}},
        {"workspace_patch_sha256": "nothex"},
        {"tier_run_id": "run"},
    ],
)
def test_capture_refuses_an_unproven_settlement(
    tmp_path: Path, settlement: dict[str, Any], change: dict[str, Any]
) -> None:
    leased = tmp_path / "leased"
    authoring = _workspace(leased)
    settlement["answer"] = _attestation(authoring, **change)
    with pytest.raises(cascade.CaptureSettlementError):
        cascade.capture_candidate(
            task_corpus=object(),  # type: ignore[arg-type]
            leased=leased,
            task_key=TASK_KEY,
            base_commit=BASE,
            authoring_cid=None,
            authoring_returncode=0,
            rollback_applied=None,
        )
    assert not (leased / "candidate-tree").exists()


@posix_only
def test_capture_refuses_a_tampered_digest_and_a_failed_stop(
    tmp_path: Path, settlement: dict[str, Any]
) -> None:
    leased = tmp_path / "leased"
    authoring = _workspace(leased)
    tampered = _attestation(authoring)
    tampered["spec_version"] = 2
    settlement["answer"] = tampered
    with pytest.raises(cascade.CaptureSettlementError):
        cascade.capture_candidate(
            task_corpus=object(),  # type: ignore[arg-type]
            leased=leased,
            task_key=TASK_KEY,
            base_commit=BASE,
            authoring_cid=None,
            authoring_returncode=0,
            rollback_applied=None,
        )
    settlement["answer"] = None
    settlement["stop_error"] = RuntimeError("still running")
    settlement["calls"].clear()
    with pytest.raises(cascade.CaptureSettlementError):
        cascade.capture_candidate(
            task_corpus=object(),  # type: ignore[arg-type]
            leased=leased,
            task_key=TASK_KEY,
            base_commit=BASE,
            authoring_cid="authoring-cid",
            authoring_returncode=0,
            rollback_applied=None,
        )
    assert settlement["calls"] == []


@posix_only
def test_capture_binds_the_single_call_settlement(tmp_path: Path, settlement: dict[str, Any]) -> None:
    leased = tmp_path / "leased"
    authoring = _workspace(leased)
    common = {
        "task_corpus": object(),
        "leased": leased,
        "task_key": TASK_KEY,
        "base_commit": BASE,
        "authoring_cid": None,
        "authoring_returncode": 0,
        "rollback_applied": None,
    }
    with pytest.raises(cascade.CaptureSettlementError):
        cascade.capture_candidate(**common, prior_attestation=None, prior_attestation_required=True)
    changed = _attestation(authoring, workspace_patch_sha256="9" * 64)
    with pytest.raises(cascade.CaptureSettlementError):
        cascade.capture_candidate(**common, prior_attestation=changed)
    same = _attestation(authoring, tier_id=cascade.SINGLE_CALL_TIER_ID)
    result = cascade.capture_candidate(**common, prior_attestation=same, prior_attestation_required=True)
    assert result.tree == leased / "candidate-tree"


@posix_only
def test_capture_returns_a_refused_export(tmp_path: Path, settlement: dict[str, Any]) -> None:
    leased = tmp_path / "leased"
    authoring = _workspace(leased)
    (authoring / "src" / "escape").symlink_to("/etc/passwd")
    result = cascade.capture_candidate(
        task_corpus=object(),  # type: ignore[arg-type]
        leased=leased,
        task_key=TASK_KEY,
        base_commit=BASE,
        authoring_cid=None,
        authoring_returncode=0,
        rollback_applied=None,
    )
    assert result.tree is None and result.report is None
    assert isinstance(result.refusal, tree.TREE_WALK_REFUSALS)
    assert result.refusal_rule == "symlink_absolute"
    assert result.refusal_path == "src/escape"
    assert result.to_payload()["refusal"] == {"rule": "symlink_absolute", "path": "src/escape"}


# ---------- single call ----------


def _task_corpus(tmp_path: Path) -> Corpus:
    path = tmp_path / "task" / "corpus"
    path.mkdir(parents=True)
    corpus = Corpus(path)
    corpus.put_spec(
        Spec(
            version=0,
            parent=None,
            root=None,
            schema_version=1,
            project_context=ProjectContext(
                project="programbench",
                repo_url="https://example.invalid/",
                base_commit="0" * 40,
                branch=None,
                submodule_path=None,
                runners={},
            ),
            execution=None,
            intent="Build ./executable with ./compile.sh.",
            constraints=(),
            done_criteria=(),
            plan_policy=None,
        )
    )
    return corpus


def test_single_call_directive_and_arguments(
    tmp_path: Path, settlement: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = _task_corpus(tmp_path)
    authoring = tmp_path / "leased" / "authoring"
    authoring.mkdir(parents=True)
    clock = FakeClock()
    deadline = TaskDeadline(TaskDeadlineSpec(limit_seconds=21_600), clock=clock)
    clock.now += 21_600 - 4_000
    seen: dict[str, Any] = {}
    marker = tmp_path / "task" / "single_call_started.json"

    def fake_implement(namespace: argparse.Namespace, **kwargs: Any) -> int:
        assert marker.is_file()
        seen["namespace"] = namespace
        seen.update(kwargs)
        return 0

    monkeypatch.setattr(cascade, "run_implement", fake_implement)
    _fake_child_operation.calls = []  # type: ignore[attr-defined]
    monkeypatch.setattr(_outcome, "child_operation", _fake_child_operation)
    result = cascade.run_single_call(
        args=_args(backend_limit_deadline_seconds=99_999.0),
        run_dir=tmp_path / "run",
        task_corpus=corpus,
        authoring_ws=authoring,
        authoring_cid="authoring-cid",
        deadline=deadline,
        task_budget_usd=30.0,
        task_key=TASK_KEY,
        base_commit=BASE,
    )
    assert result.status is None
    assert result.returncode == 0
    assert result.wall_cap_seconds == pytest.approx(4_000.0)
    assert result.attestation is not None
    directive = seen["directive"]
    assert directive.slice_id == "single-call"
    assert directive.files_in_scope == ()
    assert directive.creates_paths == ("compile.sh", "src/")
    assert directive.intent == "Build ./executable with ./compile.sh."
    assert seen["container_id"] == "authoring-cid"
    assert seen["container_workdir"] == "/workspace"
    assert seen["cwd"] == authoring
    assert seen["system_prompt"] == starter_spec.IMPL_SYSTEM_PROMPT
    assert seen["read_call_limit"] == 96
    (allocation,) = seen["development_budget_ledger"].policy.roles
    assert allocation.role == "implementer"
    assert allocation.max_calls == 1
    assert allocation.max_wall_seconds == pytest.approx(4_000.0)
    namespace = seen["namespace"]
    assert namespace.slice_id == "single-call"
    assert namespace.spec == tmp_path / "task" / "corpus"
    assert namespace.budget_usd == 30.0
    assert namespace.backend_limit_deadline_seconds == pytest.approx(4_000.0)
    # As in DeepSWE's single call: a reply cut at the output limit costs a
    # turn of the one call instead of ending it.
    assert namespace.output_limit_continuation is True
    assert _fake_child_operation.calls == [  # type: ignore[attr-defined]
        (f"programbench-single-call-{TASK_KEY}", "implement")
    ]
    (call,) = settlement["calls"]
    assert call["tier_id"] == "__programbench_single_call__"
    assert call["operation_id"] == f"programbench-single-call-{TASK_KEY}"
    assert call["max_patch_bytes"] == 64 * 1024 * 1024
    again = cascade.run_single_call(
        args=_args(),
        run_dir=tmp_path / "run",
        task_corpus=corpus,
        authoring_ws=authoring,
        authoring_cid="authoring-cid",
        deadline=deadline,
        task_budget_usd=30.0,
        task_key=TASK_KEY,
        base_commit=BASE,
    )
    assert again.refused == "single_call_already_started"
    assert again.status == "cascade_error"
    assert len(settlement["calls"]) == 1


def test_single_call_exception_and_unproven_settlement(
    tmp_path: Path, settlement: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = _task_corpus(tmp_path)
    authoring = tmp_path / "leased" / "authoring"
    authoring.mkdir(parents=True)

    def broken(namespace: argparse.Namespace, **kwargs: Any) -> int:
        raise RuntimeError("provider failed")

    monkeypatch.setattr(cascade, "run_implement", broken)
    monkeypatch.setattr(_outcome, "child_operation", _fake_child_operation)
    _fake_child_operation.calls = []  # type: ignore[attr-defined]
    settlement["answer"] = {"settled": False}
    result = cascade.run_single_call(
        args=_args(),
        run_dir=tmp_path / "run",
        task_corpus=corpus,
        authoring_ws=authoring,
        authoring_cid="authoring-cid",
        deadline=TaskDeadline(TaskDeadlineSpec(limit_seconds=21_600), clock=FakeClock()),
        task_budget_usd=30.0,
        task_key=TASK_KEY,
        base_commit=BASE,
    )
    assert result.status == "cascade_error"
    assert result.error is not None and "provider failed" in result.error
    assert result.attestation is None and result.attestation_error


def test_single_call_after_expiry_calls_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus = _task_corpus(tmp_path)
    clock = FakeClock()
    deadline = TaskDeadline(TaskDeadlineSpec(limit_seconds=21_600), clock=clock)
    clock.now += 21_600
    monkeypatch.setattr(cascade, "run_implement", lambda *a, **k: pytest.fail("called"))
    with pytest.raises(TaskDeadlineReached):
        cascade.run_single_call(
            args=_args(),
            run_dir=tmp_path / "run",
            task_corpus=corpus,
            authoring_ws=tmp_path,
            authoring_cid="authoring-cid",
            deadline=deadline,
            task_budget_usd=30.0,
            task_key=TASK_KEY,
            base_commit=BASE,
        )
    assert not (tmp_path / "task" / "single_call_started.json").exists()


def test_the_single_call_scope_covers_a_source_directory_that_does_not_exist_yet(tmp_path: Path) -> None:
    """The one call creates ``src`` and whatever it wants below it. The
    mutation journal lets a slice add a directory only where a scope root
    covers it recursively, and a root that does not exist yet is recursive
    only when it is written with a trailing separator (found by the live
    dry run: the journal refused the new ``src``)."""

    from crucible.workflows import _mutation_journal as journals

    directive = cascade.single_call_directive("Build ./executable with ./compile.sh.")
    assert not (tmp_path / "src").exists()

    roots, recursive = journals._normalize_scope_authority(tmp_path, directive.creates_paths)

    assert roots == ("compile.sh", "src")
    assert recursive == {"src"}


# ---------- the deadline stops the tier walk ----------


class _RecordingHook:
    def __init__(self) -> None:
        self.seen: list[tuple[str, str]] = []

    def __call__(self, checkpoint: Any) -> Any:
        self.seen.append((checkpoint.kind, checkpoint.operation_id))
        return None if checkpoint.kind == "tier" else {"example.product": {"final": True}}


def _walk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, cancel_in_first_tier: bool) -> tuple[int, list[Any], _RecordingHook]:
    from crucible.workflows import architect as arch

    from .test_workflows_architect_costs import (
        _install_architect_stubs,
        _make_corpus,
        _three_tier_dag,
    )

    # The Architect stubs are protocol doubles, not a Git workspace: the
    # plan-provenance binding is replaced as the Architect cost tests do.
    monkeypatch.setattr(arch, "plan_contract_fingerprint", lambda *_a, **_k: "sha256:" + "a" * 64)
    monkeypatch.setattr(
        arch, "bind_plan_contract", lambda corpus, staged_spec, *, fingerprint: staged_spec
    )
    corpus = _make_corpus(tmp_path)
    calls = _install_architect_stubs(
        monkeypatch, dag=_three_tier_dag(), plan_cost=0.0, tier_costs=[0.0, 0.0, 0.0]
    )
    event = threading.Event()
    stub = arch.run_tier

    def tier(**kwargs: Any) -> int:
        if cancel_in_first_tier:
            event.set()
        return stub(**kwargs)

    monkeypatch.setattr(arch, "run_tier", tier)
    inner = _RecordingHook()
    rc = arch.run_architect(
        planner_count=1,
        spec=Path(corpus.spec_dir),
        cwd=str(tmp_path),
        stop_after_tier=1,
        skip_validate=True,
        checkpoint_hook=cascade.DeadlineCheckpointHook(inner, event),
    )
    from .test_workflows_architect_costs import _architect_summary

    return rc, [calls, _architect_summary(corpus)], inner


def test_a_tier_checkpoint_after_the_deadline_stops_every_later_tier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rc, (calls, summary), inner = _walk(tmp_path, monkeypatch, cancel_in_first_tier=True)

    assert rc == 1
    # The tier that ran is still attested; the next tier never starts.
    assert len(calls) == 1
    assert inner.seen == [("tier", "tier-0"), ("final", "architect-final")]
    assert summary["status"] == "checkpoint_failed"
    (error,) = summary["checkpoint_extensions"]["checkpoint_errors"]
    assert error["kind"] == "tier" and error["error_kind"] == "TaskDeadlineCheckpointStop"


def test_the_deadline_hook_is_invisible_while_time_is_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rc, (calls, summary), inner = _walk(tmp_path, monkeypatch, cancel_in_first_tier=False)

    assert rc == 0
    assert len(calls) == 2
    assert inner.seen == [("tier", "tier-0"), ("tier", "tier-1"), ("final", "architect-final")]
    assert "checkpoint_errors" not in summary["checkpoint_extensions"]


def test_the_deadline_hook_delegates_first_and_passes_the_final_result_through() -> None:
    event = threading.Event()
    event.set()
    inner = _RecordingHook()
    hook = cascade.DeadlineCheckpointHook(inner, event)
    tier = SimpleNamespace(kind="tier", operation_id="tier-0")
    final = SimpleNamespace(kind="final", operation_id="architect-final")

    with pytest.raises(cascade.TaskDeadlineCheckpointStop):
        hook(tier)
    assert hook(final) == {"example.product": {"final": True}}
    assert inner.seen == [("tier", "tier-0"), ("final", "architect-final")]
