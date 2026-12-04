# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A recovered server-error bound in the benchmark rows and the single-call arm.

A task whose only accounting gap is a recovered server error is graded, keeps
``cost_incomplete`` false, reports its cost as a range with the count of lost
attempts, and is not rankable. The lifecycle validator admits exactly those
marks; the sweep and its resume debit the worst case. The single-call arm
books the bound the same way when its run owns a budget ledger.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

from assay.corpus.runs import RunResult
from assay.corpus.store import Corpus
import pytest

from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import SERVER_ERROR_BOUND_POLICY
from crucible.common.cost import CostAccumulator
from crucible.workflows import deepswe as wf
from crucible.workflows._run import open_run_with_capture

from tests import test_workflows_deepswe as deepswe_tests
from tests.test_server_error_bound import MODEL, ROW, srv_result
from tests.test_workflows_deepswe import (
    _FIXTURE_WHITELIST,
    _child_costs,
    _lifecycle_summary,
    _prepare_parent_run,
    _real_writer_single_call,
    _run_cascade_with_reward_artifact,
    _v11_reward,
)


@pytest.fixture(autouse=True)
def _price_row(monkeypatch):
    def lookup(model):
        if model != MODEL:
            raise ValueError("no price row")
        return ROW

    monkeypatch.setattr(seb, "pricing_for_model", lookup)


def _srv_costs(*, exact_first: bool = True, unexplained: bool = False) -> dict:
    """A child cost summary whose incomplete call is a recovered server error.

    The raw flags stay as the source records them (``rollup_incomplete`` and
    ``pricing_rollup_incomplete`` true); only the bound explains them.
    """

    from assay import Usage, UsagePricingEvidence, UsagePricingSegment

    accumulator = CostAccumulator(server_error_admission=True)
    if exact_first:
        accumulator.record(
            role="planner",
            usage=Usage(100, 10, 0.25),
            backend_name="openai_compat",
            model=MODEL,
            pricing_evidence=UsagePricingEvidence(
                (UsagePricingSegment(100, 10, 0, 0, 0.25),), complete=True,
            ),
        )
    result = srv_result()
    accumulator.record(
        role="architect_critic",
        usage=result.usage,
        backend_name="openai_compat",
        model=MODEL,
        pricing_evidence=result.pricing_evidence,
    )
    if unexplained:
        accumulator.record(
            role="architect_judge",
            usage=Usage(5, 5, 0.01),
            backend_name="openai_compat",
            model=MODEL,
            pricing_evidence=UsagePricingEvidence(
                (UsagePricingSegment(5, 5, 0, 0, 0.01),), complete=False,
            ),
        )
    costs = accumulator.to_dict()
    costs["rollup_incomplete"] = True
    costs["pricing_rollup_incomplete"] = True
    return costs


def _excess() -> float:
    return seb.request_upper_bound_usd(
        ROW, input_bound_tokens=5000, output_limit_tokens=1000,
    )


def _srv_row(summary_costs: dict | None = None, **overrides) -> dict:
    costs = _srv_costs() if summary_costs is None else summary_costs
    summary = _lifecycle_summary("task", "ext")
    summary["cost_usd"] = costs["total_usd"]
    summary["architect_costs"] = costs
    summary.update(wf._server_error_row_fields(costs, summary["cost_usd"]))
    summary.update(overrides)
    return summary


# ----------------------------------------------------------------------
# Row fields and the rollup
# ----------------------------------------------------------------------


def test_row_fields_report_the_range_and_the_count():
    costs = _srv_costs()

    fields = wf._server_error_row_fields(costs, costs["total_usd"])

    assert fields == {
        "cost_bound_policy": SERVER_ERROR_BOUND_POLICY,
        "cost_upper_bound_usd": pytest.approx(costs["total_usd"] + _excess()),
        "server_error_lost_attempts": 1,
        "rankable": False,
    }
    assert wf._server_error_row_fields(
        _srv_costs(unexplained=True), costs["total_usd"],
    ) is None


def test_rollup_books_the_bound_into_an_admitting_ledger_only():
    costs = _srv_costs()
    admitting = CostAccumulator(server_error_admission=True)
    closed = CostAccumulator()

    total = wf._rollup_architect_cost(admitting, costs, task_id="task")
    wf._rollup_architect_cost(closed, costs, task_id="task")

    assert total == pytest.approx(costs["total_usd"])
    assert admitting.total_cost_usd == pytest.approx(total)
    assert admitting.budget_cost_usd == pytest.approx(total + _excess())
    assert admitting.to_dict()["unloaded_refs"] == 0
    assert admitting.server_error_budget_covered is True
    # A ledger that does not admit the bound books the call as debt.
    assert closed.to_dict()["rollup_incomplete"] is True
    assert closed.budget_cost_usd == pytest.approx(total)


def test_rollup_of_an_unexplained_summary_keeps_its_unloaded_ref():
    accumulator = CostAccumulator(server_error_admission=True)

    wf._rollup_architect_cost(
        accumulator, _srv_costs(unexplained=True), task_id="task",
    )

    assert accumulator.to_dict()["unloaded_refs"] == 1
    assert accumulator.server_error_budget_covered is False


# ----------------------------------------------------------------------
# The lifecycle row, its validator and checkpoint reuse
# ----------------------------------------------------------------------


def test_lifecycle_row_carries_the_range_and_validates():
    summary = _srv_row()

    record = wf._lifecycle_record(summary)
    validated = wf._validate_lifecycle_record(record, line_number=1)

    assert validated["cost_bound_policy"] == SERVER_ERROR_BOUND_POLICY
    assert validated["server_error_lost_attempts"] == 1
    assert validated["cost_upper_bound_usd"] == pytest.approx(
        summary["cost_usd"] + _excess(),
    )
    assert validated["rankable"] is False
    assert validated["cost_incomplete"] is False
    assert validated["status_policy"] == "reusable"


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({"diagnostic_only": True}, id="beside-diagnostic-only"),
        pytest.param({"promotable": False}, id="beside-promotable"),
        pytest.param({"rankable": True}, id="rankable"),
        pytest.param({"server_error_lost_attempts": 0}, id="no-lost-attempt"),
        pytest.param({"server_error_lost_attempts": True}, id="bool-count"),
        pytest.param({"cost_upper_bound_usd": 0.0}, id="upper-below-cost"),
        pytest.param({"cost_bound_policy": "other-policy"}, id="other-policy"),
        pytest.param({"cost_incomplete": True}, id="cost-incomplete"),
        pytest.param({"rankable": None}, id="no-rankable"),
    ],
)
def test_validator_rejects_contradictory_server_error_marks(change):
    record = wf._lifecycle_record(_srv_row())
    record.update(change)

    with pytest.raises(ValueError):
        wf._validate_lifecycle_record(record, line_number=1)


def test_validator_recomputes_the_range_from_the_architect_costs():
    record = wf._lifecycle_record(_srv_row())
    record["cost_upper_bound_usd"] = record["cost_upper_bound_usd"] + 1.0

    with pytest.raises(ValueError, match="server-error cost range"):
        wf._validate_lifecycle_record(record, line_number=1)


def test_validator_rejects_a_bare_rankable_mark():
    record = wf._lifecycle_record(_lifecycle_summary("task", "ext"))
    record["rankable"] = False

    with pytest.raises(ValueError, match="diagnostic lifecycle authority"):
        wf._validate_lifecycle_record(record, line_number=1)


def test_a_graded_server_error_row_is_reused_and_restores_its_worst_case():
    """Checkpoint reuse: a rescued graded row is reused like any graded row."""

    record = wf._validate_lifecycle_record(
        wf._lifecycle_record(_srv_row()), line_number=1,
    )
    args = SimpleNamespace(rerun=False, rerun_status=[])

    assert wf._checkpoint_is_reusable(record, args=args) is True
    sweep = CostAccumulator(server_error_admission=True)
    wf._restore_checkpoint_cost(sweep, record, task_id="task")
    assert sweep.total_cost_usd == pytest.approx(record["cost_usd"])
    assert sweep.budget_cost_usd == pytest.approx(record["cost_upper_bound_usd"])


def test_a_row_without_a_call_ledger_restores_its_range():
    summary = _srv_row()
    summary.pop("architect_costs")
    summary["server_error_lost_attempts"] = 2
    record = wf._validate_lifecycle_record(
        wf._lifecycle_record(summary), line_number=1,
    )
    sweep = CostAccumulator(server_error_admission=True)

    wf._restore_checkpoint_cost(sweep, record, task_id="task")

    assert sweep.total_cost_usd == pytest.approx(record["cost_usd"])
    assert sweep.budget_cost_usd == pytest.approx(record["cost_upper_bound_usd"])
    assert sweep.to_dict()["server_error_cost_bound"]["lost_attempts"] == 2


def test_rankability_invariant_is_unchanged_for_a_server_error_bound():
    from crucible.backends.limits import (
        InvocationLimitObservedUsage,
        InvocationLimitTerminal,
    )

    from tests.test_backend_limits import _diagnostic_resolution

    result = srv_result()
    observed = InvocationLimitObservedUsage(
        input_tokens=result.usage.input_tokens,
        output_tokens=result.usage.output_tokens,
        cache_creation_tokens=0,
        cache_read_tokens=0,
        cost_usd=result.usage.cost_usd,
        token_usage_complete=False,
        cost_complete=False,
        terminal_complete=True,
        trace_complete=True,
    )
    for rankable in (True, False):
        with pytest.raises(ValueError):
            InvocationLimitTerminal(
                resolution=_diagnostic_resolution(),
                physical_attempts=1,
                elapsed_seconds=0.0,
                terminal_reason="end_turn",
                overshoots=(),
                rankable=rankable,
                observed_usage=observed,
                cost_bounds=result.usage.cost_bounds,
            )


# ----------------------------------------------------------------------
# A graded cascade task and the sweep
# ----------------------------------------------------------------------


def _publish_srv_architect(spec_dir: Path, *, cost_usd: float, **_kwargs) -> int:
    del cost_usd
    costs = _srv_costs()
    corpus = Corpus(spec_dir)
    with open_run_with_capture(corpus, "architect") as handle:
        handle.write_summary({
            "status": "complete",
            "authoritative_spent_usd": costs["total_usd"],
            "costs": costs,
        })
        handle.finalize(RunResult(status="complete", cost_usd=costs["total_usd"]))
    return 0


def test_a_cascade_task_rescued_by_a_bound_is_graded_and_not_rankable(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(
        deepswe_tests, "_publish_architect_child", _publish_srv_architect,
    )

    summary, corpus = _run_cascade_with_reward_artifact(
        tmp_path,
        monkeypatch,
        whitelist=_FIXTURE_WHITELIST,
        artifact="reward.json",
        payload=json.dumps(
            _v11_reward(f2p_passed=2, f2p_total=2, p2p_passed=3, p2p_total=3)
        ),
    )

    assert summary["status"] == "resolved"
    assert summary["cost_incomplete"] is False
    assert summary["rankable"] is False
    assert summary["server_error_lost_attempts"] == 1
    assert summary["cost_upper_bound_usd"] == pytest.approx(
        summary["cost_usd"] + _excess(),
    )
    measurement = corpus.get_measurement(summary["hidden_verifier_measurement_ref"])
    assert measurement.values["reward"] == 1.0
    assert measurement.values["rankable"] == 0.0
    record = wf._validate_lifecycle_record(wf._lifecycle_record(summary), line_number=1)
    assert record["status_policy"] == "reusable"


def _sweep_with_rows(tmp_path, monkeypatch, *, budget: str):
    manifest = deepswe_tests._build_corpus(tmp_path)
    ns = wf._parse_args([
        "--spec", str(tmp_path / "s"),
        "--dataset", str(manifest),
        "--implement",
        "--budget-usd", budget,
        "--budget-usd-per-instance", budget,
    ])

    def _task(inst, *, cost, child_budget_usd, **kwargs):
        costs = _srv_costs()
        total = wf._rollup_architect_cost(cost, costs, task_id=inst.task_id)
        return {
            "task_id": inst.task_id,
            "ext_id": inst.ext_id,
            "status": "resolved",
            "cost_usd": total,
            "cost_incomplete": False,
            **wf._server_error_row_fields(costs, total),
        }

    monkeypatch.setattr(wf, "_run_task_cascade", _task)
    rc = wf._implement_serial(wf._load_and_filter(ns), args=ns)
    run_dir = next((tmp_path / "s" / "runs").iterdir())
    return rc, json.loads((run_dir / "summary.json").read_text())


def test_sweep_budget_counts_the_worst_case(tmp_path, monkeypatch):
    lower = _srv_costs()["total_usd"]
    # Observed spend stays under the budget; only the bound crosses it.
    budget = lower + _excess() / 2

    rc, summary = _sweep_with_rows(tmp_path, monkeypatch, budget=repr(budget))

    assert rc == 1
    assert summary["halt_reason"] == "aggregate_budget_exceeded"
    assert summary["cost_total_usd"] == pytest.approx(lower)
    assert summary["cost_total_usd"] < budget
    assert summary["cost_upper_bound_usd"] == pytest.approx(lower + _excess())
    assert summary["server_error_lost_attempts"] == 1
    assert summary["budget_remaining_usd"] == 0.0


# ----------------------------------------------------------------------
# The single-call arm
# ----------------------------------------------------------------------


class _BoundedSingleCallBackend:
    """One scoped edit, then a served reply after one recovered server error."""

    name = "openai_compat"
    model = MODEL

    def __init__(self, *, upper_scale: float = 1.0, repo: Path | None = None) -> None:
        self.upper_scale = upper_scale
        self.repo = repo
        self.toolset = None
        self.calls = 0

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        self.toolset = toolset

    def close(self) -> None:
        pass

    def invoke(self, invocation):
        assert self.toolset is not None
        self.calls += 1
        # The single-call candidate holds ``pkg/mod.py``; the implement
        # fixture repository holds ``allowed.py``.
        path = "pkg/mod.py" if self.repo is None else "allowed.py"
        before = b"before\n" if self.repo is None else (self.repo / path).read_bytes()
        written = self.toolset.dispatch("write_source", {
            "file_path": path,
            "content": "after\n",
            "expected_sha256": hashlib.sha256(before).hexdigest(),
        })
        assert written.startswith("OK:"), written
        return srv_result(upper_scale=self.upper_scale)


def test_single_call_covered_server_error_is_graded_with_its_range(
    tmp_path, monkeypatch,
):
    backend = _BoundedSingleCallBackend()
    ns, inst, fixture = _real_writer_single_call(tmp_path, monkeypatch, backend)
    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    cost = CostAccumulator(server_error_admission=True)

    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=cost)

    assert backend.calls == 1
    assert fixture.verifier_calls == 1
    assert summary["status"] == "resolved"
    assert summary["single_call_classification"] == "success"
    child = _child_costs(summary)
    assert child["accounting_debt"] is True
    assert child["server_error_cost_bound"]["covered"] is True
    assert summary["cost_incomplete"] is False
    assert summary["rankable"] is False
    assert summary["server_error_lost_attempts"] == 1
    assert summary["cost_upper_bound_usd"] == pytest.approx(
        summary["cost_usd"] + _excess(),
    )
    assert cost.budget_cost_usd == pytest.approx(summary["cost_upper_bound_usd"])
    record = wf._validate_lifecycle_record(wf._lifecycle_record(summary), line_number=1)
    assert record["status_policy"] == "reusable"
    assert record["rankable"] is False


def test_single_call_bound_that_does_not_replay_stays_incomplete(
    tmp_path, monkeypatch,
):
    backend = _BoundedSingleCallBackend(upper_scale=0.5)
    ns, inst, _fixture = _real_writer_single_call(tmp_path, monkeypatch, backend)
    run_dir = _prepare_parent_run(tmp_path / "s" / "runs" / "rd")
    cost = CostAccumulator(server_error_admission=True)

    summary = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=cost)

    assert summary["cost_incomplete"] is True
    assert "cost_bound_policy" not in summary
    assert summary.get("single_call_classification") != "success"


# ----------------------------------------------------------------------
# The implement workflow (the single-call arm's writer)
# ----------------------------------------------------------------------


class _ReplayedLedger:
    """Stands in for a budget ledger that already replayed every call."""

    def require_role(self, role):
        pass

    def wrap(self, role, backend):
        return backend

    def role_dispatch_capacity(self, role, *, requested_cost_usd=None):
        return float("inf") if requested_cost_usd is None else requested_cost_usd

    def role_protected_tail_usd(self, role):
        return 0.0


def _run_implement(tmp_path, monkeypatch, *, ledger, upper_scale=1.0, unbounded=False):
    from dataclasses import replace

    from tests.test_workflows_implement_transaction import (
        _entry_args,
        _plan_less_directive,
        _plan_less_setup,
    )
    from crucible.workflows import implement as implement_workflow

    repo, corpus = _plan_less_setup(tmp_path)
    backend = _BoundedSingleCallBackend(upper_scale=upper_scale, repo=repo)
    if unbounded:
        original = backend.invoke

        def _invoke(invocation):
            result = original(invocation)
            return replace(result, usage=replace(result.usage, cost_bounds=None))

        backend.invoke = _invoke
    (repo / "pkg" / "mod.py").write_text("before\n")
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    monkeypatch.chdir(tmp_path)
    rc = implement_workflow.run_implement(
        _entry_args(corpus, slice_id="single-call"),
        cwd=repo,
        directive=_plan_less_directive(),
        development_budget_ledger=ledger,
    )
    run_dir = next(
        path for path in (corpus.spec_dir / "runs").iterdir()
        if "_implement_" in path.name
    )
    return rc, json.loads((run_dir / "summary.json").read_text())


def test_implement_admits_a_bound_its_ledger_replayed(tmp_path, monkeypatch):
    rc, summary = _run_implement(tmp_path, monkeypatch, ledger=_ReplayedLedger())

    assert rc == 0
    assert summary["classification"].startswith("success")
    costs = summary["costs"]
    assert costs["accounting_debt"] is True
    assert costs["server_error_cost_bound"]["covered"] is True
    assert costs["server_error_cost_bound"]["lost_attempts"] == 1
    assert costs["remaining_usd"] == pytest.approx(
        5.0 - costs["server_error_cost_bound"]["cost_upper_usd"], abs=1e-6,
    )


@pytest.mark.parametrize(
    ("ledger", "unbounded"),
    [
        pytest.param(False, False, id="no-ledger"),
        pytest.param(True, True, id="no-bound"),
    ],
)
def test_implement_without_admission_or_bound_stays_incomplete(
    tmp_path, monkeypatch, ledger, unbounded,
):
    rc, summary = _run_implement(
        tmp_path,
        monkeypatch,
        ledger=_ReplayedLedger() if ledger else None,
        unbounded=unbounded,
    )

    assert rc == 1
    assert summary["classification"] == "hard_fail_incomplete_evidence"
    assert summary["costs"]["remaining_usd"] == 0.0
    assert summary["costs"].get("server_error_cost_bound", {}).get("covered") is not True

