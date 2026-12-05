# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A plan competition with a recovered server-error call.

The call is admitted by the exact recovered server-error policy only, and
only when the call ledger admits it (its run owns a budget ledger). The
winner is then published with its accounting still reported incomplete, and
every budget check compares the worst case.
"""

from __future__ import annotations

from dataclasses import replace
import json

from assay import (
    BackendExecutionEvent,
    UsageCostBoundSegment,
    UsageCostBounds,
    UsagePricingEvidence,
)
import pytest

from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import (
    EXACT_COST_BOUND_POLICY,
    SERVER_ERROR_BOUND_POLICY,
)
from crucible.backends.pricing import ModelPricing
from crucible.common.cost import CostAccumulator
from crucible.rubrics import load
from crucible.workflows import architect, plan
from crucible.workflows import _plan_competition as competition

from tests.test_plan_competition import (
    COMPLETE,
    Pool,
    _cite_own_file,
    _payload,
    _repo,
    _reply,
    _reviewed,
    _send_back,
    _split,
)


MODEL = "competition-model"
ROW = ModelPricing(input_per_mtok=2.0, output_per_mtok=10.0)


@pytest.fixture(autouse=True)
def _price_row(monkeypatch):
    def lookup(model):
        if model != MODEL:
            raise ValueError("no price row")
        return ROW

    monkeypatch.setattr(seb, "pricing_for_model", lookup)


def _as_recovered_server_error(result, *, output_limit=1000):
    """The served reply after one lost 503 attempt, as the adapter books it."""

    (served,) = result.pricing_evidence.segments
    upper = seb.request_upper_bound_usd(
        ROW, input_bound_tokens=5000, output_limit_tokens=output_limit,
    )
    bounds = UsageCostBounds(
        (
            UsageCostBoundSegment(0, 0, 0, 0, 0.0, upper, SERVER_ERROR_BOUND_POLICY),
            UsageCostBoundSegment(
                served.input_tokens, served.output_tokens,
                served.cache_creation_tokens, served.cache_read_tokens,
                served.cost_usd, served.cost_usd, EXACT_COST_BOUND_POLICY,
            ),
        ),
        True,
    )
    events = (
        ("request", "single_shot"),
        ("usage", f"server_error_bound:503:5000:{output_limit}"),
        ("retry", "transport"),
        ("request", "single_shot"),
        ("terminal", "complete"),
    )
    return replace(
        result,
        usage=replace(result.usage, cost_bounds=bounds),
        completeness=replace(
            result.completeness, token_usage_complete=False, cost_complete=False,
        ),
        pricing_evidence=UsagePricingEvidence(
            result.pricing_evidence.segments, complete=False,
        ),
        execution_trace=replace(
            result.execution_trace,
            backend="openai_compat",
            requested_model=MODEL,
            events=tuple(
                BackendExecutionEvent(sequence=i, kind=kind, name=name)
                for i, (kind, name) in enumerate(events)
            ),
        ),
    ), upper


class _ServerErrorPool(Pool):
    """One labelled call comes back as a recovered server error."""

    def __init__(self, *, server_error_label, output_limit=1000, **kwargs):
        super().__init__(**kwargs)
        self.server_error_label = server_error_label
        self.output_limit = output_limit
        self.upper = None

    def new_exclusive(self, role, *, log_dir, cwd, toolset=None, **kwargs):
        backend = super().new_exclusive(
            role, log_dir=log_dir, cwd=cwd, toolset=toolset, **kwargs,
        )
        if backend.label == self.server_error_label:
            invoke = backend.invoke

            def recovered(invocation):
                result, self.upper = _as_recovered_server_error(
                    invoke(invocation), output_limit=self.output_limit,
                )
                return result

            backend.invoke = recovered
        return backend


def _run(tmp_path, *, admission, server_error_label, output_limit=1000, **kwargs):
    workspace, root, corpus, spec = _repo(tmp_path)
    pool = _ServerErrorPool(
        server_error_label=server_error_label, output_limit=output_limit, **kwargs,
    )
    ledger = CostAccumulator(server_error_admission=admission)
    before = ledger.to_dict()
    outcome = competition.run_plan_competition(
        spec,
        pool=pool,
        corpus=corpus,
        cwd=str(root),
        run_dir=corpus.spec_dir / "runs/competition",
        planner_role="plan_planner",
        critic_role="plan_critic",
        judge_role="plan_judge",
        critic_rubric=load("plan_critic"),
        judge_rubric=load("plan_judge"),
        budget_usd=10,
        enable_source_tools=True,
        wrap_backend=lambda role, backend, _tools: plan._CompletedPlanCallBackend(
            backend, role=role, costs=ledger
        ),
        call_ledger=ledger,
        cancel_event=pool.cancel_event,
    )
    report = json.loads(
        (corpus.spec_dir / "runs/competition/plan_competition.json").read_text()
    )
    return pool, ledger, before, outcome, report


_CORRECTED = {
    "draft_edit": {"plan_1": _cite_own_file},
    "correct": {"plan_1": _reply(_payload("plan_1"))},
}


def test_a_recovered_server_error_correction_publishes_the_winner(tmp_path):
    pool, ledger, before, outcome, report = _run(
        tmp_path, admission=True, server_error_label="plan_1_correction", **_CORRECTED,
    )

    assert pool.upper is not None
    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert report["status"] == "accepted"
    rows = {row["id"]: row for row in report["candidates"]}
    assert rows["plan_1"]["correction"]["status"] == "corrected"
    # The accounting is still reported incomplete, never as complete.
    assert report["accounting_complete"] is False
    assert outcome.execution_completeness.cost_complete is False
    assert outcome.pricing_evidence is not None
    assert outcome.pricing_evidence.complete is False
    assert ledger.server_error_budget_covered is True
    # The published outcome reconciles with the workflow's call ledger.
    architect._require_plan_outcome_pricing_reconciliation(
        outcome=outcome, usage_before=before, planning_usage=ledger,
        role="competition",
    )


def test_without_admission_the_same_correction_stops_the_competition(tmp_path):
    pool, _, _, outcome, report = _run(
        tmp_path, admission=False, server_error_label="plan_1_correction", **_CORRECTED,
    )

    assert not outcome.accepted
    assert outcome.status == "budget_accounting_incomplete", report
    rows = {row["id"]: row for row in report["candidates"]}
    assert rows["plan_1"]["correction"]["status"] == "accounting_incomplete"
    assert not _reviewed(pool, "plan_2")


def test_a_correction_whose_worst_case_exceeds_its_share_ends_on_budget(tmp_path):
    # Each draft's correction share of a 10 USD competition is 0.25 USD; the
    # observed 0.02 fits, the lost attempt's bound (about 0.3) does not.
    pool, _, _, outcome, report = _run(
        tmp_path, admission=True, server_error_label="plan_1_correction",
        output_limit=30_000, **_CORRECTED,
    )

    assert pool.upper > 0.25
    rows = {row["id"]: row for row in report["candidates"]}
    assert rows["plan_1"]["correction"]["status"] == "budget_exhausted"
    assert not _labels_reviewed(pool, "plan_1_corrected")
    assert outcome.accepted, (outcome.status, outcome.reason, report)


def _labels_reviewed(pool, label):
    return _reviewed(pool, label)


def test_the_published_winner_is_dropped_when_the_worst_case_exceeds_the_budget(
    tmp_path, monkeypatch,
):
    # The draft-correction cap is lifted here so that only the final
    # comparison with the whole budget can see the worst case.
    monkeypatch.setattr(
        competition, "accounting_budget_debit", lambda result, policy: 0.0,
    )
    _, _, _, outcome, report = _run(
        tmp_path, admission=True, server_error_label="plan_1_correction",
        output_limit=1_000_000, **_CORRECTED,
    )

    assert not outcome.accepted
    assert outcome.status in {"budget_exhausted", "budget_accounting_incomplete"}, report
    assert report["status"] == outcome.status


def test_an_unadmitted_call_beside_an_admitted_one_still_stops(tmp_path):
    _, _, _, outcome, report = _run(
        tmp_path, admission=True, server_error_label="plan_1_correction",
        draft_edit={"plan_1": _cite_own_file, "plan_2": _cite_own_file},
        correct={
            "plan_1": _reply(_payload("plan_1")),
            "plan_2": _reply(
                _payload("plan_2"), complete=replace(COMPLETE, cost_complete=False),
            ),
        },
    )

    assert not outcome.accepted
    assert outcome.status == "budget_accounting_incomplete", report


def test_a_recovered_server_error_in_a_candidate_review_publishes_the_winner(tmp_path):
    pool, ledger, before, outcome, report = _run(
        tmp_path, admission=True, server_error_label="plan_1_critic",
    )

    assert pool.upper is not None
    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert report["accounting_complete"] is False
    architect._require_plan_outcome_pricing_reconciliation(
        outcome=outcome, usage_before=before, planning_usage=ledger,
        role="competition",
    )


def test_a_recovered_server_error_in_the_comparison_publishes_the_winner(tmp_path):
    pool, ledger, before, outcome, report = _run(
        tmp_path, admission=True, server_error_label="comparison",
    )

    assert pool.upper is not None
    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert report["accounting_complete"] is False


@pytest.mark.parametrize("label", ["plan_1_critic", "comparison"])
def test_without_admission_a_review_or_comparison_server_error_publishes_nothing(
    tmp_path, label,
):
    _, _, _, outcome, report = _run(tmp_path, admission=False, server_error_label=label)

    assert not outcome.accepted, report


@pytest.mark.parametrize("admission", [True, False])
def test_reviews_get_the_admission_only_when_the_call_ledger_admits(
    tmp_path, monkeypatch, admission,
):
    handed: list = []
    run_plan = plan.run_plan

    def _run_plan_noted(*args, **kwargs):
        handed.append(kwargs.get("server_error_admission"))
        return run_plan(*args, **kwargs)

    monkeypatch.setattr(plan, "run_plan", _run_plan_noted)
    _run(tmp_path, admission=admission, server_error_label="plan_1_critic")

    assert handed
    assert set(handed) == ({True} if admission else {None})


@pytest.mark.parametrize("admission", [True, False])
def test_a_recovered_server_error_in_a_draft(tmp_path, admission):
    pool, _, _, outcome, report = _run(
        tmp_path, admission=admission, server_error_label="plan_2",
    )

    assert pool.upper is not None
    assert outcome.accepted is admission, (outcome.status, outcome.reason, report)
    if not admission:
        assert outcome.status == "budget_accounting_incomplete"


@pytest.mark.parametrize(
    "label", ["synthesis_critic", "synthesis_revision", "synthesis_revised_critic"],
)
def test_a_recovered_server_error_in_the_synthesis_review_or_its_revision(
    tmp_path, monkeypatch, label,
):
    _send_back(monkeypatch, ["synthesis_judge"])
    pool, ledger, before, outcome, report = _run(
        tmp_path, admission=True, server_error_label=label,
        synthesis=True, revise={"synthesis": _reply(_split("combined"))},
    )

    assert pool.upper is not None
    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert report["accounting_complete"] is False
    architect._require_plan_outcome_pricing_reconciliation(
        outcome=outcome, usage_before=before, planning_usage=ledger,
        role="competition",
    )
