# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A plan competition with a recovered server-error call.

The call is admitted by the exact recovered server-error policy only, and
only when the call ledger admits it (its run owns a budget ledger). The
winner is then published with its accounting still reported incomplete, and
every budget check compares the worst case.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import replace
import json

from assay import (
    BackendExecutionEvent,
    LifecycleEvent,
    UsageCostBoundSegment,
    UsageCostBounds,
    UsagePricingEvidence,
)
from assay.corpus.store import Corpus
import pytest

from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import (
    EXACT_COST_BOUND_POLICY,
    SERVER_ERROR_BOUND_POLICY,
)
from crucible.backends.pricing import ModelPricing
from crucible.common.cost import CostAccumulator
from crucible.rubrics import load
from crucible.workflows import architect, deepswe, plan
from crucible.workflows import _plan_competition as competition
from crucible.workflows._benchmark_planning import (
    BenchmarkPlanningPolicy,
    benchmark_plan_matches_policy,
    bind_benchmark_planning_policy,
)

from tests.test_benchmark_planning_budget import _development_policy, _tier_boundary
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


def _run(
    tmp_path, *, admission, server_error_label, output_limit=1000, options=None,
    **kwargs,
):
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
        **(options or {}),
    )
    report = json.loads(
        (corpus.spec_dir / "runs/competition/plan_competition.json").read_text()
    )
    return pool, ledger, before, outcome, report


_CORRECTED = {
    "draft_edit": {"plan_1": _cite_own_file},
    "correct": {"plan_1": _reply(_payload("plan_1"))},
}


def _assert_block(report, pool):
    """The published report names the admitted cause, counted over its calls."""

    block = report["server_error_publication"]
    assert block == {
        "policy": SERVER_ERROR_BOUND_POLICY,
        "admitted_calls": 1,
        "lost_attempts": 1,
        "excess_usd": pytest.approx(pool.upper, rel=1e-12),
        "cost_upper_usd": pytest.approx(report["cost_usd"] + pool.upper, rel=1e-12),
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
    _assert_block(report, pool)
    # Producer and ledger agree on the worst case of the lost attempt.
    assert report["server_error_publication"]["excess_usd"] == pytest.approx(
        ledger.server_error_excess_usd, rel=1e-12,
    )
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
    assert "server_error_publication" not in report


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
    assert "server_error_publication" not in report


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
    assert "server_error_publication" not in report


def test_a_recovered_server_error_in_a_candidate_review_publishes_the_winner(tmp_path):
    pool, ledger, before, outcome, report = _run(
        tmp_path, admission=True, server_error_label="plan_1_critic",
    )

    assert pool.upper is not None
    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert report["accounting_complete"] is False
    _assert_block(report, pool)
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
    _assert_block(report, pool)


@pytest.mark.parametrize("label", ["plan_1_critic", "comparison"])
def test_without_admission_a_review_or_comparison_server_error_publishes_nothing(
    tmp_path, label,
):
    _, _, _, outcome, report = _run(tmp_path, admission=False, server_error_label=label)

    assert not outcome.accepted, report
    assert "server_error_publication" not in report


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
        assert "server_error_publication" not in report
    else:
        _assert_block(report, pool)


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
    _assert_block(report, pool)
    architect._require_plan_outcome_pricing_reconciliation(
        outcome=outcome, usage_before=before, planning_usage=ledger,
        role="competition",
    )


def test_a_competition_without_a_server_error_writes_no_block(tmp_path):
    pool, _, _, outcome, report = _run(
        tmp_path, admission=True, server_error_label="no_such_call",
    )

    assert pool.upper is None
    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert report["accounting_complete"] is True
    assert "server_error_publication" not in report


def _corpus_of(tmp_path):
    return Corpus(tmp_path / "workspace/.crucible/specs/project/goal")


def _strip_block(corpus, outcome):
    """The same published outcome with the block removed from its report."""

    event_ref = outcome.spec.lifecycle_event_refs[-1]
    event = corpus.get_record(event_ref, as_type=LifecycleEvent)
    binding = json.loads(event.reason)
    report = json.loads(corpus.get_artifact(binding["report_ref"]))
    report.pop("server_error_publication", None)
    report_ref = corpus.put_artifact(
        json.dumps(report, sort_keys=True, separators=(",", ":")).encode("utf-8"),
        kind="plan_competitions",
    )
    stripped = corpus.put_record(
        replace(event, reason=json.dumps(
            {**binding, "report_ref": str(report_ref)}, sort_keys=True,
        )),
        kind="lifecycle_events",
    )
    return replace(outcome, spec=replace(
        outcome.spec,
        lifecycle_event_refs=(*outcome.spec.lifecycle_event_refs[:-1], stripped),
    ))


@pytest.mark.parametrize("label", ["plan_1_critic", "comparison"])
def test_the_published_report_binds_as_a_benchmark_plan(tmp_path, label):
    _, _, _, outcome, report = _run(tmp_path, admission=True, server_error_label=label)
    corpus = _corpus_of(tmp_path)
    base = corpus.latest_spec()
    policy = BenchmarkPlanningPolicy()

    assert outcome.accepted and report["accounting_complete"] is False
    bound = bind_benchmark_planning_policy(corpus, outcome.spec, policy)
    assert len(bound.lifecycle_event_refs) == len(outcome.spec.lifecycle_event_refs) + 1
    assert benchmark_plan_matches_policy(corpus, bound, policy)

    # The same report without its block is refused, as before.
    with pytest.raises(ValueError, match="does not establish this planning policy"):
        bind_benchmark_planning_policy(corpus, _strip_block(corpus, outcome).spec, policy)
    assert corpus.latest_spec() == base


class _LedgerServerErrorPool(_ServerErrorPool):
    """The budget ledger wraps each backend after its recovered server error."""

    def __init__(self, ledger, **kwargs):
        super().__init__(**kwargs)
        self.ledger = ledger

    def new_exclusive(self, role, **kwargs):
        return self.ledger.wrap(role, super().new_exclusive(role, **kwargs))


def _architect_with_a_server_error(tmp_path, monkeypatch, *, strip_block=False):
    _, root, corpus, base = _repo(tmp_path)
    pools = []

    @contextmanager
    def backend_pool(*args, development_budget_ledger=None, **kwargs):
        pool = _LedgerServerErrorPool(
            development_budget_ledger, server_error_label="plan_1_critic",
        )
        pools.append(pool)
        yield pool

    monkeypatch.setattr(architect, "backend_pool", backend_pool)
    if strip_block:
        competition_run = architect.run_plan_competition

        def stripped(spec, **kwargs):
            return _strip_block(kwargs["corpus"], competition_run(spec, **kwargs))

        monkeypatch.setattr(architect, "run_plan_competition", stripped)
    tier_calls = _tier_boundary(monkeypatch, corpus, root)
    policy = BenchmarkPlanningPolicy(execution_fingerprint="sha256:" + "a" * 64)

    def run():
        return architect.run_architect(
            spec=corpus.spec_dir, cwd=str(root), budget_usd=10,
            planning_policy=policy, enable_source_tools=True,
            development_budget_policy=_development_policy(4.0),
        )

    return run, pools, corpus, base, policy, tier_calls


def test_the_architect_commits_a_benchmark_plan_published_under_a_server_error(
    tmp_path, monkeypatch,
):
    # The stop path end to end: the competition, the planning reconciliation,
    # the benchmark binder, the commit with its publication guard, the first
    # tier and the run's cost summary.
    run, pools, corpus, base, policy, tier_calls = _architect_with_a_server_error(
        tmp_path, monkeypatch,
    )

    assert run() == 1
    pool, = pools
    assert pool.upper is not None
    run_dir, = corpus.spec_dir.glob("runs/*_architect_*")
    report = json.loads((run_dir / "plan_competition.json").read_text())
    assert report["status"] == "accepted"
    assert report["accounting_complete"] is False
    _assert_block(report, pool)
    latest = corpus.latest_spec()
    assert latest.version == base.version + 1
    assert benchmark_plan_matches_policy(corpus, latest, policy)
    assert len(tier_calls) == 1
    costs = json.loads((run_dir / "summary.json").read_text())["costs"]
    block = costs["server_error_cost_bound"]
    assert block["covered"] is True
    assert block["lost_attempts"] == 1
    total = deepswe._rollup_architect_cost(
        CostAccumulator(server_error_admission=True), costs, task_id="task",
    )
    row = deepswe._server_error_row_fields(costs, total)
    assert row["server_error_lost_attempts"] == 1
    assert row["rankable"] is False


def test_the_architect_refuses_the_same_plan_when_its_report_has_no_block(
    tmp_path, monkeypatch,
):
    run, pools, corpus, base, _, tier_calls = _architect_with_a_server_error(
        tmp_path, monkeypatch, strip_block=True,
    )

    with pytest.raises(ValueError, match="does not establish this planning policy"):
        run()
    pool, = pools
    assert pool.upper is not None
    assert corpus.latest_spec() == base
    assert tier_calls == []


def test_the_probe_records_leave_the_server_error_block_and_its_binding_alone(
    tmp_path,
):
    from tests.test_plan_competition import _new_test, _probe

    fake, engine = _probe(trips={})
    _, _, _, outcome, report = _run(
        tmp_path,
        admission=True,
        server_error_label="plan_1_critic",
        draft_edit={"plan_1": _new_test("tests/ci/test_plan_1.py")},
        options={"test_path_probe": engine},
    )
    corpus = _corpus_of(tmp_path)
    policy = BenchmarkPlanningPolicy()

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert fake.calls == [("probe", ("tests/ci/test_plan_1.py",))]
    assert report["test_path_probe"]["reviews"]["plan_1"]["verdict"] == "clean"
    # The block is the one a run without a probe writes, counted the same way.
    assert set(report["server_error_publication"]) == {
        "policy", "admitted_calls", "lost_attempts", "excess_usd", "cost_upper_usd",
    }
    assert report["server_error_publication"]["admitted_calls"] == 1
    assert report["server_error_publication"]["lost_attempts"] == 1
    # The binder's recount accepts the published report, probe records and all.
    bound = bind_benchmark_planning_policy(corpus, outcome.spec, policy)
    assert benchmark_plan_matches_policy(corpus, bound, policy)
