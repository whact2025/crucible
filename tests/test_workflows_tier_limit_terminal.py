# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A build-feedback retry that ends on a typed limit keeps the gated prior.

In a single-slice benchmark tier the prior version of a step that went
through its gate is the restorable seed a fully priced budget terminal
already keeps. A build-feedback retry that ends on its turn limit, its
consecutive-read limit or the call's cumulative wall keeps that same prior
when nothing else is unknown: the call's accounting is complete and priced,
or for the wall its only gap is the recorded and admitted bound of the
request left unanswered; the tier's accounting holds no other gap; and the
run's budget ledger is not revoked and holds no recovered server error or
lost request; and the run is not under the diagnostic cost policy. The
retry's own writes are restored and authorize nothing; the
kept prior keeps its red gate class and is set aside for the attack phase;
the remaining retry is not run.

Every other ending restores the whole step as before: a spent rate-limit
allowance, any other transport stop, cancellation, content rejection, a scope
escape, an unclear completion disposition, other debt of any kind, a
multi-step tier, and a tier outside benchmark mode.
"""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    ContentRejected,
    ExecutionCompleteness,
    ExternalCancellation,
    InvocationResult,
    MaxTurnsExceeded,
    Message,
    Usage,
    UsagePricingEvidence,
    UsagePricingSegment,
)
from assay.types.invocation import TransportError
import pytest

from crucible.backends import call_wall_bound as cwb
from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import CALL_WALL_BOUND_POLICY
from crucible.common.policies import BreachPolicy, ReviewPolicy
from crucible.workflows import tier as tier_workflow

from tests.test_call_wall_admission import _ledger, _wall_call, _wall_ending
from tests.test_call_wall_bound import MODEL as WALL_MODEL
from tests.test_call_wall_bound import ROW as WALL_ROW
from tests.test_call_wall_bound import _upper, wall_result
from tests.test_server_error_bound import MODEL as SRV_MODEL
from tests.test_server_error_bound import ROW as SRV_ROW
from tests.test_server_error_bound import srv_result
from tests.transport_loss_play import transport_loss_play

_LIMIT_KEY = "build_retry_limit_terminal_restoration"
_LIMIT_LIST = "build_retry_limit_terminal_restorations"
_BUDGET_LIST = "build_retry_budget_terminal_restorations"


@pytest.fixture(autouse=True)
def _price_rows(monkeypatch):
    rows = {WALL_MODEL: WALL_ROW, SRV_MODEL: SRV_ROW}

    def lookup(model):
        if model not in rows:
            raise ValueError("no price row")
        return rows[model]

    monkeypatch.setattr(cwb, "pricing_for_model", lookup)
    monkeypatch.setattr(seb, "pricing_for_model", lookup)


# --- the endings of the build retry ----------------------------------------


def _complete(stop_reason, error, *, transcript=(), terminal=None):
    """A call that ended on ``stop_reason`` with complete priced accounting."""

    return InvocationResult(
        final_message="",
        transcript=transcript,
        usage=Usage(input_tokens=10, output_tokens=2, cost_usd=0.001),
        stop_reason=stop_reason,
        error=error,
        completeness=ExecutionCompleteness(
            token_usage_complete=True, cost_complete=True,
            terminal_complete=True, trace_complete=True,
        ),
        execution_trace=BackendExecutionTrace(
            backend="openai_compat", requested_model=WALL_MODEL,
            events=(
                BackendExecutionEvent(sequence=0, kind="request", name="tool_round_1_attempt_1"),
                BackendExecutionEvent(sequence=1, kind="usage", name="complete"),
                BackendExecutionEvent(sequence=2, kind="terminal", name=terminal or stop_reason),
            ),
        ),
        pricing_evidence=UsagePricingEvidence(
            (UsagePricingSegment(10, 2, 0, 0, 0.001),), complete=True,
        ),
    )


def _turn_limit():
    return _complete("max_turns", MaxTurnsExceeded(turns_used=3, turns_limit=3))


def _read_limit():
    return _complete(
        "tool_budget_exhausted", MaxTurnsExceeded(turns_used=2, turns_limit=3),
    )


def _wall_with_nothing_unknown():
    """The wall between requests, every served request priced."""

    return _complete(
        "timeout",
        TransportError(message="exhausted its cumulative wall deadline", retriable=False),
    )


def _spent_rate_limit():
    return _complete(
        "error",
        TransportError(http_status=429, message="rate limit", retriable=False),
    )


def _status_error():
    return _complete(
        "error", TransportError(http_status=401, message="unauthorized", retriable=False),
    )


def _context_limit():
    return _complete(
        "context_limit", TransportError(message="context window", retriable=False),
    )


def _cancelled():
    return _complete(
        "cancelled", ExternalCancellation(cause="close", message="closed", retriable=True),
    )


def _content_rejected():
    return _complete("content_rejected", ContentRejected(message="declined"))


def _wall_without_a_bound():
    wall = _wall_call()
    return replace(wall, usage=replace(wall.usage, cost_bounds=None))


def _turn_limit_with_a_gap():
    ending = _turn_limit()
    return replace(
        ending,
        completeness=replace(ending.completeness, token_usage_complete=False, cost_complete=False),
        pricing_evidence=replace(ending.pricing_evidence, complete=False),
    )


def _blocked_turn_limit():
    """A turn-limit ending whose last message reports the implementer blocked."""

    return _complete(
        "max_turns",
        MaxTurnsExceeded(turns_used=3, turns_limit=3),
        transcript=(Message(role="assistant", content="BLOCKED: cannot go on"),),
    )


# --- the tier ----------------------------------------------------------------


def _exact() -> InvocationResult:
    return InvocationResult(
        final_message="done",
        transcript=(),
        usage=Usage(input_tokens=10, output_tokens=2, cost_usd=0.001),
        stop_reason="end_turn",
        completeness=ExecutionCompleteness(
            token_usage_complete=True, cost_complete=True,
            terminal_complete=True, trace_complete=True,
        ),
        execution_trace=BackendExecutionTrace(
            backend="openai_compat", requested_model=WALL_MODEL,
            events=(BackendExecutionEvent(sequence=0, kind="terminal", name="end_turn"),),
        ),
        pricing_evidence=UsagePricingEvidence(
            (UsagePricingSegment(10, 2, 0, 0, 0.001),), complete=True,
        ),
    )


def _as_is(base, ending):  # noqa: ARG001 - the ending replaces the call whole
    return ending


class _Calls:
    """Each call writes the step's file; ``plan`` gives each call's result.

    ``plan`` maps a 1-based call number to a result, or to a callable taking
    the repository and returning one (to act during the call); every other
    call is exactly priced and ends normally. Calls after ``step_calls`` write
    the next step's file.
    """

    name = "stub-build-retry-limit"

    def __init__(self, repo: Path, plan, *, model=WALL_MODEL, step_calls=2, merge=_wall_ending):
        self.repo = repo
        self.plan = dict(plan)
        self.model = model
        self.step_calls = step_calls
        self.merge = merge
        self.calls = 0

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        pass

    def close(self) -> None:
        pass

    def invoke(self, invocation) -> InvocationResult:  # noqa: ARG002
        self.calls += 1
        index = 0 if self.calls <= self.step_calls else 1
        self.repo.joinpath(f"file_{index}.py").write_text(f"# implementation {self.calls}\n")
        ending = self.plan.get(self.calls)
        if ending is None:
            return _exact()
        if callable(ending):
            ending = ending(self.repo)
        return self.merge(_exact(), ending)


def _gate_red(monkeypatch, reds=1):
    calls = {"n": 0}

    from tests.test_workflows_tier_empty_diff_retry import (
        _failed_gate_outcome,
        _successful_gate_outcome,
    )

    def _gate(*args, **kwargs):  # noqa: ARG001
        calls["n"] += 1
        red = calls["n"] <= reds
        outcome = (
            _failed_gate_outcome("verify_failed") if red else _successful_gate_outcome()
        )
        tier_workflow._build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="test_limit_terminal_gate_stub",
            succeeded=not red,
        )
        return outcome

    monkeypatch.setattr(tier_workflow._build_verify, "build_and_verify", _gate)
    return calls


def _observe_seed(repo, seeds):
    def _breach(argv, **kwargs):  # noqa: ARG001
        seeds.append(repo.joinpath("file_0.py").read_text())
        from crucible.workflows import _mutation_journal

        parent = _mutation_journal._require_live_parent_transaction(  # noqa: SLF001
            argv[argv.index("--parent-mutation-transaction-id") + 1]
        )
        tier_workflow._build_verify._settle_no_process_writer_epoch(
            _mutation_journal.live_writer_epoch_family(parent),
            phase="test_limit_terminal_breach_observation",
            succeeded=False,
        )
        raise RuntimeError("stop after observing the kept seed")

    return _breach


def _run(
    tmp_path,
    monkeypatch,
    plan,
    *,
    slice_count=1,
    ledger="admitting",
    extra_parameters=None,
    reds=1,
    budget_usd=1.0,
    model=WALL_MODEL,
    step_calls=2,
    merge=_wall_ending,
):
    from tests.test_workflows_tier_budget_terminal import _setup, _tier_documents

    repo, spec_dir, _ = _setup(tmp_path, monkeypatch, slice_count=slice_count)
    backend = _Calls(repo, plan, model=model, step_calls=step_calls, merge=merge)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *args, **kwargs: backend,
    )
    gate = _gate_red(monkeypatch, reds)
    seeds: list[str] = []
    monkeypatch.setattr(tier_workflow.breach_workflow, "main", _observe_seed(repo, seeds))
    if ledger == "admitting":
        ledger = _ledger(True)
    from crucible.workflows.tier import run_tier

    rc = run_tier(
        spec=spec_dir,
        tier_id="t0",
        cwd=str(repo),
        budget_usd=budget_usd,
        skip_build_verify=False,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        breach_policy=BreachPolicy(enabled=True, max_rounds=1),
        review_policy=ReviewPolicy(rubrics=()),
        build_retries=2,
        extra_parameters=(
            {"deepswe_metadata": {}} if extra_parameters is None else extra_parameters
        ),
        development_budget_ledger=ledger,
    )
    summary, result = _tier_documents(spec_dir)
    return rc, summary, result, backend, gate, repo, seeds, spec_dir


def _events(spec_dir, status):
    from tests.test_workflows_tier_budget_terminal import _tier_run_dir

    path = _tier_run_dir(spec_dir) / "events.jsonl"
    return [
        event
        for event in map(json.loads, path.read_text(encoding="utf-8").splitlines())
        if event.get("status") == status
    ]


def _evidence(spec_dir, ref):
    from assay.corpus.store import Corpus

    return json.loads(Corpus(spec_dir).get_artifact(ref))


def _assert_kept(rc, summary, result, backend, gate, repo, seeds, spec_dir, cause):
    assert rc != 0
    # The first version went through its gate; the retry ended on the limit;
    # the remaining retry was not run.
    assert backend.calls == 2
    assert gate["n"] == 1
    # The kept prior is the attack phase's seed: the first version's bytes.
    assert seeds == ["# implementation 1\n"]
    assert result["status"] == "breach_exception"
    phase = summary["phase_1_slices"][0]
    # It keeps its red gate class and is never reported passing.
    assert phase["classification"] == "verify_failed"
    assert _BUDGET_LIST not in summary
    (record,) = summary[_LIMIT_LIST]
    assert record["limit_cause"] == cause
    assert record["retry_attempt"] == 1
    assert record["gate_classification"] == "verify_failed"
    assert record["restored_to_prior_checkpoint"] is True
    assert record["terminal_bytes_authorized"] is False
    assert record["terminal_diff_ref"] != record["prior_diff_ref"]
    (event,) = _events(spec_dir, "build_retry_limit_terminal_restored")
    assert event == {
        "phase": 1,
        "slice_id": "s0",
        "status": "build_retry_limit_terminal_restored",
        "retry_attempt": 1,
        "limit_cause": cause,
        "evidence_ref": record["evidence_ref"],
    }
    evidence = _evidence(spec_dir, record["evidence_ref"])
    assert evidence["schema_version"] == (
        "crucible.tier.build-retry-limit-terminal-restoration.v1"
    )
    assert evidence["limit_cause"] == cause
    assert evidence["restored_to_prior_checkpoint"] is True
    assert evidence["terminal_bytes_authorized"] is False
    assert evidence["prior"]["diff_ref"] == record["prior_diff_ref"]
    assert evidence["terminal"]["diff_ref"] == record["terminal_diff_ref"]
    return evidence


def _assert_not_kept(summary, seeds):
    assert _LIMIT_LIST not in summary
    assert seeds == []


# --- kept: the three typed causes --------------------------------------------


def test_a_build_retry_on_its_turn_limit_keeps_the_gated_prior(tmp_path, monkeypatch):
    run = _run(tmp_path, monkeypatch, {2: _turn_limit()})
    evidence = _assert_kept(*run, cause="turn_limit")
    assert evidence["terminal"]["classification"] == "hard_fail_max_turns"
    assert evidence["terminal"]["stop_reason"] == "max_turns"
    assert evidence["terminal"]["accounting_debt"] == []
    assert "cost_bounds" not in evidence


def test_a_build_retry_on_its_read_limit_keeps_the_gated_prior(tmp_path, monkeypatch):
    run = _run(tmp_path, monkeypatch, {2: _read_limit()})
    evidence = _assert_kept(*run, cause="read_limit")
    assert evidence["terminal"]["stop_reason"] == "tool_budget_exhausted"


def test_a_build_retry_on_the_wall_with_nothing_unknown_keeps_the_gated_prior(
    tmp_path, monkeypatch,
):
    run = _run(tmp_path, monkeypatch, {2: _wall_with_nothing_unknown()})
    evidence = _assert_kept(*run, cause="call_wall")
    assert evidence["terminal"]["classification"] == "hard_fail_transport"
    assert evidence["terminal"]["stop_reason"] == "timeout"
    assert "cost_bounds" not in evidence


def test_a_build_retry_on_the_wall_with_its_admitted_bound_keeps_the_gated_prior(
    tmp_path, monkeypatch,
):
    run = _run(tmp_path, monkeypatch, {2: _wall_call()})
    evidence = _assert_kept(*run, cause="call_wall")
    assert evidence["terminal"]["accounting_debt"] == ["token_usage_complete", "cost_complete"]
    bounds = evidence["cost_bounds"]
    assert bounds["segments"][-1]["policy"] == CALL_WALL_BOUND_POLICY
    assert evidence["call_wall_bound_usd"] == pytest.approx(_upper())
    costs = run[1]["costs"]
    # The bound is never known usage: it stays apart, at its upper end.
    assert costs["accounting_debt"] is True
    assert costs["call_wall_cost_bound"]["covered"] is True


def test_a_turn_limit_retry_after_an_admitted_main_call_wall_keeps_the_prior(
    tmp_path, monkeypatch,
):
    # The main call ends on the wall with its admitted bound and gets its one
    # recovery; the recovery's version is gated red; the build retry ends on
    # its turn limit. The tier's only gap is the admitted bound.
    rc, summary, result, backend, gate, repo, seeds, spec_dir = _run(
        tmp_path, monkeypatch, {1: _wall_call(), 3: _turn_limit()}, step_calls=3,
    )
    assert backend.calls == 3
    assert gate["n"] == 1
    assert seeds == ["# implementation 2\n"]
    (record,) = summary[_LIMIT_LIST]
    assert record["limit_cause"] == "turn_limit"
    assert summary["costs"]["call_wall_cost_bound"]["covered"] is True


def test_without_a_ledger_a_turn_limit_retry_is_kept(tmp_path, monkeypatch):
    run = _run(tmp_path, monkeypatch, {2: _turn_limit()}, ledger=None)
    _assert_kept(*run, cause="turn_limit")


# --- not kept: today's paths -------------------------------------------------


@pytest.mark.parametrize(
    ("ending", "status"),
    [
        (_spent_rate_limit, "all_slices_transport_failed"),
        (_status_error, "all_slices_transport_failed"),
        (_context_limit, "all_slices_transport_failed"),
        (_cancelled, None),
        (_content_rejected, None),
        (_blocked_turn_limit, None),
    ],
    ids=[
        "spent-rate-limit-allowance", "status-error", "context-limit",
        "cancellation", "content-rejection", "unclear-disposition",
    ],
)
def test_every_other_ending_restores_the_whole_step(tmp_path, monkeypatch, ending, status):
    # Each ending is the retry's whole result, its transcript included.
    rc, summary, result, backend, gate, repo, seeds, _ = _run(
        tmp_path, monkeypatch, {2: ending()}, merge=_as_is,
    )
    assert rc != 0
    assert backend.calls == 2
    _assert_not_kept(summary, seeds)
    assert not repo.joinpath("file_0.py").exists()
    if status is not None:
        assert result["status"] == summary["status"] == status


def test_a_retry_with_a_scope_escape_is_not_kept(tmp_path, monkeypatch):
    def _escape(repo):
        repo.joinpath("outside.py").write_text("# outside the step\n")
        return _turn_limit()

    rc, summary, _result, _backend, _gate, repo, seeds, _ = _run(
        tmp_path, monkeypatch, {2: _escape},
    )
    assert rc != 0
    _assert_not_kept(summary, seeds)
    assert not repo.joinpath("file_0.py").exists()


@pytest.mark.parametrize(
    ("ending", "status"),
    [
        (_wall_without_a_bound, "incomplete_accounting"),
        (_turn_limit_with_a_gap, "incomplete_accounting"),
    ],
    ids=["wall-without-a-bound", "turn-limit-with-a-gap"],
)
def test_a_gap_in_the_call_restores_the_whole_step(tmp_path, monkeypatch, ending, status):
    rc, summary, result, _backend, _gate, repo, seeds, _ = _run(
        tmp_path, monkeypatch, {2: ending()},
    )
    assert rc != 0
    _assert_not_kept(summary, seeds)
    assert not repo.joinpath("file_0.py").exists()
    assert result["status"] == summary["status"] == status


def test_a_wall_bound_that_does_not_replay_restores_the_whole_step(tmp_path, monkeypatch):
    refused = replace(
        wall_result(upper_scale=0.5),
        error=TransportError(message="wall", retriable=False),
    )
    rc, summary, result, _backend, _gate, repo, seeds, _ = _run(
        tmp_path, monkeypatch, {2: refused},
    )
    assert rc != 0
    _assert_not_kept(summary, seeds)
    assert not repo.joinpath("file_0.py").exists()
    assert result["status"] == summary["status"] == "incomplete_accounting"


def _srv_call(_repo=None):
    return srv_result()


def _lost_request_call(_repo=None):
    return transport_loss_play(model=SRV_MODEL)


@pytest.mark.parametrize("other", [_srv_call, _lost_request_call], ids=["server-error", "lost-request"])
@pytest.mark.parametrize(
    ("ending", "status"),
    [(_turn_limit, None), (_wall_call, "all_slices_transport_failed")],
    ids=["turn-limit", "bounded-wall"],
)
def test_another_bound_in_the_tier_restores_the_whole_step(
    tmp_path, monkeypatch, other, ending, status,
):
    # The main call holds another bound (admitted), the first retry's version
    # is gated red, and the second retry ends on a limit.
    rc, summary, result, backend, gate, repo, seeds, _ = _run(
        tmp_path, monkeypatch, {1: other(), 3: ending()},
        reds=2, step_calls=3, model=SRV_MODEL, merge=_as_is,
    )
    assert rc != 0
    assert backend.calls == 3
    assert gate["n"] == 2
    assert summary["costs"]["server_error_cost_bound"]["covered"] is True
    _assert_not_kept(summary, seeds)
    assert not repo.joinpath("file_0.py").exists()
    if status is not None:
        assert result["status"] == summary["status"] == status


@pytest.mark.parametrize("other", [_srv_call, _lost_request_call], ids=["server-error", "lost-request"])
def test_another_bound_on_the_run_ledger_alone_restores_the_whole_step(
    tmp_path, monkeypatch, other,
):
    from types import SimpleNamespace

    from assay import Invocation

    ledger = _ledger(True)
    ledger.wrap(
        "implementer",
        SimpleNamespace(name="openai_compat", model=SRV_MODEL, invoke=lambda _i: other()),
    ).invoke(Invocation(system="s", user="u", tools=None, max_turns=1, budget_usd=0.05))
    before = ledger.to_summary()
    assert before["authority_revoked"] is False
    assert before["server_error_lost_attempts"] == 1

    rc, summary, _result, backend, _gate, repo, seeds, _ = _run(
        tmp_path, monkeypatch, {2: _turn_limit()}, ledger=ledger,
    )
    assert rc != 0
    assert backend.calls == 2
    # The tier's own accounting is complete: only the ledger holds the bound.
    assert "server_error_cost_bound" not in summary["costs"]
    _assert_not_kept(summary, seeds)
    assert not repo.joinpath("file_0.py").exists()


@pytest.mark.parametrize(
    "shape",
    [
        {"classification": "hard_fail_max_turns", "stop_reason": "max_turns"},
        {"classification": "hard_fail_max_turns", "stop_reason": "tool_budget_exhausted"},
        {"classification": "hard_fail_transport", "stop_reason": "timeout"},
    ],
    ids=["turn-limit", "read-limit", "wall"],
)
def test_a_revoked_or_indebted_run_ledger_types_no_limit(tmp_path, shape):
    from tests.test_call_wall_admission import _settle
    from tests.test_workflows_tier_budget_terminal import _limit_record
    from crucible.common.cost import CostAccumulator

    record = _limit_record(tmp_path, **shape)
    costs = CostAccumulator(max_cost_usd=1.0)
    costs.record(
        role="implementer",
        usage=Usage(input_tokens=10, output_tokens=2, cost_usd=0.001),
        backend_name="stub",
        model="stub-model",
        pricing_evidence=UsagePricingEvidence(
            (UsagePricingSegment(10, 2, 0, 0, 0.001),), complete=True,
        ),
    )
    cause = tier_workflow._build_retry_limit_cause(record, costs, ledger=_ledger(True))
    assert cause is not None

    revoked = _ledger(True)
    _settle(revoked, replace(
        wall_result(upper_scale=0.5),
        error=TransportError(message="wall", retriable=False),
    ))
    assert revoked.authority_revoked is True
    assert tier_workflow._build_retry_limit_cause(record, costs, ledger=revoked) is None

    from types import SimpleNamespace

    from assay import Invocation

    indebted = _ledger(True)
    lost = transport_loss_play(model=SRV_MODEL)
    indebted.wrap(
        "implementer",
        SimpleNamespace(name="openai_compat", model=SRV_MODEL, invoke=lambda _i: lost),
    ).invoke(Invocation(system="s", user="u", tools=None, max_turns=1, budget_usd=0.05))
    assert indebted.authority_revoked is False
    assert indebted.to_summary()["server_error_lost_attempts"] == 1
    assert tier_workflow._build_retry_limit_cause(record, costs, ledger=indebted) is None


@pytest.mark.parametrize(
    "shape",
    [
        {"classification": "hard_fail_max_turns", "stop_reason": "max_turns"},
        {"classification": "hard_fail_max_turns", "stop_reason": "tool_budget_exhausted"},
        {"classification": "hard_fail_transport", "stop_reason": "timeout"},
    ],
    ids=["turn-limit", "read-limit", "wall"],
)
def test_a_run_under_the_diagnostic_cost_policy_types_no_limit(tmp_path, shape):
    # The diagnostic policy covers a call's debt without revoking the ledger
    # or counting it as a lost attempt, so neither shows that debt: a run
    # under that policy never keeps a prior on a limit.
    from tests.test_call_wall_admission import _ledger_policy, _settle
    from tests.test_diagnostic_cost_bounds import bounded_usage
    from tests.test_workflows_tier_budget_terminal import _limit_record
    from crucible.backends.cost_bounds import DIAGNOSTIC_COST_POLICY
    from crucible.common.cost import CostAccumulator
    from crucible.workflows._development_budget import DevelopmentBudgetLedger

    def _priced(**kwargs):
        costs = CostAccumulator(max_cost_usd=1.0, **kwargs)
        costs.record(
            role="implementer",
            usage=Usage(input_tokens=10, output_tokens=2, cost_usd=0.001),
            backend_name="stub",
            model="stub-model",
            pricing_evidence=UsagePricingEvidence(
                (UsagePricingSegment(10, 2, 0, 0, 0.001),), complete=True,
            ),
        )
        return costs

    record = _limit_record(tmp_path, **shape)
    costs = _priced()
    assert tier_workflow._build_retry_limit_cause(record, costs, ledger=_ledger(True)) is not None

    ledger = DevelopmentBudgetLedger(
        _ledger_policy(), diagnostic_cost_policy=DIAGNOSTIC_COST_POLICY,
    )
    covered = InvocationResult(
        final_message="",
        transcript=(),
        usage=bounded_usage(),
        stop_reason="end_turn",
        error=None,
        completeness=ExecutionCompleteness(
            token_usage_complete=False, cost_complete=False,
            terminal_complete=True, trace_complete=True,
        ),
        execution_trace=BackendExecutionTrace(
            backend="openai_compat", requested_model=WALL_MODEL,
            events=(
                BackendExecutionEvent(sequence=0, kind="request", name="request_1"),
                BackendExecutionEvent(sequence=1, kind="usage", name="incomplete"),
                BackendExecutionEvent(sequence=2, kind="terminal", name="end_turn"),
            ),
        ),
    )
    summary = _settle(ledger, covered, role="architect_planner")
    assert summary["authority_revoked"] is False
    assert not summary.get("server_error_lost_attempts")
    assert summary["roles"]["architect_planner"]["accounting_debt"] is True
    assert tier_workflow._build_retry_limit_cause(record, costs, ledger=ledger) is None

    diagnostic_costs = _priced(diagnostic_cost_policy=DIAGNOSTIC_COST_POLICY)
    assert not tier_workflow.accounting_blocks_paid_work(diagnostic_costs)
    assert tier_workflow._build_retry_limit_cause(
        record, diagnostic_costs, ledger=None,
    ) is None


@pytest.mark.parametrize(
    "ending", [_turn_limit, _wall_call], ids=["turn-limit", "bounded-wall"],
)
def test_in_a_two_step_tier_nothing_is_kept(tmp_path, monkeypatch, ending):
    rc, summary, _result, backend, _gate, repo, seeds, _ = _run(
        tmp_path, monkeypatch, {2: ending()}, slice_count=2,
    )
    assert rc != 0
    _assert_not_kept(summary, seeds)
    assert not repo.joinpath("file_0.py").exists()


def test_outside_benchmark_mode_nothing_is_kept(tmp_path, monkeypatch):
    rc, summary, _result, backend, _gate, repo, seeds, _ = _run(
        tmp_path, monkeypatch, {2: _turn_limit()}, extra_parameters={},
    )
    assert rc != 0
    assert backend.calls == 2
    _assert_not_kept(summary, seeds)
    assert not repo.joinpath("file_0.py").exists()


# --- after the keep ----------------------------------------------------------


def test_a_bound_over_the_cap_is_kept_then_ends_the_tier_on_budget(tmp_path, monkeypatch):
    budget = 2 * 0.001 + _upper() / 2
    rc, summary, result, backend, _gate, repo, seeds, spec_dir = _run(
        tmp_path, monkeypatch, {2: _wall_call()}, budget_usd=budget,
    )
    assert rc != 0
    assert backend.calls == 2
    (record,) = summary[_LIMIT_LIST]
    assert record["limit_cause"] == "call_wall"
    # The post-step budget check ends the tier before the step is set aside.
    assert result["status"] == summary["status"] == "budget_exhausted"
    assert seeds == []
    assert summary["costs"]["remaining_usd"] == 0.0


def test_a_workspace_that_no_longer_matches_the_prior_stops_the_tier(tmp_path, monkeypatch):
    from crucible.workflows import _mutation_journal

    armed = {"on": False, "fired": 0}
    real = _mutation_journal.WorkspaceMutationJournal.restore

    def _restore_then_write(self, *args, **kwargs):
        value = real(self, *args, **kwargs)
        if armed["on"]:
            # A write between the retry's restore and the check of the prior.
            armed["on"] = False
            armed["fired"] += 1
            Path(tmp_path / "repo" / "file_0.py").write_text("# changed after restore\n")
        return value

    def _arm_then_turn_limit(_repo):
        armed["on"] = True
        return _turn_limit()

    monkeypatch.setattr(
        _mutation_journal.WorkspaceMutationJournal, "restore", _restore_then_write,
    )
    with pytest.raises(_mutation_journal.MutationJournalError) as raised:
        _run(tmp_path, monkeypatch, {2: _arm_then_turn_limit})
    assert "limit-terminal restoration did not reproduce" in str(raised.value)
    assert armed["fired"] == 1
