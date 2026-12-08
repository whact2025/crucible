# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A competition that ends without a plan tells a ruling from a lost call.

``plan_competition_inconclusive`` is kept when a ruling ended the run: the
comparison answered, or every candidate that existed was refused by the size
limit, the decoder, a deterministic gate or its reviewers. It is also kept
when the records do not prove that a lost call ended the run. A run that lost
a call while a candidate had no ruling against it, or in which no planner
returned a draft, reports the status single-track planning gives that loss.
A draft whose review ended without a ruling is left out of the comparison and
the others are compared; when no plan results and nothing ruled against that
draft, its loss names the run. Each test shows both sides of one such line: the kept status first, the named
loss last.
"""

from __future__ import annotations

import itertools
import json
import threading
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    BackendPolicy,
    BudgetExhausted,
    ContentRejected,
    Evidence,
    ExternalCancellation,
    Finding,
    IncompleteEvidence,
    Invocation,
    InvocationResult,
    LifecycleEvent,
    MaxTurnsExceeded,
    Message,
    TransportError,
    Usage,
    UsagePricingEvidence,
    UsagePricingSegment,
    Verdict,
)
from assay.primitives.plan import _serialize_tier_dag

from crucible.backends.openai_compat import OpenAIBackend
from crucible.common.cost import CostAccumulator
from crucible.rubrics import load
from crucible.workflows import _outcome, _plan_selection, architect, plan
from crucible.workflows import _plan_competition as competition
from crucible.workflows._plan_validation import build_pre_review_candidate_validator
from tests import test_plan_competition as harness
from tests.test_backends_openai_compat import _StubToolSet, _stub_response, _tool_call


KEPT = "plan_competition_inconclusive"
NO_CANDIDATE = "no independently reviewed candidate was selected"
ABSTAINED = "comparison selected no acceptable plan"
SELECTOR_LOST = "selector review failed"
SELECTOR_UNACCOUNTED = "selector accounting is incomplete"
BUNDLE_REFUSED = "candidate evidence is invalid: "
LEFT_OUT = "; left out of the comparison without a review ruling: "

DRAFTS = ("plan_1", "plan_2", "plan_3")
CRITICS = tuple(f"{name}_critic" for name in DRAFTS)
JUDGES = tuple(f"{name}_judge" for name in DRAFTS)
# The fixture finishes its three drafts in reverse order.
DRAFT_CALLS = ["plan_3", "plan_2", "plan_1"]
REVIEW_CALLS = [label for name in DRAFTS for label in (f"{name}_critic", f"{name}_judge")]

TRANSPORT = TransportError(message="connection reset")
TRANSPORT_FINAL = TransportError(message="refused for good", retriable=False)
TURNS = MaxTurnsExceeded(turns_used=6, turns_limit=5, message="turn limit")
CONTENT = ContentRejected(message="refused")
BUDGET = BudgetExhausted(spent_usd=0.01, limit_usd=0.01, message="ceiling")
EVIDENCE = IncompleteEvidence(missing=("promotion_evidence",), message="evidence")

# One byte above the size limit of a draft reply.
OVERSIZE = "x" * (1024 * 1024 + 1)

ABSTAIN = {
    "mode": "none",
    "selected_id": None,
    "selected_digest": None,
    "synthesized_dag": None,
}


# --- scripted faults: each takes the fixture's result and returns another ----


def _lost(error=TRANSPORT):
    """A typed backend error with complete evidence and no reply."""
    return lambda result: replace(
        result, final_message="", transcript=(), stop_reason="error", error=error
    )


def _says(text):
    return lambda result: replace(result, final_message=text)


def _citing_a_missing_file(plan_json):
    """The same plan with a citation the deterministic gate refuses."""
    payload = json.loads(plan_json)
    payload["tiers"][0]["slices"][0]["directive"]["read_only_references"] = [
        {
            "reference_id": "phantom",
            "path": "missing_source.py",
            "sha256": "sha256:" + "0" * 64,
            "start_line": 1,
            "end_line": 1,
        }
    ]
    return payload


def _cites_a_missing_file(result):
    """A parseable draft that is refused before any review."""
    return replace(
        result, final_message=json.dumps(_citing_a_missing_file(result.final_message))
    )


def _raises(_result):
    raise ConnectionError("socket closed")


def _each(labels, fault):
    return dict.fromkeys(labels, fault)


def _script(patch, faults, rulings, comparison, rule_set_refuses=None):
    """Script the fixture for one run.

    ``faults`` maps a backend label to a fault. ``rulings`` maps a reviewer
    label to the decision its parsed verdict is given, with a model-sourced
    finding, so the verdict is a ruling and not a control-plane failure.
    ``comparison`` is what the comparison reviewer answers. ``rule_set_refuses``
    names the draft the competition's own rule-set recheck refuses.
    """
    reply = harness.Backend.invoke

    def invoke(backend, invocation):
        result = reply(backend, invocation)
        fault = faults.get(backend.label)
        return result if fault is None else fault(result)

    patch.setattr(harness.Backend, "invoke", invoke)

    review = plan.strict_review

    def ruled(artifact, *args, **kwargs):
        verdict = review(artifact, *args, **kwargs)
        label = getattr(kwargs.get("backend"), "label", None)
        decision = rulings.get(label)
        if decision is None:
            return verdict
        return replace(
            verdict,
            decision=decision,
            reasoning=f"{label} ruled {decision}",
            findings=(
                Finding(
                    id=f"{label}_{decision}",
                    severity="High",
                    category="other",
                    evidence=(
                        Evidence(
                            kind="source_quote",
                            location="json:$.tiers[0]",
                            excerpt="implement the thing",
                        ),
                    ),
                    suggested_action="fixture ruling",
                    source="llm",
                    criterion_id="intent_coverage",
                ),
            ),
        )

    patch.setattr(plan, "strict_review", ruled)

    if comparison is not None:
        selector = harness.ComparisonBackend
        patch.setattr(
            harness, "ComparisonBackend", lambda _changes: selector(comparison)
        )

    if rule_set_refuses is not None:
        validate = competition.validate
        refused = harness._dag(rule_set_refuses)

        def recheck(spec, **kwargs):
            verdict = validate(spec, **kwargs)
            if (
                kwargs["ruleset"].name != "competition_candidate"
                or spec.tier_dag != refused
            ):
                return verdict
            return replace(
                verdict,
                decision="reject",
                findings=(
                    Finding(
                        id="fixture_rule_set_refusal",
                        severity="High",
                        category="other",
                        evidence=(
                            Evidence(
                                kind="source_reference_validation",
                                location="tiers[0]",
                                excerpt="the complete rule set refuses this draft",
                            ),
                        ),
                        suggested_action="fixture refusal",
                        source="deterministic",
                    ),
                ),
            )

        patch.setattr(competition, "validate", recheck)


def _terminal_class(status):
    return _outcome.classify_terminal_status(status).value


def _compete(
    tmp_path,
    monkeypatch,
    *,
    faults=None,
    rulings=None,
    comparison=None,
    rule_set_refuses=None,
    pool=None,
    corrections=0,
    **pool_kwargs,
):
    """Run one three-planner competition on a fresh fixture project.

    Most scenarios run without the correction round (``corrections=0``): their
    spend pins fill the shares a run without it has.
    """
    _workspace, root, corpus, spec = harness._repo(tmp_path)
    pool = pool or harness.Pool(**pool_kwargs)
    run_dir = corpus.spec_dir / "runs/competition"
    with monkeypatch.context() as patch:
        _script(patch, faults or {}, rulings or {}, comparison, rule_set_refuses)
        outcome = competition.run_plan_competition(
            spec,
            pool=pool,
            corpus=corpus,
            cwd=str(root),
            run_dir=run_dir,
            planner_role="plan_planner",
            critic_role="plan_critic",
            judge_role="plan_judge",
            critic_rubric=load("plan_critic"),
            judge_rubric=load("plan_judge"),
            budget_usd=10,
            cancel_event=pool.cancel_event,
            max_draft_corrections=corrections,
        )
    report = json.loads((run_dir / "plan_competition.json").read_text())
    return SimpleNamespace(
        outcome=outcome,
        status=outcome.status,
        reason=outcome.reason,
        terminal_class=_terminal_class(outcome.status),
        report=report,
        rows={row["id"]: row["status"] for row in report["candidates"]},
        calls=[label for label, _ in pool.order],
        corpus=corpus,
        spec=spec,
    )


def _nothing_landed(run):
    """No plan is staged or published, and the report tells the same end."""
    assert run.outcome.accepted is False and run.outcome.decision == "inconclusive"
    assert run.outcome.spec.tier_dag is None
    assert run.corpus.latest_spec() == run.spec
    assert (run.report["status"], run.report["reason"]) == (run.status, run.reason)


def _is_kept(run, reason, calls):
    """The run keeps the competition's own status, with this reason and class."""
    assert (run.status, run.terminal_class) == (KEPT, "contract_error"), run.reason
    assert run.reason == reason or (
        reason.endswith(": ") and run.reason.startswith(reason)
    ), run.reason
    assert run.calls == calls
    _nothing_landed(run)


def _is_named(run, status, terminal_class, reason, calls):
    """The run reports the lost call, and made no call beyond the scenario's."""
    assert (run.status, run.terminal_class) == (status, terminal_class), run.reason
    assert run.reason.startswith(reason), run.reason
    assert run.calls == calls
    _nothing_landed(run)


# --- the same project planned by one planner ----------------------------------


class _Planner:
    """A single-track Planner backend; ``script`` gives each call its fault."""

    name = "competition-fixture"
    model = "competition-model"
    capability = "text"

    def __init__(self, script):
        self.script, self.invocations = script, []

    def invoke(self, invocation):
        self.invocations.append(invocation)
        text = _serialize_tier_dag(harness._dag("plan_1")).decode()
        result = InvocationResult(
            final_message=text,
            transcript=(Message(role="assistant", content=text),),
            usage=Usage(
                input_tokens=11, output_tokens=1, cost_usd=0.01, cache_read_tokens=1
            ),
            stop_reason="end_turn",
            error=None,
            completeness=harness.COMPLETE,
            execution_trace=BackendExecutionTrace(
                backend=self.name,
                requested_model=self.model,
                events=(
                    BackendExecutionEvent(sequence=0, kind="request", name="invoke"),
                    BackendExecutionEvent(sequence=1, kind="terminal", name="complete"),
                ),
            ),
            pricing_evidence=UsagePricingEvidence(
                segments=(
                    UsagePricingSegment(
                        input_tokens=11,
                        output_tokens=1,
                        cache_creation_tokens=0,
                        cache_read_tokens=1,
                        cost_usd=0.01,
                    ),
                ),
                complete=True,
            ),
        )
        fault = self.script(len(self.invocations))
        return result if fault is None else fault(result)


def _plan_once(tmp_path, monkeypatch, *, planner=lambda call: None, faults=None, rulings=None):
    """Run single-track planning; its reviewers are ``single_critic``/``single_judge``."""
    _workspace, root, corpus, spec = harness._repo(tmp_path)
    pool = harness.Pool()
    backend = _Planner(planner)
    with monkeypatch.context() as patch:
        _script(patch, faults or {}, rulings or {}, None)
        outcome = plan.run_plan(
            spec,
            planner_backend=backend,
            critic_backend=harness.Backend(
                pool, "plan_critic", "single_critic", Path("unused"), None
            ),
            judge_backend=harness.Backend(
                pool, "plan_judge", "single_judge", Path("unused"), None
            ),
            corpus=corpus,
            critic_rubric=load("plan_critic"),
            judge_rubric=load("plan_judge"),
            cwd=str(root),
            budget_usd=10,
            allowed_tools=(),
            candidate_validator=build_pre_review_candidate_validator(
                spec=spec, project_root=root
            ),
            max_candidate_validation_repairs=1,
        )
    return SimpleNamespace(
        outcome=outcome,
        status=outcome.status,
        terminal_class=_terminal_class(outcome.status),
        planner_calls=len(backend.invocations),
    )


# --- no planner returned a draft ----------------------------------------------


@pytest.mark.parametrize(
    ("errors", "status", "terminal_class"),
    [
        # A budget stop names the run wherever it sits among the drafts.
        ((TRANSPORT, TURNS, BUDGET), "budget_exhausted", "budget_exhausted"),
        ((BUDGET, TURNS, TRANSPORT), "budget_exhausted", "budget_exhausted"),
        # Another terminal that is not a ruling outranks a lost call.
        ((EVIDENCE, TRANSPORT, TRANSPORT), "planner_protocol_failure", "inconclusive"),
        ((TURNS, TRANSPORT, EVIDENCE), "planner_protocol_failure", "inconclusive"),
        ((TURNS, CONTENT, TRANSPORT_FINAL), "planner_protocol_failure", "inconclusive"),
        # A turn limit beside lost calls does not make the run judged.
        ((TURNS, TRANSPORT, TRANSPORT), "planner_infrastructure_failure", "inconclusive"),
    ],
    ids=[
        "budget_last",
        "budget_first",
        "terminal_before_lost_calls",
        "terminal_after_lost_call",
        "terminal_beside_permanent_stops",
        "lost_calls_beside_a_turn_limit",
    ],
)
def test_no_planner_reply_is_named_by_its_loss_in_any_draft_order(
    tmp_path, monkeypatch, errors, status, terminal_class
):
    run = _compete(
        tmp_path,
        monkeypatch,
        faults={name: _lost(error) for name, error in zip(DRAFTS, errors, strict=True)},
    )

    assert (run.status, run.terminal_class) == (status, terminal_class), run.reason

    from assay.primitives.plan import _planner_backend_error_status

    _is_named(
        run,
        status,
        terminal_class,
        "no planner returned a draft: "
        + ", ".join(
            f"{name} {_planner_backend_error_status(error)}"
            for name, error in zip(DRAFTS, errors, strict=True)
        ),
        DRAFT_CALLS,
    )


# --- drafts came back and none reached the comparison ---------------------------


@pytest.mark.parametrize(
    ("refused", "unreviewed", "unreviewed_calls"),
    [
        (
            _each(DRAFTS, _says("not JSON")),
            {
                "plan_1": _says("not JSON"),
                "plan_2": _says("not JSON"),
                "plan_3_critic": _lost(),
            },
            [*DRAFT_CALLS, "plan_3_critic"],
        ),
        (
            _each(DRAFTS, _says(OVERSIZE)),
            {
                "plan_1": _says(OVERSIZE),
                "plan_2": _says(OVERSIZE),
                "plan_3_critic": _lost(),
            },
            [*DRAFT_CALLS, "plan_3_critic"],
        ),
        (
            _each(DRAFTS, _cites_a_missing_file),
            {
                "plan_1": _cites_a_missing_file,
                "plan_2": _cites_a_missing_file,
                "plan_3_critic": _lost(),
            },
            [*DRAFT_CALLS, "plan_3_critic"],
        ),
        (
            {
                "plan_1": _lost(),
                "plan_2": _lost(TURNS),
                "plan_3": _cites_a_missing_file,
            },
            {"plan_1": _lost(), "plan_2": _lost(TURNS), "plan_3_critic": _lost()},
            [*DRAFT_CALLS, "plan_3_critic"],
        ),
    ],
    ids=["decoder", "size_limit", "gate", "beside_lost_planners"],
)
def test_refused_drafts_are_a_ruling_and_an_unreviewed_sibling_is_not(
    tmp_path, monkeypatch, refused, unreviewed, unreviewed_calls
):
    """Every draft that came back was refused; then the last one lost its Critic."""
    judged = _compete(tmp_path / "refused", monkeypatch, faults=refused)

    _is_kept(judged, NO_CANDIDATE, DRAFT_CALLS)

    open_candidate = _compete(tmp_path / "unreviewed", monkeypatch, faults=unreviewed)

    _is_named(
        open_candidate,
        "critic_infrastructure_failure",
        "inconclusive",
        "candidate 'plan_3' was not reviewed (critic_infrastructure_failure) and no "
        "candidate reached the comparison",
        unreviewed_calls,
    )


@pytest.mark.parametrize(
    ("fault", "status", "terminal_class", "calls_per_critic"),
    [
        (_lost(), "critic_infrastructure_failure", "inconclusive", 1),
        (_lost(BUDGET), "budget_exhausted", "budget_exhausted", 1),
        # Bounded response repair: three replies outside the review protocol.
        (_says("not a review"), "critic_protocol_failure", "inconclusive", 3),
    ],
    ids=["lost", "budget_stop", "outside_the_protocol"],
)
def test_drafts_that_all_lost_their_critic_name_the_run(
    tmp_path, monkeypatch, fault, status, terminal_class, calls_per_critic
):
    run = _compete(tmp_path, monkeypatch, faults=_each(CRITICS, fault))

    _is_named(
        run,
        status,
        terminal_class,
        f"candidate 'plan_1' was not reviewed ({status}) and no candidate reached "
        "the comparison",
        [*DRAFT_CALLS, *(label for label in CRITICS for _ in range(calls_per_critic))],
    )
    assert set(run.rows.values()) == {status}


# --- a draft lost its Judge -------------------------------------------------------


def _left_out(*entries):
    """The reason suffix naming each ``(id, loss)`` left out of the comparison."""
    return LEFT_OUT + ", ".join(f"{name} ({loss})" for name, loss in entries)


def _is_left_out(run, name, role, loss, *, ruled_against=False, compared=True):
    """The draft's row keeps its status and is marked; both lists name it."""
    row = next(row for row in run.report["candidates"] if row["id"] == name)
    marker = row["excluded_from_comparison"]
    assert {key: marker[key] for key in ("reason", "role", "loss", "ruled_against")} == {
        "reason": "no_ruling",
        "role": role,
        "loss": loss,
        "ruled_against": ruled_against,
    }
    assert marker.get("verdict_ref") is None or marker["verdict_ref"] in row["verdict_refs"]
    assert name in run.report["left_out"]
    if compared:
        assert run.report["comparison"]["left_out"] == run.report["left_out"]
    else:
        assert "comparison" not in run.report


def _is_accepted(run, selected, calls):
    """The comparison was asked over the others and published one of them."""
    assert run.outcome.accepted and run.status == "accepted", run.reason
    assert run.reason == "independent plans compared; selected candidate passed all gates"
    assert run.outcome.spec.tier_dag == harness._dag(selected)
    assert run.report["comparison"]["selected_id"] == selected
    assert run.calls == calls


@pytest.mark.parametrize(
    ("fault", "status", "terminal_class", "judge_calls"),
    [
        (_lost(), "judge_infrastructure_failure", "inconclusive", 1),
        (_lost(BUDGET), "budget_exhausted", "budget_exhausted", 1),
        (_says("not a review"), "judge_protocol_failure", "inconclusive", 3),
    ],
    ids=["one_lost", "budget_stop", "outside_the_protocol"],
)
@pytest.mark.parametrize("corrections", [0, 1], ids=["no_corrections", "default_allowance"])
def test_a_lost_judge_is_left_out_and_the_others_are_compared(
    tmp_path, monkeypatch, fault, status, terminal_class, judge_calls, corrections
):
    """The draft is left out; the comparison is asked over the others."""
    faults = {"plan_2_judge": fault}
    calls = [
        *DRAFT_CALLS,
        *(
            label
            for label in REVIEW_CALLS
            for _ in range(judge_calls if label in faults else 1)
        ),
        "comparison",
    ]

    selected = _compete(
        tmp_path / "selected", monkeypatch, faults=faults, corrections=corrections
    )

    assert ("correction_count" in selected.report) is bool(corrections)
    _is_accepted(selected, "plan_1", calls)
    assert selected.rows["plan_2"] == status
    _is_left_out(selected, "plan_2", "judge", status)

    abstained = _compete(
        tmp_path / "abstained",
        monkeypatch,
        faults=faults,
        comparison=ABSTAIN,
        corrections=corrections,
    )

    # Nothing ruled against plan_2: its loss names the run, as before.
    _is_named(
        abstained,
        status,
        terminal_class,
        ABSTAINED + _left_out(("plan_2", status)),
        calls,
    )
    assert abstained.reason == ABSTAINED + _left_out(("plan_2", status))
    _is_left_out(abstained, "plan_2", "judge", status)


@pytest.mark.parametrize("corrections", [0, 1], ids=["no_corrections", "default_allowance"])
def test_drafts_that_all_lost_their_judge_name_the_run_without_a_comparison(
    tmp_path, monkeypatch, corrections
):
    run = _compete(
        tmp_path, monkeypatch, faults=_each(JUDGES, _lost()), corrections=corrections
    )

    loss = "judge_infrastructure_failure"
    _is_named(
        run,
        loss,
        "inconclusive",
        f"candidate 'plan_1' was not reviewed ({loss}) and no candidate reached "
        "the comparison" + _left_out(*((name, loss) for name in DRAFTS)),
        [*DRAFT_CALLS, *REVIEW_CALLS],
    )
    assert run.report["left_out"] == list(DRAFTS)
    assert "comparison" not in run.report
    for name in DRAFTS:
        _is_left_out(run, name, "judge", loss, compared=False)


def test_lost_judge_beside_refused_siblings_follows_the_critic(tmp_path, monkeypatch):
    """A Critic ``reject`` is a ruling whatever the Judge would have answered."""
    siblings = {"plan_1_judge": "reject", "plan_3_judge": "reject"}
    lost_judge = {"plan_2_judge": _lost()}
    calls = [*DRAFT_CALLS, *REVIEW_CALLS, "comparison"]
    loss = "judge_infrastructure_failure"

    critic_rejected = _compete(
        tmp_path / "critic_rejected",
        monkeypatch,
        faults=lost_judge,
        rulings={**siblings, "plan_2_critic": "reject"},
        comparison=ABSTAIN,
    )

    # Every candidate was ruled against: the judged refusal it was before.
    _is_kept(
        critic_rejected,
        ABSTAINED + _left_out(("plan_2", f"{loss}; ruled against by its Critic")),
        calls,
    )
    assert critic_rejected.rows == {
        "plan_1": "candidate_rejected",
        "plan_2": loss,
        "plan_3": "candidate_rejected",
    }
    _is_left_out(critic_rejected, "plan_2", "judge", loss, ruled_against=True)

    for critic_decision in ("pass", "revise"):
        open_candidate = _compete(
            tmp_path / f"critic_{critic_decision}",
            monkeypatch,
            faults=lost_judge,
            rulings=(
                siblings
                if critic_decision == "pass"
                else {**siblings, "plan_2_critic": critic_decision}
            ),
            comparison=ABSTAIN,
        )

        # Nothing ruled against plan_2, its Judge gave no verdict, and the
        # comparison over the rest selected nothing.
        _is_named(
            open_candidate,
            loss,
            "inconclusive",
            ABSTAINED + _left_out(("plan_2", loss)),
            calls,
        )
        _is_left_out(open_candidate, "plan_2", "judge", loss)

    beside_accepted = _compete(
        tmp_path / "critic_rejected_beside_accepted",
        monkeypatch,
        faults=lost_judge,
        rulings={"plan_2_critic": "reject"},
    )

    # Accepted candidates are compared; the refused draft without a Judge
    # verdict is left out.
    _is_accepted(beside_accepted, "plan_1", calls)
    _is_left_out(beside_accepted, "plan_2", "judge", loss, ruled_against=True)

    abstained = _compete(
        tmp_path / "critic_rejected_beside_accepted_abstained",
        monkeypatch,
        faults=lost_judge,
        rulings={"plan_2_critic": "reject"},
        comparison=ABSTAIN,
    )

    _is_kept(
        abstained,
        ABSTAINED + _left_out(("plan_2", f"{loss}; ruled against by its Critic")),
        calls,
    )


def test_rule_set_refusal_after_a_lost_judge_is_read_from_the_verdicts(
    tmp_path, monkeypatch
):
    """The recheck overwrites that draft's status with a permanent one.

    The refusal is a ruling against the draft, so it never names the run; the
    loss is still read from the Judge's verdict.
    """
    calls = [*DRAFT_CALLS, *REVIEW_CALLS, "comparison"]
    loss = "judge_infrastructure_failure"
    refused = _left_out(("plan_2", f"{loss}; ruled against by a deterministic gate"))

    judged = _compete(
        tmp_path / "siblings_rejected",
        monkeypatch,
        faults={"plan_2_judge": _lost()},
        rulings={"plan_1_judge": "reject", "plan_3_judge": "reject"},
        rule_set_refuses="plan_2",
        comparison=ABSTAIN,
    )

    assert judged.rows["plan_2"] == "validate_blocked"
    _is_kept(judged, ABSTAINED + refused, calls)
    _is_left_out(judged, "plan_2", "judge", loss, ruled_against=True)

    accepted = _compete(
        tmp_path / "siblings_accepted",
        monkeypatch,
        faults={"plan_2_judge": _lost()},
        rule_set_refuses="plan_2",
    )

    assert accepted.rows["plan_2"] == "validate_blocked"
    _is_accepted(accepted, "plan_1", calls)
    _is_left_out(accepted, "plan_2", "judge", loss, ruled_against=True)

    abstained = _compete(
        tmp_path / "siblings_accepted_abstained",
        monkeypatch,
        faults={"plan_2_judge": _lost()},
        rule_set_refuses="plan_2",
        comparison=ABSTAIN,
    )

    # Named before this rule; kept now: the refusal ruled against plan_2.
    _is_kept(abstained, ABSTAINED + refused, calls)


# --- a draft left out of the comparison ---------------------------------------------


def _bundle(run):
    """The comparison's stored candidate bundle."""
    return json.loads(run.corpus.get_artifact(run.report["comparison"]["bundle_ref"]))


def _compared(run):
    return [candidate["id"] for candidate in _bundle(run)["candidates"]]


def test_two_accepted_drafts_are_compared_when_the_third_lost_its_judge(
    tmp_path, monkeypatch
):
    """Two drafts accepted; the third's Critic sent it back and its Judge
    answered outside the review protocol on every attempt."""
    from crucible.workflows import _benchmark_planning as planning

    run = _compete(
        tmp_path,
        monkeypatch,
        faults={"plan_3_judge": _says("not a review")},
        rulings={"plan_3_critic": "revise"},
    )

    loss = "judge_protocol_failure"
    _is_accepted(
        run,
        "plan_1",
        [*DRAFT_CALLS, *REVIEW_CALLS, "plan_3_judge", "plan_3_judge", "comparison"],
    )
    assert run.rows == {"plan_1": "accepted", "plan_2": "accepted", "plan_3": loss}
    _is_left_out(run, "plan_3", "judge", loss)
    assert run.report["left_out"] == run.report["comparison"]["left_out"] == ["plan_3"]
    assert "excluded_from_comparison" not in run.report["candidates"][0]
    assert _compared(run) == ["plan_1", "plan_2"]
    # The published plan stands on its own reviews; the stamp proof agrees.
    bound = planning.bind_benchmark_planning_policy(
        run.corpus, run.outcome.spec, planning.BenchmarkPlanningPolicy()
    )
    assert planning.benchmark_plan_matches_policy(
        run.corpus, bound, planning.BenchmarkPlanningPolicy()
    )


def test_a_left_out_draft_is_not_in_the_comparison_bundle(tmp_path, monkeypatch):
    run = _compete(tmp_path, monkeypatch, faults={"plan_2_judge": _lost()})

    assert run.outcome.accepted, run.reason
    bundle = _bundle(run)
    rows = {row["id"]: row for row in run.report["candidates"]}
    assert [candidate["id"] for candidate in bundle["candidates"]] == ["plan_1", "plan_3"]
    assert [candidate["digest"] for candidate in bundle["candidates"]] == [
        rows["plan_1"]["digest"],
        rows["plan_3"]["digest"],
    ]
    # Neither its plan nor its verdicts reach the selector.
    packet = run.corpus.get_artifact(run.report["comparison"]["bundle_ref"]).decode()
    assert rows["plan_2"]["digest"] not in packet
    assert all(ref not in packet for ref in rows["plan_2"]["verdict_refs"])
    # The bundle schema is unchanged: it does not name the left-out draft.
    assert "left_out" not in bundle and "plan_2" not in packet


def test_a_selection_naming_a_left_out_draft_is_refused(tmp_path, monkeypatch):
    from assay.canonical import hash_record

    run = _compete(
        tmp_path,
        monkeypatch,
        faults={"plan_2_judge": _lost()},
        comparison={
            "selected_id": "plan_2",
            "selected_digest": hash_record(harness._dag("plan_2")),
        },
    )

    comparison_calls = [label for label in run.calls if label == "comparison"]
    loss = "judge_infrastructure_failure"
    _is_named(
        run,
        "judge_protocol_failure",
        "inconclusive",
        f"the comparison gave no answer (judge_protocol_failure); {SELECTOR_LOST}"
        + _left_out(("plan_2", loss)),
        [*DRAFT_CALLS, *REVIEW_CALLS, *comparison_calls],
    )
    assert len(comparison_calls) > 1
    selector = run.corpus.get_record(
        run.report["comparison"]["verdict_ref"], as_type=Verdict
    )
    manifest = json.loads(
        run.corpus.get_artifact(selector.artifacts["review_retry_manifest"])
    )
    assert all(
        "selection names an unknown candidate" in attempt["validation_error"]
        for attempt in manifest["attempts"]
    )
    assert run.report["selected_id"] is None


def test_a_synthesis_never_takes_a_left_out_draft_as_a_source(tmp_path, monkeypatch):
    pool = harness.Pool(synthesis=True)
    run = _compete(tmp_path, monkeypatch, faults={"plan_2_judge": _lost()}, pool=pool)

    assert run.outcome.accepted, run.reason
    assert run.outcome.spec.tier_dag == harness._dag("combined")
    assert run.calls[-3:] == ["comparison", "synthesis_critic", "synthesis_judge"]
    assert _compared(run) == ["plan_1", "plan_3"]
    left_out_digest = next(
        row["digest"] for row in run.report["candidates"] if row["id"] == "plan_2"
    )
    (selector,) = [backend for backend in pool.backends if backend.label == "comparison"]
    assert all(
        left_out_digest not in invocation.user and "plan_2" not in invocation.user
        for invocation in selector.invocations
    )
    # The synthesis is a fresh candidate with its own reviews, never marked.
    assert run.report["synthesis"]["status"] == "accepted"
    assert "excluded_from_comparison" not in run.report["synthesis"]
    _is_left_out(run, "plan_2", "judge", "judge_infrastructure_failure")


@pytest.mark.parametrize(
    ("fault", "status"),
    [
        (_lost(), "{role}_infrastructure_failure"),
        (_says("not a review"), "{role}_protocol_failure"),
        (_lost(BUDGET), "budget_exhausted"),
    ],
    ids=["lost", "outside_the_protocol", "budget_stop"],
)
@pytest.mark.parametrize("role", ["critic", "judge"])
def test_a_critic_and_a_judge_without_a_ruling_are_left_out_alike(
    tmp_path, monkeypatch, role, fault, status
):
    status = status.format(role=role)
    faults = {f"plan_2_{role}": fault}

    selected = _compete(tmp_path / "selected", monkeypatch, faults=faults)

    assert selected.outcome.accepted and selected.status == "accepted"
    assert selected.calls[-1] == "comparison"
    # A lost Critic is never followed by its Judge.
    assert ("plan_2_judge" in selected.calls) is (role == "judge")
    assert selected.rows["plan_2"] == status
    _is_left_out(selected, "plan_2", role, status)
    assert _compared(selected) == ["plan_1", "plan_3"]

    abstained = _compete(
        tmp_path / "abstained", monkeypatch, faults=faults, comparison=ABSTAIN
    )

    assert (abstained.status, abstained.reason) == (
        status,
        ABSTAINED + _left_out(("plan_2", status)),
    )
    _nothing_landed(abstained)


def _review_stopped_before_the_judge(patch, label, *, critic_rejected):
    """A review budget stop ends the draft's review before its Judge's call,
    after a Critic ``pass`` or ``reject``; the stopped review keeps the
    Critic's decision and stays inconclusive."""
    run_plan = plan.run_plan

    def reviewed(spec, **kwargs):
        outcome = run_plan(spec, **kwargs)
        if kwargs.get("candidate_label") != label:
            return outcome
        corpus = kwargs["corpus"]
        refs = tuple(
            ref
            for ref in outcome.spec.verdict_refs[len(spec.verdict_refs) :]
            if corpus.get_record(ref, as_type=Verdict).kind != "judge"
        )
        return replace(
            outcome,
            spec=replace(outcome.spec, verdict_refs=(*spec.verdict_refs, *refs)),
            decision="inconclusive",
            status="budget_exhausted",
            final_critic_decision="reject" if critic_rejected else "pass",
            final_judge_decision=None,
        )

    patch.setattr(plan, "run_plan", reviewed)


def test_a_judge_never_asked_after_a_stop_is_left_out_and_after_a_reject_is_not(
    tmp_path, monkeypatch
):
    with monkeypatch.context() as patch:
        _review_stopped_before_the_judge(patch, "plan_2", critic_rejected=False)
        stopped = _compete(tmp_path / "stopped", monkeypatch, comparison=ABSTAIN)

    # Nothing ruled against plan_2 and no Judge answered: its stop names the
    # run, and its row has no verdict to point to.
    assert (stopped.status, stopped.reason) == (
        "budget_exhausted",
        ABSTAINED + _left_out(("plan_2", "budget_exhausted")),
    )
    _is_left_out(stopped, "plan_2", "judge", "budget_exhausted")
    assert "verdict_ref" not in stopped.report["candidates"][1]["excluded_from_comparison"]
    assert _compared(stopped) == ["plan_1", "plan_3"]

    with monkeypatch.context() as patch:
        _review_stopped_before_the_judge(patch, "plan_2", critic_rejected=True)
        rejected = _compete(
            tmp_path / "rejected", monkeypatch, rulings={"plan_2_critic": "reject"}
        )

    # A Critic ``reject`` ruled before the stop kept the Judge from being
    # asked: not compared, and nothing was lost.
    assert rejected.outcome.accepted, rejected.reason
    assert rejected.rows["plan_2"] == "budget_exhausted"
    assert "left_out" not in rejected.report
    assert "left_out" not in rejected.report["comparison"]
    assert "excluded_from_comparison" not in rejected.report["candidates"][1]
    assert _compared(rejected) == ["plan_1", "plan_3"]

    with monkeypatch.context() as patch:
        _review_stopped_before_the_judge(patch, "plan_2", critic_rejected=True)
        abstained = _compete(
            tmp_path / "rejected_abstained",
            monkeypatch,
            rulings={"plan_2_critic": "reject"},
            comparison=ABSTAIN,
        )

    # The ruling against plan_2 keeps the comparison's answer, unsuffixed.
    assert (abstained.status, abstained.reason) == (KEPT, ABSTAINED)
    assert "left_out" not in abstained.report
    assert "excluded_from_comparison" not in abstained.report["candidates"][1]


def test_a_judge_ruling_with_incomplete_coverage_is_left_out(tmp_path, monkeypatch):
    """A model ruling that did not cover its sources is no control failure."""
    from assay import ReviewCoverage

    review = plan.strict_review

    def uncovered(artifact, *args, **kwargs):
        verdict = review(artifact, *args, **kwargs)
        if getattr(kwargs.get("backend"), "label", None) != "plan_2_judge":
            return verdict
        return replace(
            verdict,
            coverage=ReviewCoverage(
                complete=False,
                sources_reviewed=("artifact",),
                omissions=("context:spec_intent",),
            ),
        )

    monkeypatch.setattr(plan, "strict_review", uncovered)
    run = _compete(
        tmp_path, monkeypatch, rulings={"plan_2_judge": "revise"}
    )

    assert run.outcome.accepted, run.reason
    row = next(row for row in run.report["candidates"] if row["id"] == "plan_2")
    marker = row["excluded_from_comparison"]
    # The Judge sent it back, so a ruling stands against it; the incomplete
    # coverage is its loss.
    assert (marker["role"], marker["loss"], marker["ruled_against"]) == (
        "judge",
        "judge_review_incomplete",
        True,
    )
    assert row["status"] != "accepted"
    verdict = run.corpus.get_record(marker["verdict_ref"], as_type=Verdict)
    assert (verdict.decision, verdict.coverage.complete) == ("revise", False)
    assert not competition.is_review_infrastructure_failure(verdict)
    assert _compared(run) == ["plan_1", "plan_3"]


def test_a_comparison_of_one_after_two_drafts_are_left_out(tmp_path, monkeypatch):
    run = _compete(
        tmp_path, monkeypatch, faults=_each(JUDGES[:2], _lost())
    )

    _is_accepted(run, "plan_3", [*DRAFT_CALLS, *REVIEW_CALLS, "comparison"])
    assert _compared(run) == ["plan_3"]
    assert run.report["left_out"] == ["plan_1", "plan_2"]


def test_a_comparison_not_asked_beside_a_left_out_draft_names_its_loss(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(competition, "_SELECTION_SHARE", 0.0)
    run = _compete(tmp_path, monkeypatch, faults={"plan_2_judge": _lost()})

    loss = "judge_infrastructure_failure"
    _is_named(
        run,
        loss,
        "inconclusive",
        NO_CANDIDATE + _left_out(("plan_2", loss)),
        [*DRAFT_CALLS, *REVIEW_CALLS],
    )
    assert run.reason == NO_CANDIDATE + _left_out(("plan_2", loss))
    _is_left_out(run, "plan_2", "judge", loss, compared=False)


def test_a_cancelled_competition_names_its_left_out_draft(tmp_path, monkeypatch):
    pool = harness.Pool(cancel_event=threading.Event(), cancel_at="plan_3_judge")
    run = _compete(tmp_path, monkeypatch, faults={"plan_2_judge": _lost()}, pool=pool)

    assert run.status == "cancelled", run.reason
    assert run.reason.endswith(_left_out(("plan_2", "judge_infrastructure_failure")))
    assert run.reason.startswith("cancelled")
    _nothing_landed(run)


@pytest.mark.parametrize("corrections", [0, 1], ids=["no_corrections", "default_allowance"])
def test_a_left_out_draft_changes_no_share_and_stays_in_the_ledger(
    tmp_path, monkeypatch, corrections
):
    pool = harness.Pool()
    run = _compete(
        tmp_path,
        monkeypatch,
        faults={"plan_2_judge": _says("not a review")},
        pool=pool,
        corrections=corrections,
    )

    assert run.outcome.accepted, run.reason
    shares = competition._competition_shares(3, corrections)
    assert run.report["budget_shares"] == shares
    comparison = run.corpus.get_record(
        run.report["comparison"]["verdict_ref"], as_type=Verdict
    )
    assert comparison.cost_usd <= 10 * shares["comparison"]
    # Every call is paid and counted, the left-out draft's three Judge calls
    # among them.
    assert run.calls.count("plan_2_judge") == 3
    assert run.outcome.cost_usd == pytest.approx(
        sum(result.usage.cost_usd for _label, result in pool.order)
    )
    assert run.report["cost_usd"] == pytest.approx(run.outcome.cost_usd)


def test_a_competition_without_a_lost_ruling_keeps_its_report_shape(
    tmp_path, monkeypatch
):
    run = _compete(tmp_path, monkeypatch)

    assert run.outcome.accepted, run.reason
    assert "left_out" not in run.report
    assert set(run.report["comparison"]) == {
        "mode", "selected_id", "verdict_ref", "selection_ref", "bundle_ref", "error",
    }
    assert all("excluded_from_comparison" not in row for row in run.report["candidates"])


# --- the comparison ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("faults", "rulings", "review_calls", "left_out"),
    [
        ({}, {}, REVIEW_CALLS, None),
        ({}, {"plan_2_judge": "reject", "plan_3_judge": "reject"}, REVIEW_CALLS, None),
        (
            # A lost planner, and a lost Critic on a draft left out of the
            # comparison.
            {"plan_1": _lost(), "plan_2_critic": _lost()},
            {"plan_3_judge": "reject"},
            ["plan_2_critic", "plan_3_critic", "plan_3_judge"],
            ("plan_2", "critic_infrastructure_failure"),
        ),
        ({}, _each(JUDGES, "inconclusive"), REVIEW_CALLS, None),
    ],
    ids=[
        "accepted",
        "one_accepted_two_rejected",
        "unreviewed_sibling_and_a_rejected_draft",
        "judges_answer_inconclusive",
    ],
)
def test_an_abstaining_comparison_is_a_ruling_and_a_lost_one_is_not(
    tmp_path, monkeypatch, faults, rulings, review_calls, left_out
):
    calls = [*DRAFT_CALLS, *review_calls, "comparison"]

    abstained = _compete(
        tmp_path / "abstained",
        monkeypatch,
        faults=faults,
        rulings=rulings,
        comparison=ABSTAIN,
    )

    if left_out is None:
        _is_kept(abstained, ABSTAINED, calls)
        assert "left_out" not in abstained.report
    else:
        # The comparison ruled over the others; nothing ruled against the
        # left-out draft, whose loss names the run.
        name, loss = left_out
        _is_named(abstained, loss, "inconclusive", ABSTAINED + _left_out(left_out), calls)
        assert abstained.reason == ABSTAINED + _left_out(left_out)
        _is_left_out(abstained, name, "critic", loss)

    lost = _compete(
        tmp_path / "lost",
        monkeypatch,
        faults={**faults, "comparison": _lost()},
        rulings=rulings,
    )

    _is_named(
        lost,
        "judge_infrastructure_failure",
        "inconclusive",
        "the comparison gave no answer (judge_infrastructure_failure); "
        + SELECTOR_LOST,
        calls,
    )


@pytest.mark.parametrize(
    ("planners", "comparison_fault", "status", "terminal_class", "comparison_calls"),
    [
        (
            {"plan_1": _lost()},
            _lost(),
            "judge_infrastructure_failure",
            "inconclusive",
            1,
        ),
        (
            # A draft the decoder refused is ruled against, as a rejected one is.
            {"plan_1": _says("not JSON")},
            _lost(),
            "judge_infrastructure_failure",
            "inconclusive",
            1,
        ),
        ({}, _says("not a review"), "judge_protocol_failure", "inconclusive", 3),
        ({}, _lost(BUDGET), "budget_exhausted", "budget_exhausted", 1),
    ],
    ids=[
        "lost_beside_a_lost_planner",
        "lost_beside_a_decoder_refusal",
        "outside_its_contract",
        "budget_stop",
    ],
)
def test_every_candidate_ruled_against_stays_judged_without_a_comparison_answer(
    tmp_path, monkeypatch, planners, comparison_fault, status, terminal_class,
    comparison_calls,
):
    faults = {**planners, "comparison": comparison_fault}
    reviewed = [name for name in DRAFTS if name not in planners]
    calls = [
        *DRAFT_CALLS,
        *(label for label in REVIEW_CALLS if label.rsplit("_", 1)[0] in reviewed),
        *["comparison"] * comparison_calls,
    ]

    rejected = _compete(
        tmp_path / "rejected",
        monkeypatch,
        faults=faults,
        rulings={f"{name}_judge": "reject" for name in reviewed},
    )

    # Every candidate that existed was ruled against; the comparison adds no
    # ruling.
    _is_kept(rejected, SELECTOR_LOST, calls)

    accepted = _compete(tmp_path / "accepted", monkeypatch, faults=faults)

    _is_named(
        accepted,
        status,
        terminal_class,
        f"the comparison gave no answer ({status}); {SELECTOR_LOST}",
        calls,
    )
    assert accepted.report["comparison"]["error"] == SELECTOR_LOST


def _unaccounted(result):
    """A valid comparison answer whose cost the provider did not prove."""
    return replace(
        result,
        completeness=replace(result.completeness, cost_complete=False),
        pricing_evidence=replace(result.pricing_evidence, complete=False),
    )


def test_a_selector_answer_without_complete_accounting_is_named_as_such(
    tmp_path, monkeypatch,
):
    # The answer itself is valid; only its accounting is incomplete, and the
    # selector's error says so, apart from a failed selector review.
    run = _compete(tmp_path, monkeypatch, faults={"comparison": _unaccounted})

    assert run.report["comparison"]["error"] == SELECTOR_UNACCOUNTED
    assert run.report["comparison"]["mode"] == "none"
    assert run.outcome.accepted is False
    assert run.corpus.latest_spec() == run.spec


def _null_replacement(result):
    """The comparison answer with its proposal replacement set to JSON null."""
    payload = json.loads(result.final_message)
    payload["findings"][0]["proposal"]["replacement"] = None
    return replace(result, final_message=json.dumps(payload))


def test_a_selector_that_never_meets_its_contract_promotes_no_accepted_candidate(
    tmp_path, monkeypatch,
):
    # plan_2 is accepted and plan_3 rejected; every comparison answer fails the
    # selector contract, so the run ends without a plan and plan_2 stays as
    # its own reviewers left it.
    run = _compete(
        tmp_path,
        monkeypatch,
        faults={"plan_1": _lost(), "comparison": _null_replacement},
        rulings={"plan_3_judge": "reject"},
    )

    comparison_calls = [label for label in run.calls if label == "comparison"]
    assert len(comparison_calls) > 1
    _is_named(
        run,
        "judge_protocol_failure",
        "inconclusive",
        f"the comparison gave no answer (judge_protocol_failure); {SELECTOR_LOST}",
        [
            *DRAFT_CALLS,
            "plan_2_critic",
            "plan_2_judge",
            "plan_3_critic",
            "plan_3_judge",
            *comparison_calls,
        ],
    )
    events = [
        run.corpus.get_record(ref, as_type=LifecycleEvent)
        for ref in run.outcome.spec.lifecycle_event_refs
    ]
    assert events[-1].kind == "plan_inconclusive"
    assert events[-1].reason == run.reason
    assert run.report["comparison"]["mode"] == "none"
    assert run.report["comparison"]["error"] == SELECTOR_LOST
    assert run.report["comparison"]["selected_id"] is None
    assert run.report["selected_id"] is None
    selector = run.corpus.get_record(
        run.report["comparison"]["verdict_ref"], as_type=Verdict
    )
    manifest = json.loads(
        run.corpus.get_artifact(selector.artifacts["review_retry_manifest"])
    )
    assert manifest["terminal_reason"] == "retries_exhausted"
    assert len(manifest["attempts"]) == len(comparison_calls)
    assert all(
        "requires proposal.replacement" in attempt["validation_error"]
        for attempt in manifest["attempts"]
    )
    assert run.rows["plan_2"] == "accepted"
    assert run.rows["plan_3"] != "accepted"


# --- a cancel request in a window without a typed stop ------------------------------


@pytest.mark.parametrize("corrections", [0, 1], ids=["no_corrections", "default_allowance"])
@pytest.mark.parametrize("window", ["before_comparison", "before_synthesis_review"])
def test_cancel_in_a_window_without_a_typed_stop_is_cancelled(
    tmp_path, monkeypatch, window, corrections
):
    cancel = threading.Event()
    if window == "before_comparison":
        # The request arrives while the last reviewed draft becomes eligible.
        candidate = _plan_selection.PlanSelectionCandidate

        def last_candidate(**fields):
            if fields["id"] == "plan_3":
                cancel.set()
            return candidate(**fields)

        monkeypatch.setattr(_plan_selection, "PlanSelectionCandidate", last_candidate)
    else:
        # The request arrives once the answered comparison's synthesis is taken up.
        select = _plan_selection.select_plan_candidate

        class Proposed:
            def __init__(self, selection):
                self._selection = selection

            def __getattr__(self, name):
                if name == "candidate_dag":
                    cancel.set()
                return getattr(self._selection, name)

        monkeypatch.setattr(
            _plan_selection,
            "select_plan_candidate",
            lambda *args, **kwargs: Proposed(select(*args, **kwargs)),
        )

    run = _compete(
        tmp_path,
        monkeypatch,
        cancel_event=cancel,
        synthesis=window == "before_synthesis_review",
        corrections=corrections,
    )

    assert ("correction_count" in run.report) is bool(corrections)
    _is_named(
        run,
        "cancelled",
        "cancelled",
        "cancelled before comparison"
        if window == "before_comparison"
        else "cancelled before synthesis review",
        [*DRAFT_CALLS, *REVIEW_CALLS]
        + (["comparison"] if window == "before_synthesis_review" else []),
    )


# --- typed stops and handed-on statuses stay what they are --------------------------


@contextmanager
def _rule_is_never_asked(monkeypatch):
    """Fail when the rule for a run without a ruling is consulted."""
    asked = []
    rule = competition._terminal_without_ruling
    with monkeypatch.context() as patch:
        patch.setattr(
            competition,
            "_terminal_without_ruling",
            lambda *args, **kwargs: asked.append(args) or rule(*args, **kwargs),
        )
        yield
    assert asked == []


class _NoSecondLease(harness.Pool):
    """The second planner's backend cannot be built."""

    def __init__(self):
        super().__init__()
        self.barrier = SimpleNamespace(wait=lambda **kwargs: None)
        self.finished["plan_2"].set()

    def new_exclusive(self, role, *, log_dir, cwd, toolset=None, **kwargs):
        path = Path(log_dir)
        if path.name == "plan_2" and path.parent.name == "independent_planners":
            raise RuntimeError("route construction failed")
        return super().new_exclusive(
            role, log_dir=log_dir, cwd=cwd, toolset=toolset, **kwargs
        )


def test_typed_draft_stops_are_decided_before_the_rule(tmp_path, monkeypatch):
    with _rule_is_never_asked(monkeypatch):
        cancellation = _compete(
            tmp_path / "cancellation_error",
            monkeypatch,
            faults={
                "plan_2": _lost(ExternalCancellation(cause="provider", message="stop"))
            },
        )
        raised = _compete(tmp_path / "raised", monkeypatch, faults={"plan_2": _raises})
        unbuilt = _compete(tmp_path / "unbuilt", monkeypatch, pool=_NoSecondLease())

    assert (cancellation.status, cancellation.reason, cancellation.calls) == (
        "cancelled",
        "independent planning was cancelled and joined",
        DRAFT_CALLS,
    )
    # Without the second planner the fixture does not order the other two.
    for run, calls in ((raised, DRAFTS), (unbuilt, ("plan_1", "plan_3"))):
        assert (run.status, run.reason, sorted(run.calls)) == (
            "budget_accounting_incomplete",
            "a draft lacks complete execution or accounting evidence",
            list(calls),
        )
        _nothing_landed(run)


def test_statuses_after_an_answered_comparison_are_decided_before_the_rule(
    tmp_path, monkeypatch
):
    reviewed = [*DRAFT_CALLS, *REVIEW_CALLS, "comparison"]
    with _rule_is_never_asked(monkeypatch):
        selected = _compete(
            tmp_path / "selected", monkeypatch, faults={"plan_2_critic": _lost()}
        )
        gate_refused = _compete(
            tmp_path / "synthesis_gate_refused",
            monkeypatch,
            comparison={
                "mode": "synthesize",
                "selected_id": None,
                "selected_digest": None,
                "synthesized_dag": _citing_a_missing_file(
                    _serialize_tier_dag(harness._dag("combined"))
                ),
            },
        )
        judge_lost = _compete(
            tmp_path / "synthesis_judge_lost",
            monkeypatch,
            faults={"synthesis_judge": _lost()},
            synthesis=True,
        )
        rejected = _compete(
            tmp_path / "synthesis_rejected",
            monkeypatch,
            rulings={"synthesis_judge": "reject"},
            synthesis=True,
        )
        with pytest.raises(ConnectionError):
            _compete(
                tmp_path / "reviewer_raises",
                monkeypatch,
                faults={"plan_2_critic": _raises},
            )

    # One lost Critic leaves its draft out; the comparison selects among the
    # others, and the row says why the draft was not compared.
    assert selected.outcome.accepted and selected.status == "accepted"
    assert selected.calls == [
        *DRAFT_CALLS,
        *(label for label in REVIEW_CALLS if label != "plan_2_judge"),
        "comparison",
    ]
    _is_left_out(selected, "plan_2", "critic", "critic_infrastructure_failure")
    # A synthesis the deterministic gate refuses before any reviewer call
    # keeps that refusal's status: no review evidence was missing.
    assert (gate_refused.status, gate_refused.calls) == ("validate_blocked", reviewed)
    assert (judge_lost.status, judge_lost.terminal_class, judge_lost.calls) == (
        "judge_infrastructure_failure",
        "inconclusive",
        [*reviewed, "synthesis_critic", "synthesis_judge"],
    )
    assert (rejected.status, rejected.terminal_class, rejected.calls) == (
        "candidate_rejected",
        "contract_error",
        [*reviewed, "synthesis_critic", "synthesis_judge"],
    )
    for run in (gate_refused, judge_lost, rejected):
        _nothing_landed(run)
    report = json.loads(
        next((tmp_path / "reviewer_raises").rglob("plan_competition.json")).read_text()
    )
    assert report["status"] == KEPT


def test_synthesis_reviewer_that_answers_inconclusive_is_filed_as_not_judged(
    tmp_path, monkeypatch
):
    run = _compete(
        tmp_path, monkeypatch, rulings={"synthesis_judge": "inconclusive"}, synthesis=True
    )

    assert run.status == "candidate_review_inconclusive"
    assert run.calls == [
        *DRAFT_CALLS, *REVIEW_CALLS, "comparison", "synthesis_critic", "synthesis_judge",
    ]
    _nothing_landed(run)
    # No reviewer ruled against the synthesis and none passed it.
    assert run.terminal_class == "inconclusive"


# --- one planner against three ------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "single_calls"),
    [(TRANSPORT, 5), (TRANSPORT_FINAL, 1), (EVIDENCE, 1), (BUDGET, 1)],
    ids=["retriable", "not_retriable", "incomplete_evidence", "budget_stop"],
)
def test_a_lost_planner_has_one_status_at_one_and_three_planners(
    tmp_path, monkeypatch, error, single_calls
):
    single = _plan_once(tmp_path / "one", monkeypatch, planner=lambda call: _lost(error))
    three = _compete(tmp_path / "three", monkeypatch, faults=_each(DRAFTS, _lost(error)))

    # One planner spends its round budget; three planners are asked once each.
    assert single.planner_calls == single_calls and three.calls == DRAFT_CALLS
    assert (three.status, three.terminal_class) == (
        single.status,
        single.terminal_class,
    ), three.reason
    _nothing_landed(three)

    from assay.primitives.plan import _planner_backend_error_status

    assert single.status == _planner_backend_error_status(error)
    assert three.reason == "no planner returned a draft: " + ", ".join(
        f"{name} {single.status}" for name in DRAFTS
    )


@pytest.mark.parametrize(
    ("role", "fault", "status"),
    [
        ("critic", _lost(), "critic_infrastructure_failure"),
        ("judge", _lost(), "judge_infrastructure_failure"),
        ("critic", _says("not a review"), "critic_protocol_failure"),
        ("judge", _says("not a review"), "judge_protocol_failure"),
        ("critic", _lost(BUDGET), "budget_exhausted"),
        ("judge", _lost(BUDGET), "budget_exhausted"),
    ],
    ids=[
        "critic_lost",
        "judge_lost",
        "critic_outside_the_protocol",
        "judge_outside_the_protocol",
        "critic_budget_stop",
        "judge_budget_stop",
    ],
)
def test_a_lost_reviewer_has_one_status_at_one_and_three_planners(
    tmp_path, monkeypatch, role, fault, status
):
    single = _plan_once(tmp_path / "one", monkeypatch, faults={f"single_{role}": fault})
    # One lost Critic or Judge only leaves its draft out of the comparison, so
    # every reviewer of that role is lost here.
    three = _compete(
        tmp_path / "three",
        monkeypatch,
        faults=_each(CRITICS if role == "critic" else JUDGES, fault),
    )

    assert single.status == status
    assert (three.status, three.terminal_class) == (status, single.terminal_class)
    _nothing_landed(three)
    assert three.report["left_out"] == list(DRAFTS)
    # The same loss beside an abstaining comparison over the other drafts.
    beside = _compete(
        tmp_path / "beside",
        monkeypatch,
        faults={f"plan_2_{role}": fault},
        comparison=ABSTAIN,
    )

    assert (beside.status, beside.terminal_class) == (status, single.terminal_class)
    _nothing_landed(beside)


def test_where_one_planner_and_three_planners_still_differ(tmp_path, monkeypatch):
    """Pinned as differences; none of them is parity."""
    # Every planner on its turn limit or a content rejection: permanent with
    # one planner, the competition's own status with three.
    for name, error, status in (
        ("turn_limit", TURNS, "hard_fail_max_turns"),
        ("content_rejected", CONTENT, "hard_fail_content_rejected"),
    ):
        single = _plan_once(
            tmp_path / f"one_{name}", monkeypatch, planner=lambda call: _lost(error)
        )
        three = _compete(
            tmp_path / f"three_{name}", monkeypatch, faults=_each(DRAFTS, _lost(error))
        )
        assert (single.status, single.terminal_class) == (status, "permanent_failure")
        _is_kept(three, NO_CANDIDATE, DRAFT_CALLS)
    mixed = _compete(
        tmp_path / "three_mixed",
        monkeypatch,
        faults={"plan_1": _lost(TURNS), "plan_2": _lost(CONTENT), "plan_3": _lost(TURNS)},
    )
    _is_kept(mixed, NO_CANDIDATE, DRAFT_CALLS)

    # Lost calls beside a refused reply. One planner decides by which call came
    # last: here the lost calls. Three planners: the only candidate was refused.
    single = _plan_once(
        tmp_path / "one_refused_then_lost",
        monkeypatch,
        planner=lambda call: _cites_a_missing_file if call == 1 else _lost(),
    )
    three = _compete(
        tmp_path / "three_refused_beside_lost",
        monkeypatch,
        faults={"plan_1": _cites_a_missing_file, "plan_2": _lost(), "plan_3": _lost()},
    )
    assert (single.status, single.terminal_class) == (
        "planner_infrastructure_failure",
        "inconclusive",
    )
    _is_kept(three, NO_CANDIDATE, DRAFT_CALLS)

    # A planner that stopped on its budget beside refused replies. One planner
    # ends on the budget stop whatever came before it. Three planners: every
    # candidate that existed was refused.
    single = _plan_once(
        tmp_path / "one_refused_then_budget_stop",
        monkeypatch,
        planner=lambda call: _cites_a_missing_file if call == 1 else _lost(BUDGET),
    )
    three = _compete(
        tmp_path / "three_refused_beside_budget_stop",
        monkeypatch,
        faults={
            "plan_1": _lost(BUDGET),
            "plan_2": _says("not JSON"),
            "plan_3": _says("not JSON"),
        },
    )
    assert (single.status, single.terminal_class, single.planner_calls) == (
        "budget_exhausted",
        "budget_exhausted",
        2,
    )
    _is_kept(three, NO_CANDIDATE, DRAFT_CALLS)

    # A Critic ``reject`` followed by a lost Judge: the lost Judge with one
    # planner, a ruled-against draft with three.
    single = _plan_once(
        tmp_path / "one_critic_reject_judge_lost",
        monkeypatch,
        faults={"single_judge": _lost()},
        rulings={"single_critic": "reject"},
    )
    assert (single.status, single.terminal_class) == (
        "judge_infrastructure_failure",
        "inconclusive",
    )

    # Lost calls beside a turn limit. One planner ends on the turn limit as soon
    # as it occurs; with three planners the lost calls name the run.
    single = _plan_once(
        tmp_path / "one_lost_then_turn_limit",
        monkeypatch,
        planner=lambda call: _lost() if call == 1 else _lost(TURNS),
    )
    three = _compete(
        tmp_path / "three_lost_beside_turn_limit",
        monkeypatch,
        faults={"plan_1": _lost(), "plan_2": _lost(), "plan_3": _lost(TURNS)},
    )
    assert (single.status, single.terminal_class, single.planner_calls) == (
        "hard_fail_max_turns",
        "permanent_failure",
        2,
    )
    _is_named(
        three,
        "planner_infrastructure_failure",
        "inconclusive",
        "no planner returned a draft: ",
        DRAFT_CALLS,
    )


# --- a lost call with incomplete usage is an accounting terminal ----------------------


def _openai_compatible_result(
    tmp_path,
    monkeypatch,
    create,
    *,
    toolset=None,
    response_schema=None,
    max_turns=1,
    timeout_seconds=1.0,
):
    """What the OpenAI-compatible adapter returns for one single-attempt call."""
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        "adapter-fixture:\n  input_per_mtok: 0\n  output_per_mtok: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))
    backend = OpenAIBackend(
        model="adapter-fixture",
        base_url="http://127.0.0.1:9/v1",
        api_key="not-needed",
        capability="text" if toolset is None else "read_only",
    )
    if toolset is not None:
        backend.attach_toolset(toolset)
    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    return backend.invoke(
        Invocation(
            system="s",
            user="u",
            tools=None,
            max_turns=max_turns,
            budget_usd=None,
            response_schema=response_schema,
            policy=BackendPolicy(
                retry_budget=1,
                timeout_seconds=timeout_seconds,
                on_cancellation="raise",
                on_max_turns="raise",
            ),
        )
    )


def test_a_lost_planner_call_is_named_only_with_complete_usage(tmp_path, monkeypatch):
    def refuse_connection(**_kwargs):
        raise ConnectionError("connection refused")

    lost = _openai_compatible_result(tmp_path, monkeypatch, refuse_connection)

    # The adapter's classified connection error: retriable, usage unknown.
    assert (lost.error.kind, lost.error.retriable) == ("transport", True)
    assert not lost.completeness.token_usage_complete
    assert not lost.completeness.cost_complete

    single = _plan_once(tmp_path / "one", monkeypatch, planner=lambda call: lambda _: lost)
    three = _compete(
        tmp_path / "three", monkeypatch, faults=_each(DRAFTS, lambda _: lost)
    )

    # Unknown usage is an accounting terminal at both planner counts.
    assert (single.status, single.terminal_class) == (
        "incomplete_accounting",
        "inconclusive",
    )
    assert (three.status, three.reason, three.calls) == (
        "budget_accounting_incomplete",
        "a draft lacks complete execution or accounting evidence",
        DRAFT_CALLS,
    )
    _nothing_landed(three)

    # The same typed error with complete evidence names the run.
    named = _compete(
        tmp_path / "complete", monkeypatch, faults=_each(DRAFTS, _lost(lost.error))
    )

    _is_named(
        named,
        "planner_infrastructure_failure",
        "inconclusive",
        "no planner returned a draft: ",
        DRAFT_CALLS,
    )


def test_drafts_accounted_as_the_gateway_adapter_accounts_them_are_selected(
    tmp_path, monkeypatch
):
    # A planner call with source tools on the OpenAI-compatible route: a tool
    # round, a draft and the schema finalisation, each reply with its usage.
    replies = iter(
        [
            _stub_response("", tool_calls=[_tool_call("c1", "lookup", "{}")]),
            _stub_response("draft"),
            _stub_response('{"tiers": []}'),
        ]
    )
    paid = _openai_compatible_result(
        tmp_path,
        monkeypatch,
        lambda **_kwargs: next(replies),
        toolset=_StubToolSet(),
        response_schema={"type": "object"},
        max_turns=5,
        # Three requests, and no test of the wall: one the clock of a slow
        # runner does not reach.
        timeout_seconds=600.0,
    )

    assert paid.error is None and paid.completeness.complete
    assert paid.pricing_evidence is not None
    assert len(paid.pricing_evidence.segments) == 3

    def accounted_by_the_adapter(result):
        return replace(
            result,
            usage=paid.usage,
            completeness=paid.completeness,
            execution_trace=paid.execution_trace,
            pricing_evidence=paid.pricing_evidence,
        )

    with monkeypatch.context() as patch:
        _script(patch, _each(DRAFTS, accounted_by_the_adapter), {}, None)
        _pool, ledger, _corpus, _spec, outcome, report = harness._run(tmp_path / "three")

    # Three planners need complete receipts with pricing evidence for every
    # call; Architect then reconciles the outcome with the call ledger.
    assert outcome.accepted, (outcome.status, outcome.reason, report)
    architect._require_plan_outcome_pricing_reconciliation(
        outcome=outcome,
        usage_before=CostAccumulator().to_dict(),
        planning_usage=ledger,
        role="competition",
    )


# --- the rule over a closed domain ----------------------------------------------------


_LOST_VERDICT = SimpleNamespace(
    decision="inconclusive",
    findings=(
        SimpleNamespace(
            source="deterministic", category="backend_error", id="backend_transport"
        ),
    ),
)
_RULING_VERDICT = SimpleNamespace(decision="inconclusive", findings=())
_ENDS = (
    ("no_reply", "planner_infrastructure_failure"),
    ("no_reply", "planner_protocol_failure"),
    ("no_reply", "budget_exhausted"),
    ("no_reply", "hard_fail_max_turns"),
    ("refused", None),
    ("refused", "judge_infrastructure_failure"),
    ("open", None),
    ("open", "critic_infrastructure_failure"),
    ("open", "judge_protocol_failure"),
    ("open", "budget_exhausted"),
    # In no table: an unregistered status never names a run.
    ("open", "candidate_validation_failed"),
    # An accounting status has an unjudged class and would pass through.
    ("open", "incomplete_accounting"),
    ("unknown", None),
)
_SELECTIONS = {
    "not_asked": None,
    "abstained": SimpleNamespace(
        error=None, mode="none", candidate_dag=None, verdict=_RULING_VERDICT
    ),
    "synthesis_proposed": SimpleNamespace(
        error=None, mode="synthesize", candidate_dag=object(), verdict=_RULING_VERDICT
    ),
    "bundle_refused": SimpleNamespace(
        error=BUNDLE_REFUSED + "x", mode="none", candidate_dag=None,
        verdict=_RULING_VERDICT,
    ),
    "comparison_lost": SimpleNamespace(
        error=SELECTOR_LOST, mode="none", candidate_dag=None, verdict=_LOST_VERDICT
    ),
}


def test_rule_names_a_run_only_with_a_status_that_is_not_a_ruling():
    rule = competition._terminal_without_ruling
    not_a_ruling = {
        *_outcome.UNJUDGED_TERMINAL_CLASSES,
        _outcome.TerminalClass.BUDGET_EXHAUSTED,
    }
    returned = set()
    for combination in itertools.product(_ENDS, repeat=3):
        ends = [
            (f"plan_{index + 1}", kind, loss)
            for index, (kind, loss) in enumerate(combination)
        ]
        kinds = [kind for _name, kind, _loss in ends]
        # A draft is in the comparison only as a candidate: refused or open.
        candidates = frozenset(
            name for name, kind, _loss in ends if kind in ("refused", "open")
        )
        # Any candidate may have been left out without a review ruling: every
        # subset of the candidates is a compared set, the rest left out.
        subsets = {
            frozenset(chosen)
            for size in range(len(candidates) + 1)
            for chosen in itertools.combinations(sorted(candidates), size)
        }
        for compared in subsets:
            left_out = {
                name: loss or "judge_review_incomplete"
                for name, kind, loss in ends
                if name in candidates - compared
            }
            # Only a left-out draft nothing ruled against may name a run
            # after a ruling, with the reason it was given.
            open_losses = {
                left_out[name]
                for name, kind, _loss in ends
                if name in left_out and kind == "open"
            }
            for answer, selection in _SELECTIONS.items():
                if selection is not None and not compared:
                    continue
                for cancelled, revised in itertools.product((False, True), repeat=2):
                    if revised and answer not in ("abstained", "bundle_refused"):
                        # A revision round runs only after an answered
                        # comparison, or one over drafts all refused.
                        continue
                    named = rule(
                        ends,
                        compared,
                        selection,
                        cancelled,
                        None,
                        lambda role, verdict, corpus: f"{role}_infrastructure_failure",
                        left_out=left_out,
                        reason="kept",
                        revised=revised,
                    )
                    if named is None:
                        continue
                    status, reason = named
                    case = (ends, sorted(compared), answer, cancelled, revised, named)
                    assert reason, case
                    assert _outcome.classify_terminal_status(status) in not_a_ruling, case
                    assert "unknown" not in kinds, case
                    if status == "cancelled":
                        assert cancelled and not revised, case
                        assert answer in ("not_asked", "synthesis_proposed"), case
                        continue
                    # Never when every candidate that existed was ruled
                    # against.
                    assert not candidates or "open" in kinds, case
                    returned.add(status)
                    if revised or answer in ("abstained", "synthesis_proposed"):
                        # After an answered comparison or a revision round,
                        # only a left-out draft's loss, with the kept reason.
                        assert status in open_losses and reason == "kept", case

    assert returned == {
        "planner_infrastructure_failure",
        "planner_protocol_failure",
        "critic_infrastructure_failure",
        "judge_infrastructure_failure",
        "judge_protocol_failure",
        "budget_exhausted",
        # Guaranteed is the class, not this list: see ``_ENDS``.
        "incomplete_accounting",
    }


# --- Architect ------------------------------------------------------------------------


def _architect(repo, monkeypatch, *, faults=None, rulings=None, comparison=None):
    """Run Architect's default three-planner planning on the fixture project."""
    _workspace, root, corpus, _spec = repo
    pools = []
    before = set(corpus.spec_dir.glob("runs/*_architect_*"))

    @contextmanager
    def backend_pool(*args, **kwargs):
        pools.append(harness.Pool())
        yield pools[-1]

    with monkeypatch.context() as patch:
        _script(patch, faults or {}, rulings or {}, comparison)
        patch.setattr(architect, "backend_pool", backend_pool)
        patch.setattr(
            architect, "run_tier", lambda **kwargs: pytest.fail("no plan was accepted")
        )
        exit_code = architect.run_architect(
            spec=corpus.spec_dir, cwd=str(root), budget_usd=10
        )
    (run_dir,) = set(corpus.spec_dir.glob("runs/*_architect_*")) - before
    outcome = json.loads((run_dir / "outcome.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    (pool,) = pools
    return SimpleNamespace(
        exit_code=exit_code,
        status=outcome["detail_status"],
        terminal_class=outcome["terminal_class"],
        failure=(summary["failure_phase"], summary["failure_kind"], summary["decision"]),
        reason=summary.get("reason"),
        calls=[label for label, _ in pool.order],
        published=corpus.latest_spec().tier_dag,
    )


def _is_planning_stop(run, exit_code, status, terminal_class):
    assert (run.exit_code, run.status, run.terminal_class) == (
        exit_code,
        status,
        terminal_class,
    )
    assert run.failure == ("architect_planning", status, "inconclusive")
    assert run.published is None


@pytest.mark.parametrize(
    ("faults", "exit_code", "status", "terminal_class"),
    [
        (_each(DRAFTS, _lost()), 2, "planner_infrastructure_failure", "inconclusive"),
        (_each(DRAFTS, _lost(EVIDENCE)), 2, "planner_protocol_failure", "inconclusive"),
        # Every planner stopped on its budget: exit 1, as with one planner.
        (_each(DRAFTS, _lost(BUDGET)), 1, "budget_exhausted", "budget_exhausted"),
        (_each(CRITICS, _lost()), 2, "critic_infrastructure_failure", "inconclusive"),
        # One lost Judge leaves its draft out; every Judge is lost here.
        (_each(JUDGES, _lost()), 2, "judge_infrastructure_failure", "inconclusive"),
        (_each(JUDGES, _lost(BUDGET)), 1, "budget_exhausted", "budget_exhausted"),
        ({"comparison": _lost()}, 2, "judge_infrastructure_failure", "inconclusive"),
        (
            {"comparison": _says("not a review")},
            2,
            "judge_protocol_failure",
            "inconclusive",
        ),
    ],
    ids=[
        "planners_lost",
        "planner_terminal",
        "planner_budget_stop",
        "critics_lost",
        "judge_lost",
        "judge_budget_stop",
        "comparison_lost",
        "comparison_outside_its_contract",
    ],
)
def test_architect_files_a_three_planner_planning_stop(
    tmp_path, monkeypatch, faults, exit_code, status, terminal_class
):
    run = _architect(harness._repo(tmp_path), monkeypatch, faults=faults)

    _is_planning_stop(run, exit_code, status, terminal_class)


@pytest.mark.parametrize(
    ("fault", "exit_code", "status", "terminal_class"),
    [
        (_lost(), 2, "judge_infrastructure_failure", "inconclusive"),
        (_lost(BUDGET), 1, "budget_exhausted", "budget_exhausted"),
    ],
    ids=["judge_lost", "judge_budget_stop"],
)
def test_architect_files_a_left_out_judge_beside_an_abstaining_comparison(
    tmp_path, monkeypatch, fault, exit_code, status, terminal_class
):
    """Exit code and class of the lost Judge, as before the comparison went ahead."""
    run = _architect(
        harness._repo(tmp_path),
        monkeypatch,
        faults={"plan_2_judge": fault},
        comparison=ABSTAIN,
    )

    _is_planning_stop(run, exit_code, status, terminal_class)
    assert run.calls == [*DRAFT_CALLS, *REVIEW_CALLS, "comparison"]
    assert run.reason == ABSTAINED + _left_out(("plan_2", status))


def test_architect_keeps_a_judged_refusal_and_plans_again_after_a_lost_run(
    tmp_path, monkeypatch
):
    judged = {
        "decoder": dict(faults=_each(DRAFTS, _says("not JSON"))),
        "rejected_and_abstained": dict(
            rulings=_each(JUDGES, "reject"), comparison=ABSTAIN
        ),
        "rejected_and_comparison_lost": dict(
            faults={"comparison": _lost()}, rulings=_each(JUDGES, "reject")
        ),
    }
    for name, scenario in judged.items():
        run = _architect(harness._repo(tmp_path / name), monkeypatch, **scenario)

        # Exit code, status and class of a ruling against every candidate.
        _is_planning_stop(run, 2, KEPT, "contract_error")

    repo = harness._repo(tmp_path / "lost")
    for _attempt in range(2):
        run = _architect(repo, monkeypatch, faults=_each(DRAFTS, _lost()))

        # Nothing is cached for a lost run: the same Corpus plans again.
        _is_planning_stop(run, 2, "planner_infrastructure_failure", "inconclusive")
        assert run.calls == DRAFT_CALLS


SYNTHESIZE = {
    "mode": "synthesize",
    "selected_id": None,
    "selected_digest": None,
    "synthesized_dag": json.loads(_serialize_tier_dag(harness._dag("combined"))),
}


def test_architect_keeps_the_refusal_when_the_revision_review_is_lost(
    tmp_path, monkeypatch
):
    """A lost reviewer of the revised merged plan leaves the judged refusal."""
    scenario = dict(
        faults={
            # The revision splits the merged plan's slice, so its review runs.
            "synthesis_revision": _says(json.dumps(harness._split("combined"))),
            "synthesis_revised_judge": _lost(),
        },
        rulings={**_each(JUDGES, "revise"), "synthesis_judge": "revise"},
        comparison=SYNTHESIZE,
    )
    repo = harness._repo(tmp_path)
    for _attempt in range(2):
        run = _architect(repo, monkeypatch, **scenario)

        # The merged plan's ruling under exit 2, not the lost call's status.
        assert (run.exit_code, run.status, run.terminal_class) == (
            2,
            "candidate_revision_required",
            "contract_error",
        )
        assert run.failure[:2] == ("architect_planning", "candidate_revision_required")
        assert run.published is None
        # One planning in each run: the revision and its review end it.
        assert run.calls == [
            *DRAFT_CALLS,
            *REVIEW_CALLS,
            "comparison",
            "synthesis_critic",
            "synthesis_judge",
            "synthesis_revision",
            "synthesis_revised_critic",
            "synthesis_revised_judge",
        ]


# --- a Claude provider API error inside one draft's call -----------------------


def _claude_draft(monkeypatch, streams, *, retry_budget=3):
    """What the Claude adapter returns for one draft over constructed streams."""
    from tests import test_backends_claude as claude

    with monkeypatch.context() as patch:
        result, queries, _sleeps = claude._invoke_midcall(
            patch, streams, retry_budget=retry_budget
        )
    return result, len(queries)


def test_a_claude_api_error_with_complete_accounting_drops_only_its_draft(
    tmp_path, monkeypatch
):
    from tests import test_backends_claude as claude

    failed, physical = _claude_draft(
        monkeypatch,
        [
            claude._midcall_error_stream(
                claude._MULTIBLOCK,
                claude._RESPONSE_TERMINAL,
                api_error_status=400,
                category="invalid_request",
            )
        ],
    )
    assert physical == 1
    assert failed.error.retriable is False and failed.completeness.complete
    assert failed.pricing_evidence.complete

    run = _compete(tmp_path, monkeypatch, faults={"plan_1": lambda _result: failed})

    assert run.status != "budget_accounting_incomplete", run.reason
    assert run.report["drafts"]["evidence_complete"] is True
    assert run.rows["plan_1"] == "failed"
    # The other drafts go on to review.
    assert {"plan_2_critic", "plan_3_critic"} <= set(run.calls)
    assert "plan_1_critic" not in run.calls


def test_a_claude_draft_retried_after_an_api_error_is_reviewed(tmp_path, monkeypatch):
    from tests import test_backends_claude as claude

    combined, physical = _claude_draft(
        monkeypatch,
        [
            claude._midcall_error_stream(claude._MULTIBLOCK, claude._RESPONSE_TERMINAL),
            claude._clean_stream(claude._CLEAN),
        ],
    )
    assert physical == 2 and combined.error is None
    assert combined.completeness.complete
    assert combined.pricing_evidence.complete
    assert len(combined.pricing_evidence.segments) == 2

    # The adapter's combined account carries the fixture's draft text.
    run = _compete(
        tmp_path,
        monkeypatch,
        faults={
            "plan_1": lambda result: replace(
                combined,
                final_message=result.final_message,
                transcript=result.transcript,
            )
        },
    )

    assert run.status != "budget_accounting_incomplete", run.reason
    assert run.report["drafts"]["evidence_complete"] is True
    # Reviewed and kept as a candidate like any other draft.
    assert run.rows["plan_1"] == "accepted"
    assert "plan_1_critic" in run.calls


def test_a_claude_draft_retried_after_a_first_request_api_error_is_reviewed(
    tmp_path, monkeypatch
):
    from tests import test_backends_claude as claude

    combined, physical = _claude_draft(
        monkeypatch,
        [claude._first_request_error_stream(), claude._clean_stream(claude._CLEAN)],
    )
    assert physical == 2 and combined.error is None
    assert combined.completeness.complete
    # The first attempt billed nothing; its zero segment keeps the combined
    # account complete.
    assert combined.pricing_evidence.complete
    assert len(combined.pricing_evidence.segments) == 2

    run = _compete(
        tmp_path,
        monkeypatch,
        faults={
            "plan_1": lambda result: replace(
                combined,
                final_message=result.final_message,
                transcript=result.transcript,
            )
        },
    )

    assert run.status != "budget_accounting_incomplete", run.reason
    assert run.report["drafts"]["evidence_complete"] is True
    assert run.rows["plan_1"] == "accepted"
    assert "plan_1_critic" in run.calls


# ---------- the test-path probe: restore, rescue and records ----------


def _probe_rows(report):
    return {row["id"]: row for row in report["candidates"]}


def _restore_fails(play, purpose, count):
    from crucible.workflows._plan_test_path_probe import (
        PlanTestPathProbeRestoreError,
    )

    raise PlanTestPathProbeRestoreError("journal restore returned False")


def _leaves_residue(play, purpose, count):
    # A product whose play cannot say the checkout was restored.
    raise OSError("state digest after the play differs from before")


@pytest.mark.parametrize("failure", [_restore_fails, _leaves_residue])
def test_a_probe_restore_failure_ends_the_competition_closed_and_keeps_its_record(
    tmp_path, failure,
):
    from crucible.workflows._plan_test_path_probe import (
        PlanTestPathProbeRestoreError,
    )

    fake, engine = harness._probe(play_edit=failure)
    workspace, root, corpus, spec = harness._repo(tmp_path)
    pool = harness.Pool(
        draft_edit={"plan_1": harness._new_test("tests/ci/test_plan_1.py")},
    )
    ledger = CostAccumulator()
    with pytest.raises(PlanTestPathProbeRestoreError):
        competition.run_plan_competition(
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
            candidate_validator=lambda _dag: (),
            test_path_probe=engine,
        )

    report = json.loads(
        (corpus.spec_dir / "runs/competition/plan_competition.json").read_text()
    )
    assert report["status"] == "plan_test_path_probe_restore_failed"
    assert "did not verify its restore" in report["reason"]
    totals = report["test_path_probe"]
    assert totals["restore_error"] == engine.restore_error
    assert engine.restore_error
    record = totals["reviews"]["plan_1"]
    assert (record["verdict"], record["reason"]) == ("inconclusive", "restore_failed")
    stored = json.loads(corpus.get_artifact(record["record_ref"]))
    assert stored["restore_error"] == engine.restore_error
    assert stored["reason"] == "restore_failed"
    # Nothing reviewed anything after the failed play.
    assert len(fake.calls) == 1
    assert not [
        backend.label
        for backend in pool.backends
        if backend.invocations
        and (backend.label.endswith("_critic") or backend.label.endswith("_judge"))
    ]


def _send_back_others(monkeypatch, *labels):
    harness._send_back(monkeypatch, [f"{label}_judge" for label in labels])


def test_a_draft_the_probe_alone_left_without_a_plan_is_reviewed_once_more(
    tmp_path, monkeypatch,
):
    # The correction gains a path no finding names: the guard refuses it.
    _send_back_others(monkeypatch, "plan_2", "plan_3")
    fake, _engine, pool, _, _outcome_, report = harness._probe_run(
        tmp_path,
        trips=("plan_1",),
        correct={
            "plan_1": harness._moved("plan_1", "tests/other/test_plan_1.py"),
        },
    )

    rows = _probe_rows(report)
    assert rows["plan_1"]["correction"]["status"] == "guard_rejected"
    summary = rows["plan_1"]["test_path_probe"]
    assert summary["sent_back"] is True
    assert summary["rescue"]["status"] == rows["plan_1"]["status"]
    assert summary["rescue"]["accepted"] is True
    assert summary["rescue"]["probe"]["mode"] == "record_only"
    assert summary["rescue"]["probe"]["verdict"] == "hit"
    assert harness._reviewed(pool, "plan_1_probe_rescue") == {
        "plan_1_probe_rescue_critic", "plan_1_probe_rescue_judge",
    }
    totals = report["test_path_probe"]
    assert (totals["rescues"], totals["rescues_accepted"]) == (1, 1)
    # The rescue was probed from the cache: no play beyond the first three.
    assert len(fake.calls) == 3


def test_no_rescue_while_another_draft_entering_the_comparison_was_accepted(
    tmp_path,
):
    _fake, _engine, pool, _, outcome, report = harness._probe_run(
        tmp_path,
        trips=("plan_1",),
        correct={
            "plan_1": harness._moved("plan_1", "tests/other/test_plan_1.py"),
        },
    )

    assert outcome.accepted
    rows = _probe_rows(report)
    assert rows["plan_1"]["correction"]["status"] == "guard_rejected"
    assert rows["plan_1"]["test_path_probe"]["rescue"] is None
    assert report["test_path_probe"]["rescues"] == 0
    assert not harness._labels(pool, "plan_1_probe_rescue_critic")


def test_a_corrected_draft_its_reviewers_refuse_gets_no_rescue(
    tmp_path, monkeypatch,
):
    _send_back_others(monkeypatch, "plan_1_corrected", "plan_2", "plan_3")
    _fake, _engine, pool, _, _outcome_, report = harness._probe_run(
        tmp_path,
        trips=("plan_1",),
        correct={
            "plan_1": harness._moved("plan_1", "tests/unit/test_plan_1.py"),
        },
        options={"max_plan_revisions": 0},
    )

    rows = _probe_rows(report)
    assert rows["plan_1"]["correction"]["status"] == "corrected"
    assert rows["plan_1"]["test_path_probe"]["cleared_by_correction"] is True
    assert rows["plan_1"]["test_path_probe"]["rescue"] is None
    assert report["test_path_probe"]["rescues"] == 0
    assert not harness._labels(pool, "plan_1_probe_rescue_critic")
    assert report["test_path_probe"]["planning_stop_after_send_back"] is (
        report["status"] != "accepted"
    )


def _synthesis_probe_run(tmp_path, **kwargs):
    return harness._probe_run(
        tmp_path,
        trips=(),
        synthesis=True,
        synthesized=harness._payload(
            "combined", harness._new_test("tests/ci/test_combined.py")
        ),
        **kwargs,
    )


def test_a_synthesis_correction_without_allowance_is_no_stop_and_is_rescued(
    tmp_path, monkeypatch,
):
    monkeypatch.setattr(competition, "_DRAFT_CORRECTION_SHARE", 0.0)
    _fake, _engine, pool, _, outcome, report = _synthesis_probe_run(tmp_path)

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    synthesis = report["synthesis"]
    assert synthesis["correction"]["status"] == "budget_exhausted"
    assert synthesis["correction"]["cost_usd"] == 0
    assert not harness._labels(pool, "synthesis_correction")
    assert synthesis["test_path_probe"]["verdict"] == "hit"
    assert synthesis["test_path_probe"]["mode"] == "blocking"
    assert synthesis["test_path_probe"]["rescue"]["accepted"] is True
    assert synthesis["accepted"] is True
    assert harness._reviewed(pool, "synthesis_probe_rescue")
    totals = report["test_path_probe"]
    assert (totals["rescues"], totals["rescues_accepted"]) == (1, 1)
    assert totals["planning_stop_after_send_back"] is False


def test_a_synthesis_rescue_is_paid_from_the_half_kept_back(tmp_path, monkeypatch):
    # A 0.50 USD phase: the correction may spend 0.25, the rescue keeps 0.25.
    monkeypatch.setattr(competition, "_SYNTHESIS_REVIEW_SHARE", 0.125)
    _fake, _engine, pool, _, outcome, report = _synthesis_probe_run(
        tmp_path,
        correct={
            "synthesis": harness._reply(
                harness._payload(
                    "combined", harness._new_test("tests/unit/test_combined.py")
                ),
                cost=0.25,
            ),
        },
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    synthesis = report["synthesis"]
    assert synthesis["correction"]["status"] == "corrected"
    # The correction spent its half: no allowance was left for the recheck,
    # which is no stop; the plan as proposed was reviewed from the reserve.
    assert not harness._reviewed(pool, "synthesis_corrected")
    assert harness._reviewed(pool, "synthesis_probe_rescue")
    assert synthesis["test_path_probe"]["rescue"]["accepted"] is True
    assert report["status"] == "accepted"


def test_a_corrected_synthesis_its_reviewers_refuse_gets_no_rescue(
    tmp_path, monkeypatch,
):
    harness._send_back(monkeypatch, ["synthesis_corrected_judge"])
    _fake, _engine, pool, _, outcome, report = _synthesis_probe_run(
        tmp_path,
        correct={
            "synthesis": harness._moved("combined", "tests/unit/test_combined.py"),
        },
        options={"max_plan_revisions": 0},
    )

    synthesis = report["synthesis"]
    assert synthesis["correction"]["status"] == "corrected"
    assert harness._reviewed(pool, "synthesis_corrected")
    # The reviewers' ruling on the corrected plan stands: no rescue review.
    assert synthesis["accepted"] is False
    assert synthesis["test_path_probe"]["rescue"] is None
    assert not harness._labels(pool, "synthesis_probe_rescue_critic")
    assert not harness._labels(pool, "synthesis_probe_rescue_judge")
    totals = report["test_path_probe"]
    assert (totals["rescues"], totals["rescue_budget_exhausted"]) == (0, 0)
    assert not outcome.accepted
    assert report["status"] != "accepted"


def test_a_synthesis_the_probe_and_another_finding_rejected_takes_the_ordinary_correction(
    tmp_path, monkeypatch,
):
    # Not the probe alone: no reserve and no allowance relief, so a budget
    # denial of the one correction stays a typed stop.
    monkeypatch.setattr(competition, "_DRAFT_CORRECTION_SHARE", 0.0)
    _fake, _engine, pool, corpus, outcome, report = harness._probe_run(
        tmp_path,
        trips=(),
        synthesis=True,
        synthesized=harness._payload(
            "combined",
            harness._new_test("tests/ci/test_combined.py"),
            harness._loosely,
        ),
        correct={
            "synthesis": lambda _invocation: pytest.fail("no allowance is left"),
        },
        options={"candidate_validator": harness._loose_validator()},
    )

    synthesis = report["synthesis"]
    assert synthesis["test_path_probe"]["verdict"] == "hit"
    assert synthesis["test_path_probe"]["sent_back"] is True
    entry = synthesis["correction"]
    first_gate = corpus.get_record(
        harness._first_gate(corpus, entry), as_type=competition.Verdict
    )
    assert sorted(finding.category for finding in first_gate.findings) == [
        "read_only_source_invalid", "test_path_trips_existing",
    ]
    assert entry["status"] == "budget_exhausted" and entry["cost_usd"] == 0
    assert (outcome.status, outcome.reason) == (
        "budget_exhausted",
        "no budget allowance left for the synthesis correction",
    )
    assert synthesis["test_path_probe"]["rescue"] is None
    assert not harness._labels(pool, "synthesis_probe_rescue_critic")
    assert report["test_path_probe"]["rescues"] == 0


def test_the_probe_records_are_complete_and_decode(tmp_path):
    from crucible.workflows._plan_test_path_probe import PLAN_TEST_PATH_PROBE_SCHEMA

    _fake, engine, _, corpus, _outcome_, report = harness._probe_run(
        tmp_path,
        correct={
            "plan_2": harness._moved("plan_2", "tests/unit/test_plan_2.py"),
        },
    )

    totals = report["test_path_probe"]
    assert set(totals) == {
        "schema", "identity", "plays", "play_cap", "wall_seconds", "send_backs",
        "cleared_by_correction", "still_tripping_after_correction", "rescues",
        "rescues_accepted", "rescue_budget_exhausted",
        "planning_stop_after_send_back", "inconclusive", "not_probed",
        "restore_error", "reviews",
    }
    assert totals["schema"] == PLAN_TEST_PATH_PROBE_SCHEMA
    assert totals["identity"] == dict(engine.identity)
    assert totals["play_cap"] == 12
    assert isinstance(totals["wall_seconds"], float)
    assert set(totals["reviews"]) == {
        "plan_1", "plan_2", "plan_3", "plan_2_corrected",
    }
    summary = _probe_rows(report)["plan_2"]["test_path_probe"]
    assert set(summary) == {
        "verdict", "reason", "mode", "new_test_paths", "tripping_paths",
        "failing_test_ids", "plays", "record_ref", "sent_back",
        "cleared_by_correction", "rescue", "corrected",
    }
    for entry in totals["reviews"].values():
        stored = json.loads(corpus.get_artifact(entry["record_ref"]))
        assert stored["schema"] == PLAN_TEST_PATH_PROBE_SCHEMA
        assert (stored["verdict"], stored["reason"]) == (
            entry["verdict"], entry["reason"],
        )
    hit = json.loads(corpus.get_artifact(summary["record_ref"]))
    assert [group["paths"] for group in hit["groups"]] == [["tests/ci/test_plan_2.py"]]
    assert [play["purpose"] for play in hit["plays"]] == [
        "probe", "group", "alternatives",
    ]


def test_a_candidate_assays_own_gate_refused_is_counted_as_not_probed(tmp_path):
    def transform(dag):
        if any(slice_.id == "plan_2" for tier in dag.tiers for slice_ in tier.slices):
            raise ValueError("fixture transform refusal")
        return dag

    fake, _engine, _, _, _outcome_, report = harness._probe_run(
        tmp_path, options={"candidate_transform": transform},
    )

    rows = _probe_rows(report)
    assert rows["plan_2"]["status"] == "candidate_transform_failed"
    assert rows["plan_2"]["test_path_probe"] == {
        "verdict": None,
        "mode": "blocking",
        "not_probed": "assay_gate",
        "sent_back": False,
        "cleared_by_correction": None,
        "rescue": None,
    }
    assert report["test_path_probe"]["not_probed"] == {"assay_gate": 1}
    assert fake.calls == []
