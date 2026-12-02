# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Retained single-attempt review inputs must agree before offline interpretation."""

import json
import math
from dataclasses import asdict, dataclass, replace
from decimal import Decimal
from types import SimpleNamespace

import pytest
from assay import (
    ExecutionCompleteness,
    UsagePricingEvidence,
    UsagePricingSegment,
    ValidationRuleset,
)
from assay.corpus.store import Corpus
from assay.primitives.plan import _serialize_tier_dag
from assay.primitives.review import _failure_coverage, _synthetic_failure_finding
from assay.primitives.validate import validate

from crucible import rubrics
from crucible.workflows import _retained_plan_review as retained
from crucible.workflows._retained_plan_review import (
    _check_capture,
    _json,
    _parse_pass,
    _ref,
    _role_receipt,
)
from crucible.workflows._review import (
    _assay_response_repair_policy,
    _normalize_strict_coverage,
)
from .test_plan_provenance import _dag, _spec


class ArtifactStore:
    def __init__(self):
        self.artifacts = {}

    def add(self, data):
        raw = json.dumps(data).encode()
        ref = _ref(raw)
        self.artifacts[ref] = raw
        return ref

    def get_artifact_bounded(self, ref, *, max_bytes):
        data = self.artifacts[ref]
        assert len(data) <= max_bytes
        return data


def judge_receipt(path, change, role="judge"):
    """Make two independently encoded sources for the same single paid turn."""
    critic = role == "critic"
    cost = 1.5 if critic else 2.5
    store = ArtifactStore()
    response = '{"decision":"pass"}'
    transcript = [{"role": "assistant", "content": response}]
    complete = ExecutionCompleteness(
        token_usage_complete=True,
        cost_complete=True,
        terminal_complete=True,
        trace_complete=True,
    )
    tokens = {
        "input_tokens": 18,
        "output_tokens": 9,
        "cache_creation_tokens": 0,
        "cache_read_tokens": 3,
    }
    evidence = UsagePricingEvidence(
        segments=(UsagePricingSegment(**tokens, cost_usd=cost),), complete=True
    )
    prompt_ref = store.add({"user": "prompt"})
    attempt = {
        **tokens,
        "attempt": 0,
        "repair_cause": None,
        "cost_usd": cost,
        "accounting_debt": "",
        "rendered_prompt_ref": prompt_ref,
        "raw_response_ref": _ref(response.encode()),
        "raw_response_bytes": len(response.encode()),
        "usage_scope": "logical_call_aggregate",
        "execution_completeness": asdict(complete),
    }
    telemetry = {
        "schema_version": "crucible.review-call-telemetry.v1",
        "terminal_reason": (
            "complete_first_attempt"
            if critic
            else "budget_exhausted_after_deterministic_terminal"
        ),
        "rubric": "plan_" + role,
        "accounting_debt": [],
        "attempts": [attempt],
        "total_cost_usd": cost,
        **{"total_" + key: n for key, n in tokens.items()},
        "execution_completeness": asdict(complete),
    }
    result = {
        "error": (
            None
            if critic
            else {"kind": "budget_exhausted", "retriable": False, "http_status": None}
        ),
        "stop_reason": "end_turn" if critic else "budget_exhausted",
        "final_message": response,
        "transcript": transcript.copy(),
        "usage": {**tokens, "cost_usd": cost, "cost_bounds": None},
        "pricing_evidence": asdict(evidence),
    }
    stub = {
        "schema_version": "crucible.sdk-debug.v2",
        "parse_authority": "diagnostic_only",
        "backend": "codex",
        "seq": 0 if critic else 1,
        "attempt": 0,
        "re_raised": False,
        "traceback": None,
        "invocation": {"budget_usd": 2.0, "tools": []},
    }
    change(telemetry, result, stub)
    raw = json.dumps(
        {
            "schema_version": "crucible.sdk-debug-result-artifact.v2",
            "parse_authority": "diagnostic_only",
            "result": result,
        }
    ).encode()
    relative = "sdk_artifacts/" + _ref(raw)[7:] + ".json"
    stub.update(full_redacted_result_ref=_ref(raw), full_redacted_result_path=relative)
    (path / "sdk_artifacts").mkdir()
    (path / relative).write_bytes(raw)
    (path / f"sdk_{stub['seq']:04d}_codex.json").write_text(json.dumps(stub))
    record = SimpleNamespace(
        **tokens,
        cost_usd=cost,
        backend_name="codex",
        rubric="plan_" + role,
        transcript_ref=store.add(transcript),
        rendered_prompt_ref=prompt_ref,
        artifacts={"review_call_telemetry": store.add(telemetry)},
        pricing_evidence=evidence,
        execution_completeness=complete,
    )
    return store, record


def test_original_budget_only_receipt(tmp_path):
    store, record = judge_receipt(tmp_path, lambda *args: None)
    response, _ = _role_receipt(store, record, "judge", tmp_path, 2.0)
    assert response == '{"decision":"pass"}'


@pytest.mark.parametrize(
    "mutation",
    [
        lambda tel, res, stub: tel["attempts"].append(tel["attempts"][0]),
        lambda tel, res, stub: tel.update(terminal_reason="schema_failure"),
        lambda tel, res, stub: tel["attempts"][0].update(
            raw_response_ref=_ref(b"different response")
        ),
        lambda tel, res, stub: res["error"].update(kind="transport_error"),
        lambda tel, res, stub: res["error"].update(retriable=True),
        lambda tel, res, stub: res.update(
            transcript=[{"role": "user", "content": res["final_message"]}]
        ),
        lambda tel, res, stub: res["usage"].update(cost_usd=2.501),
        lambda tel, res, stub: stub["invocation"].update(budget_usd=3.0),
        lambda tel, res, stub: stub.update(re_raised=True),
        lambda tel, res, stub: stub["invocation"].update(tools=["execute"]),
        lambda tel, res, stub: tel.update(total_input_tokens=19),
    ],
)
def test_mismatched_or_ambiguous_paid_history_is_refused(tmp_path, mutation):
    store, record = judge_receipt(tmp_path, mutation)
    with pytest.raises(ValueError, match="retained plan review"):
        _role_receipt(store, record, "judge", tmp_path, 2.0)


def test_bounded_sdk_text_links_actual_prompt_digest():
    text = "original prompt"
    capture = {
        "json_pointer": "/invocation/user",
        "original_chars": len(text),
        "redacted_sha256": _ref(text.encode()),
    }
    _check_capture({"text_captures": [capture]}, "/invocation/user", text)
    for changes in (
        [capture, capture],
        [{**capture, "redacted_sha256": _ref(b"altered prompt")}],
    ):
        with pytest.raises(ValueError, match="differ"):
            _check_capture({"text_captures": changes}, "/invocation/user", text)


@pytest.mark.parametrize("encoded", [b'{"pass":true,"pass":false}', b'{"charge":NaN}'])
def test_ambiguous_json_refused(encoded):
    with pytest.raises(ValueError):
        _json(encoded)


def parse_judge(transform, *, declared_extra=()):
    rubric = rubrics.load("plan_judge")
    artifact = '{"tier_id":"test"}'
    context = {
        "spec_intent": "Verify receipt evidence",
        "spec_constraints": "[]",
        "spec_done_criteria": "[]",
        "prior_critic_findings": "[]",
        "prior_judge_findings": "[]",
    }
    required = ("artifact", *("context:" + key for key in context))
    # A supplied source outside the required inventory, as a real plan
    # review supplies its captured read-only sources.
    context["read_only_sources"] = "Captured context"
    sources = {
        "artifact": artifact,
        **{"context:" + key: value for key, value in context.items()},
    }
    evidence = {
        "source_id": "artifact",
        "kind": "current_state",
        "location": f"chars:0-{len(artifact)}",
        "excerpt": artifact,
    }
    response = {
        "schema_version": "assay.review.v2",
        "decision": "pass",
        "reasoning": "Reviewed each criterion.",
        "coverage": {
            "complete": True,
            "omissions": [],
            "sources_reviewed": [*required, *declared_extra],
        },
        "findings": [],
        "criterion_results": [
            {
                "criterion_id": criterion,
                "outcome": "satisfied",
                "reasoning": "The source confirms the review.",
                "headline": index == 0,
                "evidence": [evidence.copy()],
            }
            for index, criterion in enumerate(rubric.required_criteria)
        ],
    }
    return _parse_pass(
        transform(response),
        rubric,
        _assay_response_repair_policy(
            backend=None, rollout="anchors", chunk_protocol=False
        ),
        sources,
        required,
        context,
    )


def test_complete_review_requires_actual_criteria_and_coverage():
    verdict = parse_judge(json.dumps)
    assert verdict.decision == "pass"
    assert len(verdict.criterion_results) == 4


@pytest.mark.parametrize(
    ("transform", "message"),
    [
        (lambda row: json.dumps(row) + " trailing text", "one complete pass object"),
        (
            lambda row: json.dumps({**row, "decision": "revise"}),
            "one complete pass object",
        ),
        (
            lambda row: json.dumps(
                {**row, "criterion_results": row["criterion_results"][:-1]}
            ),
            "missing declared criteria",
        ),
        (
            lambda row: json.dumps(
                {**row, "coverage": {**row["coverage"], "complete": False}}
            ),
            "requires at least one omission",
        ),
        (
            lambda row: json.dumps(
                {
                    **row,
                    "coverage": {**row["coverage"], "sources_reviewed": ["artifact"]},
                }
            ),
            "missing required sources",
        ),
        (
            lambda row: json.dumps(row).replace('{"tier_id":', '{"unused":', 1)
            + "{}",
            "one complete pass object",
        ),
        (
            lambda row: (
                json.dumps(row)
                .replace("chars:0-18", "chars:99-117")
                .replace("test", "unrecorded")
            ),
            "verbatim substring",
        ),
    ],
)
def test_reject_content_outside_rubric_or_sources(transform, message):
    with pytest.raises(ValueError, match=message):
        parse_judge(transform)


def _reordered_sources(row):
    row["coverage"]["sources_reviewed"].reverse()
    return json.dumps(row)


@pytest.mark.parametrize(
    ("transform", "declared_extra"),
    [(_reordered_sources, ()), (json.dumps, ("context:read_only_sources",))],
)
def test_tool_less_source_inventory_is_normalized_as_the_paid_review_does(
    transform, declared_extra
):
    verdict = parse_judge(transform, declared_extra=declared_extra)
    assert verdict.decision == "pass"
    assert verdict.coverage.sources_reviewed == (
        "artifact",
        "context:spec_intent",
        "context:spec_constraints",
        "context:spec_done_criteria",
        "context:prior_critic_findings",
        "context:prior_judge_findings",
    )


@dataclass(frozen=True)
class _TypedReply:
    rubric: str
    coverage: object
    transcript_ref: object = None
    artifacts: tuple = ()


def test_tool_less_normalization_matches_the_paid_reviewer():
    # The retained parse does its own replacement so it never depends on code
    # added to the paid reviewer later; pin that both produce the same coverage.
    retained_verdict = parse_judge(
        _reordered_sources, declared_extra=("context:read_only_sources",)
    )
    declared = replace(
        retained_verdict.coverage,
        sources_reviewed=(
            "context:read_only_sources",
            *reversed(retained_verdict.coverage.sources_reviewed),
        ),
    )
    stored = []
    corpus = SimpleNamespace(
        put_artifact=lambda data, **kwargs: stored.append(data) or "sha256:" + "0" * 64
    )
    paid = _normalize_strict_coverage(
        corpus=corpus,
        verdict=_TypedReply(rubric="plan_judge", coverage=declared),
        required_source_ids=retained_verdict.coverage.sources_reviewed,
        obligations_ref="sha256:" + "1" * 64,
        attempt=1,
    )
    assert len(stored) == 1
    assert paid.coverage == retained_verdict.coverage


def test_original_critic_receipt(tmp_path):
    store, record = judge_receipt(tmp_path, lambda *args: None, role="critic")
    response, stub = _role_receipt(store, record, "critic", tmp_path, 2.0)
    assert response == '{"decision":"pass"}' and stub["seq"] == 0


@pytest.mark.parametrize(
    ("mutation", "budget", "message"),
    [
        (lambda tel, res, stub: res.update(stop_reason="budget_exhausted"), 2.0,
         "critic did not complete within budget"),
        (lambda tel, res, stub: None, 1.5, "critic did not complete within budget"),
        (lambda tel, res, stub: tel.update(terminal_reason="schema_failure"), 2.0,
         "ineligible review telemetry"),
    ],
)
def test_incomplete_or_overrun_critic_is_refused(tmp_path, mutation, budget, message):
    def change(tel, res, stub):
        stub["invocation"]["budget_usd"] = budget
        mutation(tel, res, stub)

    store, record = judge_receipt(tmp_path, change, role="critic")
    with pytest.raises(ValueError, match=message):
        _role_receipt(store, record, "critic", tmp_path, budget)


# A recorded total whose shortest decimal form needs more than six fractional
# digits: the critic and judge charges of one cached plan review.
_CRITIC_COST = 0.26502675000000003
_JUDGE_COST = 1.13767775
_RECORDED_TOTAL = "1.4027045"


def retained_pair(tmp_path, monkeypatch, *, critic_changes=None, judge_changes=None):
    """Store a critic pass and a post-call judge budget stop for one candidate.

    The role receipts and prompt reconstruction have their own tests above;
    here they return a pass reply so the pair-level checks run on their own.
    """
    corpus = Corpus(tmp_path / "corpus")
    spec, dag = _spec(), _dag()
    raw = _serialize_tier_dag(dag)
    captured = b"captured read-only sources"
    monkeypatch.setattr(
        retained, "capture_read_only_sources", lambda *args, **kwargs: captured
    )
    artifact_ref = corpus.put_artifact(raw, kind="plan_candidates")
    context_ref = corpus.put_artifact(captured, kind="plan_source_contexts")
    obligations_ref = corpus.put_artifact(b"{}", kind="review_obligations")
    base = validate(spec, ruleset=ValidationRuleset(name="fixture", rule_ids=()))
    critic = replace(
        base,
        kind="critic",
        rubric="plan_critic",
        decision="pass",
        findings=(),
        reasoning="The candidate satisfies every criterion.",
        model_name="reviewer",
        artifact_ref=artifact_ref,
        artifacts={"plan_source_context": context_ref},
        cost_usd=_CRITIC_COST,
    )
    stored_critic = replace(critic, **(critic_changes or {}))
    reason = "backend error: budget_exhausted — verdict cannot be issued"
    judge = replace(
        base,
        kind="judge",
        rubric="plan_judge",
        decision="inconclusive",
        criterion_results=(),
        findings=(
            _synthetic_failure_finding(
                id="backend_budget_exhausted",
                category="backend_error",
                reason="recipe must retry or escalate",
                excerpt=reason,
            ),
        ),
        reasoning=reason,
        coverage=_failure_coverage(
            total_chars=len(raw), reviewed_chars=len(raw), reason=reason
        ),
        model_name="reviewer",
        artifact_ref=artifact_ref,
        artifacts={
            "plan_source_context": context_ref,
            "review_obligations": obligations_ref,
        },
        cost_usd=_JUDGE_COST,
    )
    judge = replace(judge, **(judge_changes or {}))
    calls = []

    def role_receipt(corpus_, record, role, source_run, budget):
        calls.append((role, budget))
        return '{"decision":"pass"}', {}

    def parse_role(corpus_, record, role, context, response, stub):
        return SimpleNamespace(
            decision="pass",
            findings=(),
            coverage=critic.coverage,
            criterion_results=critic.criterion_results,
            reasoning=critic.reasoning,
        )

    monkeypatch.setattr(retained, "_role_receipt", role_receipt)
    monkeypatch.setattr(retained, "_parse_role", parse_role)
    refs = tuple(
        corpus.put_record(v, kind="verdicts") for v in (stored_critic, judge)
    )

    def verify(accepted=_RECORDED_TOTAL):
        return retained.verify_retained_reviews(
            corpus,
            base_spec=spec,
            candidate=dag,
            critic_ref=refs[0],
            judge_ref=refs[1],
            product=tmp_path,
            source_run=tmp_path,
            requested_usd=Decimal("1"),
            accepted_actual_usd=Decimal(accepted),
        )

    return verify, calls, refs


def test_retained_pair_with_exact_recorded_charge_is_reinterpreted(
    tmp_path, monkeypatch
):
    verify, calls, refs = retained_pair(tmp_path, monkeypatch)
    assert str(math.fsum((_CRITIC_COST, _JUDGE_COST))) == _RECORDED_TOTAL
    verdict = verify()
    assert verdict.decision == "pass" and not verdict.findings
    assert verdict.cost_usd == 0 and verdict.kind == "judge"
    assert verdict.artifacts["retained_critic"] == refs[0]
    assert verdict.artifacts["retained_judge"] == refs[1]
    assert calls == [("critic", 1.0), ("judge", 1.0 - _CRITIC_COST)]


@pytest.mark.parametrize(
    ("critic_changes", "judge_changes", "accepted", "message"),
    [
        ({}, {}, "1.402705", "settled amounts disagree"),
        ({}, {}, "1.40270450000000001", "settled amounts disagree"),
        ({"decision": "revise"}, {}, _RECORDED_TOTAL, "terminal pair is ineligible"),
        ({}, {"decision": "pass"}, _RECORDED_TOTAL, "terminal pair is ineligible"),
        ({}, {"reasoning": "judge stopped"}, _RECORDED_TOTAL,
         "terminal pair is ineligible"),
        ({"artifact_ref": "sha256:" + "0" * 64}, {}, _RECORDED_TOTAL,
         "historical critic identity or candidate/source bytes disagree"),
        ({"reasoning": "A different typed critic."}, {}, _RECORDED_TOTAL,
         "typed critic differs from its parsed response"),
    ],
)
def test_ineligible_retained_pair_is_refused(
    tmp_path, monkeypatch, critic_changes, judge_changes, accepted, message
):
    verify, _, _ = retained_pair(
        tmp_path,
        monkeypatch,
        critic_changes=critic_changes,
        judge_changes=judge_changes,
    )
    with pytest.raises(ValueError, match=message):
        verify(accepted)


def test_retained_policy_record_tolerates_only_later_fields_at_default():
    requested = _assay_response_repair_policy(
        backend=None, rollout="anchors", chunk_protocol=False
    )
    policy = replace(requested, materialize_source_anchors=False)
    current = asdict(policy)
    before_field = {
        key: value
        for key, value in current.items()
        if key != "drop_unresolved_source_anchor_evidence"
    }

    assert retained._same_repair_policy(current, policy)
    assert retained._same_repair_policy(before_field, policy)
    assert not retained._same_repair_policy(
        before_field, replace(policy, drop_unresolved_source_anchor_evidence=True)
    )
    assert not retained._same_repair_policy(
        {**current, "drop_unresolved_source_anchor_evidence": True}, policy
    )
    assert not retained._same_repair_policy(
        {
            key: value
            for key, value in current.items()
            if key != "require_source_anchors"
        },
        policy,
    )
    assert not retained._same_repair_policy({**current, "unknown": False}, policy)
    assert not retained._same_repair_policy(None, policy)
