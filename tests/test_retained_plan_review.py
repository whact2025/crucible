# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Retained single-attempt review inputs must agree before offline interpretation."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
from assay import ExecutionCompleteness, UsagePricingEvidence, UsagePricingSegment

from crucible import rubrics
from crucible.workflows._retained_plan_review import (
    _check_capture,
    _json,
    _parse_pass,
    _ref,
    _role_receipt,
)
from crucible.workflows._review import _assay_response_repair_policy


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


def judge_receipt(path, change):
    """Make two independently encoded sources for the same single paid turn."""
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
        segments=(UsagePricingSegment(**tokens, cost_usd=2.5),), complete=True
    )
    prompt_ref = store.add({"user": "prompt"})
    attempt = {
        **tokens,
        "attempt": 0,
        "repair_cause": None,
        "cost_usd": 2.5,
        "accounting_debt": "",
        "rendered_prompt_ref": prompt_ref,
        "raw_response_ref": _ref(response.encode()),
        "raw_response_bytes": len(response.encode()),
        "usage_scope": "logical_call_aggregate",
        "execution_completeness": asdict(complete),
    }
    telemetry = {
        "schema_version": "crucible.review-call-telemetry.v1",
        "terminal_reason": "budget_exhausted_after_deterministic_terminal",
        "rubric": "plan_judge",
        "accounting_debt": [],
        "attempts": [attempt],
        "total_cost_usd": 2.5,
        **{"total_" + key: n for key, n in tokens.items()},
        "execution_completeness": asdict(complete),
    }
    result = {
        "error": {"kind": "budget_exhausted", "retriable": False, "http_status": None},
        "stop_reason": "budget_exhausted",
        "final_message": response,
        "transcript": transcript.copy(),
        "usage": {**tokens, "cost_usd": 2.5, "cost_bounds": None},
        "pricing_evidence": asdict(evidence),
    }
    stub = {
        "schema_version": "crucible.sdk-debug.v2",
        "parse_authority": "diagnostic_only",
        "backend": "codex",
        "seq": 1,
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
    (path / "sdk_0001_codex.json").write_text(json.dumps(stub))
    record = SimpleNamespace(
        **tokens,
        cost_usd=2.5,
        backend_name="codex",
        rubric="plan_judge",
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


def parse_judge(transform):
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
            "sources_reviewed": list(required),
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
    "transform",
    [
        lambda row: json.dumps(row) + " trailing text",
        lambda row: json.dumps({**row, "decision": "revise"}),
        lambda row: json.dumps(
            {**row, "criterion_results": row["criterion_results"][:-1]}
        ),
        lambda row: json.dumps(
            {**row, "coverage": {**row["coverage"], "complete": False}}
        ),
        lambda row: json.dumps(
            {**row, "coverage": {**row["coverage"], "sources_reviewed": ["artifact"]}}
        ),
        lambda row: json.dumps(row).replace('{"tier_id":', '{"unused":', 1) + "{}",
        lambda row: (
            json.dumps(row)
            .replace("chars:0-18", "chars:99-117")
            .replace("test", "unrecorded")
        ),
    ],
)
def test_reject_content_outside_rubric_or_sources(transform):
    with pytest.raises(ValueError):
        parse_judge(transform)
