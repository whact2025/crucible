# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Verify a paid, single-round plan review from its immutable evidence.

The only supported terminal is a completed first critic and first judge,
with a deterministic post-call budget refusal on the judge. The caller
authenticates the published run, predecessor and sponsor authority.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, replace
from decimal import Decimal
from pathlib import Path

from assay import Spec, TierDAG, Usage, Verdict
from assay.corpus.store import Corpus, decode_dataclass
from assay.primitives.plan import (
    _DEFAULT_POLICY,
    _effective_slice_cap,
    _plan_review_constraints_context,
    _serialize_tier_dag,
)
from assay.primitives.review import (
    _DETERMINISTIC_EVIDENCE_SYSTEM_SUFFIX,
    _MAX_ARTIFACT_CHARS,
    _canonicalize_review_response,
    _extract_json_object,
    _parse_response,
    _reject_unresolved_machine_locations,
    _untrusted_source_frame,
)

from crucible import rubrics
from crucible.common.authority_io import read_exact_regular
from crucible.common.read_only_sources import capture_read_only_sources
from ._review import (
    _assay_response_repair_policy,
    _obligations_rubric,
    _review_obligations_envelope,
)
from .plan import _source_evidence_rubric


def _require(condition, message):
    if not condition:
        raise ValueError(f"retained plan review: {message}")


def _ref(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


# Repair-policy fields added after reviews were retained, each with the only
# value a record written before the field existed can stand for.
_POLICY_FIELDS_ADDED_AFTER_RETENTION = {
    "drop_unresolved_source_anchor_evidence": False,
}


def _same_repair_policy(recorded, policy):
    """Match a recorded policy, allowing a closed set of later fields at default."""

    expected = asdict(policy)
    if not isinstance(recorded, dict) or not set(recorded) <= set(expected):
        return False
    return all(
        recorded[key] == value
        if key in recorded
        else (
            key in _POLICY_FIELDS_ADDED_AFTER_RETENTION
            and value is _POLICY_FIELDS_ADDED_AFTER_RETENTION[key]
        )
        for key, value in expected.items()
    )


def _json(raw):
    def unique(pairs):
        value = dict(pairs)
        _require(len(value) == len(pairs), "duplicate JSON keys")
        return value

    def reject_constant(value):
        raise ValueError(f"non-finite JSON value: {value}")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)


def _bound(corpus, ref):
    _require(
        isinstance(ref, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", ref),
        "invalid artifact reference",
    )
    raw = corpus.get_artifact_bounded(ref, max_bytes=8 * 1024 * 1024)
    _require(_ref(raw) == ref, "artifact digest mismatch")
    return raw


def _read_run_json(path, expected_ref=None):
    raw, _ = read_exact_regular(path, maximum=8 * 1024 * 1024, allow_empty=False)
    if expected_ref is not None:
        _require(_ref(raw) == expected_ref, "SDK artifact digest mismatch")
    return _json(raw)


def _role_receipt(corpus, record, role, source_run, budget):
    """Bind debug corroboration to authoritative typed transcript/telemetry."""
    seq = 0 if role == "critic" else 1
    name = record.backend_name
    _require(
        isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9_-]+", name),
        "invalid backend identity",
    )
    stub = _read_run_json(source_run / f"sdk_{seq:04d}_{name}.json")
    _require(
        stub["schema_version"] == "crucible.sdk-debug.v2"
        and stub["backend"] == name
        and stub["seq"] == seq
        and stub["attempt"] == 0
        and stub["re_raised"] is False
        and stub["traceback"] is None
        and stub["parse_authority"] == "diagnostic_only",
        "unexpected SDK attempt",
    )
    ref = stub["full_redacted_result_ref"]
    _require(
        isinstance(ref, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", ref),
        "invalid SDK result reference",
    )
    relative = "sdk_artifacts/" + ref[7:] + ".json"
    _require(stub["full_redacted_result_path"] == relative, "unbound SDK result path")
    full = _read_run_json(source_run / relative, ref)
    _require(
        full["schema_version"] == "crucible.sdk-debug-result-artifact.v2"
        and full["parse_authority"] == "diagnostic_only",
        "invalid SDK result",
    )
    result = full["result"]
    _require(
        stub["invocation"]["budget_usd"] == budget
        and stub["invocation"]["tools"] == [],
        "call authority disagrees",
    )
    if role == "judge":
        error = result["error"]
        _require(
            result["stop_reason"] == "budget_exhausted"
            and isinstance(error, dict)
            and error["kind"] == "budget_exhausted"
            and error["retriable"] is False
            and error["http_status"] is None
            and record.cost_usd > budget,
            "judge did not exceed its remaining budget on completion",
        )
    else:
        _require(
            result["stop_reason"] == "end_turn"
            and result["error"] is None
            and 0 < record.cost_usd < budget,
            "critic did not complete within budget",
        )

    transcript = _json(_bound(corpus, record.transcript_ref))
    response = result["final_message"]
    _require(
        isinstance(response, str)
        and response
        and transcript
        == result["transcript"]
        == [{"role": "assistant", "content": response}],
        "ambiguous or mismatched assistant transcript",
    )
    usage = Usage(
        input_tokens=record.input_tokens,
        output_tokens=record.output_tokens,
        cache_creation_tokens=record.cache_creation_tokens,
        cache_read_tokens=record.cache_read_tokens,
        cost_usd=record.cost_usd,
    )
    observed_usage = result["usage"]
    _require(
        all(
            observed_usage[k] == getattr(usage, k)
            for k in (
                "input_tokens",
                "output_tokens",
                "cache_creation_tokens",
                "cache_read_tokens",
                "cost_usd",
            )
        )
        and observed_usage.get("cost_bounds") is None
        and record.execution_completeness is not None
        and all(v is True for v in asdict(record.execution_completeness).values())
        and record.pricing_evidence is not None
        and record.pricing_evidence.complete
        and record.pricing_evidence.reconciles(usage)
        and _json(json.dumps(asdict(record.pricing_evidence)))
        == result["pricing_evidence"],
        "incomplete or inconsistent usage/pricing evidence",
    )

    call = _json(_bound(corpus, record.artifacts["review_call_telemetry"]))
    reason = (
        "complete_first_attempt"
        if role == "critic"
        else "budget_exhausted_after_deterministic_terminal"
    )
    _require(
        call["schema_version"] == "crucible.review-call-telemetry.v1"
        and call["rubric"] == record.rubric
        and call["terminal_reason"] == reason
        and call["accounting_debt"] == []
        and len(call["attempts"]) == 1
        and call["total_cost_usd"] == record.cost_usd,
        "ineligible review telemetry",
    )
    attempt = call["attempts"][0]
    _require(
        attempt["attempt"] == 0
        and not attempt["accounting_debt"]
        and attempt["repair_cause"] is None
        and attempt["cost_usd"] == record.cost_usd
        and attempt["rendered_prompt_ref"] == record.rendered_prompt_ref
        and attempt["raw_response_ref"] == _ref(response.encode())
        and attempt["raw_response_bytes"] == len(response.encode()),
        "review attempt does not bind the response to its prompt",
    )
    measured = asdict(record.execution_completeness)
    for name in (
        "input_tokens",
        "output_tokens",
        "cache_creation_tokens",
        "cache_read_tokens",
    ):
        _require(
            type(observed_usage[name]) is int
            and observed_usage[name] >= 0
            and call["total_" + name] == attempt[name] == observed_usage[name],
            "role token accounting disagrees",
        )
    _require(
        call["execution_completeness"] == attempt["execution_completeness"] == measured
        and attempt["usage_scope"] == "logical_call_aggregate",
        "incomplete role telemetry",
    )
    return response, stub


def _check_capture(stub, pointer, text):
    captures = [row for row in stub["text_captures"] if row["json_pointer"] == pointer]
    _require(
        len(captures) == 1
        and captures[0]["original_chars"] == len(text)
        and captures[0]["redacted_sha256"] == _ref(text.encode()),
        f"SDK call and typed {pointer} differ",
    )


def _review_context(spec, dag, artifact, captured):
    policy = spec.plan_policy or _DEFAULT_POLICY
    total = sum(len(tier.slices) for tier in dag.tiers)
    constraints = _plan_review_constraints_context(
        policy,
        root_constraints=spec.constraints,
        effective_slice_cap=_effective_slice_cap(policy, total),
    )
    return {
        "artifact": artifact,
        "spec_intent": spec.intent,
        "spec_constraints": json.dumps(
            constraints, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ),
        "spec_done_criteria": json.dumps(
            [str(c) for c in spec.done_criteria], ensure_ascii=False
        ),
        "read_only_sources": f"Captured context {_ref(captured)}\n{captured.decode()}",
    }


def _parse_role(corpus, record, role, context, response, stub):
    """Reconstruct this unelided, unanchored single-prompt contract in full."""
    rubric = rubrics.load(f"plan_{role}")
    meta = rubrics.contract(rubric.name)
    closing = role == "judge"
    if closing:
        context = {
            **context,
            "prior_critic_findings": "[]",
            "prior_judge_findings": "[]",
        }
    artifact = context["artifact"]
    required = ("artifact", *(f"context:{key}" for key in meta.required_context))
    obligations = _review_obligations_envelope(
        required_source_ids=required,
        prior_findings=(),
        severity_floor=meta.target_closure_severity_floor,
        anchor_policy_resolution={
            "requested": "anchors_only",
            "effective": "anchors",
            "reason": "json_render_bound",
        },
        include_material_priors=closing,
        include_target_aliases=closing,
        current_plan_slice_identities=(
            rubrics.plan_slice_intent_identities(artifact) if closing else ()
        ),
    )
    _require(
        _json(_bound(corpus, record.artifacts["review_obligations"])) == obligations,
        f"{role} review obligations changed",
    )
    obligated = _obligations_rubric(
        _source_evidence_rubric(rubric),
        obligations,
        normalize_coverage=meta.tools == "none",
        target_alias_protocol=closing,
    )
    sources = {
        (key if key == "artifact" else "context:" + key): text
        for key, text in context.items()
    }
    frames = {
        key: _untrusted_source_frame(
            key if key == "artifact" else "context:" + key, text
        )
        for key, text in context.items()
    }
    expected_user = obligated.user_template.format(**frames)
    expected_system = obligated.system_prompt + _DETERMINISTIC_EVIDENCE_SYSTEM_SUFFIX
    prompt = _json(_bound(corpus, record.rendered_prompt_ref))
    stored = _json(_bound(corpus, record.rubric_ref))
    _require(
        prompt["system"] == stored["system_prompt"] == expected_system
        and prompt["user"] == expected_user
        and stored["declared_system_prompt"] == obligated.system_prompt
        and stored["user_template"] == obligated.user_template
        and stored["name"] == rubric.name
        and stored["required_criteria"] == list(rubric.required_criteria)
        and stored["response_format"] == rubric.response_format
        and stored["severity_floor"] == rubric.severity_floor
        and stored["requires_complete_artifact"] == rubric.requires_complete_artifact
        and stored["allowed_decisions"] == list(rubric.allowed_decisions),
        f"{role} candidate, sources, rendered prompt or rubric changed",
    )
    _check_capture(stub, "/invocation/system", expected_system)
    _check_capture(stub, "/invocation/user", expected_user)
    _check_capture(stub, "/result/final_message", response)
    requested = _assay_response_repair_policy(
        backend=None, rollout="anchors", chunk_protocol=False
    )
    policy = replace(requested, materialize_source_anchors=False)
    degradation = prompt["response_repair_degradation"]
    capabilities = {"source_anchor_catalog_available": False, "source_anchor_count": 0}
    _require(
        _same_repair_policy(stored["response_repair_policy"], policy)
        and prompt["response_repair_capabilities"]
        == stored["response_repair_capabilities"]
        == capabilities
        and degradation == stored["response_repair_degradation"]
        and degradation["reason"] == "anchor_render_limit_exceeded"
        and _same_repair_policy(
            degradation["requested_response_repair_policy"], requested
        )
        and _same_repair_policy(
            degradation["effective_response_repair_policy"], policy
        )
        and degradation["effective_rendered_chars"]
        == len(expected_user) + len(expected_system)
        and degradation["anchor_render_limit_chars"] == _MAX_ARTIFACT_CHARS
        and degradation["requested_anchor_render_chars"] > _MAX_ARTIFACT_CHARS
        and degradation["effective_rendered_chars"] <= _MAX_ARTIFACT_CHARS,
        "unsupported anchor, elision or repair policy",
    )
    return _parse_pass(response, rubric, policy, sources, required, context)


def _parse_pass(response, rubric, policy, sources, required, context):
    """Apply the same schema, evidence bindings and semantic rubric as the paid review."""
    artifact = sources["artifact"]
    payload = _extract_json_object(response)
    _require(
        payload is not None and payload.get("decision") == "pass",
        "original response must be one complete pass object",
    )
    json.dumps(payload, allow_nan=False)
    canonical = _canonicalize_review_response(
        payload,
        raw_response=response,
        rubric=rubric,
        trusted_sources=sources,
        anchors=(),
        policy=policy,
    )
    _reject_unresolved_machine_locations(canonical.payload, policy)
    parsed = _parse_response(
        canonical.payload,
        rubric=rubric,
        artifact_text=artifact,
        context=context,
        trusted_sources=sources,
        required_sources=required,
        total_chars=len(artifact),
        reviewed_chars=len(artifact),
        source_elisions={},
    )
    if rubrics.contract(rubric.name).tools == "none":
        # The paid reviewer replaces the advisory source inventory of a
        # tool-less reply before its contract check; judge the stored reply
        # the same way. This module must not depend on new code in the paid
        # reviewer, so recovery still runs on an older recorded revision.
        parsed = replace(
            parsed,
            coverage=replace(parsed.coverage, sources_reviewed=tuple(required)),
        )
    errors = rubrics.validate_verdict_contract(
        rubric.name,
        parsed,
        available_source_ids=set(sources),
        prior_findings=(),
        supplied_context=context,
        current_artifact=artifact,
    )
    _require(
        not errors
        and parsed.decision == "pass"
        and not parsed.findings
        and parsed.coverage.complete
        and not parsed.coverage.omissions
        and parsed.coverage.sources_reviewed == required
        and parsed.coverage.artifact_chars_reviewed
        == parsed.coverage.artifact_chars_total
        == len(artifact),
        f"{rubric.name} did not pass the complete strict contract: {errors}",
    )
    return parsed


def verify_retained_reviews(
    corpus: Corpus,
    *,
    base_spec: Spec,
    candidate: TierDAG,
    critic_ref: str,
    judge_ref: str,
    product: Path,
    source_run: Path,
    requested_usd: Decimal,
    accepted_actual_usd: Decimal,
) -> Verdict:
    """Return a new uncharged, deterministic interpretation. No Corpus writes."""
    try:
        records = [
            decode_dataclass(_json(_bound(corpus, ref)), Verdict)
            for ref in (critic_ref, judge_ref)
        ]
        critic, judge = records
        raw = _serialize_tier_dag(candidate)
        captured = capture_read_only_sources(candidate, workspace_root=product)
        context = _review_context(base_spec, candidate, raw.decode(), captured)
        _require(
            requested_usd.is_finite()
            and accepted_actual_usd.is_finite()
            and 0 < requested_usd < accepted_actual_usd
            and Decimal(str(math.fsum(v.cost_usd for v in records)))
            == accepted_actual_usd,
            "requested and explicitly accepted settled amounts disagree",
        )
        _require(
            critic.decision == "pass"
            and not critic.findings
            and judge.decision == "inconclusive"
            and not judge.criterion_results
            and len(judge.findings) == 1
            and judge.reasoning
            == "backend error: budget_exhausted — verdict cannot be issued"
            and not judge.coverage.complete
            and tuple(judge.coverage.omissions) == (judge.reasoning,),
            "original critic/judge terminal pair is ineligible",
        )
        failure = judge.findings[0]
        _require(
            (
                failure.id,
                failure.category,
                failure.source,
                failure.disposition,
                failure.severity,
            )
            == (
                "backend_budget_exhausted",
                "backend_error",
                "deterministic",
                "confirmed",
                "Critical",
            )
            and not failure.suppressed
            and len(failure.evidence) == 1
            and failure.evidence[0].kind == "review_error",
            "judge failure is not solely post-call budget",
        )
        budget = float(requested_usd)
        for role, record in zip(("critic", "judge"), records, strict=True):
            _require(
                record.kind == role
                and record.rubric == "plan_" + role
                and record.model_name
                and record.artifact_ref == _ref(raw)
                and _bound(corpus, record.artifact_ref) == raw
                and _bound(corpus, record.artifacts["plan_source_context"]) == captured,
                f"historical {role} identity or candidate/source bytes disagree",
            )
            response, stub = _role_receipt(corpus, record, role, source_run, budget)
            parsed = _parse_role(corpus, record, role, context, response, stub)
            if role == "critic":
                _require(
                    critic.criterion_results == parsed.criterion_results
                    and critic.coverage == parsed.coverage
                    and critic.reasoning == parsed.reasoning,
                    "typed critic differs from its parsed response",
                )
            budget -= record.cost_usd
        return replace(
            judge,
            decision=parsed.decision,
            findings=parsed.findings,
            coverage=parsed.coverage,
            criterion_results=parsed.criterion_results,
            reasoning=parsed.reasoning,
            cost_usd=0.0,
            input_tokens=0,
            output_tokens=0,
            cache_read_tokens=0,
            cache_creation_tokens=0,
            pricing_evidence=None,
            execution_completeness=None,
            artifacts={
                "retained_critic": critic_ref,
                "retained_judge": judge_ref,
                "review_obligations": judge.artifacts["review_obligations"],
                "plan_source_context": judge.artifacts["plan_source_context"],
            },
        )
    except (
        KeyError,
        TypeError,
        AttributeError,
        IndexError,
        UnicodeError,
        OverflowError,
    ) as exc:
        raise ValueError(
            f"retained plan review: incomplete or malformed evidence ({type(exc).__name__})"
        ) from exc
