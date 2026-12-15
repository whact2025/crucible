# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Review-feedback retry loop in ``crucible.workflows.tier``.

When a GATING review rubric (e.g. ``tier_completeness``) fails, the tier
re-implements its slice(s) with the reviewer's findings as feedback and
re-reviews — up to ``ReviewPolicy.retry_budget`` times — instead of
abandoning the tier (``rc=3``) on the first failure. Mirrors the
build-feedback retry for the build/verify gate.

Behavioral e2e: a stub backend that (a) makes ``assay.implement`` succeed
by writing the in-scope file, and (b) returns a FAIL verdict on the first
``tier_completeness`` review and a PASS verdict on the second. With
``retry_budget=1`` the tier must recover to ``rc=0``; with ``retry_budget=0``
the same fail-then-(would-pass) backend must abandon at ``rc=3`` after the
first review.
"""

from __future__ import annotations

import functools
import json
import hashlib
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    BudgetExhausted,
    ContentHash,
    Evidence,
    ExecutionCompleteness,
    Finding,
    Implementation,
    Invocation,
    InvocationResult,
    LifecycleEvent,
    Message,
    ProjectContext,
    ReviewCoverage,
    Spec,
    Usage,
    Verdict,
)
from assay.corpus.store import Corpus
from assay.types.dag import ImplementationDirective, Slice, Tier, TierDAG
from assay.types.invocation import TransportError

from crucible.common.policies import BreachPolicy, ReviewPolicy
from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult
from crucible.workflows._development_budget import (
    DevelopmentBudgetLedger,
    DevelopmentBudgetPolicy,
    RoleAllocation,
)
from crucible.workflows.tier import (
    _DEFAULT_TIER_RESPONSE_RETRY_BUDGET,
    _build_review_conflict_authority_artifact,
    _build_review_feedback_text,
    _render_review_conflict_authority_artifact,
    _render_tier_completeness_artifact,
    _review_conflict_gate_diagnostic,
    _review_conflict_index,
    _review_conflict_runtime_block,
    _validate_review_conflict_authority_verdict,
)


_COMPLETE_EXECUTION = ExecutionCompleteness(
    token_usage_complete=True,
    cost_complete=True,
    terminal_complete=True,
    trace_complete=True,
)
_COMPLETE_TRACE = BackendExecutionTrace(
    backend="stub",
    requested_model="stub-model",
    events=(
        BackendExecutionEvent(
            sequence=0,
            kind="terminal",
            name="end_turn",
        ),
    ),
)


# ---------------------------------------------------------------------------
# Pure helper
# ---------------------------------------------------------------------------


class _FakeFinding:
    def __init__(self, finding_id, severity, suggested_action):
        self.id = finding_id
        self.criterion_id = "slice_delivery"
        self.category = "partial_delivery"
        self.severity = severity
        self.suggested_action = suggested_action
        self.targets = ()
        self.evidence = ()


def test_build_review_feedback_text_renders_actionable_findings():
    gating = [
        ("tier_completeness", (
            _FakeFinding(
                "normalized_values_missing", "High",
                "Wire normalized values into the schema.",
            ),
            _FakeFinding(
                "aliases_not_consumed", "High",
                "Consume aliases in the loader codegen.",
            ),
        )),
        ("diff_scope", (_FakeFinding(
            "scope_ok", "Medium", "Edit stays in scope.",
        ),)),
    ]
    payload = json.loads(_build_review_feedback_text(gating))
    assert payload["schema_version"] == "crucible.repair_envelope.v1"
    assert payload["omitted_findings"] == 0
    assert [item["finding_id"] for item in payload["findings"]] == [
        "normalized_values_missing", "aliases_not_consumed", "scope_ok",
    ]
    rendered = json.dumps(payload)
    assert "Wire normalized values" not in rendered
    assert "Consume aliases" not in rendered


def test_build_review_feedback_text_empty():
    payload = json.loads(_build_review_feedback_text([]))
    assert payload["findings"] == []
    assert payload["omitted_findings"] == 0


def _conflict_fixture(
    *,
    rubric_name: str = "tier_completeness",
    category: str = "partial_delivery",
    clause: str = "Remove PublicSymbol from export surface.",
    requirement_refs: tuple[str, ...] = (),
):
    slice_ = Slice(
        id="s0",
        directive=ImplementationDirective(
            slice_id="s0",
            requirement_refs=requirement_refs,
            intent=f"Implement behavior. {clause} Preserve compatibility.",
            files_in_scope=("file_0.py",),
            creates_paths=(),
            verify_mode="tests",
            blast_radius={"max_files": 1},
        ),
    )
    tier = Tier(tier_id="t0", slices=(slice_,), depends_on=())
    original = Finding(
        id="remove_public_symbol",
        severity="Medium",
        category=category,
        evidence=(Evidence(
            source_id="artifact",
            kind="slice_directive",
            location="s0",
            excerpt=clause,
        ),),
        suggested_action="generated reviewer prose must not be authority",
        source="llm",
        criterion_id=(
            "declared_scope"
            if rubric_name == "diff_scope" else "slice_delivery"
        ),
        confidence=0.99,
        disposition="confirmed",
    )
    indexed = _review_conflict_index([
        (rubric_name, (original,)),
    ])
    candidate = b"diff --git a/file_0.py b/file_0.py\n+PublicSymbol\n"
    retry = b"diff --git a/file_0.py b/file_0.py\n-PublicSymbol\n"
    retry_sha = hashlib.sha256(retry).hexdigest()
    gate = {
        "slice_id": "s0",
        "classification": "verify_failed",
        "retry_sha256": retry_sha,
        "diagnostic": {
            "role": "verify",
            "runner": "tests.runner",
            "returncode": 1,
            "classification": "verify_failed",
            "stdout": "ImportError: PublicSymbol is required",
            "stderr": "",
            "values": {},
        },
    }
    artifact, digest, packet = _build_review_conflict_authority_artifact(
        issue_text="Change behavior while preserving the public API.",
        tier=tier,
        candidate_diff=candidate,
        retry_diffs=(retry,),
        gate_rejections=(gate,),
        indexed_findings=indexed,
    )
    return clause, artifact, digest, packet


def _conflict_verdict(
    packet,
    *,
    relation: str = "verification_conflict",
    extra_evidence: tuple[Evidence, ...] = (),
    include_finding: bool = True,
    gate_excerpt: str = "ImportError: PublicSymbol is required",
    slice_location: str = "slice:s0",
) -> Verdict:
    authority_id = packet["review_findings"][0]["authority_id"]
    clause = packet["review_findings"][0]["finding"]["evidence"][0][
        "excerpt"
    ]
    evidence = (
        Evidence(
            source_id="artifact",
            kind="review_finding",
            location=f"finding:{authority_id}",
            excerpt=clause,
        ),
        Evidence(
            source_id="artifact",
            kind="slice_directive",
            location=slice_location,
            excerpt=clause,
        ),
        Evidence(
            source_id="artifact",
            kind="gate_diagnostic",
            location="gate:0",
            excerpt=gate_excerpt,
        ),
        *extra_evidence,
    )
    finding = Finding(
        id=authority_id,
        severity="Low",
        category=relation,
        evidence=evidence,
        suggested_action=None,
        source="llm",
        criterion_id="review_conflict_authority",
        confidence=0.99,
        disposition=(
            "dismissed" if relation == "verification_conflict"
            else "addressed"
        ),
    )
    return Verdict(
        rubric="review_conflict_authority",
        decision="pass",
        findings=((finding,) if include_finding else ()),
        artifact_ref=ContentHash("sha256:" + "a" * 64),
        artifact_commit=None,
        reasoning="bounded authority classification",
        coverage=ReviewCoverage(
            complete=True,
            sources_reviewed=("artifact",),
            omissions=(),
        ),
        backend_name="stub",
        transcript_ref=None,
        cost_usd=0.0,
        execution=None,
    )


def test_review_conflict_authority_exact_closure_admits_bound_gate_conflict():
    clause, artifact, digest, packet = _conflict_fixture()

    assert digest.startswith("sha256:")
    assert clause.encode() in artifact
    assert b"generated reviewer prose" not in artifact
    outcome = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet),
    )

    assert outcome["status"] == "admitted"
    assert outcome["errors"] == []


def test_review_conflict_packet_and_runtime_preserve_root_authority():
    requirement = "PublicSymbol must remain importable from the package root."
    _clause, _artifact, digest, packet = _conflict_fixture(
        requirement_refs=(requirement,),
    )

    packet_slice = packet["slices"][0]
    assert packet["schema_version"] == (
        "crucible.review-conflict-authority.v2"
    )
    assert packet_slice["requirement_refs"] == [requirement]
    assert "Remove PublicSymbol" in packet_slice["generated_intent"]
    assert "intent" not in packet_slice

    outcome = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet),
    )
    assert outcome["status"] == "admitted"

    block = _review_conflict_runtime_block(
        digest=digest,
        records=outcome["records"],
        packet=packet,
    )
    runtime = json.loads(block.rsplit("\n", 1)[1])
    assert runtime["schema_version"] == (
        "crucible.review-conflict-runtime-authority.v2"
    )
    assert runtime["authoritative_root_requirements"] == [{
        "slice_id": "s0",
        "requirement_refs": [requirement],
    }]
    assert "Generated implementation intent is non-authoritative" in block


def test_tier_completeness_artifact_keeps_root_and_generated_intent_separate():
    requirement = "Keep leading whitespace exactly:\n  PublicSymbol stays."
    slice_ = Slice(
        id="s0",
        directive=ImplementationDirective(
            slice_id="s0",
            requirement_refs=(requirement,),
            intent="Generated planner note: remove PublicSymbol.",
            files_in_scope=("file_0.py",),
            creates_paths=(),
            verify_mode="tests",
            blast_radius={"max_files": 1},
        ),
    )
    artifact = _render_tier_completeness_artifact(
        Tier(tier_id="t0", slices=(slice_,), depends_on=()),
        b"diff --git a/file_0.py b/file_0.py\n",
    ).decode("utf-8")

    assert requirement in artifact
    assert "authoritative requirement_ref[0]" in artifact
    assert "generated intent (non-authoritative" in artifact
    assert "authoritative current-slice allocation" in artifact
    assert "**creates_paths:** none (verification-only)" not in artifact
    assert "**creates_paths:** none\n" in artifact
    assert artifact.index(requirement) < artifact.index(
        "Generated planner note"
    )


def test_review_conflict_authority_never_dismisses_root_clause_as_generated():
    clause, _artifact, _digest, packet = _conflict_fixture(
        requirement_refs=("Remove PublicSymbol from export surface.",),
    )
    assert clause == packet["slices"][0]["requirement_refs"][0]

    outcome = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet),
    )

    assert outcome["status"] == "inconclusive"
    assert any(
        "duplicates an authoritative requirement_ref" in item
        for item in outcome["errors"]
    )


def test_review_conflict_actionable_generated_prose_requires_root_binding():
    requirement = "PublicSymbol must remain importable from the package root."
    _clause, _artifact, _digest, packet = _conflict_fixture(
        clause="Keep PublicSymbol available from export surface.",
        requirement_refs=(requirement,),
    )

    unbound = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet, relation="actionable"),
    )
    assert unbound["status"] == "inconclusive"
    assert any(
        "same-slice requirement binding" in item
        for item in unbound["errors"]
    )

    packet["review_findings"][0]["finding"]["evidence"].append({
        "source_id": "artifact",
        "location": "requirement_ref[0]",
        "excerpt": requirement,
    })
    root_binding = Evidence(
        source_id="artifact",
        kind="root_requirement",
        location="requirement:s0:0",
        excerpt=requirement,
    )
    bound = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(
            packet,
            relation="actionable",
            extra_evidence=(root_binding,),
        ),
    )
    assert bound["status"] == "admitted"
    assert bound["errors"] == []
    assert bound["records"][0]["requirement_bindings"] == [{
        "slice_id": "s0",
        "requirement_index": 0,
        "requirement_ref": requirement,
    }]


def test_review_conflict_authority_admits_live_logical_location_shape():
    clause, _artifact, _digest, packet = _conflict_fixture()
    verification_entry = packet["review_findings"][0]
    verification_entry["authority_id"] = "review_conflict_001"
    scope_payload = {
        "finding_id": "SCOPE-001",
        "criterion_id": "incidental_changes",
        "category": "incidental_change",
        "severity": "Medium",
        "targets": [],
        "evidence": [{
            "source_id": "artifact",
            "location": "file_0.py import hunk",
            "excerpt": "+PublicSymbol",
        }],
    }
    packet["review_findings"].insert(0, {
        "authority_id": "review_conflict_000",
        "rubric": "diff_scope",
        "finding": scope_payload,
    })
    artifact, _digest = _render_review_conflict_authority_artifact(packet)
    artifact_text = artifact.decode("utf-8")
    clause_start = artifact_text.rindex(clause)
    candidate_excerpt = json.dumps(
        packet["candidate"]["diff"], ensure_ascii=False,
    )[1:-1]
    retry_excerpt = json.dumps(
        packet["rejected_retries"][0]["diff"], ensure_ascii=False,
    )[1:-1]

    scope_finding = Finding(
        id="review_conflict_000",
        severity="Medium",
        category="actionable",
        evidence=(
            Evidence(
                source_id="artifact",
                kind="review_finding",
                location="finding:review_conflict_000",
                excerpt='"category": "incidental_change"',
            ),
            Evidence(
                source_id="artifact",
                kind="candidate_diff",
                location="candidate.diff",
                excerpt=candidate_excerpt,
            ),
        ),
        suggested_action=None,
        source="llm",
        criterion_id="review_conflict_authority",
        confidence=0.99,
        disposition="addressed",
    )
    verification_finding = Finding(
        id="review_conflict_001",
        severity="Medium",
        category="verification_conflict",
        evidence=(
            Evidence(
                source_id="artifact",
                kind="review_finding",
                location="finding:review_conflict_001",
                excerpt='"finding_id": "remove_public_symbol"',
            ),
            Evidence(
                source_id="artifact",
                kind="slice_directive",
                location=(
                    "slice:s0;chars:"
                    f"{clause_start}-{clause_start + len(clause)}"
                ),
                excerpt=clause,
            ),
            Evidence(
                source_id="artifact",
                kind="rejected_retry_diff",
                location="rejected_retry:0",
                excerpt=retry_excerpt,
            ),
            Evidence(
                source_id="artifact",
                kind="gate_diagnostic",
                location="gate:0",
                excerpt="ImportError: PublicSymbol is required",
            ),
        ),
        suggested_action=None,
        source="llm",
        criterion_id="review_conflict_authority",
        confidence=0.99,
        disposition="dismissed",
    )
    verdict = Verdict(
        rubric="review_conflict_authority",
        decision="pass",
        findings=(scope_finding, verification_finding),
        artifact_ref=ContentHash("sha256:" + "a" * 64),
        artifact_commit=None,
        reasoning="bounded authority classification",
        coverage=ReviewCoverage(
            complete=True,
            sources_reviewed=("artifact",),
            omissions=(),
        ),
        backend_name="stub",
        transcript_ref=None,
        cost_usd=0.0,
        execution=None,
    )

    outcome = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=verdict,
    )

    assert outcome["status"] == "admitted"
    assert outcome["errors"] == []
    assert [record["classification"] for record in outcome["records"]] == [
        "actionable",
        "verification_conflict",
    ]


def test_review_conflict_authority_rejects_unbound_supplemental_locations():
    _clause, _artifact, _digest, packet = _conflict_fixture()
    cases = (
        Evidence(
            source_id="artifact",
            kind="candidate_diff",
            location="candidate.diff",
            excerpt="Change behavior while preserving the public API.",
        ),
        Evidence(
            source_id="artifact",
            kind="rejected_retry_diff",
            location="rejected_retry:1",
            excerpt="-PublicSymbol",
        ),
        Evidence(
            source_id="artifact",
            kind="rejected_retry_diff",
            location="rejected_retry:0",
            excerpt="+PublicSymbol",
        ),
    )

    for evidence in cases:
        outcome = _validate_review_conflict_authority_verdict(
            packet=packet,
            verdict=_conflict_verdict(packet, extra_evidence=(evidence,)),
        )
        assert outcome["status"] == "inconclusive"
        assert outcome["errors"]


def test_review_conflict_authority_rejects_malformed_or_wrong_logical_span():
    clause, artifact, _digest, packet = _conflict_fixture()
    artifact_text = artifact.decode("utf-8")
    start = artifact_text.rindex(clause)
    locations = (
        "slice:s0;chars:-1-2",
        "slice:s0;chars:2-2",
        "slice:s0;chars:2-1",
        "slice:s0;chars:2-3;junk",
        f"slice:missing;chars:{start}-{start + len(clause)}",
        f"slice:s0;chars:{start + 1}-{start + len(clause) + 1}",
    )

    for location in locations:
        outcome = _validate_review_conflict_authority_verdict(
            packet=packet,
            verdict=_conflict_verdict(packet, slice_location=location),
        )
        assert outcome["status"] == "inconclusive"
        assert outcome["errors"]


def test_review_conflict_authority_input_error_and_missing_id_fail_closed():
    _clause, _artifact, _digest, packet = _conflict_fixture()
    packet["input_errors"] = ["non-UTF8 evidence"]

    outcome = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet, include_finding=False),
    )

    assert outcome["status"] == "inconclusive"
    assert "non-UTF8 evidence" in outcome["errors"]
    assert any("omitted ids" in item for item in outcome["errors"])


def test_review_conflict_authority_never_dismisses_scope_safety():
    _clause, _artifact, _digest, packet = _conflict_fixture(
        rubric_name="diff_scope",
        category="incidental_change",
    )

    outcome = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet),
    )

    assert outcome["status"] == "inconclusive"
    assert any("cannot dismiss scope-safety" in item for item in outcome["errors"])


def test_review_conflict_authority_rejects_extra_same_slice_clause():
    _clause, _artifact, _digest, packet = _conflict_fixture()
    extra = Evidence(
        source_id="artifact",
        kind="slice_directive",
        location="slice:s0",
        excerpt="Preserve compatibility.",
    )

    outcome = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet, extra_evidence=(extra,)),
    )

    assert outcome["status"] == "inconclusive"
    assert any("exactly one slice-clause" in item for item in outcome["errors"])


def test_review_conflict_authority_rejects_whole_directive_waiver():
    _clause, _artifact, _digest, packet = _conflict_fixture()
    full_intent = packet["slices"][0]["generated_intent"]
    packet["review_findings"][0]["finding"]["evidence"][0][
        "excerpt"
    ] = full_intent

    outcome = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet),
    )

    assert outcome["status"] == "inconclusive"
    assert any("narrow directive sub-clause" in item for item in outcome["errors"])


def test_review_conflict_authority_rejects_unrelated_same_file_failure():
    _clause, _artifact, _digest, packet = _conflict_fixture()
    unrelated = "ImportError while loading file_0.py"
    packet["gate_rejections"][0]["diagnostic"]["stdout"] = unrelated

    outcome = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet, gate_excerpt=unrelated),
    )

    assert outcome["status"] == "inconclusive"
    assert any("no code-subject binding" in item for item in outcome["errors"])


def test_review_conflict_authority_rejects_cross_slice_gate_binding():
    _clause, _artifact, _digest, packet = _conflict_fixture()
    packet["slices"].append({
        "slice_id": "s1",
        "requirement_refs": [],
        "generated_intent": "Remove PublicSymbol from export surface.",
        "files_in_scope": ["file_0.py"],
        "creates_paths": [],
    })
    packet["gate_rejections"][0]["slice_id"] = "s1"

    outcome = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet),
    )

    assert outcome["status"] == "inconclusive"
    assert any("cross-wires" in item for item in outcome["errors"])


def test_review_conflict_gate_diagnostic_selects_exact_failed_runner():
    passed_dev = RunnerResult(
        role="dev_verify", runner="dev.runner", returncode=0,
        values={}, raw_output=b"dev passed", stderr=b"", duration_s=0.1,
    )
    failed_verify = RunnerResult(
        role="verify", runner="verify.runner", returncode=1,
        values={}, raw_output=b"PublicSymbol failed", stderr=b"", duration_s=0.1,
    )
    outcome = BuildVerifyOutcome(
        "verify_failed",
        build=None,
        verify=failed_verify,
        dev_verify=passed_dev,
    )

    diagnostic = _review_conflict_gate_diagnostic(outcome)

    assert diagnostic is not None
    assert diagnostic["role"] == "verify"
    assert diagnostic["runner"] == "verify.runner"


# ---------------------------------------------------------------------------
# Policy defaults
# ---------------------------------------------------------------------------


def test_review_policy_retry_budget_defaults_off():
    """Default OFF preserves prior behavior for every product that
    doesn't opt in (review failure stays immediately terminal)."""
    assert ReviewPolicy().retry_budget == 0


def test_deepswe_policy_opts_into_review_retry():
    from crucible.products.deepswe.spec_synthesis import DEEPSWE_REVIEW_POLICY
    assert DEEPSWE_REVIEW_POLICY.retry_budget == 2


def test_only_the_deepswe_policy_opts_into_predecessor_relative_review():
    from crucible.products.deepswe.spec_synthesis import DEEPSWE_REVIEW_POLICY
    from crucible.products.swebench.spec_synthesis import (
        SWEBENCH_REVIEW_POLICY,
    )

    assert ReviewPolicy().predecessor_relative_review is False
    assert SWEBENCH_REVIEW_POLICY.predecessor_relative_review is False
    assert DEEPSWE_REVIEW_POLICY.predecessor_relative_review is True


# ---------------------------------------------------------------------------
# Behavioral e2e
# ---------------------------------------------------------------------------


_FAIL_VERDICT = json.dumps({
    "schema_version": "assay.review.v2",
    "decision": "revise",
    "reasoning": "Slice s0 carries the data but never consumes it.",
    "coverage": {
        "complete": True,
        "sources_reviewed": ["artifact"],
        "omissions": [],
    },
    "findings": [{
        "id": "missing_wiring",
        "criterion_id": "slice_delivery",
        "severity": "High",
        "confidence": 0.95,
        "disposition": "confirmed",
        "category": "partial_delivery",
        "targets": [],
        "evidence": [{
            "source_id": "artifact",
            "kind": "diff",
            "location": "file_0.py",
            "excerpt": "# implement attempt 1",
        }],
        "proposal": {
            "action": "Wire the carried value into the consumer.",
            "replacement": None,
        },
        "attack_spec": None,
    }],
})

_PASS_VERDICT = json.dumps({
    "schema_version": "assay.review.v2",
    "decision": "pass",
    "reasoning": "The wiring is now present; nothing material is missing.",
    "coverage": {
        "complete": True,
        "sources_reviewed": ["artifact"],
        "omissions": [],
    },
    "findings": [],
})


class _FailThenPassBackend:
    """Writes the in-scope file (so assay.implement → success) on every
    invoke, and returns a review verdict that FAILS on the first review
    and PASSES on the second. Implement vs review is discriminated by the
    rubric markers assay.review puts in the invocation prompt."""

    name = "stub-fail-then-pass"
    model = "stub-model"

    def __init__(self, repo: Path):
        self.repo = repo
        self.implement_calls = 0
        self.review_calls = 0

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        pass

    def close(self) -> None:
        pass

    @staticmethod
    def _is_review(invocation) -> bool:
        system = getattr(invocation, "system", "") or ""
        # Review feedback deliberately contains a JSON ``findings`` field, so
        # classify by the system-level wire contract, never untrusted user
        # content threaded into a retry directive.
        return "assay.review.v2" in system

    def invoke(self, invocation) -> InvocationResult:
        if self._is_review(invocation):
            self.review_calls += 1
            msg = _FAIL_VERDICT if self.review_calls == 1 else _PASS_VERDICT
            return InvocationResult(
                final_message=msg, transcript=(),
                usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.01),
                stop_reason="end_turn",
                completeness=_COMPLETE_EXECUTION,
                execution_trace=_COMPLETE_TRACE,
            )
        # Implement turn: make a real, fresh change so the diff is
        # non-empty and assay.implement classifies success.
        self.implement_calls += 1
        f = self.repo / "file_0.py"
        prior = f.read_text() if f.exists() else ""
        f.write_text(prior + f"# implement attempt {self.implement_calls}\n")
        return InvocationResult(
            final_message="done", transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.01),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )


class _MalformedReviewBackend(_FailThenPassBackend):
    """Always emits a repairable schema failure for reviewer turns.

    The implementer path remains successful so the test can distinguish
    response-contract repair (another reviewer call) from semantic repair
    (another implementer call).
    """

    def invoke(self, invocation) -> InvocationResult:
        if self._is_review(invocation):
            self.review_calls += 1
            return InvocationResult(
                final_message=json.dumps({
                    "schema_version": "assay.review.v2",
                }),
                transcript=(),
                usage=Usage(
                    input_tokens=1,
                    output_tokens=1,
                    cost_usd=0.01,
                ),
                stop_reason="end_turn",
                completeness=_COMPLETE_EXECUTION,
                execution_trace=_COMPLETE_TRACE,
            )
        return super().invoke(invocation)


class _AlwaysReviseBackend(_FailThenPassBackend):
    """Produces a successful retry that the second review still rejects."""

    def invoke(self, invocation) -> InvocationResult:
        if self._is_review(invocation):
            self.review_calls += 1
            return InvocationResult(
                final_message=_FAIL_VERDICT,
                transcript=(),
                usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.01),
                stop_reason="end_turn",
                completeness=_COMPLETE_EXECUTION,
                execution_trace=_COMPLETE_TRACE,
            )
        return super().invoke(invocation)


class _BlockedReviewRetryBackend(_FailThenPassBackend):
    """Reports a terminal generic blocker on the first semantic repair."""

    def invoke(self, invocation) -> InvocationResult:
        if self._is_review(invocation):
            return super().invoke(invocation)
        self.implement_calls += 1
        target = self.repo / "file_0.py"
        prior = target.read_text() if target.exists() else ""
        if self.implement_calls == 1:
            target.write_text(prior + "# implement attempt 1\n")
            return InvocationResult(
                final_message="DONE initial candidate",
                transcript=(),
                usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.01),
                stop_reason="end_turn",
                completeness=_COMPLETE_EXECUTION,
                execution_trace=_COMPLETE_TRACE,
            )
        target.write_text(prior + "# partial blocked retry\n")
        message = "BLOCKED: review repair conflicts with a required contract"
        return InvocationResult(
            final_message=message,
            transcript=(Message(role="assistant", content=message),),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.01),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )


class _AccountingDebtReviewRetryBackend(_FailThenPassBackend):
    """Makes only the paid semantic repair's accounting incomplete."""

    def invoke(self, invocation) -> InvocationResult:
        result = super().invoke(invocation)
        if not self._is_review(invocation) and self.implement_calls == 2:
            return replace(
                result,
                completeness=ExecutionCompleteness(
                    token_usage_complete=False,
                    cost_complete=False,
                    terminal_complete=True,
                    trace_complete=True,
                ),
            )
        return result


class _ConflictResolutionBackend(_FailThenPassBackend):
    """Exercises gate-rejected rollback -> authority -> reconciliation."""

    def __init__(
        self,
        repo: Path,
        *,
        malformed_authority: bool = False,
        block_reconciliation: bool = False,
    ):
        super().__init__(repo)
        self.malformed_authority = malformed_authority
        self.block_reconciliation = block_reconciliation
        self.diff_scope_calls = 0
        self.completeness_calls = 0
        self.authority_calls = 0

    @staticmethod
    def _result(message: object) -> InvocationResult:
        return InvocationResult(
            final_message=(
                json.dumps(message) if isinstance(message, dict) else str(message)
            ),
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )

    @staticmethod
    def _pass(reason: str) -> dict:
        return {
            "schema_version": "assay.review.v2",
            "decision": "pass",
            "reasoning": reason,
            "coverage": {
                "complete": True,
                "sources_reviewed": ["artifact"],
                "omissions": [],
            },
            "findings": [],
        }

    def invoke(self, invocation) -> InvocationResult:
        system = getattr(invocation, "system", "") or ""
        normalized_system = " ".join(system.split())
        if "independent authority adjudicator" in normalized_system:
            self.authority_calls += 1
            if self.malformed_authority:
                return self._result({"schema_version": "assay.review.v2"})
            return self._result({
                "schema_version": "assay.review.v2",
                "decision": "pass",
                "reasoning": (
                    "The scope finding remains actionable; removing the "
                    "public symbol is contradicted by executable evidence."
                ),
                "coverage": {
                    "complete": True,
                    "sources_reviewed": ["artifact"],
                    "omissions": [],
                },
                "findings": [
                    {
                        "id": "review_conflict_000",
                        "criterion_id": "review_conflict_authority",
                        "severity": "Low",
                        "confidence": 0.99,
                        "disposition": "addressed",
                        "category": "actionable",
                        "targets": [],
                        "evidence": [{
                            "source_id": "artifact",
                            "kind": "review_finding",
                            "location": "finding:review_conflict_000",
                            "excerpt": "# candidate PublicSymbol reordered",
                        }],
                        "proposal": None,
                        "attack_spec": None,
                    },
                    {
                        "id": "review_conflict_001",
                        "criterion_id": "review_conflict_authority",
                        "severity": "Low",
                        "confidence": 0.99,
                        "disposition": "dismissed",
                        "category": "verification_conflict",
                        "targets": [],
                        "evidence": [
                            {
                                "source_id": "artifact",
                                "kind": "review_finding",
                                "location": "finding:review_conflict_001",
                                "excerpt": (
                                    "Remove PublicSymbol from export surface."
                                ),
                            },
                            {
                                "source_id": "artifact",
                                "kind": "slice_directive",
                                "location": "slice:s0",
                                "excerpt": (
                                    "Remove PublicSymbol from export surface."
                                ),
                            },
                            {
                                "source_id": "artifact",
                                "kind": "gate_diagnostic",
                                "location": "gate:0",
                                "excerpt": (
                                    "ImportError: PublicSymbol is required"
                                ),
                            },
                        ],
                        "proposal": None,
                        "attack_spec": None,
                    },
                ],
            })
        if "adversarial reviewer of implementer diffs" in normalized_system:
            self.review_calls += 1
            self.diff_scope_calls += 1
            if self.diff_scope_calls > 1:
                message = self._pass("The reconciled diff has no drift.")
                message["coverage"]["sources_reviewed"] = [
                    "artifact",
                    "context:files_in_scope",
                    "context:creates_paths",
                    "context:dependency_provided_files",
                ]
                return self._result(message)
            return self._result({
                "schema_version": "assay.review.v2",
                "decision": "revise",
                "reasoning": "The candidate contains incidental symbol churn.",
                "coverage": {
                    "complete": True,
                    "sources_reviewed": [
                        "artifact",
                        "context:files_in_scope",
                        "context:creates_paths",
                        "context:dependency_provided_files",
                    ],
                    "omissions": [],
                },
                "findings": [{
                    "id": "public-symbol-reorder",
                    "criterion_id": "incidental_changes",
                    "severity": "Medium",
                    "confidence": 0.99,
                    "disposition": "confirmed",
                    "category": "incidental_change",
                    "targets": [],
                    "evidence": [{
                        "source_id": "artifact",
                        "kind": "diff_change",
                        "location": "file_0.py",
                        "excerpt": "# candidate PublicSymbol reordered",
                    }],
                    "proposal": {
                        "action": "Remove only the incidental reorder.",
                        "replacement": None,
                    },
                    "attack_spec": None,
                }],
            })
        if "tier-level implementation completeness" in normalized_system:
            self.review_calls += 1
            self.completeness_calls += 1
            if self.completeness_calls > 1:
                return self._result(self._pass(
                    "The bounded directive exception and remaining intent pass."
                ))
            return self._result({
                "schema_version": "assay.review.v2",
                "decision": "revise",
                "reasoning": "The directive asks to remove the public symbol.",
                "coverage": {
                    "complete": True,
                    "sources_reviewed": ["artifact"],
                    "omissions": [],
                },
                "findings": [{
                    "id": "remove-public-symbol",
                    "criterion_id": "slice_delivery",
                    "severity": "Medium",
                    "confidence": 0.99,
                    "disposition": "confirmed",
                    "category": "partial_delivery",
                    "targets": [],
                    "evidence": [{
                        "source_id": "artifact",
                        "kind": "slice_directive",
                        "location": "s0",
                        "excerpt": "Remove PublicSymbol from export surface.",
                    }],
                    "proposal": {
                        "action": "Remove PublicSymbol.",
                        "replacement": None,
                    },
                    "attack_spec": None,
                }],
            })
        self.implement_calls += 1
        if self.block_reconciliation and self.implement_calls == 3:
            message = "BLOCKED: reconciliation conflicts with a root contract"
            return InvocationResult(
                final_message=message,
                transcript=(Message(role="assistant", content=message),),
                usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
                stop_reason="end_turn",
                completeness=_COMPLETE_EXECUTION,
                execution_trace=_COMPLETE_TRACE,
            )
        content = {
            1: "# candidate PublicSymbol reordered\n",
            2: "# retry removed PublicSymbol\n",
            3: "# reconciled PublicSymbol stable\n",
        }[self.implement_calls]
        (self.repo / "file_0.py").write_text(content)
        return self._result("implemented")


class _AccountingDebtConflictResolutionBackend(_ConflictResolutionBackend):
    """Crosses the cap while making reconciliation accounting incomplete."""

    def invoke(self, invocation) -> InvocationResult:
        result = super().invoke(invocation)
        if not self._is_review(invocation) and self.implement_calls == 3:
            return replace(
                result,
                usage=Usage(
                    input_tokens=1,
                    output_tokens=1,
                    cost_usd=0.2,
                ),
                completeness=ExecutionCompleteness(
                    token_usage_complete=False,
                    cost_complete=False,
                    terminal_complete=True,
                    trace_complete=True,
                ),
            )
        return result


class _BudgetConflictResolutionBackend(_ConflictResolutionBackend):
    """Crosses the cap only on the conflict-reconciliation call."""

    def invoke(self, invocation) -> InvocationResult:
        result = super().invoke(invocation)
        if not self._is_review(invocation) and self.implement_calls == 3:
            return replace(
                result,
                usage=Usage(
                    input_tokens=1,
                    output_tokens=1,
                    cost_usd=0.2,
                ),
            )
        return result


class _TwoSliceFailThenPassBackend(_FailThenPassBackend):
    """Writes alternating slice files so two-slice retries stay in scope."""

    def invoke(self, invocation) -> InvocationResult:
        if self._is_review(invocation):
            return super().invoke(invocation)
        self.implement_calls += 1
        slice_index = (self.implement_calls - 1) % 2
        target = self.repo / f"file_{slice_index}.py"
        prior = target.read_text() if target.exists() else ""
        target.write_text(
            prior + f"# implement attempt {self.implement_calls}\n"
        )
        return InvocationResult(
            final_message="done",
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.01),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )


def _lost_reviewer_result() -> InvocationResult:
    """A reviewer call the backend lost, with complete accounting evidence."""

    return InvocationResult(
        final_message="",
        transcript=(),
        usage=Usage(input_tokens=0, output_tokens=0, cost_usd=0.0),
        stop_reason="error",
        error=TransportError(
            http_status=None,
            message="reviewer backend lost",
            retriable=False,
        ),
        completeness=_COMPLETE_EXECUTION,
        execution_trace=_COMPLETE_TRACE,
    )


class _LostReviewerBackend(_FailThenPassBackend):
    """Every reviewer call is lost; the implementer stays successful."""

    def invoke(self, invocation) -> InvocationResult:
        if self._is_review(invocation):
            self.review_calls += 1
            return _lost_reviewer_result()
        return super().invoke(invocation)


class _BudgetStoppedReviewerBackend(_FailThenPassBackend):
    """Every reviewer call ends on its budget, with complete evidence."""

    def invoke(self, invocation) -> InvocationResult:
        if self._is_review(invocation):
            self.review_calls += 1
            return replace(
                _lost_reviewer_result(),
                stop_reason="budget_exhausted",
                error=BudgetExhausted(
                    spent_usd=0.0,
                    limit_usd=0.5,
                    message="review budget exhausted",
                ),
            )
        return super().invoke(invocation)


class _LostReviewerUnknownUsageBackend(_LostReviewerBackend):
    """The lost reviewer call also reports no usable accounting."""

    def invoke(self, invocation) -> InvocationResult:
        result = super().invoke(invocation)
        if not self._is_review(invocation):
            return result
        return replace(
            result,
            completeness=ExecutionCompleteness(
                token_usage_complete=False,
                cost_complete=False,
                terminal_complete=True,
                trace_complete=True,
            ),
        )


class _LostRereviewBackend(_FailThenPassBackend):
    """The first review rules ``revise``; the re-review of the retry is lost."""

    def invoke(self, invocation) -> InvocationResult:
        if self._is_review(invocation) and self.review_calls >= 1:
            self.review_calls += 1
            return _lost_reviewer_result()
        return super().invoke(invocation)


class _UnchangedRetryLostRereviewBackend(_LostRereviewBackend):
    """As ``_LostRereviewBackend``, but the feedback retry changes nothing."""

    def invoke(self, invocation) -> InvocationResult:
        if self._is_review(invocation) or self.implement_calls == 0:
            return super().invoke(invocation)
        self.implement_calls += 1
        return InvocationResult(
            final_message="done", transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.01),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )


class _ReviseThenLostReviewerBackend(_FailThenPassBackend):
    """``diff_scope`` rules ``revise``; ``tier_completeness`` is then lost."""

    def invoke(self, invocation) -> InvocationResult:
        if not self._is_review(invocation):
            return super().invoke(invocation)
        self.review_calls += 1
        system = " ".join((getattr(invocation, "system", "") or "").split())
        if "tier-level implementation completeness" in system:
            return _lost_reviewer_result()
        assert "adversarial reviewer of implementer diffs" in system
        return InvocationResult(
            final_message=json.dumps({
                "schema_version": "assay.review.v2",
                "decision": "revise",
                "reasoning": "The candidate contains an incidental change.",
                "coverage": {
                    "complete": True,
                    "sources_reviewed": [
                        "artifact",
                        "context:files_in_scope",
                        "context:creates_paths",
                        "context:dependency_provided_files",
                    ],
                    "omissions": [],
                },
                "findings": [{
                    "id": "incidental-comment",
                    "criterion_id": "incidental_changes",
                    "severity": "Medium",
                    "confidence": 0.99,
                    "disposition": "confirmed",
                    "category": "incidental_change",
                    "targets": [],
                    "evidence": [{
                        "source_id": "artifact",
                        "kind": "diff_change",
                        "location": "file_0.py",
                        "excerpt": "# implement attempt 1",
                    }],
                    "proposal": {
                        "action": "Remove the incidental comment.",
                        "replacement": None,
                    },
                    "attack_spec": None,
                }],
            }),
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.01),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )


class _LostFreshReviewerConflictBackend(_ConflictResolutionBackend):
    """Loses ``diff_scope`` in the fresh pass after conflict reconciliation.

    ``reject_fresh_completeness`` additionally makes the fresh
    ``tier_completeness`` review rule against the reconciled candidate.
    """

    def __init__(
        self,
        repo: Path,
        *,
        reject_fresh_completeness: bool = False,
        **kwargs,
    ):
        super().__init__(repo, **kwargs)
        self.reject_fresh_completeness = reject_fresh_completeness

    def invoke(self, invocation) -> InvocationResult:
        system = " ".join((getattr(invocation, "system", "") or "").split())
        if (
            "adversarial reviewer of implementer diffs" in system
            and self.diff_scope_calls >= 1
        ):
            self.review_calls += 1
            self.diff_scope_calls += 1
            return _lost_reviewer_result()
        if (
            "tier-level implementation completeness" in system
            and self.completeness_calls >= 1
            and self.reject_fresh_completeness
        ):
            # Replay the parent's first-pass ``revise`` verdict.
            seen = self.completeness_calls
            self.completeness_calls = 0
            try:
                return super().invoke(invocation)
            finally:
                self.completeness_calls = seen + 1
        return super().invoke(invocation)


def _tier_run_dir(tmp_path: Path) -> Path:
    return sorted((tmp_path / "corpus" / "spec1" / "runs").glob("*tier*"))[-1]


def _tier_outcome(tmp_path: Path) -> dict:
    return json.loads((_tier_run_dir(tmp_path) / "outcome.json").read_text())


def _lifecycle_kinds(tmp_path: Path) -> list[str]:
    corpus = Corpus(tmp_path / "corpus" / "spec1")
    latest = corpus.latest_spec()
    assert latest is not None
    return [
        corpus.get_record(ref, as_type=LifecycleEvent).kind
        for ref in latest.lifecycle_event_refs
    ]


def _init_repo(path: Path) -> str:
    subprocess.run(["git", "init", "-q"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=path, check=True)
    subprocess.run(["git", "config", "user.name", "t"], cwd=path, check=True)
    (path / "README.md").write_text("seed\n")
    subprocess.run(["git", "add", "README.md"], cwd=path, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=path, check=True)
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=path, check=True,
        capture_output=True, text=True,
    ).stdout.strip()


def _spec_single_slice(base_commit: str) -> Spec:
    sl = Slice(
        id="s0",
        directive=ImplementationDirective(
            slice_id="s0",
            intent="slice zero work — carry a value through",
            files_in_scope=("file_0.py",),
            creates_paths=("file_0.py",),
            verify_mode="skip",
            blast_radius={"max_files": 1},
        ),
    )
    return Spec(
        version=0, parent=None, root=None, schema_version=1,
        project_context=ProjectContext(
            project="tier_review_retry_test",
            repo_url="https://example.invalid/rr.git",
            base_commit=base_commit,
            branch=None, submodule_path=None, runners={},
        ),
        execution=None,
        intent="exercise the review-feedback retry loop",
        constraints=(), done_criteria=(), plan_policy=None, depends_on=(),
        tier_dag=TierDAG(
            tiers=(Tier(tier_id="t0", slices=(sl,), depends_on=()),),
        ),
        implementation_refs=(), verdict_refs=(),
        measurement_refs=(), lifecycle_event_refs=(),
    )


def _spec_two_slices(base_commit: str) -> Spec:
    slices = tuple(
        Slice(
            id=f"s{index}",
            directive=ImplementationDirective(
                slice_id=f"s{index}",
                intent=f"slice {index} work",
                files_in_scope=(f"file_{index}.py",),
                creates_paths=(f"file_{index}.py",),
                verify_mode="skip",
                blast_radius={"max_files": 1},
            ),
        )
        for index in range(2)
    )
    return Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="tier_review_retry_two_slice_test",
            repo_url="https://example.invalid/rr2.git",
            base_commit=base_commit,
            branch=None,
            submodule_path=None,
            runners={},
        ),
        execution=None,
        intent="exercise paid-call budget checks between slices",
        constraints=(),
        done_criteria=(),
        plan_policy=None,
        tier_dag=TierDAG(
            tiers=(Tier(tier_id="t0", slices=slices, depends_on=()),),
        ),
    )


def _spec_public_export_conflict(base_commit: str) -> Spec:
    slice_ = Slice(
        id="s0",
        directive=ImplementationDirective(
            slice_id="s0",
            intent=(
                "Change structured conversion behavior. Remove PublicSymbol "
                "from export surface. Preserve explicit public mixin behavior."
            ),
            files_in_scope=("file_0.py",),
            creates_paths=("file_0.py",),
            verify_mode="tests",
            blast_radius={"max_files": 1},
        ),
    )
    return Spec(
        version=0,
        parent=None,
        root=None,
        schema_version=1,
        project_context=ProjectContext(
            project="tier-review-public-export-conflict",
            repo_url="https://example.invalid/public-export.git",
            base_commit=base_commit,
            branch=None,
            submodule_path=None,
            runners={"verify": "tests.runner"},
        ),
        execution=None,
        intent=(
            "Change structured conversion while preserving the public API."
        ),
        constraints=(),
        done_criteria=(),
        plan_policy=None,
        depends_on=(),
        tier_dag=TierDAG(tiers=(
            Tier(tier_id="t0", slices=(slice_,), depends_on=()),
        )),
    )


def _run_public_export_conflict(
    tmp_path: Path,
    monkeypatch,
    *,
    malformed_authority: bool = False,
    fail_final_gate: bool = False,
    block_reconciliation: bool = False,
    backend_type=_ConflictResolutionBackend,
    budget_usd: float | None = None,
    response_retry_budget: int = _DEFAULT_TIER_RESPONSE_RETRY_BUDGET,
    predecessor_relative_review: bool = False,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    base = _init_repo(repo)
    corpus_dir = tmp_path / "corpus" / "spec1"
    corpus_dir.mkdir(parents=True)
    Corpus(corpus_dir).put_spec(_spec_public_export_conflict(base))
    backend = backend_type(
        repo,
        malformed_authority=malformed_authority,
        block_reconciliation=block_reconciliation,
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *a, routing=None, log_dir=None, cwd=None,
        config_path=None, spec_dir=None, **kw: backend,
    )
    gate_calls = 0

    def gate(*args, **kwargs):  # noqa: ARG001
        nonlocal gate_calls
        gate_calls += 1
        if gate_calls == 2:
            failed = RunnerResult(
                role="verify",
                runner="tests.runner",
                returncode=1,
                values={},
                raw_output=b"ImportError: PublicSymbol is required",
                stderr=b"",
                duration_s=0.1,
            )
            outcome = BuildVerifyOutcome(
                "verify_failed",
                build=None,
                verify=failed,
            )
        elif fail_final_gate and gate_calls == 4:
            failed = RunnerResult(
                role="verify",
                runner="tests.runner",
                returncode=1,
                values={},
                raw_output=b"final regression",
                stderr=b"",
                duration_s=0.1,
            )
            outcome = BuildVerifyOutcome(
                "verify_failed",
                build=None,
                verify=failed,
            )
        else:
            outcome = BuildVerifyOutcome(
                "success",
                build=None,
                verify=None,
            )
        from crucible.workflows import _build_verify

        _build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="test_review_conflict_gate_stub",
            succeeded=outcome.classification.startswith("success"),
        )
        return outcome

    monkeypatch.setattr(
        "crucible.workflows.tier._build_verify.build_and_verify",
        gate,
    )
    from crucible.workflows.tier import run_tier

    rc = run_tier(
        spec=corpus_dir,
        tier_id="t0",
        cwd=str(repo),
        budget_usd=budget_usd,
        skip_build_verify=False,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        breach_policy=BreachPolicy(enabled=False),
        review_policy=ReviewPolicy(
            rubrics=("diff_scope", "tier_completeness"),
            retry_budget=1,
            **(
                {"predecessor_relative_review": True}
                if predecessor_relative_review
                else {}
            ),
        ),
        response_retry_budget=response_retry_budget,
    )
    run_dir = sorted((corpus_dir / "runs").glob("*tier*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    return rc, summary, backend, gate_calls, repo, Corpus(corpus_dir)


def _run(
    tmp_path: Path,
    monkeypatch,
    retry_budget: int,
    *,
    budget_usd: float | None = None,
    backend_type=_FailThenPassBackend,
    skip_build_verify: bool = True,
    development_budget_ledger: DevelopmentBudgetLedger | None = None,
    review_policy: ReviewPolicy | None = None,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    base = _init_repo(repo)
    corpus_dir = tmp_path / "corpus" / "spec1"
    corpus_dir.mkdir(parents=True)
    Corpus(corpus_dir).put_spec(_spec_single_slice(base))

    backend = backend_type(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *a, routing=None, log_dir=None, cwd=None,
        config_path=None, spec_dir=None, **kw: backend,
    )
    from crucible.workflows.tier import run_tier

    rc = run_tier(
        spec=corpus_dir, tier_id="t0", cwd=str(repo),
        budget_usd=budget_usd,
        skip_build_verify=skip_build_verify, skip_smoke_check=True,
        skip_mutation_scope=True, skip_smoke_bench=True,
        breach_policy=BreachPolicy(enabled=False),
        review_policy=(
            review_policy
            if review_policy is not None
            else ReviewPolicy(
                rubrics=("tier_completeness",), retry_budget=retry_budget,
            )
        ),
        development_budget_ledger=development_budget_ledger,
    )
    runs = [r for r in (corpus_dir / "runs").iterdir() if "tier" in r.name]
    summary = json.loads((runs[-1] / "summary.json").read_text())
    return rc, summary, backend


def test_review_retry_recovers_to_rc0(tmp_path, monkeypatch):
    """retry_budget=1: first review fails, the slice is re-implemented
    with feedback, the second review passes → tier lands (rc=0)."""
    from crucible.workflows import tier as tier_mod

    strict_review = tier_mod.review
    review_bounds = []

    def recording_review(*args, **kwargs):
        review_bounds.append((
            kwargs.get("response_retry_budget"),
            kwargs.get("chunk_chars"),
        ))
        return strict_review(*args, **kwargs)

    monkeypatch.setattr(tier_mod, "review", recording_review)
    rc, summary, backend = _run(tmp_path, monkeypatch, retry_budget=1)
    assert rc == 0, f"expected recovery to rc=0; summary status={summary.get('status')}"
    assert summary["status"] == "complete"  # STATUS_TIER_COMPLETE
    # Two reviews (fail, pass) and two implements (initial + one retry).
    assert backend.review_calls == 2
    assert backend.implement_calls == 2
    # Each semantic Phase-4 review independently gets the bounded autonomous
    # response-contract repairs. A valid model-authored domain ``revise``
    # must still reach the existing implementer-feedback retry path.
    assert review_bounds == [(8, 80_000), (8, 80_000)]


def test_tier_response_retry_budget_is_explicit_and_bounded(tmp_path):
    from crucible.workflows.tier import _parse_args, run_tier

    base = [
        "--spec", str(tmp_path / "spec"),
        "--tier", "t0",
    ]
    assert _parse_args(base).response_retry_budget == 8
    assert _parse_args([
        *base,
        "--response-retry-budget", "5",
    ]).response_retry_budget == 5
    with pytest.raises(SystemExit) as exc:
        _parse_args([*base, "--response-retry-budget", "-1"])
    assert exc.value.code == 2
    for invalid in ("9", "999999999999999999999999"):
        with pytest.raises(SystemExit) as exc:
            _parse_args([*base, "--response-retry-budget", invalid])
        assert exc.value.code == 2
    with pytest.raises(ValueError, match="must be at most 8"):
        run_tier(
            spec=tmp_path / "unopened-spec",
            tier_id="t0",
            cwd=str(tmp_path),
            response_retry_budget=9,
        )


def test_review_retry_blocked_is_terminal_without_rereview_or_fallback(
    tmp_path,
    monkeypatch,
):
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=2,
        backend_type=_BlockedReviewRetryBackend,
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert backend.implement_calls == 2
    assert backend.review_calls == 1
    assert len(summary["phase_4_reviews"]) == 1
    assert "phase_4_pre_breach_fallback" not in summary
    assert backend.repo.joinpath("file_0.py").read_text() == (
        "# implement attempt 1\n"
    )
    corpus = Corpus(tmp_path / "corpus" / "spec1")
    blocked = [
        corpus.get_record(ref, as_type=Implementation)
        for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).classification
        == "hard_fail_implementer_blocked"
    ]
    assert len(blocked) == 1
    assert "implementer_terminal_disposition" in blocked[0].artifacts


@pytest.mark.parametrize(
    ("backend_type", "budget_usd", "expected_status", "classification"),
    [
        (
            _AccountingDebtReviewRetryBackend,
            None,
            "incomplete_accounting",
            "hard_fail_incomplete_evidence",
        ),
        (
            _FailThenPassBackend,
            0.025,
            "budget_exhausted",
            "hard_fail_budget_exhausted",
        ),
    ],
)
def test_review_retry_paid_terminal_is_persisted_before_any_gate_or_rereview(
    tmp_path,
    monkeypatch,
    backend_type,
    budget_usd,
    expected_status,
    classification,
):
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=2,
        backend_type=backend_type,
        budget_usd=budget_usd,
    )

    assert rc == 1
    assert summary["status"] == expected_status
    assert backend.implement_calls == 2
    assert backend.review_calls == 1
    assert backend.repo.joinpath("file_0.py").read_text() == (
        "# implement attempt 1\n"
    )
    corpus = Corpus(tmp_path / "corpus" / "spec1")
    retained = corpus.get_record(
        corpus.latest_spec().implementation_refs[-1],
        as_type=Implementation,
    )
    assert retained.classification == classification


@pytest.mark.timeout(300)
def test_mandatory_tail_stays_protected_after_tier_review_retry(
    tmp_path,
    monkeypatch,
):
    policy = DevelopmentBudgetPolicy(
        task_budget_usd=1.0,
        planning_review_cap_usd=0.4,
        implementation_verifier_reserve_usd=0.5,
        contingency_usd=0.1,
        roles=(
            RoleAllocation(
                role="implementer",
                group="implementation_verifier",
                max_calls=3,
                max_output_tokens=100,
                max_wall_seconds=60.0,
                max_cost_usd=0.6,
            ),
            RoleAllocation(
                role="tier_completeness",
                group="implementation_verifier",
                max_calls=2,
                max_output_tokens=100,
                max_wall_seconds=60.0,
                max_cost_usd=0.1,
                protected_tail_usd=0.1,
            ),
            RoleAllocation(
                role="next_implementer",
                group="implementation_verifier",
                max_calls=1,
                max_output_tokens=100,
                max_wall_seconds=60.0,
                max_cost_usd=0.6,
            ),
        ),
    )

    class _RecordingLedger(DevelopmentBudgetLedger):
        def __init__(self, budget_policy):
            super().__init__(budget_policy)
            self.completion_snapshots = []

        def complete_protected_tail_role(self, role: str) -> None:
            metrics = self.to_summary()["autonomous_development_metrics"]
            self.completion_snapshots.append((
                role,
                dict(metrics["calls_by_role"]),
            ))
            super().complete_protected_tail_role(role)

    ledger = _RecordingLedger(policy)
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=1,
        development_budget_ledger=ledger,
    )

    assert rc == 0
    assert summary["status"] == "complete"
    assert backend.implement_calls == 2
    assert backend.review_calls == 2
    # Tier success is not the terminal owner boundary: a later Tier in the
    # Architect DAG can invoke the same mandatory rubric again.
    assert ledger.completion_snapshots == []
    tail = ledger.to_summary()["implementation_verifier_authority"][
        "protected_tail"
    ]
    assert tail["owners"]["tier_completeness"][
        "terminal_completed"
    ] is False
    assert tail["owners"]["tier_completeness"]["remaining_usd"] == 0.08
    assert tail["owners"]["tier_completeness"][
        "released_unused_usd"
    ] == 0.0

    class _RecordingBackend:
        name = "next-stub"
        model = "stub-model"

        def __init__(self):
            self.invocations = []

        def invoke(self, invocation):
            self.invocations.append(invocation)
            return InvocationResult(
                final_message="done",
                transcript=(),
                usage=Usage(
                    input_tokens=1,
                    output_tokens=1,
                    cost_usd=0.0,
                ),
                stop_reason="end_turn",
                completeness=_COMPLETE_EXECUTION,
                execution_trace=_COMPLETE_TRACE,
            )

    next_backend = _RecordingBackend()
    ledger.wrap("next_implementer", next_backend).invoke(Invocation(
        system="next tier",
        user="implement",
        tools=None,
        max_turns=1,
        budget_usd=0.6,
    ))
    assert next_backend.invocations[0].budget_usd == pytest.approx(0.48)


def test_response_contract_exhaustion_never_reimplements_domain_work(
    tmp_path,
    monkeypatch,
):
    """Infrastructure failure is terminal even with semantic retries enabled.

    Nine malformed reviewer responses are the initial response plus the eight
    default strict-response repairs. They must produce one deterministic
    inconclusive verdict; they must not be misread as domain feedback and sent
    to the implementer/rebuild loop. No reviewer ruled on the candidate, so
    the tier ends ``review_inconclusive`` and not ``review_failed``.
    """

    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=2,
        backend_type=_MalformedReviewBackend,
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert summary["phase_4_review_inconclusive"] == {
        "rubric": "tier_completeness",
        "domain": "protocol",
    }
    assert _tier_outcome(tmp_path)["terminal_class"] == "inconclusive"
    assert backend.review_calls == 9
    assert backend.implement_calls == 1
    assert len(summary["phase_4_reviews"]) == 1
    assert summary["phase_4_reviews"][0]["review_attempt"] == 0
    assert summary["phase_4_reviews"][0]["infrastructure_failure"] is True

    corpus = Corpus(tmp_path / "corpus" / "spec1")
    latest = corpus.latest_spec()
    assert latest is not None
    verdict = corpus.get_record(latest.verdict_refs[-1], as_type=Verdict)
    assert verdict.decision == "inconclusive"
    assert verdict.findings
    assert all(finding.source == "deterministic" for finding in verdict.findings)
    retry_manifest = json.loads(corpus.get_artifact(
        verdict.artifacts["review_retry_manifest"],
    ))
    assert retry_manifest["terminal_reason"] == "retries_exhausted"
    assert len(retry_manifest["attempts"]) == 9


@pytest.mark.parametrize(
    ("backend_type", "domain"),
    [
        pytest.param(_LostReviewerBackend, "infrastructure", id="lost"),
        # The reviewer backend returns a budget terminal: the summary names
        # the budget, not an outage.
        pytest.param(_BudgetStoppedReviewerBackend, "budget", id="budget"),
    ],
)
def test_lost_gating_reviewer_ends_review_inconclusive(
    tmp_path,
    monkeypatch,
    backend_type,
    domain: str,
):
    """A reviewer backend that is lost returns no verdict on the candidate.

    The same holds for a reviewer call that ends on its budget. The failed
    call carries complete accounting evidence; with unknown usage the tier
    ends ``incomplete_accounting`` before it reports the review.
    """

    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=2,
        backend_type=backend_type,
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert summary["phase_4_review_inconclusive"] == {
        "rubric": "tier_completeness",
        "domain": domain,
    }
    outcome = _tier_outcome(tmp_path)
    assert outcome["detail_status"] == "review_inconclusive"
    assert outcome["terminal_class"] == "inconclusive"
    # Everything a failed review refuses is still refused: no implementation
    # feedback, no final binding, no landing.
    assert backend.review_calls == 1
    assert backend.implement_calls == 1
    assert summary["phase_4_reviews"][0]["infrastructure_failure"] is True
    assert summary["phase_5_final_bindings"] == []
    assert "phase_4_pre_breach_fallback" not in summary
    assert "landed" not in _lifecycle_kinds(tmp_path)
    assert summary["costs"]["accounting_debt"] is False


def test_lost_gating_reviewer_with_unknown_usage_ends_incomplete_accounting(
    tmp_path,
    monkeypatch,
):
    """Accounting debt keeps its precedence over ``review_inconclusive``.

    The assertion on ``phase_4_review_inconclusive`` pins today's behaviour:
    the key stays in the summary under ``incomplete_accounting``. Dropping
    the key at that return is an open decision (outcome-taxonomy/A-corr-5).
    """

    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=2,
        backend_type=_LostReviewerUnknownUsageBackend,
    )

    assert rc == 1
    assert summary["status"] == "incomplete_accounting"
    assert _tier_outcome(tmp_path)["detail_status"] == "incomplete_accounting"
    assert summary["phase_4_review_inconclusive"] == {
        "rubric": "tier_completeness",
        "domain": "infrastructure",
    }
    assert summary["costs"]["accounting_debt"] is True
    assert backend.review_calls == 1
    assert backend.implement_calls == 1
    assert summary["phase_5_final_bindings"] == []
    assert "landed" not in _lifecycle_kinds(tmp_path)


def test_semantic_rejection_before_a_lost_reviewer_stays_review_failed(
    tmp_path,
    monkeypatch,
):
    """A ruling against the candidate stands when a later reviewer is lost."""

    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=0,
        backend_type=_ReviseThenLostReviewerBackend,
        review_policy=ReviewPolicy(
            rubrics=("diff_scope", "tier_completeness"),
            retry_budget=0,
        ),
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert "phase_4_review_inconclusive" not in summary
    assert _tier_outcome(tmp_path)["terminal_class"] == "permanent_failure"
    assert [
        (item["rubric"], item["infrastructure_failure"])
        for item in summary["phase_4_reviews"]
    ] == [("diff_scope", False), ("tier_completeness", True)]
    assert backend.implement_calls == 1


def test_lost_advisory_reviewer_does_not_gate_or_relabel_the_tier(
    tmp_path,
    monkeypatch,
):
    """An advisory rubric never gates, with or without a verdict."""

    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=0,
        backend_type=_LostReviewerBackend,
        review_policy=ReviewPolicy(
            rubrics=("spec_clarity",),
            advisory_rubrics=("spec_clarity",),
        ),
    )

    assert rc == 0
    assert summary["status"] == "complete"
    assert "phase_4_review_inconclusive" not in summary
    assert backend.review_calls == 1
    assert summary["phase_4_reviews"][0]["infrastructure_failure"] is True


def test_lost_rereview_of_a_retried_candidate_ends_review_inconclusive(
    tmp_path,
    monkeypatch,
):
    """Each pass reviews its own candidate.

    The first candidate was ruled against and re-implemented. Nobody ruled on
    the retry, so the run does not report the earlier ruling as its result.
    The retry is rolled back all the same.
    """

    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=1,
        backend_type=_LostRereviewBackend,
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert summary["phase_4_review_inconclusive"] == {
        "rubric": "tier_completeness",
        "domain": "infrastructure",
    }
    assert [
        (item["review_attempt"], item["infrastructure_failure"])
        for item in summary["phase_4_reviews"]
    ] == [(0, False), (1, True)]
    assert backend.review_calls == 2
    assert backend.implement_calls == 2
    assert (tmp_path / "repo" / "file_0.py").read_text() == (
        "# implement attempt 1\n"
    )
    assert summary["phase_5_final_bindings"] == []
    assert "landed" not in _lifecycle_kinds(tmp_path)


def test_lost_rereview_of_an_unchanged_candidate_stays_review_failed(
    tmp_path,
    monkeypatch,
):
    """A ruling stands for the bytes it was made on.

    The feedback retry changed nothing, so the pass that lost its reviewer
    looked at the candidate the first review had already ruled against.
    """

    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=1,
        backend_type=_UnchangedRetryLostRereviewBackend,
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert "phase_4_review_inconclusive" not in summary
    assert _tier_outcome(tmp_path)["terminal_class"] == "permanent_failure"
    assert [
        (item["review_attempt"], item["infrastructure_failure"])
        for item in summary["phase_4_reviews"]
    ] == [(0, False), (1, True)]
    assert backend.review_calls == 2
    assert backend.implement_calls == 2
    assert (tmp_path / "repo" / "file_0.py").read_text() == (
        "# implement attempt 1\n"
    )
    assert summary["phase_5_final_bindings"] == []
    assert "landed" not in _lifecycle_kinds(tmp_path)


def _review_terminal(*findings: tuple[str, str, str]):
    """A verdict shape carrying only what the domain helpers read."""

    return SimpleNamespace(
        decision="inconclusive",
        findings=tuple(
            SimpleNamespace(source=source, category=category, id=finding_id)
            for source, category, finding_id in findings
        ),
    )


def test_review_no_verdict_domain_puts_budget_first():
    from crucible.workflows.tier import _review_no_verdict_domain

    semantic = SimpleNamespace(
        decision="revise",
        findings=(
            SimpleNamespace(
                source="llm",
                category="partial_delivery",
                id="missing_wiring",
            ),
        ),
    )
    assert _review_no_verdict_domain(semantic) is None
    assert _review_no_verdict_domain(_review_terminal(
        ("deterministic", "reviewer_output", "response_schema_invalid"),
    )) == "protocol"
    assert _review_no_verdict_domain(_review_terminal(
        ("deterministic", "backend_error", "backend_transport"),
    )) == "infrastructure"
    # A reviewer stopped by its budget is a deterministic terminal that the
    # shared classifier files under infrastructure; the tier names the cause.
    assert _review_no_verdict_domain(_review_terminal(
        ("deterministic", "budget_exhausted", "backend_budget_exhausted"),
    )) == "budget"
    assert _review_no_verdict_domain(_review_terminal(
        ("deterministic", "backend_error", "backend_budget_overrun"),
    )) == "budget"


def test_no_retry_budget_abandons_on_first_failure(tmp_path, monkeypatch):
    """retry_budget=0 (default): the first review failure is terminal —
    rc=3, one review, one implement (no re-implement)."""
    rc, summary, backend = _run(tmp_path, monkeypatch, retry_budget=0)
    assert rc == 3
    assert summary["status"] == "review_failed"
    assert "phase_4_review_inconclusive" not in summary
    assert _tier_outcome(tmp_path)["terminal_class"] == "permanent_failure"
    assert backend.review_calls == 1
    assert backend.implement_calls == 1


def test_breach_disabled_re_review_rejection_rolls_back_retry(
    tmp_path,
    monkeypatch,
):
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=1,
        backend_type=_AlwaysReviseBackend,
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert backend.review_calls == 2
    assert backend.implement_calls == 2
    assert (tmp_path / "repo" / "file_0.py").read_text() == (
        "# implement attempt 1\n"
    )
    latest = Corpus(tmp_path / "corpus" / "spec1").latest_spec()
    assert latest is not None
    assert len(latest.implementation_refs) == 1


@pytest.mark.timeout(300)
def test_public_export_conflict_reconciles_and_lands_with_verdict_provenance(
    tmp_path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_mod

    strict_review = tier_mod.review
    authority_anchor_policies = []
    review_chunk_chars = []

    def recording_review(*args, **kwargs):
        rubric = args[1]
        review_chunk_chars.append(kwargs.get("chunk_chars"))
        if rubric.name == "review_conflict_authority":
            authority_anchor_policies.append(
                kwargs.get("review_anchor_policy")
            )
        return strict_review(*args, **kwargs)

    monkeypatch.setattr(tier_mod, "review", recording_review)
    rc, summary, backend, gate_calls, repo, corpus = (
        _run_public_export_conflict(tmp_path, monkeypatch)
    )

    assert rc == 0
    assert authority_anchor_policies == ["off"]
    assert review_chunk_chars == [80_000] * 5
    assert summary["status"] == "complete"
    assert gate_calls == 4
    assert backend.implement_calls == 3
    assert backend.diff_scope_calls == 2
    assert backend.completeness_calls == 2
    assert backend.authority_calls == 1
    assert (repo / "file_0.py").read_text() == (
        "# reconciled PublicSymbol stable\n"
    )
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "landed"
    assert [
        item["classification"] for item in conflict["records"]
    ] == ["actionable", "verification_conflict"]
    verdict_ref = conflict["authority_verdict_ref"]
    assert verdict_ref in [str(ref) for ref in corpus.latest_spec().verdict_refs]
    verdict = corpus.get_record(ContentHash(verdict_ref), as_type=Verdict)
    assert verdict.rubric == "review_conflict_authority"
    binding_summary = summary["phase_5_final_bindings"][-1]
    assert binding_summary["review_conflict_verdict_ref"] == verdict_ref
    final_impl = corpus.get_record(
        corpus.latest_spec().implementation_refs[-1],
        as_type=Implementation,
    )
    input_ref = final_impl.artifacts["review_conflict_authority_input"]
    assert input_ref == verdict.artifact_ref
    binding_note = json.loads(corpus.get_artifact(
        final_impl.artifacts["tier_final_workspace_binding"],
    ))
    assert binding_note["review_conflict_verdict_ref"] == verdict_ref


def test_review_conflict_reconciliation_blocked_stops_fresh_reviews(
    tmp_path,
    monkeypatch,
):
    rc, summary, backend, gate_calls, repo, corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            block_reconciliation=True,
        )
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert gate_calls == 2
    assert backend.implement_calls == 3
    assert backend.diff_scope_calls == 1
    assert backend.completeness_calls == 1
    assert backend.authority_calls == 1
    assert repo.joinpath("file_0.py").read_text() == (
        "# candidate PublicSymbol reordered\n"
    )
    assert summary["phase_4_review_conflict_authority"]["status"] == (
        "reconciliation_implementer_terminal"
    )
    blocked = [
        corpus.get_record(ref, as_type=Implementation)
        for ref in corpus.latest_spec().implementation_refs
        if corpus.get_record(ref, as_type=Implementation).classification
        == "hard_fail_implementer_blocked"
    ]
    assert len(blocked) == 1
    assert "implementer_terminal_disposition" in blocked[0].artifacts


@pytest.mark.parametrize(
    (
        "backend_type",
        "expected_status",
        "expected_classification",
        "expected_accounting_debt",
    ),
    (
        pytest.param(
            _AccountingDebtConflictResolutionBackend,
            "incomplete_accounting",
            "hard_fail_incomplete_evidence",
            ("token_usage_complete", "cost_complete"),
            id="accounting-over-budget",
        ),
        pytest.param(
            _BudgetConflictResolutionBackend,
            "budget_exhausted",
            "hard_fail_budget_exhausted",
            (),
            id="budget",
        ),
    ),
)
def test_review_conflict_paid_terminal_stops_before_gate_or_fresh_review(
    tmp_path,
    monkeypatch,
    backend_type,
    expected_status,
    expected_classification,
    expected_accounting_debt,
):
    rc, summary, backend, gate_calls, repo, corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            backend_type=backend_type,
            budget_usd=0.1,
        )
    )

    assert rc == 1
    assert summary["status"] == expected_status
    assert summary["phase_4_review_conflict_authority"]["status"] == (
        expected_status
    )
    # The initial candidate gate and rejected review-retry gate ran before the
    # conflict. The terminal reconciliation must not reach its own gate.
    assert gate_calls == 2
    assert backend.implement_calls == 3
    assert backend.diff_scope_calls == 1
    assert backend.completeness_calls == 1
    assert backend.authority_calls == 1
    assert "phase_4_pre_breach_fallback" not in summary
    assert "phase_5_cumulative_verification" not in summary
    assert repo.joinpath("file_0.py").read_text() == (
        "# candidate PublicSymbol reordered\n"
    )

    latest = corpus.latest_spec()
    assert latest is not None
    implementation_ref = latest.implementation_refs[-1]
    failed = corpus.get_record(
        implementation_ref,
        as_type=Implementation,
    )
    assert failed.classification == expected_classification
    assert failed.accounting_debt == expected_accounting_debt
    assert b"reconciled PublicSymbol stable" in corpus.get_artifact(
        failed.diff_ref
    )
    assert "implementer_terminal_disposition" not in failed.artifacts

    run_dir = sorted(
        (tmp_path / "corpus" / "spec1" / "runs").glob("*tier*")
    )[-1]
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text().splitlines()
    ]
    terminal_events = [
        event
        for event in events
        if event.get("status") == expected_status
        and event.get("slice_id") == "s0"
    ]
    assert terminal_events == [{
        "implementation_ref": str(implementation_ref),
        "phase": 4,
        "slice_id": "s0",
        "status": expected_status,
    }]


def test_malformed_review_conflict_authority_fails_closed_after_exact_rollback(
    tmp_path,
    monkeypatch,
):
    rc, summary, backend, gate_calls, repo, _corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            malformed_authority=True,
            response_retry_budget=2,
        )
    )

    assert rc == 3
    # The candidate under review was ruled against by both gating reviewers
    # before the authority call was lost: the rejection stands.
    assert summary["status"] == "review_failed"
    assert "phase_4_review_inconclusive" not in summary
    assert gate_calls == 2
    assert backend.implement_calls == 2
    assert backend.authority_calls == 3
    assert (repo / "file_0.py").read_text() == (
        "# candidate PublicSymbol reordered\n"
    )
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "inconclusive"
    assert summary["phase_5_final_bindings"] == []


@pytest.mark.timeout(300)
def test_lost_fresh_reviewer_after_reconciliation_ends_review_inconclusive(
    tmp_path,
    monkeypatch,
):
    """The reconciled bytes are a new candidate; nobody ruled on them."""

    rc, summary, backend, gate_calls, repo, _corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            backend_type=_LostFreshReviewerConflictBackend,
        )
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert summary["phase_4_review_inconclusive"] == {
        "rubric": "diff_scope",
        "domain": "infrastructure",
    }
    assert _tier_outcome(tmp_path)["terminal_class"] == "inconclusive"
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "fresh_reviews_failed"
    # Initial candidate, rejected retry and reconciliation each reached the
    # gate; the final gate did not run.
    assert gate_calls == 3
    assert backend.implement_calls == 3
    assert backend.diff_scope_calls == 2
    assert backend.completeness_calls == 2
    assert summary["phase_5_final_bindings"] == []
    assert "landed" not in _lifecycle_kinds(tmp_path)
    # The unapproved reconciliation is rolled back like a rejected one.
    assert (repo / "file_0.py").read_text() == (
        "# candidate PublicSymbol reordered\n"
    )


@pytest.mark.timeout(300)
def test_fresh_rejection_beside_a_lost_fresh_reviewer_stays_review_failed(
    tmp_path,
    monkeypatch,
):
    """The fresh pass runs every mandatory rubric; one ruling is enough."""

    rc, summary, backend, gate_calls, repo, _corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            backend_type=functools.partial(
                _LostFreshReviewerConflictBackend,
                reject_fresh_completeness=True,
            ),
        )
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert "phase_4_review_inconclusive" not in summary
    assert _tier_outcome(tmp_path)["terminal_class"] == "permanent_failure"
    assert summary["phase_4_review_conflict_authority"]["status"] == (
        "fresh_reviews_failed"
    )
    assert gate_calls == 3
    assert backend.diff_scope_calls == 2
    assert backend.completeness_calls == 2
    assert (repo / "file_0.py").read_text() == (
        "# candidate PublicSymbol reordered\n"
    )


def test_invalid_conflict_packet_starts_no_paid_authority_call(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        "crucible.workflows.tier._REVIEW_CONFLICT_MAX_EVIDENCE_BYTES",
        64,
    )
    rc, summary, backend, gate_calls, repo, _corpus = (
        _run_public_export_conflict(tmp_path, monkeypatch)
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert gate_calls == 2
    assert backend.authority_calls == 0
    assert backend.implement_calls == 2
    assert (repo / "file_0.py").read_text() == (
        "# candidate PublicSymbol reordered\n"
    )
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "inconclusive"
    assert conflict["cost_usd"] == 0.0
    assert "authority_verdict_ref" not in conflict
    assert any("size limit" in item for item in conflict["errors"])


def test_review_conflict_final_gate_failure_rolls_back_reconciliation(
    tmp_path,
    monkeypatch,
):
    rc, summary, backend, gate_calls, repo, _corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            fail_final_gate=True,
        )
    )

    assert rc == 1
    assert summary["status"] == "final_binding_failed"
    assert gate_calls == 4
    assert backend.implement_calls == 3
    assert (repo / "file_0.py").read_text() == (
        "# candidate PublicSymbol reordered\n"
    )
    assert summary["phase_5_final_bindings"] == []


@pytest.mark.timeout(300)
def test_review_retry_gate_mutation_restores_without_reusing_checkpoint(
    tmp_path,
    monkeypatch,
):
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows._build_verify import BuildVerifyOutcome

    gate_calls = 0

    def _gate(*args, **kwargs):  # noqa: ARG001
        nonlocal gate_calls
        gate_calls += 1
        if gate_calls == 2:
            target = tmp_path / "repo" / "file_0.py"
            target.write_text(
                target.read_text() + "# forbidden gate mutation\n"
            )
        outcome = BuildVerifyOutcome("success", build=None, verify=None)
        tier_workflow._build_verify._settle_no_process_writer_epoch(
            kwargs.get("writer_epoch_members"),
            phase="test_review_retry_gate_stub",
            succeeded=True,
        )
        return outcome

    monkeypatch.setattr(tier_workflow._build_verify, "build_and_verify", _gate)
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=1,
        skip_build_verify=False,
    )

    assert rc == 0
    assert summary["status"] == "complete"
    assert backend.review_calls == 2
    assert gate_calls == 3
    assert (tmp_path / "repo" / "file_0.py").read_text() == (
        "# implement attempt 1\n"
    )
    latest = Corpus(tmp_path / "corpus" / "spec1").latest_spec()
    assert latest is not None
    landed, pending = tier_workflow._partition.partition_for_resume(
        Corpus(tmp_path / "corpus" / "spec1"),
        latest.tier_dag.tiers[0],
        spec=latest,
    )
    assert pending == ()
    assert "s0" in landed


def test_zero_budget_starts_no_backend_call(tmp_path, monkeypatch):
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=1,
        budget_usd=0.0,
    )
    assert rc == 1
    assert summary["status"] == "budget_exhausted"
    assert backend.implement_calls == 0
    assert backend.review_calls == 0


def _run_two_slices(
    tmp_path: Path,
    monkeypatch,
    *,
    budget_usd: float,
    review_policy: ReviewPolicy,
):
    repo = tmp_path / "repo"
    repo.mkdir()
    base = _init_repo(repo)
    corpus_dir = tmp_path / "corpus" / "spec1"
    corpus_dir.mkdir(parents=True)
    Corpus(corpus_dir).put_spec(_spec_two_slices(base))
    backend = _TwoSliceFailThenPassBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda role, *a, routing=None, log_dir=None, cwd=None,
        config_path=None, spec_dir=None, **kw: backend,
    )

    from crucible.workflows.tier import run_tier

    rc = run_tier(
        spec=corpus_dir,
        tier_id="t0",
        cwd=str(repo),
        budget_usd=budget_usd,
        max_concurrent_slices=1,
        skip_build_verify=True,
        skip_smoke_check=True,
        skip_mutation_scope=True,
        skip_smoke_bench=True,
        breach_policy=BreachPolicy(enabled=False),
        review_policy=review_policy,
    )
    run_dir = sorted((corpus_dir / "runs").glob("*tier*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    return rc, summary, backend


def test_exact_cap_between_serial_slices_starts_no_second_implement(
    tmp_path,
    monkeypatch,
):
    rc, summary, backend = _run_two_slices(
        tmp_path,
        monkeypatch,
        budget_usd=0.01,
        review_policy=ReviewPolicy(rubrics=()),
    )
    assert rc == 1
    assert summary["status"] == "budget_exhausted"
    assert backend.implement_calls == 1
    assert backend.review_calls == 0


def test_exact_cap_between_review_retry_slices_starts_no_second_retry(
    tmp_path,
    monkeypatch,
):
    # Two initial implements + one failing review + one retry = $0.04.
    # The second slice retry must not start with remaining==0.
    rc, summary, backend = _run_two_slices(
        tmp_path,
        monkeypatch,
        budget_usd=0.04,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
    )
    assert rc == 1
    assert summary["status"] == "budget_exhausted"
    assert backend.implement_calls == 3
    assert backend.review_calls == 1


# ---------------------------------------------------------------------------
# The authority packet carries the predecessor-relative view reviewers saw
# ---------------------------------------------------------------------------


def _review_view(review_diff: bytes):
    from crucible.workflows import _review_diff

    return _review_diff.ReviewDiffView(
        predecessor_state_sha256="sha256:" + "1" * 64,
        predecessor_tree="2" * 40,
        candidate_tree="3" * 40,
        candidate_diff_sha256="4" * 64,
        review_diff=review_diff,
        review_diff_sha256=hashlib.sha256(review_diff).hexdigest(),
    )


def _packet_with_view(review_diff: bytes):
    slice_ = Slice(
        id="s0",
        directive=ImplementationDirective(
            slice_id="s0",
            intent=(
                "Implement behavior. Remove PublicSymbol from export surface. "
                "Preserve compatibility."
            ),
            files_in_scope=("file_0.py",),
            creates_paths=(),
            verify_mode="tests",
            blast_radius={"max_files": 1},
        ),
    )
    _clause, _artifact, _digest, plain = _conflict_fixture()
    indexed = _review_conflict_index([(
        "tier_completeness",
        (Finding(
            id="remove_public_symbol",
            severity="Medium",
            category="partial_delivery",
            evidence=(Evidence(
                source_id="artifact",
                kind="slice_directive",
                location="s0",
                excerpt="Remove PublicSymbol from export surface.",
            ),),
            suggested_action="generated reviewer prose must not be authority",
            source="llm",
            criterion_id="slice_delivery",
            confidence=0.99,
            disposition="confirmed",
        ),),
    )])
    artifact, digest, packet = _build_review_conflict_authority_artifact(
        issue_text="Change behavior while preserving the public API.",
        tier=Tier(tier_id="t0", slices=(slice_,), depends_on=()),
        candidate_diff=b"diff --git a/file_0.py b/file_0.py\n+PublicSymbol\n",
        retry_diffs=(b"diff --git a/file_0.py b/file_0.py\n-PublicSymbol\n",),
        gate_rejections=tuple(plain["gate_rejections"]),
        indexed_findings=indexed,
        candidate_review_view=_review_view(review_diff),
    )
    return artifact, digest, packet, plain


def test_review_conflict_packet_without_a_view_is_unchanged():
    _clause, artifact, digest, packet = _conflict_fixture()

    assert set(packet["candidate"]) == {"sha256", "diff"}
    assert b"review_diff" not in artifact
    rendered, rendered_digest = _render_review_conflict_authority_artifact(
        packet
    )
    assert (rendered, rendered_digest) == (artifact, digest)


def test_review_conflict_packet_binds_the_reviewed_view_beside_the_candidate():
    review_diff = b"diff --git a/file_0.py b/file_0.py\n+PublicSymbol reordered\n"
    artifact, digest, packet, plain = _packet_with_view(review_diff)

    view = packet["candidate"]["review_diff"]
    assert view == {
        "base": "accepted_predecessor_state",
        "predecessor_state_sha256": "sha256:" + "1" * 64,
        "sha256": hashlib.sha256(review_diff).hexdigest(),
        "diff": review_diff.decode(),
        "cite_as": "candidate.review_diff",
    }
    # The base-relative candidate stays beside it, and both are hash-bound.
    assert packet["candidate"]["sha256"] == plain["candidate"]["sha256"]
    assert digest != _render_review_conflict_authority_artifact(plain)[1]
    assert b"candidate.review_diff" in artifact

    verbatim = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet, extra_evidence=(Evidence(
            source_id="artifact",
            kind="candidate_review_diff",
            location="candidate.review_diff",
            excerpt="+PublicSymbol reordered",
        ),)),
    )
    assert verbatim["status"] == "admitted", verbatim["errors"]

    forged = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet, extra_evidence=(Evidence(
            source_id="artifact",
            kind="candidate_review_diff",
            location="candidate.review_diff",
            excerpt="-PublicSymbol was never here",
        ),)),
    )
    assert forged["status"] == "inconclusive"
    assert any(
        "candidate review diff citation is not verbatim" in item
        for item in forged["errors"]
    )


def test_review_conflict_review_diff_location_needs_a_view():
    _clause, _artifact, _digest, packet = _conflict_fixture()

    outcome = _validate_review_conflict_authority_verdict(
        packet=packet,
        verdict=_conflict_verdict(packet, extra_evidence=(Evidence(
            source_id="artifact",
            kind="candidate_review_diff",
            location="candidate.review_diff",
            excerpt="+PublicSymbol",
        ),)),
    )

    assert outcome["status"] == "inconclusive"
    assert any("invalid location" in item for item in outcome["errors"])


def test_review_conflict_oversized_view_is_an_input_error():
    review_diff = b"+" + b"x" * 200_000 + b"\n"
    _artifact, _digest, packet, _plain = _packet_with_view(review_diff)

    assert "review-conflict diff evidence exceeds size limit" in (
        packet["input_errors"]
    )
    assert packet["candidate"]["review_diff"]["diff"] is None
    assert packet["candidate"]["diff"] is None


def test_tier_completeness_view_section_keeps_evidence_on_the_union_digest():
    slice_ = Slice(
        id="s0",
        directive=ImplementationDirective(
            slice_id="s0",
            intent="Extend the shared value.",
            files_in_scope=("file_0.py",),
            creates_paths=(),
            verify_mode="tests",
            blast_radius={"max_files": 1},
        ),
    )
    tier = Tier(tier_id="t1", slices=(slice_,), depends_on=())
    union = b"diff --git a/file_0.py b/file_0.py\n+accepted = 1\n+own = 2\n"
    view = _review_view(b"diff --git a/file_0.py b/file_0.py\n+own = 2\n")
    union_digest = "sha256:" + hashlib.sha256(union).hexdigest()
    evidence = tuple(
        {
            "slice_id": "s0",
            "classification": "success",
            "build_verify": "success",
            "candidate_diff_sha256": digest,
        }
        for digest in (union_digest, "sha256:" + view.review_diff_sha256)
    )

    plain = _render_tier_completeness_artifact(
        tier, union, verification_evidence=evidence,
    )
    assert _render_tier_completeness_artifact(
        tier, union, verification_evidence=evidence, review_view=None,
    ) == plain
    viewed = _render_tier_completeness_artifact(
        tier, union, verification_evidence=evidence, review_view=view,
    ).decode("utf-8")

    own = viewed.index("## THIS TIER'S CHANGE")
    background = viewed.index("## UNION DIFF")
    assert own < background
    assert "+own = 2" in viewed[own:background]
    assert "+accepted = 1" not in viewed[own:background]
    assert f"candidate_diff_sha256: {union_digest}" in viewed[background:]
    assert f"review_diff_sha256: sha256:{view.review_diff_sha256}" in viewed
    # Only evidence bound to the base-relative digest is rendered.
    rendered = json.loads(
        viewed.split("## WORKFLOW-RECORDED VERIFICATION EVIDENCE", 1)[1]
        .split("```json", 1)[1]
        .split("```", 1)[0]
    )
    assert [item["candidate_diff_sha256"] for item in rendered] == [
        union_digest
    ]


# ---------------------------------------------------------------------------
# One re-ask of a gating review that stopped on coverage alone
# ---------------------------------------------------------------------------
#
# A gating review that returns ``inconclusive`` with no finding, claiming
# only incomplete coverage, on an artifact the program measured as delivered
# whole (every character, one payload per source, no chunking, no library
# elision) is asked once more per gating rubric per tier run, with the
# measures stated. Every other verdict takes today's path unchanged.

_SHAPE_OMISSION = "The reviewer did not confirm the tail of the listed file."
_DIFF_SCOPE_SOURCES = [
    "artifact",
    "context:files_in_scope",
    "context:creates_paths",
    "context:dependency_provided_files",
    "context:directive_intent",
]
_REASK_HEADING = "=== CRUCIBLE HARNESS DELIVERY MEASURES ==="


def _review_reply(step: str, rubric: str) -> InvocationResult:
    """One scripted reviewer reply for ``step`` on ``rubric``."""

    if step == "lost":
        return _lost_reviewer_result()
    if step == "budget":
        return replace(
            _lost_reviewer_result(),
            stop_reason="budget_exhausted",
            error=BudgetExhausted(
                spent_usd=0.0,
                limit_usd=0.5,
                message="review budget exhausted",
            ),
        )
    sources = (
        _DIFF_SCOPE_SOURCES if rubric == "diff_scope" else ["artifact"]
    )
    message: dict
    if step == "malformed":
        message = {"schema_version": "assay.review.v2"}
    elif step == "pass":
        message = {
            "schema_version": "assay.review.v2",
            "decision": "pass",
            "reasoning": "Nothing material is missing.",
            "coverage": {
                "complete": True,
                "sources_reviewed": sources,
                "omissions": [],
            },
            "findings": [],
        }
    elif step == "revise":
        assert rubric == "tier_completeness"
        message = json.loads(_FAIL_VERDICT)
    elif step == "finding_inconclusive":
        message = json.loads(_FAIL_VERDICT)
        message["decision"] = "inconclusive"
    elif step in {"shape", "elided_shape"}:
        omission = (
            "Assay elided 10 characters from artifact"
            if step == "elided_shape"
            else _SHAPE_OMISSION
        )
        message = {
            "schema_version": "assay.review.v2",
            "decision": "inconclusive",
            "reasoning": "Coverage of the input was incomplete.",
            "coverage": {
                "complete": False,
                "sources_reviewed": sources,
                "omissions": [omission],
            },
            "findings": [],
        }
    else:  # pragma: no cover - a test typo
        raise AssertionError(step)
    return InvocationResult(
        final_message=json.dumps(message),
        transcript=(),
        usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.01),
        stop_reason="end_turn",
        completeness=_COMPLETE_EXECUTION,
        execution_trace=_COMPLETE_TRACE,
    )


def _invocation_rubric(invocation) -> str:
    system = " ".join((getattr(invocation, "system", "") or "").split())
    if "adversarial reviewer of implementer diffs" in system:
        return "diff_scope"
    return "tier_completeness"


class _ScriptedReviewBackend(_FailThenPassBackend):
    """Replies per rubric from ``script``; the last step repeats.

    Every provider attempt, form repairs included, takes the next step.
    """

    script: dict[str, tuple[str, ...]] = {}

    def __init__(self, repo: Path):
        super().__init__(repo)
        self.review_prompts: list[tuple[str, str]] = []
        self.implement_prompts: list[str] = []
        self._steps: dict[str, int] = {}

    def invoke(self, invocation) -> InvocationResult:
        if not self._is_review(invocation):
            self.implement_prompts.append(
                (getattr(invocation, "system", "") or "")
                + (getattr(invocation, "user", "") or "")
            )
            return super().invoke(invocation)
        self.review_calls += 1
        rubric = _invocation_rubric(invocation)
        index = self._steps.get(rubric, 0)
        self._steps[rubric] = index + 1
        steps = self.script[rubric]
        self.review_prompts.append(
            (rubric, getattr(invocation, "user", "") or "")
        )
        return _review_reply(steps[min(index, len(steps) - 1)], rubric)


def _scripted(**script: tuple[str, ...]) -> type[_ScriptedReviewBackend]:
    return type(
        "_Scripted",
        (_ScriptedReviewBackend,),
        {"script": dict(script)},
    )


def _events(tmp_path: Path) -> list[dict]:
    path = _tier_run_dir(tmp_path) / "events.jsonl"
    return [
        json.loads(line)
        for line in path.read_text().splitlines()
        if line.strip()
    ]


def _spy_reask_predicate(monkeypatch) -> list:
    """Record every decision of the predicate as ``(rubric, measures)``."""

    from crucible.workflows import tier as tier_mod

    predicate = tier_mod._coverage_reask_measures
    decisions: list = []

    def spy(*args, **kwargs):
        result = predicate(*args, **kwargs)
        decisions.append((kwargs["rubric_name"], result))
        return result

    monkeypatch.setattr(tier_mod, "_coverage_reask_measures", spy)
    return decisions


def _reask_rows(summary: dict) -> list[dict]:
    return [
        row for row in summary["phase_4_reviews"]
        if "review_reask_reason" in row
    ]


_FIRST_ROW_KEYS = [
    "rubric",
    "passed",
    "infrastructure_failure",
    "finding_count",
    "cost_usd",
    "review_attempt",
]


# --- the predicate, on built verdicts -------------------------------------


def _unit_verdict(
    corpus: Corpus,
    *,
    rubric: str = "tier_completeness",
    decision: str = "inconclusive",
    findings: tuple = (),
    complete: bool = False,
    omissions: tuple[str, ...] = (_SHAPE_OMISSION,),
    chars_total: object = 1000,
    chars_reviewed: object = 1000,
    payload_count: object = 1,
    telemetry: bytes | None = None,
    chunked: bool = False,
    with_telemetry: bool = True,
) -> Verdict:
    artifacts: dict[str, ContentHash] = {}
    if with_telemetry:
        artifacts["review_call_telemetry"] = corpus.put_artifact(
            telemetry if telemetry is not None else json.dumps({
                "attempts": [{"source_payload_count": payload_count}],
            }).encode(),
            kind="review_call_telemetry",
        )
    if chunked:
        artifacts["review_source_manifest"] = corpus.put_artifact(
            b"{}", kind="review_source_manifest",
        )
    return Verdict(
        rubric=rubric,
        decision=decision,
        findings=findings,
        artifact_ref=corpus.put_artifact(b"x" * 1000, kind="reviewed"),
        artifact_commit=None,
        reasoning="scripted",
        coverage=ReviewCoverage(
            complete=complete,
            sources_reviewed=("artifact",),
            omissions=omissions,
            artifact_chars_total=chars_total,  # type: ignore[arg-type]
            artifact_chars_reviewed=chars_reviewed,  # type: ignore[arg-type]
        ),
        backend_name="stub",
        transcript_ref=None,
        cost_usd=0.01,
        execution=None,
        artifacts=artifacts,
    )


def _measures(verdict, corpus, **overrides):
    from crucible.workflows.tier import _coverage_reask_measures

    kwargs = {
        "rubric_name": verdict.rubric,
        "advisory_rubrics": (),
        "artifact": b"x" * 1000,
        "context": None,
        "corpus": corpus,
    }
    kwargs.update(overrides)
    return _coverage_reask_measures(verdict, **kwargs)


def _unit_finding(source: str) -> Finding:
    return Finding(
        id=f"{source}-finding",
        severity="Medium",
        category="partial_delivery",
        evidence=(),
        suggested_action=None,
        source=source,  # type: ignore[arg-type]
    )


def test_coverage_reask_fires_on_the_exact_shape(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    assert _measures(_unit_verdict(corpus), corpus) == {
        "artifact_chars_reviewed": 1000,
        "artifact_chars_total": 1000,
        "artifact_chars_sent": 1000,
        "source_payload_count": 1,
        "source_payload_expected": 1,
        "chunk_manifest": False,
        "elision_omission_count": 0,
        "finding_count": 0,
        "omission_count": 1,
    }


@pytest.mark.parametrize(
    ("payload_count", "fires"), [(5, True), (4, False), (6, False)],
)
def test_coverage_reask_counts_one_payload_per_scope_source(
    tmp_path, payload_count, fires,
):
    corpus = Corpus(tmp_path / "corpus")
    verdict = _unit_verdict(
        corpus, rubric="diff_scope", payload_count=payload_count,
    )
    context = {name: "value" for name in ("a", "b", "c", "d")}
    measures = _measures(verdict, corpus, context=context)
    if fires:
        assert measures is not None
        assert measures["source_payload_expected"] == 5
    else:
        assert measures is None


@pytest.mark.parametrize("source", ["llm", "deterministic"])
def test_coverage_reask_never_fires_with_a_finding(tmp_path, source):
    corpus = Corpus(tmp_path / "corpus")
    verdict = _unit_verdict(corpus, findings=(_unit_finding(source),))
    assert _measures(verdict, corpus) is None


def test_coverage_reask_never_fires_on_a_chunked_review(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    assert _measures(_unit_verdict(corpus, chunked=True), corpus) is None


@pytest.mark.parametrize(
    ("total", "reviewed", "sent"),
    [
        (1000, 999, 1000),
        (1000, 1000, 999),
        (0, 0, 0),
        (True, True, 1),
        ("1000", "1000", 1000),
    ],
)
def test_coverage_reask_needs_every_character_reviewed_and_sent(
    tmp_path, total, reviewed, sent,
):
    corpus = Corpus(tmp_path / "corpus")
    verdict = _unit_verdict(
        corpus, chars_total=total, chars_reviewed=reviewed,
    )
    assert _measures(verdict, corpus, artifact=b"x" * sent) is None


@pytest.mark.parametrize(
    "omission",
    [
        "Assay elided 12 characters from artifact",
        "Assay elided 12 characters from context:directive_intent",
    ],
)
def test_coverage_reask_never_fires_after_a_library_elision(
    tmp_path, omission,
):
    corpus = Corpus(tmp_path / "corpus")
    verdict = _unit_verdict(corpus, omissions=(_SHAPE_OMISSION, omission))
    assert _measures(verdict, corpus) is None


@pytest.mark.parametrize(
    "variant",
    [
        {"decision": "revise"},
        {"decision": "reject"},
        {"decision": "pass", "complete": True, "omissions": ()},
        {"complete": True, "omissions": ()},
        {"rubric": "api_contract_fidelity"},
        {"advisory": True},
    ],
)
def test_coverage_reask_needs_a_gating_inconclusive_incomplete_verdict(
    tmp_path, variant,
):
    corpus = Corpus(tmp_path / "corpus")
    variant = dict(variant)
    advisory = variant.pop("advisory", False)
    verdict = _unit_verdict(corpus, **variant)
    advisory_rubrics = (verdict.rubric,) if advisory else ()
    assert _measures(
        verdict, corpus, advisory_rubrics=advisory_rubrics,
    ) is None


@pytest.mark.parametrize(
    "telemetry",
    [
        None,
        b"not json",
        json.dumps([]).encode(),
        json.dumps({"attempts": []}).encode(),
        json.dumps({"attempts": [{"source_payload_count": True}]}).encode(),
        json.dumps({"attempts": ["one"]}).encode(),
    ],
)
def test_coverage_reask_fails_closed_on_unreadable_telemetry(
    tmp_path, telemetry,
):
    corpus = Corpus(tmp_path / "corpus")
    verdict = _unit_verdict(
        corpus,
        telemetry=telemetry,
        with_telemetry=telemetry is not None,
    )
    assert _measures(verdict, corpus) is None

    class _BrokenCorpus:
        def get_artifact(self, _ref):
            raise OSError("unreadable")

    assert _measures(_unit_verdict(corpus), _BrokenCorpus()) is None


def test_coverage_reask_elision_prefix_is_the_library_text():
    from assay.primitives.review import _parse_coverage

    from crucible.workflows import tier as tier_mod

    coverage, _model_complete = _parse_coverage(
        {
            "complete": True,
            "sources_reviewed": ["artifact"],
            "omissions": [],
        },
        total_chars=10,
        reviewed_chars=5,
        source_elisions={"artifact": (10, 5)},
        required_sources=(),
    )
    assert coverage.complete is False
    assert any(
        item.startswith(tier_mod._ASSAY_ELISION_OMISSION_PREFIX)
        for item in coverage.omissions
    )


def test_coverage_reask_rubric_changes_only_the_user_template():
    import dataclasses

    from crucible.rubrics import load as load_rubric
    from crucible.workflows.tier import _coverage_reask_rubric

    for name in ("tier_completeness", "diff_scope"):
        rubric = load_rubric(name)
        asked = _coverage_reask_rubric(rubric, {
            "artifact_chars_total": 1234,
            "artifact_chars_reviewed": 1234,
        })
        for item in dataclasses.fields(rubric):
            if item.name != "user_template":
                assert getattr(asked, item.name) == getattr(rubric, item.name)
        suffix = asked.user_template[len(rubric.user_template):]
        assert asked.user_template.startswith(rubric.user_template)
        # The statement says only what the code checks.
        assert suffix == (
            "\n\n" + _REASK_HEADING + "\n"
            "The harness measured what this request delivered to you. The "
            "artifact holds 1234 characters, and all 1234 of them are in "
            "this prompt. The review was not split into chunks, and the "
            "library that built this prompt elided no characters from any "
            "source.\n"
        )
        assert "{" not in suffix and "}" not in suffix
    asked = _coverage_reask_rubric(load_rubric("tier_completeness"), {
        "artifact_chars_total": 5,
        "artifact_chars_reviewed": 5,
    })
    assert asked.user_template.format(artifact="x").endswith(
        "elided no characters from any source.\n"
    )


# --- end to end through the real review -----------------------------------


def test_coverage_reask_pass_continues_the_tier(
    tmp_path, monkeypatch, caplog,
):
    import logging

    caplog.set_level(logging.INFO, logger="crucible.workflows.tier")
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=1,
        backend_type=_scripted(tier_completeness=("shape", "pass")),
    )

    assert rc == 0, summary.get("status")
    assert summary["status"] == "complete"
    assert backend.review_calls == 2
    assert backend.implement_calls == 1
    first, second = summary["phase_4_reviews"]
    assert sorted(first) == sorted(_FIRST_ROW_KEYS)
    assert first["passed"] is False
    assert first["finding_count"] == 0
    assert sorted(second) == sorted([
        *_FIRST_ROW_KEYS,
        "review_reask_reason",
        "review_reask_measures",
        "review_reask_call_attempts",
    ])
    assert second["rubric"] == "tier_completeness"
    assert second["passed"] is True
    assert second["review_attempt"] == 0
    assert second["review_reask_reason"] == "coverage_claim_on_whole_artifact"
    assert second["review_reask_call_attempts"] == 1
    measures = second["review_reask_measures"]
    reviewed_text = backend.review_prompts[0][1]
    assert measures["artifact_chars_total"] == measures["artifact_chars_sent"]
    assert measures["source_payload_count"] == 1
    assert measures["omission_count"] == 1
    # The statement is in the re-ask's prompt only.
    assert _REASK_HEADING not in reviewed_text
    assert _REASK_HEADING in backend.review_prompts[1][1]
    assert (
        f"holds {measures['artifact_chars_total']} characters"
        in backend.review_prompts[1][1]
    )
    # Its own verdict record.
    corpus = Corpus(tmp_path / "corpus" / "spec1")
    verdicts = [
        corpus.get_record(ref, as_type=Verdict)
        for ref in corpus.latest_spec().verdict_refs
    ]
    assert [v.decision for v in verdicts] == ["inconclusive", "pass"]
    # The event before dispatch and the row event.
    events = _events(tmp_path)
    reask = [e for e in events if e.get("review_reask")]
    assert reask == [{
        "phase": 4,
        "rubric": "tier_completeness",
        "review_reask": "coverage_claim_on_whole_artifact",
        "review_attempt": 0,
        "review_reask_measures": measures,
    }]
    rows = [e for e in events if e.get("review_reask_reason")]
    assert len(rows) == 1 and rows[0]["passed"] is True
    assert events.index(reask[0]) < events.index(rows[0])
    assert any("re-asking once" in r.getMessage() for r in caplog.records)


def test_coverage_reask_revise_enters_the_feedback_retry(
    tmp_path, monkeypatch,
):
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=1,
        backend_type=_scripted(
            tier_completeness=("shape", "revise", "pass"),
        ),
    )

    assert rc == 0, summary.get("status")
    assert backend.review_calls == 3
    assert backend.implement_calls == 2
    # The retry receives the re-ask's finding as feedback.
    assert "missing_wiring" not in backend.implement_prompts[0]
    assert "missing_wiring" in backend.implement_prompts[1]
    assert [
        (row["review_attempt"], row["passed"], "review_reask_reason" in row)
        for row in summary["phase_4_reviews"]
    ] == [(0, False, False), (0, False, True), (1, True, False)]


def test_second_inconclusive_ends_review_failed_as_today(
    tmp_path, monkeypatch,
):
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=2,
        backend_type=_scripted(tier_completeness=("shape", "shape")),
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert "phase_4_review_inconclusive" not in summary
    assert _tier_outcome(tmp_path)["terminal_class"] == "permanent_failure"
    assert backend.review_calls == 2
    assert backend.implement_calls == 1
    assert [
        row["infrastructure_failure"] for row in summary["phase_4_reviews"]
    ] == [False, False]
    assert len(_reask_rows(summary)) == 1


@pytest.mark.parametrize(
    ("step", "domain"),
    [("lost", "infrastructure"), ("budget", "budget")],
)
def test_lost_coverage_reask_ends_on_the_infrastructure_branch(
    tmp_path, monkeypatch, step, domain,
):
    """A lost re-ask, or one its own budget stops after admission, is unjudged.

    The ``budget`` case is the stated residual: no reviewer ruled, so the
    tier ends ``review_inconclusive`` where the first verdict alone would
    have ended ``review_failed``.
    """

    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=2,
        backend_type=_scripted(tier_completeness=("shape", step)),
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert summary["phase_4_review_inconclusive"] == {
        "rubric": "tier_completeness",
        "domain": domain,
    }
    assert backend.review_calls == 2
    assert backend.implement_calls == 1
    assert summary["phase_4_reviews"][1]["infrastructure_failure"] is True
    assert summary["phase_4_reviews"][1]["review_reask_reason"] == (
        "coverage_claim_on_whole_artifact"
    )


def test_coverage_reask_protocol_exhaustion_is_one_logical_call(
    tmp_path, monkeypatch,
):
    """The re-ask has the form repairs of any review call, and no more."""

    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=2,
        backend_type=_scripted(tier_completeness=("shape", "malformed")),
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert summary["phase_4_review_inconclusive"]["domain"] == "protocol"
    bound = 1 + _DEFAULT_TIER_RESPONSE_RETRY_BUDGET
    assert backend.review_calls == 1 + bound
    (row,) = _reask_rows(summary)
    assert row["review_reask_call_attempts"] == bound
    assert backend.implement_calls == 1


def _reask_ledger(review_calls: int) -> DevelopmentBudgetLedger:
    return DevelopmentBudgetLedger(DevelopmentBudgetPolicy(
        task_budget_usd=1.0,
        planning_review_cap_usd=0.4,
        implementation_verifier_reserve_usd=0.5,
        contingency_usd=0.1,
        roles=(
            RoleAllocation(
                role="implementer",
                group="implementation_verifier",
                max_calls=3,
                max_output_tokens=100,
                max_wall_seconds=60.0,
                max_cost_usd=0.2,
            ),
            RoleAllocation(
                role="tier_completeness",
                group="implementation_verifier",
                max_calls=review_calls,
                max_output_tokens=100,
                max_wall_seconds=60.0,
                max_cost_usd=0.2,
            ),
        ),
    ))


def test_coverage_reask_repair_counts_its_attempts(tmp_path, monkeypatch):
    ledger = _reask_ledger(5)
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=1,
        development_budget_ledger=ledger,
        backend_type=_scripted(
            tier_completeness=("shape", "malformed", "pass"),
        ),
    )

    assert rc == 0, summary.get("status")
    (row,) = _reask_rows(summary)
    assert row["review_reask_call_attempts"] == 2
    assert backend.review_calls == 3
    calls = ledger.to_summary()["autonomous_development_metrics"][
        "calls_by_role"
    ]
    assert calls["tier_completeness"] == 3
    corpus = Corpus(tmp_path / "corpus" / "spec1")
    first = corpus.get_record(
        corpus.latest_spec().verdict_refs[0], as_type=Verdict,
    )
    telemetry = json.loads(corpus.get_artifact(
        first.artifacts["review_call_telemetry"],
    ))
    assert len(telemetry["attempts"]) == 1


def test_coverage_reask_never_fires_on_an_inconclusive_with_a_finding(
    tmp_path, monkeypatch,
):
    decisions = _spy_reask_predicate(monkeypatch)
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=2,
        backend_type=_scripted(
            tier_completeness=("finding_inconclusive", "pass"),
        ),
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert backend.review_calls == 1
    assert len(summary["phase_4_reviews"]) == 1
    assert _reask_rows(summary) == []
    assert decisions == [("tier_completeness", None)]


def test_coverage_reask_is_spent_once_per_rubric_per_tier_run(
    tmp_path, monkeypatch,
):
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=2,
        backend_type=_scripted(
            tier_completeness=("shape", "revise", "shape", "pass"),
        ),
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert backend.review_calls == 3
    assert backend.implement_calls == 2
    assert len(summary["phase_4_reviews"]) == 3
    assert len(_reask_rows(summary)) == 1
    assert [e for e in _events(tmp_path) if e.get("review_reask")][0][
        "review_attempt"
    ] == 0


_TWO_GATES = ReviewPolicy(
    rubrics=("diff_scope", "tier_completeness"),
    retry_budget=0,
)


def test_both_gating_rubrics_reask_at_most_once_each(tmp_path, monkeypatch):
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=0,
        review_policy=_TWO_GATES,
        backend_type=_scripted(
            diff_scope=("shape", "pass"),
            tier_completeness=("shape", "pass"),
        ),
    )

    assert rc == 0, summary.get("status")
    assert [
        (row["rubric"], "review_reask_reason" in row)
        for row in summary["phase_4_reviews"]
    ] == [
        ("diff_scope", False),
        ("diff_scope", True),
        ("tier_completeness", False),
        ("tier_completeness", True),
    ]
    scope_row = summary["phase_4_reviews"][1]
    assert scope_row["review_reask_measures"]["source_payload_count"] == 5
    assert backend.review_calls == 4


def test_lost_completeness_reask_after_a_passed_scope_reask_is_unjudged(
    tmp_path, monkeypatch,
):
    """The union is booked as ruled against only once a re-ask resolves."""

    rc, summary, _backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=0,
        review_policy=_TWO_GATES,
        backend_type=_scripted(
            diff_scope=("shape", "pass"),
            tier_completeness=("shape", "lost"),
        ),
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert summary["phase_4_review_inconclusive"] == {
        "rubric": "tier_completeness",
        "domain": "infrastructure",
    }


def test_lost_scope_reask_skips_completeness_in_that_pass(
    tmp_path, monkeypatch,
):
    """Stated residual: the infrastructure branch ends the pass at once.

    Without the re-ask the scope review's semantic inconclusive would not
    stop the pass, and the completeness review would run.
    """

    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=0,
        review_policy=_TWO_GATES,
        backend_type=_scripted(
            diff_scope=("shape", "lost"),
            tier_completeness=("pass",),
        ),
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert summary["phase_4_review_inconclusive"] == {
        "rubric": "diff_scope",
        "domain": "infrastructure",
    }
    assert [row["rubric"] for row in summary["phase_4_reviews"]] == [
        "diff_scope", "diff_scope",
    ]
    assert backend.review_calls == 2


def test_coverage_reask_never_fires_on_a_chunked_review_end_to_end(
    tmp_path, monkeypatch,
):
    from crucible.workflows import tier as tier_mod

    strict_review = tier_mod.review

    def chunk_ledger_review(*args, **kwargs):
        verdict = strict_review(*args, **kwargs)
        ledger = kwargs["corpus"].put_artifact(
            b"{}", kind="review_source_manifest",
        )
        return replace(
            verdict,
            artifacts={**verdict.artifacts, "review_source_manifest": ledger},
        )

    monkeypatch.setattr(tier_mod, "review", chunk_ledger_review)
    decisions = _spy_reask_predicate(monkeypatch)
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=1,
        backend_type=_scripted(tier_completeness=("shape", "pass")),
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert backend.review_calls == 1
    assert _reask_rows(summary) == []
    assert decisions == [("tier_completeness", None)]


def test_coverage_reask_keeps_the_predecessor_relative_view(
    tmp_path, monkeypatch,
):
    from tests.test_workflows_tier_review_diff import _inject_predecessor_state

    from crucible.workflows import tier as tier_mod

    _inject_predecessor_state(
        monkeypatch, {"file_0.py": "# accepted predecessor\n"},
    )
    strict_review = tier_mod.review
    seen: list[bytes] = []

    def recording(*args, **kwargs):
        seen.append(bytes(args[0]))
        return strict_review(*args, **kwargs)

    monkeypatch.setattr(tier_mod, "review", recording)
    rc, summary, _backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=1,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
            predecessor_relative_review=True,
        ),
        backend_type=_scripted(tier_completeness=("shape", "pass")),
    )

    assert rc == 0, summary.get("status")
    first, second = summary["phase_4_reviews"]
    assert first["review_diff_sha256"] == second["review_diff_sha256"]
    (record,) = summary["phase_4_review_inputs"]
    assert record["review_diff_sha256"] == first["review_diff_sha256"]
    assert len(seen) == 2 and seen[0] == seen[1]
    assert "## THIS TIER'S CHANGE" in seen[0].decode("utf-8")


@pytest.mark.timeout(300)
def test_unchanged_paths_carry_no_reask_key(tmp_path, monkeypatch):
    # (backend, retry budget, review calls, semantic non-passes consulted)
    cases = [
        (_FailThenPassBackend, 1, 2, 1),
        (_AlwaysReviseBackend, 0, 1, 1),
        (_LostReviewerBackend, 2, 1, 0),
        (_BudgetStoppedReviewerBackend, 2, 1, 0),
    ]
    decisions = _spy_reask_predicate(monkeypatch)
    for index, (backend_type, budget, review_calls, consulted) in enumerate(
        cases
    ):
        decisions.clear()
        root = tmp_path / f"case{index}"
        root.mkdir()
        _rc, summary, backend = _run(
            root,
            monkeypatch,
            retry_budget=budget,
            backend_type=backend_type,
        )
        assert backend.review_calls == review_calls
        assert decisions == [("tier_completeness", None)] * consulted
        assert _reask_rows(summary) == []
        for row in summary["phase_4_reviews"]:
            assert sorted(row) == sorted(_FIRST_ROW_KEYS)


# --- differential: runs that never take the new path are unchanged -------


def _normalized(value, root: Path):
    import re

    text = json.dumps(value, sort_keys=True, default=str)
    text = text.replace(str(root), "<root>")
    text = re.sub(r"[0-9a-f]{32,}", "<hex>", text)
    text = re.sub(
        r"\d{4}-\d{2}-\d{2}T[0-9:.]+(Z|[+-]\d{2}:\d{2})?", "<t>", text,
    )
    return json.loads(text)


_VOLATILE_KEYS = frozenset({
    "duration_s",
    "elapsed_s",
    "wall_seconds",
    "started_at",
    "finished_at",
    "timestamp",
    "ts",
})


def _drop_volatile(value):
    if isinstance(value, dict):
        return {
            key: _drop_volatile(item)
            for key, item in value.items()
            if key not in _VOLATILE_KEYS
        }
    if isinstance(value, list):
        return [_drop_volatile(item) for item in value]
    return value


def _snapshot(root: Path, run, calls: list) -> dict:
    calls.clear()
    rc, summary, backend = run(root)
    corpus = Corpus(root / "corpus" / "spec1")
    verdicts = [
        corpus.get_record(ref, as_type=Verdict)
        for ref in corpus.latest_spec().verdict_refs
    ]
    snapshot = {
        "rc": rc,
        "status": summary["status"],
        "reviews": summary["phase_4_reviews"],
        "inconclusive": summary.get("phase_4_review_inconclusive"),
        "costs": summary["costs"],
        "events": _events(root),
        "verdicts": [
            (v.rubric, v.decision, len(v.findings), v.coverage.complete)
            for v in verdicts
        ],
        "calls": list(calls),
        "review_calls": backend.review_calls,
        "implement_calls": backend.implement_calls,
    }
    return _normalized(_drop_volatile(snapshot), root)


def _record_review_calls(monkeypatch) -> list:
    from crucible.workflows import tier as tier_mod

    strict_review = tier_mod.review
    calls: list = []

    def recording(*args, **kwargs):
        calls.append((
            args[1].name,
            args[1].user_template,
            bytes(args[0]).decode("utf-8", errors="replace"),
            kwargs.get("context"),
            kwargs.get("response_retry_budget"),
        ))
        return strict_review(*args, **kwargs)

    monkeypatch.setattr(tier_mod, "review", recording)
    return calls


def _assert_same_without_the_predicate(tmp_path, monkeypatch, run) -> dict:
    from crucible.workflows import tier as tier_mod

    calls = _record_review_calls(monkeypatch)
    built_root = tmp_path / "built"
    built_root.mkdir()
    built = _snapshot(built_root, run, calls)
    forced_root = tmp_path / "forced"
    forced_root.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(
            tier_mod, "_coverage_reask_measures", lambda *a, **k: None,
        )
        forced = _snapshot(forced_root, run, calls)
    assert built == forced
    return built


@pytest.mark.parametrize(
    "steps",
    [
        ("pass",),
        ("finding_inconclusive",),
        ("elided_shape",),
    ],
)
def test_differential_off_path_runs_write_the_same_records(
    tmp_path, monkeypatch, steps,
):
    def run(root):
        return _run(
            root,
            monkeypatch,
            retry_budget=1,
            backend_type=_scripted(tier_completeness=steps),
        )

    built = _assert_same_without_the_predicate(tmp_path, monkeypatch, run)
    assert not any(
        "review_reask" in json.dumps(event) for event in built["events"]
    )


def test_differential_telemetry_read_alone_changes_nothing(
    tmp_path, monkeypatch,
):
    """The shape on every measure but the payload count reaches the read."""

    from crucible.workflows import tier as tier_mod

    outcomes: list = []
    predicate = tier_mod._coverage_reask_measures

    class _CountingCorpus:
        def __init__(self, corpus):
            self._corpus = corpus

        def get_artifact(self, ref):
            outcomes.append("read")
            return self._corpus.get_artifact(ref)

    def off_by_one(*args, **kwargs):
        kwargs["context"] = {"extra": "source"}
        kwargs["corpus"] = _CountingCorpus(kwargs["corpus"])
        result = predicate(*args, **kwargs)
        outcomes.append(result)
        return result

    monkeypatch.setattr(tier_mod, "_coverage_reask_measures", off_by_one)

    def run(root):
        return _run(
            root,
            monkeypatch,
            retry_budget=1,
            backend_type=_scripted(tier_completeness=("shape", "pass")),
        )

    built = _assert_same_without_the_predicate(tmp_path, monkeypatch, run)
    assert outcomes == ["read", None]
    assert built["status"] == "review_failed"


def test_differential_snapshot_sees_a_taken_reask(tmp_path, monkeypatch):
    """The comparison above is not blind: a taken re-ask changes it."""

    from crucible.workflows import tier as tier_mod

    def run(root):
        return _run(
            root,
            monkeypatch,
            retry_budget=1,
            backend_type=_scripted(tier_completeness=("shape", "pass")),
        )

    calls = _record_review_calls(monkeypatch)
    built_root = tmp_path / "built"
    built_root.mkdir()
    built = _snapshot(built_root, run, calls)
    forced_root = tmp_path / "forced"
    forced_root.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(
            tier_mod, "_coverage_reask_measures", lambda *a, **k: None,
        )
        forced = _snapshot(forced_root, run, calls)
    assert built != forced
    assert (built["status"], forced["status"]) == ("complete", "review_failed")
    assert (len(built["calls"]), len(forced["calls"])) == (2, 1)


@pytest.mark.parametrize("limit", ["remaining_budget", "role_calls"])
def test_differential_no_admission_ends_as_today(
    tmp_path, monkeypatch, limit,
):
    """Too little left for a call like the first: no re-ask, today's end."""

    def run(root):
        return _run(
            root,
            monkeypatch,
            retry_budget=0,
            # One implement and one review at 0.01 each leave less than the
            # first review's cost.
            budget_usd=0.025 if limit == "remaining_budget" else None,
            development_budget_ledger=(
                _reask_ledger(1) if limit == "role_calls" else None
            ),
            backend_type=_scripted(tier_completeness=("shape", "pass")),
        )

    decisions = _spy_reask_predicate(monkeypatch)
    built = _assert_same_without_the_predicate(tmp_path, monkeypatch, run)
    # The predicate saw the shape and returned measures: only the admission
    # check stopped the re-ask.
    assert [rubric for rubric, _ in decisions] == ["tier_completeness"]
    measures = decisions[0][1]
    assert isinstance(measures, dict)
    assert measures["finding_count"] == 0
    assert measures["artifact_chars_total"] == measures["artifact_chars_sent"]
    assert built["review_calls"] == 1
    assert built["status"] == "review_failed"


class _FallbackShapeBackend:
    """Shape on the post-breach candidate, pass on the restored one.

    ``reask`` scripts the re-ask on the post-breach candidate.
    """

    name = "stub-fallback-shape"
    model = "stub-model"
    reask = "shape"

    def __init__(self, repo: Path):
        self.repo = repo
        self.review_calls = 0
        self.implement_calls = 0
        self._post_breach_reviews = 0

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        pass

    def close(self) -> None:
        pass

    def invoke(self, invocation) -> InvocationResult:
        if "assay.review.v2" in (getattr(invocation, "system", "") or ""):
            self.review_calls += 1
            if "defender final" in (getattr(invocation, "user", "") or ""):
                self._post_breach_reviews += 1
                step = (
                    "shape" if self._post_breach_reviews == 1 else self.reask
                )
                return _review_reply(step, "tier_completeness")
            return _review_reply("pass", "tier_completeness")
        self.implement_calls += 1
        (self.repo / "a.py").write_text(
            "value = 'review amendment'\n", encoding="utf-8",
        )
        return InvocationResult(
            final_message="done",
            transcript=(),
            usage=Usage(input_tokens=1, output_tokens=1, cost_usd=0.0),
            stop_reason="end_turn",
            completeness=_COMPLETE_EXECUTION,
            execution_trace=_COMPLETE_TRACE,
        )


def _run_fallback(root: Path, monkeypatch, backend_type):
    from tests.test_workflows_tier_final_binding import (
        _install_accepted_breach,
        _install_successful_final_gate,
        _run_tier,
        _setup,
    )

    repo, corpus, tier, _slice = _setup(root)
    backend = backend_type(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_accepted_breach(monkeypatch, repo, corpus)
    _install_successful_final_gate(monkeypatch)
    rc = _run_tier(
        repo,
        corpus,
        tier,
        skip_build=True,
        skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",),
            retry_budget=1,
        ),
    )
    # Each root holds exactly one tier run, so no name order is relied on.
    runs = list(corpus.spec_dir.joinpath("runs").glob("*tier*"))
    assert len(runs) == 1, runs
    summary = json.loads((runs[0] / "summary.json").read_text())
    return rc, summary, backend


@pytest.mark.timeout(300)
def test_second_inconclusive_keeps_the_pre_breach_fallback(
    tmp_path, monkeypatch,
):
    from crucible.workflows import tier as tier_mod

    built_root = tmp_path / "built"
    built_root.mkdir()
    rc, summary, backend = _run_fallback(
        built_root, monkeypatch, _FallbackShapeBackend,
    )
    assert rc == 0, summary.get("status")
    assert len(_reask_rows(summary)) == 1
    assert summary["phase_4_pre_breach_fallback"]["status"] == "landed"
    assert backend.review_calls == 3

    forced_root = tmp_path / "forced"
    forced_root.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(
            tier_mod, "_coverage_reask_measures", lambda *a, **k: None,
        )
        forced_rc, forced, forced_backend = _run_fallback(
            forced_root, monkeypatch, _FallbackShapeBackend,
        )
    assert forced_rc == rc
    assert forced["status"] == summary["status"]
    assert _normalized(
        _drop_volatile(forced["phase_4_pre_breach_fallback"]), forced_root,
    ) == _normalized(
        _drop_volatile(summary["phase_4_pre_breach_fallback"]), built_root,
    )
    assert forced_backend.review_calls == 2


@pytest.mark.timeout(300)
def test_lost_reask_forgoes_the_pre_breach_fallback(tmp_path, monkeypatch):
    """Stated residual: a lost re-ask is unjudged, so no fallback runs.

    Today's semantic end of the same first verdict keeps the fallback.
    """

    from crucible.workflows import tier as tier_mod

    lost = type("_Lost", (_FallbackShapeBackend,), {"reask": "lost"})
    built_root = tmp_path / "built"
    built_root.mkdir()
    rc, summary, backend = _run_fallback(built_root, monkeypatch, lost)
    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert summary["phase_4_review_inconclusive"] == {
        "rubric": "tier_completeness",
        "domain": "infrastructure",
    }
    assert "phase_4_pre_breach_fallback" not in summary
    assert backend.review_calls == 2

    forced_root = tmp_path / "forced"
    forced_root.mkdir()
    with monkeypatch.context() as patch:
        patch.setattr(
            tier_mod, "_coverage_reask_measures", lambda *a, **k: None,
        )
        forced_rc, forced, _ = _run_fallback(forced_root, monkeypatch, lost)
    assert forced_rc == 0
    assert forced["phase_4_pre_breach_fallback"]["status"] == "landed"


class _PromptRecordingFailThenPassBackend(_FailThenPassBackend):
    """Record the user prompt of every implementer call."""

    def __init__(self, repo: Path):
        super().__init__(repo)
        self.implement_prompts: list[str] = []

    def invoke(self, invocation) -> InvocationResult:
        if not self._is_review(invocation):
            self.implement_prompts.append(invocation.user)
        return super().invoke(invocation)


def test_review_feedback_retry_keeps_the_existing_test_identity_rule(
    tmp_path,
    monkeypatch,
):
    from crucible.workflows.tier import _EXISTING_TEST_IDENTITY_BLOCK

    rc, _summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=1,
        backend_type=_PromptRecordingFailThenPassBackend,
    )

    assert rc == 0
    first, retry = backend.implement_prompts
    rule = _EXISTING_TEST_IDENTITY_BLOCK.strip()
    assert "REVIEW-FEEDBACK RETRY (attempt 1)" in retry
    for prompt in (first, retry):
        assert prompt.count(rule) == 1
