# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The typed reason of a terminal BLOCKED Defender: recorded, never steering.

A Defender that ends with the terminal ``BLOCKED`` report over an empty diff,
after at least one admitted attack failed before the fix, is asked once, in a
separate typed text call on its own route, whether it could not fix each
failed attack or disputes it. The answer is recorded on the round and on the
persisted Defender record; the round halts exactly as it does without it.
Every other shape makes no call.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from assay import (
    ContentHash,
    Evidence,
    ExecutionCompleteness,
    Finding,
    Implementation,
    Invocation,
    InvocationResult,
    Message,
    ReviewCoverage,
    Verdict,
)

from ._review_v2_adapter import _artifact_text
from .test_workflows_breach import (
    ScriptedBackend,
    _authority_cli,
    _authority_response,
    _blocked_implementation_result,
    _breach_run_files,
    _breaker_with_attacks,
    _budget_exhausted_implementation_result,
    _contract_aware_build_verify_stub,
    _entailment_response,
    _implementation_response,
    _judge_proceed,
    _patch_backend,
    _patch_named_attack_runs,
    _runner_result,
    _setup_authority_corpus,
    _setup_corpus,
    _transport_failure_result,
)

# A transport failure whose (zero) usage is completely accounted.
_ACCOUNTED_TRANSPORT_FAILURE = "__accounted_transport_failure__"
# A reason call that ends on its exact, completely accounted role budget.
_BUDGET_EXHAUSTED_REASON = "__budget_exhausted_reason__"

_DISPUTE_REPORT = (
    'BLOCKED: the "strict" ordering\nis not required by the clause — '
    "naïve callers keep the documented default."
)
_DISPUTE_SEGMENT = (
    '"strict" ordering\nis not required by the clause — naïve'
)
_CANNOT_FIX_REPORT = (
    "BLOCKED: the module that owns this path is outside my scope."
)


def _serialized_excerpt(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)[1:-1]


def _reason_finding(
    attack_id: str,
    kind: str,
    *,
    excerpt: str | None,
    location: str = "defender_terminal_report",
    disposition: str | None = None,
    criterion_id: str = "defender_block_reason",
) -> dict:
    return {
        "id": attack_id,
        "criterion_id": criterion_id,
        "severity": "Low",
        "confidence": 0.9,
        "disposition": disposition or {
            "disputes_attack": "dismissed",
        }.get(kind, "addressed"),
        "category": kind,
        "targets": [],
        "evidence": [] if excerpt is None else [{
            "source_id": "artifact",
            "kind": "source_excerpt",
            "location": location,
            "excerpt": excerpt,
        }],
        "proposal": None,
        "attack_spec": None,
    }


def _reason_response(
    findings: list[dict],
    *,
    decision: str = "pass",
    complete: bool = True,
) -> str:
    return json.dumps({
        "schema_version": "assay.review.v2",
        "decision": decision,
        "reasoning": "Classified the terminal report.",
        "coverage": {
            "complete": complete,
            "sources_reviewed": ["artifact"],
            "omissions": [] if complete else ["artifact"],
        },
        "findings": findings,
    })


def _dispute(attack_id: str = "race_a") -> dict:
    return _reason_finding(
        attack_id,
        "disputes_attack",
        excerpt=_serialized_excerpt(_DISPUTE_SEGMENT),
    )


@dataclasses.dataclass
class _BlockedRun:
    rc: int
    scripted: ScriptedBackend
    summary: dict
    outcome: dict
    events: list
    corpus: object
    resolved: list


def _run_blocked_defender(
    tmp_path: Path,
    monkeypatch,
    reason_responses: list[str | None],
    *,
    attacks: tuple[str, ...] = ("race_a",),
    report: str = _DISPUTE_REPORT,
    accounting_debt_on_calls: frozenset[int] = frozenset(),
    text_route_error: bool = False,
    defender_writes: bool = False,
) -> _BlockedRun:
    """Run one round whose Defender ends BLOCKED after failed pre-fix rows."""

    from crucible.workflows import breach as breach_mod
    from crucible.workflows._build_verify import BuildVerifyOutcome

    corpus, diff = _setup_corpus(tmp_path)
    source = tmp_path / "file"
    source_before = source.read_bytes()
    scripted = ScriptedBackend(
        [
            _breaker_with_attacks(*attacks),
            _implementation_response(),
            _implementation_response(),
            *reason_responses,
        ],
        accounting_debt_on_calls=accounting_debt_on_calls,
    )
    original_invoke = scripted.invoke

    def blocked_defender(invocation: Invocation) -> InvocationResult:
        # The reason packet quotes the Defender's directive, header included.
        if (
            "defender_terminal_report" in invocation.user
            and scripted._responses
            and scripted._responses[0] == _ACCOUNTED_TRANSPORT_FAILURE
        ):
            scripted.calls.append(invocation)
            scripted._responses.pop(0)
            return dataclasses.replace(
                _transport_failure_result(invocation),
                completeness=ExecutionCompleteness(
                    token_usage_complete=True,
                    cost_complete=True,
                    terminal_complete=True,
                    trace_complete=True,
                ),
                execution_trace=_blocked_implementation_result(
                    invocation
                ).execution_trace,
            )
        if (
            "defender_terminal_report" in invocation.user
            and scripted._responses
            and scripted._responses[0] == _BUDGET_EXHAUSTED_REASON
        ):
            scripted.calls.append(invocation)
            scripted._responses.pop(0)
            return _budget_exhausted_implementation_result(invocation)
        if (
            "# BREACH DEFENDER — production fix" not in invocation.user
            or "defender_terminal_report" in invocation.user
        ):
            return original_invoke(invocation)
        scripted.calls.append(invocation)
        scripted._responses.pop(0)
        if defender_writes:
            source.write_text("blocked-partial\n", encoding="utf-8")
        return dataclasses.replace(
            _blocked_implementation_result(invocation),
            final_message=report,
            transcript=(
                Message(role="user", content=invocation.user),
                Message(role="assistant", content=report),
            ),
        )

    scripted.invoke = blocked_defender
    resolved: list[tuple[str, object]] = []

    def resolver(role, *args, **kwargs):
        resolved.append((role, kwargs.get("capability")))
        if (
            text_route_error
            and role == "breach_defender"
            and kwargs.get("capability") == "text"
        ):
            raise RuntimeError("no text route is configured")
        return scripted

    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        resolver,
    )
    failed = BuildVerifyOutcome(
        "verify_failed",
        build=None,
        verify=_runner_result(
            *(f"tests/test_breach.py::test_{aid} FAILED" for aid in attacks),
            returncode=1,
        ),
    )
    gate_calls = 0

    def pre_fix_only(*args, **kwargs):
        nonlocal gate_calls
        gate_calls += 1
        if gate_calls > 1:
            raise AssertionError("BLOCKED Defender reached a later gate")
        return failed

    monkeypatch.setattr(
        breach_mod._build_verify,
        "build_and_verify",
        _contract_aware_build_verify_stub(pre_fix_only),
    )
    monkeypatch.chdir(tmp_path)

    rc = breach_mod.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
    ])
    summary, outcome, events = _breach_run_files(corpus)
    assert gate_calls == 1
    assert source.read_bytes() == source_before
    assert all(
        "technical judge evaluating" not in call.system
        for call in scripted.calls
    )
    return _BlockedRun(rc, scripted, summary, outcome, events, corpus, resolved)


def _reason_calls(scripted: ScriptedBackend) -> list[Invocation]:
    return [
        call for call in scripted.calls
        if "defender_terminal_report" in call.user
    ]


def _assert_halts_as_today(run: _BlockedRun, *, status: str = "incomplete") -> dict:
    assert run.rc == 3
    assert run.summary["status"] == status
    assert run.outcome["detail_status"] == status
    assert len(run.summary["rounds"]) == 1
    round_summary = run.summary["rounds"][0]
    assert round_summary["defender_classification"] == (
        "hard_fail_implementer_blocked"
    )
    assert round_summary["defender_terminal_disposition"] == "blocked"
    assert round_summary["defender_recovery_attempts"] == 0
    assert round_summary["sdk_transport_failure"] is False
    assert run.summary["transport_failure_rounds"] == 0
    return round_summary


def test_blocked_defender_dispute_is_recorded_typed_and_still_halts(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from crucible.workflows import breach as breach_mod

    run = _run_blocked_defender(
        tmp_path,
        monkeypatch,
        [_reason_response([_dispute()])],
    )

    round_summary = _assert_halts_as_today(run)
    assert round_summary["skip_reason"] == "defender_implementer_terminal"
    assert len(run.scripted.calls) == 4
    reason_calls = _reason_calls(run.scripted)
    assert reason_calls == [run.scripted.calls[3]]
    assert ("breach_defender", "text") in run.resolved
    packet = json.loads(_artifact_text(reason_calls[0].user))
    assert set(packet) == {
        "schema_version", "round", "trust_boundary", "attacks",
        "defender_directive", "defender_terminal_report",
    }
    assert packet["attacks"] == [{"attack_id": "race_a"}]
    assert packet["defender_terminal_report"] == {"text": _DISPUTE_REPORT}
    assert packet["defender_directive"]["text"] in run.scripted.calls[2].user
    record = round_summary["defender_block_reason"]
    assert record["schema_version"] == (
        "crucible.breach.defender-block-reason.v1"
    )
    assert record["call_status"] == "completed"
    assert record["errors"] == []
    assert record["attack_reasons"] == [{
        "attack_id": "race_a",
        "reason_kind": "disputes_attack",
        "reason_source": "typed",
    }]
    assert record["cost_usd"] == pytest.approx(0.01)
    assert record["verdict_ref"] and record["input_ref"]
    # The reason verdict stays attached, and costed, on the final Spec.
    assert record["verdict_ref"] in {
        str(ref) for ref in run.corpus.latest_spec().verdict_refs
    }
    retained = run.corpus.get_record(
        run.corpus.latest_spec().implementation_refs[-1],
        as_type=Implementation,
    )
    assert "implementer_terminal_disposition" in retained.artifacts
    persisted = json.loads(run.corpus.get_artifact(
        retained.artifacts[breach_mod._BREACH_DEFENDER_BLOCK_REASON_ARTIFACT]
    ))
    assert persisted == record
    statuses = [event.get("status") for event in run.events]
    assert statuses.index("defender_block_reason") < statuses.index(
        "defender_implementer_terminal"
    )
    # The Test Author shares the Defender's route: two calls before, plus one.
    assert run.summary["costs"]["by_role"]["breach_defender"]["calls"] == 3


def test_blocked_defender_cannot_fix_is_recorded_typed(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run = _run_blocked_defender(
        tmp_path,
        monkeypatch,
        [_reason_response([
            _reason_finding(
                "race_a",
                "cannot_fix",
                excerpt="outside my scope",
            ),
        ])],
        report=_CANNOT_FIX_REPORT,
    )

    round_summary = _assert_halts_as_today(run)
    assert round_summary["skip_reason"] == "defender_implementer_terminal"
    record = round_summary["defender_block_reason"]
    assert record["call_status"] == "completed"
    assert record["attack_reasons"] == [{
        "attack_id": "race_a",
        "reason_kind": "cannot_fix",
        "reason_source": "typed",
    }]


def test_blocked_defender_mixed_reasons_are_both_typed(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run = _run_blocked_defender(
        tmp_path,
        monkeypatch,
        [_reason_response([
            _dispute("race_a"),
            _reason_finding("race_b", "cannot_fix", excerpt="BLOCKED: the"),
        ])],
        attacks=("race_a", "race_b"),
    )

    round_summary = _assert_halts_as_today(run)
    assert round_summary["defender_block_reason"]["attack_reasons"] == [
        {
            "attack_id": "race_a",
            "reason_kind": "disputes_attack",
            "reason_source": "typed",
        },
        {
            "attack_id": "race_b",
            "reason_kind": "cannot_fix",
            "reason_source": "typed",
        },
    ]


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(
            _reason_response([dict(_dispute(), criterion_id="correctness")]),
            id="wrong-criterion",
        ),
        pytest.param(
            _reason_response([_reason_finding(
                "race_a", "out_of_scope", excerpt="BLOCKED: the",
            )]),
            id="unknown-category",
        ),
        pytest.param(
            _reason_response([dict(_dispute(), disposition="addressed")]),
            id="wrong-disposition",
        ),
        pytest.param(_reason_response([]), id="missing-id"),
        pytest.param(
            _reason_response([_dispute(), _dispute()]),
            id="duplicate-id",
        ),
        pytest.param(
            _reason_response([_reason_finding(
                "race_a", "disputes_attack", excerpt=None,
            )]),
            id="dispute-without-evidence",
        ),
        pytest.param(
            _reason_response([_reason_finding(
                "race_a", "disputes_attack", excerpt="BREACH DEFENDER",
            )]),
            id="excerpt-not-in-report",
        ),
        pytest.param(
            _reason_response([_reason_finding(
                "race_a", "disputes_attack", excerpt="strict",
            )]),
            id="excerpt-too-short",
        ),
        pytest.param(
            _reason_response([_reason_finding(
                "race_a", "disputes_attack", excerpt=_DISPUTE_SEGMENT,
            )]),
            id="decoded-excerpt-not-serialized",
        ),
        pytest.param(
            _reason_response([_dispute()], decision="inconclusive"),
            id="decision-inconclusive",
        ),
        pytest.param(
            _reason_response([_dispute()], complete=False),
            id="incomplete-coverage",
        ),
    ],
)
def test_blocked_defender_malformed_reason_defaults_to_cannot_fix(
    tmp_path: Path,
    monkeypatch,
    response: str,
) -> None:
    run = _run_blocked_defender(tmp_path, monkeypatch, [response])

    round_summary = _assert_halts_as_today(run)
    assert round_summary["skip_reason"] == "defender_implementer_terminal"
    assert len(_reason_calls(run.scripted)) == 1
    record = round_summary["defender_block_reason"]
    assert record["call_status"] == "invalid_response"
    assert record["errors"]
    assert record["attack_reasons"] == [{
        "attack_id": "race_a",
        "reason_kind": "cannot_fix",
        "reason_source": "defaulted",
    }]


def test_blocked_defender_reason_transport_failure_keeps_incomplete(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run = _run_blocked_defender(
        tmp_path,
        monkeypatch,
        [_ACCOUNTED_TRANSPORT_FAILURE],
    )

    round_summary = _assert_halts_as_today(run)
    assert round_summary["skip_reason"] == "defender_implementer_terminal"
    assert run.outcome["terminal_class"] != "inconclusive"
    record = round_summary["defender_block_reason"]
    assert record["call_status"] == "transport_failure"
    assert record["attack_reasons"] == [{
        "attack_id": "race_a",
        "reason_kind": "cannot_fix",
        "reason_source": "defaulted",
    }]


def test_blocked_defender_reason_transport_failure_with_unknown_usage_is_debt(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run = _run_blocked_defender(tmp_path, monkeypatch, [None])

    round_summary = _assert_halts_as_today(
        run,
        status="incomplete_accounting",
    )
    assert round_summary["skip_reason"] == (
        "defender_block_reason_accounting_debt"
    )
    record = round_summary["defender_block_reason"]
    assert record["call_status"] == "accounting_debt"
    assert record["attack_reasons"][0]["reason_source"] == "defaulted"


def test_blocked_defender_reason_without_text_route_makes_no_call(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run = _run_blocked_defender(
        tmp_path,
        monkeypatch,
        [],
        text_route_error=True,
    )

    round_summary = _assert_halts_as_today(run)
    assert _reason_calls(run.scripted) == []
    record = round_summary["defender_block_reason"]
    assert record["call_status"] == "backend_unavailable"
    assert record["verdict_ref"] is None
    assert record["attack_reasons"][0]["reason_source"] == "defaulted"


def test_blocked_defender_reason_budget_exhausted_defaults_to_cannot_fix(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run = _run_blocked_defender(
        tmp_path,
        monkeypatch,
        [_BUDGET_EXHAUSTED_REASON],
    )

    round_summary = _assert_halts_as_today(run)
    assert round_summary["skip_reason"] == "defender_implementer_terminal"
    assert len(_reason_calls(run.scripted)) == 1
    record = round_summary["defender_block_reason"]
    assert record["call_status"] == "budget_unavailable"
    assert record["verdict_ref"] is not None
    assert record["attack_reasons"] == [{
        "attack_id": "race_a",
        "reason_kind": "cannot_fix",
        "reason_source": "defaulted",
    }]
    # The spent call is still debited to the Defender's role.
    assert run.summary["costs"]["by_role"]["breach_defender"]["calls"] == 3


def test_blocked_defender_reason_with_no_budget_left_makes_no_call(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from crucible.common.cost import CostAccumulator
    from crucible.workflows import breach as breach_mod

    real_report = breach_mod._terminal_assistant_report
    real_remaining = CostAccumulator.remaining
    spent = {"pending": False}

    def report_then_spent(corpus, impl):
        spent["pending"] = True
        return real_report(corpus, impl)

    def remaining(self):
        # Only the reason call's own budget read sees a spent budget.
        if spent["pending"]:
            spent["pending"] = False
            return 0.0
        return real_remaining(self)

    monkeypatch.setattr(
        breach_mod,
        "_terminal_assistant_report",
        report_then_spent,
    )
    monkeypatch.setattr(CostAccumulator, "remaining", remaining)
    run = _run_blocked_defender(tmp_path, monkeypatch, [])

    round_summary = _assert_halts_as_today(run)
    assert _reason_calls(run.scripted) == []
    record = round_summary["defender_block_reason"]
    assert record["call_status"] == "budget_unavailable"
    assert record["verdict_ref"] is None
    assert record["attack_reasons"][0]["reason_source"] == "defaulted"


@pytest.mark.parametrize(
    ("transport_failure", "budget_failure", "call_status"),
    [
        (False, True, "budget_unavailable"),
        (True, False, "transport_failure"),
    ],
)
def test_defender_block_reason_validator_defaults_failed_calls(
    transport_failure: bool,
    budget_failure: bool,
    call_status: str,
) -> None:
    from crucible.workflows import breach as breach_mod

    # A typed dispute that would count on its own is still defaulted.
    verdict = Verdict(
        rubric="breach_defender_block_reason",
        decision="pass",
        findings=(Finding(
            id="race_a",
            severity="Low",
            category="disputes_attack",
            evidence=(Evidence(
                kind="source_excerpt",
                location="defender_terminal_report",
                excerpt=_serialized_excerpt(_DISPUTE_SEGMENT),
                source_id="artifact",
            ),),
            suggested_action=None,
            source="llm",
            criterion_id="defender_block_reason",
            confidence=0.9,
            disposition="dismissed",
        ),),
        artifact_ref=ContentHash("sha256:" + "0" * 64),
        artifact_commit=None,
        reasoning="Classified the terminal report.",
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
    assert breach_mod._validate_defender_block_reason_verdict(
        verdict,
        attack_ids=("race_a",),
        report=_DISPUTE_REPORT,
        transport_failure=False,
        budget_failure=False,
    )[1] == "completed"

    reasons, status, errors = (
        breach_mod._validate_defender_block_reason_verdict(
            verdict,
            attack_ids=("race_a",),
            report=_DISPUTE_REPORT,
            transport_failure=transport_failure,
            budget_failure=budget_failure,
        )
    )

    assert status == call_status
    assert errors == ()
    assert reasons == {"race_a": ("cannot_fix", "defaulted")}


def test_blocked_defender_reason_input_above_chunk_size_makes_no_call(
    tmp_path: Path,
    monkeypatch,
) -> None:
    from crucible.workflows import breach as breach_mod

    real_review = breach_mod.review

    def review_or_refuse(artifact, rubric, **kwargs):
        if rubric.name == "breach_defender_block_reason":
            raise AssertionError("an oversized reason input made a call")
        return real_review(artifact, rubric, **kwargs)

    monkeypatch.setattr(breach_mod, "review", review_or_refuse)
    monkeypatch.setattr(breach_mod, "AUTONOMOUS_REVIEW_CHUNK_CHARS", 512)
    run = _run_blocked_defender(tmp_path, monkeypatch, [])

    round_summary = _assert_halts_as_today(run)
    assert _reason_calls(run.scripted) == []
    record = round_summary["defender_block_reason"]
    assert record["call_status"] == "input_too_large"
    assert record["attack_reasons"] == [{
        "attack_id": "race_a",
        "reason_kind": "cannot_fix",
        "reason_source": "defaulted",
    }]


def test_blocked_defender_reason_accounting_debt_halts_incomplete_accounting(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run = _run_blocked_defender(
        tmp_path,
        monkeypatch,
        [_reason_response([_dispute()])],
        accounting_debt_on_calls=frozenset({4}),
    )

    round_summary = _assert_halts_as_today(
        run,
        status="incomplete_accounting",
    )
    assert round_summary["skip_reason"] == (
        "defender_block_reason_accounting_debt"
    )
    record = round_summary["defender_block_reason"]
    assert record["call_status"] == "accounting_debt"
    assert record["attack_reasons"][0]["reason_source"] == "defaulted"
    assert "incomplete_accounting" in [
        event.get("status") for event in run.events
    ]


def test_blocked_defender_with_a_write_makes_no_reason_call(
    tmp_path: Path,
    monkeypatch,
) -> None:
    run = _run_blocked_defender(
        tmp_path,
        monkeypatch,
        [],
        defender_writes=True,
    )

    assert run.rc == 3
    assert run.summary["status"] == "incomplete"
    assert len(run.scripted.calls) == 3
    assert _reason_calls(run.scripted) == []
    assert "defender_block_reason" not in run.summary["rounds"][0]
    assert all(
        event.get("status") != "defender_block_reason" for event in run.events
    )


def _row(status: str, attack_id: str = "race_a") -> dict:
    return {
        "attack_id": attack_id,
        "test_id": f"tests/test_breach.py::test_{attack_id}",
        "observation": {"status": status},
    }


@pytest.mark.parametrize(
    ("overrides", "rows", "expected"),
    [
        pytest.param({}, [_row("failed")], ("race_a",), id="eligible"),
        pytest.param(
            {"observed_classification": "soft_fail_no_changes"},
            [_row("failed")],
            ("race_a",),
            id="eligible-no-changes",
        ),
        pytest.param(
            {"disposition": "incomplete"}, [_row("failed")], (),
            id="incomplete-disposition",
        ),
        pytest.param(
            {"disposition": "clear"}, [_row("failed")], (),
            id="clear-disposition",
        ),
        pytest.param(
            {"observed_classification": "hard_fail_max_turns"},
            [_row("failed")], (),
            id="turn-limit",
        ),
        pytest.param(
            {"observed_classification": "hard_fail_authority_scope"},
            [_row("failed")], (),
            id="authority-scope-rejection",
        ),
        pytest.param(
            {"observed_classification": "success"}, [_row("failed")], (),
            id="non-empty-diff",
        ),
        pytest.param(
            {"scope_escapes": ("other",)}, [_row("failed")], (),
            id="scope-escape",
        ),
        pytest.param(
            {"transport_failure": True}, [_row("failed")], (),
            id="transport-failure",
        ),
        pytest.param(
            {},
            [
                _row("runner_error"),
                _row("not_observed", "race_b"),
                _row("passed", "race_c"),
            ],
            (),
            id="no-failed-row",
        ),
    ],
)
def test_defender_block_reason_eligibility(overrides, rows, expected) -> None:
    from crucible.workflows import breach as breach_mod

    kwargs = {
        "disposition": "blocked",
        "observed_classification": "hard_fail_empty_diff",
        "scope_escapes": (),
        "transport_failure": False,
        "pre_observations": rows,
        **overrides,
    }

    assert breach_mod._defender_block_reason_attack_ids(**kwargs) == expected


def test_defender_block_reason_eligibility_sorts_and_dedupes_failed_ids():
    from crucible.workflows import breach as breach_mod

    assert breach_mod._defender_block_reason_attack_ids(
        disposition="blocked",
        observed_classification="hard_fail_empty_diff",
        scope_escapes=(),
        transport_failure=False,
        pre_observations=[
            _row("failed", "race_b"),
            _row("passed", "race_c"),
            _row("failed", "race_a"),
            _row("failed", "race_b"),
        ],
    ) == ("race_a", "race_b")


def test_round_summary_has_no_block_reason_key_unless_recorded() -> None:
    from crucible.workflows import breach as breach_mod

    state = breach_mod._RoundState(round_index=0)
    keys = set(breach_mod._round_state_summary(state))
    # The round key set as it was before the reason record existed.
    assert keys == {
        "round", "breaker_findings", "advisory_findings_count",
        "advisory_findings", "admitted_findings", "authority_digest",
        "authority_admissions", "authority_errors", "authority_repairs",
        "defender_classification", "defender_files_modified",
        "defender_diff_ref", "workspace_diff_ref",
        "test_author_classification", "test_author_terminal_disposition",
        "test_author_attempts", "test_author_completion_attempts",
        "test_author_repair_attempts",
        "test_author_missing_node_completion_attempts",
        "defender_recovery_attempts", "defender_terminal_disposition",
        "pre_fix_classification", "post_fix_classification",
        "attack_ledger", "observation_failure", "judge_findings",
        "dismissed_attack_ids", "build_classification", "cost_usd",
        "accounting_debt", "sdk_transport_failure", "skip_reason",
    }
    state.defender_block_reason = {"call_status": "completed"}
    assert breach_mod._round_state_summary(state)[
        "defender_block_reason"
    ] == {"call_status": "completed"}


def test_failed_then_fixed_run_carries_no_block_reason_anywhere(
    tmp_path: Path,
    monkeypatch,
) -> None:
    corpus, diff = _setup_authority_corpus(tmp_path)
    authority_args, _digest = _authority_cli(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _authority_response({"race_a": "compatible"}),
        _entailment_response({"race_a": "entailed"}),
        _implementation_response(),
        _implementation_response(),
        _judge_proceed(),
    ])
    _patch_backend(monkeypatch, scripted)
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    from crucible.workflows.breach import main

    assert main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        *authority_args,
    ]) == 0
    assert len(scripted.calls) == 6
    assert _reason_calls(scripted) == []
    run_dir = sorted((corpus.spec_dir / "runs").glob("*breach*"))[-1]
    scanned = 0
    for path in run_dir.rglob("*.json*"):
        scanned += 1
        assert "defender_block_reason" not in path.read_text(
            encoding="utf-8",
            errors="replace",
        ), path
    assert scanned


@pytest.mark.parametrize(
    ("reason_response", "call_status"),
    [
        pytest.param(
            _reason_response([_dispute()]),
            "completed",
            id="typed-dispute",
        ),
        pytest.param(
            _ACCOUNTED_TRANSPORT_FAILURE,
            "transport_failure",
            id="reason-transport-failure",
        ),
    ],
)
def test_tier_keeps_breach_failed_and_carries_the_block_reason(
    tmp_path: Path,
    monkeypatch,
    reason_response: str,
    call_status: str,
) -> None:
    """The tier reads the halted child as before and keeps its record."""

    from assay.corpus.runs import RunResult
    from assay.corpus.store import Corpus

    from crucible.common.policies import ReviewPolicy
    from crucible.workflows._run import open_run_with_capture

    from .test_workflows_tier_budget_terminal import (
        _lifecycle_kinds,
        _run_tier,
        _tier_documents,
        _tier_run_dir,
    )
    from .test_workflows_tier_budget_terminal import _setup as _tier_setup

    breach_dir = tmp_path / "breach"
    breach_dir.mkdir()
    with pytest.MonkeyPatch.context() as breach_patch:
        child_run = _run_blocked_defender(
            breach_dir,
            breach_patch,
            [reason_response],
        )
    _assert_halts_as_today(child_run)
    child_rounds = child_run.summary["rounds"]
    record = child_rounds[0]["defender_block_reason"]
    assert record["call_status"] == call_status
    child_costs = child_run.summary["costs"]

    tier_dir = tmp_path / "tier"
    tier_dir.mkdir()
    repo, spec_dir, backend = _tier_setup(tier_dir, monkeypatch)
    breach_calls: list[str] = []

    def _halted_breach(
        argv: list[str],
        *,
        fresh_lineage: bool,
        development_budget_ledger,
    ) -> int:
        assert fresh_lineage is False
        assert development_budget_ledger is None
        breach_calls.append(child_run.summary["status"])
        child_corpus = Corpus(Path(argv[argv.index("--spec") + 1]))
        with open_run_with_capture(child_corpus, "breach") as child:
            child.write_summary({
                "status": child_run.summary["status"],
                "spent_usd": child_costs["total_usd"],
                "costs": {
                    "total_usd": child_costs["total_usd"],
                    "total_input_tokens": child_costs["total_input_tokens"],
                    "total_output_tokens": child_costs["total_output_tokens"],
                },
                "rounds": child_rounds,
            })
            child.finalize(RunResult(
                status=child_run.summary["status"],
                cost_usd=child_costs["total_usd"],
            ))
        return child_run.rc

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main",
        _halted_breach,
    )
    monkeypatch.setattr(
        "crucible.workflows.tier.review",
        lambda *args, **kwargs: pytest.fail("a halted breach reached review"),
    )

    assert _run_tier(
        repo,
        spec_dir,
        budget_usd=1.0,
        review_policy=ReviewPolicy(rubrics=("diff_scope",)),
    ) == 1
    assert backend.calls == 1
    assert breach_calls == ["incomplete"]
    summary, result = _tier_documents(spec_dir)
    assert summary["status"] == "breach_failed"
    assert result["status"] == "breach_failed"
    assert summary["phase_4_reviews"] == []
    phase = summary["phase_3_breach"]
    assert phase["status"] == "incomplete"
    assert phase["exit_code"] == 3
    assert phase["terminal_class"] == "permanent_failure"
    assert phase["rounds"][0]["defender_block_reason"] == record
    reconciliation = phase["cost_reconciliation"]
    assert reconciliation["complete"] is True
    assert reconciliation["summary_usd"] == pytest.approx(
        child_costs["total_usd"]
    )
    outcome = json.loads(
        (_tier_run_dir(spec_dir) / "outcome.json").read_text()
    )
    assert outcome["detail_status"] == "breach_failed"
    assert outcome["terminal_class"] == "permanent_failure"
    assert "landed" not in _lifecycle_kinds(spec_dir)
