# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The review-conflict authority's reply is checked inside its review call.

The tier installs its existing authority validation as the review call's
contract hook. A decoded reply the validation refuses is asked again within
the call's response retry allowance (one counter shared with the
strict-validation repairs), which is the smaller of the allowance the tier
receives and two. The validation after the call still decides admission.
Once a reply has been refused during the call, the end is recorded as a
refusal, not as an infrastructure failure, with the facts of the refusal in
the conflict summary. Every test here uses fakes: no network, no model.
"""

from __future__ import annotations

import functools
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

from assay import ContentHash, Verdict
from assay.canonical import hash_record

from crucible.workflows import _development_budget
from crucible.workflows import _review as review_module
from crucible.workflows import tier as tier_mod
from crucible.workflows._development_budget import (
    DevelopmentBudgetLedger,
    DevelopmentBudgetPolicy,
    RoleAllocation,
)
from crucible.workflows._review import (
    _RESPONSE_CONTRACT_VALIDATOR_MAX_ERROR_CHARS,
    _RESPONSE_CONTRACT_VALIDATOR_MAX_ERRORS,
    _RESPONSE_CONTRACT_VALIDATOR_MAX_TOTAL_BYTES,
)
from crucible.workflows.tier import (
    _DEFAULT_TIER_RESPONSE_RETRY_BUDGET,
    _review_conflict_authority_contract_errors,
    _validate_review_conflict_authority_verdict,
)
from tests.test_workflows_tier_review_retry import (
    _ConflictResolutionBackend,
    _conflict_fixture,
    _conflict_verdict,
    _lost_reviewer_result,
    _run_public_export_conflict,
)


_AUTHORITY_SYSTEM = "independent authority adjudicator"
_OMITTED = "review-conflict verdict omitted ids"
# The keys the conflict summary of a landed reconciliation carried before
# this hook was installed.
_BASE_SUMMARY_KEYS = {
    "attempted",
    "authority_digest",
    "candidate_sha256",
    "finding_count",
    "gate_rejection_count",
    "status",
    "infrastructure_failure",
    "records",
    "errors",
    "cost_usd",
    "authority_verdict_ref",
    # Written by the reconciliation after an admitted verdict.
    "actionable_finding_count",
    "reconciliation_diff_bytes",
    "reconciliation_sha256",
}
# The facts the conflict summary records on every end of a call in which a
# reply was refused, and on no other end.
_REFUSAL_KEYS = (
    "authority_contract_errors",
    "authority_refusal_count",
    "authority_last_check_refused",
    "authority_terminal_reason",
    "authority_terminal_finding_ids",
    "authority_outcome_status",
)
_CONTRACT_FAILURE_IDS = ["rubric_contract_failure"]
_TRANSPORT_FAILURE = "review-conflict authority transport failure"
_COVERAGE_ERROR = "review-conflict verdict lacks complete artifact coverage"


class _ScriptedAuthorityBackend(_ConflictResolutionBackend):
    """Answers the authority from a script; every other role as the base.

    Steps: ``admit`` is the reply the validation admits; ``refuse`` is the
    same reply without its second classification, which the response schema
    accepts and the validation refuses; ``malformed`` fails the response
    schema; ``lost`` is a lost call; ``denied`` is the development budget
    ledger's denial before transport; ``costly_refuse`` is a refused reply
    that costs the whole budget the call was given. Once the script is spent,
    ``admit``.
    """

    script: tuple[str, ...] = ()

    def __init__(self, repo, **kwargs):
        super().__init__(repo, **kwargs)
        self.steps = list(self.script)
        self.authority_requests: list[str] = []

    def invoke(self, invocation):
        system = " ".join((getattr(invocation, "system", "") or "").split())
        if _AUTHORITY_SYSTEM not in system:
            return super().invoke(invocation)
        self.authority_requests.append(invocation.user)
        step = self.steps.pop(0) if self.steps else "admit"
        if step == "malformed":
            self.authority_calls += 1
            return self._result({"schema_version": "assay.review.v2"})
        if step == "lost":
            self.authority_calls += 1
            return _lost_reviewer_result()
        if step == "denied":
            # Denied before transport: no call reaches the model.
            return _development_budget._allocation_exhausted_result(
                self, reason="call_count",
            )
        result = super().invoke(invocation)
        if step in ("refuse", "costly_refuse"):
            reply = json.loads(result.final_message)
            reply["findings"] = reply["findings"][:1]
            result = replace(result, final_message=json.dumps(reply))
        if step == "costly_refuse":
            assert invocation.budget_usd is not None
            return replace(
                result,
                usage=replace(
                    result.usage, cost_usd=float(invocation.budget_usd),
                ),
            )
        if step == "refuse":
            return result
        assert step == "admit"
        return result


def _scripted(*steps: str) -> type[_ScriptedAuthorityBackend]:
    return type(
        "_Scripted",
        (_ScriptedAuthorityBackend,),
        {"script": steps},
    )


def _spy_hook(monkeypatch) -> list[tuple[str, ...]]:
    returned: list[tuple[str, ...]] = []
    real = tier_mod._review_conflict_authority_contract_errors

    def spy(**kwargs):
        errors = real(**kwargs)
        returned.append(errors)
        return errors

    monkeypatch.setattr(
        tier_mod, "_review_conflict_authority_contract_errors", spy,
    )
    return returned


def _authority_verdict(corpus, conflict) -> Verdict:
    return corpus.get_record(
        ContentHash(conflict["authority_verdict_ref"]), as_type=Verdict,
    )


def _telemetry(corpus, verdict) -> dict:
    return json.loads(corpus.get_artifact(
        verdict.artifacts["review_call_telemetry"]
    ))


def _assert_landed_like_a_first_try(summary, backend, gate_calls, repo):
    assert summary["status"] == "complete"
    assert gate_calls == 4
    assert backend.implement_calls == 3
    assert backend.diff_scope_calls == 2
    assert backend.completeness_calls == 2
    assert (repo / "file_0.py").read_text() == (
        "# reconciled PublicSymbol stable\n"
    )
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "landed"
    assert conflict["infrastructure_failure"] is False
    assert conflict["errors"] == []
    assert [
        item["classification"] for item in conflict["records"]
    ] == ["actionable", "verification_conflict"]


def _assert_refusal_facts(
    conflict, hook, *, count, last, reason, ids, outcome=None,
):
    """The six facts of a call in which a reply was refused, all together."""

    assert conflict["authority_refusal_count"] == count
    refusals = [errors for errors in hook if errors]
    assert conflict["authority_contract_errors"] == list(refusals[-1])
    assert conflict["authority_last_check_refused"] is last
    assert conflict["authority_terminal_reason"] == reason
    assert conflict["authority_terminal_finding_ids"] == ids
    assert conflict["authority_outcome_status"] == (
        conflict["status"] if outcome is None else outcome
    )


def _assert_no_refusal_facts(conflict):
    assert not [key for key in _REFUSAL_KEYS if key in conflict]


def _authority_ledger(authority_calls: int) -> DevelopmentBudgetLedger:
    """A real ledger that lists every role the conflict run wraps."""

    def role(name: str, calls: int) -> RoleAllocation:
        return RoleAllocation(
            role=name,
            group="implementation_verifier",
            max_calls=calls,
            max_output_tokens=100,
            max_wall_seconds=600.0,
            max_cost_usd=0.1,
        )

    return DevelopmentBudgetLedger(DevelopmentBudgetPolicy(
        task_budget_usd=1.0,
        planning_review_cap_usd=0.4,
        implementation_verifier_reserve_usd=0.5,
        contingency_usd=0.1,
        roles=(
            role("implementer", 5),
            role("diff_scope", 5),
            role("tier_completeness", 5),
            role("review_conflict_authority", authority_calls),
        ),
    ))


def _with_ledger(monkeypatch, ledger: DevelopmentBudgetLedger) -> None:
    monkeypatch.setattr(
        tier_mod,
        "run_tier",
        functools.partial(
            tier_mod.run_tier, development_budget_ledger=ledger,
        ),
    )


# ---------------------------------------------------------------------------
# The four cases the change is built for
# ---------------------------------------------------------------------------


def test_refused_reply_is_asked_again_and_the_second_reply_is_admitted(
    tmp_path, monkeypatch,
):
    hook = _spy_hook(monkeypatch)
    rc, summary, backend, gate_calls, repo, corpus = (
        _run_public_export_conflict(
            tmp_path, monkeypatch, backend_type=_scripted("refuse", "admit"),
        )
    )

    assert rc == 0
    assert backend.authority_calls == 2
    _assert_landed_like_a_first_try(summary, backend, gate_calls, repo)
    assert len(hook) == 2
    assert hook[1] == ()
    assert any(error.startswith(_OMITTED) for error in hook[0])
    # The second request carries the validation's own errors.
    assert _OMITTED not in backend.authority_requests[0]
    assert _OMITTED in backend.authority_requests[1]
    conflict = summary["phase_4_review_conflict_authority"]
    # The admitted end still records the refusal that came before it.
    _assert_refusal_facts(
        conflict,
        hook,
        count=1,
        last=False,
        reason="repaired",
        ids=[],
        outcome="admitted",
    )
    assert backend.authority_calls <= 1 + min(
        _DEFAULT_TIER_RESPONSE_RETRY_BUDGET,
        tier_mod._REVIEW_CONFLICT_AUTHORITY_RESPONSE_RETRY_LIMIT,
    )
    verdict = _authority_verdict(corpus, conflict)
    telemetry = _telemetry(corpus, verdict)
    assert telemetry["terminal_reason"] == "repaired"
    assert len(telemetry["attempts"]) == 2
    assert telemetry["attempts"][0]["repair_cause"].startswith(
        "Rubric-specific response contract failed: " + _OMITTED
    )
    assert telemetry["attempts"][1]["repair_cause"] is None


def test_two_refusals_end_review_failed_as_a_refusal_with_the_hook_errors(
    tmp_path, monkeypatch,
):
    hook = _spy_hook(monkeypatch)
    rc, summary, backend, gate_calls, repo, corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            backend_type=_scripted("refuse", "refuse"),
            response_retry_budget=1,
        )
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert "phase_4_review_inconclusive" not in summary
    assert backend.authority_calls == 2
    assert gate_calls == 2
    assert backend.implement_calls == 2
    assert (repo / "file_0.py").read_text() == (
        "# candidate PublicSymbol reordered\n"
    )
    assert summary["phase_5_final_bindings"] == []
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "inconclusive"
    assert conflict["infrastructure_failure"] is False
    assert conflict["authority_contract_errors"] == list(hook[-1])
    assert any(
        error.startswith(_OMITTED)
        for error in conflict["authority_contract_errors"]
    )
    assert "review-conflict authority transport failure" not in (
        conflict["errors"]
    )
    assert conflict["errors"]
    verdict = _authority_verdict(corpus, conflict)
    assert verdict.decision == "inconclusive"
    assert [finding.category for finding in verdict.findings] == [
        "review_contract",
    ]
    assert _telemetry(corpus, verdict)["terminal_reason"] == (
        "retries_exhausted"
    )
    _assert_refusal_facts(
        conflict,
        hook,
        count=2,
        last=True,
        reason="retries_exhausted",
        ids=_CONTRACT_FAILURE_IDS,
    )


def test_first_reply_admitted_takes_one_call_and_keeps_the_record(
    tmp_path, monkeypatch,
):
    hook = _spy_hook(monkeypatch)
    rc, summary, backend, gate_calls, repo, corpus = (
        _run_public_export_conflict(
            tmp_path, monkeypatch, backend_type=_scripted("admit"),
        )
    )

    assert rc == 0
    assert backend.authority_calls == 1
    assert hook == [()]
    _assert_landed_like_a_first_try(summary, backend, gate_calls, repo)
    conflict = summary["phase_4_review_conflict_authority"]
    assert "authority_contract_errors" not in conflict
    assert set(conflict) == _BASE_SUMMARY_KEYS
    verdict = _authority_verdict(corpus, conflict)
    telemetry = _telemetry(corpus, verdict)
    assert telemetry["terminal_reason"] == "complete_first_attempt"
    assert len(telemetry["attempts"]) == 1


@pytest.mark.parametrize(
    "allowance", [2, _DEFAULT_TIER_RESPONSE_RETRY_BUDGET],
)
def test_validation_reask_is_reached_after_a_spent_schema_repair(
    tmp_path, monkeypatch, allowance,
):
    """One repair of the response schema is spent first, on the same counter."""

    hook = _spy_hook(monkeypatch)
    rc, summary, backend, gate_calls, repo, corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            backend_type=_scripted("malformed", "refuse", "admit"),
            response_retry_budget=allowance,
        )
    )

    assert rc == 0
    assert backend.authority_calls == 3
    _assert_landed_like_a_first_try(summary, backend, gate_calls, repo)
    # The schema failure never reaches the hook; the refused and the
    # admitted replies do.
    assert len(hook) == 2
    assert any(error.startswith(_OMITTED) for error in hook[0])
    assert hook[1] == ()
    conflict = summary["phase_4_review_conflict_authority"]
    _assert_refusal_facts(
        conflict,
        hook,
        count=1,
        last=False,
        reason="repaired",
        ids=[],
        outcome="admitted",
    )
    assert backend.authority_calls <= 1 + min(
        allowance, tier_mod._REVIEW_CONFLICT_AUTHORITY_RESPONSE_RETRY_LIMIT,
    )
    telemetry = _telemetry(corpus, _authority_verdict(corpus, conflict))
    assert telemetry["terminal_reason"] == "repaired"
    causes = [item["repair_cause"] for item in telemetry["attempts"]]
    assert len(causes) == 3
    assert not causes[0].startswith("Rubric-specific response contract")
    assert causes[1].startswith(
        "Rubric-specific response contract failed: " + _OMITTED
    )
    assert causes[2] is None


def test_one_repair_allowance_spent_by_the_schema_ends_as_a_refusal(
    tmp_path, monkeypatch,
):
    hook = _spy_hook(monkeypatch)
    rc, summary, backend, _gate_calls, _repo, _corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            backend_type=_scripted("malformed", "refuse", "admit"),
            response_retry_budget=1,
        )
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert backend.authority_calls == 2
    assert len(hook) == 1
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "inconclusive"
    assert conflict["infrastructure_failure"] is False
    assert conflict["authority_contract_errors"] == list(hook[0])
    _assert_refusal_facts(
        conflict,
        hook,
        count=1,
        last=True,
        reason="retries_exhausted",
        ids=_CONTRACT_FAILURE_IDS,
    )


# ---------------------------------------------------------------------------
# The bound of the call's repair asks, and how its end is recorded
# ---------------------------------------------------------------------------


def test_every_reply_refused_takes_at_most_three_calls(tmp_path, monkeypatch):
    hook = _spy_hook(monkeypatch)
    rc, summary, backend, _gate_calls, _repo, corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            backend_type=_scripted(*("refuse",) * 12),
        )
    )

    assert rc == 3
    assert backend.authority_calls == 3
    assert summary["status"] == "review_failed"
    # The summary still shows the allowance the tier received.
    assert summary["response_retry_budget"] == (
        _DEFAULT_TIER_RESPONSE_RETRY_BUDGET
    )
    assert len(hook) == 3
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "inconclusive"
    assert conflict["infrastructure_failure"] is False
    _assert_refusal_facts(
        conflict,
        hook,
        count=3,
        last=True,
        reason="retries_exhausted",
        ids=_CONTRACT_FAILURE_IDS,
        outcome="inconclusive",
    )
    verdict = _authority_verdict(corpus, conflict)
    assert _telemetry(corpus, verdict)["terminal_reason"] == (
        "retries_exhausted"
    )


def _assert_ledger_denial_after_a_refusal(summary, backend, hook):
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["infrastructure_failure"] is False
    assert backend.authority_calls == 1
    assert len(hook) == 1
    assert conflict["status"] == "inconclusive"
    assert _COVERAGE_ERROR in conflict["errors"]
    assert _TRANSPORT_FAILURE not in conflict["errors"]
    _assert_refusal_facts(
        conflict,
        hook,
        count=1,
        last=True,
        reason="budget_exhausted_after_deterministic_terminal",
        ids=["backend_budget_exhausted"],
    )


def test_ledger_denial_after_a_refusal_is_not_an_infrastructure_failure(
    tmp_path, monkeypatch,
):
    ledger = _authority_ledger(1)
    _with_ledger(monkeypatch, ledger)
    hook = _spy_hook(monkeypatch)
    _rc, summary, backend, _gate_calls, _repo, _corpus = (
        _run_public_export_conflict(
            tmp_path, monkeypatch, backend_type=_scripted("refuse", "admit"),
        )
    )

    _assert_ledger_denial_after_a_refusal(summary, backend, hook)
    calls = ledger.to_summary()["autonomous_development_metrics"][
        "calls_by_role"
    ]
    assert calls["review_conflict_authority"] == 1


def test_denied_reask_after_a_refusal_is_not_an_infrastructure_failure(
    tmp_path, monkeypatch,
):
    hook = _spy_hook(monkeypatch)
    _rc, summary, backend, _gate_calls, _repo, _corpus = (
        _run_public_export_conflict(
            tmp_path, monkeypatch, backend_type=_scripted("refuse", "denied"),
        )
    )

    _assert_ledger_denial_after_a_refusal(summary, backend, hook)


def test_denied_first_ask_stays_an_infrastructure_failure(
    tmp_path, monkeypatch,
):
    hook = _spy_hook(monkeypatch)
    _rc, summary, backend, _gate_calls, _repo, _corpus = (
        _run_public_export_conflict(
            tmp_path, monkeypatch, backend_type=_scripted("denied"),
        )
    )

    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["infrastructure_failure"] is True
    assert conflict["errors"] == [_TRANSPORT_FAILURE]
    assert conflict["records"] == []
    assert hook == []
    assert backend.authority_calls == 0
    _assert_no_refusal_facts(conflict)


def test_refused_reply_that_spends_the_budget_is_not_asked_again(
    tmp_path, monkeypatch,
):
    hook = _spy_hook(monkeypatch)
    _rc, summary, backend, _gate_calls, _repo, _corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            backend_type=_scripted("costly_refuse", "admit"),
            budget_usd=1.0,
        )
    )

    assert backend.authority_calls == 1
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["infrastructure_failure"] is False
    _assert_refusal_facts(
        conflict,
        hook,
        count=1,
        last=True,
        reason="budget_exhausted_before_retry",
        ids=_CONTRACT_FAILURE_IDS,
    )


def test_refused_reply_that_spends_the_budget_with_no_allowance(
    tmp_path, monkeypatch,
):
    hook = _spy_hook(monkeypatch)
    _rc, summary, backend, _gate_calls, _repo, _corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            backend_type=_scripted("costly_refuse", "admit"),
            budget_usd=1.0,
            response_retry_budget=0,
        )
    )

    assert backend.authority_calls == 1
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["infrastructure_failure"] is False
    _assert_refusal_facts(
        conflict,
        hook,
        count=1,
        last=True,
        reason="budget_exhausted_after_final_attempt",
        ids=_CONTRACT_FAILURE_IDS,
    )


@pytest.mark.parametrize("task_budget_usd", [12.0, 100.0])
def test_authority_repair_bound_fits_the_development_role_figure(
    task_budget_usd,
):
    from crucible.products.deepswe.spec_synthesis import (
        resolve_deepswe_plan_policy,
    )
    from crucible.workflows.deepswe import _deepswe_development_role_limits

    calls = _deepswe_development_role_limits(task_budget_usd)[
        "review_conflict_authority"
    ][0]
    tiers = resolve_deepswe_plan_policy(task_budget_usd).max_total_tiers

    assert calls >= (
        1 + tier_mod._REVIEW_CONFLICT_AUTHORITY_RESPONSE_RETRY_LIMIT
    ) * tiers


@pytest.mark.parametrize(("allowance", "delegated"), [(8, 2), (1, 1)])
def test_authority_review_delegates_the_bounded_allowance_to_a_chunked_map(
    tmp_path, monkeypatch, allowance, delegated,
):
    real = review_module._assay_review
    seen: list[object] = []

    def recording(*args, **kwargs):
        verdict = real(*args, **kwargs)
        if verdict.rubric == "review_conflict_authority":
            seen.append(kwargs.get("chunk_response_retry_budget"))
        return verdict

    monkeypatch.setattr(review_module, "_assay_review", recording)
    _run_public_export_conflict(
        tmp_path,
        monkeypatch,
        backend_type=_scripted("lost"),
        response_retry_budget=allowance,
    )

    # The value is min(allowance, 2): the allowance the call passes on.
    assert seen == [delegated]


# ---------------------------------------------------------------------------
# What stays as it was
# ---------------------------------------------------------------------------


def test_lost_authority_call_is_still_an_infrastructure_failure(
    tmp_path, monkeypatch,
):
    hook = _spy_hook(monkeypatch)
    rc, summary, backend, gate_calls, repo, _corpus = (
        _run_public_export_conflict(
            tmp_path, monkeypatch, backend_type=_scripted("lost"),
        )
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert backend.authority_calls == 1
    assert hook == []
    assert gate_calls == 2
    assert (repo / "file_0.py").read_text() == (
        "# candidate PublicSymbol reordered\n"
    )
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "inconclusive"
    assert conflict["infrastructure_failure"] is True
    assert conflict["errors"] == [
        "review-conflict authority transport failure",
    ]
    assert conflict["records"] == []
    _assert_no_refusal_facts(conflict)
    assert summary["phase_5_final_bindings"] == []


def test_chunked_authority_review_takes_no_reask(tmp_path, monkeypatch):
    real = review_module._assay_review

    def chunked(*args, **kwargs):
        verdict = real(*args, **kwargs)
        if verdict.rubric != "review_conflict_authority":
            return verdict
        ledger = kwargs["corpus"].put_artifact(
            b"{}", kind="review_source_manifest",
        )
        return replace(
            verdict,
            artifacts={**verdict.artifacts, "review_source_manifest": ledger},
        )

    monkeypatch.setattr(review_module, "_assay_review", chunked)
    hook = _spy_hook(monkeypatch)
    rc, summary, backend, gate_calls, repo, corpus = (
        _run_public_export_conflict(
            tmp_path, monkeypatch, backend_type=_scripted("refuse", "admit"),
        )
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert backend.authority_calls == 1
    assert gate_calls == 2
    assert (repo / "file_0.py").read_text() == (
        "# candidate PublicSymbol reordered\n"
    )
    assert len(hook) == 1
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "inconclusive"
    assert conflict["infrastructure_failure"] is False
    telemetry = _telemetry(corpus, _authority_verdict(corpus, conflict))
    assert telemetry["terminal_reason"] == (
        "chunk_protocol_outer_retry_disabled"
    )
    assert len(telemetry["attempts"]) == 1
    _assert_refusal_facts(
        conflict,
        hook,
        count=1,
        last=True,
        reason="chunk_protocol_outer_retry_disabled",
        ids=_CONTRACT_FAILURE_IDS,
    )


def test_zero_allowance_asks_once_and_fails_closed(tmp_path, monkeypatch):
    hook = _spy_hook(monkeypatch)
    rc, summary, backend, gate_calls, _repo, corpus = (
        _run_public_export_conflict(
            tmp_path,
            monkeypatch,
            backend_type=_scripted("refuse", "admit"),
            response_retry_budget=0,
        )
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert backend.authority_calls == 1
    assert gate_calls == 2
    assert len(hook) == 1
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "inconclusive"
    assert conflict["infrastructure_failure"] is False
    telemetry = _telemetry(corpus, _authority_verdict(corpus, conflict))
    assert telemetry["terminal_reason"] == "retry_disabled"
    _assert_refusal_facts(
        conflict,
        hook,
        count=1,
        last=True,
        reason="retry_disabled",
        ids=_CONTRACT_FAILURE_IDS,
    )


def test_hook_that_cannot_validate_leaves_the_decision_after_the_call(
    tmp_path, monkeypatch,
):
    real = tier_mod._validate_review_conflict_authority_verdict
    calls: list[str] = []

    def first_call_raises(**kwargs):
        calls.append("call")
        if len(calls) == 1:
            raise RuntimeError("validation could not read the reply")
        return real(**kwargs)

    monkeypatch.setattr(
        tier_mod, "_validate_review_conflict_authority_verdict",
        first_call_raises,
    )
    rc, summary, backend, gate_calls, _repo, _corpus = (
        _run_public_export_conflict(
            tmp_path, monkeypatch, backend_type=_scripted("refuse", "admit"),
        )
    )

    assert rc == 3
    assert summary["status"] == "review_failed"
    assert backend.authority_calls == 1
    assert gate_calls == 2
    assert len(calls) == 2
    conflict = summary["phase_4_review_conflict_authority"]
    assert conflict["status"] == "inconclusive"
    assert any(error.startswith(_OMITTED) for error in conflict["errors"])
    _assert_no_refusal_facts(conflict)


# ---------------------------------------------------------------------------
# The adapter alone
# ---------------------------------------------------------------------------


def test_adapter_returns_nothing_for_an_admitted_reply_and_keeps_it():
    _clause, _artifact, _digest, packet = _conflict_fixture()
    verdict = _conflict_verdict(packet)
    before = hash_record(verdict)
    packet_before = json.dumps(packet, sort_keys=True, default=str)

    assert _review_conflict_authority_contract_errors(
        packet=packet, candidate=verdict,
    ) == ()
    assert hash_record(verdict) == before
    assert json.dumps(packet, sort_keys=True, default=str) == packet_before


def test_adapter_returns_the_validation_errors_of_a_refused_reply():
    _clause, _artifact, _digest, packet = _conflict_fixture()
    verdict = _conflict_verdict(packet, include_finding=False)
    before = hash_record(verdict)

    errors = _review_conflict_authority_contract_errors(
        packet=packet, candidate=verdict,
    )
    outcome = _validate_review_conflict_authority_verdict(
        packet=packet, verdict=verdict,
    )

    assert outcome["status"] == "inconclusive"
    assert errors == tuple(outcome["errors"])
    assert any(error.startswith(_OMITTED) for error in errors)
    assert "review-conflict authority transport failure" not in errors
    assert hash_record(verdict) == before


def test_adapter_returns_nothing_for_an_honest_inconclusive_reply():
    _clause, _artifact, _digest, packet = _conflict_fixture()
    admitted = _conflict_verdict(packet)
    honest = replace(
        admitted,
        decision="inconclusive",
        findings=tuple(
            replace(
                finding, category="inconclusive", disposition="suspected",
            )
            for finding in admitted.findings
        ),
    )
    outcome = _validate_review_conflict_authority_verdict(
        packet=packet, verdict=honest,
    )

    # The validation does not refuse it: no error of its own, only its note
    # that a conflict stayed inconclusive.
    assert outcome["status"] == "inconclusive"
    assert outcome["errors"] == [
        "one or more review conflicts were inconclusive",
    ]
    assert [record["classification"] for record in outcome["records"]] == [
        "inconclusive",
    ]
    assert _review_conflict_authority_contract_errors(
        packet=packet, candidate=honest,
    ) == ()


def test_adapter_cuts_an_oversized_error_list_to_the_hook_bounds(
    monkeypatch,
):
    oversized = [
        f"{index:04d} " + "\u00e9" * (3 * _RESPONSE_CONTRACT_VALIDATOR_MAX_ERROR_CHARS)
        for index in range(3 * _RESPONSE_CONTRACT_VALIDATOR_MAX_ERRORS)
    ]
    monkeypatch.setattr(
        tier_mod,
        "_validate_review_conflict_authority_verdict",
        lambda **kwargs: {
            "status": "inconclusive", "records": [], "errors": list(oversized),
        },
    )
    _clause, _artifact, _digest, packet = _conflict_fixture()
    verdict = _conflict_verdict(packet)

    errors = _review_conflict_authority_contract_errors(
        packet=packet, candidate=verdict,
    )

    assert isinstance(errors, tuple)
    assert errors
    assert len(errors) <= _RESPONSE_CONTRACT_VALIDATOR_MAX_ERRORS
    assert all(
        isinstance(error, str)
        and error
        and len(error) <= _RESPONSE_CONTRACT_VALIDATOR_MAX_ERROR_CHARS
        for error in errors
    )
    encoded = json.dumps(
        errors, ensure_ascii=True, separators=(",", ":"),
    ).encode("utf-8")
    assert len(encoded) <= _RESPONSE_CONTRACT_VALIDATOR_MAX_TOTAL_BYTES
    # A deterministic prefix of the validation's own errors, each cut.
    assert list(errors) == [
        item[:_RESPONSE_CONTRACT_VALIDATOR_MAX_ERROR_CHARS]
        for item in oversized[:len(errors)]
    ]
    assert _review_conflict_authority_contract_errors(
        packet=packet, candidate=verdict,
    ) == errors


@pytest.mark.parametrize(
    "candidate", [None, object(), SimpleNamespace(findings=())],
    ids=["none", "object", "no_coverage"],
)
def test_adapter_never_raises_on_a_malformed_candidate(candidate):
    _clause, _artifact, _digest, packet = _conflict_fixture()

    assert _review_conflict_authority_contract_errors(
        packet=packet, candidate=candidate,
    ) == ()
    # The validation after the call cannot admit it either.
    with pytest.raises(Exception):
        _validate_review_conflict_authority_verdict(
            packet=packet, verdict=candidate,
        )
