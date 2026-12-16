# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The pure predicate of a breach round whose every admitted attack was
skipped for safety and none of which ran.

Each refusal fixture feeds the built predicate typed round fields and asserts
the name of the clause that refuses, not only that the round does not end
not attacked. The target fixtures keep the round in the all-exempt shape, so
that only the Judge's target clause differs. Fixture names are made up.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect

import pytest

from assay import ContentHash, Finding, ReviewCoverage, Verdict

from crucible.workflows import breach as breach_mod

STATUS = "not_attacked_safety_exempt"
_DIGEST = "a" * 64


def _exemption(attack_id: str) -> breach_mod._SafetyExemption:
    return breach_mod._SafetyExemption(
        attack_id=attack_id,
        test_id=f"test_{attack_id}",
        lane="python",
        test_file="tests/test_attack_made_up.py",
        runner_line=f"tests/test_attack_made_up.py::test_{attack_id}",
        reason_text="SAFETY: made-up reason",
        bound_requirements=({
            "slice_id": "s_alpha",
            "requirement_index": 0,
            "requirement_sha256": _DIGEST,
        },),
    )


def _attack(attack_id: str, severity: str = "High") -> Finding:
    return Finding(
        id=attack_id,
        severity=severity,
        category="correctness",
        evidence=(),
        suggested_action=None,
        source="llm",
        criterion_id="correctness",
        targets=(),
    )


def _row(attack_id: str, pre: str = "not_observed", post: str = "not_observed",
         *, marked: bool = True) -> dict:
    row: dict = {
        "attack_id": attack_id,
        "pre_fix": {"status": pre},
        "post_fix": {"status": post},
    }
    if marked:
        row["admitted_not_observed"] = {
            "reason_kind": "safety_skip", "lane": "python",
        }
    return row


def _round(*ids: str, round_index: int = 0, **changes) -> breach_mod._RoundState:
    state = breach_mod._RoundState(
        round_index=round_index,
        admitted_findings=tuple(_attack(aid) for aid in ids),
        attack_ledger=tuple(_row(aid) for aid in ids),
        defender_classification="success_pre_fix_no_attack_failed",
    )
    state.safety_exemptions = {
        aid: (_exemption(aid), _exemption(aid)) for aid in ids
    }
    for key, value in changes.items():
        setattr(state, key, value)
    return state


def _verdict(rubric: str, decision: str, findings=(), omissions=()) -> Verdict:
    return Verdict(
        rubric=rubric,
        decision=decision,
        findings=tuple(findings),
        artifact_ref=ContentHash("sha256:" + "0" * 64),
        artifact_commit=None,
        reasoning="ruled.",
        coverage=ReviewCoverage(
            complete=not omissions,
            sources_reviewed=("artifact",),
            omissions=tuple(omissions),
        ),
        backend_name="stub",
        transcript_ref=None,
        cost_usd=0.0,
        execution=None,
    )


def _breaker(*ids: str) -> Verdict:
    return _verdict("breach_breaker", "revise", [_attack(aid) for aid in ids])


def _ruling(*targets: str, criterion: str = "attack_execution",
            source: str = "llm", disposition: str = "confirmed") -> Finding:
    return Finding(
        id="ruled_made_up",
        severity="Medium",
        category="surviving_test",
        evidence=(),
        suggested_action=None,
        source=source,
        criterion_id=criterion,
        disposition=disposition,
        targets=tuple(targets),
    )


def _ref(verdict: Verdict, attack_id: str) -> str:
    return breach_mod.finding_ref_for_payload(
        role="breaker",
        round_index=0,
        payload=breach_mod.verdict_payload(verdict),
        finding_id=attack_id,
    )


def _refusal(state, judge, *, rounds=None, owed=(), reasks=(), breaker=None):
    return breach_mod._all_exempt_exit_refusal(
        state,
        [state] if rounds is None else rounds,
        judge,
        owed_ids=frozenset(owed),
        transport_reasks=list(reasks),
        admitted_breaker_verdict=(
            breaker if breaker is not None
            else _breaker(*(f.id for f in state.admitted_findings))
        ),
    )


def _inconclusive(*targets: str, **finding) -> Verdict:
    return _verdict(
        "breach_judge", "inconclusive", [_ruling(*targets, **finding)],
    )


# ----------------------------------------------------------------------
# The exit applies
# ----------------------------------------------------------------------


def test_the_exit_applies_on_a_narrow_inconclusive_in_both_target_forms():
    state = _round("quota_probe", "lattice_spill")
    breaker = _breaker("quota_probe", "lattice_spill")
    assert breach_mod._all_exempt_shape_refusal(state, [state]) is None
    for targets in (
        ("quota_probe",),
        (_ref(breaker, "quota_probe"),),
        ("quota_probe", _ref(breaker, "lattice_spill")),
    ):
        judge = _inconclusive(*targets)
        assert _refusal(state, judge, breaker=breaker) is None, targets


@pytest.mark.parametrize(
    "findings",
    [(), (_ruling("quota_probe", disposition="dismissed"),),
     (_ruling(criterion="approach_viability"),)],
    ids=["no_finding", "dismissed_finding", "finding_outside_execution"],
)
def test_a_pass_in_the_shape_needs_no_finding_rule(findings):
    """A pass's findings neither admit nor refuse the exit."""

    state = _round("quota_probe")
    judge = _verdict("breach_judge", "pass", findings)
    assert _refusal(state, judge) is None


# ----------------------------------------------------------------------
# The gate's refusal fixtures: each asserts its clause by name
# ----------------------------------------------------------------------


@pytest.mark.parametrize("decision", ["pass", "inconclusive"])
@pytest.mark.parametrize(
    ("other", "clause"),
    [
        (("passed", "passed"), "executed_result"),
        (("failed", "passed"), "executed_result"),
        (("passed", "failed"), "executed_result"),
        (("runner_error", "not_observed"), "executed_result"),
        (("not_observed", "runner_error"), "executed_result"),
    ],
    ids=["passed", "failed_then_passed", "failed_post_fix",
         "runner_error_pre_fix", "runner_error_post_fix"],
)
def test_an_executed_row_beside_an_exempt_row_refuses(decision, other, clause):
    state = _round("quota_probe")
    state.admitted_findings = (*state.admitted_findings, _attack("lattice_spill"))
    state.attack_ledger = (
        *state.attack_ledger,
        _row("lattice_spill", *other, marked=False),
    )
    judge = (
        _verdict("breach_judge", "pass") if decision == "pass"
        else _inconclusive("quota_probe")
    )
    assert breach_mod._all_exempt_shape_refusal(state, [state]) == clause
    assert _refusal(state, judge) == clause


def test_an_executed_row_of_an_earlier_round_refuses_on_the_shape():
    earlier = _round("lattice_spill")
    earlier.attack_ledger = (_row("lattice_spill", "failed", "passed",
                                  marked=False),)
    state = _round("quota_probe", round_index=1)
    assert breach_mod._all_exempt_shape_refusal(
        state, [earlier, state],
    ) == "executed_result"


@pytest.mark.parametrize("decision", ["pass", "inconclusive"])
def test_an_owed_attack_refuses(decision):
    state = _round("quota_probe")
    judge = (
        _verdict("breach_judge", "pass") if decision == "pass"
        else _inconclusive("quota_probe")
    )
    assert breach_mod._all_exempt_shape_refusal(state, [state]) is None
    assert _refusal(state, judge, owed=("quota_probe",)) == "owed_attack"


@pytest.mark.parametrize("decision", ["pass", "inconclusive"])
def test_a_deferred_attack_refuses(decision):
    state = _round("quota_probe", attack_deferral={
        "attack_id": "quota_probe", "destination_tier_id": "t_two",
    })
    judge = (
        _verdict("breach_judge", "pass") if decision == "pass"
        else _inconclusive("quota_probe")
    )
    assert breach_mod._all_exempt_shape_refusal(state, [state]) is None
    assert _refusal(state, judge) == "attack_deferral"


@pytest.mark.parametrize(
    "criterion",
    ["approach_viability", "implementation_correctness", "deterministic"],
)
def test_a_judge_finding_outside_attack_execution_refuses(criterion):
    state = _round("quota_probe")
    judge = _inconclusive("quota_probe", criterion=criterion)
    assert _refusal(state, judge) == "judge_finding_outside_attack_execution"


def test_a_finding_beside_a_narrow_one_outside_attack_execution_refuses():
    state = _round("quota_probe")
    judge = _verdict("breach_judge", "inconclusive", [
        _ruling("quota_probe"),
        _ruling("quota_probe", criterion="approach_viability"),
    ])
    assert _refusal(state, judge) == "judge_finding_outside_attack_execution"


def _target_case(targets):
    """The round stays all exempt; only the Judge's targets differ."""

    state = _round("quota_probe")
    assert breach_mod._all_exempt_shape_refusal(state, [state]) is None
    return _refusal(state, _inconclusive(*targets))


def test_an_unresolved_target_refuses_on_the_target_clause():
    admitted = _breaker("quota_probe")
    malformed = _ref(admitted, "quota_probe") + "x"
    for targets in (
        (malformed,),
        ("quota_probe", malformed),
        ("prior:breaker:quota_probe",),
        ("QUOTA_PROBE",),
    ):
        assert _target_case(targets) == "judge_target_unresolved", targets


def test_a_dismissed_target_refuses_on_the_target_clause():
    """An attack the admission step dismissed is not in the admitted Breaker
    verdict; a Judge target naming it, raw or as a full reference into the
    whole Breaker verdict, does not resolve."""

    whole = _breaker("quota_probe", "lattice_spill")
    for targets in (
        ("lattice_spill",),
        (_ref(whole, "lattice_spill"),),
        ("quota_probe", "lattice_spill"),
    ):
        assert _target_case(targets) == "judge_target_unresolved", targets


def test_an_unknown_id_refuses_on_the_target_clause():
    admitted = _breaker("quota_probe")
    for targets in (
        ("ember_drift",),
        (_ref(admitted, "ember_drift"),),
        ("",),
    ):
        assert _target_case(targets) == "judge_target_unresolved", targets


def test_a_finding_without_a_target_refuses_on_the_target_clause():
    assert _target_case(()) == "judge_finding_without_target"


def test_a_resolved_target_that_is_not_exempt_refuses():
    """The round is all exempt, but the Breaker verdict passed in names an
    attack the round did not admit. The product passes only the admitted
    verdict, so this cannot happen there; were it to happen, the target
    clause still refuses."""

    state = _round("quota_probe")
    judge = _inconclusive("lattice_spill")
    breaker = _breaker("quota_probe", "lattice_spill")
    assert breach_mod._all_exempt_exit_refusal(
        state, [state], judge,
        owed_ids=frozenset(), transport_reasks=[],
        admitted_breaker_verdict=breaker,
    ) == "judge_target_not_exempt"


# ----------------------------------------------------------------------
# The other refusals
# ----------------------------------------------------------------------


def test_a_deterministic_finding_refuses():
    state = _round("quota_probe")
    judge = _inconclusive("quota_probe", source="deterministic")
    assert _refusal(state, judge) == "judge_finding_not_model"


def test_an_inconclusive_without_a_finding_refuses():
    state = _round("quota_probe")
    judge = _verdict("breach_judge", "inconclusive", ())
    assert _refusal(state, judge) == "judge_without_finding"


def test_an_elided_judge_input_refuses():
    state = _round("quota_probe")
    judge = _verdict(
        "breach_judge", "inconclusive", [_ruling("quota_probe")],
        omissions=("Assay elided 1200 characters of the artifact",),
    )
    assert _refusal(state, judge) == "judge_input_elided"
    other = _verdict(
        "breach_judge", "inconclusive", [_ruling("quota_probe")],
        omissions=("the ledger row was read",),
    )
    assert _refusal(state, other) is None


def test_the_elision_prefix_is_the_tiers():
    from crucible.workflows import tier as tier_mod

    assert breach_mod._REVIEW_ELISION_OMISSION_PREFIX == (
        tier_mod._ASSAY_ELISION_OMISSION_PREFIX
    )


@pytest.mark.parametrize("decision", ["pass", "inconclusive"])
def test_a_transport_or_fallback_verdict_refuses(decision):
    state = _round("quota_probe")
    fallback = _verdict(
        "breach_judge_fallback", "inconclusive", [_ruling("quota_probe")],
    )
    assert _refusal(state, fallback) == "transport_failure"
    lost = _round("quota_probe", sdk_transport_failure=True)
    judge = (
        _verdict("breach_judge", "pass") if decision == "pass"
        else _inconclusive("quota_probe")
    )
    assert _refusal(lost, judge) == "transport_failure"


@pytest.mark.parametrize("decision", ["pass", "inconclusive"])
def test_a_transport_reask_refuses(decision):
    judge = (
        _verdict("breach_judge", "pass") if decision == "pass"
        else _inconclusive("quota_probe")
    )
    state = _round("quota_probe")
    assert _refusal(state, judge, reasks=({"round": 0},)) == "transport_reask"
    taken = _round("quota_probe", transport_reask={"round": 0})
    assert _refusal(taken, judge) == "transport_reask"


@pytest.mark.parametrize(
    ("changes", "clause"),
    [
        ({"accounting_debt": ("cost_complete",)}, "accounting_debt"),
        ({"skip_reason": "observation_failure"}, "round_skipped"),
        ({"observation_failure": {"kind": "made_up"}}, "observation_failure"),
        ({"defender_classification": "success"}, "defender_not_no_change"),
        ({"defender_files_modified": ("a.py",)}, "defender_files_modified"),
        ({"absent_code": {"quota_probe": {}}}, "absent_code"),
    ],
)
@pytest.mark.parametrize("decision", ["pass", "inconclusive"])
def test_each_round_condition_refuses_by_name(changes, clause, decision):
    state = _round("quota_probe", **changes)
    judge = (
        _verdict("breach_judge", "pass") if decision == "pass"
        else _inconclusive("quota_probe")
    )
    assert _refusal(state, judge) == clause


@pytest.mark.parametrize("decision", ["pass", "inconclusive"])
def test_a_second_round_refuses(decision):
    earlier = _round("lattice_spill")
    state = _round("quota_probe", round_index=1)
    judge = (
        _verdict("breach_judge", "pass") if decision == "pass"
        else _inconclusive("quota_probe")
    )
    assert _refusal(state, judge, rounds=[earlier, state]) == (
        "more_than_one_round"
    )


def test_the_shape_clauses_by_name():
    assert breach_mod._all_exempt_shape_refusal(
        breach_mod._RoundState(round_index=0), [],
    ) == "no_admitted_attack"
    unexempt = _round("quota_probe")
    unexempt.safety_exemptions = {}
    assert breach_mod._all_exempt_shape_refusal(
        unexempt, [unexempt],
    ) == "admitted_attack_not_exempt"
    unmarked = _round("quota_probe")
    unmarked.attack_ledger = (_row("quota_probe", marked=False),)
    assert breach_mod._all_exempt_shape_refusal(
        unmarked, [unmarked],
    ) == "ledger_row_not_marked"
    missing = _round("quota_probe")
    missing.attack_ledger = ()
    assert breach_mod._all_exempt_shape_refusal(
        missing, [missing],
    ) == "ledger_row_not_marked"


def test_revise_and_reject_are_refused_by_the_predicate():
    state = _round("quota_probe")
    for decision in ("revise", "reject"):
        judge = _verdict("breach_judge", decision, [_ruling("quota_probe")])
        assert _refusal(state, judge) == "judge_decision"


def test_the_records_carry_severity_and_the_new_schema():
    state = _round("quota_probe", "lattice_spill")
    state.admitted_findings = (
        _attack("quota_probe", "Critical"), _attack("lattice_spill", "Low"),
    )
    records = breach_mod._safety_exempt_not_attacked_records(
        state, tier_id="t_one",
    )
    assert [r["attack_id"] for r in records] == ["lattice_spill", "quota_probe"]
    assert [r["severity"] for r in records] == ["Low", "Critical"]
    for record in records:
        assert record["schema_version"] == (
            "crucible.breach.safety-exempt-not-attacked.v1"
        )
        assert record["stripped"] is False
        assert record["tier_id"] == "t_one" and record["round"] == 0
        assert record["bound_requirements"] == [{
            "slice_id": "s_alpha", "requirement_index": 0,
            "requirement_sha256": _DIGEST,
        }]


def test_the_status_is_unjudged_and_never_a_success():
    from crucible.workflows import _outcome

    assert breach_mod.SAFETY_EXEMPT_NOT_ATTACKED == STATUS
    assert _outcome.classify_terminal_status(STATUS) is (
        _outcome.TerminalClass.INCONCLUSIVE
    )
    assert _outcome.TerminalClass.INCONCLUSIVE in (
        _outcome.UNJUDGED_TERMINAL_CLASSES
    )
    assert not STATUS.startswith("hard_fail_")


# ----------------------------------------------------------------------
# The built predicate is pinned: any edit is made openly here
# ----------------------------------------------------------------------

_PREDICATE_SHA256 = {
    "_all_exempt_shape_refusal": (
        "e3126df283b695ee872ea34b3636ba5277b0887a6957ee3ebb09923730aaa043"
    ),
    "_all_exempt_exit_refusal": (
        "0e0a47ce4b28b5367d30d97ac31f2cadc48917ceb937e4948516370c8723314c"
    ),
}


def test_the_exempt_not_attacked_predicate_is_pinned():
    for name, digest in _PREDICATE_SHA256.items():
        source = inspect.getsource(getattr(breach_mod, name))
        assert hashlib.sha256(source.encode("utf-8")).hexdigest() == digest, name


def test_round_state_fields_read_by_the_predicate_exist():
    names = {field.name for field in dataclasses.fields(breach_mod._RoundState)}
    assert {
        "admitted_findings", "attack_ledger", "safety_exemptions",
        "absent_code", "sdk_transport_failure", "transport_reask",
        "accounting_debt", "attack_deferral", "skip_reason",
        "observation_failure", "defender_classification",
        "defender_files_modified", "round_index",
    } <= names
