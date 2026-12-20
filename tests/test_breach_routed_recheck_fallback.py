# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A point the program routed to the exact-root recheck that stays inconclusive.

The attack-authority stage may route a conclusive non-compatible relation
(additive, directive conflict, unsupported) with complete exact root bindings
to the isolated entailment gate. When the entailment review ends after every
bounded re-ask with only that routed point semantically inconclusive, the
point falls back alone to its recorded filtered relation: it is never admitted
or run, and the other points' rulings from the same last attempt are admitted
only through the unchanged per-point validation. Every other shape keeps the
whole-round fail-closed ending. These fixtures use made-up attack names.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path

import pytest

from assay import Verdict

from .test_workflows_breach import (
    ScriptedBackend,
    _AUTHORITY_ISSUE,
    _authority_cli,
    _authority_response,
    _breaker_with_attacks,
    _entailment_response,
    _implementation_response,
    _judge_proceed,
    _patch_backend,
    _patch_named_attack_runs,
    _patch_successful_shipping_gate,
    _setup_authority_corpus,
)

_SIBLINGS = ("race_a", "race_b", "race_c")
_ROUTED = "optional_boundary"
_ROUTED_TWO = "unlisted_boundary"
_ASKS = 9  # the first ask and the default eight re-asks
_LEDGER_LINES_PER_POINT = 2  # one oracle location and one bound requirement
_RUBRIC_CLAUSE = (
    "breach_attack_entailment: semantic inconclusive findings require "
    "response repair; ids={ids!r}"
)
_TEST_AUTHOR = "# BREACH TEST AUTHOR"
_DEFENDER = "# BREACH DEFENDER"
_MARKER = "routed_recheck_fallback"

# The round record keys the base writes for a round without optional parts.
_BASE_ROUND_KEYS = frozenset({
    "round", "breaker_findings", "advisory_findings_count",
    "advisory_findings", "admitted_findings", "authority_digest",
    "authority_admissions", "authority_errors", "authority_repairs",
    "defender_classification", "defender_files_modified",
    "defender_diff_ref", "workspace_diff_ref", "test_author_classification",
    "test_author_terminal_disposition", "test_author_attempts",
    "test_author_completion_attempts", "test_author_repair_attempts",
    "test_author_missing_node_completion_attempts",
    "defender_recovery_attempts", "defender_terminal_disposition",
    "pre_fix_classification", "post_fix_classification", "attack_ledger",
    "observation_failure", "judge_findings", "dismissed_attack_ids",
    "build_classification", "cost_usd", "accounting_debt",
    "sdk_transport_failure", "skip_reason",
})


@dataclasses.dataclass
class _Run:
    rc: int
    summary: dict
    calls: list
    corpus: object
    run_dir: Path

    @property
    def round(self) -> dict:
        return self.summary["rounds"][0]

    def later_calls(self) -> list:
        """Every call after the Breaker, the authority and the entailment."""

        return self.calls[2 + _ASKS:]

    def entailment_verdicts(self) -> list[Verdict]:
        return [
            verdict
            for verdict in (
                self.corpus.get_record(ref, as_type=Verdict)
                for ref in self.corpus.latest_spec().verdict_refs
            )
            if verdict.rubric == "breach_attack_entailment"
        ]

    def manifest(self) -> dict:
        (verdict,) = self.entailment_verdicts()
        return json.loads(self.corpus.get_artifact(
            verdict.artifacts["review_retry_manifest"]
        ))


def _run(
    tmp_path: Path,
    monkeypatch,
    responses: list,
    *,
    named: tuple[str, ...] = (),
    extra_args: tuple[str, ...] = (),
    backend_cls=ScriptedBackend,
) -> _Run:
    corpus, diff = _setup_authority_corpus(tmp_path)
    authority_args, _ = _authority_cli(tmp_path)
    scripted = backend_cls(responses, mutate_production=not named)
    _patch_backend(monkeypatch, scripted)
    if named:
        _patch_named_attack_runs(monkeypatch, *named)
    else:
        _patch_successful_shipping_gate(monkeypatch)
    monkeypatch.chdir(tmp_path)

    from crucible.workflows.breach import main

    rc = main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        *extra_args,
        *authority_args,
    ])
    run_dir = sorted((corpus.spec_dir / "runs").glob("*breach*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    return _Run(rc, summary, scripted.calls, corpus, run_dir)


def _authority(relations: dict[str, str]) -> str:
    return _authority_response(relations)


def _mixed_entailment(
    siblings: dict[str, str], routed: tuple[str, ...] = (_ROUTED,),
) -> str:
    return _entailment_response({
        **siblings,
        **{attack_id: "inconclusive" for attack_id in routed},
    })


def _t1_responses(*, tail: list | None = None) -> list:
    siblings = {attack_id: "entailed" for attack_id in _SIBLINGS}
    return [
        _breaker_with_attacks(*_SIBLINGS, _ROUTED),
        _authority({
            **{attack_id: "compatible" for attack_id in _SIBLINGS},
            _ROUTED: "additive",
        }),
        *[_mixed_entailment(siblings) for _ in range(_ASKS)],
        *(tail if tail is not None else [
            _implementation_response(),
            _implementation_response(),
            _judge_proceed(),
        ]),
    ]


def _authority_fields(run: _Run) -> tuple[list, list, list]:
    """The round's authority errors, repairs and admission records."""

    return (
        list(run.round["authority_errors"]),
        list(run.round["authority_repairs"]),
        [
            (record["attack_id"], record["classification"],
             record.get("entailment"))
            for record in run.round["authority_admissions"]
        ],
    )


def _route_exact(attack_id: str, before: str) -> dict:
    return {
        "operation": "route_exact_root_recheck_to_entailment",
        "attack_id": attack_id,
        "before": before,
        "after": "exact_root_recheck_routed",
        "basis": "validated_complete_unambiguous_exact_current_root_binding",
    }


def _route_semantic(attack_id: str) -> dict:
    return {
        "operation": "route_semantic_uncertainty_to_entailment",
        "attack_id": attack_id,
        "before": "inconclusive",
        "after": "semantic_uncertainty_routed",
        "basis": "validated_exact_current_root_binding",
    }


def _contract_failure_gate_errors(
    ids: list[str], failure_id: str = "rubric_contract_failure",
) -> list[str]:
    """Today's gate errors over the review's contract-failure verdict."""

    return [
        "attack-entailment verdict lacks complete artifact coverage",
        f"attack-entailment verdict omitted ids: {sorted(ids)!r}",
        f"attack-entailment verdict added ids: {[failure_id]!r}",
        "attack-entailment decision/classification mismatch: "
        "expected 'pass', got 'inconclusive'",
    ]


def _assert_whole_round_fail_closed(
    run: _Run, *, errors: list, repairs: list, admissions: list,
) -> None:
    """Today's whole-round fail-closed ending, with no fallback marker."""

    assert _authority_fields(run) == (errors, repairs, admissions)
    assert run.rc == 3
    assert run.summary["status"] == "inconclusive_authority"
    assert run.round["defender_classification"] == (
        "round_skipped_authority_inconclusive"
    )
    assert run.round["skip_reason"] == "authority_inconclusive"
    assert run.round["admitted_findings"] == 0
    assert not any(
        _TEST_AUTHOR in call.user or _DEFENDER in call.user
        for call in run.calls
    )
    assert _MARKER not in run.round
    assert _MARKER not in run.summary
    assert set(run.round) == _BASE_ROUND_KEYS
    assert not any(
        record.get("routed_recheck_fallback")
        for record in run.round["authority_admissions"]
    )


def _expected_errors(ids: list[str]) -> tuple[str, ...]:
    """The recorded list of a last attempt whose only defect is the clause."""

    from tests.test_workflows_breach import _AUTHORITY_REQUIREMENT

    lines = [_RUBRIC_CLAUSE.format(ids=sorted(ids, key=repr))]
    lines += [
        f"attack {attack_id!r} semantic entailment was inconclusive"
        for attack_id in sorted(ids)
    ]
    ledger = []
    for attack_id in ids:
        ledger.append(
            f"REPAIR LEDGER for attack {attack_id!r}: copy evidence.location "
            f"exactly as {f'attack:{attack_id}:oracle'!r} and "
            "evidence.excerpt exactly as "
            + json.dumps(f"The {attack_id} invariant remains true.")
        )
        ledger.append(
            f"REPAIR LEDGER for attack {attack_id!r}: copy evidence.location "
            f"exactly as {'requirement:source-fix:0'!r} and "
            "evidence.excerpt exactly as "
            + json.dumps(_AUTHORITY_REQUIREMENT)
        )
    return tuple(dict.fromkeys((*lines, *ledger)))


# ----------------------------------------------------------------------
# T1, T6: the fallback through the real attack-phase round (red on the base)
# ----------------------------------------------------------------------


def test_routed_point_inconclusive_after_every_reask_falls_back_alone(
    tmp_path: Path, monkeypatch,
):
    run = _run(tmp_path, monkeypatch, _t1_responses(), named=_SIBLINGS)

    manifest = run.manifest()
    assert manifest["terminal_reason"] == "retries_exhausted"
    assert len(manifest["attempts"]) == _ASKS
    refusal = "Rubric-specific response contract failed: " + "; ".join(
        _expected_errors([_ROUTED])
    )
    assert [item["validation_error"] for item in manifest["attempts"]] == (
        [refusal] * _ASKS
    )
    (verdict,) = run.entailment_verdicts()
    assert verdict.decision == "inconclusive"
    assert [finding.id for finding in verdict.findings] == [
        "rubric_contract_failure"
    ]
    assert verdict.reasoning == refusal

    assert run.rc == 0
    assert run.summary["status"] == "proceed"
    round_record = run.round
    assert round_record[_MARKER] == {
        "admission_status": "partially_admitted",
        "fallback_count": 1,
    }
    assert run.summary[_MARKER] == {
        "admission_status": "partially_admitted",
        "fallback_count": 1,
    }
    assert round_record["admitted_findings"] == 3
    assert round_record["skip_reason"] is None
    assert round_record["defender_classification"] != (
        "round_skipped_authority_inconclusive"
    )
    assert round_record["authority_errors"] == []
    records = {
        record["attack_id"]: record
        for record in round_record["authority_admissions"]
    }
    routed = records[_ROUTED]
    assert routed["classification"] == "additive"
    assert routed["original_authority_relation"] == "additive"
    assert routed["routed_recheck_fallback"] == (
        "routed_recheck_inconclusive_fallback"
    )
    assert routed["entailment_asks"] == _ASKS
    assert "entailment" not in routed
    for attack_id in _SIBLINGS:
        assert records[attack_id]["classification"] == "compatible"
        assert records[attack_id]["entailment"] == "entailed"
    fallback_repairs = [
        repair for repair in round_record["authority_repairs"]
        if repair["operation"] == "fall_back_routed_recheck_inconclusive"
    ]
    assert fallback_repairs == [{
        "operation": "fall_back_routed_recheck_inconclusive",
        "attack_id": _ROUTED,
        "before": "exact_root_recheck_routed",
        "after": "additive",
        "basis": "entailment_retries_exhausted_routed_semantic_inconclusive",
        "entailment_asks": _ASKS,
    }]
    authors = [call for call in run.calls if _TEST_AUTHOR in call.user]
    assert len(authors) == 1
    for attack_id in _SIBLINGS:
        assert attack_id in authors[0].user
    assert _ROUTED not in authors[0].user


def test_no_refused_finding_reaches_a_later_role(tmp_path: Path, monkeypatch):
    run = _run(tmp_path, monkeypatch, _t1_responses(), named=_SIBLINGS)

    later = run.later_calls()
    assert len(later) == 3
    for call in later:
        text = call.system + call.user
        for attack_id in _SIBLINGS:
            assert attack_id in call.user
        assert _ROUTED not in text
        assert "semantic entailment was inconclusive" not in text
        assert "REPAIR LEDGER" not in text
        assert "semantic inconclusive findings require" not in text
        assert (
            "Each complete oracle was checked against only its selected roots."
            not in text
        )
    # The persisted entailment verdict is the contract-failure verdict only.
    (verdict,) = run.entailment_verdicts()
    assert [finding.id for finding in verdict.findings] == [
        "rubric_contract_failure"
    ]
    for ref in run.corpus.latest_spec().verdict_refs:
        persisted = run.corpus.get_record(ref, as_type=Verdict)
        for finding in persisted.findings:
            assert not (
                finding.id == _ROUTED and finding.category == "inconclusive"
            )


class _AuthorMutationIndeterminateBackend(ScriptedBackend):
    """The Test Author's call ends with an indeterminate tool mutation."""

    def invoke(self, invocation):
        from crucible.tools import ToolMutationIndeterminate

        result = super().invoke(invocation)
        if _TEST_AUTHOR in invocation.user:
            raise ToolMutationIndeterminate(
                "made-up publication settlement is unknown"
            )
        return result


def test_tool_mutation_terminal_summary_carries_the_marker(
    tmp_path: Path, monkeypatch,
):
    run = _run(
        tmp_path, monkeypatch,
        _t1_responses(tail=[_implementation_response()]),
        named=_SIBLINGS,
        backend_cls=_AuthorMutationIndeterminateBackend,
    )

    assert run.summary["status"] == "hard_fail_tool_mutation_indeterminate"
    marker = {"admission_status": "partially_admitted", "fallback_count": 1}
    assert run.round[_MARKER] == marker
    assert run.summary[_MARKER] == marker


# ----------------------------------------------------------------------
# T2: two routed points both fall back (red on the base)
# ----------------------------------------------------------------------


def test_two_routed_points_both_fall_back(tmp_path: Path, monkeypatch):
    siblings = ("race_a", "race_b")
    routed = (_ROUTED, _ROUTED_TWO)
    responses = [
        _breaker_with_attacks(*siblings, *routed),
        _authority({
            "race_a": "compatible",
            "race_b": "compatible",
            _ROUTED: "additive",
            _ROUTED_TWO: "unsupported",
        }),
        *[
            _mixed_entailment(
                {attack_id: "entailed" for attack_id in siblings}, routed,
            )
            for _ in range(_ASKS)
        ],
        _implementation_response(),
        _implementation_response(),
        _judge_proceed(),
    ]
    run = _run(tmp_path, monkeypatch, responses, named=siblings)

    assert run.manifest()["terminal_reason"] == "retries_exhausted"
    assert run.rc == 0
    assert run.round[_MARKER] == {
        "admission_status": "partially_admitted",
        "fallback_count": 2,
    }
    assert run.summary[_MARKER]["fallback_count"] == 2
    assert run.round["admitted_findings"] == 2
    records = {
        record["attack_id"]: record
        for record in run.round["authority_admissions"]
    }
    assert records[_ROUTED]["classification"] == "additive"
    assert records[_ROUTED_TWO]["classification"] == "unsupported"
    for attack_id in routed:
        assert records[attack_id]["routed_recheck_fallback"] == (
            "routed_recheck_inconclusive_fallback"
        )
        assert "entailment" not in records[attack_id]
    for call in run.later_calls():
        assert _ROUTED not in call.user and _ROUTED_TWO not in call.user


# ----------------------------------------------------------------------
# T5: all fallback, every sibling not entailed (red on the base)
# ----------------------------------------------------------------------


def _all_fallback_responses() -> list:
    return [
        _breaker_with_attacks("race_a", _ROUTED),
        _authority({"race_a": "compatible", _ROUTED: "additive"}),
        *[
            _mixed_entailment({"race_a": "not_entailed"})
            for _ in range(_ASKS)
        ],
    ]


def test_all_fallback_round_ends_as_an_all_filtered_round(
    tmp_path: Path, monkeypatch,
):
    run = _run(tmp_path, monkeypatch, _all_fallback_responses())

    assert run.manifest()["terminal_reason"] == "retries_exhausted"
    assert run.rc == 0
    assert run.summary["status"] == "no_attacks"
    assert run.round["admitted_findings"] == 0
    assert run.round["defender_classification"] == "not_run"
    assert run.round["skip_reason"] is None
    assert run.round["authority_errors"] == []
    assert run.round[_MARKER] == {
        "admission_status": "partially_admitted",
        "fallback_count": 1,
    }
    assert run.summary[_MARKER] == {
        "admission_status": "partially_admitted",
        "fallback_count": 1,
    }
    assert set(run.round) == _BASE_ROUND_KEYS | {_MARKER}
    assert not any(
        _TEST_AUTHOR in call.user or _DEFENDER in call.user
        for call in run.calls
    )


def test_fallback_with_a_prior_structural_error_and_nothing_admitted_stays_closed():
    """The rule "errors and nothing admitted" applies to the fallback."""

    from crucible.workflows.breach import (
        _AttackAdmissionOutcome,
        _routed_recheck_fallback_admission,
    )

    from .test_breach_attack_entailment import (
        LOOKUP_ATTACK,
        _breaker_finding,
        _entailment_verdict,
        _structural_record,
    )

    finding = _breaker_finding(LOOKUP_ATTACK)
    structural = _AttackAdmissionOutcome(
        status="partially_admitted",
        admitted_findings=(finding,),
        records=(_routed_record(LOOKUP_ATTACK, _structural_record),),
        errors=("attack 'other' authority classification was inconclusive",),
        repairs=(_route_repair(LOOKUP_ATTACK),),
    )
    candidate = _entailment_verdict({LOOKUP_ATTACK: "inconclusive"})
    assert _routed_recheck_fallback_admission(
        breaker_findings=(finding,),
        structural_admission=structural,
        candidate=candidate,
        fallback_ids=(LOOKUP_ATTACK,),
        asks=_ASKS,
    ) is None


# ----------------------------------------------------------------------
# T3, T4: pins (pass on the base and after the change)
# ----------------------------------------------------------------------


def test_pin_routed_point_recovered_at_a_reask_is_untouched(
    tmp_path: Path, monkeypatch,
):
    siblings = {attack_id: "entailed" for attack_id in _SIBLINGS}
    responses = _t1_responses()
    responses[2 + 4] = _entailment_response({**siblings, _ROUTED: "not_entailed"})
    del responses[2 + 5:2 + _ASKS]
    run = _run(tmp_path, monkeypatch, responses, named=_SIBLINGS)

    assert run.manifest()["terminal_reason"] != "retries_exhausted"
    assert len(run.manifest()["attempts"]) == 5
    assert run.rc == 0
    assert run.summary["status"] == "proceed"
    assert run.round["admitted_findings"] == 3
    assert _MARKER not in run.round and _MARKER not in run.summary
    assert set(run.round) == _BASE_ROUND_KEYS
    records = {
        record["attack_id"]: record
        for record in run.round["authority_admissions"]
    }
    assert records[_ROUTED]["classification"] == "exact_root_recheck_routed"
    assert records[_ROUTED]["entailment"] == "not_entailed"
    assert "routed_recheck_fallback" not in records[_ROUTED]
    assert not any(
        repair["operation"] == "fall_back_routed_recheck_inconclusive"
        for repair in run.round["authority_repairs"]
    )


def test_pin_persisted_entailment_verdict_is_the_contract_failure_verdict(
    tmp_path: Path, monkeypatch,
):
    # The review's own ending for T1's replies, identical with and without
    # the change: only the admission downstream of it differs.
    run = _run(tmp_path, monkeypatch, _t1_responses(tail=[
        _implementation_response(),
        _implementation_response(),
        _judge_proceed(),
    ]), named=_SIBLINGS)
    manifest = run.manifest()
    errors = _expected_errors([_ROUTED])
    refusal = "Rubric-specific response contract failed: " + "; ".join(errors)
    assert manifest["terminal_reason"] == "retries_exhausted"
    assert [item["validation_error"] for item in manifest["attempts"]] == (
        [refusal] * _ASKS
    )
    (verdict,) = run.entailment_verdicts()
    assert verdict.decision == "inconclusive"
    assert [finding.id for finding in verdict.findings] == [
        "rubric_contract_failure"
    ]
    assert verdict.findings[0].evidence[0].excerpt == "; ".join(errors)[:2000]
    assert verdict.reasoning == refusal
    assert verdict.coverage.complete is False
    assert tuple(verdict.coverage.omissions) == errors


def test_pin_form_error_on_a_sibling_in_the_last_reply_fails_closed(
    tmp_path: Path, monkeypatch,
):
    responses = _t1_responses(tail=[])
    last = json.loads(responses[-1])
    for finding in last["findings"]:
        if finding["id"] == "race_a":
            finding["evidence"][1]["location"] = "requirement:source-fix:9"
    responses[-1] = json.dumps(last)
    run = _run(tmp_path, monkeypatch, responses)

    assert run.manifest()["terminal_reason"] == "retries_exhausted"
    _assert_whole_round_fail_closed(
        run,
        errors=_contract_failure_gate_errors([*_SIBLINGS, _ROUTED]),
        repairs=[_route_exact(_ROUTED, "additive")],
        admissions=[],
    )


@pytest.mark.parametrize("routed_too", [True, False])
def test_pin_inconclusive_compatible_point_fails_closed(
    tmp_path: Path, monkeypatch, routed_too: bool,
):
    relations = {"race_a": "inconclusive", "race_b": "entailed"}
    if routed_too:
        relations[_ROUTED] = "inconclusive"
    responses = [
        _breaker_with_attacks("race_a", "race_b", *(
            (_ROUTED,) if routed_too else ()
        )),
        _authority({
            "race_a": "compatible",
            "race_b": "compatible",
            **({_ROUTED: "additive"} if routed_too else {}),
        }),
        *[_entailment_response(relations) for _ in range(_ASKS)],
    ]
    run = _run(tmp_path, monkeypatch, responses)

    assert run.manifest()["terminal_reason"] == "retries_exhausted"
    _assert_whole_round_fail_closed(
        run,
        errors=_contract_failure_gate_errors(
            ["race_a", "race_b", *((_ROUTED,) if routed_too else ())]
        ),
        repairs=[_route_exact(_ROUTED, "additive")] if routed_too else [],
        admissions=[],
    )


def test_pin_second_route_inconclusive_point_fails_closed(
    tmp_path: Path, monkeypatch,
):
    responses = [
        _breaker_with_attacks("race_a", "race_b"),
        _authority({"race_a": "inconclusive", "race_b": "inconclusive"}),
        *[
            _entailment_response({"race_a": "inconclusive", "race_b": "entailed"})
            for _ in range(_ASKS)
        ],
    ]
    run = _run(tmp_path, monkeypatch, responses)

    assert run.manifest()["terminal_reason"] == "retries_exhausted"
    _assert_whole_round_fail_closed(
        run,
        errors=_contract_failure_gate_errors(["race_a", "race_b"]),
        repairs=[_route_semantic("race_a"), _route_semantic("race_b")],
        admissions=[],
    )


def test_pin_last_reply_omitting_a_raised_id_fails_closed(
    tmp_path: Path, monkeypatch,
):
    responses = _t1_responses(tail=[])
    responses[-1] = _entailment_response(
        {"race_a": "entailed", "race_b": "entailed", _ROUTED: "inconclusive"}
    )
    run = _run(tmp_path, monkeypatch, responses)

    assert run.manifest()["terminal_reason"] == "retries_exhausted"
    _assert_whole_round_fail_closed(
        run,
        errors=_contract_failure_gate_errors([*_SIBLINGS, _ROUTED]),
        repairs=[_route_exact(_ROUTED, "additive")],
        admissions=[],
    )


# The structural admission records of T1's four points, before entailment.
_T1_STRUCTURAL_ADMISSIONS = [
    (_ROUTED, "exact_root_recheck_routed", None),
    *[(attack_id, "compatible", None) for attack_id in _SIBLINGS],
]


def test_pin_malformed_last_reply_fails_closed(tmp_path: Path, monkeypatch):
    responses = _t1_responses(tail=[])
    responses[-1] = json.dumps({"schema_version": "assay.review.v2"})
    run = _run(tmp_path, monkeypatch, responses)

    assert _authority_fields(run) == (
        _contract_failure_gate_errors(
            [*_SIBLINGS, _ROUTED], failure_id="schema_failure",
        ),
        [_route_exact(_ROUTED, "additive")],
        [],
    )

    assert _MARKER not in run.summary
    assert all(_MARKER not in item for item in run.summary["rounds"])
    assert run.round["admitted_findings"] == 0
    assert run.rc == 3
    assert run.round["skip_reason"] == "authority_inconclusive"
    assert not any(
        _TEST_AUTHOR in call.user or _DEFENDER in call.user
        for call in run.calls
    )


def test_pin_budget_stop_during_the_reasks_has_no_fallback(
    tmp_path: Path, monkeypatch,
):
    run = _run(
        tmp_path, monkeypatch, _t1_responses(tail=[]),
        extra_args=("--budget-usd", "0.06"),
    )

    assert run.summary["status"] == "budget_exhausted"
    assert _authority_fields(run) == (
        _contract_failure_gate_errors([*_SIBLINGS, _ROUTED]),
        [_route_exact(_ROUTED, "additive")],
        [],
    )
    assert _MARKER not in run.summary
    assert all(_MARKER not in item for item in run.summary["rounds"])
    assert run.round["admitted_findings"] == 0
    assert not any(
        _TEST_AUTHOR in call.user or _DEFENDER in call.user
        for call in run.calls
    )


@pytest.mark.parametrize("ending", ["transport", "output_limit"])
def test_pin_transport_or_output_limit_ending_has_no_fallback(
    tmp_path: Path, monkeypatch, ending: str,
):
    from .test_workflows_breach_output_limit import (
        _CUT,
        _TRANSPORT,
        _OpenWeightScriptedBackend,
    )

    siblings = {attack_id: "entailed" for attack_id in _SIBLINGS}
    responses = _t1_responses(tail=[])[:3]
    responses[2] = _mixed_entailment(siblings)
    responses += [_TRANSPORT] if ending == "transport" else [_CUT, _CUT]
    run = _run(
        tmp_path, monkeypatch, responses,
        extra_args=("--response-retry-budget", "2"),
        backend_cls=_OpenWeightScriptedBackend,
    )

    assert run.rc == 3
    assert _MARKER not in run.summary
    assert _MARKER not in run.round
    assert run.round["skip_reason"] == "authority_inconclusive"
    assert run.round["admitted_findings"] == 0
    if ending == "transport":
        assert run.summary["status"] == "inconclusive_transport_failed"
        ending_error = "attack-entailment transport failure"
    else:
        assert run.summary["status"] == "inconclusive_authority"
        assert run.round["round_cause"] == "output_limit"
        ending_error = "attack-entailment output limit (finish_reason=length)"
    assert _authority_fields(run) == (
        [ending_error],
        [_route_exact(_ROUTED, "additive")],
        _T1_STRUCTURAL_ADMISSIONS,
    )


def test_pin_all_filtered_round_is_unchanged(tmp_path: Path, monkeypatch):
    responses = [
        _breaker_with_attacks("race_a", "issue_only"),
        _authority_response(
            {"race_a": "compatible", "issue_only": "unsupported"},
            location_overrides={"issue_only": "issue"},
            excerpt_overrides={"issue_only": _AUTHORITY_ISSUE},
        ),
        _entailment_response({"race_a": "not_entailed"}),
    ]
    run = _run(tmp_path, monkeypatch, responses)

    assert run.rc == 0
    assert run.summary["status"] == "no_attacks"
    assert _MARKER not in run.summary
    assert set(run.round) == _BASE_ROUND_KEYS
    assert run.round["admitted_findings"] == 0
    assert run.round["defender_classification"] == "not_run"
    assert run.round["skip_reason"] is None
    assert _authority_fields(run) == (
        [],
        [],
        [
            ("issue_only", "unsupported", None),
            ("race_a", "compatible", "not_entailed"),
        ],
    )
    assert not any(
        _TEST_AUTHOR in call.user or _DEFENDER in call.user
        for call in run.calls
    )


# ----------------------------------------------------------------------
# T8: no figure moves (pins)
# ----------------------------------------------------------------------


def test_pin_no_figure_moves():
    from assay.primitives.review import MAX_CHUNK_RESPONSE_RETRY_BUDGET

    from crucible.rubrics import contract
    from crucible.workflows import breach

    assert MAX_CHUNK_RESPONSE_RETRY_BUDGET == 8
    assert breach._DEFAULT_BREACH_RESPONSE_RETRY_BUDGET == 8
    assert contract(
        "breach_attack_entailment"
    ).semantic_inconclusive_requires_response_repair is True
    rubric = Path(breach.__file__).resolve().parents[1] / "rubrics" / (
        "breach_attack_entailment.yaml"
    )
    assert hashlib.sha256(rubric.read_bytes()).hexdigest() == (
        "d9d33e225ceb220824aa28fbe0e9090cf48916ac0c03a60a4af72b40c2d90be6"
    )


def test_pin_rubric_clause_format_matches_the_rubric_validator():
    from crucible.rubrics import validate_verdict_contract

    from .test_breach_attack_entailment import (
        LOOKUP_ATTACK,
        MARKER_ATTACK,
        _entailment_artifact_text,
        _entailment_verdict,
        _structural_admission,
    )

    findings, structural = _structural_admission((MARKER_ATTACK, LOOKUP_ATTACK))
    candidate = _entailment_verdict({
        MARKER_ATTACK: "entailed", LOOKUP_ATTACK: "inconclusive",
    })
    errors = validate_verdict_contract(
        "breach_attack_entailment",
        candidate,
        current_artifact=_entailment_artifact_text(findings, structural),
    )
    assert errors == (_RUBRIC_CLAUSE.format(ids=[LOOKUP_ATTACK]),)


# ----------------------------------------------------------------------
# T10: the trigger is an exact list (unit, red on the base)
# ----------------------------------------------------------------------


def _routed_record(attack_id: str, structural_record) -> dict:
    return {
        **structural_record(attack_id),
        "classification": "exact_root_recheck_routed",
        "original_authority_relation": "additive",
    }


def _route_repair(attack_id: str) -> dict:
    return {
        "operation": "route_exact_root_recheck_to_entailment",
        "attack_id": attack_id,
        "before": "additive",
        "after": "exact_root_recheck_routed",
        "basis": "validated_complete_unambiguous_exact_current_root_binding",
    }


def _trigger_case(*, decision: str | None = None, second_route=False):
    from crucible.rubrics import validate_verdict_contract
    from crucible.workflows.breach import (
        _AttackAdmissionOutcome,
        _attack_entailment_response_contract_errors,
    )

    from .test_breach_attack_entailment import (
        LOOKUP_ATTACK,
        MARKER_ATTACK,
        _entailment_artifact_text,
        _entailment_verdict,
        _structural_admission,
        _structural_record,
    )

    findings, plain = _structural_admission((MARKER_ATTACK, LOOKUP_ATTACK))
    routed_record = _routed_record(LOOKUP_ATTACK, _structural_record)
    if second_route:
        routed_record = {
            **routed_record,
            "classification": "semantic_uncertainty_routed",
            "original_authority_relation": "inconclusive",
        }
    structural = _AttackAdmissionOutcome(
        status="admitted",
        admitted_findings=findings,
        records=(
            {**plain.records[0], "original_authority_relation": "compatible"},
            routed_record,
        ),
        repairs=(_route_repair(LOOKUP_ATTACK),),
    )
    candidate = _entailment_verdict({
        MARKER_ATTACK: "entailed", LOOKUP_ATTACK: "inconclusive",
    })
    if decision is not None:
        candidate = dataclasses.replace(candidate, decision=decision)
    artifact_text = _entailment_artifact_text(findings, structural)
    recorded = tuple(dict.fromkeys((
        *validate_verdict_contract(
            "breach_attack_entailment", candidate,
            current_artifact=artifact_text,
        ),
        *_attack_entailment_response_contract_errors(
            breaker_findings=findings,
            structural_admission=structural,
            verdict=candidate,
        ),
    )))
    return findings, structural, candidate, artifact_text, recorded


def _trigger(findings, structural, candidate, artifact_text, recorded):
    from crucible.workflows.breach import (
        _routed_recheck_inconclusive_ids,
        _validate_attack_entailment_verdict,
    )

    # Today's gate over the same last attempt: whole-round fail closed.
    assert _validate_attack_entailment_verdict(
        breaker_findings=findings,
        structural_admission=structural,
        verdict=candidate,
    ).status == "inconclusive"
    return _routed_recheck_inconclusive_ids(
        breaker_findings=findings,
        structural_admission=structural,
        candidate=candidate,
        recorded_errors=recorded,
        artifact_text=artifact_text,
    )


def test_exact_three_part_list_triggers_the_fallback():
    from .test_breach_attack_entailment import LOOKUP_ATTACK

    case = _trigger_case()
    recorded = case[-1]
    assert len(recorded) == 1 + 1 + _LEDGER_LINES_PER_POINT
    assert recorded[0] == _RUBRIC_CLAUSE.format(ids=[LOOKUP_ATTACK])
    assert recorded[1] == (
        f"attack {LOOKUP_ATTACK!r} semantic entailment was inconclusive"
    )
    assert all(line.startswith("REPAIR LEDGER") for line in recorded[2:])
    assert _trigger(*case) == (LOOKUP_ATTACK,)


def _variants() -> dict[str, tuple[str, ...]]:
    from crucible.workflows.breach import _attack_entailment_repair_ledger

    from .test_breach_attack_entailment import LOOKUP_ATTACK, MARKER_ATTACK

    findings, structural, _, _, recorded = _trigger_case()
    sibling_ledger = _attack_entailment_repair_ledger(
        breaker_findings=findings,
        structural_admission=structural,
        implicated={MARKER_ATTACK},
    )
    return {
        "extra_sibling_ledger_line": (*recorded, sibling_ledger[0]),
        "missing_ledger_line": recorded[:-1],
        "clause_names_one_id_more": (
            _RUBRIC_CLAUSE.format(
                ids=sorted([LOOKUP_ATTACK, MARKER_ATTACK], key=repr)
            ),
            *recorded[1:],
        ),
        "validator_line_with_added_text": (
            recorded[0], recorded[1] + " (retry)", *recorded[2:],
        ),
        "clause_with_a_prefix": ("note: " + recorded[0], *recorded[1:]),
        "clause_with_a_suffix": (recorded[0] + ".", *recorded[1:]),
        "reordered": (recorded[1], recorded[0], *recorded[2:]),
    }


@pytest.mark.parametrize("name", [
    "extra_sibling_ledger_line",
    "missing_ledger_line",
    "clause_names_one_id_more",
    "validator_line_with_added_text",
    "clause_with_a_prefix",
    "clause_with_a_suffix",
    "reordered",
])
def test_a_list_other_than_the_exact_clause_does_not_trigger(name: str):
    findings, structural, candidate, artifact_text, _ = _trigger_case()
    recorded = _variants()[name]
    assert _trigger(findings, structural, candidate, artifact_text, recorded) is None


def test_a_decision_scalar_line_does_not_trigger():
    case = _trigger_case(decision="pass")
    assert any("decision/classification mismatch" in line for line in case[-1])
    assert _trigger(*case) is None


def test_a_second_route_point_does_not_trigger_beside_an_exact_route():
    case = _trigger_case(second_route=True)
    assert _trigger(*case) is None


# ----------------------------------------------------------------------
# T9: the marker reaches the tier summary's phase_3_breach rounds unchanged
# ----------------------------------------------------------------------


# One real breach round with every re-ask, then one tier run: allow longer
# than the default per-test limit.
@pytest.mark.timeout(300)
@pytest.mark.parametrize("shape", ["fallback", "all_fallback"])
def test_marker_reaches_the_tier_summary_rounds_unchanged(
    tmp_path: Path, monkeypatch, shape: str,
):
    from assay.corpus.runs import RunResult
    from assay.corpus.store import Corpus

    from crucible.workflows._run import open_run_with_capture

    from .test_workflows_tier_budget_terminal import (
        _run_tier,
        _tier_documents,
    )
    from .test_workflows_tier_budget_terminal import _setup as _tier_setup

    breach_dir = tmp_path / "breach"
    breach_dir.mkdir()
    with pytest.MonkeyPatch.context() as breach_patch:
        if shape == "fallback":
            child = _run(
                breach_dir, breach_patch, _t1_responses(), named=_SIBLINGS,
            )
        else:
            child = _run(breach_dir, breach_patch, _all_fallback_responses())
    expected_status = "proceed" if shape == "fallback" else "no_attacks"
    assert child.summary["status"] == expected_status
    child_rounds = child.summary["rounds"]
    assert child_rounds[0][_MARKER]["fallback_count"] == 1
    child_costs = child.summary["costs"]

    tier_dir = tmp_path / "tier"
    tier_dir.mkdir()
    repo, spec_dir, _backend = _tier_setup(tier_dir, monkeypatch)

    def _child_breach(
        argv: list[str], *, fresh_lineage: bool, development_budget_ledger,
    ) -> int:
        child_corpus = Corpus(Path(argv[argv.index("--spec") + 1]))
        with open_run_with_capture(child_corpus, "breach") as handle:
            handle.write_summary({
                "status": child.summary["status"],
                "spent_usd": child_costs["total_usd"],
                "costs": {
                    "total_usd": child_costs["total_usd"],
                    "total_input_tokens": child_costs["total_input_tokens"],
                    "total_output_tokens": child_costs["total_output_tokens"],
                },
                "rounds": child_rounds,
            })
            handle.finalize(RunResult(
                status=child.summary["status"],
                cost_usd=child_costs["total_usd"],
            ))
        return child.rc

    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main", _child_breach,
    )
    _run_tier(repo, spec_dir, budget_usd=5.0)
    summary, _result = _tier_documents(spec_dir)
    phase = summary["phase_3_breach"]
    assert phase["status"] == expected_status
    assert phase["status"] != "partially_admitted"
    assert phase["rounds"] == child_rounds
    assert phase["rounds"][0][_MARKER] == {
        "admission_status": "partially_admitted",
        "fallback_count": 1,
    }
