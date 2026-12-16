# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tier: a breach whose one round admitted attacks that the lane all skipped
for safety, none of which ran, ends ``not_attacked_safety_exempt``.

The tier completes marked not attacked under its own cause, goes on to its
unchanged reviews and final gates on its pre-breach bytes, and shows the
exempt attacks to its completeness review. Every other breach keeps today's
halt. The breach child and the gates are deterministic fakes; fixture names
are made up.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
from types import SimpleNamespace

import pytest

from crucible.workflows import _outcome
from crucible.workflows import tier as tier_mod

from .test_workflows_tier_final_binding import (
    _AlwaysRejectReviewBackend,
    _install_successful_final_gate,
    _run_tier,
    _setup,
)
from .test_workflows_tier_unobserved import (
    _NOT_ATTACKED_RECORD,
    _assert_halted,
    _cut_summary,
    _cut_tier_run,
    _install_cut_breach,
)

STATUS = "not_attacked_safety_exempt"
CAUSE = "all_admitted_safety_exempt"
HEADING = "## ADMITTED ATTACKS NOT EXECUTED (SAFETY SKIP)"
_DIGEST = hashlib.sha256(b"a made-up requirement").hexdigest()
_BOUND = {
    "slice_id": "s_alpha",
    "requirement_index": 0,
    "requirement_sha256": _DIGEST,
}


def _row(attack_id: str, **overrides) -> dict:
    row = {
        "attack_id": attack_id,
        "pre_fix": {"status": "not_observed"},
        "post_fix": {"status": "not_observed"},
        "admitted_not_observed": {"reason_kind": "safety_skip", "lane": "python"},
    }
    row.update(overrides)
    return row


def _round(*ids: str, **overrides) -> dict:
    record = {
        "round": 0,
        "breaker_findings": len(ids),
        "admitted_findings": len(ids),
        "attack_ledger": [_row(aid) for aid in ids],
        "observation_failure": None,
        "accounting_debt": [],
        "sdk_transport_failure": False,
        "skip_reason": None,
        "defender_classification": "success_pre_fix_no_attack_failed",
        "defender_files_modified": [],
    }
    record.update(overrides)
    return record


def _breach_record(attack_id: str, severity: str = "High", **overrides) -> dict:
    record = {
        "schema_version": "crucible.breach.safety-exempt-not-attacked.v1",
        "attack_id": attack_id,
        "test_id": f"test_{attack_id}",
        "tier_id": "t0",
        "round": 0,
        "bound_requirements": [dict(_BOUND)],
        "reason_kind": "safety_skip",
        "reason_text": "SAFETY: made-up reason",
        "lane": "python",
        "test_file": "tests/test_attack_made_up.py",
        "pre_fix_line": f"tests/test_attack_made_up.py::test_{attack_id}",
        "post_fix_line": f"tests/test_attack_made_up.py::test_{attack_id}",
        "stripped": False,
        "severity": severity,
    }
    record.update(overrides)
    return record


def _exempt_summary(**overrides) -> dict:
    summary = {
        "status": STATUS,
        "spent_usd": 0.0,
        "costs": {"total_usd": 0.0},
        "implementation_refs": [],
        "rounds_run": 1,
        "transport_failure_rounds": 0,
        "rounds": [_round("quota_probe", "lattice_spill")],
        "test_file": None,
        "safety_exempt_not_attacked": [
            _breach_record("lattice_spill", "Low"),
            _breach_record("quota_probe", "Critical"),
        ],
        "safety_exempt_not_attacked_count": 2,
        "safety_exempt_not_attacked_severities": {"Critical": 1, "Low": 1},
        "safety_exempt_judge_decision": "inconclusive",
    }
    summary.update(overrides)
    return summary


_TIER_RECORD = {
    "schema": "crucible.tier.not-attacked-safety-exempt.v1",
    "cause": CAUSE,
    "breach_status": STATUS,
    "round": 0,
    "judge_decision": "inconclusive",
    "exempt_attack_count": 2,
    "exempt_attack_severities": {"Critical": 1, "Low": 1},
    "exempt_attacks": [
        {"attack_id": "lattice_spill", "severity": "Low",
         "bound_requirements": [dict(_BOUND)]},
        {"attack_id": "quota_probe", "severity": "Critical",
         "bound_requirements": [dict(_BOUND)]},
    ],
}


def _exempt_run(tmp_path, monkeypatch, summary=None, **child):
    child.setdefault("status", STATUS)
    return _cut_tier_run(
        tmp_path, monkeypatch,
        summary=_exempt_summary() if summary is None else summary,
        **child,
    )


def test_tier_with_an_all_exempt_round_continues_marked_not_attacked(
    tmp_path, monkeypatch,
):
    """(Before this change: ``breach_inconclusive``, a halt before the
    reviews and the final gates.)"""

    rc, summary, events, gates = _exempt_run(tmp_path, monkeypatch)

    assert rc == 0
    assert summary["status"] == "complete"
    assert summary["attack_phase"] == "not_attacked"
    breach = summary["phase_3_breach"]
    assert breach["status"] == STATUS
    assert breach["terminal_class"] == "inconclusive"
    assert breach["exit_code"] == 3
    assert breach["reason"] == "not_attacked"
    assert breach["not_attacked"] == _TIER_RECORD
    assert summary["safety_exempt_not_attacked_count"] == 2
    assert summary["safety_exempt_not_attacked_severities"] == {
        "Critical": 1, "Low": 1,
    }
    assert {"phase": 3, "attack_phase": "not_attacked", "cause": CAUSE} in events
    # The tier went on to its post-breach recapture and its unchanged final
    # gates, on its pre-breach bytes.
    assert any(e.get("phase") == "post_breach_recapture" for e in events)
    assert len(gates) == 2
    for key in (
        "admitted_not_observed_count", "adversarial_observation",
        "attack_deferral", "owed_attacks",
    ):
        assert key not in summary


def test_the_mark_is_written_before_the_tier_goes_on(tmp_path, monkeypatch):
    def _lost(_summary):
        raise RuntimeError("tier process lost after the exit")

    monkeypatch.setattr(tier_mod, "_admitted_not_observed_records", _lost)
    with pytest.raises(RuntimeError, match="tier process lost"):
        _exempt_run(tmp_path, monkeypatch)

    corpus_runs = sorted(
        (tmp_path / "repo").parent.rglob("runs/*tier*/summary.json")
    )
    kept = json.loads(corpus_runs[-1].read_text())["partial_summary"]
    assert kept["attack_phase"] == "not_attacked"
    assert kept["phase_3_breach"]["not_attacked"] == _TIER_RECORD
    assert kept["safety_exempt_not_attacked_count"] == 2


def _kwargs(**changes) -> dict:
    arguments = {
        "breach_error": None,
        "breach_rc": 3,
        "typed_breach": SimpleNamespace(
            terminal_class=_outcome.TerminalClass.INCONCLUSIVE,
            detail_status=STATUS,
        ),
        "child_status": STATUS,
        "breach_summary": _exempt_summary(),
        "admitted_breach_attack_ids": (),
        "breach_accounting_debt": set(),
        "owed_attacks": (),
        "deferred_to_breach": False,
        "attack_deferral_accepted": False,
    }
    arguments.update(changes)
    return arguments


def _with_round(**overrides) -> dict:
    return _exempt_summary(rounds=[_round("quota_probe", "lattice_spill",
                                          **overrides)])


def _with_rows(*rows) -> dict:
    return _exempt_summary(rounds=[_round(
        "quota_probe", "lattice_spill", attack_ledger=list(rows),
    )])


_REFUSALS = [
    ({"breach_error": RuntimeError("lost")}, "breach_error"),
    ({"breach_rc": 0}, "breach_rc"),
    ({"breach_rc": True}, "breach_rc"),
    ({"typed_breach": None}, "typed_breach"),
    ({"typed_breach": SimpleNamespace(
        terminal_class=_outcome.TerminalClass.PERMANENT_FAILURE,
        detail_status=STATUS)}, "typed_breach"),
    ({"typed_breach": SimpleNamespace(
        terminal_class=_outcome.TerminalClass.INCONCLUSIVE,
        detail_status="inconclusive_judge")}, "typed_breach"),
    ({"child_status": "inconclusive_judge"}, "child_status"),
    ({"breach_summary": None}, "summary_status"),
    ({"breach_summary": _exempt_summary(status="inconclusive_judge")},
     "summary_status"),
    ({"breach_summary": _exempt_summary(rounds_run=2)}, "rounds_run"),
    ({"breach_summary": _exempt_summary(transport_failure_rounds=1)},
     "transport_failure_rounds"),
    ({"breach_summary": _exempt_summary(owed_attacks=[])},
     "refusing_summary_key"),
    ({"breach_summary": _exempt_summary(attack_deferral={})},
     "refusing_summary_key"),
    ({"breach_summary": _exempt_summary(attack_deferral_discarded={})},
     "refusing_summary_key"),
    ({"breach_summary": _exempt_summary(transport_reask_count=1)},
     "refusing_summary_key"),
    ({"breach_summary": _exempt_summary(admitted_not_observed_count=1)},
     "refusing_summary_key"),
    ({"breach_summary": _exempt_summary(absent_code_count=1)},
     "refusing_summary_key"),
    ({"admitted_breach_attack_ids": ("quota_probe",)},
     "admitted_breach_attack_ids"),
    ({"breach_accounting_debt": {"cost_complete"}}, "accounting_debt"),
    ({"owed_attacks": ({"attack_id": "quota_probe"},)}, "owed_attack"),
    ({"deferred_to_breach": True}, "deferred_to_breach"),
    ({"attack_deferral_accepted": True}, "attack_deferral_accepted"),
    ({"breach_summary": _exempt_summary(rounds=[])}, "rounds"),
    ({"breach_summary": _exempt_summary(rounds=[
        _round("quota_probe"), _round("lattice_spill"),
    ])}, "rounds"),
    ({"breach_summary": _with_round(round=1)}, "round_fields"),
    ({"breach_summary": _with_round(skip_reason="observation_failure")},
     "round_fields"),
    ({"breach_summary": _with_round(sdk_transport_failure=True)},
     "round_fields"),
    ({"breach_summary": _with_round(transport_reask={})}, "round_fields"),
    ({"breach_summary": _with_round(accounting_debt=["cost_complete"])},
     "round_fields"),
    ({"breach_summary": _with_round(observation_failure={"kind": "x"})},
     "round_fields"),
    ({"breach_summary": _with_round(defender_classification="success")},
     "round_fields"),
    ({"breach_summary": _with_round(defender_files_modified=["a.py"])},
     "round_fields"),
    ({"breach_summary": _with_round(attack_deferral={})}, "round_fields"),
    ({"breach_summary": _with_rows()}, "ledger"),
    ({"breach_summary": _with_rows(
        _row("quota_probe"),
        _row("lattice_spill", post_fix={"status": "passed"}),
    )}, "ledger"),
    ({"breach_summary": _with_rows(
        _row("quota_probe"),
        _row("lattice_spill", pre_fix={"status": "runner_error"}),
    )}, "ledger"),
    ({"breach_summary": _with_rows(
        _row("quota_probe"),
        {"attack_id": "lattice_spill",
         "pre_fix": {"status": "not_observed"},
         "post_fix": {"status": "not_observed"}},
    )}, "ledger"),
    ({"breach_summary": _with_round(admitted_findings=3)}, "ledger"),
    ({"breach_summary": _exempt_summary(safety_exempt_not_attacked=[])},
     "records"),
    ({"breach_summary": _exempt_summary(safety_exempt_not_attacked=[
        _breach_record("lattice_spill", "Low"),
        _breach_record("quota_probe", "Severe"),
    ])}, "records"),
    ({"breach_summary": _exempt_summary(safety_exempt_not_attacked=[
        _breach_record("lattice_spill", "Low"),
        _breach_record("quota_probe", "Critical", stripped=True),
    ])}, "records"),
    ({"breach_summary": _exempt_summary(safety_exempt_not_attacked=[
        _breach_record("lattice_spill", "Low"),
        _breach_record("quota_probe", "Critical", bound_requirements=[]),
    ])}, "records"),
    ({"breach_summary": _exempt_summary(safety_exempt_not_attacked=[
        _breach_record("lattice_spill", "Low"),
        _breach_record(
            "quota_probe", "Critical",
            schema_version="crucible.breach.admitted-not-observed.v1",
        ),
    ])}, "records"),
    ({"breach_summary": _exempt_summary(safety_exempt_not_attacked=[
        _breach_record("lattice_spill", "Low"),
        _breach_record("ember_drift", "Critical"),
    ])}, "records_not_marked_rows"),
    ({"breach_summary": _exempt_summary(safety_exempt_not_attacked=[
        _breach_record("lattice_spill", "Low"),
        _breach_record("lattice_spill", "Critical"),
    ])}, "records_not_marked_rows"),
    ({"breach_summary": _exempt_summary(safety_exempt_not_attacked_count=3)},
     "count"),
    ({"breach_summary": _exempt_summary(safety_exempt_not_attacked_count=True)},
     "count"),
    ({"breach_summary": _exempt_summary(
        safety_exempt_not_attacked_severities={"Critical": 2})},
     "severities"),
    ({"breach_summary": _exempt_summary(
        safety_exempt_not_attacked_severities={"Low": 1, "Critical": 1})},
     "severities"),
    ({"breach_summary": _exempt_summary(safety_exempt_judge_decision="revise")},
     "judge_decision"),
]


@pytest.mark.parametrize(
    ("changes", "clause"), _REFUSALS,
    ids=[f"{i}-{clause}" for i, (_c, clause) in enumerate(_REFUSALS)],
)
def test_exempt_record_needs_every_tier_condition(changes, clause):
    arguments = _kwargs(**copy.deepcopy(changes))
    assert tier_mod._breach_safety_exempt_not_attacked_refusal(
        **arguments,
    ) == clause
    assert tier_mod._breach_safety_exempt_not_attacked_record(
        **arguments,
    ) is None


def test_exempt_record_when_every_condition_holds():
    assert tier_mod._breach_safety_exempt_not_attacked_refusal(
        **_kwargs(),
    ) is None
    assert tier_mod._breach_safety_exempt_not_attacked_record(
        **_kwargs(),
    ) == _TIER_RECORD
    passed = tier_mod._breach_safety_exempt_not_attacked_record(**_kwargs(
        breach_summary=_exempt_summary(safety_exempt_judge_decision="pass"),
    ))
    assert passed["judge_decision"] == "pass"


@pytest.mark.parametrize(
    ("changes", "clause"),
    [
        ({"deferred_to_breach": True}, "deferred_to_breach"),
        ({"attack_deferral_accepted": True}, "attack_deferral_accepted"),
        ({"breach_summary": _exempt_summary(attack_deferral={
            "attack_id": "quota_probe"})}, "refusing_summary_key"),
        ({"owed_attacks": ({"attack_id": "quota_probe",
                            "source_tier_id": "t_zero"},)}, "owed_attack"),
    ],
    ids=["deferred_seed", "accepted_deferral", "deferral_proposal", "owed"],
)
def test_accepted_deferral_or_deferred_seed_refuses_the_tier_record(
    changes, clause,
):
    assert tier_mod._breach_safety_exempt_not_attacked_refusal(
        **_kwargs(**changes),
    ) == clause


def test_the_two_exits_do_not_cross():
    """The Breaker-cut record never accepts the new status, and the new
    record never accepts the Breaker cut."""

    assert tier_mod._breach_not_attacked_record(**_kwargs()) is None
    cut = _kwargs(
        typed_breach=SimpleNamespace(
            terminal_class=_outcome.TerminalClass.INCONCLUSIVE,
            detail_status="inconclusive_breaker",
        ),
        child_status="inconclusive_breaker",
        breach_summary=_cut_summary(),
    )
    assert tier_mod._breach_not_attacked_record(**cut) == _NOT_ATTACKED_RECORD
    assert tier_mod._breach_safety_exempt_not_attacked_refusal(**cut) == (
        "typed_breach"
    )


@pytest.mark.parametrize(
    "summary",
    [
        _exempt_summary(
            admitted_not_observed=[_breach_record("quota_probe")],
            admitted_not_observed_count=1,
            adversarial_observation="partially_observed",
        ),
        _exempt_summary(rounds_run=2),
        _with_rows(
            _row("quota_probe"),
            _row("lattice_spill", post_fix={"status": "passed"}),
        ),
        _exempt_summary(safety_exempt_not_attacked_count=3),
        _exempt_summary(owed_attacks=[{"attack_id": "quota_probe"}]),
    ],
    ids=["unobserved_keys", "two_rounds", "executed_row", "count", "owed"],
)
def test_forged_exempt_summaries_halt_as_today(tmp_path, monkeypatch, summary):
    rc, tier_summary, events, gates = _exempt_run(
        tmp_path, monkeypatch, summary=summary,
    )

    _assert_halted(rc, tier_summary, events, gates)
    assert "safety_exempt_not_attacked_count" not in tier_summary


def test_new_status_with_rc_other_than_three_halts(tmp_path, monkeypatch):
    rc, summary, events, gates = _exempt_run(tmp_path, monkeypatch, rc=1)

    _assert_halted(rc, summary, events, gates)


def test_unexecuted_attacks_are_read_only_from_this_cause():
    assert tier_mod._tier_unexecuted_attacks({}) == ()
    assert tier_mod._tier_unexecuted_attacks({
        "phase_3_breach": {"not_attacked": dict(_NOT_ATTACKED_RECORD)},
    }) == ()
    assert tier_mod._tier_unexecuted_attacks({
        "phase_3_breach": {"not_attacked": copy.deepcopy(_TIER_RECORD)},
    }) == tuple(_TIER_RECORD["exempt_attacks"])


# ----------------------------------------------------------------------
# The completeness review receives the unexecuted attacks
# ----------------------------------------------------------------------


class _RecordingRejectBackend(_AlwaysRejectReviewBackend):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.review_prompts: list[str] = []

    def invoke(self, invocation):
        if "assay.review.v2" in (getattr(invocation, "system", "") or ""):
            self.review_prompts.append(getattr(invocation, "user", "") or "")
        return super().invoke(invocation)


def _reviewed_run(tmp_path, monkeypatch, *, summary, status):
    from crucible.common.policies import ReviewPolicy
    from crucible.products.swebench.spec_synthesis import SWEBENCH_BREACH_POLICY

    repo, corpus, tier, _slice = _setup(tmp_path)
    backend = _RecordingRejectBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_cut_breach(monkeypatch, corpus, summary=summary, status=status)
    gates = _install_successful_final_gate(monkeypatch)
    rc = _run_tier(
        repo, corpus, tier, skip_build=True, skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",), retry_budget=0,
        ),
        breach_policy=SWEBENCH_BREACH_POLICY,
    )
    run_dir = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    tier_summary = json.loads((run_dir / "summary.json").read_text())
    return rc, tier_summary, backend, gates


def test_completeness_review_receives_the_unexecuted_attacks_only_on_this_cause(
    tmp_path, monkeypatch,
):
    (tmp_path / "exempt").mkdir()
    (tmp_path / "cut").mkdir()
    rc, summary, backend, gates = _reviewed_run(
        tmp_path / "exempt", monkeypatch,
        summary=_exempt_summary(), status=STATUS,
    )
    assert rc != 0
    assert summary["status"] == "review_failed"
    assert summary["attack_phase"] == "not_attacked"
    assert gates == []
    assert backend.review_prompts
    for prompt in backend.review_prompts:
        assert prompt.count(HEADING) == 1
        # The artifact may reach the reviewer quoted inside its packet.
        assert "quota_probe" in prompt and "lattice_spill" in prompt
        assert "Critical" in prompt
        assert _DIGEST in prompt
        assert "crucible.tier-unexecuted-attacks.v1" in prompt
        # Only the id, severity and bound requirements of each attack.
        assert "SAFETY: made-up reason" not in prompt
        assert "test_attack_made_up" not in prompt

    rc, summary, backend, _gates = _reviewed_run(
        tmp_path / "cut", monkeypatch,
        summary=_cut_summary(), status="inconclusive_breaker",
    )
    assert summary["attack_phase"] == "not_attacked"
    assert backend.review_prompts
    for prompt in backend.review_prompts:
        assert "NOT EXECUTED" not in prompt
        assert "tier-unexecuted-attacks" not in prompt


def _tier_for_render():
    from assay.types.dag import ImplementationDirective, Slice, Tier

    return Tier(
        tier_id="t_one",
        depends_on=(),
        slices=(Slice(
            id="s_alpha",
            directive=ImplementationDirective(
                slice_id="s_alpha",
                intent="change one file",
                files_in_scope=("a.py",),
                creates_paths=(),
                verify_mode="skip",
                blast_radius={"max_files": 1},
                requirement_refs=("a made-up requirement",),
            ),
        ),),
    )


def _view():
    from crucible.workflows import _review_diff

    review_diff = b"diff --git a/a.py b/a.py\n+own change\n"
    return _review_diff.ReviewDiffView(
        predecessor_state_sha256="sha256:" + "1" * 64,
        predecessor_tree="2" * 40,
        candidate_tree="3" * 40,
        candidate_diff_sha256="4" * 64,
        review_diff=review_diff,
        review_diff_sha256=hashlib.sha256(review_diff).hexdigest(),
    )


@pytest.mark.parametrize(
    "form",
    [
        None,
        tier_mod.REVIEW_VIEW_TWO_SECTIONS,
        tier_mod.REVIEW_VIEW_OWN_CHANGE,
        tier_mod.REVIEW_VIEW_OWN_CHANGE_CHUNKED,
    ],
    ids=["base_relative", "two_sections", "own_change", "own_change_chunked"],
)
def test_the_section_is_kept_whole_in_every_completeness_form(
    monkeypatch, form,
):
    from crucible.workflows import _review_diff

    completeness_asks = {"count": 0}

    def _fits(artifact, context):
        if context is not None:
            return True  # the scope input keeps its first form
        completeness_asks["count"] += 1
        if form == tier_mod.REVIEW_VIEW_TWO_SECTIONS:
            return True
        if form == tier_mod.REVIEW_VIEW_OWN_CHANGE:
            # The two-section input does not fit; the own change does.
            return completeness_asks["count"] % 2 == 0
        return False

    monkeypatch.setattr(_review_diff, "fits_single_review_call", _fits)
    monkeypatch.setattr(
        _review_diff, "fits_chunked_review",
        lambda artifact, context, *, chunk_chars: True,
    )
    attacks = tuple(copy.deepcopy(_TIER_RECORD["exempt_attacks"]))
    common = dict(
        tier=_tier_for_render(),
        candidate_diff=b"diff --git a/a.py b/a.py\n+union\n",
        review_view=None if form is None else _view(),
        verification_evidence=(),
        diff_scope_context={"files_in_scope": "a.py"},
    )
    names = ("diff_scope", "tier_completeness")
    with_section, shown = tier_mod._gating_review_artifacts(
        names, unexecuted_attacks=attacks, **common,
    )
    without, _shown = tier_mod._gating_review_artifacts(names, **common)
    if form is not None:
        assert shown["tier_completeness"]["view"] == form
    text = with_section["tier_completeness"].decode("utf-8")
    assert text.count(HEADING) == 1
    section = text[text.index(HEADING):]
    payload = json.loads(section.split("```json\n", 1)[1].split("\n```", 1)[0])
    assert payload == {
        "schema_version": "crucible.tier-unexecuted-attacks.v1",
        "attacks": _TIER_RECORD["exempt_attacks"],
    }
    # Without the cause the input is exactly today's; the scope input never
    # carries the section.
    assert with_section["diff_scope"] == without["diff_scope"]
    assert HEADING.encode() not in without["tier_completeness"]
    assert with_section["tier_completeness"].startswith(
        without["tier_completeness"]
    )


def test_the_cut_reask_carries_the_section(tmp_path, monkeypatch):
    """A gating completeness review cut twice with no text is asked once
    more; that extra request is shown the same section."""

    from .test_workflows_tier_gating_cut_reask import _run_cut

    attacks = tuple(copy.deepcopy(_TIER_RECORD["exempt_attacks"]))
    monkeypatch.setattr(
        tier_mod, "_tier_unexecuted_attacks", lambda summary: attacks,
    )
    rc, summary, backend = _run_cut(
        tmp_path, monkeypatch,
        script={"tier_completeness": ("cut", "cut", "pass")},
    )

    assert rc == 0, summary.get("status")
    assert backend.requests == ["tier_completeness"] * 3
    assert [row.get("review_cut_reask_of") for row in summary[
        "phase_4_reviews"
    ]] == [None, "review"]
    for _rubric, prompt in backend.review_prompts:
        assert prompt.count(HEADING) == 1
        assert "quota_probe" in prompt and _DIGEST in prompt
    assert backend.review_prompts[2][1] == backend.review_prompts[0][1]


_TIER_PREDICATE_SHA256 = (
    "88ac73a69fa0f1b1e2bafd40321f161e20588e916a70c19b6621ccb8a7c127cf"
)


def test_the_tier_exempt_predicate_is_pinned():
    source = inspect.getsource(
        tier_mod._breach_safety_exempt_not_attacked_refusal
    )
    assert hashlib.sha256(source.encode("utf-8")).hexdigest() == (
        _TIER_PREDICATE_SHA256
    )
