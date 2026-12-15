# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tier: an accepted breach whose admitted attacks were partly accepted
unobserved (a typed SAFETY skip).

The tier validates the breach child's records (fail closed on a malformed
set), carries the count into its summary and goes on past the breach phase
to the post-breach recapture and its unchanged final gate. A fully observed
child adds no key. The breach child and the gates are deterministic fakes.
"""

from __future__ import annotations

import copy
import hashlib

import pytest

from assay import Implementation
from assay.corpus.runs import RunResult
from assay.primitives.implement import capture_workspace_delta

from crucible.workflows import tier as _tier_mod
from crucible.workflows._run import exec_ctx_now, open_run_with_capture
from crucible.workflows.tier import _admitted_not_observed_records

from .test_workflows_tier_final_binding import (
    _UnusedBackend,
    _install_successful_final_gate,
    _run_tier,
    _settle_fake_breach_writer_epoch,
    _setup,
)


_DIGEST = hashlib.sha256(b"the required behavior").hexdigest()


def _record(attack_id: str = "race_b", **overrides) -> dict:
    record = {
        "schema_version": "crucible.breach.admitted-not-observed.v1",
        "attack_id": attack_id,
        "test_id": f"test_{attack_id}",
        "tier_id": "t0",
        "round": 0,
        "bound_requirements": [{
            "slice_id": "plan_slice",
            "requirement_index": 0,
            "requirement_sha256": _DIGEST,
        }],
        "reason_kind": "safety_skip",
        "reason_text": "SAFETY: would remove files outside the sandbox",
        "lane": "python",
        "test_file": "tests/test_breach.py",
        "pre_fix_line": f"tests/test_breach.py::test_{attack_id}",
        "post_fix_line": f"tests/test_breach.py::test_{attack_id}",
        "stripped": True,
    }
    record.update(overrides)
    return record


def _marked(attack_id: str) -> dict:
    return {
        "attack_id": attack_id,
        "post_fix": {"status": "not_observed"},
        "admitted_not_observed": {"reason_kind": "safety_skip", "lane": "python"},
    }


def _summary(**overrides) -> dict:
    summary = {
        "status": "proceed",
        "rounds": [{"attack_ledger": [_marked("race_b")]}],
        "admitted_not_observed": [_record()],
        "admitted_not_observed_count": 1,
        "adversarial_observation": "partially_observed",
        "stripped_admitted_not_observed_tests": 1,
        "all_admitted_not_observed": True,
    }
    summary.update(overrides)
    return summary


def test_valid_records_are_returned():
    assert _admitted_not_observed_records(_summary()) == (_record(),)


def test_fully_observed_summary_has_no_records():
    observed = {
        "status": "proceed",
        "rounds": [{"attack_ledger": [{
            "attack_id": "race_a", "post_fix": {"status": "passed"},
        }]}],
    }
    assert _admitted_not_observed_records(observed) == ()
    assert _admitted_not_observed_records(None) == ()
    assert _admitted_not_observed_records({"status": "no_attacks"}) == ()


def _without(key: str) -> dict:
    summary = _summary()
    summary.pop(key)
    return summary


def _with_record(**overrides) -> dict:
    return _summary(admitted_not_observed=[_record(**overrides)])


@pytest.mark.parametrize(
    "summary",
    [
        _without("admitted_not_observed"),
        _without("admitted_not_observed_count"),
        _without("adversarial_observation"),
        _without("stripped_admitted_not_observed_tests"),
        _summary(admitted_not_observed=[]),
        _summary(admitted_not_observed_count=2),
        _summary(admitted_not_observed_count=True),
        _summary(adversarial_observation="observed"),
        _summary(stripped_admitted_not_observed_tests=-1),
        _summary(all_admitted_not_observed="yes"),
        _summary(status="inconclusive_judge"),
        _with_record(schema_version="crucible.breach.admitted-not-observed.v0"),
        _with_record(stripped=False),
        _with_record(reason_kind="runtime_limit"),
        _with_record(bound_requirements=[]),
        _with_record(bound_requirements=[{"slice_id": "plan_slice"}]),
        _with_record(bound_requirements=[{
            "slice_id": "plan_slice",
            "requirement_index": True,
            "requirement_sha256": _DIGEST,
        }]),
        _with_record(bound_requirements=[{
            "slice_id": "plan_slice",
            "requirement_index": 0,
            "requirement_sha256": "not-a-digest",
        }]),
        _with_record(attack_id="race_z"),
        _summary(
            admitted_not_observed=[_record(), _record()],
            admitted_not_observed_count=2,
        ),
        _summary(admitted_not_observed=["race_b"]),
        _summary(rounds=[{"attack_ledger": [{
            "attack_id": "race_b", "post_fix": {"status": "not_observed"},
        }]}]),
        _summary(rounds=[
            {"attack_ledger": [_marked("race_b")]},
            {"attack_ledger": [_marked("race_c")]},
        ]),
        {
            "status": "proceed",
            "rounds": [{"attack_ledger": [_marked("race_b")]}],
        },
        _summary(rounds=[{"attack_ledger": [_marked("race_b"), _marked("race_c")]}]),
    ],
    ids=[
        "no_records", "no_count", "no_phase", "no_strip_count",
        "empty_records", "count_mismatch", "count_bool", "wrong_phase",
        "negative_strip_count", "all_flag_not_true", "not_proceed",
        "wrong_schema", "not_stripped", "unknown_reason_kind",
        "no_bound_requirement", "malformed_binding", "binding_index_bool",
        "binding_digest", "unmarked_attack", "duplicate_attack",
        "record_not_a_dict", "ledger_without_marker",
        "marker_only_in_an_earlier_round", "marked_rows_without_records",
        "a_marked_row_without_its_record",
    ],
)
def test_malformed_records_fail_closed(summary: dict):
    assert _admitted_not_observed_records(copy.deepcopy(summary)) is None


# ----------------------------------------------------------------------
# The tier with a fake accepted breach child
# ----------------------------------------------------------------------


def _install_breach(
    monkeypatch, repo, corpus, *, extra: dict, ledger: list,
    status: str = "proceed", rc: int = 0,
):
    def _child(argv, *, fresh_lineage: bool, development_budget_ledger):
        with open_run_with_capture(corpus, "breach") as handle:
            if rc != 0:
                # A breach that ended without acceptance restored the
                # workspace and committed nothing.
                _settle_fake_breach_writer_epoch(argv)
                handle.write_summary({
                    "status": status,
                    "spent_usd": 0.0,
                    "costs": {"total_usd": 0.0},
                    "implementation_refs": [],
                    "rounds": [{"attack_ledger": ledger}],
                    "test_file": None,
                })
                handle.finalize(RunResult(status=status, cost_usd=0.0))
                return rc
            (repo / "a.py").write_text("value = 'defender final'\n")
            _settle_fake_breach_writer_epoch(argv)
            diff, files, base = capture_workspace_delta(
                cwd=str(repo), path_scope=("a.py",),
            )
            committed = corpus.commit(implementations=(Implementation(
                slice_id="breach_defender_r0",
                base_commit=base,
                result_commit=None,
                diff_ref=corpus.put_artifact(
                    diff, kind="diffs", name_hint="breach-final.diff",
                ),
                transcript_ref=corpus.put_artifact(
                    b"[]", kind="transcripts", name_hint="breach-final.json",
                ),
                files_modified=files,
                classification="success",
                execution=exec_ctx_now("test_breach"),
                scope_escapes=(),
                artifacts={},
            ),))
            handle.write_summary({
                "status": "proceed",
                "spent_usd": 0.0,
                "costs": {"total_usd": 0.0},
                "implementation_refs": [
                    str(committed.refs.implementation_refs[0]),
                ],
                "rounds": [{"attack_ledger": ledger}],
                "test_file": None,
                **extra,
            })
            handle.finalize(RunResult(status="proceed", cost_usd=0.0))
        return 0

    monkeypatch.setattr("crucible.workflows.tier.breach_workflow.main", _child)


def _tier_run(tmp_path, monkeypatch, *, extra: dict, ledger: list, **child):
    import json

    from crucible.products.swebench.spec_synthesis import SWEBENCH_BREACH_POLICY

    repo, corpus, tier, _slice = _setup(tmp_path)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_breach(
        monkeypatch, repo, corpus, extra=extra, ledger=ledger, **child,
    )
    gates = _install_successful_final_gate(monkeypatch)
    rc = _run_tier(
        repo, corpus, tier, skip_build=True,
        breach_policy=SWEBENCH_BREACH_POLICY,
    )
    run_dir = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text().splitlines()
    ]
    return rc, summary, events, gates


def test_tier_carries_the_count_and_goes_on_past_the_breach(
    tmp_path, monkeypatch,
):
    breach = _summary()
    breach.pop("status")
    breach.pop("rounds")
    rc, summary, events, gates = _tier_run(
        tmp_path, monkeypatch, extra=breach, ledger=[_marked("race_b")],
    )

    assert rc == 0
    assert summary["status"] == "complete"
    assert summary["phase_3_breach"]["status"] == "proceed"
    assert summary["phase_3_breach"]["admitted_not_observed"] == [_record()]
    assert summary["phase_3_breach"]["admitted_not_observed_count"] == 1
    assert summary["admitted_not_observed_count"] == 1
    assert summary["adversarial_observation"] == "partially_observed"
    # The tier went on past the breach phase: the post-breach recapture
    # (which precedes the reviews) and its unchanged final gates ran.
    assert any(e.get("phase") == "post_breach_recapture" for e in events)
    assert len(gates) == 2


def test_tier_fails_closed_on_malformed_records(tmp_path, monkeypatch):
    breach = _summary(admitted_not_observed=[_record(bound_requirements=[])])
    breach.pop("status")
    breach.pop("rounds")
    rc, summary, events, gates = _tier_run(
        tmp_path, monkeypatch, extra=breach, ledger=[_marked("race_b")],
    )

    assert rc != 0
    assert summary["status"] == "breach_failed"
    assert summary["error_kind"] == "admitted_not_observed_contract"
    assert "admitted_not_observed_count" not in summary
    assert not any(e.get("phase") == "post_breach_recapture" for e in events)
    assert gates == []


def test_tier_fails_closed_when_a_marked_row_has_no_record(
    tmp_path, monkeypatch,
):
    """Two marked rows in the accepting round's ledger, one record: the
    records do not cover every marked row, so the tier fails closed."""

    breach = _summary()
    breach.pop("status")
    breach.pop("rounds")
    rc, summary, events, gates = _tier_run(
        tmp_path, monkeypatch, extra=breach,
        ledger=[_marked("race_b"), _marked("race_c")],
    )

    assert rc != 0
    assert summary["status"] == "breach_failed"
    assert summary["error_kind"] == "admitted_not_observed_contract"
    assert "admitted_not_observed_count" not in summary
    assert not any(e.get("phase") == "post_breach_recapture" for e in events)
    assert gates == []


def test_fully_observed_tier_has_no_new_key(tmp_path, monkeypatch):
    rc, summary, _events, _gates = _tier_run(
        tmp_path, monkeypatch, extra={}, ledger=[],
    )

    assert rc == 0
    for key in (
        "admitted_not_observed", "admitted_not_observed_count",
        "adversarial_observation",
    ):
        assert key not in summary
        assert key not in summary["phase_3_breach"]


def test_failed_unfixable_attack_halts_the_tier_as_today(tmp_path, monkeypatch):
    """(g) The breach ended ``incomplete`` (a failed attack the Defender
    could not fix): the tier halts before its reviews, no record."""

    rc, summary, events, gates = _tier_run(
        tmp_path, monkeypatch, extra={}, ledger=[],
        status="incomplete", rc=3,
    )

    assert rc != 0
    assert summary["status"] == "breach_failed"
    assert summary["phase_3_breach"]["status"] == "incomplete"
    assert "admitted_not_observed_count" not in summary
    assert "admitted_not_observed" not in summary["phase_3_breach"]
    assert not any(e.get("phase") == "post_breach_recapture" for e in events)
    assert gates == []


# ----------------------------------------------------------------------
# The attack phase without a ruling only because the round-0 Breaker reply
# and its re-ask were cut at the output limit with no visible text
# ----------------------------------------------------------------------

_CUT_RECORD = {
    "schema": "crucible.breach.breaker-cut-without-text.v1",
    "round": 0,
    "role": "impl_breaker",
    "calls": 2,
    "visible_chars": [0, 0],
    "terminal_reason": "output_length_exhausted",
}
_NOT_ATTACKED_RECORD = {
    "schema": "crucible.tier.not-attacked.v1",
    "cause": "breaker_output_limit_without_text",
    "breach_status": "inconclusive_breaker",
    "round": 0,
    "visible_chars": [0, 0],
}


def _cut_round(**overrides) -> dict:
    record = {
        "round": 0,
        "breaker_findings": 1,
        "admitted_findings": 0,
        "attack_ledger": [],
        "sdk_transport_failure": False,
        "skip_reason": "breaker_inconclusive",
        "round_cause": "output_limit",
        "defender_classification": "round_skipped_breaker_inconclusive",
        "breaker_cut_without_text": dict(_CUT_RECORD),
    }
    record.update(overrides)
    return record


def _cut_summary(**overrides) -> dict:
    summary = {
        "status": "inconclusive_breaker",
        "spent_usd": 0.0,
        "costs": {"total_usd": 0.0},
        "implementation_refs": [],
        "rounds_run": 1,
        "transport_failure_rounds": 0,
        "rounds": [_cut_round()],
        "test_file": None,
    }
    summary.update(overrides)
    return summary


def _install_cut_breach(
    monkeypatch, corpus, *, summary: dict, status: str = "inconclusive_breaker",
    rc: int = 3,
):
    def _child(argv, *, fresh_lineage: bool, development_budget_ledger):
        with open_run_with_capture(corpus, "breach") as handle:
            # The breach ended without acceptance: it restored the
            # workspace and committed nothing.
            _settle_fake_breach_writer_epoch(argv)
            handle.write_summary(summary)
            handle.finalize(RunResult(status=status, cost_usd=0.0))
        return rc

    monkeypatch.setattr("crucible.workflows.tier.breach_workflow.main", _child)


def _cut_tier_run(tmp_path, monkeypatch, *, summary: dict, **child):
    import json

    from crucible.products.swebench.spec_synthesis import SWEBENCH_BREACH_POLICY

    repo, corpus, tier, _slice = _setup(tmp_path)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_cut_breach(monkeypatch, corpus, summary=summary, **child)
    gates = _install_successful_final_gate(monkeypatch)
    rc = _run_tier(
        repo, corpus, tier, skip_build=True,
        breach_policy=SWEBENCH_BREACH_POLICY,
    )
    run_dir = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    tier_summary = json.loads((run_dir / "summary.json").read_text())
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text().splitlines()
    ]
    return rc, tier_summary, events, gates


def test_breaker_cut_without_text_completes_the_tier_not_attacked(
    tmp_path, monkeypatch,
):
    rc, summary, events, gates = _cut_tier_run(
        tmp_path, monkeypatch, summary=_cut_summary(),
    )

    assert rc == 0
    assert summary["status"] == "complete"
    assert summary["attack_phase"] == "not_attacked"
    breach = summary["phase_3_breach"]
    assert breach["status"] == "inconclusive_breaker"
    assert breach["terminal_class"] == "inconclusive"
    assert breach["exit_code"] == 3
    assert breach["reason"] == "not_attacked"
    assert breach["not_attacked"] == _NOT_ATTACKED_RECORD
    assert breach["admitted_attack_ids"] == []
    assert {
        "phase": 3,
        "attack_phase": "not_attacked",
        "cause": "breaker_output_limit_without_text",
    } in events
    # The tier went on to its post-breach recapture and its unchanged final
    # gates, exactly as an attacked tier does; nothing was deferred.
    assert any(e.get("phase") == "post_breach_recapture" for e in events)
    assert len(gates) == 2
    for key in ("attack_deferral", "attack_deferral_refused", "owed_attacks"):
        assert key not in summary
    assert "admitted_not_observed_count" not in summary


def test_a_placement_record_and_the_not_attacked_mark_stand_together(
    tmp_path, monkeypatch,
):
    """A first tier's attack file placed from the clean check's listing
    records its placement before the breach runs; the exit reads only the
    breach's outcome and leaves that record as it was."""

    seen: list[dict] = []

    def _seeds(**kwargs):
        seen.append(kwargs)
        return (), {
            "schema_version": "crucible.tier-attack-file-placement.v1",
            "seeded_from_accepted_tiers": 0,
            "seeded_from_clean_preflight": 1,
            "clean_preflight_listing": "recorded",
            "clean_preflight_truncated": False,
            "clean_preflight_dropped_nested_package": 0,
        }

    monkeypatch.setattr(_tier_mod, "_attack_placement_seeds", _seeds)
    rc, summary, events, gates = _cut_tier_run(
        tmp_path, monkeypatch, summary=_cut_summary(),
    )

    assert len(seen) == 1
    assert "in_container" in seen[0]
    assert rc == 0
    assert summary["status"] == "complete"
    assert summary["attack_phase"] == "not_attacked"
    assert summary["phase_3_breach"]["not_attacked"] == _NOT_ATTACKED_RECORD
    placement = summary["phase_3_attack_file_placement"]
    assert placement["seeded_from_clean_preflight"] == 1
    assert placement["clean_preflight_listing"] == "recorded"
    assert {"test_file", "beside_observed", "basis"} <= set(placement)
    assert "not_attacked" not in placement
    assert len(gates) == 2


def test_mark_is_written_before_the_tier_goes_on(tmp_path, monkeypatch):
    """The tier is lost right after the exit: its summary on disk still
    names the attack phase as not attacked."""

    def _lost(_summary):
        raise RuntimeError("tier process lost after the exit")

    monkeypatch.setattr(_tier_mod, "_admitted_not_observed_records", _lost)
    with pytest.raises(RuntimeError, match="tier process lost"):
        _cut_tier_run(tmp_path, monkeypatch, summary=_cut_summary())

    import json

    corpus_runs = sorted(
        (tmp_path / "repo").parent.rglob("runs/*tier*/summary.json")
    )
    assert corpus_runs
    on_disk = json.loads(corpus_runs[-1].read_text())
    # The failure terminal keeps the summary written at the exit.
    assert on_disk["error_kind"] == "RuntimeError"
    kept = on_disk["partial_summary"]
    assert kept["attack_phase"] == "not_attacked"
    assert kept["phase_3_breach"]["not_attacked"] == _NOT_ATTACKED_RECORD


def _assert_halted(rc, summary, events, gates, *, status="breach_inconclusive"):
    assert rc != 0
    assert summary["status"] == status
    assert "attack_phase" not in summary
    assert "not_attacked" not in summary["phase_3_breach"]
    assert summary["phase_3_breach"].get("reason") != "not_attacked"
    assert not any(e.get("attack_phase") for e in events)
    assert not any(e.get("phase") == "post_breach_recapture" for e in events)
    assert gates == []


def _forged_record(**changes) -> dict:
    record = dict(_CUT_RECORD)
    record.update(changes)
    return record


@pytest.mark.parametrize(
    "summary",
    [
        # Visible text, or a length that could not be read: no record.
        _cut_summary(rounds=[_cut_round(breaker_cut_without_text=None)]),
        _cut_summary(rounds=[{
            key: value for key, value in _cut_round().items()
            if key != "breaker_cut_without_text"
        }]),
        # A cut in a later round.
        _cut_summary(rounds_run=2, rounds=[
            _cut_round(breaker_cut_without_text=None, skip_reason=None,
                       round_cause=None, admitted_findings=1),
            _cut_round(round=1),
        ]),
        _cut_summary(rounds=[_cut_round(round=1)]),
        _cut_summary(rounds=[_cut_round(
            breaker_cut_without_text=_forged_record(round=1),
        )]),
        # Malformed records.
        _cut_summary(rounds=[_cut_round(
            breaker_cut_without_text=_forged_record(visible_chars=[0]),
        )]),
        _cut_summary(rounds=[_cut_round(
            breaker_cut_without_text=_forged_record(
                visible_chars=[False, False],
            ),
        )]),
        _cut_summary(rounds=[_cut_round(
            breaker_cut_without_text=_forged_record(visible_chars=[0, 0, 0]),
        )]),
        _cut_summary(rounds=[_cut_round(
            breaker_cut_without_text=_forged_record(visible_chars=[0, 1]),
        )]),
        _cut_summary(rounds=[_cut_round(
            breaker_cut_without_text=_forged_record(calls=3),
        )]),
        _cut_summary(rounds=[_cut_round(
            breaker_cut_without_text={**_CUT_RECORD, "extra": 1},
        )]),
        _cut_summary(rounds=[_cut_round(
            breaker_cut_without_text=_forged_record(
                schema="crucible.breach.breaker-cut-without-text.v0",
            ),
        )]),
        # An admitted attack.
        _cut_summary(rounds=[_cut_round(admitted_findings=1)]),
        _cut_summary(rounds=[_cut_round(attack_ledger=[{
            "attack_id": "race_a", "post_fix": {"status": "passed"},
        }])]),
        # Owed, deferred, unobserved or re-asked attacks.
        _cut_summary(owed_attacks=[{"attack_id": "race_a",
                                    "status": "unobserved"}]),
        _cut_summary(attack_deferral={"attack_id": "race_a"}),
        _cut_summary(admitted_not_observed=[], admitted_not_observed_count=0),
        _cut_summary(transport_reasks=[], transport_reask_count=0),
        _cut_summary(rounds=[_cut_round(transport_reask={"reask": True})]),
        # A transport failure.
        _cut_summary(transport_failure_rounds=1),
        _cut_summary(rounds=[_cut_round(sdk_transport_failure=True)]),
        _cut_summary(rounds=[_cut_round(round_cause=None)]),
        _cut_summary(rounds=[_cut_round(skip_reason="breaker_transport")]),
        _cut_summary(rounds_run=True),
    ],
    ids=[
        "no_record_null", "no_record", "later_round_two_rounds",
        "later_round_index", "record_names_a_later_round", "one_count",
        "bool_counts", "three_counts", "visible_text", "three_calls",
        "extra_key", "other_schema", "admitted_count", "passed_ledger_row",
        "owed_attack", "attack_deferral", "admitted_not_observed",
        "transport_reasks", "round_transport_reask", "transport_round",
        "sdk_transport_failure", "no_round_cause", "transport_skip",
        "rounds_run_bool",
    ],
)
def test_every_other_breaker_cut_halts_as_today(tmp_path, monkeypatch, summary):
    rc, tier_summary, events, gates = _cut_tier_run(
        tmp_path, monkeypatch, summary=summary,
    )

    _assert_halted(rc, tier_summary, events, gates)


@pytest.mark.parametrize(
    ("status", "rc"),
    [
        ("inconclusive_judge", 3),
        ("inconclusive_authority", 3),
        ("inconclusive_transport_failed", 3),
        ("inconclusive_gate_unavailable", 3),
        ("transport_failed", 3),
        ("cancelled", 3),
    ],
)
def test_other_unjudged_classes_with_a_forged_record_halt(
    tmp_path, monkeypatch, status, rc,
):
    rc_tier, summary, events, gates = _cut_tier_run(
        tmp_path, monkeypatch, summary=_cut_summary(status=status),
        status=status, rc=rc,
    )

    _assert_halted(rc_tier, summary, events, gates)


def test_workspace_mismatch_with_a_forged_record_keeps_breach_failed(
    tmp_path, monkeypatch,
):
    status = "inconclusive_workspace_mismatch"
    rc, summary, events, gates = _cut_tier_run(
        tmp_path, monkeypatch, summary=_cut_summary(status=status),
        status=status,
    )

    _assert_halted(rc, summary, events, gates, status="breach_failed")


def test_breach_rc_other_than_three_halts(tmp_path, monkeypatch):
    rc, summary, events, gates = _cut_tier_run(
        tmp_path, monkeypatch, summary=_cut_summary(), rc=1,
    )

    _assert_halted(rc, summary, events, gates)


def _record_kwargs(**changes) -> dict:
    from types import SimpleNamespace

    from crucible.workflows import _outcome

    kwargs = {
        "breach_error": None,
        "breach_rc": 3,
        "typed_breach": SimpleNamespace(
            terminal_class=_outcome.TerminalClass.INCONCLUSIVE,
            detail_status="inconclusive_breaker",
        ),
        "child_status": "inconclusive_breaker",
        "breach_summary": _cut_summary(),
        "admitted_breach_attack_ids": (),
        "breach_accounting_debt": set(),
        "owed_attacks": (),
        "deferred_to_breach": False,
        "attack_deferral_accepted": False,
    }
    kwargs.update(changes)
    return kwargs


def test_exit_record_needs_every_tier_condition():
    from crucible.workflows.tier import _breach_not_attacked_record

    assert _breach_not_attacked_record(**_record_kwargs()) == (
        _NOT_ATTACKED_RECORD
    )
    for changes in (
        {"breach_error": RuntimeError("lost")},
        {"breach_rc": 0},
        {"breach_rc": True},
        {"typed_breach": None},
        {"child_status": "incomplete"},
        {"admitted_breach_attack_ids": ("race_a",)},
        {"breach_accounting_debt": {"cost_complete"}},
        {"owed_attacks": ({"attack_id": "race_a"},)},
        {"deferred_to_breach": True},
        {"attack_deferral_accepted": True},
        {"breach_summary": None},
        {"breach_summary": _cut_summary(status="incomplete")},
    ):
        assert _breach_not_attacked_record(**_record_kwargs(**changes)) is None


def test_accounting_debt_with_a_forged_record_halts(tmp_path, monkeypatch):
    summary = _cut_summary(costs={
        "total_usd": 0.0,
        "accounting_debt_by_role": {"impl_breaker": ["cost_complete"]},
    })
    rc, tier_summary, events, gates = _cut_tier_run(
        tmp_path, monkeypatch, summary=summary,
    )

    assert rc != 0
    # Today's halt for an unjudged breach with a debt it did not settle.
    assert tier_summary["status"] == "breach_inconclusive"
    assert "attack_phase" not in tier_summary
    assert not any(e.get("attack_phase") for e in events)
    assert gates == []


_NEW_TOKENS = (
    b"attack_phase", b"not_attacked", b"not-attacked", b"unattacked",
    b"breaker_cut_without_text", b"breaker-cut-without-text",
    b"visible_chars",
)


def _assert_no_new_bytes(root) -> None:
    """Every tier and breach summary and event file written under ``root``
    holds none of the change's words, byte for byte."""

    written = [
        path
        for pattern in ("runs/*/summary.json", "runs/*/events.jsonl")
        for path in root.rglob(pattern)
    ]
    assert any("tier" in path.parent.name for path in written)
    for path in written:
        data = path.read_bytes()
        for token in _NEW_TOKENS:
            assert token not in data, (path, token)


def test_attacked_and_halted_tiers_have_no_new_key(tmp_path, monkeypatch):
    (tmp_path / "attacked").mkdir()
    (tmp_path / "halted").mkdir()
    rc, summary, events, _gates = _tier_run(
        tmp_path / "attacked", monkeypatch, extra={}, ledger=[],
    )
    assert rc == 0
    assert "attack_phase" not in summary
    assert "not_attacked" not in summary["phase_3_breach"]
    assert "reason" not in summary["phase_3_breach"]
    assert not any("attack_phase" in event for event in events)
    _assert_no_new_bytes(tmp_path / "attacked")

    rc, summary, events, _gates = _tier_run(
        tmp_path / "halted", monkeypatch, extra={}, ledger=[],
        status="incomplete", rc=3,
    )
    assert rc != 0
    assert "attack_phase" not in summary
    assert "not_attacked" not in summary["phase_3_breach"]
    assert not any("attack_phase" in event for event in events)
    _assert_no_new_bytes(tmp_path / "halted")


def test_gating_review_rejects_after_the_exit(tmp_path, monkeypatch):
    """The exit changes no review: a gating review that rejects the
    unattacked tier's candidate ends it ``review_failed`` as it would an
    attacked one, and the tier's summary still names the attack phase."""

    import json

    from crucible.common.policies import ReviewPolicy
    from crucible.products.swebench.spec_synthesis import SWEBENCH_BREACH_POLICY

    from .test_workflows_tier_final_binding import _AlwaysRejectReviewBackend

    repo, corpus, tier, _slice = _setup(tmp_path)
    backend = _AlwaysRejectReviewBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_cut_breach(monkeypatch, corpus, summary=_cut_summary())
    gates = _install_successful_final_gate(monkeypatch)
    rc = _run_tier(
        repo, corpus, tier, skip_build=True, skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",), retry_budget=1,
        ),
        breach_policy=SWEBENCH_BREACH_POLICY,
    )

    assert rc != 0
    assert backend.review_calls >= 1
    assert gates == []
    run_dir = sorted(corpus.spec_dir.joinpath("runs").glob("*tier*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    assert summary["status"] == "review_failed"
    assert summary["attack_phase"] == "not_attacked"
    assert summary["phase_3_breach"]["not_attacked"] == _NOT_ATTACKED_RECORD


def _install_cut_breach_real_journal(monkeypatch, repo, corpus, *, summary):
    """A cut breach child that opens a real journal and rolls it back.

    Unlike ``_install_cut_breach`` it does not settle the parent family: the
    family stays never armed, the child's journal ends through its real
    rollback with a root-retained terminal proof, and the final gate's
    journal joins that family later.
    """

    from crucible.workflows._mutation_journal import MutationTransaction

    def _child(argv, *, fresh_lineage: bool, development_budget_ledger):
        parent_id = argv[argv.index("--parent-mutation-transaction-id") + 1]
        with open_run_with_capture(corpus, "breach") as handle:
            transaction = MutationTransaction.begin(
                cwd=repo,
                journal_root=handle.run_dir / "mutations",
                slice_id="breach",
                scope=("a.py",),
                sequence=1,
                spec=corpus.latest_spec(),
                parent_transaction_id=parent_id,
            )
            assert transaction.restore() is True
            handle.write_summary(summary)
            handle.finalize(
                RunResult(status="inconclusive_breaker", cost_usd=0.0)
            )
        return 3

    monkeypatch.setattr("crucible.workflows.tier.breach_workflow.main", _child)


def test_not_attacked_exit_settles_through_a_real_final_gate_arm(
    tmp_path, monkeypatch,
):
    """A never-armed family whose breach journal ended with a proof is
    joined by the final gate's journal; the gate's arm and every cleanup
    settle with real journals."""

    import json

    from crucible.products.swebench.spec_synthesis import SWEBENCH_BREACH_POLICY
    from crucible.workflows import _mutation_journal

    repo, corpus, tier, _slice = _setup(tmp_path)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: _UnusedBackend(),
    )
    _install_cut_breach_real_journal(
        monkeypatch, repo, corpus, summary=_cut_summary(),
    )
    gates = _install_successful_final_gate(monkeypatch)
    live_before = set(_mutation_journal._LIVE_JOURNAL_OBJECTS)
    rc = _run_tier(
        repo, corpus, tier, skip_build=True,
        breach_policy=SWEBENCH_BREACH_POLICY,
    )
    runs = corpus.spec_dir.joinpath("runs")
    run_dir = sorted(runs.glob("*tier*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())

    assert summary["status"] == "complete", summary.get("status")
    assert rc == 0
    assert summary["attack_phase"] == "not_attacked"
    assert summary["phase_3_breach"]["not_attacked"] == _NOT_ATTACKED_RECORD
    assert len(gates) == 2
    for call in gates:
        members = call.get("writer_epoch_members")
        assert isinstance(members, tuple) and members
    assert "tier_cleanup" not in summary.get("accounting_debt_by_gate", {})
    assert not [
        key for key, value in summary.items()
        if key.endswith("_cleanup_pending") and value
    ]
    breach_runs = [path for path in runs.glob("*breach*") if path.is_dir()]
    assert breach_runs
    for root in (
        run_dir / "post_breach_mutations",
        run_dir / "breach_test_mutations",
        run_dir / "final_gate_mutations",
        *(path / "mutations" for path in breach_runs),
    ):
        assert not list(root.rglob("manifest.json")), root
    assert set(_mutation_journal._LIVE_JOURNAL_OBJECTS) <= live_before


def test_review_retry_after_the_exit_settles_with_real_journals(
    tmp_path, monkeypatch,
):
    """A gating review that asks for a retry after the not-attacked exit:
    the retry's checkpoint joins the never-armed family whose breach journal
    already ended with a proof, and the tier still settles its journals."""

    import json

    from crucible.common.policies import ReviewPolicy
    from crucible.products.swebench.spec_synthesis import SWEBENCH_BREACH_POLICY
    from crucible.workflows import _mutation_journal

    from .test_workflows_tier_final_binding import _AlwaysRejectReviewBackend

    repo, corpus, tier, _slice = _setup(tmp_path)
    backend = _AlwaysRejectReviewBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    _install_cut_breach_real_journal(
        monkeypatch, repo, corpus, summary=_cut_summary(),
    )
    gates = _install_successful_final_gate(monkeypatch)
    live_before = set(_mutation_journal._LIVE_JOURNAL_OBJECTS)
    rc = _run_tier(
        repo, corpus, tier, skip_build=True, skip_review=False,
        review_policy=ReviewPolicy(
            rubrics=("tier_completeness",), retry_budget=1,
        ),
        breach_policy=SWEBENCH_BREACH_POLICY,
    )
    runs = corpus.spec_dir.joinpath("runs")
    run_dir = sorted(runs.glob("*tier*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())

    assert summary["status"] == "review_failed", summary.get("status")
    assert rc != 0
    assert backend.review_calls >= 2
    assert gates == []
    assert summary["attack_phase"] == "not_attacked"
    assert "tier_cleanup" not in summary.get("accounting_debt_by_gate", {})
    assert not [
        key for key, value in summary.items()
        if key.endswith("_cleanup_pending") and value
    ]
    for root in (
        run_dir / "post_breach_mutations",
        run_dir / "breach_test_mutations",
    ):
        assert not list(root.rglob("manifest.json")), root
    assert set(_mutation_journal._LIVE_JOURNAL_OBJECTS) <= live_before


# ----------------------------------------------------------------------
# A lost attempt of the attack role, booked at its bound, does not widen
# the not-attacked mark: the exit still halts
# ----------------------------------------------------------------------

_ATTACK_MODEL = "example-attack-model"


def _bounded_reask_costs() -> dict:
    """The attack child's costs when its cut re-ask lost one attempt.

    The re-ask's first attempt ended on the SDK's own connection error with
    no status and its retry was served at the full output limit; the adapter
    booked the lost attempt at its bound and the child's accumulator admits
    it. The raw debt of the role stays in the child's costs. (The cut and its
    missing text are the fake child's summary below; the play gives only the
    accounting.)
    """

    from crucible.common.cost import CostAccumulator

    from .transport_loss_play import transport_loss_play

    play = transport_loss_play(
        model=_ATTACK_MODEL, rates=(0.0, 0.0), input_bound=None,
        output_limit=32768, served=(100, 32768), text="partial",
    )
    assert play.usage.cost_bounds is not None
    # The child books the role's Verdict, which carries the call's raw debt.
    from types import SimpleNamespace

    verdict = SimpleNamespace(
        cost_usd=play.usage.cost_usd,
        input_tokens=play.usage.input_tokens,
        output_tokens=play.usage.output_tokens,
        cache_creation_tokens=0,
        cache_read_tokens=0,
        cost_bounds=play.usage.cost_bounds,
        pricing_evidence=play.pricing_evidence,
        accounting_debt=("cost_complete", "token_usage_complete"),
    )
    costs = CostAccumulator(max_cost_usd=10.0, server_error_admission=True)
    costs.record(
        role="impl_breaker", usage=verdict, backend_name="openai_compat",
        model=_ATTACK_MODEL,
    )
    assert costs.server_error_budget_covered
    summary = costs.to_dict()
    assert sorted(summary["accounting_debt_by_role"]["impl_breaker"]) == [
        "cost_complete", "token_usage_complete",
    ]
    return summary


def test_a_bounded_lost_attack_attempt_in_the_not_attacked_shape_still_halts(
    tmp_path, monkeypatch,
):
    # The same two cuts with nothing lost complete the tier marked not
    # attacked (test_breaker_cut_without_text_completes_the_tier_not_attacked).
    rc, summary, events, gates = _cut_tier_run(
        tmp_path, monkeypatch,
        summary=_cut_summary(costs=_bounded_reask_costs()),
    )

    _assert_halted(rc, summary, events, gates, status="breach_inconclusive")
    assert "not_attacked" not in summary["phase_3_breach"]


def _not_attacked_arguments(**changes) -> dict:
    from types import SimpleNamespace

    from crucible.workflows import _outcome

    arguments = {
        "breach_error": None,
        "breach_rc": 3,
        "typed_breach": SimpleNamespace(
            terminal_class=_outcome.TerminalClass.INCONCLUSIVE,
            detail_status="inconclusive_breaker",
        ),
        "child_status": "inconclusive_breaker",
        "breach_summary": _cut_summary(),
        "admitted_breach_attack_ids": (),
        "breach_accounting_debt": set(),
        "owed_attacks": (),
        "deferred_to_breach": False,
        "attack_deferral_accepted": False,
    }
    arguments.update(changes)
    return arguments


def test_the_not_attacked_predicate_refuses_any_attack_phase_debt():
    assert _tier_mod._breach_not_attacked_record(
        **_not_attacked_arguments(),
    ) == _NOT_ATTACKED_RECORD
    for debt in (
        {"cost_complete", "token_usage_complete"},
        {"cost_complete"},
        {"token_usage_complete"},
    ):
        assert _tier_mod._breach_not_attacked_record(
            **_not_attacked_arguments(breach_accounting_debt=debt),
        ) is None


# The source of the not-attacked predicate and of the block that builds the
# attack phase's debt from the child's raw debt. Any edit of either changes
# what keeps a lost attempt inside a not-attacked attack phase a halt, and is
# made openly by changing these digests.
_NOT_ATTACKED_PREDICATE_SHA256 = (
    "4919cfa670e354428405a4090d761d8f16648cfb7972f1608acdcd6c6eabbc16"
)
_ATTACK_PHASE_DEBT_BLOCK_SHA256 = (
    "8dd9b4b40efaf7a60ce4f40025637c110a41fbee1c425f6d60b7e2889c176a57"
)


def test_the_not_attacked_predicate_and_its_debt_block_are_pinned():
    import inspect

    predicate = inspect.getsource(_tier_mod._breach_not_attacked_record)
    assert hashlib.sha256(predicate.encode("utf-8")).hexdigest() == (
        _NOT_ATTACKED_PREDICATE_SHA256
    )
    source = inspect.getsource(_tier_mod)
    start_line = "            raw_breach_accounting_debt = breach_child_costs.get(\n"
    end_line = "            breach_accounting_debt.update(record_accounting_debt)\n"
    assert source.count(start_line) == 1 and source.count(end_line) == 1
    start = source.index(start_line)
    end = source.index(end_line, start) + len(end_line)
    assert hashlib.sha256(source[start:end].encode("utf-8")).hexdigest() == (
        _ATTACK_PHASE_DEBT_BLOCK_SHA256
    )
