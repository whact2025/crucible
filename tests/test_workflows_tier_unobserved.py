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
