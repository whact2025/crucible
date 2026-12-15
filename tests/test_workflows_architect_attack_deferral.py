# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Architect: a failed attack deferred to a later tier stays owed.

The tiers write the durable ledger; Architect hands each tier the attacks
owed to it, resets and drops records around dispatch, and refuses
``complete`` while any record is not observed. A run without deferrals
writes no ledger and no new key.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from assay.canonical import hash_record
from assay.corpus.runs import RunResult
from assay.corpus.store import Corpus

from crucible.common.policies import BreachPolicy
from crucible.workflows import _attack_deferral
from crucible.workflows import _outcome
from crucible.workflows import architect as arch
from crucible.workflows._run import open_run_with_capture

from .test_workflows_architect_costs import (  # noqa: F401 - autouse fixture
    _architect_summary,
    _install_architect_stubs,
    _isolate_cost_tests_from_plan_provenance,
    _make_corpus,
    _make_impl,
    _three_tier_dag,
)

_ATTACK = "intent_store_reset_flag_boundary"


def _record(**overrides) -> dict:
    record = {
        "schema_version": _attack_deferral.ATTACK_DEFERRAL_SCHEMA,
        "attack_id": _ATTACK,
        "source_tier_id": "t0",
        "source_round": 0,
        "destination_tier_id": "t1",
        "named_paths": ["s1.py"],
        "name_sources": ["defender_report"],
        "reason_kind": "defender_blocked",
        "block_reason_kind": "cannot_fix",
        "block_reason_source": "defaulted",
        "tier_dag_digest": str(hash_record(_three_tier_dag())),
        "finding": {
            "id": _ATTACK,
            "severity": "High",
            "category": "correctness",
            "criterion_id": "correctness",
            "suggested_action": None,
            "evidence": [],
            "attack_spec": {
                "setup": "Create a store.", "stimulus": "Run with --purge.",
                "oracle": "The store is empty before any input is read.",
            },
        },
        "admission_record": {
            "attack_id": _ATTACK,
            "classification": "compatible",
            "requirement_bindings": [{
                "slice_id": "s0", "requirement_index": 0,
                "requirement_ref": (
                    "Running with --purge must empty the store before "
                    "reading any input."
                ),
            }],
        },
        "report_sha256": None,
        "attack_test_sha256": None,
        "status": "pending",
        "status_reason": None,
        "observed_by_run": None,
    }
    record.update(overrides)
    return record


def _install_tiers(monkeypatch, behaviour: dict[str, str], seen: list[dict]):
    """Stub tiers: ``defer`` writes a pending record, ``observe`` writes its
    owed records observed, ``observe_fail`` writes them observed and fails,
    ``fail`` fails, ``unattacked`` lands marked as completed without an
    attack phase, anything else lands without touching the ledger."""

    def _run_tier(**kwargs):
        tier_id = kwargs["tier_id"]
        seen.append({
            "tier_id": tier_id,
            "ledger": kwargs.get("attack_deferral_ledger"),
            "owed": [
                (r["source_tier_id"], r["attack_id"])
                for r in kwargs.get("owed_attacks", ())
            ],
        })
        corpus = Corpus(kwargs["spec"])
        action = behaviour.get(tier_id, "land")
        ledger_file = kwargs.get("attack_deferral_ledger")
        if action == "defer":
            records = list(_attack_deferral.load_ledger(ledger_file))
            records.append(_record())
            _attack_deferral.write_ledger(ledger_file, records)
        if action in {"observe", "observe_fail"}:
            owed = {
                (r["source_tier_id"], r["attack_id"])
                for r in kwargs.get("owed_attacks", ())
            }
            _attack_deferral.write_ledger(ledger_file, [
                {**r, "status": "observed", "observed_by_run": "run-x"}
                if (r["source_tier_id"], r["attack_id"]) in owed else r
                for r in _attack_deferral.load_ledger(ledger_file)
            ])
        failed = action in {"fail", "observe_fail"}
        if not failed:
            current = corpus.latest_spec()
            impl = _make_impl(corpus, slice_id=tier_id, cost=0.0)
            corpus.put_record(impl, kind="implementations")
            corpus.put_spec(current.with_implementation(impl))
        status = "breach_failed" if failed else "complete"
        with open_run_with_capture(corpus, "tier") as child:
            child.write_summary({
                "tier_id": tier_id,
                "status": status,
                "costs": {
                    "total_usd": 0.0,
                    "total_input_tokens": 0,
                    "total_output_tokens": 0,
                    "rollup_incomplete": False,
                    "token_rollup_incomplete": False,
                },
                **(
                    {"attack_phase": "not_attacked"}
                    if action == "unattacked" else {}
                ),
            })
            child.finalize(RunResult(status=status, cost_usd=0.0))
        return 1 if failed else 0

    monkeypatch.setattr(arch, "run_tier", _run_tier)


def _architect(tmp_path: Path, monkeypatch, behaviour: dict[str, str], *,
               breach: bool = True, ledger_before=None, restart=False,
               raw_ledger: bytes | None = None):
    corpus = _make_corpus(tmp_path)
    _install_architect_stubs(
        monkeypatch, dag=_three_tier_dag(), plan_cost=0.0,
        tier_costs=[0.0, 0.0, 0.0],
    )
    seen: list[dict] = []
    _install_tiers(monkeypatch, behaviour, seen)
    ledger_file = _attack_deferral.ledger_path(Path(corpus.spec_dir))
    if ledger_before is not None:
        _attack_deferral.write_ledger(ledger_file, ledger_before)
    if raw_ledger is not None:
        ledger_file.parent.mkdir(parents=True, exist_ok=True)
        ledger_file.write_bytes(raw_ledger)
    rc = arch.run_architect(
        planner_count=1,
        spec=Path(corpus.spec_dir),
        cwd=str(tmp_path),
        skip_validate=True,
        restart=restart,
        **(
            {"breach_policy": BreachPolicy(enabled=True, max_rounds=1)}
            if breach else {}
        ),
    )
    return rc, _architect_summary(corpus), seen, ledger_file


def test_deferred_attack_observed_downstream_completes(
    tmp_path: Path, monkeypatch,
) -> None:
    rc, summary, seen, ledger_file = _architect(
        tmp_path, monkeypatch, {"t0": "defer", "t1": "observe"},
    )

    assert rc == 0
    assert summary["status"] == "complete"
    assert [item["owed"] for item in seen] == [[], [("t0", _ATTACK)], []]
    assert all(item["ledger"] == ledger_file for item in seen)
    assert [
        (item["attack_id"], item["destination_tier_id"], item["status"])
        for item in summary["attack_deferrals"]
    ] == [(_ATTACK, "t1", "observed")]
    bound = summary["attack_deferrals"][0]["bound_requirements"]
    assert bound[0]["slice_id"] == "s0"
    assert len(bound[0]["requirement_sha256"]) == 64
    assert "requirement_ref" not in json.dumps(summary["attack_deferrals"])


def test_unobserved_owed_attack_refuses_complete(
    tmp_path: Path, monkeypatch,
) -> None:
    rc, summary, _seen, ledger_file = _architect(
        tmp_path, monkeypatch, {"t0": "defer"},
    )

    assert rc == 1
    assert summary["status"] == "pending_attack_unobserved"
    assert summary["attack_deferrals"][0]["status"] == "pending"
    assert _attack_deferral.load_ledger(ledger_file)[0]["status"] == "pending"


def test_failed_destination_resets_its_observed_record(
    tmp_path: Path, monkeypatch,
) -> None:
    rc, summary, _seen, ledger_file = _architect(
        tmp_path, monkeypatch, {"t0": "defer", "t1": "observe_fail"},
    )

    assert rc == 1
    assert summary["status"] == "partial_failed"
    record = _attack_deferral.load_ledger(ledger_file)[0]
    assert record["status"] == "pending"
    assert record["status_reason"] == "destination_not_landed"
    assert record["observed_by_run"] is None


def test_record_under_another_plan_is_unobserved(
    tmp_path: Path, monkeypatch,
) -> None:
    rc, summary, seen, ledger_file = _architect(
        tmp_path, monkeypatch, {},
        ledger_before=[_record(
            source_tier_id="tq", tier_dag_digest="sha256:" + "9" * 64,
        )],
    )

    assert rc == 1
    assert summary["status"] == "pending_attack_unobserved"
    assert all(item["owed"] == [] for item in seen)
    record = _attack_deferral.load_ledger(ledger_file)[0]
    assert (record["status"], record["status_reason"]) == (
        "unobserved", "tier_dag_changed",
    )


def test_restart_empties_the_ledger(tmp_path: Path, monkeypatch) -> None:
    rc, summary, seen, ledger_file = _architect(
        tmp_path, monkeypatch, {}, restart=True,
        ledger_before=[_record(source_tier_id="tq")],
    )

    assert rc == 0
    assert summary["status"] == "complete"
    assert all(item["owed"] == [] for item in seen)
    assert _attack_deferral.load_ledger(ledger_file) == ()
    assert "attack_deferrals" not in summary


def test_unreadable_ledger_dispatches_no_tier(
    tmp_path: Path, monkeypatch,
) -> None:
    rc, summary, seen, _ledger = _architect(
        tmp_path, monkeypatch, {}, raw_ledger=b"not json",
    )

    assert rc == 1
    assert seen == []
    assert summary["status"] == "pending_attack_unobserved"
    assert summary["attack_deferral_ledger_error"]


def test_run_without_deferrals_writes_nothing(
    tmp_path: Path, monkeypatch,
) -> None:
    for breach in (True, False):
        root = tmp_path / str(breach)
        root.mkdir()
        rc, summary, seen, ledger_file = _architect(
            root, monkeypatch, {}, breach=breach,
        )
        assert rc == 0
        assert summary["status"] == "complete"
        assert "attack_deferrals" not in summary
        assert "attack_deferral_ledger_error" not in summary
        assert not ledger_file.exists()
        # Without attack authority no tier gets the ledger keyword.
        assert all(
            (item["ledger"] is not None) is breach for item in seen
        )


def test_unattacked_tier_writes_no_ledger_and_owes_nothing(
    tmp_path: Path, monkeypatch,
) -> None:
    rc, summary, seen, ledger_file = _architect(
        tmp_path, monkeypatch, {"t0": "unattacked"},
    )

    assert rc == 1
    assert summary["status"] == "tiers_not_attacked"
    assert summary["unattacked_tiers"] == ["t0"]
    assert [item["owed"] for item in seen] == [[], [], []]
    assert not ledger_file.exists()
    assert "attack_deferrals" not in summary


def test_attack_owed_to_an_unattacked_tier_stays_pending(
    tmp_path: Path, monkeypatch,
) -> None:
    rc, summary, seen, ledger_file = _architect(
        tmp_path, monkeypatch, {"t0": "defer", "t1": "unattacked"},
    )

    assert rc == 1
    assert summary["status"] == "pending_attack_unobserved"
    assert summary["unattacked_tiers"] == ["t1"]
    assert [item["owed"] for item in seen] == [[], [("t0", _ATTACK)], []]
    record = _attack_deferral.load_ledger(ledger_file)[0]
    assert record["status"] == "pending"


def test_dispatch_drops_resets_and_collides() -> None:
    digest = str(hash_record(_three_tier_dag()))
    rerun_source = _record()
    observed = _record(
        source_tier_id="tq", attack_id="other_attack",
        finding={**_record()["finding"], "id": "other_attack"},
        admission_record={
            **_record()["admission_record"], "attack_id": "other_attack",
        },
        status="observed", observed_by_run="run-y",
    )
    updated, owed = arch._ledger_before_dispatch(
        [rerun_source, observed], "t0", digest,
    )
    # A re-run source drops its own records.
    assert updated == [observed]
    assert owed == ()
    updated, owed = arch._ledger_before_dispatch([observed], "t1", digest)
    assert updated[0]["status"] == "pending"
    assert updated[0]["observed_by_run"] is None
    assert [r["attack_id"] for r in owed] == ["other_attack"]
    first = _record(source_tier_id="ta")
    second = _record(source_tier_id="tb")
    updated, owed = arch._ledger_before_dispatch([first, second], "t1", digest)
    assert owed == ()
    assert {(r["status"], r["status_reason"]) for r in updated} == {
        ("unobserved", "owed_attack_id_collision"),
    }


def test_terminal_status_and_taxonomy() -> None:
    assert arch._terminal_status(
        failed_tiers=[], accounting_incomplete=False,
        budget_exhausted=False, stopped_early=False,
        pending_attacks_unobserved=True,
    ) == "pending_attack_unobserved"
    assert arch._terminal_status(
        failed_tiers=[{"terminal_class": "permanent_failure"}],
        accounting_incomplete=False, budget_exhausted=False,
        stopped_early=False, pending_attacks_unobserved=True,
    ) == "partial_failed"
    assert arch._terminal_status(
        failed_tiers=[], accounting_incomplete=False,
        budget_exhausted=False, stopped_early=False,
    ) == "complete"
    assert _outcome.classify_terminal_status(
        "pending_attack_unobserved"
    ) == _outcome.TerminalClass.PERMANENT_FAILURE


@pytest.mark.parametrize(("summary", "expected"), [
    ({}, {}),
    ({"attack_deferrals": []}, {}),
    ({"attack_deferrals": [{"status": "observed"}, {"status": "pending"}]},
     {"attack_deferrals_count": 2, "attack_deferrals_unobserved": 1}),
])
def test_deepswe_row_fields(summary: dict, expected: dict) -> None:
    from crucible.workflows import deepswe

    fields = deepswe._architect_outcome_fields(summary)
    assert {
        key: value for key, value in fields.items()
        if key.startswith("attack_deferrals")
    } == expected
    if expected:
        deepswe._validate_attack_deferral_fields(dict(expected), line_number=1)
    for bad in (
        {"attack_deferrals_count": 1},
        {"attack_deferrals_count": 1, "attack_deferrals_unobserved": 2},
        {"attack_deferrals_count": 0, "attack_deferrals_unobserved": 0},
        {"attack_deferrals_count": True, "attack_deferrals_unobserved": 0},
    ):
        with pytest.raises(ValueError):
            deepswe._validate_attack_deferral_fields(bad, line_number=1)
