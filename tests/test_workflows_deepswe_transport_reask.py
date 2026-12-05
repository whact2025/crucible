# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The benchmark row of a task whose adversarial phase took its one
transport re-ask: the task summary fields, the lifecycle row and its
validator. A task without a re-ask keeps its fields and row unchanged."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from crucible.workflows import deepswe as wf

from .test_workflows_deepswe import _lifecycle_summary


_RECORD = {
    "schema_version": "crucible.breach.transport-reask.v1",
    "round": 0,
    "role": "breach_test_author",
    "reask_count": 1,
    "failed_slice_id": "breach_test_author_r0",
    "failed_implementation_ref": "sha256:" + "ab" * 32,
    "failed_classification": "hard_fail_transport",
    "failed_cost_usd": 0.16,
    "cause": "message_status:503",
    "restored_paths": [],
    "reask_classification": "success",
    "reask_transport_failed": False,
    "reask_completed": True,
}

_ROW_ENTRY = {
    "tier_id": "T1",
    "round": 0,
    "role": "breach_test_author",
    "cause": "message_status:503",
    "failed_implementation_ref": "sha256:" + "ab" * 32,
    "reask_transport_failed": False,
    "reask_completed": True,
}


def _tier(tmp_path: Path, name: str, rounds: list[dict] | None) -> str:
    tier_dir = tmp_path / name
    tier_dir.mkdir()
    (tier_dir / "summary.json").write_text(json.dumps({
        "status": "complete",
        "phase_3_breach": {"status": "proceed", "rounds": rounds},
    }))
    return str(tier_dir)


def test_outcome_fields_carry_the_reasks_only_when_a_round_records_one(
    tmp_path: Path,
):
    plain_round = {"round": 0, "sdk_transport_failure": False}
    architect = {
        "tier_count": 2,
        "tier_results": [
            {"tier_id": "T0", "status": "complete",
             "run_dir": _tier(tmp_path, "t0", [plain_round])},
            {"tier_id": "T1", "status": "complete",
             "run_dir": _tier(
                 tmp_path, "t1",
                 [{**plain_round, "transport_reask": _RECORD}],
             )},
        ],
    }
    fields = wf._architect_outcome_fields(architect)
    assert fields["breach_transport_reask_count"] == 1
    assert fields["breach_transport_reasks"] == [_ROW_ENTRY]

    without = wf._architect_outcome_fields({
        "tier_count": 1,
        "tier_results": [
            {"tier_id": "T0", "status": "complete",
             "run_dir": _tier(tmp_path, "t2", [plain_round])},
            {"tier_id": "T1", "status": "complete", "run_dir": None},
        ],
    })
    assert "breach_transport_reask_count" not in without
    assert "breach_transport_reasks" not in without
    assert set(wf._architect_outcome_fields({"tier_count": True})) == {
        "architect_tier_count", "architect_tiers",
    }


_FIELDS = {
    "breach_transport_reask_count": 1,
    "breach_transport_reasks": [_ROW_ENTRY],
}


def _summary(**extra) -> dict:
    summary = _lifecycle_summary("task-1", "ext-1")
    summary.update(extra)
    return summary


def test_lifecycle_row_copies_the_fields_only_when_present():
    plain = wf._lifecycle_record(_summary())
    for key in _FIELDS:
        assert key not in plain
    row = wf._lifecycle_record(_summary(**_FIELDS))
    assert {key: row[key] for key in _FIELDS} == _FIELDS
    assert {
        key: value for key, value in row.items() if key not in _FIELDS
    } == plain
    validated = wf._validate_lifecycle_record(row, line_number=1)
    assert {key: validated[key] for key in _FIELDS} == _FIELDS


@pytest.mark.parametrize(
    "fields",
    [
        {"breach_transport_reask_count": 1},
        {"breach_transport_reasks": [_ROW_ENTRY]},
        {"breach_transport_reask_count": 2,
         "breach_transport_reasks": [_ROW_ENTRY]},
        {"breach_transport_reask_count": 0, "breach_transport_reasks": []},
        {"breach_transport_reask_count": True,
         "breach_transport_reasks": [_ROW_ENTRY]},
        {"breach_transport_reask_count": 1,
         "breach_transport_reasks": ["not a record"]},
    ],
    ids=["count_only", "list_only", "count_mismatch", "zero", "bool",
         "entry_not_a_record"],
)
def test_malformed_lifecycle_fields_are_rejected(fields: dict):
    row = wf._lifecycle_record(_summary())
    row.update(fields)
    with pytest.raises(ValueError, match="breach transport re-ask"):
        wf._validate_lifecycle_record(row, line_number=7)


# A task with neither a re-ask nor a deferral: the lifecycle row's bytes
# (as the lifecycle file writes them) and the outcome fields, taken from the
# main line this change lands on with the same inputs.
_GOLDEN_PLAIN_ROW_SHA256 = (
    "83d7fcc02d6dc62dd696b802a1c4202416b3fe590c07b8441d9f35cc97a23a0c"
)
_GOLDEN_PLAIN_FIELDS = {
    "architect_tier_count": 2,
    "architect_tiers": [
        {"phase_3_breach_reason": None, "phase_3_breach_status": "proceed",
         "status": "complete", "tier_id": "T0"},
        {"phase_3_breach_reason": None, "phase_3_breach_status": None,
         "status": "landed", "tier_id": "T1"},
    ],
}


def _row_sha256(row: dict) -> str:
    import hashlib

    return hashlib.sha256(
        json.dumps(row, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()


def test_task_without_reask_or_deferral_keeps_the_main_line_bytes(
    tmp_path: Path,
):
    row = wf._lifecycle_record(_summary())
    assert _row_sha256(row) == _GOLDEN_PLAIN_ROW_SHA256
    validated = wf._validate_lifecycle_record(row, line_number=1)
    assert _row_sha256(validated) == _GOLDEN_PLAIN_ROW_SHA256
    tier_dir = tmp_path / "t0"
    tier_dir.mkdir()
    (tier_dir / "summary.json").write_text(json.dumps({
        "status": "complete",
        "phase_3_breach": {
            "status": "proceed", "reason": None,
            "rounds": [{"round": 0, "sdk_transport_failure": False}],
        },
    }))
    assert wf._architect_outcome_fields({
        "tier_count": 2,
        "tier_results": [
            {"tier_id": "T0", "status": "complete", "run_dir": str(tier_dir)},
            {"tier_id": "T1", "status": "landed", "run_dir": None},
        ],
    }) == _GOLDEN_PLAIN_FIELDS


_DEFERRAL_FIELDS = {
    "attack_deferrals_count": 1,
    "attack_deferrals_unobserved": 0,
}


def test_task_with_a_reask_and_a_deferral_carries_both(tmp_path: Path):
    fields = wf._architect_outcome_fields({
        "tier_count": 2,
        "tier_results": [
            {"tier_id": "T0", "status": "complete",
             "run_dir": _tier(tmp_path, "t0", [{"round": 0}])},
            {"tier_id": "T1", "status": "complete",
             "run_dir": _tier(
                 tmp_path, "t1", [{"round": 0, "transport_reask": _RECORD}],
             )},
        ],
        "attack_deferrals": [{"status": "observed"}],
    })
    assert {key: fields[key] for key in _DEFERRAL_FIELDS} == _DEFERRAL_FIELDS
    assert {key: fields[key] for key in _FIELDS} == _FIELDS
    assert not set(_DEFERRAL_FIELDS) & set(_FIELDS)

    row = wf._lifecycle_record(_summary(**_DEFERRAL_FIELDS, **_FIELDS))
    validated = wf._validate_lifecycle_record(row, line_number=1)
    assert {key: validated[key] for key in _DEFERRAL_FIELDS} == (
        _DEFERRAL_FIELDS
    )
    assert {key: validated[key] for key in _FIELDS} == _FIELDS
    # Each validator is reached whatever the other set holds.
    with pytest.raises(ValueError, match="attack deferral"):
        wf._validate_lifecycle_record(
            {**row, "attack_deferrals_unobserved": 2}, line_number=2,
        )
    with pytest.raises(ValueError, match="breach transport re-ask"):
        wf._validate_lifecycle_record(
            {**row, "breach_transport_reask_count": 2}, line_number=3,
        )
