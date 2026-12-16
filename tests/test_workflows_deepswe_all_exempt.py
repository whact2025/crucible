# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The benchmark row of a task with a tier marked not attacked because every
admitted attack of its round was skipped for safety: the task fields, the
lifecycle row and its validator, a row reused from a checkpoint, and the
outer summary. A row without the cause, also one written before this change,
is unchanged. Fixture names are made up."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from crucible.workflows import deepswe as wf

from .test_workflows_deepswe_unobserved import (
    _NOT_ATTACKED_ROW,
    _architect_with_tiers,
    _reuse,
    _summary,
)

_EXEMPT = {
    "safety_exempt_not_attacked_count": 3,
    "safety_exempt_not_attacked_severities": {"Critical": 1, "High": 2},
}
_UNATTACKED_BREACH = {"status": "inconclusive_breaker", "reason": "not_attacked"}


def test_row_with_an_exempt_not_attacked_tier_is_counted_apart(tmp_path: Path):
    architect = _architect_with_tiers(tmp_path, [
        ("t0", "complete", _UNATTACKED_BREACH),
    ])
    plain = wf._architect_outcome_fields(architect)
    for key in _EXEMPT:
        assert key not in plain
    fields = wf._architect_outcome_fields({**architect, **_EXEMPT})
    assert {key: fields[key] for key in _EXEMPT} == _EXEMPT
    assert fields["attack_phase_coverage"] == "none"
    assert {
        key: value for key, value in fields.items() if key not in _EXEMPT
    } == plain


@pytest.mark.parametrize(
    "fields",
    [
        {"safety_exempt_not_attacked_count": 3},
        {"safety_exempt_not_attacked_severities": {"High": 3}},
        {"safety_exempt_not_attacked_count": 0,
         "safety_exempt_not_attacked_severities": {}},
        {"safety_exempt_not_attacked_count": True,
         "safety_exempt_not_attacked_severities": {"High": 1}},
        {"safety_exempt_not_attacked_count": 3,
         "safety_exempt_not_attacked_severities": {"High": 2}},
        {"safety_exempt_not_attacked_count": 3,
         "safety_exempt_not_attacked_severities": {"High": 3, "Low": 0}},
        {"safety_exempt_not_attacked_count": 3,
         "safety_exempt_not_attacked_severities": "High"},
    ],
    ids=["count_only", "severities_only", "zero", "bool", "sum", "zero_entry",
         "not_a_mapping"],
)
def test_malformed_exempt_fields_are_not_carried(tmp_path: Path, fields):
    out = wf._architect_outcome_fields({"tier_count": 1, "tier_results": [],
                                        **fields})
    for key in _EXEMPT:
        assert key not in out


def test_lifecycle_row_copies_the_exempt_fields_and_validates():
    plain = wf._lifecycle_record(_summary(
        authoring_status="not_attacked", **_NOT_ATTACKED_ROW,
    ))
    for key in _EXEMPT:
        assert key not in plain
    row = wf._lifecycle_record(_summary(
        authoring_status="not_attacked", **_NOT_ATTACKED_ROW, **_EXEMPT,
    ))
    assert {key: row[key] for key in _EXEMPT} == _EXEMPT
    assert {key: value for key, value in row.items() if key not in _EXEMPT} == (
        plain
    )
    validated = wf._validate_lifecycle_record(row, line_number=1)
    assert {key: validated[key] for key in _EXEMPT} == _EXEMPT


@pytest.mark.parametrize(
    "fields",
    [
        {**_EXEMPT},
        {"safety_exempt_not_attacked_count": 3,
         "authoring_status": "not_attacked", **_NOT_ATTACKED_ROW},
        {"safety_exempt_not_attacked_count": 2,
         "safety_exempt_not_attacked_severities": {"High": 3},
         "authoring_status": "not_attacked", **_NOT_ATTACKED_ROW},
        {"safety_exempt_not_attacked_count": 0,
         "safety_exempt_not_attacked_severities": {},
         "authoring_status": "not_attacked", **_NOT_ATTACKED_ROW},
    ],
    ids=["without_the_not_attacked_keys", "count_only", "sum", "zero"],
)
def test_malformed_exempt_lifecycle_fields_are_rejected(fields: dict):
    row = wf._lifecycle_record(_summary())
    row.update(fields)
    with pytest.raises(ValueError, match="safety-exempt not-attacked"):
        wf._validate_lifecycle_record(row, line_number=4)


def test_reused_row_keeps_the_exempt_not_attacked_count(
    tmp_path: Path, monkeypatch,
):
    """A row written with the keys and read back through the reuse path
    gives the outer counts of a fresh row."""

    summary = _reuse(tmp_path, monkeypatch, [
        {"authoring_status": "not_attacked", **_NOT_ATTACKED_ROW, **_EXEMPT},
        {"authoring_status": "not_attacked", **_NOT_ATTACKED_ROW},
    ])

    task = summary["tasks"][0]
    assert task["resumed"] is True
    assert {key: task[key] for key in _EXEMPT} == _EXEMPT
    for key in _EXEMPT:
        assert key not in summary["tasks"][1]
    assert summary["tasks_not_attacked"] == 2
    assert summary["tasks_not_attacked_safety_exempt"] == 1
    assert summary["safety_exempt_not_attacked_total"] == 3


def test_a_row_written_before_this_change_is_reused_unchanged(
    tmp_path: Path, monkeypatch,
):
    """A kept row of a Breaker-cut tier, written before the exempt keys
    existed, is reused as it was: no new key reaches the task or the
    outer summary."""

    summary = _reuse(tmp_path, monkeypatch, [
        {"authoring_status": "not_attacked", **_NOT_ATTACKED_ROW},
    ])

    assert summary["tasks_not_attacked"] == 1
    data = json.dumps(summary, sort_keys=True, default=str).encode()
    for token in (b"safety_exempt", b"not_attacked_safety_exempt"):
        assert token not in data, token
