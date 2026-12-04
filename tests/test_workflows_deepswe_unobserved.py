# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The benchmark row of a task whose adversarial phase accepted admitted
attacks unobserved (a typed SAFETY skip): the task summary, the lifecycle
row and its validator, checkpoint reuse and the outer summary. A fully
observed task's fields and row are unchanged."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from crucible.workflows import deepswe as wf

from .test_workflows_deepswe import _build_corpus, _lifecycle_summary


_PARTIAL = {
    "admitted_not_observed_count": 2,
    "adversarial_observation": "partially_observed",
}


def test_architect_outcome_fields_carry_the_count_only_when_present():
    base = {"tier_count": 1, "tier_results": []}
    assert wf._architect_outcome_fields(base) == {
        "architect_tier_count": 1,
        "architect_tiers": [],
    }
    assert wf._architect_outcome_fields({**base, **_PARTIAL}) == {
        "architect_tier_count": 1,
        "architect_tiers": [],
        **_PARTIAL,
    }
    for malformed in (
        {"admitted_not_observed_count": 0,
         "adversarial_observation": "partially_observed"},
        {"admitted_not_observed_count": True,
         "adversarial_observation": "partially_observed"},
        {"admitted_not_observed_count": 2},
        {"admitted_not_observed_count": 2, "adversarial_observation": "full"},
    ):
        assert set(wf._architect_outcome_fields({**base, **malformed})) == {
            "architect_tier_count", "architect_tiers",
        }


def _summary(**extra) -> dict:
    summary = _lifecycle_summary("task-1", "ext-1")
    summary.update(extra)
    return summary


def test_lifecycle_row_copies_the_fields_only_when_present():
    plain = wf._lifecycle_record(_summary())
    assert "admitted_not_observed_count" not in plain
    assert "adversarial_observation" not in plain
    partial = wf._lifecycle_record(_summary(**_PARTIAL))
    assert {key: partial[key] for key in _PARTIAL} == _PARTIAL
    assert {
        key: value for key, value in partial.items() if key not in _PARTIAL
    } == plain
    validated = wf._validate_lifecycle_record(partial, line_number=1)
    assert {key: validated[key] for key in _PARTIAL} == _PARTIAL


@pytest.mark.parametrize(
    "fields",
    [
        {"admitted_not_observed_count": 2},
        {"adversarial_observation": "partially_observed"},
        {"admitted_not_observed_count": 0,
         "adversarial_observation": "partially_observed"},
        {"admitted_not_observed_count": -1,
         "adversarial_observation": "partially_observed"},
        {"admitted_not_observed_count": True,
         "adversarial_observation": "partially_observed"},
        {"admitted_not_observed_count": 2.0,
         "adversarial_observation": "partially_observed"},
        {"admitted_not_observed_count": 2,
         "adversarial_observation": "observed"},
    ],
    ids=[
        "count_only", "phase_only", "zero", "negative", "bool", "float",
        "other_phase",
    ],
)
def test_malformed_lifecycle_fields_are_rejected(fields: dict):
    row = wf._lifecycle_record(_summary())
    row.update(fields)
    with pytest.raises(ValueError, match="admitted, not observed"):
        wf._validate_lifecycle_record(row, line_number=7)


def test_checkpoint_reuse_keeps_the_count_in_the_outer_summary(
    tmp_path: Path, monkeypatch,
):
    manifest = _build_corpus(tmp_path)
    lifecycle = tmp_path / "lifecycle.jsonl"
    ns = wf._parse_args([
        "--spec", str(tmp_path / "s"),
        "--dataset", str(manifest),
        "--implement", "--planner-count", "1",
        "--limit", "1",
        "--lifecycle-out", str(lifecycle),
    ])
    inst = wf._load_and_filter(ns)[0]
    prior = _lifecycle_summary(inst.task_id, inst.ext_id)
    prior.update(_PARTIAL)
    prior["checkpoint_fingerprint"] = wf._deepswe_checkpoint_fingerprint(
        wf.dataclasses.replace(inst, docker_image=prior["image_digest"]),
        args=ns,
        child_budget_usd=None,
    )
    wf._append_lifecycle_record(out_path=lifecycle, summary=prior)
    monkeypatch.setattr(
        wf,
        "_run_task_cascade",
        lambda *args, **kwargs: pytest.fail("reusable task must not execute"),
    )

    assert wf._implement_serial((inst,), args=ns) == 0

    run_dir = next((tmp_path / "s" / "runs").iterdir())
    summary = json.loads((run_dir / "summary.json").read_text())
    task = summary["tasks"][0]
    assert task["resumed"] is True
    assert task["admitted_not_observed_count"] == 2
    assert task["adversarial_observation"] == "partially_observed"
    assert summary["tasks_partially_observed"] == 1
    assert summary["admitted_not_observed_total"] == 2


def test_fully_observed_reuse_adds_no_outer_key(tmp_path: Path, monkeypatch):
    manifest = _build_corpus(tmp_path)
    lifecycle = tmp_path / "lifecycle.jsonl"
    ns = wf._parse_args([
        "--spec", str(tmp_path / "s"),
        "--dataset", str(manifest),
        "--implement", "--planner-count", "1",
        "--limit", "1",
        "--lifecycle-out", str(lifecycle),
    ])
    inst = wf._load_and_filter(ns)[0]
    prior = _lifecycle_summary(inst.task_id, inst.ext_id)
    prior["checkpoint_fingerprint"] = wf._deepswe_checkpoint_fingerprint(
        wf.dataclasses.replace(inst, docker_image=prior["image_digest"]),
        args=ns,
        child_budget_usd=None,
    )
    wf._append_lifecycle_record(out_path=lifecycle, summary=prior)
    monkeypatch.setattr(
        wf,
        "_run_task_cascade",
        lambda *args, **kwargs: pytest.fail("reusable task must not execute"),
    )

    assert wf._implement_serial((inst,), args=ns) == 0

    run_dir = next((tmp_path / "s" / "runs").iterdir())
    summary = json.loads((run_dir / "summary.json").read_text())
    for key in ("tasks_partially_observed", "admitted_not_observed_total"):
        assert key not in summary
    for key in _PARTIAL:
        assert key not in summary["tasks"][0]
        assert key not in json.loads(lifecycle.read_text().splitlines()[-1])
