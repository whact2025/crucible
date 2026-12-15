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


# ----------------------------------------------------------------------
# Tiers completed without an attack phase
# ----------------------------------------------------------------------

_NOT_ATTACKED_ROW = {
    "unattacked_tiers": ["t0"],
    "unattacked_tier_count": 1,
    "attack_phase_coverage": "none",
}


def _tier_dir(root: Path, name: str, breach: dict | None) -> str:
    run_dir = root / name
    run_dir.mkdir(parents=True)
    summary = {"status": "complete"}
    if breach is not None:
        summary["phase_3_breach"] = breach
    (run_dir / "summary.json").write_text(json.dumps(summary))
    return str(run_dir)


_UNATTACKED_BREACH = {"status": "inconclusive_breaker", "reason": "not_attacked"}


def _architect_with_tiers(tmp_path: Path, tiers: list) -> dict:
    results = [
        {
            "tier_id": tier_id,
            "status": status,
            "run_dir": _tier_dir(tmp_path, tier_id, breach),
            **({"attack_phase": "not_attacked"}
               if breach == _UNATTACKED_BREACH else {}),
        }
        for tier_id, status, breach in tiers
    ]
    unattacked = [
        result["tier_id"] for result in results
        if result.get("attack_phase") == "not_attacked"
    ]
    return {
        "tier_count": len(results),
        "tier_results": results,
        "unattacked_tiers": unattacked,
        "unattacked_tier_count": len(unattacked),
    }


def test_every_tier_unattacked_is_coverage_none(tmp_path: Path):
    fields = wf._architect_outcome_fields(_architect_with_tiers(tmp_path, [
        ("t0", "complete", _UNATTACKED_BREACH),
        ("t1", "complete", _UNATTACKED_BREACH),
    ]))

    assert fields["unattacked_tiers"] == ["t0", "t1"]
    assert fields["unattacked_tier_count"] == 2
    assert fields["attack_phase_coverage"] == "none"
    # Each tier shows its breach word and the not-attacked reason.
    assert [
        (tier["status"], tier["phase_3_breach_status"],
         tier["phase_3_breach_reason"])
        for tier in fields["architect_tiers"]
    ] == [("complete", "inconclusive_breaker", "not_attacked")] * 2


def test_one_tier_ruled_is_coverage_mixed(tmp_path: Path):
    fields = wf._architect_outcome_fields(_architect_with_tiers(tmp_path, [
        ("t0", "complete", _UNATTACKED_BREACH),
        ("t1", "complete", {"status": "proceed"}),
    ]))

    assert fields["unattacked_tiers"] == ["t0"]
    assert fields["attack_phase_coverage"] == "mixed"


@pytest.mark.parametrize(
    "later",
    [
        ("t1", "breach_inconclusive", {"status": "inconclusive_judge"}),
        ("t1", "slice_failed", None),
        ("t1", "complete", {
            "status": "skipped_empty_union_diff",
            "reason": "breach requires a non-empty implementation seed",
        }),
    ],
    ids=["judge_lost", "slice_failed", "empty_union_skip"],
)
def test_no_ruled_tier_is_coverage_none_even_with_other_tiers(
    tmp_path: Path, later,
):
    fields = wf._architect_outcome_fields(_architect_with_tiers(tmp_path, [
        ("t0", "complete", _UNATTACKED_BREACH), later,
    ]))

    assert fields["unattacked_tier_count"] == 1
    assert fields["attack_phase_coverage"] == "none"


@pytest.mark.parametrize(
    "fields",
    [
        {"unattacked_tiers": [], "unattacked_tier_count": 0},
        {"unattacked_tiers": ["t0"], "unattacked_tier_count": 2},
        {"unattacked_tiers": ["t0"], "unattacked_tier_count": True},
        {"unattacked_tiers": ["t0", "t0"], "unattacked_tier_count": 2},
        {"unattacked_tiers": [""], "unattacked_tier_count": 1},
        {"unattacked_tiers": "t0", "unattacked_tier_count": 1},
        {"unattacked_tiers": ["t0"]},
        {"unattacked_tier_count": 1},
    ],
)
def test_malformed_unattacked_tiers_write_only_the_flag(fields: dict):
    out = wf._architect_outcome_fields({
        "tier_count": 1, "tier_results": [], **fields,
    })

    assert out["unattacked_tiers_malformed"] is True
    for key in _NOT_ATTACKED_ROW:
        assert key not in out


def test_attacked_run_writes_no_unattacked_field(tmp_path: Path):
    out = wf._architect_outcome_fields({
        "tier_count": 1,
        "tier_results": [{
            "tier_id": "t0", "status": "complete",
            "run_dir": _tier_dir(tmp_path, "t0", {"status": "proceed"}),
        }],
    })

    for key in (*_NOT_ATTACKED_ROW, "unattacked_tiers_malformed"):
        assert key not in out


def test_lifecycle_row_copies_the_unattacked_fields_and_validates():
    plain = wf._lifecycle_record(_summary())
    for key in _NOT_ATTACKED_ROW:
        assert key not in plain
    row = wf._lifecycle_record(_summary(
        authoring_status="not_attacked", **_NOT_ATTACKED_ROW,
    ))
    assert {key: row[key] for key in _NOT_ATTACKED_ROW} == _NOT_ATTACKED_ROW
    validated = wf._validate_lifecycle_record(row, line_number=1)
    assert {
        key: validated[key] for key in _NOT_ATTACKED_ROW
    } == _NOT_ATTACKED_ROW
    mixed = wf._lifecycle_record(_summary(
        authoring_status="partly_attacked",
        **{**_NOT_ATTACKED_ROW, "attack_phase_coverage": "mixed"},
    ))
    wf._validate_lifecycle_record(mixed, line_number=2)


@pytest.mark.parametrize(
    "fields",
    [
        {**_NOT_ATTACKED_ROW, "authoring_status": "passed"},
        {**_NOT_ATTACKED_ROW, "authoring_status": "failed"},
        {**_NOT_ATTACKED_ROW, "authoring_status": None},
        {"unattacked_tiers": ["t0"], "authoring_status": "not_attacked"},
        {**_NOT_ATTACKED_ROW, "unattacked_tier_count": 2,
         "authoring_status": "not_attacked"},
        {**_NOT_ATTACKED_ROW, "attack_phase_coverage": "all",
         "authoring_status": "not_attacked"},
        {**_NOT_ATTACKED_ROW, "unattacked_tiers": [],
         "unattacked_tier_count": 0, "authoring_status": "not_attacked"},
    ],
    ids=[
        "passed", "failed", "no_authoring", "one_key", "count_mismatch",
        "unknown_coverage", "empty",
    ],
)
def test_lifecycle_row_naming_unattacked_tiers_never_says_passed(
    fields: dict,
):
    row = wf._lifecycle_record(_summary())
    row.update(fields)
    with pytest.raises(ValueError, match="not-attacked tier fields"):
        wf._validate_lifecycle_record(row, line_number=9)


def test_graded_unattacked_row_is_counted_apart():
    row = _summary(
        architect_detail_status="tiers_not_attacked",
        architect_tier_count=1,
        architect_tiers=[{
            "tier_id": "t0", "status": "complete",
            "phase_3_breach_status": "inconclusive_breaker",
            "phase_3_breach_reason": "not_attacked",
        }],
        **_NOT_ATTACKED_ROW,
    )

    counted = wf._graded_by_architect_outcome(
        [row], include_breach=True,
    )["rows"]

    assert counted["complete"]["resolved"] == 0
    other = counted["other_or_unknown"]
    assert other["resolved"] == 1
    assert other["recorded_statuses"] == {"tiers_not_attacked": 1}
    assert other["tier_breach_reasons"] == {
        "complete": {"inconclusive_breaker/not_attacked": 1},
    }


def _reuse(tmp_path: Path, monkeypatch, priors: list[dict]) -> dict:
    manifest = _build_corpus(tmp_path)
    lifecycle = tmp_path / "lifecycle.jsonl"
    ns = wf._parse_args([
        "--spec", str(tmp_path / "s"),
        "--dataset", str(manifest),
        "--implement", "--planner-count", "1",
        "--limit", str(len(priors)),
        "--lifecycle-out", str(lifecycle),
    ])
    instances = wf._load_and_filter(ns)[: len(priors)]
    for inst, extra in zip(instances, priors, strict=True):
        prior = _lifecycle_summary(inst.task_id, inst.ext_id)
        prior.update(extra)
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

    assert wf._implement_serial(tuple(instances), args=ns) == 0

    run_dir = next((tmp_path / "s" / "runs").iterdir())
    return json.loads((run_dir / "summary.json").read_text())


def test_report_counts_unattacked_tasks_beside_the_verifier_count(
    tmp_path: Path, monkeypatch,
):
    summary = _reuse(tmp_path, monkeypatch, [
        {"authoring_status": "not_attacked", **_NOT_ATTACKED_ROW},
        {"authoring_status": "passed"},
    ])

    assert summary["tasks_resolved"] == 2
    assert summary["tasks_not_attacked"] == 1
    assert summary["tasks_partly_attacked"] == 0
    assert summary["tasks_resolved_not_attacked"] == 1
    assert summary["tasks_resolved_attacked"] == 1
    assert summary["tasks"][0]["unattacked_tiers"] == ["t0"]


def test_attacked_sweep_report_has_no_unattacked_key(
    tmp_path: Path, monkeypatch,
):
    summary = _reuse(tmp_path, monkeypatch, [{"authoring_status": "passed"}])

    for key in (
        "tasks_not_attacked", "tasks_partly_attacked",
        "tasks_resolved_not_attacked", "tasks_resolved_attacked",
    ):
        assert key not in summary
    for key in _NOT_ATTACKED_ROW:
        assert key not in summary["tasks"][0]
    data = json.dumps(summary, sort_keys=True, default=str).encode()
    for token in (b"not_attacked", b"partly_attacked", b"unattacked"):
        assert token not in data, token


# ----------------------------------------------------------------------
# The task row of a cascade whose Architect names unattacked tiers
# ----------------------------------------------------------------------


def _publish_architect(
    spec_dir: Path, *, status: str, rc: int, extra: dict,
) -> int:
    from assay.corpus.runs import RunResult
    from assay.corpus.store import Corpus

    from crucible.workflows._run import open_run_with_capture

    corpus = Corpus(spec_dir)
    with open_run_with_capture(corpus, "architect") as handle:
        handle.write_summary({
            "status": status,
            "authoritative_spent_usd": 0.0,
            "costs": {"total_usd": 0.0, "rollup_incomplete": False},
            "tiers_executed": 2,
            **extra,
        })
        handle.finalize(RunResult(status=status, cost_usd=0.0))
    return rc


def _cascade_row(
    tmp_path: Path, monkeypatch, *, status: str, rc: int, extra: dict,
    clean_listing: dict | None = None, architect_calls: list | None = None,
) -> dict:
    """Run one task's cascade with the Architect stubbed to ``status`` and
    ``rc``; the candidate is captured and graded resolved by a stub.

    ``clean_listing`` is handed to the clean check's listing callback, when
    the preflight receives one; ``architect_calls`` collects the Architect's
    keywords."""

    from crucible.common.cost import CostAccumulator

    from .test_workflows_deepswe import (
        _patch_container_lifecycle,
        _patch_partial_tier_settlement,
        _prepare_parent_run,
    )

    manifest = _build_corpus(tmp_path)
    ns = wf._parse_args([
        "--spec", str(tmp_path / "s"),
        "--dataset", str(manifest),
        "--implement", "--budget-usd-per-instance", "12",
    ])
    inst = wf._load_and_filter(ns)[0]
    (manifest.parent / inst.task_id / "tests").mkdir(
        parents=True, exist_ok=True,
    )
    candidate = wf.candidate_from_image_patch(
        b"candidate bytes\n",
        files_modified=("adaptix/_internal.py",),
        raw_diff_bytes=16,
        max_bytes=ns.max_patch_bytes,
    )
    calls: dict = {}
    _patch_container_lifecycle(
        monkeypatch, tmp_path, calls, candidate=candidate,
    )
    _patch_partial_tier_settlement(monkeypatch)

    class _SettlementClient:
        def labels_for(self, labels):
            return {
                **labels,
                "io.crucible.settlement": "true",
                "io.crucible.run-generation": "run-a",
                "io.crucible.arm-generation": "arm-a",
                "io.crucible.daemon-binding": "daemon-a",
            }

        def register_container(self, _reference):
            raise AssertionError("mocked Docker helpers create no container")

    client = _SettlementClient()
    monkeypatch.setattr(
        wf.DockerSettlementRegistrationClient,
        "from_environment",
        classmethod(lambda _cls, **_kwargs: client),
    )
    if clean_listing is not None:
        preflight = wf._run_dev_verify_preflight

        def _listing_preflight(**kwargs):
            callback = kwargs.get("clean_listing_callback")
            if callback is not None:
                callback(dict(clean_listing))
            return preflight(**kwargs)

        monkeypatch.setattr(wf, "_run_dev_verify_preflight", _listing_preflight)

    def _architect(**kwargs):
        if architect_calls is not None:
            architect_calls.append(kwargs)
        return _publish_architect(
            Path(kwargs["spec"]), status=status, rc=rc, extra=extra,
        )

    monkeypatch.setattr("crucible.workflows.architect.run_architect", _architect)
    monkeypatch.setattr(
        wf,
        "_run_dataset_verify",
        lambda inst, *, container_id, instance_log_dir: {
            "rc": 0,
            "reward": 1.0,
            "resolved": 1.0,
            "command_returncode": 0.0,
            "verify_returncode": 0.0,
            "baseline_test_returncode": 0.0,
            "new_test_returncode": 0.0,
            "diagnostics_persisted": True,
            "verifier_stdout_bytes": 1.0,
            "verifier_stderr_bytes": 1.0,
            "verifier_stdout_truncated": False,
            "verifier_stderr_truncated": False,
        },
    )
    return wf._run_task_cascade(
        inst,
        args=ns,
        run_dir=_prepare_parent_run(tmp_path / "s" / "runs" / "rd"),
        cost=CostAccumulator(),
    )


def test_cascade_row_with_every_tier_unattacked_is_not_attacked(
    tmp_path: Path, monkeypatch,
):
    tiers = _architect_with_tiers(tmp_path / "tiers", [
        ("t0", "complete", _UNATTACKED_BREACH),
    ])
    row = _cascade_row(
        tmp_path, monkeypatch, status="tiers_not_attacked", rc=1, extra=tiers,
    )

    assert row["rc"] == 1
    assert row["cascade_status"] == "not_attacked"
    assert row["authoring_status"] == "not_attacked"
    assert row["unattacked_tiers"] == ["t0"]
    assert row["attack_phase_coverage"] == "none"
    assert row["architect_detail_status"] == "tiers_not_attacked"
    assert row["architect_terminal_class"] == "permanent_failure"
    assert row["failure_phase"] == "architect"
    assert row["failure_kind"] == "tiers_not_attacked"
    lifecycle = wf._lifecycle_record(row)
    assert lifecycle["authoring_status"] == "not_attacked"
    wf._validate_lifecycle_record(lifecycle, line_number=1)


def test_cascade_row_with_a_failed_tier_keeps_its_failure_kind(
    tmp_path: Path, monkeypatch,
):
    tiers = _architect_with_tiers(tmp_path / "tiers", [
        ("t0", "complete", _UNATTACKED_BREACH),
        ("t1", "complete", {"status": "proceed"}),
        ("t2", "review_failed", {"status": "proceed"}),
    ])
    row = _cascade_row(
        tmp_path, monkeypatch, status="partial_failed", rc=1, extra=tiers,
    )

    assert row["cascade_status"] == "partly_attacked"
    assert row["authoring_status"] == "partly_attacked"
    assert row["attack_phase_coverage"] == "mixed"
    assert row["failure_phase"] == "architect"
    assert row["failure_kind"] == "partial_failed"


def test_cascade_row_with_malformed_unattacked_tiers_is_failed(
    tmp_path: Path, monkeypatch,
):
    row = _cascade_row(
        tmp_path, monkeypatch, status="tiers_not_attacked", rc=1,
        extra={"tier_results": [], "unattacked_tiers": ["t0"]},
    )

    assert row["cascade_status"] == "failed"
    assert row["authoring_status"] == "failed"
    assert row["unattacked_tiers_malformed"] is True


def test_cascade_row_of_an_attacked_run_is_unchanged(
    tmp_path: Path, monkeypatch,
):
    row = _cascade_row(
        tmp_path, monkeypatch, status="complete", rc=0,
        extra={"tier_results": []},
    )

    assert row["cascade_status"] == "passed"
    assert row["authoring_status"] == "passed"
    for key in (*_NOT_ATTACKED_ROW, "unattacked_tiers_malformed"):
        assert key not in row
        assert key not in wf._lifecycle_record(row)
    # Byte for byte: neither the row nor its lifecycle record holds a word of
    # the change.
    for data in (
        json.dumps(row, sort_keys=True, default=str).encode(),
        json.dumps(
            wf._lifecycle_record(row), sort_keys=True, default=str,
        ).encode(),
    ):
        for token in (
            b"not_attacked", b"partly_attacked", b"unattacked",
            b"attack_phase", b"tiers_not_attacked",
        ):
            assert token not in data, token


@pytest.mark.parametrize("listing", ["listed", "stopped"])
def test_clean_listing_and_a_tier_not_attacked_in_one_cascade_row(
    tmp_path: Path, monkeypatch, listing: str,
):
    """The clean check's listing is taken before the Architect and handed to
    the tiers' attack placement; a tier completed not attacked is read from
    the Architect's record after it. A listed record and the mark stand side
    by side in one row; a listing that stops the task stops it before the
    Architect, so no tier is named."""

    from crucible.workflows import _build_verify
    from crucible.workflows import _deepswe_baseline_preflight as preflight

    from .test_workflows_deepswe import _clean_listing

    record = (
        _clean_listing()
        if listing == "listed"
        else _clean_listing("absent", "container_unusable", returncode=126)
    )
    tiers = _architect_with_tiers(tmp_path / "tiers", [
        ("t0", "complete", _UNATTACKED_BREACH),
    ])
    architect_calls: list[dict] = []
    row = _cascade_row(
        tmp_path, monkeypatch, status="tiers_not_attacked", rc=1, extra=tiers,
        clean_listing=record, architect_calls=architect_calls,
    )

    assert row["dev_verify_preflight"][
        preflight.CLEAN_LISTING_SUMMARY_KEY
    ] == record
    if listing == "stopped":
        assert architect_calls == []
        assert row["status"] == "setup_failed"
        assert row["failure_phase"] == "dev_verify_preflight"
        assert row["failure_kind"] == "dev_verify_unavailable"
        for key in (*_NOT_ATTACKED_ROW, "unattacked_tiers_malformed"):
            assert key not in row
        assert row["cascade_status"] == "failed"
        return
    assert len(architect_calls) == 1
    metadata = architect_calls[0]["extra_parameters"]["deepswe_metadata"]
    assert metadata[_build_verify.CLEAN_LISTED_TEST_FILES_KEY] == {
        field: record[field]
        for field in preflight.CLEAN_LISTING_PLACEMENT_FIELDS
    }
    assert row["cascade_status"] == "not_attacked"
    assert row["authoring_status"] == "not_attacked"
    assert row["unattacked_tiers"] == ["t0"]
    assert row["attack_phase_coverage"] == "none"
    assert row["failure_kind"] == "tiers_not_attacked"
    lifecycle = wf._lifecycle_record(row)
    assert lifecycle["authoring_status"] == "not_attacked"
    wf._validate_lifecycle_record(lifecycle, line_number=1)
