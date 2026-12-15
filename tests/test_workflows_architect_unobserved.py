# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Architect: each tier's count of admitted attacks accepted unobserved is
kept on its tier result and totalled in the run summary; a run whose tiers
counted none has no new key."""

from __future__ import annotations

from pathlib import Path

import pytest

from assay.corpus.runs import RunResult
from assay.corpus.store import Corpus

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


def _install_counting_tiers(monkeypatch, counts: list[object]) -> None:
    seen: list[str] = []

    def _run_tier(**kwargs):
        seen.append(kwargs["tier_id"])
        corpus = Corpus(kwargs["spec"])
        current = corpus.latest_spec()
        impl = _make_impl(corpus, slice_id=kwargs["tier_id"], cost=0.0)
        corpus.put_record(impl, kind="implementations")
        corpus.put_spec(current.with_implementation(impl))
        count = counts[len(seen) - 1]
        extra = {} if count is None else {
            "admitted_not_observed_count": count,
            "adversarial_observation": "partially_observed",
        }
        with open_run_with_capture(corpus, "tier") as child:
            child.write_summary({
                "tier_id": kwargs["tier_id"],
                "status": "complete",
                "costs": {
                    "total_usd": 0.0,
                    "total_input_tokens": 0,
                    "total_output_tokens": 0,
                    "rollup_incomplete": False,
                    "token_rollup_incomplete": False,
                },
                **extra,
            })
            child.finalize(RunResult(status="complete", cost_usd=0.0))
        return 0

    monkeypatch.setattr(arch, "run_tier", _run_tier)


@pytest.mark.parametrize(
    ("counts", "total"),
    [
        ([None, 2, 1], 3),
        ([None, None, None], 0),
        # Malformed counts are not carried.
        ([True, 0, "1"], 0),
    ],
    ids=["two_tiers_count", "fully_observed", "malformed_counts"],
)
def test_architect_totals_the_tier_counts(
    tmp_path: Path, monkeypatch, counts: list[object], total: int,
):
    corpus = _make_corpus(tmp_path)
    _install_architect_stubs(
        monkeypatch, dag=_three_tier_dag(), plan_cost=0.0,
        tier_costs=[0.0, 0.0, 0.0],
    )
    _install_counting_tiers(monkeypatch, counts)

    rc = arch.run_architect(
        planner_count=1,
        spec=Path(corpus.spec_dir),
        cwd=str(tmp_path),
        skip_validate=True,
    )

    assert rc == 0
    summary = _architect_summary(corpus)
    per_tier = [
        result.get("admitted_not_observed_count")
        for result in summary["tier_results"]
    ]
    if total:
        assert per_tier == [None, 2, 1]
        assert summary["admitted_not_observed_count"] == total
        assert summary["adversarial_observation"] == "partially_observed"
    else:
        assert per_tier == [None, None, None]
        assert all(
            "admitted_not_observed_count" not in result
            for result in summary["tier_results"]
        )
        assert "admitted_not_observed_count" not in summary
        assert "adversarial_observation" not in summary


# ----------------------------------------------------------------------
# Tiers completed without an attack phase
# ----------------------------------------------------------------------


def _install_tiers(monkeypatch, plan: list[tuple[str, int, bool]]) -> list:
    """Each entry: (tier status, tier rc, summary marks the tier unattacked)."""

    seen: list[str] = []

    def _run_tier(**kwargs):
        seen.append(kwargs["tier_id"])
        status, rc, unattacked = plan[len(seen) - 1]
        corpus = Corpus(kwargs["spec"])
        current = corpus.latest_spec()
        impl = _make_impl(corpus, slice_id=kwargs["tier_id"], cost=0.0)
        corpus.put_record(impl, kind="implementations")
        corpus.put_spec(current.with_implementation(impl))
        with open_run_with_capture(corpus, "tier") as child:
            child.write_summary({
                "tier_id": kwargs["tier_id"],
                "status": status,
                "costs": {
                    "total_usd": 0.0,
                    "total_input_tokens": 0,
                    "total_output_tokens": 0,
                    "rollup_incomplete": False,
                    "token_rollup_incomplete": False,
                },
                **({"attack_phase": "not_attacked"} if unattacked else {}),
            })
            if status == "raise":
                raise RuntimeError("tier lost after its attack phase")
            child.finalize(RunResult(status=status, cost_usd=0.0))
        return rc

    monkeypatch.setattr(arch, "run_tier", _run_tier)
    return seen


def _walk(tmp_path: Path, monkeypatch, plan, **kwargs):
    corpus = _make_corpus(tmp_path)
    _install_architect_stubs(
        monkeypatch, dag=_three_tier_dag(), plan_cost=0.0,
        tier_costs=[0.0, 0.0, 0.0],
    )
    seen = _install_tiers(monkeypatch, plan)
    rc = arch.run_architect(
        planner_count=1,
        spec=Path(corpus.spec_dir),
        cwd=str(tmp_path),
        skip_validate=True,
        **kwargs,
    )
    return rc, _architect_summary(corpus), seen


def test_walk_with_an_unattacked_tier_is_never_complete(
    tmp_path: Path, monkeypatch,
):
    rc, summary, seen = _walk(tmp_path, monkeypatch, [
        ("complete", 0, False),
        ("complete", 0, True),
        ("complete", 0, False),
    ])

    assert seen == ["t0", "t1", "t2"]
    assert rc == 1
    assert summary["status"] == "tiers_not_attacked"
    assert summary["unattacked_tiers"] == ["t1"]
    assert summary["unattacked_tier_count"] == 1
    assert [
        result.get("attack_phase") for result in summary["tier_results"]
    ] == [None, "not_attacked", None]
    from crucible.workflows import _outcome

    assert _outcome.classify_terminal_status(summary["status"]) == (
        _outcome.TerminalClass.PERMANENT_FAILURE
    )


def test_unattacked_tier_then_a_failed_tier_keeps_the_failure(
    tmp_path: Path, monkeypatch,
):
    rc, summary, seen = _walk(tmp_path, monkeypatch, [
        ("complete", 0, True),
        ("review_failed", 3, False),
        ("complete", 0, False),
    ])

    assert seen == ["t0", "t1"]
    assert rc == 1
    assert summary["status"] == "partial_failed"
    assert summary["unattacked_tiers"] == ["t0"]
    assert summary["unattacked_tier_count"] == 1


def test_unattacked_tier_that_itself_fails_is_still_named(
    tmp_path: Path, monkeypatch,
):
    rc, summary, _seen = _walk(tmp_path, monkeypatch, [
        ("review_failed", 3, True),
        ("complete", 0, False),
        ("complete", 0, False),
    ])

    assert rc == 1
    assert summary["status"] == "partial_failed"
    assert summary["tier_results"][0]["attack_phase"] == "not_attacked"
    assert summary["unattacked_tiers"] == ["t0"]


def test_stop_after_an_unattacked_tier_returns_one(
    tmp_path: Path, monkeypatch,
):
    rc, summary, seen = _walk(tmp_path, monkeypatch, [
        ("complete", 0, True),
        ("complete", 0, False),
        ("complete", 0, False),
    ], stop_after_tier=0)

    assert seen == ["t0"]
    assert rc == 1
    assert summary["status"] == "partial_stopped"
    assert summary["unattacked_tiers"] == ["t0"]


def test_attacked_walk_has_no_unattacked_key(tmp_path: Path, monkeypatch):
    rc, summary, _seen = _walk(tmp_path, monkeypatch, [
        ("complete", 0, False),
        ("complete", 0, False),
        ("complete", 0, False),
    ])

    assert rc == 0
    assert summary["status"] == "complete"
    assert "unattacked_tiers" not in summary
    assert "unattacked_tier_count" not in summary
    assert all(
        "attack_phase" not in result for result in summary["tier_results"]
    )
    # Byte for byte: no file the walk wrote holds a word of the change.
    written = [
        path
        for pattern in ("runs/*/summary.json", "runs/*/events.jsonl")
        for path in tmp_path.rglob(pattern)
    ]
    assert any("_architect_" in path.parent.name for path in written)
    for path in written:
        data = path.read_bytes()
        for token in (
            b"attack_phase", b"not_attacked", b"unattacked",
            b"tiers_not_attacked",
        ):
            assert token not in data, (path, token)


def test_terminal_status_ranks_the_unattacked_word_last():
    base = {
        "failed_tiers": [],
        "accounting_incomplete": False,
        "budget_exhausted": False,
        "stopped_early": False,
    }
    assert arch._terminal_status(**base) == "complete"
    assert arch._terminal_status(**base, tiers_not_attacked=True) == (
        "tiers_not_attacked"
    )
    assert arch._terminal_status(
        **{**base, "stopped_early": True}, tiers_not_attacked=True,
    ) == "partial_stopped"
    assert arch._terminal_status(
        **base, pending_attacks_unobserved=True, tiers_not_attacked=True,
    ) == "pending_attack_unobserved"


def test_unattacked_tier_that_raises_later_is_still_named(
    tmp_path: Path, monkeypatch,
):
    rc, summary, seen = _walk(tmp_path, monkeypatch, [
        ("raise", 1, True),
        ("complete", 0, False),
        ("complete", 0, False),
    ])

    assert seen == ["t0"]
    assert rc == 1
    assert summary["status"] != "complete"
    assert summary["tier_results"][0]["attack_phase"] == "not_attacked"
    assert summary["unattacked_tiers"] == ["t0"]
