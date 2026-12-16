# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Architect: a tier marked not attacked because every admitted attack of its
round was skipped for safety. The walk is never complete, the tier result and
the run summary carry the cause, count and severities, and a walk whose marks
all name the Breaker cut keeps its summary unchanged. Fixture names are made
up."""

from __future__ import annotations

from pathlib import Path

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

CAUSE = "all_admitted_safety_exempt"
CUT_CAUSE = "breaker_output_limit_without_text"


def _mark(cause: str | None, count: int = 2, severities=None) -> dict:
    if cause is None:
        return {}
    mark = {
        "attack_phase": "not_attacked",
        "phase_3_breach": {
            "status": (
                "not_attacked_safety_exempt" if cause == CAUSE
                else "inconclusive_breaker"
            ),
            "reason": "not_attacked",
            "not_attacked": {"cause": cause},
        },
    }
    if cause == CAUSE:
        mark["safety_exempt_not_attacked_count"] = count
        mark["safety_exempt_not_attacked_severities"] = (
            severities if severities is not None
            else {"Critical": 1, "High": count - 1}
        )
    return mark


def _install_tiers(monkeypatch, plan: list[tuple[str, int, str | None]]):
    """Each entry: (tier status, tier rc, the cause of its mark or None)."""

    seen: list[str] = []

    def _run_tier(**kwargs):
        seen.append(kwargs["tier_id"])
        status, rc, cause = plan[len(seen) - 1]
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
                **_mark(cause),
            })
            if status == "raise":
                raise RuntimeError("tier lost after its attack phase")
            child.finalize(RunResult(status=status, cost_usd=0.0))
        return rc

    monkeypatch.setattr(arch, "run_tier", _run_tier)
    return seen


def _walk(tmp_path: Path, monkeypatch, plan):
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
    )
    return rc, _architect_summary(corpus), seen


def test_walk_with_an_exempt_not_attacked_tier_is_never_complete(
    tmp_path: Path, monkeypatch,
):
    rc, summary, seen = _walk(tmp_path, monkeypatch, [
        ("complete", 0, None),
        ("complete", 0, CAUSE),
        ("complete", 0, CUT_CAUSE),
    ])

    assert seen == ["t0", "t1", "t2"]
    assert rc == 1
    assert summary["status"] == "tiers_not_attacked"
    assert summary["unattacked_tiers"] == ["t1", "t2"]
    assert summary["unattacked_tier_count"] == 2
    assert summary["unattacked_tier_causes"] == {"t1": CAUSE, "t2": CUT_CAUSE}
    assert summary["safety_exempt_not_attacked_count"] == 2
    assert summary["safety_exempt_not_attacked_severities"] == {
        "Critical": 1, "High": 1,
    }
    first, second, third = summary["tier_results"]
    assert "not_attacked_cause" not in first
    assert second["attack_phase"] == "not_attacked"
    assert second["not_attacked_cause"] == CAUSE
    assert second["safety_exempt_not_attacked_count"] == 2
    assert second["safety_exempt_not_attacked_severities"] == {
        "Critical": 1, "High": 1,
    }
    # The Breaker-cut tier's result is as before.
    assert third["attack_phase"] == "not_attacked"
    for key in (
        "not_attacked_cause", "safety_exempt_not_attacked_count",
        "safety_exempt_not_attacked_severities",
    ):
        assert key not in third
    from crucible.workflows import _outcome

    assert _outcome.classify_terminal_status(summary["status"]) is (
        _outcome.TerminalClass.PERMANENT_FAILURE
    )


def test_counts_and_severities_are_totalled_over_tiers(
    tmp_path: Path, monkeypatch,
):
    rc, summary, _seen = _walk(tmp_path, monkeypatch, [
        ("complete", 0, CAUSE),
        ("complete", 0, CAUSE),
        ("complete", 0, None),
    ])

    assert rc == 1
    assert summary["status"] == "tiers_not_attacked"
    assert summary["safety_exempt_not_attacked_count"] == 4
    assert summary["safety_exempt_not_attacked_severities"] == {
        "Critical": 2, "High": 2,
    }
    assert summary["unattacked_tier_causes"] == {"t0": CAUSE, "t1": CAUSE}


def test_an_exempt_tier_that_raises_later_keeps_its_cause_and_count(
    tmp_path: Path, monkeypatch,
):
    """The mark, cause and count are read from the kept partial summary."""

    rc, summary, seen = _walk(tmp_path, monkeypatch, [
        ("raise", 1, CAUSE),
        ("complete", 0, None),
        ("complete", 0, None),
    ])

    assert seen == ["t0"]
    assert rc == 1
    assert summary["status"] != "complete"
    result = summary["tier_results"][0]
    assert result["attack_phase"] == "not_attacked"
    assert result["not_attacked_cause"] == CAUSE
    assert result["safety_exempt_not_attacked_count"] == 2
    assert summary["unattacked_tier_causes"] == {"t0": CAUSE}
    assert summary["safety_exempt_not_attacked_count"] == 2


def test_a_walk_whose_marks_all_name_the_breaker_cut_is_unchanged(
    tmp_path: Path, monkeypatch,
):
    rc, summary, _seen = _walk(tmp_path, monkeypatch, [
        ("complete", 0, CUT_CAUSE),
        ("complete", 0, None),
        ("complete", 0, None),
    ])

    assert rc == 1
    assert summary["status"] == "tiers_not_attacked"
    assert summary["unattacked_tiers"] == ["t0"]
    for key in (
        "unattacked_tier_causes", "safety_exempt_not_attacked_count",
        "safety_exempt_not_attacked_severities",
    ):
        assert key not in summary
    assert set(summary["tier_results"][0]) >= {"attack_phase"}
    assert "not_attacked_cause" not in summary["tier_results"][0]
