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
