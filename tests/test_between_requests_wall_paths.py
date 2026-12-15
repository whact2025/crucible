# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""What follows a call whose wall fell between requests with nothing unknown.

Each result below is made by the real ``OpenAIBackend`` from a scripted
client: served tool rounds, then a tool dispatch during which the call's
cumulative wall runs out. No request is in flight and every served request
is priced, so the call is booked complete and ends as a non-retriable
transport timeout. The paths that already exist for a transport stop with
complete accounting take it: the tier restores the step and admits its one
recovery call, the attack phase restores and takes its one re-ask, planning
ends the attempt on it as a planning terminal, never a draft, and the single
call ends as it ended before, its workspace restored, now classed as the
transport stop it is, with complete accounting.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import BackendPolicy, Invocation
from crucible.backends import openai_compat
from crucible.backends.openai_compat import OpenAIBackend
from crucible.common.cost import CostAccumulator

from .test_spent_429_workflow_paths import (
    _ToolSet,
    _carrying,
    _tool_round,
)
from .test_plan_competition_outcomes import (
    DRAFT_CALLS,
    DRAFTS,
    _compete,
    _each,
    _nothing_landed,
    _plan_once,
)
from .test_workflows_breach import (
    ScriptedBackend,
    _breaker_with_attacks,
    _implementation_response,
    _judge_proceed,
    _patch_backend,
    _patch_named_attack_runs,
    _setup_corpus,
)
from .test_workflows_breach_transport_reask import (
    _AUTHOR,
    _DEFENDER,
    _fail_calls,
    _failed_result,
    _run as _run_breach,
    _summary_and_events,
)
from .test_workflows_tier_empty_diff_retry import (
    _IncompleteTerminalTwiceBackend,
    _run as _run_tier,
)

MODEL = "example-priced-model"
_WALL = 3600.0


def _between_result(monkeypatch, tmp_path: Path, *, served: int = 2):
    """A real adapter result: ``served`` priced rounds, the wall in the last dispatch."""

    pricing = tmp_path / "between-pricing.yaml"
    pricing.write_text(
        f"{MODEL}:\n  input_per_mtok: 2.0\n  output_per_mtok: 10.0\n",
        encoding="utf-8",
    )
    now = {"value": 1000.0}

    class _SlowToolSet(_ToolSet):
        dispatches = 0

        def dispatch(self, name, args):
            type(self).dispatches += 1
            if type(self).dispatches == served:
                now["value"] += 2 * _WALL
            return super().dispatch(name, args)

    with monkeypatch.context() as patch:
        patch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))
        patch.delenv("INFER_BASE_URL", raising=False)
        patch.delenv("INFER_AUTH_TOKEN", raising=False)
        patch.setattr(openai_compat.time, "monotonic", lambda: now["value"])
        patch.setattr(
            openai_compat.time, "sleep",
            lambda delay: now.__setitem__("value", now["value"] + delay),
        )
        backend = OpenAIBackend(model=MODEL, capability="read_only")
        backend.attach_toolset(_SlowToolSet())
        steps = iter([_tool_round() for _ in range(served)])

        def _create(**_kwargs):
            return next(steps)

        backend._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
        )
        result = backend.invoke(Invocation(
            system="s",
            user="u",
            tools=None,
            max_turns=served + 2,
            budget_usd=None,
            policy=BackendPolicy(
                retry_budget=3,
                timeout_seconds=_WALL,
                on_cancellation="convert_to_backend_error",
                on_max_turns="raise",
            ),
        ))
    assert next(steps, None) is None
    assert result.stop_reason == "timeout"
    assert result.error.retriable is False
    assert result.completeness.token_usage_complete is True
    assert result.completeness.cost_complete is True
    assert result.pricing_evidence.complete is True
    assert len(result.pricing_evidence.segments) == served
    assert result.usage.cost_bounds is None
    return result


# ----------------------------------------------------------------------
# Tier: the step is restored and the one recovery call is admitted
# ----------------------------------------------------------------------


class _BetweenTwiceBackend(_IncompleteTerminalTwiceBackend):
    """Writes like the incomplete-terminal fixture; ends between requests."""

    name = "stub-between-requests"

    def __init__(self, ending):
        super().__init__(terminal_kind="transport")
        self.ending = ending

    def invoke(self, invocation):
        return _carrying(super().invoke(invocation), self.ending)


@pytest.mark.parametrize("with_ledger", [False, True], ids=["no-ledger", "cascade-ledger"])
def test_a_main_call_whose_wall_falls_between_requests_gets_its_one_recovery(
    tmp_path, monkeypatch, with_ledger,
):
    ending = _between_result(monkeypatch, tmp_path)
    backend = _BetweenTwiceBackend(ending)
    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main",
        lambda argv: pytest.fail("no attack phase after a failed step"),
    )
    extra = {}
    if with_ledger:
        from .test_call_wall_admission import _ledger

        extra = {"development_budget_ledger": _ledger(True), "budget_usd": 1.0}

    rc, summary, repo = _run_tier(
        tmp_path,
        monkeypatch,
        backend,
        inherited_dirty=True,
        files_in_scope=("target.py", "failed_only.py"),
        extra_parameters={"swebench_metadata": {}},
        **extra,
    )

    assert rc == 1
    # The first call and its one recovery call; no second recovery.
    assert len(backend.invocations) == 2
    assert backend.invocations[1].max_turns == 24
    assert "INCOMPLETE-TERMINAL RECOVERY" in backend.invocations[1].user
    assert repo.joinpath("target.py").read_text(encoding="utf-8") == (
        "value = inherited\n"
    )
    assert not repo.joinpath("failed_only.py").exists()
    phase = summary["phase_1_slices"][0]
    assert phase["classification"] == "hard_fail_transport"
    assert phase["incomplete_terminal_recovery"]["retry_attempted"] is True
    # A failed tier with complete accounting, not an accounting stop.
    assert summary["costs"]["accounting_debt"] is False
    assert "call_wall_cost_bound" not in summary["costs"]
    assert summary["status"] != "incomplete_accounting"


# ----------------------------------------------------------------------
# Attack phase: restore and the one re-ask
# ----------------------------------------------------------------------


def test_an_attack_phase_call_restores_and_takes_its_one_reask(tmp_path, monkeypatch):
    ending = _between_result(monkeypatch, tmp_path)
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),  # the author call the wall ends
        _implementation_response(),  # its re-ask
        _implementation_response(),  # Defender
        _judge_proceed(),
    ])
    _fail_calls(
        scripted,
        _AUTHOR,
        [lambda invocation: _carrying(_failed_result(invocation, "x"), ending)],
        write_before_failing=True,
    )
    _patch_backend(monkeypatch, scripted)
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    assert _run_breach(corpus, diff) == 0
    assert len(scripted.calls) == 5
    failed, reask = scripted.calls[1], scripted.calls[2]
    assert reask.user == failed.user
    assert _DEFENDER in scripted.calls[3].user
    summary, _events = _summary_and_events(corpus)
    assert summary["status"] == "proceed"
    record = summary["rounds"][0]["transport_reask"]
    assert record["reask_count"] == 1
    assert record["failed_classification"] == "hard_fail_transport"
    assert record["restored_paths"] == ["tests/test_breach.py"]
    assert summary["transport_reask_count"] == 1


# ----------------------------------------------------------------------
# Planning: a planning terminal, never a draft
# ----------------------------------------------------------------------


def test_planning_ends_on_a_planner_call_ended_between_requests_without_a_draft(
    tmp_path, monkeypatch,
):
    # The wall is a non-retriable transport stop: planning's existing typing
    # of such a planner error ends the attempt as a protocol failure, with no
    # draft and no further call; it is no longer an accounting stop.
    ending = _between_result(monkeypatch, tmp_path)
    fault = lambda result: _carrying(result, ending)  # noqa: E731

    single = _plan_once(tmp_path / "one", monkeypatch, planner=lambda call: fault)
    three = _compete(tmp_path / "three", monkeypatch, faults=_each(DRAFTS, fault))

    assert single.planner_calls == 1
    assert (single.status, single.terminal_class) == (
        "planner_protocol_failure", "inconclusive",
    )
    assert single.outcome.accepted is False
    assert three.calls == DRAFT_CALLS
    assert three.terminal_class == "inconclusive", three.reason
    assert three.status != "budget_accounting_incomplete", three.reason
    _nothing_landed(three)


# ----------------------------------------------------------------------
# The single call: the same ending, with complete accounting
# ----------------------------------------------------------------------


def test_the_single_call_ending_between_requests_changes_only_its_accounting(
    tmp_path, monkeypatch,
):
    from .test_server_error_bound_benchmark import _BoundedSingleCallBackend
    from .test_workflows_deepswe import _prepare_parent_run, _real_writer_single_call
    from crucible.workflows import deepswe as wf

    between = _between_result(monkeypatch, tmp_path)
    # The same ending booked as it was before: incomplete, no bound.
    before = replace(
        between,
        completeness=replace(
            between.completeness, token_usage_complete=False, cost_complete=False,
        ),
        pricing_evidence=replace(between.pricing_evidence, complete=False),
    )
    summaries = {}
    for name, ending in (("complete", between), ("incomplete", before)):

        class _BetweenSingleCall(_BoundedSingleCallBackend):
            def invoke(self, invocation, _ending=ending):
                super().invoke(invocation)
                return _ending

        root = tmp_path / name
        root.mkdir()
        ns, inst, _fixture = _real_writer_single_call(root, monkeypatch, _BetweenSingleCall())
        run_dir = _prepare_parent_run(root / "s" / "runs" / "rd")
        cost = CostAccumulator(server_error_admission=True)
        summaries[name] = wf._run_task_cascade(inst, args=ns, run_dir=run_dir, cost=cost)
    complete, incomplete = summaries["complete"], summaries["incomplete"]
    # Classed as the transport stop it is, not as incomplete evidence.
    assert complete["single_call_classification"] == "hard_fail_transport"
    assert incomplete["single_call_classification"] == "hard_fail_incomplete_evidence"
    assert complete["status"] == incomplete["status"]
    assert complete["cost_incomplete"] is False
    assert incomplete["cost_incomplete"] is True
