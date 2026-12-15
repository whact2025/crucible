# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""What follows a call that ended because its HTTP 429 allowance was spent.

Each result below is made by the real ``OpenAIBackend`` from a scripted
client: served requests, then 429 replies until the allowance is spent. The
call is booked complete and ends as a transport error with status 429, so
the paths that already exist for a transport stop with complete accounting
take it: the tier restores the step and admits its one recovery call (a
second spent allowance ends a failed tier, not an accounting stop), the
attack phase restores and takes its one re-ask, and planning counts the call
as lost, never as a draft or a ruling.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import BackendPolicy, Invocation
from crucible.backends import openai_compat
from crucible.backends.openai_compat import OpenAIBackend

from .test_plan_competition_outcomes import (
    CRITICS,
    DRAFT_CALLS,
    DRAFTS,
    JUDGES,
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
    _statuses,
    _summary_and_events,
)
from .test_workflows_tier_empty_diff_retry import (
    _IncompleteTerminalTwiceBackend,
    _run as _run_tier,
)

MODEL = "example-priced-model"
_FULL = openai_compat._RATE_LIMIT_MAX_WAITS + 1


class _RateLimitError(Exception):
    def __init__(self):
        super().__init__("Error code: 429 - rate limit exceeded")
        self.status_code = 429
        self.response = SimpleNamespace(status_code=429, headers={})


def _tool_round():
    return SimpleNamespace(
        id="request-1",
        model=MODEL,
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content="",
                tool_calls=[SimpleNamespace(
                    id="c1",
                    type="function",
                    function=SimpleNamespace(name="lookup", arguments="{}"),
                )],
                reasoning_content=None,
                provider_specific_fields=None,
            ),
            finish_reason="stop",
        )],
        usage=SimpleNamespace(prompt_tokens=40, completion_tokens=8),
    )


class _ToolSet:
    domain = "test"
    write_names: set[str] = set()

    @property
    def read_only_names(self):
        return {"lookup"}

    def to_openai_tools(self):
        return [
            {"type": "function", "function": {"name": "lookup", "parameters": {}}},
        ]

    def to_anthropic_tools(self):
        return [{"name": "lookup", "description": "", "input_schema": {}}]

    def dispatch(self, name, args):
        del args
        return f"result-of-{name}"


def _spent_result(monkeypatch, tmp_path: Path, *, served: int = 2):
    """A real adapter result: ``served`` priced requests, then a spent allowance."""

    pricing = tmp_path / "spent-pricing.yaml"
    pricing.write_text(
        f"{MODEL}:\n  input_per_mtok: 2.0\n  output_per_mtok: 10.0\n",
        encoding="utf-8",
    )
    now = {"value": 1000.0}

    def _sleep(delay):
        now["value"] += delay

    with monkeypatch.context() as patch:
        patch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))
        patch.delenv("INFER_BASE_URL", raising=False)
        patch.delenv("INFER_AUTH_TOKEN", raising=False)
        patch.setattr(openai_compat.time, "monotonic", lambda: now["value"])
        patch.setattr(openai_compat.time, "sleep", _sleep)
        backend = OpenAIBackend(model=MODEL, capability="read_only")
        backend.attach_toolset(_ToolSet())
        steps = iter([
            *(_tool_round() for _ in range(served)),
            *(_RateLimitError() for _ in range(_FULL)),
        ])

        def _create(**_kwargs):
            step = next(steps)
            if isinstance(step, BaseException):
                raise step
            return step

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
                timeout_seconds=3600.0,
                on_cancellation="convert_to_backend_error",
                on_max_turns="raise",
            ),
        ))
    assert next(steps, None) is None
    assert result.stop_reason == "error"
    assert result.error.http_status == 429
    return result


def _carrying(base, spent):
    """``base`` with the spent call's ending and accounting."""

    return replace(
        base,
        final_message="",
        transcript=(),
        stop_reason=spent.stop_reason,
        error=spent.error,
        usage=spent.usage,
        completeness=spent.completeness,
        pricing_evidence=spent.pricing_evidence,
    )


# ----------------------------------------------------------------------
# Tier: the step is restored and the one recovery call is admitted
# ----------------------------------------------------------------------


class _SpentTwiceBackend(_IncompleteTerminalTwiceBackend):
    """Writes like the incomplete-terminal fixture; ends on a spent allowance."""

    name = "stub-spent-allowance"

    def __init__(self, spent):
        super().__init__(terminal_kind="transport")
        self.spent = spent

    def invoke(self, invocation):
        return _carrying(super().invoke(invocation), self.spent)


def test_tier_admits_one_recovery_and_ends_failed_not_on_accounting(
    tmp_path, monkeypatch,
):
    spent = _spent_result(monkeypatch, tmp_path)
    backend = _SpentTwiceBackend(spent)
    monkeypatch.setattr(
        "crucible.workflows.tier.breach_workflow.main",
        lambda argv: pytest.fail("no attack phase after a failed step"),
    )

    rc, summary, repo = _run_tier(
        tmp_path,
        monkeypatch,
        backend,
        inherited_dirty=True,
        files_in_scope=("target.py", "failed_only.py"),
        extra_parameters={"swebench_metadata": {}},
    )

    assert rc == 1
    # The first call and its one recovery call; no second recovery.
    assert len(backend.invocations) == 2
    assert backend.invocations[1].max_turns == 24
    assert "INCOMPLETE-TERMINAL RECOVERY" in backend.invocations[1].user
    # Each call started from the restored workspace.
    assert backend.pre_call_states == [
        ("value = inherited\n", False),
        ("value = inherited\n", False),
    ]
    assert repo.joinpath("target.py").read_text(encoding="utf-8") == (
        "value = inherited\n"
    )
    assert not repo.joinpath("failed_only.py").exists()
    phase = summary["phase_1_slices"][0]
    assert phase["classification"] == "hard_fail_transport"
    recovery = phase["incomplete_terminal_recovery"]
    assert recovery["classification"] == "hard_fail_transport"
    assert recovery["retry_attempted"] is True
    assert recovery["restored_to_pre_call_snapshot"] is True
    # A failed tier with complete accounting, not an accounting stop.
    assert summary["costs"]["accounting_debt"] is False
    assert summary["costs"]["accounting_debt_by_role"] == {}
    assert summary["status"] != "incomplete_accounting"


# ----------------------------------------------------------------------
# Attack phase: restore and the one re-ask
# ----------------------------------------------------------------------


def test_attack_phase_restores_and_takes_its_one_reask(tmp_path, monkeypatch):
    spent = _spent_result(monkeypatch, tmp_path)
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),  # the author call that is refused
        _implementation_response(),  # its re-ask
        _implementation_response(),  # Defender
        _judge_proceed(),
    ])
    _fail_calls(
        scripted,
        _AUTHOR,
        [lambda invocation: _carrying(_failed_result(invocation, "x"), spent)],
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
    summary, events = _summary_and_events(corpus)
    assert summary["status"] == "proceed"
    round_summary = summary["rounds"][0]
    assert round_summary["test_author_attempts"] == 2
    record = round_summary["transport_reask"]
    assert record["cause"] == "http_status:429"
    assert record["reask_count"] == 1
    assert record["failed_classification"] == "hard_fail_transport"
    assert record["restored_paths"] == ["tests/test_breach.py"]
    # The refused call yielded nothing: the admitted finding is the re-ask's.
    assert record["reask_classification"] == "success"
    assert summary["transport_reask_count"] == 1
    statuses = _statuses(events)
    assert statuses.index("incomplete_role_mutation_restored") < statuses.index(
        "transport_reask"
    )


def test_attack_phase_second_spent_allowance_ends_on_transport(tmp_path, monkeypatch):
    spent = _spent_result(monkeypatch, tmp_path)
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),
        _implementation_response(),
    ])
    make = lambda invocation: _carrying(_failed_result(invocation, "x"), spent)  # noqa: E731
    _fail_calls(scripted, _AUTHOR, [make, make], write_before_failing=True)
    _patch_backend(monkeypatch, scripted)
    monkeypatch.chdir(tmp_path)

    assert _run_breach(corpus, diff) == 3
    assert len(scripted.calls) == 3
    summary, _events = _summary_and_events(corpus)
    assert summary["status"] == "inconclusive_transport_failed"
    assert summary["transport_reask_count"] == 1
    assert summary["rounds"][0]["transport_reask"]["reask_transport_failed"] is True
    assert not (tmp_path / "tests" / "test_breach.py").exists()


# ----------------------------------------------------------------------
# Planning: a lost call, never a draft or a ruling, within the round budget
# ----------------------------------------------------------------------


def test_planning_counts_a_spent_planner_call_as_lost(tmp_path, monkeypatch):
    spent = _spent_result(monkeypatch, tmp_path)
    fault = lambda result: _carrying(result, spent)  # noqa: E731

    single = _plan_once(tmp_path / "one", monkeypatch, planner=lambda call: fault)
    three = _compete(tmp_path / "three", monkeypatch, faults=_each(DRAFTS, fault))

    # One planner spends its round budget, no more; three are asked once each.
    assert single.planner_calls == 5
    assert three.calls == DRAFT_CALLS
    assert single.status == "planner_infrastructure_failure"
    assert (three.status, three.terminal_class) == (
        "planner_infrastructure_failure",
        "inconclusive",
    ), three.reason
    assert three.reason == "no planner returned a draft: " + ", ".join(
        f"{name} planner_infrastructure_failure" for name in DRAFTS
    )
    assert single.outcome.accepted is False
    _nothing_landed(three)


def test_planning_goes_on_past_a_draft_whose_reask_spent_its_allowance(
    tmp_path, monkeypatch,
):
    # A draft whose forced reply was refused by the decoder and whose re-ask
    # spent its 429 allowance: a lost draft, not an accounting stop.
    from .test_backends_openai_compat import _cut_then_forced, _spent_429_play

    spent, _requests = _spent_429_play(
        monkeypatch, tmp_path, _cut_then_forced(), [],
    )
    assert spent.completeness.token_usage_complete is True
    assert spent.error.http_status == 429

    run = _compete(tmp_path / "three", monkeypatch, faults={"plan_1": lambda _r: spent})

    assert run.status != "budget_accounting_incomplete", run.reason
    assert run.report["drafts"]["evidence_complete"] is True
    assert run.rows["plan_1"] == "failed"
    # The other drafts go on to review; the lost one is never reviewed.
    assert {"plan_2_critic", "plan_3_critic"} <= set(run.calls)
    assert "plan_1_critic" not in run.calls


@pytest.mark.parametrize("role", ["critic", "judge"])
def test_planning_never_takes_a_spent_review_call_as_a_ruling(
    tmp_path, monkeypatch, role,
):
    spent = _spent_result(monkeypatch, tmp_path)
    fault = lambda result: _carrying(result, spent)  # noqa: E731

    single = _plan_once(tmp_path / "one", monkeypatch, faults={f"single_{role}": fault})
    three = _compete(
        tmp_path / "three",
        monkeypatch,
        faults=_each(CRITICS if role == "critic" else JUDGES, fault),
    )

    status = f"{role}_infrastructure_failure"
    assert single.status == status
    assert single.outcome.accepted is False
    assert (three.status, three.terminal_class) == (status, single.terminal_class)
    _nothing_landed(three)
    assert three.report["left_out"] == list(DRAFTS)
