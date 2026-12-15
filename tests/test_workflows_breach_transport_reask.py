# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The attack phase's one re-ask of a Test Author call that ended on a
transport failure (``crucible.breach.transport-reask.v1``).

The predicate, its exclusion list, the in-memory provider-error snapshot,
the admission conditions (accounting, workspace, budget, once per phase),
the round/summary/event records, the re-ask at each Test Author call site,
and the unchanged path of a run that never takes it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Callable

import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    ExecutionCompleteness,
    Invocation,
    InvocationResult,
    Message,
    Usage,
)
from assay.types.invocation import ContentRejected, TransportError

from .test_workflows_breach import (
    ScriptedBackend,
    _breaker_with_attacks,
    _contract_aware_build_verify_stub,
    _implementation_response,
    _judge_proceed,
    _patch_backend,
    _patch_named_attack_runs,
    _runner_result,
    _setup_corpus,
    _suppress_test_author_writes,
)


_AUTHOR = "# BREACH TEST AUTHOR"
_AUTHOR_INITIAL = "# BREACH TEST AUTHOR — round directive"
_AUTHOR_COMPLETION = "# BREACH TEST AUTHOR — bounded missing-file completion"
_AUTHOR_REPAIR = "# BREACH TEST AUTHOR — bounded repair"
_DEFENDER = "# BREACH DEFENDER — production fix"

# The witness shape: no structured status, the server status only in the
# session program's message form, a detail naming authorization as
# unavailable (a server-side unavailability, not a refusal).
_WITNESS = (
    "provider turn failed (status=failed, error_info=other): unexpected "
    "status 503 Service Unavailable: {detail: upstream authorization is "
    "unavailable}, request id: req_7c2e51"
)
# The same with identifiers that hold the digits 403.
_WITNESS_403_ID = (
    "provider turn failed (status=failed, error_info=other): unexpected "
    "status 503 Service Unavailable: {detail: upstream authorization is "
    "unavailable}, request id: req_a403f9, url: "
    "https://api.example.invalid/v1/a403e/responses"
)


# ----------------------------------------------------------------------
# Fixtures
# ----------------------------------------------------------------------


def _failed_result(
    invocation: Invocation,
    message: str,
    *,
    http_status: int | None = None,
    cost_usd: float = 0.01,
    stop_reason: str = "error",
    complete: bool = True,
    error: object | None = None,
) -> InvocationResult:
    return InvocationResult(
        final_message="",
        transcript=(Message(role="user", content=invocation.user),),
        usage=Usage(input_tokens=10, output_tokens=5, cost_usd=cost_usd),
        stop_reason=stop_reason,
        error=error if error is not None else TransportError(
            http_status=http_status,
            message=message,
            retriable=False,
        ),
        completeness=ExecutionCompleteness(
            token_usage_complete=complete,
            cost_complete=complete,
            terminal_complete=True,
            trace_complete=True,
        ),
        execution_trace=BackendExecutionTrace(
            backend="stub",
            requested_model="stub-model-v1",
            events=(
                BackendExecutionEvent(
                    sequence=0,
                    kind="terminal",
                    name=stop_reason,
                ),
            ),
        ),
    )


def _fail_calls(
    scripted: ScriptedBackend,
    marker: str,
    failures: list[Callable[[Invocation], InvocationResult]],
    *,
    write_before_failing: bool = False,
    on_call: Callable[[Invocation], None] | None = None,
) -> None:
    """Fail the next matching calls, in order, with the given results."""

    original_invoke = scripted.invoke
    pending = list(failures)

    def invoke(invocation: Invocation) -> InvocationResult:
        if on_call is not None and marker in invocation.user:
            on_call(invocation)
        if pending and marker in invocation.user:
            make = pending.pop(0)
            if write_before_failing:
                original_invoke(invocation)
            else:
                scripted.calls.append(invocation)
                scripted._responses.pop(0)
            return make(invocation)
        return original_invoke(invocation)

    scripted.invoke = invoke


def _witness(
    message: str = _WITNESS, **kwargs,
) -> Callable[[Invocation], InvocationResult]:
    return lambda invocation: _failed_result(invocation, message, **kwargs)


def _run(corpus, diff, *extra: str, **kwargs) -> int:
    from crucible.workflows import breach as breach_mod

    return breach_mod.main(
        [
            "--spec", str(corpus.spec_dir),
            "--diff", str(diff),
            "--max-rounds", "1",
            *extra,
        ],
        **kwargs,
    )


def _summary_and_events(corpus) -> tuple[dict, list[dict]]:
    run_dir = sorted((corpus.spec_dir / "runs").glob("*breach*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    events_file = run_dir / "events.jsonl"
    events = [
        json.loads(line)
        for line in (
            events_file.read_text().splitlines()
            if events_file.exists() else ()
        )
    ]
    return summary, events


def _statuses(events: list[dict]) -> list[str]:
    return [str(event.get("status")) for event in events]


def _assert_no_reask(summary: dict, events: list[dict]) -> None:
    assert "transport_reask_count" not in summary
    assert "transport_reasks" not in summary
    for round_summary in summary.get("rounds", ()):
        assert "transport_reask" not in round_summary
    assert not any(
        str(event.get("status", "")).startswith("transport_reask")
        for event in events
    )


# ----------------------------------------------------------------------
# T1-T3: the predicate
# ----------------------------------------------------------------------


def _impl(
    classification: str = "hard_fail_transport",
    stop_reason: str | None = "error",
):
    return SimpleNamespace(classification=classification, stop_reason=stop_reason)


def _snapshot(message: str, *, http_status: int | None = None, kind="transport"):
    from crucible.workflows.breach import _ProviderErrorSnapshot

    return _ProviderErrorSnapshot(
        kind=kind, http_status=http_status, message=message,
    )


def _cause(impl, snapshot, disposition: str = "clear"):
    from crucible.workflows.breach import _breach_transport_reask_cause

    return _breach_transport_reask_cause(
        impl, snapshot, disposition=disposition,  # type: ignore[arg-type]
    )


def test_witness_shape_is_reasked_on_its_message_status():
    assert _cause(_impl(), _snapshot(_WITNESS)) == "message_status:503"
    # An identifier holding 403 does not make it a refusal.
    assert _cause(_impl(), _snapshot(_WITNESS_403_ID)) == "message_status:503"


def test_structured_status_and_no_status_are_reasked():
    assert _cause(
        _impl(), _snapshot("upstream failed", http_status=503),
    ) == "http_status:503"
    assert _cause(
        _impl(), _snapshot("stream ended with exit code 1"),
    ) == "no_status"


_EXCLUDED_MESSAGES = {
    "error_code_unauthorized": (
        "provider turn failed (status=failed, error_info=unauthorized): "
        "token refused"
    ),
    "message_401": "unexpected status 401 Unauthorized: sign in again",
    "message_403": "unexpected status 403 Forbidden: no access",
    "message_401_bare_phrase": "unexpected status 401: rejected",
    "http_status_field_403": (
        "provider turn failed (status=failed, http_status=403): denied"
    ),
    "error_code_field_401": "Error code: 401 - rejected",
    "api_error_authentication": (
        "terminal confirmed provider API error 'authentication_failed'"
    ),
    "api_error_unconfirmed_marker": (
        "SDK synthetic API-error assistant marker was not confirmed by an "
        "authoritative ResultMessage"
    ),
    "api_error_without_status": (
        "SDK terminal API-error confirmation lacked an exact integer "
        "api_error_status"
    ),
    "content_policy_text": "turn failed (error_info=cyberPolicy): rejected",
    "delegation_forbidden_text": (
        "invocation observed forbidden collaboration activity"
    ),
    "session_sign_in_failed": (
        "CLI auth status failed before provider transport"
    ),
    "session_sign_in_mismatch": (
        "CLI auth status orgName did not match the configured identity"
    ),
    "missing_sign_in_file": (
        "auth file not found at /home/example/.config/auth.json. Run "
        "`codex login` before invoking"
    ),
}


@pytest.mark.parametrize(
    "message", list(_EXCLUDED_MESSAGES.values()), ids=list(_EXCLUDED_MESSAGES),
)
def test_excluded_message_shapes_are_never_reasked(message: str):
    assert _cause(_impl(), _snapshot(message)) is None


def test_terminal_exception_names_are_never_reasked():
    from crucible.backends._classify import TERMINAL_EXCEPTION_NAMES

    assert TERMINAL_EXCEPTION_NAMES
    for name in sorted(TERMINAL_EXCEPTION_NAMES):
        assert _cause(
            _impl(), _snapshot(f"{name}: upstream said no"),
        ) is None, name
    # The name elsewhere in the text, not as the leading class, is no match.
    assert _cause(
        _impl(), _snapshot("retry note mentions NotFoundError later"),
    ) == "no_status"


@pytest.mark.parametrize(
    ("impl", "snapshot", "disposition"),
    [
        (_impl(), "structured_401", "clear"),
        (_impl(), "structured_403", "clear"),
        (_impl("hard_fail_content_rejected"), "plain", "clear"),
        (_impl("hard_fail_cancellation"), "plain", "clear"),
        (
            _impl(
                "hard_fail_tool_mutation_indeterminate",
                "tool_mutation_indeterminate",
            ),
            "plain",
            "clear",
        ),
        (_impl("hard_fail_budget_exhausted", "budget_exhausted"), "plain", "clear"),
        (_impl("hard_fail_max_turns", "max_turns"), "plain", "clear"),
        (_impl(stop_reason="delegation_forbidden"), "plain", "clear"),
        (_impl(stop_reason="cancelled"), "plain", "clear"),
        (_impl(stop_reason="interrupted"), "plain", "clear"),
        (_impl(), "none", "clear"),
        (_impl(), "unavailable", "clear"),
        (_impl(), "content_rejected_kind", "clear"),
        (_impl(), "plain", "blocked"),
        (_impl(), "plain", "incomplete"),
        (_impl("hard_fail_implementer_blocked"), "plain", "clear"),
    ],
    ids=[
        "structured_401", "structured_403", "content_rejected",
        "cancellation", "tool_mutation_indeterminate", "budget_exhausted",
        "max_turns", "delegation_forbidden", "cancelled", "interrupted",
        "no_error", "unavailable_error", "non_transport_error",
        "disposition_blocked", "disposition_incomplete", "blocked_class",
    ],
)
def test_terminal_shapes_are_never_reasked(impl, snapshot, disposition):
    snapshots = {
        "structured_401": _snapshot("upstream", http_status=401),
        "structured_403": _snapshot("upstream", http_status=403),
        "plain": _snapshot("upstream failed"),
        "none": None,
        "unavailable": _snapshot("", kind="unavailable"),
        "content_rejected_kind": _snapshot("rejected", kind="content_rejected"),
    }
    assert _cause(impl, snapshots[snapshot], disposition) is None


# ----------------------------------------------------------------------
# Snapshot (F4)
# ----------------------------------------------------------------------


class _Stack:
    def __init__(self) -> None:
        self.retained: list[BaseException] = []

    def retain_terminal_precedence(self, error: BaseException) -> None:
        self.retained.append(error)


class _RaisingErrorResult:
    def __init__(self, stop_reason: str) -> None:
        self.stop_reason = stop_reason

    @property
    def error(self):
        raise RuntimeError("error accessor failed")


class _ReturningBackend:
    name = "stub"
    model = "stub-model-v1"

    def __init__(self, result) -> None:
        self._result = result

    def invoke(self, invocation):
        return self._result


def test_snapshot_maps_an_unreadable_error_to_unavailable():
    from crucible.workflows.breach import (
        _MutationTerminalObservingBackend,
        _provider_error_snapshot,
    )

    result = _RaisingErrorResult("error")
    observer = _MutationTerminalObservingBackend(
        _ReturningBackend(result), _Stack(),  # type: ignore[arg-type]
    )
    assert observer.invoke(object()) is result
    assert observer.last_result_error is not None
    assert observer.last_result_error.kind == "unavailable"
    assert _cause(_impl(), observer.last_result_error) is None
    assert _provider_error_snapshot(SimpleNamespace(error=None)) is None
    malformed = _provider_error_snapshot(SimpleNamespace(error=SimpleNamespace(
        kind="transport", http_status=True, message="x",
    )))
    assert malformed is not None and malformed.kind == "unavailable"


def test_tool_mutation_terminal_is_latched_before_any_snapshot():
    from crucible.workflows.breach import _MutationTerminalObservingBackend

    result = _RaisingErrorResult("tool_mutation_indeterminate")
    stack = _Stack()
    observer = _MutationTerminalObservingBackend(
        _ReturningBackend(result), stack,  # type: ignore[arg-type]
    )
    with pytest.raises(RuntimeError, match="error accessor failed"):
        observer.invoke(object())
    assert observer.terminal_result is result
    assert observer.terminal_error is not None
    assert stack.retained == [observer.terminal_error]
    assert observer.last_result_error is None


# ----------------------------------------------------------------------
# T4, T9, T11: the witness at the initial Test Author call
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "message", [_WITNESS, _WITNESS_403_ID], ids=["witness", "id_holds_403"],
)
def test_initial_author_witness_is_reasked_once_and_proceeds(
    tmp_path: Path, monkeypatch, message: str,
):
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),  # failed author
        _implementation_response(),  # re-ask
        _implementation_response(),  # Defender
        _judge_proceed(),
    ])
    test_file = tmp_path / "tests" / "test_breach.py"
    seen_at_reask: list[bool] = []
    author_calls = 0

    def observe(invocation: Invocation) -> None:
        nonlocal author_calls
        author_calls += 1
        if author_calls == 2:
            seen_at_reask.append(test_file.exists())

    _fail_calls(
        scripted, _AUTHOR, [_witness(message)],
        write_before_failing=True, on_call=observe,
    )
    _patch_backend(monkeypatch, scripted)
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0
    assert len(scripted.calls) == 5
    failed, reask = scripted.calls[1], scripted.calls[2]
    assert _AUTHOR_INITIAL in failed.user
    # Same directive, fresh conversation, same turn limit.
    assert reask.user == failed.user
    assert reask.system == failed.system
    assert reask.max_turns == failed.max_turns
    assert failed.conversation is None and reask.conversation is None
    # The Breaker is not asked again.
    assert sum(
        _AUTHOR not in call.user and _DEFENDER not in call.user
        for call in scripted.calls
    ) == 2
    assert _DEFENDER in scripted.calls[3].user
    # The failed call's partial write was restored before the re-ask.
    assert seen_at_reask == [False]
    assert test_file.is_file()

    summary, events = _summary_and_events(corpus)
    assert summary["status"] == "proceed"
    assert summary["transport_failure_rounds"] == 0
    round_summary = summary["rounds"][0]
    assert round_summary["sdk_transport_failure"] is False
    assert round_summary["admitted_findings"] == 1
    assert round_summary["test_author_attempts"] == 2
    record = round_summary["transport_reask"]
    assert record["schema_version"] == "crucible.breach.transport-reask.v1"
    assert record["round"] == 0
    assert record["role"] == "breach_test_author"
    assert record["reask_count"] == 1
    assert record["cause"] == "message_status:503"
    assert record["failed_slice_id"] == "breach_test_author_r0"
    assert record["failed_classification"] == "hard_fail_transport"
    assert record["failed_cost_usd"] == pytest.approx(0.01)
    assert record["restored_paths"] == ["tests/test_breach.py"]
    assert record["reask_classification"] == "success"
    assert record["reask_transport_failed"] is False
    assert record["reask_completed"] is True
    assert record["failed_implementation_ref"] in summary["implementation_refs"]
    assert summary["transport_reask_count"] == 1
    assert summary["transport_reasks"] == [record]
    statuses = _statuses(events)
    restored = statuses.index("incomplete_role_mutation_restored")
    begun = statuses.index("transport_reask")
    settled = statuses.index("transport_reask_result")
    assert restored < begun < settled
    begin_event = events[begun]
    assert begin_event["cause"] == "message_status:503"
    assert begin_event["failed_implementation_ref"] == (
        record["failed_implementation_ref"]
    )
    assert events[settled]["reask_completed"] is True


# ----------------------------------------------------------------------
# T5 is the updated test in tests/test_workflows_breach.py; the second
# failure with the witness shape:
# ----------------------------------------------------------------------


def test_second_transport_failure_ends_the_phase_as_today(
    tmp_path: Path, monkeypatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),
        _implementation_response(),
    ])
    _fail_calls(
        scripted, _AUTHOR, [_witness(), _witness()], write_before_failing=True,
    )
    _patch_backend(monkeypatch, scripted)
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 3
    assert len(scripted.calls) == 3
    assert not (tmp_path / "tests" / "test_breach.py").exists()
    summary, events = _summary_and_events(corpus)
    assert summary["status"] == "inconclusive_transport_failed"
    assert summary["transport_failure_rounds"] == 1
    round_summary = summary["rounds"][0]
    assert round_summary["sdk_transport_failure"] is True
    record = round_summary["transport_reask"]
    assert record["reask_transport_failed"] is True
    assert record["reask_completed"] is False
    assert summary["transport_reask_count"] == 1
    assert _statuses(events).count("incomplete_role_mutation_restored") == 2


# ----------------------------------------------------------------------
# T6-T8: exclusions and unknown usage at the call site
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "provider turn failed (status=failed, error_info=unauthorized): no",
        "unexpected status 401 Unauthorized: sign in again",
    ],
    ids=["error_code_unauthorized", "message_401"],
)
def test_refused_author_is_not_reasked(
    tmp_path: Path, monkeypatch, message: str,
):
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),
    ])
    _fail_calls(scripted, _AUTHOR, [_witness(message)])
    _patch_backend(monkeypatch, scripted)
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 3
    assert len(scripted.calls) == 2
    summary, events = _summary_and_events(corpus)
    assert summary["status"] == "inconclusive_transport_failed"
    _assert_no_reask(summary, events)


def test_unknown_usage_ends_on_accounting_without_reask(
    tmp_path: Path, monkeypatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),
    ])
    _fail_calls(scripted, _AUTHOR, [_witness(complete=False)])
    _patch_backend(monkeypatch, scripted)
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 3
    assert len(scripted.calls) == 2
    summary, events = _summary_and_events(corpus)
    assert summary["status"] == "incomplete_accounting"
    assert summary["rounds"][0]["skip_reason"] == "test_author_accounting_debt"
    _assert_no_reask(summary, events)


def test_content_rejected_author_is_not_reasked(tmp_path: Path, monkeypatch):
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),
    ])
    _fail_calls(scripted, _AUTHOR, [
        lambda invocation: _failed_result(
            invocation, "", error=ContentRejected(message="rejected"),
        ),
    ])
    _patch_backend(monkeypatch, scripted)
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 3
    assert len(scripted.calls) == 2
    summary, events = _summary_and_events(corpus)
    assert summary["rounds"][0]["test_author_classification"] == (
        "hard_fail_content_rejected"
    )
    _assert_no_reask(summary, events)


# ----------------------------------------------------------------------
# T13, T14, F3: budget and ledger
# ----------------------------------------------------------------------


def test_spent_budget_gives_no_reask(tmp_path: Path, monkeypatch):
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),
    ])
    _fail_calls(scripted, _AUTHOR, [_witness()])
    _patch_backend(monkeypatch, scripted)
    monkeypatch.chdir(tmp_path)

    # Breaker 0.01 plus the failed author's 0.01 reach the cap.
    assert _run(corpus, diff, "--budget-usd", "0.02") == 1
    assert len(scripted.calls) == 2
    summary, events = _summary_and_events(corpus)
    assert summary["status"] == "budget_exhausted"
    _assert_no_reask(summary, events)


@pytest.mark.parametrize(
    ("budget_usd", "reasked"),
    [("0.06", False), ("0.10", True)],
    ids=["one_and_a_half_times_the_failed_cost", "covers_the_failed_cost"],
)
def test_reask_needs_the_failed_calls_cost_as_its_floor(
    tmp_path: Path, monkeypatch, budget_usd: str, reasked: bool,
):
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),
        _implementation_response(),
        _implementation_response(),
        _judge_proceed(),
    ])
    # The failed author books 0.04; with the Breaker's 0.01 the remaining
    # budget is 0.01 under a 0.06 cap and 0.05 under a 0.10 cap.
    _fail_calls(scripted, _AUTHOR, [_witness(cost_usd=0.04)])
    _patch_backend(monkeypatch, scripted)
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    rc = _run(corpus, diff, "--budget-usd", budget_usd)
    summary, events = _summary_and_events(corpus)
    if reasked:
        assert rc == 0
        assert len(scripted.calls) == 5
        assert summary["status"] == "proceed"
        assert summary["transport_reask_count"] == 1
    else:
        assert rc == 3
        assert len(scripted.calls) == 2
        assert summary["status"] == "inconclusive_transport_failed"
        _assert_no_reask(summary, events)


def test_no_ledger_capacity_gives_no_reask(tmp_path: Path, monkeypatch):
    from crucible.workflows._development_budget import (
        DevelopmentBudgetLedger,
        DevelopmentBudgetPolicy,
        RoleAllocation,
    )

    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),
    ])
    _fail_calls(scripted, _AUTHOR, [_witness()])
    _patch_backend(monkeypatch, scripted)
    monkeypatch.chdir(tmp_path)
    previews: list[str] = []

    def no_capacity(self, role, *, requested_cost_usd=None):
        previews.append(role)
        return 0.0

    monkeypatch.setattr(
        DevelopmentBudgetLedger, "role_dispatch_capacity", no_capacity,
    )
    ledger = DevelopmentBudgetLedger(DevelopmentBudgetPolicy(
        task_budget_usd=10.0,
        planning_review_cap_usd=4.0,
        implementation_verifier_reserve_usd=5.0,
        contingency_usd=1.0,
        roles=tuple(
            RoleAllocation(
                role=role,
                group="implementation_verifier",
                max_calls=10,
                max_output_tokens=1_000,
                max_wall_seconds=60.0,
                max_cost_usd=6.0,
            )
            for role in ("impl_breaker", "breach_defender")
        ),
    ))

    assert _run(
        corpus, diff, "--budget-usd", "1.0", development_budget_ledger=ledger,
    ) == 3
    assert len(scripted.calls) == 2
    assert previews == ["breach_defender"]
    summary, events = _summary_and_events(corpus)
    assert summary["status"] == "inconclusive_transport_failed"
    _assert_no_reask(summary, events)


def _small_ledger():
    from crucible.workflows._development_budget import (
        DevelopmentBudgetLedger,
        DevelopmentBudgetPolicy,
        RoleAllocation,
    )

    return DevelopmentBudgetLedger(DevelopmentBudgetPolicy(
        task_budget_usd=10.0,
        planning_review_cap_usd=4.0,
        implementation_verifier_reserve_usd=5.0,
        contingency_usd=1.0,
        roles=tuple(
            RoleAllocation(
                role=role,
                group="implementation_verifier",
                max_calls=10,
                max_output_tokens=1_000,
                max_wall_seconds=60.0,
                max_cost_usd=6.0,
            )
            for role in ("impl_breaker", "breach_defender")
        ),
    ))


def test_ledger_capacity_below_the_failed_calls_cost_gives_no_reask(
    tmp_path: Path, monkeypatch,
):
    from crucible.workflows._development_budget import DevelopmentBudgetLedger

    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),
    ])
    # The failed author books 0.04; the ledger previews a positive 0.03.
    _fail_calls(scripted, _AUTHOR, [_witness(cost_usd=0.04)])
    _patch_backend(monkeypatch, scripted)
    monkeypatch.chdir(tmp_path)
    previews: list[str] = []

    def short_capacity(self, role, *, requested_cost_usd=None):
        previews.append(role)
        return 0.03

    monkeypatch.setattr(
        DevelopmentBudgetLedger, "role_dispatch_capacity", short_capacity,
    )

    assert _run(
        corpus, diff, "--budget-usd", "1.0",
        development_budget_ledger=_small_ledger(),
    ) == 3
    assert len(scripted.calls) == 2
    assert previews == ["breach_defender"]
    summary, events = _summary_and_events(corpus)
    assert summary["status"] == "inconclusive_transport_failed"
    _assert_no_reask(summary, events)


# ----------------------------------------------------------------------
# F7: the re-ask at the completion and repair sites; once per phase
# ----------------------------------------------------------------------


def test_completion_author_witness_is_reasked_and_the_loop_continues(
    tmp_path: Path, monkeypatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),  # clean end turn, no write
        _implementation_response(),  # failed completion
        _implementation_response(),  # completion re-ask
        _implementation_response(),  # Defender
        _judge_proceed(),
    ])
    _suppress_test_author_writes(scripted, attempts=1, stop_reason="end_turn")
    _fail_calls(scripted, _AUTHOR_COMPLETION, [_witness()])
    _patch_backend(monkeypatch, scripted)
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0
    assert len(scripted.calls) == 6
    assert _AUTHOR_COMPLETION in scripted.calls[2].user
    assert scripted.calls[3].user == scripted.calls[2].user
    assert scripted.calls[3].max_turns == scripted.calls[2].max_turns == 8
    assert _DEFENDER in scripted.calls[4].user
    summary, _events = _summary_and_events(corpus)
    assert summary["status"] == "proceed"
    round_summary = summary["rounds"][0]
    assert round_summary["test_author_completion_attempts"] == 1
    assert round_summary["sdk_transport_failure"] is False
    record = round_summary["transport_reask"]
    assert record["failed_slice_id"] == "breach_test_author_complete_r0_a1"
    assert record["reask_completed"] is True


def _patch_repair_gates(monkeypatch) -> None:
    from crucible.workflows import breach as breach_mod
    from crucible.workflows._build_verify import BuildVerifyOutcome

    outcomes = iter((
        BuildVerifyOutcome(
            "verify_failed", build=None,
            verify=_runner_result(
                returncode=2,
                diagnostic="test discovery failed: error[E0382]: moved value",
            ),
        ),
        BuildVerifyOutcome(
            "verify_failed", build=None,
            verify=_runner_result(
                "tests/test_breach.py::test_race_a FAILED", returncode=1,
            ),
        ),
        BuildVerifyOutcome(
            "success", build=None,
            verify=_runner_result("tests/test_breach.py::test_race_a PASSED"),
        ),
        BuildVerifyOutcome("success", build=None, verify=_runner_result()),
    ))
    monkeypatch.setattr(
        breach_mod._build_verify, "build_and_verify",
        _contract_aware_build_verify_stub(
            lambda *args, **kwargs: next(outcomes)
        ),
    )


def test_repair_author_witness_is_reasked_and_the_loop_continues(
    tmp_path: Path, monkeypatch,
):
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),  # initial author
        _implementation_response(),  # failed repair
        _implementation_response(),  # repair re-ask
        _implementation_response(),  # Defender
        _judge_proceed(),
    ])
    _fail_calls(scripted, _AUTHOR_REPAIR, [_witness()])
    _patch_backend(monkeypatch, scripted)
    _patch_repair_gates(monkeypatch)
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0
    assert len(scripted.calls) == 6
    assert _AUTHOR_REPAIR in scripted.calls[2].user
    assert scripted.calls[3].user == scripted.calls[2].user
    assert _DEFENDER in scripted.calls[4].user
    summary, _events = _summary_and_events(corpus)
    assert summary["status"] == "proceed"
    round_summary = summary["rounds"][0]
    assert round_summary["test_author_repair_attempts"] == 1
    assert round_summary["sdk_transport_failure"] is False
    record = round_summary["transport_reask"]
    assert record["failed_slice_id"] == "breach_test_author_repair_r0_a1"
    # The repair's own baseline (the initial author's test) was kept.
    assert record["restored_paths"] == []


def test_only_one_reask_per_attack_phase(tmp_path: Path, monkeypatch):
    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),  # failed initial author
        _implementation_response(),  # re-ask
        _implementation_response(),  # failed repair: not asked again
    ])
    _fail_calls(scripted, _AUTHOR_INITIAL, [_witness()])
    _fail_calls(scripted, _AUTHOR_REPAIR, [_witness()])
    _patch_backend(monkeypatch, scripted)
    _patch_repair_gates(monkeypatch)
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 3
    assert len(scripted.calls) == 4
    summary, events = _summary_and_events(corpus)
    assert summary["status"] == "inconclusive_transport_failed"
    assert summary["transport_reask_count"] == 1
    record = summary["rounds"][0]["transport_reask"]
    assert record["failed_slice_id"] == "breach_test_author_r0"
    assert record["reask_completed"] is True
    assert _statuses(events).count("transport_reask") == 1


# ----------------------------------------------------------------------
# T12: a run that never takes the path is unchanged
# ----------------------------------------------------------------------

# Taken from the unchanged code (the commit this change starts from) with
# the same scripted run; content hashes and the checkout path are masked.
_GOLDEN_EVENT_STATUSES: list[str] = [
    "None",
]
_GOLDEN_SUMMARY = (
    "{\"authority_digest\": null, \"authority_view\": null, \"costs\": {\"accoun"
    "ting_debt\": false, \"accounting_debt_by_role\": {}, \"by_backend\": {\"st"
    "ub\": 0.04}, \"by_model\": {\"stub-model-v1\": 0.04}, \"by_role\": {\"breach"
    "_defender\": {\"backends\": [\"stub\"], \"calls\": 2, \"cost_usd\": 0.02, \"in"
    "put_tokens\": 20, \"models\": [\"stub-model-v1\"], \"output_tokens\": 40}, "
    "\"breach_judge\": {\"backends\": [\"stub\"], \"calls\": 1, \"cost_usd\": 0.01,"
    " \"input_tokens\": 10, \"models\": [\"stub-model-v1\"], \"output_tokens\": 2"
    "0}, \"impl_breaker\": {\"backends\": [\"stub\"], \"calls\": 1, \"cost_usd\": 0"
    ".01, \"input_tokens\": 10, \"models\": [\"stub-model-v1\"], \"output_tokens"
    "\": 20}}, \"max_cost_usd\": null, \"remaining_usd\": null, \"rollup_incomp"
    "lete\": false, \"total_input_tokens\": 40, \"total_output_tokens\": 80, \""
    "total_usd\": 0.04, \"unloaded_refs\": 0}, \"final_workspace_diff_ref\": \""
    "sha256:<hash>\", \"final_workspace_files\": [\"file\", \"tests/test_breach"
    ".py\"], \"implementation_refs\": [\"sha256:<hash>\", \"sha256:<hash>\"], \"l"
    "ifecycle_deferred_to_parent\": false, \"max_rounds\": 1, \"persistence\":"
    " {}, \"response_retry_budget\": 8, \"rounds\": [{\"accounting_debt\": [], "
    "\"admitted_findings\": 1, \"advisory_findings\": [], \"advisory_findings_"
    "count\": 0, \"attack_ledger\": [{\"attack_id\": \"race_a\", \"generated_orac"
    "le\": {\"text\": \"The race_a invariant remains true.\", \"trust\": \"genera"
    "ted_non_evidentiary\"}, \"post_fix\": {\"evidence\": {\"matched_lines\": [\""
    "tests/test_breach.py::test_race_a PASSED\"], \"phase\": \"post_fix\", \"re"
    "cords\": [{\"id\": \"tests/test_breach.py::test_race_a\", \"language\": \"py"
    "thon\", \"line\": \"tests/test_breach.py::test_race_a PASSED\", \"status\":"
    " \"passed\"}], \"returncode\": 0, \"runner\": \"tests.named_attack_runner\","
    " \"source\": \"runner_structured_observations\"}, \"status\": \"passed\"}, \""
    "pre_fix\": {\"evidence\": {\"matched_lines\": [\"tests/test_breach.py::tes"
    "t_race_a FAILED\"], \"phase\": \"pre_fix\", \"records\": [{\"id\": \"tests/tes"
    "t_breach.py::test_race_a\", \"language\": \"python\", \"line\": \"tests/test"
    "_breach.py::test_race_a FAILED\", \"status\": \"failed\"}], \"returncode\":"
    " 1, \"runner\": \"tests.named_attack_runner\", \"source\": \"runner_structu"
    "red_observations\"}, \"status\": \"failed\"}}], \"authority_admissions\": ["
    "], \"authority_digest\": null, \"authority_errors\": [], \"authority_repa"
    "irs\": [], \"breaker_findings\": 1, \"build_classification\": \"success\", "
    "\"cost_usd\": 0.04, \"defender_classification\": \"hard_fail_empty_diff\","
    " \"defender_diff_ref\": \"sha256:<hash>\", \"defender_files_modified\": [\""
    "file\"], \"defender_recovery_attempts\": 0, \"defender_terminal_disposit"
    "ion\": \"clear\", \"dismissed_attack_ids\": [\"race_a\"], \"judge_findings\":"
    " 1, \"observation_failure\": null, \"post_fix_classification\": \"success"
    "\", \"pre_fix_classification\": \"verify_failed\", \"round\": 0, \"sdk_trans"
    "port_failure\": false, \"skip_reason\": null, \"test_author_attempts\": 1"
    ", \"test_author_classification\": \"success\", \"test_author_completion_a"
    "ttempts\": 0, \"test_author_missing_node_completion_attempts\": 0, \"tes"
    "t_author_repair_attempts\": 0, \"test_author_terminal_disposition\": \"c"
    "lear\", \"workspace_diff_ref\": \"sha256:<hash>\"}], \"rounds_run\": 1, \"sp"
    "ent_usd\": 0.04, \"status\": \"proceed\", \"stripped_dismissed_tests\": 0, "
    "\"test_file\": \"<root>/tests/test_breach.py\", \"transport_failure_round"
    "s\": 0, \"version\": 5}"
)
_GOLDEN_EMPTY_ROUND_KEYS: list[str] = [
    "round",
    "breaker_findings",
    "advisory_findings_count",
    "advisory_findings",
    "admitted_findings",
    "authority_digest",
    "authority_admissions",
    "authority_errors",
    "authority_repairs",
    "defender_classification",
    "defender_files_modified",
    "defender_diff_ref",
    "workspace_diff_ref",
    "test_author_classification",
    "test_author_terminal_disposition",
    "test_author_attempts",
    "test_author_completion_attempts",
    "test_author_repair_attempts",
    "test_author_missing_node_completion_attempts",
    "defender_recovery_attempts",
    "defender_terminal_disposition",
    "pre_fix_classification",
    "post_fix_classification",
    "attack_ledger",
    "observation_failure",
    "judge_findings",
    "dismissed_attack_ids",
    "build_classification",
    "cost_usd",
    "accounting_debt",
    "sdk_transport_failure",
    "skip_reason",
]

_HASH_RE = re.compile(r"sha256:[0-9a-f]{64}")


def _masked(summary: dict, root: Path) -> str:
    text = json.dumps(summary, sort_keys=True)
    text = text.replace(str(root), "<root>")
    return _HASH_RE.sub("sha256:<hash>", text)


def test_completed_author_path_is_unchanged(tmp_path: Path, monkeypatch):
    from crucible.workflows.breach import _RoundState, _round_state_summary

    corpus, diff = _setup_corpus(tmp_path)
    scripted = ScriptedBackend([
        _breaker_with_attacks("race_a"),
        _implementation_response(),
        _implementation_response(),
        _judge_proceed(),
    ])
    _patch_backend(monkeypatch, scripted)
    _patch_named_attack_runs(monkeypatch, "race_a")
    monkeypatch.chdir(tmp_path)

    assert _run(corpus, diff) == 0
    assert len(scripted.calls) == 4
    summary, events = _summary_and_events(corpus)
    _assert_no_reask(summary, events)
    assert _statuses(events) == _GOLDEN_EVENT_STATUSES
    assert _masked(summary, tmp_path) == _GOLDEN_SUMMARY
    assert list(_round_state_summary(_RoundState(round_index=0))) == (
        _GOLDEN_EMPTY_ROUND_KEYS
    )



# ----------------------------------------------------------------------
# With the deferral of a blocked failed attack to a later tier
# ----------------------------------------------------------------------

_ISSUE = (
    "The issue discusses both the required behavior and a staged legacy option."
)
_REFUSED = "unexpected status 401 Unauthorized: sign in again"


def _fail_author_calls(
    scripted: ScriptedBackend, failing: dict[int, str],
) -> None:
    """Fail the Test Author calls numbered (from 1) in ``failing`` with the
    given message, after the call has written its files."""

    original_invoke = scripted.invoke
    seen = 0

    def invoke(invocation: Invocation) -> InvocationResult:
        nonlocal seen
        if _AUTHOR not in invocation.user:
            return original_invoke(invocation)
        seen += 1
        if seen not in failing:
            return original_invoke(invocation)
        original_invoke(invocation)
        return _failed_result(invocation, failing[seen])

    scripted.invoke = invoke


def _owed_destination_run(
    tmp_path: Path, monkeypatch, *, second_fails: bool,
):
    """A destination breach owing ``race_a`` whose own Breaker admits
    ``race_b``; its first Test Author call fails on the witness shape."""

    from crucible.workflows import breach as breach_mod

    from .test_workflows_breach import (
        _AUTHORITY_REQUIREMENT,
        _authority_response,
        _breach_run_files,
        _entailment_response,
    )
    from .test_workflows_breach_attack_deferral import (
        _ENGINE_REQUIREMENT,
        _authority_args,
        _destination_dag,
        _engine_directive,
        _owed_record,
    )

    dag = _destination_dag()
    corpus, diff = _setup_corpus(tmp_path, intent=_ISSUE, tier_dag=dag)
    responses = [
        _breaker_with_attacks("race_b"),
        _authority_response(
            {"race_b": "compatible"},
            location_overrides={"race_b": "slice:engine-fix"},
            excerpt_overrides={"race_b": _ENGINE_REQUIREMENT},
        ),
        # The destination slice's own root requirement.
        _entailment_response({"race_b": "entailed"}).replace(
            "requirement:source-fix:0", "requirement:engine-fix:0",
        ).replace(
            json.dumps(_AUTHORITY_REQUIREMENT), json.dumps(_ENGINE_REQUIREMENT),
        ),
        _implementation_response(),  # failed author
        _implementation_response(),  # re-ask
    ]
    if not second_fails:
        responses += [_implementation_response(), _judge_proceed()]
    scripted = ScriptedBackend(responses)
    _fail_author_calls(
        scripted,
        {1: _WITNESS, 2: _WITNESS} if second_fails else {1: _WITNESS},
    )
    _patch_backend(monkeypatch, scripted)
    _patch_named_attack_runs(monkeypatch, "race_a", "race_b")
    monkeypatch.chdir(tmp_path)
    rc = breach_mod.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        *_authority_args(
            tmp_path,
            tier_id="t1",
            directive=_engine_directive(("file",)),
            owed_attacks=(_owed_record(dag=dag),),
        ),
    ])
    summary, _outcome, events = _breach_run_files(corpus)
    return rc, summary, events, scripted


def test_reask_authors_the_owed_attack_with_the_rounds_own_attacks(
    tmp_path: Path, monkeypatch,
):
    rc, summary, events, scripted = _owed_destination_run(
        tmp_path, monkeypatch, second_fails=False,
    )

    authors = [call for call in scripted.calls if _AUTHOR in call.user]
    assert len(authors) == 2
    failed, reask = authors
    # One directive: the owed attack and the round's own admitted attack.
    assert reask.user == failed.user
    assert reask.system == failed.system
    assert reask.max_turns == failed.max_turns
    assert "race_a" in reask.user and "race_b" in reask.user
    round_summary = summary["rounds"][0]
    assert round_summary["admitted_findings"] == 2
    assert round_summary["transport_reask"]["reask_completed"] is True
    assert round_summary["sdk_transport_failure"] is False
    assert summary["transport_reask_count"] == 1
    assert rc == 0
    assert summary["status"] == "proceed"
    assert summary["owed_attacks"] == [{
        "attack_id": "race_a", "source_tier_id": "t0", "status": "observed",
    }]


def test_second_failure_leaves_the_owed_attack_unobserved(
    tmp_path: Path, monkeypatch,
):
    rc, summary, events, scripted = _owed_destination_run(
        tmp_path, monkeypatch, second_fails=True,
    )

    assert rc == 3
    assert summary["status"] == "inconclusive_transport_failed"
    assert summary["transport_failure_rounds"] == 1
    assert not any(_DEFENDER in call.user for call in scripted.calls)
    round_summary = summary["rounds"][0]
    assert round_summary["sdk_transport_failure"] is True
    assert round_summary["transport_reask"]["reask_transport_failed"] is True
    assert summary["owed_attacks"] == [{
        "attack_id": "race_a", "source_tier_id": "t0", "status": "unobserved",
    }]
    assert "attack_deferral" not in summary
    assert "attack_deferral_discarded" not in summary


def _source_run(tmp_path: Path, monkeypatch, *, failing: dict[int, str]):
    """The deferral's source breach (two-tier plan, a blocked Defender
    naming a later tier's file) with the capability on."""

    import dataclasses

    from assay import Message

    from crucible.workflows import breach as breach_mod
    from crucible.workflows._build_verify import BuildVerifyOutcome

    from .test_workflows_breach import (
        _authority_response,
        _blocked_implementation_result,
        _breach_run_files,
        _entailment_response,
    )
    from .test_workflows_breach_attack_deferral import (
        _ENGINE_REPORT,
        _authority_args,
        _cannot_fix,
        _two_tier_dag,
    )

    corpus, diff = _setup_corpus(
        tmp_path, intent=_ISSUE, tier_dag=_two_tier_dag(),
    )
    source = tmp_path / "file"
    source_before = source.read_bytes()
    responses = [
        _breaker_with_attacks("race_a"),
        _authority_response({"race_a": "compatible"}),
        _entailment_response({"race_a": "entailed"}),
        *(_implementation_response() for _ in range(1 + len(failing))),
    ]
    if 2 not in failing:
        responses += [_implementation_response(), _cannot_fix()]
    scripted = ScriptedBackend(responses)
    original_invoke = scripted.invoke

    def blocked_defender(invocation: Invocation) -> InvocationResult:
        if (
            _DEFENDER not in invocation.user
            or "defender_terminal_report" in invocation.user
        ):
            return original_invoke(invocation)
        scripted.calls.append(invocation)
        scripted._responses.pop(0)
        return dataclasses.replace(
            _blocked_implementation_result(invocation),
            final_message=_ENGINE_REPORT,
            transcript=(
                Message(role="user", content=invocation.user),
                Message(role="assistant", content=_ENGINE_REPORT),
            ),
        )

    scripted.invoke = blocked_defender
    _fail_author_calls(scripted, failing)
    _patch_backend(monkeypatch, scripted)
    failed = BuildVerifyOutcome(
        "verify_failed", build=None,
        verify=_runner_result(
            "tests/test_breach.py::test_race_a FAILED", returncode=1,
        ),
    )
    monkeypatch.setattr(
        breach_mod._build_verify, "build_and_verify",
        _contract_aware_build_verify_stub(lambda *a, **k: failed),
    )
    monkeypatch.chdir(tmp_path)
    rc = breach_mod.main(
        [
            "--spec", str(corpus.spec_dir),
            "--diff", str(diff),
            "--max-rounds", "1",
            *_authority_args(tmp_path),
        ],
        attack_deferral=True,
    )
    summary, outcome, events = _breach_run_files(corpus)
    assert source.read_bytes() == source_before
    assert not (tmp_path / "tests" / "test_breach.py").exists()
    return rc, summary, outcome, events, scripted


def test_reasked_author_then_blocked_defender_still_defers(
    tmp_path: Path, monkeypatch,
):
    from crucible.workflows import tier as tier_mod

    from .test_workflows_breach_attack_deferral import _two_tier_dag

    (tmp_path / "plain").mkdir()
    (tmp_path / "reask").mkdir()
    plain = _source_run(tmp_path / "plain", monkeypatch, failing={})
    rc, summary, outcome, events, scripted = _source_run(
        tmp_path / "reask", monkeypatch, failing={1: _WITNESS},
    )

    assert rc == plain[0] == 3
    assert summary["status"] == plain[1]["status"] == "incomplete"
    assert outcome["terminal_class"] == plain[2]["terminal_class"]
    assert summary["transport_failure_rounds"] == 0
    round_summary = summary["rounds"][0]
    assert round_summary["sdk_transport_failure"] is False
    assert round_summary["skip_reason"] == "defender_implementer_terminal"
    assert round_summary["transport_reask"]["reask_completed"] is True
    # The same proposal as without the re-ask, on the same round.
    record = summary["attack_deferral"]
    assert record == plain[1]["attack_deferral"]
    assert round_summary["attack_deferral"] == record
    assert "attack_deferral_discarded" not in summary
    # The tier accepts it under its own checks, unchanged by the re-ask.
    assert tier_mod._breach_attack_deferral_refusal(
        breach_summary=summary, tier_id="t0", tier_dag=_two_tier_dag(),
    ) == (record, None)
    statuses = _statuses(events)
    assert statuses.index("transport_reask_result") < statuses.index(
        "attack_deferral_proposed"
    )


def test_second_author_failure_proposes_no_deferral(
    tmp_path: Path, monkeypatch,
):
    rc, summary, outcome, events, scripted = _source_run(
        tmp_path, monkeypatch, failing={1: _WITNESS, 2: _WITNESS},
    )

    assert rc == 3
    assert summary["status"] == "inconclusive_transport_failed"
    assert not any(_DEFENDER in call.user for call in scripted.calls)
    assert summary["rounds"][0]["transport_reask"][
        "reask_transport_failed"
    ] is True
    assert "attack_deferral" not in summary
    assert "attack_deferral_discarded" not in summary
    assert "attack_deferral" not in summary["rounds"][0]
    assert "attack_deferral_proposed" not in _statuses(events)


def _owed_two_rounds(
    tmp_path: Path, monkeypatch, *, failing: dict[int, str],
):
    """A destination breach owing ``race_a`` over two rounds; the Judge
    confirms the attack in round 0, so round 1 authors it again."""

    from crucible.workflows import breach as breach_mod

    from .test_workflows_breach import (
        _breach_run_files,
        _breaker_clean,
        _judge_confirms,
        _patch_repeated_named_attack_runs,
    )
    from .test_workflows_breach_attack_deferral import (
        _authority_args,
        _destination_dag,
        _engine_directive,
        _owed_record,
    )

    dag = _destination_dag()
    corpus, diff = _setup_corpus(tmp_path, intent=_ISSUE, tier_dag=dag)
    responses = [_breaker_clean(), _implementation_response()]
    if 1 in failing:
        responses.append(_implementation_response())  # re-ask
    responses += [
        _implementation_response(),  # Defender
        _judge_confirms("race_a"),
        _breaker_clean(),
        _implementation_response(),  # round 1 author
    ]
    scripted = ScriptedBackend(responses)
    _fail_author_calls(scripted, failing)
    _patch_backend(monkeypatch, scripted)
    _patch_repeated_named_attack_runs(monkeypatch, "race_a", 2)
    monkeypatch.chdir(tmp_path)
    rc = breach_mod.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "2",
        *_authority_args(
            tmp_path,
            tier_id="t1",
            directive=_engine_directive(("file",)),
            owed_attacks=(_owed_record(dag=dag),),
        ),
    ])
    summary, _outcome, events = _breach_run_files(corpus)
    return rc, summary, events, scripted


def test_one_reask_per_phase_across_rounds_with_owed_attacks(
    tmp_path: Path, monkeypatch,
):
    (tmp_path / "today").mkdir()
    (tmp_path / "reask").mkdir()
    # Today's path: round 0 completes, round 1's author fails on a refusal
    # that is never re-asked.
    today = _owed_two_rounds(
        tmp_path / "today", monkeypatch, failing={2: _REFUSED},
    )
    rc, summary, events, scripted = _owed_two_rounds(
        tmp_path / "reask", monkeypatch, failing={1: _WITNESS, 3: _WITNESS},
    )

    authors = [call for call in scripted.calls if _AUTHOR in call.user]
    # Round 0: failed + re-ask; round 1: one failed call, not asked again.
    assert len(authors) == 3
    assert all("race_a" in call.user for call in authors)
    assert len(summary["rounds"]) == 2
    first, second = summary["rounds"]
    assert first["transport_reask"]["reask_completed"] is True
    assert first["sdk_transport_failure"] is False
    assert "transport_reask" not in second
    assert second["sdk_transport_failure"] is True
    assert summary["transport_reask_count"] == 1
    assert _statuses(events).count("transport_reask") == 1
    # Round 1 ends the phase as a failed round 1 ends it today.
    today_rc, today_summary, today_events, _scripted = today
    _assert_no_reask(today_summary, today_events)
    assert rc == today_rc
    assert summary["status"] == today_summary["status"]
    assert summary["transport_failure_rounds"] == (
        today_summary["transport_failure_rounds"]
    )
    assert summary["owed_attacks"] == today_summary["owed_attacks"] == [{
        "attack_id": "race_a", "source_tier_id": "t0", "status": "unobserved",
    }]
