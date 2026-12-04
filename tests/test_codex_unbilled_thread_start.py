# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A Codex ``thread/start`` refused before any thread existed books zero.

The app-server can answer the ``thread/start`` request itself with a protocol
error (for example while its configuration is still loading). No thread id was
returned and no turn was sent, so nothing can have been billed. The adapter
books that attempt as one exact zero segment under a typed reason, retries it
inside the existing retry budget, and keeps the call's accounting complete.
Every other failure keeps its unknown usage and its retry-boundary debt.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from assay import (
    ExecutionCompleteness,
    Invocation,
    Usage,
    UsagePricingEvidence,
    UsagePricingSegment,
)
from crucible.backends import codex as codex_mod
from crucible.backends.codex import CodexBackend, _attempt_proven_unbilled
from crucible.common.cost import CostAccumulator
from crucible.tests.test_backends_codex import (
    _clean_completed_identity_events,
    _policy,
)
from crucible.workflows import architect as arch

_TASK = "write the parser"
_THREAD = "thread-1"
_UNBILLED = codex_mod._UNBILLED_THREAD_START_EVENT_NAME


def _run(monkeypatch, tmp_path, modes, *, retry_budget=3):
    """Drive ``invoke`` with one scripted fake app-server client per attempt."""

    sdk = pytest.importorskip("codex_app_server_sdk")
    from codex_app_server_sdk.errors import (
        CodexProtocolError,
        CodexTransportError,
    )

    auth = tmp_path / "auth.json"
    auth.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(codex_mod, "_resolve_codex_auth_path", lambda: auth)
    monkeypatch.setattr(
        codex_mod.CodexBackend, "_ensure_mcp_server_running", lambda self: None
    )

    async def no_sleep(_seconds):
        return None

    monkeypatch.setattr(codex_mod.asyncio, "sleep", no_sleep)
    script = iter(modes)
    log = SimpleNamespace(starts=0, resumes=[], prompts=[])

    class _Handle:
        def __init__(self, client, thread_id, defaults=None, *, resumed=False):
            self.client = client
            self.thread_id = thread_id
            self.resumed = resumed

        async def chat_once(self, prompt, turn_overrides=None):
            log.prompts.append(prompt)
            if self.client.mode == "turn_rejected":
                raise CodexProtocolError("turn failed", code=-32600)
            events = _clean_completed_identity_events(resumed=self.resumed)
            for event in events:
                self.client._apply_event_to_session(None, event)
            return SimpleNamespace(
                final_text='{"passed": true}',
                raw_events=events,
                thread_id=_THREAD,
                turn_id="turn-new",
            )

    class _Client:
        def __init__(self, mode):
            self.mode = mode

        @classmethod
        def connect_stdio(cls, **_kwargs):
            return cls(next(script))

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, *_rest):
            if self.mode == "late_read_error" and exc_type is None:
                raise CodexTransportError("failed reading from stdio transport")
            return False

        async def initialize(self, _params=None):
            return None

        def set_approval_handler(self, _handler):
            return None

        def _apply_event_to_session(self, _session, _event):
            return None

        async def request(self, method, _params):
            assert method == "thread/start"
            log.starts += 1
            if self.mode == "start_rejected":
                raise CodexProtocolError(
                    "thread/start failed: configuration unavailable",
                    code=-32600,
                )
            if self.mode == "start_read_error":
                raise CodexTransportError("failed reading from stdio transport")
            return {"thread": {"id": _THREAD}}

        async def resume_thread(self, thread_id, overrides=None):
            log.resumes.append(thread_id)
            return _Handle(self, thread_id, resumed=True)

    monkeypatch.setattr(sdk, "CodexClient", _Client)
    monkeypatch.setattr(sdk, "ThreadHandle", _Handle)
    result = CodexBackend(cwd=str(tmp_path)).invoke(
        Invocation(
            system="sys",
            user=_TASK,
            tools=(),
            max_turns=2,
            budget_usd=1.0,
            policy=_policy(retry_budget=retry_budget, timeout_seconds=30.0),
        )
    )
    return result, log


def _event_names(result, kind):
    assert result.execution_trace is not None
    return [
        event.name for event in result.execution_trace.events if event.kind == kind
    ]


def _tier_projection(result):
    costs = CostAccumulator()
    costs.record(
        role="impl_breaker",
        usage=result.usage,
        backend_name="codex",
        model="model-a",
        pricing_evidence=result.pricing_evidence,
    )
    summary = costs.to_dict()
    return summary, arch._pricing_summary_projection(summary, label="tier t9")


@pytest.mark.parametrize(
    "modes",
    [
        ("start_rejected", "clean"),
        ("start_rejected", "start_rejected", "clean"),
    ],
    ids=["one-refusal", "two-refusals"],
)
def test_refused_thread_start_is_retried_and_the_call_stays_complete(
    monkeypatch, tmp_path, modes
):
    result, log = _run(monkeypatch, tmp_path, modes)

    refusals = len(modes) - 1
    assert result.error is None
    assert result.stop_reason == "end_turn"
    assert log.starts == len(modes)
    assert log.resumes == []
    # Nothing ran on a refused start, so the fresh thread gets the task verbatim.
    assert log.prompts == [_TASK]
    assert (result.usage.input_tokens, result.usage.output_tokens) == (20, 5)
    assert result.completeness.token_usage_complete is True
    assert result.completeness.cost_complete is True
    assert result.completeness.terminal_complete is True
    evidence = result.pricing_evidence
    assert evidence is not None and evidence.complete is True
    assert evidence.reconciles(result.usage)
    zero = evidence.segments[:refusals]
    assert all(segment.cost_usd == 0 for segment in zero)
    assert all(segment.input_tokens == segment.output_tokens == 0 for segment in zero)
    assert _event_names(result, "usage").count(_UNBILLED) == refusals
    assert len(_event_names(result, "retry")) == refusals


def test_refused_thread_start_without_retry_left_is_a_complete_zero(
    monkeypatch, tmp_path
):
    result, log = _run(monkeypatch, tmp_path, ("start_rejected",), retry_budget=1)

    assert log.starts == 1
    assert log.prompts == []
    assert result.error is not None
    assert result.error.kind == "transport"
    assert result.error.retriable is True
    assert "code=-32600" in result.error.message
    assert result.usage == Usage()
    assert result.completeness.token_usage_complete is True
    assert result.completeness.cost_complete is True
    assert result.completeness.terminal_complete is False
    assert result.pricing_evidence is not None
    assert result.pricing_evidence.complete is True
    assert _event_names(result, "usage") == [_UNBILLED]
    assert _attempt_proven_unbilled(result) is True


def test_architect_pricing_reconciles_a_retried_refused_start(
    monkeypatch, tmp_path
):
    result, _log = _run(monkeypatch, tmp_path, ("start_rejected", "clean"))

    summary, projection = _tier_projection(result)
    assert projection.valid, projection.error
    assert summary["accounting_debt"] is False


def test_architect_pricing_still_fails_after_a_retried_read_error(
    monkeypatch, tmp_path
):
    result, log = _run(monkeypatch, tmp_path, ("late_read_error", "clean"))

    # The read error after a served turn was retried by resuming its thread.
    assert log.starts == 1
    assert log.resumes == [_THREAD]
    assert result.error is None
    assert result.completeness.token_usage_complete is False
    assert result.completeness.cost_complete is False
    assert result.pricing_evidence is not None
    assert result.pricing_evidence.complete is False
    assert _UNBILLED not in _event_names(result, "usage")
    _summary, projection = _tier_projection(result)
    assert not projection.valid
    assert "incomplete" in (projection.error or "")


def test_turn_level_protocol_error_after_a_thread_id_still_halts(
    monkeypatch, tmp_path
):
    result, log = _run(monkeypatch, tmp_path, ("turn_rejected",))

    assert log.starts == 1
    assert log.prompts == [_TASK]
    assert result.error is not None
    assert result.error.kind == "transport"
    assert result.error.retriable is False
    assert result.completeness.token_usage_complete is False
    assert result.completeness.cost_complete is False
    assert result.pricing_evidence is not None
    assert result.pricing_evidence.complete is False
    assert _UNBILLED not in _event_names(result, "usage")
    assert _attempt_proven_unbilled(result) is False


def test_transport_failure_during_thread_start_keeps_unknown_usage(
    monkeypatch, tmp_path
):
    result, log = _run(monkeypatch, tmp_path, ("start_read_error", "clean"))

    assert log.starts == 1
    assert result.error is not None
    assert result.error.retriable is False
    assert "automatic retry suppressed" in result.error.message
    assert result.completeness.token_usage_complete is False
    assert result.completeness.cost_complete is False
    assert result.pricing_evidence is not None
    assert result.pricing_evidence.complete is False
    assert _UNBILLED not in _event_names(result, "usage")


def test_typed_reason_alone_does_not_exempt_an_attempt(monkeypatch, tmp_path):
    result, _log = _run(monkeypatch, tmp_path, ("start_rejected",), retry_budget=1)
    assert _attempt_proven_unbilled(result) is True

    paid = UsagePricingSegment(
        input_tokens=1,
        output_tokens=0,
        cache_creation_tokens=0,
        cache_read_tokens=0,
        cost_usd=0.0,
    )
    assert not _attempt_proven_unbilled(
        replace(
            result,
            usage=Usage(input_tokens=1),
            pricing_evidence=UsagePricingEvidence(segments=(paid,), complete=True),
        )
    )
    assert not _attempt_proven_unbilled(
        replace(
            result,
            completeness=ExecutionCompleteness(
                token_usage_complete=False,
                cost_complete=False,
                terminal_complete=False,
                trace_complete=True,
            ),
            pricing_evidence=UsagePricingEvidence(segments=(), complete=False),
        )
    )
    assert result.execution_trace is not None
    assert not _attempt_proven_unbilled(
        replace(
            result,
            execution_trace=replace(
                result.execution_trace,
                events=tuple(
                    replace(event, name="partial") if event.kind == "usage" else event
                    for event in result.execution_trace.events
                ),
            ),
        )
    )
