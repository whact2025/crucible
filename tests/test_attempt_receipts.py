# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Offline dispatches through the real retry owner and private SDK sink."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import (
    BackendExecutionEvent,
    BackendPolicy,
    Invocation,
    TransportError,
    Usage,
    UsagePricingEvidence,
    UsagePricingSegment,
)
from crucible.backends import codex, pricing
from crucible.backends._attempt_receipts import AttemptReceiptError, AttemptRecorder
from crucible.backends._physical_telemetry import PhysicalUsageResponse, emit_physical_usage_attempt

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux mount identity")


def _reply(backend, *, text="done", tokens=8, error=None):
    counts = dict(
        input_tokens=tokens, output_tokens=2, cache_creation_tokens=0, cache_read_tokens=1,
    )
    charge = pricing.pricing_for_model(backend.model).compute_cost(**counts)
    emit_physical_usage_attempt(
        backend="codex", source="codex_app_server.raw_response_completed.usage.v1",
        complete=True,
        responses=(PhysicalUsageResponse(
            response_ordinal=0, input_tokens=tokens, output_tokens=2, cache_read_tokens=1,
            reported_cache_write_tokens=0, cache_write_field_state="present",
            cache_write_interpretation="raw_response_explicit_zero",
        ),),
    )
    return backend._result_with_evidence(
        final_message=text, transcript=(), usage=Usage(**counts, cost_usd=charge),
        stop_reason="error" if error else "end_turn", error=error,
        token_usage_complete=True, cost_complete=True, terminal_complete=True,
        pricing_evidence=UsagePricingEvidence(
            segments=(UsagePricingSegment(**counts, cost_usd=charge),), complete=True,
        ),
        events=[
            BackendExecutionEvent(0, "request", "codex_app_server"),
            BackendExecutionEvent(1, "usage", "complete"),
        ],
        tool_authority_digest=backend._attached_tool_authority_digest(),
    )


def _invocation():
    return Invocation(
        system="synthetic-system", user="synthetic-input", tools=(), max_turns=2,
        budget_usd=1.0, policy=BackendPolicy(
            retry_budget=3, timeout_seconds=30, on_cancellation="raise", on_max_turns="raise",
        ),
    )


def _recorder(path):
    return AttemptRecorder(
        path, run_id=path.name, spec_digest="sha256:" + "a" * 64,
        routing_digest="sha256:" + "b" * 64,
    )


def _records(root: Path, kind: str) -> list[dict]:
    return [
        json.loads(path.read_bytes())
        for path in sorted((root / "attempt_receipts").glob(f"*_{kind}.json"))
    ]


@pytest.fixture
def backend(tmp_path, monkeypatch):
    monkeypatch.setattr(codex, "_require_app_server_sdk", lambda: None)
    monkeypatch.setattr(pricing, "load_pricing", lambda: pricing.DEFAULT_PRICING)
    sleep = asyncio.sleep

    async def no_backoff(delay):
        await sleep(0)

    async def no_transport(*args, **kwargs):
        pytest.fail("synthetic dispatch required")

    monkeypatch.setattr(asyncio, "sleep", no_backoff)
    monkeypatch.setattr(codex.CodexBackend, "_invoke_once", no_transport)
    adapter = codex.CodexBackend(log_dir=tmp_path)
    yield adapter
    adapter.close()


def test_start_precedes_dispatch_and_only_typed_evidence_survives(backend, tmp_path, monkeypatch):
    async def once(*args, **kwargs):
        starts = _records(tmp_path, "start")
        assert len(starts) == 1 and starts[0]["attempt"] == 0
        return _reply(backend, text="synthetic-output")

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        result = recorder.call(role="plan_planner", backend=backend).invoke(_invocation())
        backend.close()
        recorder.verify()
    assert recorder.summary()["complete"]
    (attempt,) = _records(tmp_path, "terminal")
    (logical,) = _records(tmp_path, "logical")
    assert attempt["source"] == "returned" and attempt["diagnostic"]["scope"] == "attempt"
    assert attempt["result"] == logical["result"]
    assert [e["kind"] for e in attempt["result"]["events"]] == ["request", "usage", "terminal"]
    assert attempt["result"]["usage"]["cost_usd"] == result.usage.cost_usd
    assert attempt["result"]["pricing_evidence"]["complete"]
    assert all(
        b"synthetic-" not in path.read_bytes() and (path.stat().st_mode & 0o777) == 0o600
        for path in (tmp_path / "attempt_receipts").iterdir()
    )


@pytest.mark.parametrize("change", ["reply", "event", "error", "charge", "diagnostic"])
def test_substituted_results_retain_the_original_debit(backend, tmp_path, monkeypatch, change):
    async def once(*args, **kwargs):
        error = TransportError(retriable=False) if change == "error" else None
        return _reply(backend, error=error)

    invoke, dump = backend.invoke, backend._sdk_sink.dump

    def substitute(invocation):
        result = invoke(invocation)
        trace = result.execution_trace
        request, usage, terminal = trace.events
        if change == "charge":
            return replace(
                result, usage=Usage(), pricing_evidence=UsagePricingEvidence((), True),
            )
        if change == "event":
            events = (request, replace(usage, name="partial"), terminal)
            return replace(result, execution_trace=replace(trace, events=events))
        if change == "error":
            events = (request, usage, replace(terminal, name="end_turn"))
            return replace(
                result, error=None, stop_reason="end_turn",
                execution_trace=replace(trace, events=events),
            )
        return replace(result, final_message="synthetic-substitution")

    def stale(**kwargs):
        kwargs["result"] = replace(kwargs["result"], final_message="stale")
        return dump(**kwargs)

    monkeypatch.setattr(backend, "_invoke_once", once)
    monkeypatch.setattr(backend, "invoke", substitute)
    if change == "diagnostic":
        monkeypatch.setattr(backend._sdk_sink, "dump", stale)
    with _recorder(tmp_path) as recorder:
        call = recorder.call(role="plan_planner", backend=backend)
        with pytest.raises(AttemptReceiptError, match="logical_.*mismatch|missing_diagnostic"):
            call.invoke(_invocation())
        assert call.failure_usage[0].input_tokens == 8
        assert len(call.failure_usage[1].segments) == 1 and not call.failure_usage[1].complete
        assert not _records(tmp_path, "logical")[0]["complete"]
        with pytest.raises(AttemptReceiptError):
            recorder.verify()


@pytest.mark.parametrize("unbilled", [False, True])
def test_retry_retains_individual_terminals_and_existing_debt(backend, tmp_path, monkeypatch, unbilled):
    results = []

    async def once(*args, **kwargs):
        if results:
            assert len(_records(tmp_path, "terminal")) == 1
            outcome = _reply(backend)
        elif unbilled:
            outcome = backend._result_with_evidence(
                final_message="", transcript=(), usage=Usage(), stop_reason="error",
                error=TransportError(), token_usage_complete=True, cost_complete=True,
                pricing_evidence=UsagePricingEvidence((UsagePricingSegment(0, 0, 0, 0, 0.0),), True),
                events=[
                    BackendExecutionEvent(0, "request", "codex_app_server"),
                    BackendExecutionEvent(1, "usage", "unbilled_thread_start"),
                ],
            )
        else:
            outcome = _reply(backend, tokens=7, error=TransportError(message="synthetic-error"))
        results.append(outcome)
        return outcome

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        result = recorder.call(role="plan_critic", backend=backend).invoke(_invocation())
        assert result.usage.cost_usd == sum(item.usage.cost_usd for item in results)
        first, second = _records(tmp_path, "terminal")
        assert [first["attempt"], second["attempt"]] == [0, 1]
        assert [r["result"]["events"][-1]["name"] for r in (first, second)] == ["error", "end_turn"]
        assert len(first["usage_emissions"]) == (0 if unbilled else 1)
        assert first["complete"] and second["complete"]
        assert result.completeness.cost_complete is unbilled
        if unbilled:
            recorder.verify()
        else:
            with pytest.raises(AttemptReceiptError):
                recorder.verify()


def test_timeout_after_paid_attempt_keeps_incremental_lower_bound(backend, tmp_path, monkeypatch):
    results = []

    async def once(*args, **kwargs):
        if not results:
            results.append(_reply(backend, tokens=9, error=TransportError()))
            return results[0]
        joined = _reply(backend, tokens=5)
        results.append(joined)
        kwargs["interrupted_evidence"].append(replace(
            joined, completeness=replace(
                joined.completeness, terminal_complete=False, token_usage_complete=False,
                cost_complete=False,
            ),
            pricing_evidence=replace(joined.pricing_evidence, complete=False),
        ))
        raise codex._InvocationDeadlineExceeded

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        call = recorder.call(role="plan_planner", backend=backend)
        result = call.invoke(_invocation())
        assert result.stop_reason == "timeout" and result.usage.input_tokens == 14
        assert call.failure_usage[0] == result.usage
        assert not call.failure_usage[1].complete
        _, second = _records(tmp_path, "terminal")
        assert second["result"]["usage"]["input_tokens"] == 5
        assert second["source"] == "partial" and not second["complete"]
        assert second["diagnostic"]["scope"] == "logical_prefix"
        with pytest.raises(AttemptReceiptError):
            recorder.call(role="plan_judge", backend=backend).invoke(_invocation())
        assert len(results) == 2


@pytest.mark.parametrize("lose_diagnostic", [False, True])
def test_cancellation_joins_and_preserves_original_and_charge(backend, tmp_path, monkeypatch, lose_diagnostic):
    owner = None
    joined = False
    wait = codex._await_with_deadline

    async def watch(*args):
        nonlocal owner
        owner = asyncio.current_task()
        return await wait(*args)

    async def once(*args, **kwargs):
        nonlocal joined
        owner.cancel("synthetic-cancel")
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            joined = True
            return _reply(backend)

    monkeypatch.setattr(codex, "_await_with_deadline", watch)
    monkeypatch.setattr(backend, "_invoke_once", once)
    if lose_diagnostic:
        monkeypatch.setattr(backend._sdk_sink, "dump", lambda **kw: None)
    with _recorder(tmp_path) as recorder:
        call = recorder.call(role="plan_judge", backend=backend)
        with pytest.raises(asyncio.CancelledError):
            call.invoke(_invocation())
        assert joined
        assert call.failure_usage[0].input_tokens == 8
        assert not call.failure_usage[1].complete
        (record,) = _records(tmp_path, "terminal")
        assert record["result"]["events"][1]["name"] == "complete"
        assert record["result"]["completeness"]["token_usage_complete"]
        assert (record["diagnostic"] is None) is lose_diagnostic
        assert _records(tmp_path, "logical")[0]["raised_kind"] == "cancellation"
        with pytest.raises(AttemptReceiptError):
            recorder.verify()
    assert not recorder.summary()["complete"]


def test_no_result_does_not_invent_an_exact_zero(backend, tmp_path, monkeypatch):
    async def once(*args, **kwargs):
        raise asyncio.CancelledError("synthetic-cancel")

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        call = recorder.call(role="plan_planner", backend=backend)
        with pytest.raises(asyncio.CancelledError):
            call.invoke(_invocation())
        assert call.failure_usage is None
        (record,) = _records(tmp_path, "terminal")
        assert record["source"] == "absent" and record["result"] is None
        assert record["diagnostic"]["scope"] == "absent"
        assert not record["complete"]
        assert _records(tmp_path, "logical")[0]["raised_kind"] == "cancellation"
        with pytest.raises(AttemptReceiptError):
            recorder.verify()


@pytest.mark.parametrize("kind", ["start", "terminal", "logical", "diagnostic"])
def test_publication_fault_latches_and_never_retries(backend, tmp_path, monkeypatch, kind):
    dispatched = []

    async def once(*args, **kwargs):
        dispatched.append(1)
        return _reply(backend, error=None if kind == "logical" else TransportError())

    monkeypatch.setattr(backend, "_invoke_once", once)
    if kind == "diagnostic":
        monkeypatch.setattr(backend._sdk_sink, "dump", lambda **kw: None)
    with _recorder(tmp_path) as recorder:
        publish = recorder._publish

        def fail(record):
            if record["kind"] == kind:
                raise OSError("synthetic-storage-fault")
            return publish(record)

        monkeypatch.setattr(recorder, "_publish", fail)
        call = recorder.call(role="plan_planner", backend=backend)
        with pytest.raises(AttemptReceiptError):
            call.invoke(_invocation())
        if kind == "start":
            assert call.failure_usage is None
        else:
            assert call.failure_usage[0].input_tokens == 8
            assert len(call.failure_usage[1].segments) == 1 and not call.failure_usage[1].complete
        with pytest.raises(AttemptReceiptError):
            recorder.call(role="plan_critic", backend=backend).invoke(_invocation())
        assert len(dispatched) == (0 if kind == "start" else 1)
        assert not recorder.summary()["complete"]


@pytest.mark.parametrize("fault", ["swap", "extra", "hardlink", "diagnostic", "sidecar", "directory"])
def test_damaged_chain_cannot_authorize_later_calls(backend, tmp_path, monkeypatch, fault):
    count = 0

    async def once(*args, **kwargs):
        nonlocal count
        count += 1
        return _reply(backend)

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        recorder.call(role="plan_planner", backend=backend).invoke(_invocation())
        second_adapter = codex.CodexBackend(log_dir=tmp_path)
        monkeypatch.setattr(second_adapter, "_invoke_once", once)
        try:
            recorder.call(role="plan_critic", backend=second_adapter).invoke(_invocation())
        finally:
            second_adapter.close()
        recorder.verify()
        records = tmp_path / "attempt_receipts"
        first, second = sorted(records.glob("*_terminal.json"))
        if fault == "swap":
            first.write_bytes(second.read_bytes())
        elif fault == "extra":
            (records / "duplicate.json").write_bytes(first.read_bytes())
        elif fault == "hardlink":
            os.link(first, tmp_path / "second_link")
        elif fault == "diagnostic":
            next(tmp_path.glob("sdk_*_codex.json")).write_bytes(b"{}")
        elif fault == "sidecar":
            next((tmp_path / "sdk_artifacts").iterdir()).unlink()
        else:
            records.rename(tmp_path / "former")
            records.symlink_to(tmp_path / "former", target_is_directory=True)
        with pytest.raises(AttemptReceiptError):
            recorder.verify()
        with pytest.raises(AttemptReceiptError):
            recorder.call(role="plan_judge", backend=backend).invoke(_invocation())
        assert count == 2


@pytest.mark.parametrize("emissions", [0, 2])
def test_missing_or_duplicated_usage_emission_prevents_retry(backend, tmp_path, monkeypatch, emissions):
    count = 0
    result = _reply(backend, error=TransportError())

    async def once(*args, **kwargs):
        nonlocal count
        count += 1
        for _ in range(emissions):
            _reply(backend)
        return result

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        call = recorder.call(role="plan_critic", backend=backend)
        with pytest.raises(AttemptReceiptError):
            call.invoke(_invocation())
        assert count == 1 and call.failure_usage[0] == result.usage
        (terminal,) = _records(tmp_path, "terminal")
        assert not terminal["complete"] and len(terminal["usage_emissions"]) == emissions


def test_wall_expiring_during_start_prevents_dispatch(backend, tmp_path, monkeypatch):
    now = [0.0]
    monkeypatch.setattr(codex, "time", SimpleNamespace(monotonic=lambda: now[0]))
    with _recorder(tmp_path) as recorder:
        publish = recorder._publish

        def delayed(record):
            digest = publish(record)
            if record["kind"] == "start":
                now[0] += 31
            return digest

        monkeypatch.setattr(recorder, "_publish", delayed)
        call = recorder.call(role="plan_planner", backend=backend)
        assert call.invoke(_invocation()).stop_reason == "timeout"
        assert call.failure_usage is None
        with pytest.raises(AttemptReceiptError):
            recorder.verify()


def test_no_opt_in_unchanged(backend, tmp_path, monkeypatch):
    async def once(*args, **kwargs):
        return _reply(backend)

    monkeypatch.setattr(backend, "_invoke_once", once)
    result, telemetry = backend.invoke_with_physical_telemetry(_invocation())
    assert result.completeness.complete and telemetry.complete
    assert not (tmp_path / "attempt_receipts").exists()


def test_admission_binds_independent_roles(backend, tmp_path):
    with _recorder(tmp_path) as recorder:
        recorder.check_route(role="plan_planner", backend=backend)
        with pytest.raises(AttemptReceiptError, match="changed_role"):
            recorder.check_route(role="plan_critic", backend=backend)
        with pytest.raises(AttemptReceiptError):
            recorder.call(role="plan_planner", backend=backend).invoke(_invocation())
        assert not _records(tmp_path, "start")


def test_skipped_write_does_not_authorize_dispatch(backend, tmp_path, monkeypatch):
    with _recorder(tmp_path) as recorder:
        monkeypatch.setattr(recorder, "_publish", lambda record: None)
        with pytest.raises(AttemptReceiptError, match="unpublished_receipt"):
            recorder.call(role="plan_planner", backend=backend).invoke(_invocation())
        assert not _records(tmp_path, "start")


@pytest.mark.parametrize("fault", [
    "reply", "invocation", "attempt", "boolean_attempt", "backend", "re_raised", "exception",
])
def test_sdk_diagnostic_must_match_original_before_publication(
    backend, tmp_path, monkeypatch, caplog, fault,
):
    from crucible.backends import _sdk_debug

    build = _sdk_debug._build_payload
    prefix = "x" * _sdk_debug._MAX_FINAL_MESSAGE

    async def once(*args, **kwargs):
        return _reply(backend, text=prefix + "synthetic-A")

    def corrupt(**kwargs):
        payload = build(**kwargs)
        if fault == "reply":
            # Identical usage, visible prefix, and omitted character count.
            payload["result"]["final_message"] = prefix + "synthetic-B"
        elif fault == "invocation":
            payload["invocation"]["user"] = "synthetic-stale"
        elif fault == "exception":
            raise ValueError("synthetic-private-detail")
        elif fault == "boolean_attempt":
            payload["attempt"] = False
        else:
            payload[fault] = {"attempt": 1, "backend": "other", "re_raised": True}[fault]
        return payload

    monkeypatch.setattr(backend, "_invoke_once", once)
    monkeypatch.setattr(_sdk_debug, "_build_payload", corrupt)
    with _recorder(tmp_path) as recorder:
        call = recorder.call(role="plan_planner", backend=backend)
        with pytest.raises(AttemptReceiptError, match="missing_diagnostic"):
            call.invoke(_invocation())
        assert call.failure_usage[0].input_tokens == 8
        (terminal,) = _records(tmp_path, "terminal")
        assert terminal["diagnostic"] is None and not terminal["complete"]
        with pytest.raises(AttemptReceiptError):
            recorder.verify()
    assert not list(tmp_path.glob("sdk_*.json"))
    assert not list((tmp_path / "sdk_artifacts").iterdir())
    assert "synthetic-" not in caplog.text
