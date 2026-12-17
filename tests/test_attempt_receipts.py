# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Offline dispatches through the real retry owner and private SDK sink."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sys
from dataclasses import replace
from decimal import Decimal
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
from assay.canonical import hash_record
from crucible.backends import codex, pricing
from crucible.backends._attempt_receipts import (
    AttemptReceiptError, AttemptRecorder, CallCost, DispatchCost,
)
from crucible.backends._physical_telemetry import PhysicalUsageResponse, emit_physical_usage_attempt

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="requires Linux mount identity")


def _reply(backend, *, text="done", tokens=8, error=None, response_id=None):
    from tests.test_backends_codex import _raw_response_completed_event, _token_usage_event

    counts = dict(
        input_tokens=tokens, output_tokens=2, cache_creation_tokens=0, cache_read_tokens=1,
    )
    charge = float(pricing.pricing_for_model(backend.model).decimal_response_cost(**counts))
    counters = dict(input_tokens=tokens, output_tokens=2, cached_input=1, cache_write=0)
    codex._harvest_usage_evidence(
        [
            _raw_response_completed_event(**counters, response_id=response_id or f"response-{tokens}"),
            _token_usage_event(**counters),
        ],
        model=backend.model, current_turn_id="turn-1", expected_thread_id="thread-1",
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


def _recorder(path, *, strict=False):
    return AttemptRecorder(
        path, run_id=path.name, spec_digest="sha256:" + "a" * 64,
        routing_digest="sha256:" + "b" * 64,
        single_transport_attempt=strict, policy_digest=hash_record(("test", strict)),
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
@pytest.mark.parametrize("strict", [False, True])
def test_substituted_results_retain_the_original_debit(backend, tmp_path, monkeypatch, change, strict):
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
    with _recorder(tmp_path, strict=strict) as recorder:
        call = recorder.call(role="plan_planner", backend=backend)
        with pytest.raises(AttemptReceiptError, match="logical_.*mismatch|missing_diagnostic"):
            call.invoke(_invocation())
        assert call.failure_usage[0].input_tokens == 8
        assert call.accounting.known_usage == call.failure_usage[0]
        assert call.accounting.transport_fault is (change == "error")
        assert len(call.failure_usage[1].segments) == 1 and not call.failure_usage[1].complete
        assert not _records(tmp_path, "logical")[0]["complete"]
        with pytest.raises(AttemptReceiptError):
            recorder.verify()


def _unbilled(backend):
    return backend._result_with_evidence(
        final_message="", transcript=(), usage=Usage(), stop_reason="error",
        error=TransportError(), token_usage_complete=True, cost_complete=True,
        pricing_evidence=UsagePricingEvidence((UsagePricingSegment(0, 0, 0, 0, 0.0),), True),
        events=[
            BackendExecutionEvent(0, "request", "codex_app_server"),
            BackendExecutionEvent(1, "usage", "unbilled_thread_start"),
        ],
    )


def test_ordinary_terminal_fault_keeps_raw_return_and_blocks_completion(backend, tmp_path, monkeypatch):
    replies = []

    async def once(*args, **kwargs):
        replies.append(_reply(backend, error=TransportError(retriable=False)))
        return replies[-1]

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        result = recorder.call(role="plan_judge", backend=backend).invoke(_invocation())
        assert len(replies) == 1 and result.completeness == replies[0].completeness
        assert result.pricing_evidence == replies[0].pricing_evidence
        assert result.error == replies[0].error
        with pytest.raises(AttemptReceiptError, match="incomplete_logical"):
            recorder.verify()
    cost, = recorder.accounting
    assert cost.known_usage == result.usage and cost.model == backend.model
    assert cost.unresolved and cost.upper_usd is None
    assert _records(tmp_path, "terminal")[0]["complete"]
    assert not _records(tmp_path, "logical")[0]["complete"]


@pytest.mark.parametrize("case", ["paid", "non_retriable", "overrun", "unbilled"])
def test_strict_policy_binds_original_and_stops_once(backend, tmp_path, monkeypatch, case):
    seen = []

    async def once(invocation, policy, **kwargs):
        seen.append((invocation, policy))
        if case == "unbilled":
            return _unbilled(backend)
        return _reply(backend, error=TransportError(retriable=case != "non_retriable"))

    monkeypatch.setattr(backend, "_invoke_once", once)
    request = _invocation()
    if case == "overrun":
        request = replace(request, budget_usd=1e-9)
    elif case == "non_retriable":
        request = replace(request, policy=None)
    original_policy = request.policy or backend._default_policy
    with _recorder(tmp_path, strict=True) as recorder:
        call = recorder.call(role="plan_planner", backend=backend)
        result = call.invoke(request)
        with pytest.raises(AttemptReceiptError):
            recorder.verify()
    (effective, policy), = seen
    assert effective.policy == policy == replace(original_policy, retry_budget=1)
    assert effective == replace(request, policy=policy)
    start, = _records(tmp_path, "start")
    terminal, = _records(tmp_path, "terminal")
    logical, = _records(tmp_path, "logical")
    for record in (start, terminal, logical):
        assert record["single_transport_attempt"] and record["policy_digest"] == recorder.policy_digest
        assert record["original_request_digest"] == hash_record(request)
        assert record["request_digest"] == hash_record(effective)
    assert terminal["result"]["error_kind"] == "transport"
    assert terminal["result"]["completeness"]["cost_complete"]
    assert logical["result"]["error_kind"] == ("budget_exhausted" if case == "overrun" else "transport")
    assert not any(event.kind == "retry" for event in result.execution_trace.events)
    assert recorder.accounting == (call.accounting,)
    cost = call.accounting
    assert cost.transport_fault and cost.known_usage == result.usage
    assert logical["accounting"]["dispatches"] == [terminal["accounting"]]
    if case == "unbilled":
        assert cost.status == "exact" and cost.upper_usd == 0.0
        assert result.pricing_evidence.complete and cost.known_pricing == result.pricing_evidence
    else:
        assert cost.status == "lower_bound" and cost.upper_usd is None
        assert not result.completeness.cost_complete and not result.completeness.token_usage_complete
        assert not result.pricing_evidence.complete and cost.known_pricing == result.pricing_evidence


@pytest.mark.parametrize("tamper", ["policy", "second_start"])
def test_strict_dispatch_guard(backend, tmp_path, monkeypatch, tamper):
    invoke = backend.invoke

    async def once(*args, **kwargs):
        return _reply(backend)

    def substitute(invocation):
        if tamper == "second_start":
            invoke(invocation)
        call = codex.current_call(backend)
        policy = invocation.policy if tamper == "second_start" else _invocation().policy
        call.start(int(tamper == "second_start"), invocation, [], policy=policy, remaining_budget=1.0)
        pytest.fail("dispatch should have failed")

    monkeypatch.setattr(backend, "_invoke_once", once)
    monkeypatch.setattr(backend, "invoke", substitute)
    with _recorder(tmp_path, strict=True) as recorder:
        call = recorder.call(role="plan_critic", backend=backend)
        with pytest.raises(AttemptReceiptError, match="single_transport_attempt"):
            call.invoke(_invocation())
        assert len(_records(tmp_path, "start")) == int(tamper == "second_start")


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("case", ["mixed", "cancel", "storage", "equal_rates", "aggregate"])
def test_cumulative_bounds_survive_downgrade_and_abort(backend, tmp_path, monkeypatch, strict, case):
    from tests.test_backends_codex import _token_usage_event

    tariff = pricing.ModelPricing(
        input_per_mtok=2.0, output_per_mtok=4.0,
        cache_write_per_mtok=2.0 if case == "equal_rates" else 3.0,
        cache_read_per_mtok=2.0,
    )
    monkeypatch.setattr(pricing, "load_pricing", lambda: {backend.model: tariff})
    prefix = _token_usage_event(input_tokens=100_000, output_tokens=0, cached_input=100_000)
    uncertain = _token_usage_event(
        input_tokens=100_000, output_tokens=0, total_input=200_000, total_cached_input=100_000,
    )
    raw = [prefix, uncertain]
    if case == "aggregate":
        raw.append(uncertain)

    async def once(*args, **kwargs):
        evidence = codex._harvest_usage_evidence(
            raw, model=backend.model, current_turn_id="turn-1",
            expected_thread_id="thread-1", force_incomplete=case == "cancel",
        )
        result = backend._result_with_evidence(
            final_message="", transcript=(), usage=evidence.usage, stop_reason="end_turn",
            cost_complete=evidence.cost_complete, token_usage_complete=evidence.token_usage_complete,
            terminal_complete=case != "cancel", pricing_evidence=evidence.pricing_evidence,
            events=[
                BackendExecutionEvent(0, "request", "codex_app_server"),
                BackendExecutionEvent(1, "usage", "cost_upper_bound" if evidence.cost_upper_bound else "partial"),
            ],
        )
        if case == "cancel":
            kwargs["interrupted_evidence"].append(result)
            raise asyncio.CancelledError
        return result

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path, strict=strict) as recorder:
        call = recorder.call(role="plan_critic", backend=backend)
        if case == "storage":
            publish = recorder._publish

            def fail(record):
                if record["kind"] == "terminal":
                    raise OSError
                return publish(record)

            monkeypatch.setattr(recorder, "_publish", fail)
            with pytest.raises(AttemptReceiptError):
                call.invoke(_invocation())
        elif case == "cancel":
            with pytest.raises(asyncio.CancelledError):
                call.invoke(_invocation())
        else:
            call.invoke(_invocation())
        with pytest.raises(AttemptReceiptError):
            recorder.verify()
    cost, = recorder.accounting
    assert cost == call.accounting and not cost.token_usage_complete
    assert cost.model == backend.model
    assert not cost.known_pricing.complete
    if case == "aggregate":
        assert cost.status == "unknown" and not cost.known_pricing.segments
        assert cost.upper_usd == cost.observed_budget_usd > 0
        return
    assert cost.known_usage.input_tokens == 200_000
    assert cost.known_usage.cache_read_tokens == 100_000
    assert len(cost.known_pricing.segments) == 1
    prefix = tariff.decimal_response_cost(input_tokens=100_000, output_tokens=0, cache_read_tokens=100_000)
    prefix_usd = float(prefix)
    exposure = float(prefix + tariff.decimal_response_cost(
        input_tokens=100_000, output_tokens=0, cache_creation_tokens=100_000,
    ))
    assert cost.known_pricing.usage.cost_usd == prefix_usd
    assert cost.observed_budget_usd == exposure
    assert Decimal(str(prefix_usd)).quantize(Decimal("0.01")) == Decimal("0.20")
    assert Decimal(str(exposure)).quantize(Decimal("0.01")) == (
        Decimal("0.40") if case == "equal_rates" else Decimal("0.50")
    )
    if case == "equal_rates":
        assert cost.status == "exact" and not cost.unresolved
        assert cost.known_usage.cost_usd == cost.upper_usd == exposure
    else:
        assert cost.status == "lower_bound" and cost.unresolved
        assert cost.known_usage.cost_usd == prefix_usd
        assert cost.upper_usd == (None if case == "cancel" else cost.observed_budget_usd)
        assert cost.exposure_scope == ("observed_only" if case == "cancel" else "whole_call")


def _harvest_reply(backend, events, *, resumed=False, invalid_basis=False):
    evidence = codex._harvest_usage_evidence(
        events, model=backend.model, expected_thread_id="thread-1",
        current_turn_id="turn-2" if resumed else "turn-1",
        allow_last_update_fallback=not resumed, require_history_free_lower_bound=resumed,
    )
    if invalid_basis:
        dispatch = codex.current_call(backend)._pending
        dispatch.bases[0] = replace(dispatch.bases[0], kind="synthetic-secret")
    return backend._result_with_evidence(
        final_message="", transcript=(), usage=evidence.usage, stop_reason="end_turn",
        cost_complete=evidence.cost_complete, token_usage_complete=evidence.token_usage_complete,
        terminal_complete=True, pricing_evidence=evidence.pricing_evidence,
        events=[
            BackendExecutionEvent(0, "request", "codex_app_server"),
            BackendExecutionEvent(1, "usage", "complete" if evidence.token_usage_complete else "partial"),
        ],
    )


@pytest.mark.parametrize("inputs,output_rate,expected", [
    ((100_000, 200_000), 0.0, 0.3),
    # Each segment projects to 0.1. All three before projection cost 0.30000000000000003.
    ((100_000,) * 3, 1e-11, 0.30000000000000004),
])
def test_dispatch_prices_responses_before_projecting_the_total(
    backend, tmp_path, monkeypatch, inputs, output_rate, expected,
):
    from tests.test_backends_codex import _raw_response_completed_event, _token_usage_event

    tariff = pricing.ModelPricing(1.0, output_rate)
    monkeypatch.setattr(pricing, "load_pricing", lambda: {backend.model: tariff})
    events = []
    total = 0
    for index, tokens in enumerate(inputs, 1):
        total += tokens
        counts = dict(input_tokens=tokens, output_tokens=1, cache_write=0)
        events.append(_raw_response_completed_event(**counts, response_id=f"r-{index}"))
        events.append(_token_usage_event(**counts, total_input=total, total_output=index))

    async def once(*args, **kwargs):
        return _harvest_reply(backend, events)

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path, strict=True) as recorder:
        call = recorder.call(role="plan_critic", backend=backend)
        result = call.invoke(replace(_invocation(), budget_usd=expected))
        assert result.error is None
        assert result.usage.cost_usd == expected
        assert [s.input_tokens for s in result.pricing_evidence.segments] == list(inputs)
        assert [s.cost_usd for s in result.pricing_evidence.segments] == [
            tokens / 1_000_000 for tokens in inputs
        ]
        assert call.accounting.known_usage == result.usage
        assert call.accounting.observed_budget_usd == call.accounting.upper_usd == expected
        assert call.accounting.dispatches[0].basis == "raw_response"
        recorder.verify()


@pytest.mark.parametrize("growth", [0, 50])
def test_rejected_resume_delta_cannot_rebill_the_restored_turn(backend, tmp_path, monkeypatch, growth):
    from tests.test_backends_codex import _token_usage_event

    events = [
        _token_usage_event(input_tokens=100, cached_input=100, output_tokens=0),
        _token_usage_event(
            input_tokens=100, cached_input=100, output_tokens=0, turn_id="turn-2",
            total_input=100 + growth, total_cached_input=100 + growth,
        ),
    ]

    async def once(*args, **kwargs):
        return _harvest_reply(backend, events, resumed=True)

    # The original transport projection remains a diagnostic observation.
    ordinary = _harvest_reply(backend, events, resumed=True)
    assert ordinary.usage.input_tokens == 100 and ordinary.usage.cost_usd > 0
    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        result = recorder.call(role="plan_planner", backend=backend).invoke(_invocation())
        assert result.usage == ordinary.usage
        with pytest.raises(AttemptReceiptError):
            recorder.verify()
    cost, = recorder.accounting
    assert cost.known_usage == Usage() and not cost.known_pricing.segments
    assert cost.observed_budget_usd == ordinary.usage.cost_usd
    assert cost.exposure_scope == "unverified" and cost.upper_usd is None
    assert cost.status == "unknown" and cost.unresolved


@pytest.mark.parametrize("case", ["zero", "after_growth", "raw_zero", "invalid_basis"])
def test_zero_cumulative_notification_cannot_prove_free_service(backend, tmp_path, monkeypatch, case):
    from tests.test_backends_codex import _raw_response_completed_event, _token_usage_event

    total = 100 if case == "after_growth" else 0
    events = [_token_usage_event(
        input_tokens=0, output_tokens=0, total_input=total, total_cached_input=total,
    )]
    if total:
        events.insert(0, _token_usage_event(input_tokens=100, output_tokens=0, cached_input=100))
    if case == "raw_zero":
        events.insert(0, _raw_response_completed_event(input_tokens=0, output_tokens=0))

    async def once(*args, **kwargs):
        return _harvest_reply(backend, events, invalid_basis=case == "invalid_basis")

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        recorder.call(role="plan_planner", backend=backend).invoke(_invocation())
        cost, = recorder.accounting
        if case == "raw_zero":
            recorder.verify()
            assert cost.status == "exact" and cost.upper_usd == 0.0
            return
        with pytest.raises(AttemptReceiptError):
            recorder.verify()
    assert cost.upper_usd is None and cost.unresolved and not cost.known_pricing.complete
    assert cost.known_usage.input_tokens == total
    assert cost.known_usage.cost_usd == float(pricing.pricing_for_model(backend.model).decimal_response_cost(
        input_tokens=total, output_tokens=0, cache_read_tokens=total,
    ))
    assert cost.status == ("lower_bound" if total else "unknown")
    assert len(cost.known_pricing.segments) == (1 if total else 0)
    assert all(b"synthetic-secret" not in file.read_bytes() for file in tmp_path.rglob("*.json"))


@pytest.mark.parametrize("strict", [False, True])
def test_substituted_cumulative_prefix_cannot_inflate_debit(backend, tmp_path, monkeypatch, strict):
    from tests.test_backends_codex import _token_usage_event

    events = [
        _token_usage_event(input_tokens=100, output_tokens=0, cached_input=100),
        _token_usage_event(input_tokens=0, output_tokens=0, total_input=100, total_cached_input=100),
    ]
    emit = codex.emit_physical_usage_attempt
    changed = []

    def substitute(*, responses, **kwargs):
        advancing, unchanged = responses
        changed.append(advancing.input_tokens)
        inflated = replace(advancing, input_tokens=100_000, cache_read_tokens=100_000)
        emit(responses=(inflated, unchanged), **kwargs)

    async def once(*args, **kwargs):
        return _harvest_reply(backend, events)

    monkeypatch.setattr(codex, "emit_physical_usage_attempt", substitute)
    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path, strict=strict) as recorder:
        recorder.call(role="plan_planner", backend=backend).invoke(_invocation())
        cost, = recorder.accounting
        with pytest.raises(AttemptReceiptError):
            recorder.verify()
    assert changed == [100]
    assert cost.known_usage == Usage() and not cost.known_pricing.segments
    assert cost.upper_usd is None and cost.status == "unknown" and cost.unresolved


@pytest.mark.parametrize("bad", ["bounds", "text_cost", "text_tokens", "bool_tokens", "infinite"])
def test_untrusted_usage_cannot_enter_receipts_or_accounting(backend, tmp_path, monkeypatch, bad):
    from assay.types.cost_bounds import UsageCostBounds, UsageCostBoundSegment

    async def once(*args, **kwargs):
        reply = _reply(backend)
        field = {
            "bounds": dict(cost_bounds=UsageCostBounds((
                UsageCostBoundSegment(8, 2, 0, 1, 0.0, 1.0, "synthetic-secret"),
            ), True)),
            "text_cost": dict(cost_usd="synthetic-secret"),
            "text_tokens": dict(input_tokens="synthetic-secret"),
            "bool_tokens": dict(input_tokens=True),
            "infinite": dict(cost_usd=float("inf")),
        }[bad]
        return replace(
            reply, usage=replace(reply.usage, **field),
            completeness=replace(reply.completeness, cost_complete=False, token_usage_complete=False),
            pricing_evidence=replace(reply.pricing_evidence, complete=False),
        )

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        call = recorder.call(role="plan_critic", backend=backend)
        with pytest.raises(AttemptReceiptError, match="invalid_usage"):
            call.invoke(_invocation())
        with pytest.raises(AttemptReceiptError):
            recorder.verify()
    terminal, = _records(tmp_path, "terminal")
    assert not terminal["complete"] and terminal["result"]["usage"] is None
    assert not _records(tmp_path, "logical")[0]["complete"]
    assert call.accounting.unresolved and call.accounting.upper_usd is None
    assert call.accounting.known_usage == Usage() and call.accounting.observed_budget_usd is None
    assert all(b"synthetic-secret" not in file.read_bytes() for file in tmp_path.rglob("*.json"))


@pytest.mark.parametrize("unbilled", [False, True])
def test_retry_retains_individual_terminals_and_existing_debt(backend, tmp_path, monkeypatch, unbilled):
    results = []

    async def once(*args, **kwargs):
        if results:
            assert len(_records(tmp_path, "terminal")) == 1
            outcome = _reply(backend, response_id="response-2")
        elif unbilled:
            outcome = _unbilled(backend)
        else:
            outcome = _reply(backend, tokens=7, error=TransportError(message="synthetic-error"))
        results.append(outcome)
        return outcome

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        result = recorder.call(role="plan_critic", backend=backend).invoke(_invocation())
        assert result.usage.cost_usd == float(sum(Decimal(str(item.usage.cost_usd)) for item in results))
        first, second = _records(tmp_path, "terminal")
        assert [first["attempt"], second["attempt"]] == [0, 1]
        assert [r["result"]["events"][-1]["name"] for r in (first, second)] == ["error", "end_turn"]
        assert len(first["usage_emissions"]) == (0 if unbilled else 1)
        assert first["complete"] and second["complete"]
        assert result.completeness.cost_complete is unbilled
        cost, = recorder.accounting
        assert cost.known_usage == result.usage and len(cost.dispatches) == 2
        assert cost.unresolved is not unbilled
        assert cost.upper_usd == (result.usage.cost_usd if unbilled else None)
        assert cost.status == ("exact" if unbilled else "lower_bound")
        if unbilled:
            recorder.verify()
        else:
            with pytest.raises(AttemptReceiptError):
                recorder.verify()


@pytest.mark.parametrize("inputs,read_rate,limit,remaining,overrun", [
    ((100_000, 200_000), 1.0, 0.3, 0.2, False),
    # One cache read costs 1e-18. The projected total still equals 0.1.
    ((1, 100_001), 1e-12, 0.1, math.nextafter(0.1, 0.0), True),
])
def test_retry_respects_declared_debits_and_keeps_its_debt(
    backend, tmp_path, monkeypatch, inputs, read_rate, limit, remaining, overrun,
):
    tariff = pricing.ModelPricing(1.0, 0.0, cache_read_per_mtok=read_rate)
    monkeypatch.setattr(pricing, "load_pricing", lambda: {backend.model: tariff})
    budgets = []

    async def once(*args, **kwargs):
        index = len(budgets)
        budgets.append(kwargs["budget_usd_override"])
        return _reply(
            backend, tokens=inputs[index],
            error=TransportError(message="retry") if index == 0 else None,
        )

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        call = recorder.call(role="plan_critic", backend=backend)
        result = call.invoke(replace(_invocation(), budget_usd=limit))
        assert budgets == [limit, remaining]
        assert result.usage.cost_usd == limit
        if overrun:
            assert result.error is not None and result.error.kind == "budget_exhausted"
            assert "$0.100000000000000001 exceeding budget $0.1" in result.error.message
        else:
            assert result.error is None
        assert call.failure_usage[0] == call.accounting.known_usage == result.usage
        assert call.accounting.observed_budget_usd == limit
        assert call.accounting.unresolved and call.accounting.upper_usd is None
        assert not result.completeness.cost_complete
        with pytest.raises(AttemptReceiptError):
            recorder.verify()


def test_call_cost_joins_declared_dispatches_without_rounding_the_prefix():
    cost = CallCost(run_id="r", logical_call=0, role="plan_critic", model="m")
    for attempt, amount in enumerate((0.1, 1e-17, 1e-17)):
        cost = cost.with_dispatch(DispatchCost(
            attempt=attempt, start=str(attempt), pricing_digest="p",
            known_usage=Usage(input_tokens=1, cost_usd=amount),
            observed_budget_usd=amount, exposure_scope="observed_only",
        ))
    assert cost.known_usage.cost_usd == cost.observed_budget_usd == 0.10000000000000002
    assert cost.known_usage.input_tokens == 3
    assert cost.status == "lower_bound" and cost.upper_usd is None


def test_timeout_after_paid_attempt_keeps_incremental_lower_bound(backend, tmp_path, monkeypatch):
    results = []

    async def once(*args, **kwargs):
        if not results:
            results.append(_reply(backend, tokens=9, error=TransportError()))
            return results[0]
        joined = _reply(backend, tokens=5, response_id="response-2")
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
        assert call.accounting.known_usage == result.usage
        assert call.accounting.status == "lower_bound" and call.accounting.upper_usd is None
        assert call.accounting.dispatches[1].known_usage.input_tokens == 5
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
        assert call.accounting.known_usage == call.failure_usage[0]
        assert call.accounting.status == "lower_bound" and call.accounting.upper_usd is None
        assert not call.failure_usage[1].complete
        (record,) = _records(tmp_path, "terminal")
        assert record["result"]["events"][1]["name"] == "complete"
        assert record["result"]["completeness"]["token_usage_complete"]
        assert (record["diagnostic"] is None) is lose_diagnostic
        assert _records(tmp_path, "logical")[0]["raised_kind"] == "cancellation"
        with pytest.raises(AttemptReceiptError):
            recorder.verify()
    assert not recorder.summary()["complete"]


@pytest.mark.parametrize("strict", [False, True])
def test_no_result_does_not_invent_an_exact_zero(backend, tmp_path, monkeypatch, strict):
    async def once(*args, **kwargs):
        raise asyncio.CancelledError("synthetic-cancel")

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path, strict=strict) as recorder:
        call = recorder.call(role="plan_planner", backend=backend)
        with pytest.raises(asyncio.CancelledError):
            call.invoke(_invocation())
        assert call.failure_usage is None
        assert call.accounting.status == "unknown" and call.accounting.upper_usd is None
        assert call.accounting.exposure_scope == "absent"
        (record,) = _records(tmp_path, "terminal")
        assert record["source"] == "absent" and record["result"] is None
        assert record["diagnostic"]["scope"] == "absent"
        assert not record["complete"]
        assert _records(tmp_path, "logical")[0]["raised_kind"] == "cancellation"
        with pytest.raises(AttemptReceiptError):
            recorder.verify()


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("case", ["raw", "write_failure", "duplicate", "tariff", "unbound", "cumulative"])
def test_joined_emission_without_typed_result(backend, tmp_path, monkeypatch, case, strict):
    from tests.test_backends_codex import _token_usage_event

    cancelled = asyncio.CancelledError("synthetic-cancel")
    calls = []
    expected = float(pricing.pricing_for_model(backend.model).decimal_response_cost(
        input_tokens=8, output_tokens=2, cache_read_tokens=1,
    ))

    async def once(*args, **kwargs):
        calls.append(1)
        if case == "tariff":
            monkeypatch.setattr(
                pricing, "load_pricing", lambda: {backend.model: pricing.ModelPricing(1.0, 2.0)},
            )
        if case == "unbound":
            emit_physical_usage_attempt(
                backend="codex", source="codex_app_server.raw_response_completed.usage.v1",
                complete=True, responses=(PhysicalUsageResponse(
                    response_ordinal=0, input_tokens=8, output_tokens=2, cache_read_tokens=1,
                    reported_cache_write_tokens=0, cache_write_field_state="present",
                    cache_write_interpretation="raw_response_explicit_zero",
                ),),
            )
        elif case == "cumulative":
            codex._harvest_usage_evidence(
                [_token_usage_event(input_tokens=8, output_tokens=2)], model=backend.model,
            )
        else:
            _reply(backend)
            if case == "duplicate":
                _reply(backend, response_id="response-2")
        raise cancelled

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path, strict=strict) as recorder:
        if case == "write_failure":
            publish = recorder._publish

            def fail(record):
                if record["kind"] == "terminal":
                    raise OSError
                return publish(record)

            monkeypatch.setattr(recorder, "_publish", fail)
        call = recorder.call(role="plan_planner", backend=backend)
        with pytest.raises(asyncio.CancelledError) as error:
            call.invoke(_invocation())
        assert error.value is cancelled
        with pytest.raises(AttemptReceiptError):
            recorder.verify()
        with pytest.raises(AttemptReceiptError):
            recorder.call(role="plan_planner", backend=backend).invoke(_invocation())
    assert len(calls) == 1 and call.failure_usage is None
    cost, = recorder.accounting
    assert cost.unresolved and cost.upper_usd is None and not cost.token_usage_complete
    assert not cost.known_pricing.complete
    if case in {"raw", "write_failure"}:
        assert cost.known_usage.cost_usd == cost.observed_budget_usd == expected
        assert cost.known_pricing.usage == cost.known_usage
        assert cost.status == "lower_bound" and cost.exposure_scope == "observed_only"
    else:
        assert cost.status == "unknown" and cost.observed_budget_usd is None
        assert cost.known_usage == Usage() and not cost.known_pricing.segments
    if case != "write_failure":
        record, = _records(tmp_path, "terminal")
        assert record["source"] == "absent" and not record["complete"]
        assert record["accounting"]["known_usage"]["cost_usd"] == cost.known_usage.cost_usd


@pytest.mark.parametrize("replayed", [False, True])
@pytest.mark.parametrize("source", ["returned", "partial", "absent"])
def test_raw_emission_after_retry_never_rebills_the_first_attempt(
    backend, tmp_path, monkeypatch, replayed, source,
):
    replies = []

    async def once(*args, **kwargs):
        if not replies:
            replies.append(_reply(backend, error=TransportError(), response_id="response-1"))
            return replies[0]
        replies.append(_reply(backend, response_id="response-1" if replayed else "response-2"))
        if source == "returned":
            return replies[1]
        if source == "partial":
            kwargs["interrupted_evidence"].append(replies[1])
        raise asyncio.CancelledError

    monkeypatch.setattr(backend, "_invoke_once", once)
    with _recorder(tmp_path) as recorder:
        call = recorder.call(role="plan_critic", backend=backend)
        if source == "returned":
            call.invoke(_invocation())
        else:
            with pytest.raises(asyncio.CancelledError):
                call.invoke(_invocation())
        with pytest.raises(AttemptReceiptError):
            recorder.verify()
    assert len(replies) == 2
    cost, = recorder.accounting
    assert cost.status == "lower_bound" and cost.upper_usd is None
    assert cost.known_usage.cost_usd == replies[0].usage.cost_usd * (1 if replayed else 2)
    second = cost.dispatches[1]
    assert second.source == source
    assert second.status == ("unknown" if replayed else "exact" if source == "returned" else "lower_bound")
    assert len(cost.known_pricing.segments) == (1 if replayed else 2)
    assert _records(tmp_path, "terminal")[1]["complete"] is (not replayed and source == "returned")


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
            assert not call.accounting.dispatches
        else:
            assert call.failure_usage[0].input_tokens == 8
            assert call.accounting.known_usage == call.failure_usage[0]
            assert call.accounting.status == ("exact" if kind == "logical" else "lower_bound")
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
        assert call.accounting.known_usage == Usage() and call.accounting.status == "unknown"
        assert call.accounting.exposure_scope == "unverified"
        assert call.accounting.observed_budget_usd == result.usage.cost_usd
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
