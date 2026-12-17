# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Single-track planning through the real pool, recorder, and Corpus lock."""

from __future__ import annotations

import asyncio
import json
import math
import sys
from dataclasses import asdict, replace
from decimal import Decimal
from types import SimpleNamespace

import pytest

from assay import (
    BackendExecutionEvent, LifecycleEvent, PlanPolicy, TransportError,
    Usage, UsagePricingEvidence, UsagePricingSegment,
)
from assay.canonical import hash_record
from assay.corpus.store import Corpus
from assay.primitives.plan import _serialize_tier_dag

from crucible.backends import codex, pricing
from crucible.backends._attempt_receipts import AttemptReceiptError
from crucible.backends.config import DEFAULT_ROUTING, RoleConfig, routing_fingerprint
from crucible.workflows import _backends, _plan_provenance, _review, plan
from tests.test_attempt_receipts import _invocation, _records, _reply
from tests.test_backends_codex import _token_usage_event
from tests.test_plan_competition import _pass_review
from tests.test_plan_selection import _dag, _spec


@pytest.mark.parametrize("options", [
    [], ["--planner-count", "3", "--budget-usd", "1"],
    ["--planner-count", "1", "--review-candidate", "candidate.json"],
    ["--planner-count", "1", "--planner-session-id", "session"],
    ["--planner-count", "1", "--enable-planner-control"],
    ["--planner-count", "1", "--no-validate-gate"],
    ["--planner-count", "1", "--budget-usd", "0"],
    ["--planner-count", "1", "--critic-rubric", "plan_judge"],
    ["--planner-count", "1", "--judge-rubric", "goal_judge"],
])
def test_recording_requires_ordinary_single_track_planning(options):
    with pytest.raises(SystemExit) as error:
        plan._parse_args(["--spec", "fixture", "--record-attempts", *options])
    assert error.value.code == 2


def test_single_transport_attempt_requires_recording():
    with pytest.raises(SystemExit) as error:
        plan._parse_args(["--spec", "fixture", "--planner-count", "1", "--single-transport-attempt"])
    assert error.value.code == 2


@pytest.fixture
def planning(tmp_path, monkeypatch):
    if sys.platform != "linux":
        pytest.skip("private receipt storage requires Linux mount identity")
    source = tmp_path / "workspace/src/thing.py"
    source.parent.mkdir(parents=True)
    source.write_text("value = 1\n")
    corpus = Corpus(tmp_path / "corpus")
    corpus.put_spec(_spec())
    args = [
        "--spec", str(corpus.spec_dir), "--cwd", str(source.parents[1]),
        "--planner-count", "1", "--budget-usd", "1",
        "--max-validate-replan-attempts", "0",
    ]
    routing = replace(
        DEFAULT_ROUTING,
        roles={"plan_judge": RoleConfig(extra={"timeout_seconds": 60})},
    )
    calls = []

    async def respond(backend, invocation, policy, **kwargs):
        text = (
            _serialize_tier_dag(_dag()).decode()
            if backend.capability == "read_only"
            else _pass_review(invocation, critic=len(calls) == 1)
        )
        result = _reply(backend, text=text, tokens=8 + len(calls))
        calls.append((backend, result))
        return result

    monkeypatch.delenv("CRUCIBLE_BACKEND_CONFIG", raising=False)
    monkeypatch.setattr(_backends, "load_routing", lambda **kwargs: routing)
    monkeypatch.setattr(pricing, "load_pricing", lambda: pricing.DEFAULT_PRICING)
    monkeypatch.setattr(_plan_provenance, "_workspace_head_identity", lambda *_: None)
    monkeypatch.setattr(codex, "_require_app_server_sdk", lambda: None)
    # Exercise the real read-only tool attachment without starting a listener.
    monkeypatch.setattr(codex.CodexBackend, "_ensure_mcp_server_running", lambda self: None)
    monkeypatch.setattr(codex.CodexBackend, "_invoke_once", respond)
    return SimpleNamespace(
        corpus=corpus, source=source, args=args, routing=routing, calls=calls,
    )


def _run_dir(planning):
    (run,) = planning.corpus.spec_dir.glob("runs/*_plan_*")
    return run


def _summary(planning):
    return json.loads((_run_dir(planning) / "summary.json").read_bytes())


def test_recording_requires_judge_policy_before_constructing_planner(planning, monkeypatch):
    base = planning.corpus.commit(
        transform=lambda spec: replace(spec, plan_policy=PlanPolicy(judge_required=False)),
    ).spec
    monkeypatch.setattr(
        _backends, "resolve_for_role", lambda *a, **kw: pytest.fail("adapter constructed"),
    )
    assert plan.main([*planning.args, "--record-attempts"]) == 2
    assert not planning.calls and planning.corpus.latest_spec() == base
    assert _summary(planning)["error_kind"] == "invalid_plan_policy"


def test_recording_accepts_sibling_corpus(planning, monkeypatch):
    monkeypatch.chdir(planning.source.parents[1])
    planning.args[1] = "../corpus"
    assert plan.main([*planning.args, "--record-attempts"]) == 0
    assert planning.corpus.latest_spec().tier_dag == _dag()
    assert _summary(planning)["attempt_receipts"]["complete"]


@pytest.mark.parametrize("spec", ["../alias", "../alias/../corpus"])
def test_relative_spec_cannot_hide_a_symlink(planning, monkeypatch, spec):
    monkeypatch.chdir(planning.source.parents[1])
    (planning.corpus.spec_dir.parent / "alias").symlink_to(planning.corpus.spec_dir)
    planning.args[1] = spec
    with pytest.raises(AttemptReceiptError):
        plan.main([*planning.args, "--record-attempts"])
    assert not planning.calls and planning.corpus.latest_spec() == _spec()


@pytest.mark.parametrize("record,tools,single", [
    (False, False, False), (True, False, False), (True, True, False),
    (True, False, True), (True, True, True),
])
def test_real_planning_binds_all_roles_and_preserves_the_default(planning, record, tools, single):
    args = planning.args.copy()
    if record:
        args.append("--record-attempts")
    if tools:
        args.append("--enable-source-tools")
    if single:
        args.append("--single-transport-attempt")
    assert plan.main(args) == 0
    run = _run_dir(planning)
    summary = _summary(planning)
    assert planning.corpus.latest_spec().tier_dag == _dag()
    assert len({id(backend) for backend, _ in planning.calls}) == 3
    assert all(backend._closed for backend, _ in planning.calls)
    roles = ["plan_planner", "plan_critic", "plan_judge"]
    ledger = summary["costs"]
    assert [row["role"] for row in ledger["pricing_evidence_by_call"]] == roles
    assert ledger["total_usd"] == pytest.approx(sum(r.usage.cost_usd for _, r in planning.calls))
    if not record:
        assert "attempt_receipts" not in summary
        assert "recorded_accounting" not in summary
        assert not (run / "attempt_receipts").exists()
        return
    assert not summary["cost_usd_is_lower_bound"] and not ledger["rollup_incomplete"]
    assert ledger["pricing_evidence"]["complete"]
    assert summary["plan_outcome_accounting"]["usage"]["cost_usd"] == ledger["total_usd"]
    evidence = summary["attempt_receipts"]
    assert evidence["complete"]
    assert evidence["logical_calls"] == evidence["dispatches"] == evidence["terminals"] == 3
    assert evidence["run_id"] == run.name
    assert evidence["spec_digest"] == str(hash_record(_spec()))
    assert evidence["routing_digest"] == routing_fingerprint(planning.routing)
    policy = plan._recording_policy_digest(single)
    manifest = json.loads((run / "run_manifest.json").read_bytes())
    assert manifest["provenance"]["inputs"]["execution_policy"] == policy
    reported = summary["recorded_accounting"]
    assert reported["policy_digest"] == policy != plan._recording_policy_digest(not single)
    assert reported["single_transport_attempt"] is single
    assert reported["status"] == "exact"
    assert reported["upper_usd"] == reported["known_usd"] == ledger["total_usd"]
    assert [call["role"] for call in reported["calls"]] == roles
    for start, (backend, _) in zip(_records(run, "start"), planning.calls, strict=True):
        expected = backend._default_policy
        if single:
            expected = replace(expected, retry_budget=1)
        assert start["policy"] == asdict(expected)
    for kind in ("start", "terminal", "logical"):
        records = _records(run, kind)
        assert [r["role"] for r in records] == roles
        assert [r["logical_call"] for r in records] == [0, 1, 2]
        assert [bool(r["tool_authority_digest"]) for r in records] == [tools, False, False]
        for row in records:
            assert row["policy_digest"] == policy
            for field in ("run_id", "spec_digest", "routing_digest"):
                assert row[field] == evidence[field]
    for path in (run / "attempt_receipts").iterdir():
        assert all(value not in path.read_bytes() for value in (
            b"implement the thing", b"src/thing.py", b"assay.review.v2",
        ))


def _script_prices(planning, monkeypatch, counts, *, repair=False, grouped=False):
    """Bill one dollar per million inputs through the real receipt path."""
    rate = pricing.ModelPricing(input_per_mtok=1, output_per_mtok=0)
    monkeypatch.setattr(pricing, "load_pricing", lambda: dict.fromkeys(pricing.DEFAULT_PRICING, rate))
    valid = None

    async def respond(backend, invocation, policy, **kwargs):
        nonlocal valid
        index = len(planning.calls)
        if index == 0:
            text = _serialize_tier_dag(_dag()).decode()
        elif index == 1:
            valid = _pass_review(invocation, critic=True)
            text = json.dumps({**json.loads(valid), "extra": True}) if repair else valid
        elif (repair or grouped) and index == 2:
            text = valid
        else:
            text = _pass_review(invocation, critic=False)
        result = _reply(backend, text=text, tokens=counts[index])
        planning.calls.append((backend, result))
        return result

    monkeypatch.setattr(codex.CodexBackend, "_invoke_once", respond)


@pytest.mark.parametrize(
    "counts,expected,repair",
    [
        ((100_000, 200_000, 400_000), 0.7, False),
        ((2_241_600, 2_133_480, 624_920), 5.0, False),
        ((1_000_000, 100_000, 200_000, 3_700_000), 5.0, True),
    ],
)
def test_recorded_plan_projects_verified_debits_once(planning, monkeypatch, counts, expected, repair):
    _script_prices(planning, monkeypatch, counts, repair=repair)
    # Leave headroom here so this test isolates the publication arithmetic
    # from the budget checks inside the independently installed planner.
    args = planning.args.copy()
    args[args.index("--budget-usd") + 1] = "6"
    assert plan.main([*args, "--record-attempts", "--single-transport-attempt"]) == 0
    assert planning.corpus.latest_spec().tier_dag == _dag()
    summary = _summary(planning)
    accounting, costs = summary["recorded_accounting"], summary["costs"]
    assert accounting["status"] == "exact" and not costs["rollup_incomplete"]
    assert not summary["cost_usd_is_lower_bound"]
    assert [row["known_usd"] for row in accounting["calls"]] == [n / 1_000_000 for n in counts]
    assert accounting["known_usd"] == accounting["upper_usd"] == costs["total_usd"] == expected
    assert costs["by_backend"] == {"codex": expected}
    assert summary["plan_outcome_accounting"]["usage"]["cost_usd"] == expected
    if repair:
        assert costs["by_role"]["plan_critic"]["cost_usd"] == 0.3
    for name in ("result.json", "outcome.json"):
        assert json.loads((_run_dir(planning) / name).read_bytes())["cost_usd"] == expected


def test_recorded_review_verifies_multicall_subtotal_before_projection(planning, monkeypatch):
    _script_prices(planning, monkeypatch, (100_000, 100_000, 200_000, 400_000), grouped=True)
    review = _review._assay_review

    def aggregate(*args, **kwargs):
        # Model Assay's chunked return shape with two real, recorded calls.
        first = review(*args, **kwargs)
        if kwargs["kind"] != "critic":
            return first
        second = review(*args, **kwargs)
        evidence = UsagePricingEvidence(
            first.pricing_evidence.segments + second.pricing_evidence.segments, True,
        )
        cost = first.cost_usd + second.cost_usd
        assert cost == 0.30000000000000004
        return replace(
            second, cost_usd=cost, pricing_evidence=evidence,
            input_tokens=evidence.usage.input_tokens, output_tokens=evidence.usage.output_tokens,
            cache_creation_tokens=evidence.usage.cache_creation_tokens,
            cache_read_tokens=evidence.usage.cache_read_tokens,
        )

    monkeypatch.setattr(_review, "_assay_review", aggregate)
    assert plan.main([*planning.args, "--record-attempts"]) == 0
    summary = _summary(planning)
    assert summary["costs"]["by_role"]["plan_critic"]["cost_usd"] == 0.3
    assert summary["recorded_accounting"]["known_usd"] == 0.8
    assert summary["attempt_receipts"]["logical_calls"] == 4


def test_false_critic_subtotal_blocks_a_paid_repair(planning, monkeypatch):
    _script_prices(planning, monkeypatch, (100_000, 200_000, 100_000, 400_000), repair=True)
    review = _review._assay_review

    def understate(*args, **kwargs):
        verdict = review(*args, **kwargs)
        return replace(verdict, cost_usd=math.nextafter(verdict.cost_usd, 0.0))

    monkeypatch.setattr(_review, "_assay_review", understate)
    with pytest.raises(AttemptReceiptError, match="disagrees with Assay attempt"):
        plan.main([*planning.args, "--record-attempts"])
    assert len(planning.calls) == 2 and planning.corpus.latest_spec() == _spec()
    assert _summary(planning)["recorded_accounting"]["known_usd"] == 0.3


def test_unrecorded_plan_preserves_its_independent_cost_check(planning, monkeypatch):
    _script_prices(planning, monkeypatch, (100_000, 200_000, 400_000))
    assert plan.main(planning.args) == 0
    summary = _summary(planning)
    assert not summary["costs"]["rollup_incomplete"]
    assert summary["plan_outcome_accounting"]["usage"]["cost_usd"] == math.fsum((0.1, 0.2, 0.4))
    assert "recorded_accounting" not in summary


@pytest.mark.parametrize("boundary", ["reconcile", "verify"])
def test_recorded_acceptance_rechecks_cap_even_after_clean_role_evidence(
    planning, monkeypatch, boundary,
):
    _script_prices(planning, monkeypatch, (100_000, 200_000, 400_000))
    original = getattr(plan._PlanAttempts, boundary)
    checked = []

    def tighten(self, *args, **kwargs):
        accepting = args[0].accepted if boundary == "reconcile" else kwargs.get("accepted")
        if accepting:
            checked.append(len(planning.calls))
            self.budget_usd = math.nextafter(0.7, 0.0)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(plan._PlanAttempts, boundary, tighten)
    with pytest.raises(AttemptReceiptError, match="exceeds recorded budget"):
        plan.main([*planning.args, "--record-attempts"])
    assert checked == [3]
    assert planning.corpus.latest_spec() == _spec()
    assert _summary(planning)["recorded_accounting"]["known_usd"] == 0.7


def test_recorded_plan_refuses_further_dispatch_when_global_budget_is_spent(
    planning, monkeypatch,
):
    _script_prices(planning, monkeypatch, (100_000, 200_000, 400_000))
    finish = plan._PlanAttempts.finish

    def exhaust(self, role, result):
        finish(self, role, result)
        if role == "plan_planner":
            self.budget_usd = result.usage.cost_usd

    monkeypatch.setattr(plan._PlanAttempts, "finish", exhaust)
    with pytest.raises(AttemptReceiptError, match="budget exhausted before dispatch"):
        plan.main([*planning.args, "--record-attempts"])
    assert len(planning.calls) == 1
    assert len(_records(_run_dir(planning), "start")) == 1
    assert planning.corpus.latest_spec() == _spec()
    assert _summary(planning)["recorded_accounting"]["known_usd"] == 0.1


@pytest.mark.parametrize("single", [False, True])
def test_recorded_critic_repair_preserves_verdict_cost_grouping(planning, monkeypatch, single):
    respond = codex.CodexBackend._invoke_once
    valid_review = None

    async def repair(backend, invocation, policy, **kwargs):
        nonlocal valid_review
        index = len(planning.calls)
        if index not in (1, 2):
            return await respond(backend, invocation, policy, **kwargs)
        # With these counts the two Critic charges rounded as a Verdict
        # give a different final float than summing all four calls at once.
        if index == 1:
            valid_review = _pass_review(invocation, critic=True)
            invalid = {**json.loads(valid_review), "unexpected": True}
            result = _reply(backend, text=json.dumps(invalid), tokens=13)
        else:
            result = _reply(backend, text=valid_review, tokens=10)
        planning.calls.append((backend, result))
        return result

    monkeypatch.setattr(codex.CodexBackend, "_invoke_once", repair)
    flags = ["--single-transport-attempt"] if single else []
    assert plan.main([*planning.args, "--record-attempts", *flags]) == 0
    summary = _summary(planning)
    assert summary["costs"]["by_role"]["plan_critic"]["calls"] == 2
    assert not summary["cost_usd_is_lower_bound"]
    assert summary["attempt_receipts"]["logical_calls"] == 4


@pytest.mark.parametrize("role_index,repair", [
    (0, False), (1, False), (2, False), (0, True), (1, True), (2, True),
])
def test_single_transport_error_cannot_be_reissued(planning, monkeypatch, role_index, repair):
    respond = codex.CodexBackend._invoke_once
    failed_call = role_index + int(repair)

    async def disconnect(backend, invocation, policy, **kwargs):
        index = len(planning.calls)
        assert index <= failed_call
        if index < role_index:
            return await respond(backend, invocation, policy, **kwargs)
        if index < failed_call:
            result = _reply(backend, text="malformed")
        else:
            result = _reply(backend, text="interrupted", error=TransportError())
        planning.calls.append((backend, result))
        return result

    monkeypatch.setattr(codex.CodexBackend, "_invoke_once", disconnect)
    if role_index == 0 and repair:
        planning.args[planning.args.index("--max-validate-replan-attempts") + 1] = "1"
    with pytest.raises(AttemptReceiptError):
        plan.main([*planning.args, "--record-attempts", "--single-transport-attempt"])
    assert len(planning.calls) == failed_call + 1
    assert planning.corpus.latest_spec() == _spec()
    run = _run_dir(planning)
    starts = _records(run, "start")
    assert len(starts) == failed_call + 1 and all(row["attempt"] == 0 for row in starts)
    logical = _records(run, "logical")[-1]["result"]
    physical = _records(run, "terminal")[-1]["result"]
    assert physical["retriable"] and physical["pricing_evidence"]["complete"]
    assert not logical["pricing_evidence"]["complete"]
    assert logical["usage"] == physical["usage"]
    assert not any(event["kind"] == "retry" for event in logical["events"])
    summary = _summary(planning)
    assert summary["cost_usd_is_lower_bound"]
    assert summary["cost_usd"] == pytest.approx(sum(r.usage.cost_usd for _, r in planning.calls))
    role = ("plan_planner", "plan_critic", "plan_judge")[role_index]
    assert starts[-1]["role"] == role
    assert set(summary["costs"]["accounting_debt_by_role"][role]) == {
        "cost_complete", "token_usage_complete",
    }


@pytest.mark.parametrize("single", [False, True])
def test_unbilled_thread_start_recovery_is_disabled_only_in_single_mode(planning, monkeypatch, single):
    respond = codex.CodexBackend._invoke_once
    sleep = asyncio.sleep
    starts = []

    async def no_backoff(delay):
        await sleep(0)

    async def refused(backend, invocation, policy, **kwargs):
        starts.append(backend)
        if len(starts) > 1:
            return await respond(backend, invocation, policy, **kwargs)
        return backend._result_with_evidence(
            final_message="", transcript=(), usage=Usage(), stop_reason="error",
            error=TransportError(), token_usage_complete=True, cost_complete=True,
            pricing_evidence=UsagePricingEvidence((UsagePricingSegment(0, 0, 0, 0, 0.0),), True),
            events=[
                BackendExecutionEvent(0, "request", "codex_app_server"),
                BackendExecutionEvent(1, "usage", "unbilled_thread_start"),
            ],
            tool_authority_digest=backend._attached_tool_authority_digest(),
        )

    monkeypatch.setattr(asyncio, "sleep", no_backoff)
    monkeypatch.setattr(codex.CodexBackend, "_invoke_once", refused)
    if single:
        with pytest.raises(AttemptReceiptError):
            plan.main([*planning.args, "--record-attempts", "--single-transport-attempt"])
        assert len(starts) == 1 and planning.corpus.latest_spec() == _spec()
        zero = _summary(planning)["recorded_accounting"]["calls"][0]
        assert zero["status"] == "exact" and zero["known_usd"] == zero["upper_usd"] == 0
    else:
        assert plan.main([*planning.args, "--record-attempts"]) == 0
        assert len(starts) == 4
        assert _summary(planning)["recorded_accounting"]["status"] == "exact"


@pytest.mark.parametrize("single", [False, True])
@pytest.mark.parametrize("cancel,prior", [(False, False), (False, True), (True, True)])
def test_exposure_is_separate_from_known_cost(planning, monkeypatch, single, cancel, prior):
    respond = codex.CodexBackend._invoke_once
    if cancel:
        monkeypatch.setattr(codex, "_DEFAULT_POLICY", replace(
            codex._DEFAULT_POLICY, on_cancellation="raise",
        ))

    async def uncertain(backend, invocation, policy, **kwargs):
        if prior and not planning.calls:
            return await respond(backend, invocation, policy, **kwargs)
        # A provider response with no write partition has a known maximum.
        # Local cancellation masks its upper-bound label on the joined partial.
        usage = codex._harvest_usage_evidence(
            [_token_usage_event(
                input_tokens=10_000, cached_input=6_000, output_tokens=100,
                include_cache_write=False,
            )],
            model=backend.model, current_turn_id="turn-1", expected_thread_id="thread-1",
            force_incomplete=cancel,
        )
        result = backend._result_with_evidence(
            final_message="", transcript=(), usage=usage.usage,
            pricing_evidence=usage.pricing_evidence, terminal_complete=not cancel,
            stop_reason="cancelled" if cancel else "end_turn",
            events=[
                BackendExecutionEvent(0, "request", "codex_app_server"),
                BackendExecutionEvent(1, "usage", "partial" if cancel else "cost_upper_bound"),
            ],
            tool_authority_digest=backend._attached_tool_authority_digest(),
        )
        planning.calls.append((backend, result))
        if cancel:
            kwargs["interrupted_evidence"].append(result)
            raise asyncio.CancelledError("interrupted")
        return result

    monkeypatch.setattr(codex.CodexBackend, "_invoke_once", uncertain)
    flags = ["--single-transport-attempt"] if single else []
    with pytest.raises(asyncio.CancelledError if cancel else AttemptReceiptError):
        plan.main([*planning.args, "--record-attempts", *flags])
    assert planning.corpus.latest_spec() == _spec()
    assert len(planning.calls) == 1 + int(prior)
    known = planning.calls[0][1].usage.cost_usd if prior else 0.0
    exposure = planning.calls[-1][1].usage.cost_usd
    assert exposure > known
    summary = _summary(planning)
    accounting = summary["recorded_accounting"]
    assert summary["costs"]["rollup_incomplete"]
    assert summary["cost_usd_is_lower_bound"] is prior
    assert accounting["status"] == ("lower_bound" if prior else "unknown")
    assert accounting["known_usd"] == summary["costs"]["total_usd"] == known
    last = accounting["calls"][-1]
    assert last["known_usd"] == 0.0 and last["status"] == "unknown"
    assert last["observed_budget_usd"] == exposure
    if cancel:
        assert accounting["upper_usd"] is last["upper_usd"] is None
        assert last["exposure_scope"] == "observed_only"
    else:
        assert accounting["upper_usd"] == float(Decimal(str(known)) + Decimal(str(exposure)))
        assert last["upper_usd"] == exposure
    for name in ("summary.json", "result.json", "outcome.json"):
        assert json.loads((_run_dir(planning) / name).read_bytes())["cost_usd"] == known


@pytest.mark.parametrize("after", [False, True])
def test_interrupted_debit_keeps_earlier_calls_and_current_charge_once(planning, monkeypatch, after):
    debit = plan._PlanAttempts.debit

    def interrupt(self, costs, role, entry):
        if after or role == "plan_planner":
            debit(self, costs, role, entry)
        if role == "plan_critic":
            raise KeyboardInterrupt

    monkeypatch.setattr(plan._PlanAttempts, "debit", interrupt)
    with pytest.raises(KeyboardInterrupt):
        plan.main([*planning.args, "--record-attempts"])
    assert len(planning.calls) == 2
    known = float(sum(Decimal(str(result.usage.cost_usd)) for _, result in planning.calls))
    summary = _summary(planning)
    assert summary["cost_usd"] == summary["costs"]["total_usd"] == known
    assert len(summary["costs"]["pricing_evidence_by_call"]) == 2
    assert not summary["attempt_receipts"]["complete"]
    assert planning.corpus.latest_spec() == _spec()


@pytest.mark.parametrize("interrupted", [False, True])
def test_debit_stays_with_dispatched_model_after_route_drift(planning, monkeypatch, interrupted):
    respond = codex.CodexBackend._invoke_once

    async def change_route(backend, invocation, policy, **kwargs):
        result = await respond(backend, invocation, policy, **kwargs)
        planning.routing.roles["plan_planner"] = RoleConfig(model="replacement-model")
        return result

    monkeypatch.setattr(codex.CodexBackend, "_invoke_once", change_route)
    if interrupted:
        def abort_before_posting(*args):
            raise KeyboardInterrupt

        monkeypatch.setattr(plan._PlanAttempts, "debit", abort_before_posting)
    with pytest.raises(KeyboardInterrupt if interrupted else AttemptReceiptError):
        plan.main([*planning.args, "--record-attempts"])
    (backend, result), = planning.calls
    ledger = _summary(planning)["costs"]
    assert ledger["by_model"] == {backend.model: result.usage.cost_usd}
    entry, = ledger["pricing_evidence_by_call"]
    assert entry["model"] == backend.model != "replacement-model"
    assert planning.corpus.latest_spec() == _spec()


def test_recorded_policy_drift_stops_before_critic(planning, monkeypatch):
    finish = plan._PlanAttempts.finish

    def switch(self, role, result):
        finish(self, role, result)
        self.single_transport_attempt = False

    monkeypatch.setattr(plan._PlanAttempts, "finish", switch)
    with pytest.raises(AttemptReceiptError):
        plan.main([*planning.args, "--record-attempts", "--single-transport-attempt"])
    assert len(planning.calls) == 1 and planning.corpus.latest_spec() == _spec()
    assert _summary(planning)["recorded_accounting"]["single_transport_attempt"] is True


@pytest.mark.parametrize("route", [
    RoleConfig(extra={"transport": "official_sdk"}),
    RoleConfig(feature_admission="diagnostic"),
    RoleConfig(backend="local", model="fixture"),
])
def test_unsupported_judge_refused_before_constructing_planner(planning, monkeypatch, route):
    planning.routing.roles["plan_judge"] = route
    monkeypatch.setattr(
        _backends, "resolve_for_role", lambda *a, **kw: pytest.fail("adapter constructed"),
    )
    with pytest.raises(AttemptReceiptError):
        plan.main([*planning.args, "--record-attempts"])
    assert not planning.calls and planning.corpus.latest_spec() == _spec()


@pytest.mark.parametrize("substitution", ["same_name", "shared", "different_model"])
def test_role_substitution_prevents_any_dispatch(planning, monkeypatch, substitution):
    resolve = _backends.resolve_for_role
    adapters = {}

    def substitute(role, **kwargs):
        if role == "plan_judge":
            if substitution == "same_name":
                return SimpleNamespace(name="codex", transport="legacy_app_server")
            if substitution == "shared":
                return adapters["plan_critic"]
        adapters[role] = resolve(role, **kwargs)
        if role == "plan_judge":
            adapters[role].model = "unexpected-model"
        return adapters[role]

    monkeypatch.setattr(_backends, "resolve_for_role", substitute)
    with pytest.raises(AttemptReceiptError):
        plan.main([*planning.args, "--record-attempts"])
    assert not planning.calls and planning.corpus.latest_spec() == _spec()


@pytest.mark.parametrize("path,damage", [
    ("accepted", "receipt"), ("pre_review", "receipt"), ("final_gate", "receipt"),
    ("accepted", "result"), ("accepted", "outcome"), ("accepted", "manifest"),
])
def test_evidence_damage_inside_locked_transform_blocks_publication(
    planning, monkeypatch, path, damage,
):
    if path == "pre_review":
        planning.source.unlink()
    elif path == "final_gate":
        validate = plan.validate

        def after_review(*args, **kwargs):
            planning.source.unlink()
            return validate(*args, **kwargs)

        monkeypatch.setattr(plan, "validate", after_review)

    commit = Corpus.commit
    reached = []

    def intercept(self, *args, **kwargs):
        transform = kwargs["transform"]

        def under_lock(candidate):
            assert all(backend._closed for backend, _ in planning.calls)
            reached.append(candidate.version)
            run = _run_dir(planning)
            if damage == "receipt":
                next((run / "attempt_receipts").glob("*_terminal.json")).unlink()
            elif damage == "result":
                payload = asdict(plan.RunResult(status="completed"))
                (run / "result.json").write_text(json.dumps(payload))
            elif damage == "outcome":
                (run / "outcome.json").write_text("{}")
            else:
                manifest = run / "run_manifest.json"
                data = json.loads(manifest.read_bytes())
                data["schema_version"] = "unexpected"
                manifest.write_text(json.dumps(data))
            return transform(candidate)

        return commit(self, *args, **{**kwargs, "transform": under_lock})

    monkeypatch.setattr(Corpus, "commit", intercept)
    with pytest.raises(AttemptReceiptError):
        plan.main([*planning.args, "--record-attempts"])
    assert reached == [1]
    assert len(planning.calls) == (1 if path == "pre_review" else 3)
    assert planning.corpus.latest_spec() == _spec()
    if damage == "result":
        # RunHandle cannot replace a durable result. The workflow owner
        # projects this uncommitted result conservatively on failure.
        terminal = json.loads((_run_dir(planning) / "outcome.json").read_bytes())
        assert terminal["detail_status"] == "incomplete_accounting"
        return
    if damage == "outcome":
        assert (_run_dir(planning) / "outcome.json").read_text() == "{}"
    assert _summary(planning)["status"] == "failed"
    assert not _summary(planning)["attempt_receipts"]["complete"]


@pytest.mark.parametrize("leaf", ["run_manifest.json", "result.json", "outcome.json"])
def test_run_must_remain_open_and_unchanged_before_critic(planning, monkeypatch, leaf):
    invoke = plan._CompletedPlanCallBackend.invoke

    def change_run(self, invocation):
        result = invoke(self, invocation)
        if self._role == "plan_planner":
            # Whitespace preserves every parsed manifest field.
            with (_run_dir(planning) / leaf).open("ab") as stream:
                stream.write(b" ")
        return result

    monkeypatch.setattr(plan._CompletedPlanCallBackend, "invoke", change_run)
    with pytest.raises(AttemptReceiptError):
        plan.main([*planning.args, "--record-attempts"])
    assert len(planning.calls) == 1 and planning.corpus.latest_spec() == _spec()


@pytest.mark.parametrize("leaf", ["run_manifest.json", "result.json", "outcome.json"])
def test_run_must_remain_open_during_retry_backoff(planning, monkeypatch, leaf):
    sleep = asyncio.sleep
    changed = []

    async def change_run(delay):
        if delay >= 1:
            with (_run_dir(planning) / leaf).open("ab") as stream:
                stream.write(b" ")
            changed.append(leaf)
        await sleep(0)

    async def retry(backend, *args, **kwargs):
        result = _reply(backend, error=TransportError())
        planning.calls.append((backend, result))
        return result

    monkeypatch.setattr(asyncio, "sleep", change_run)
    monkeypatch.setattr(codex.CodexBackend, "_invoke_once", retry)
    with pytest.raises(AttemptReceiptError):
        plan.main([*planning.args, "--record-attempts"])
    assert changed == [leaf] and len(planning.calls) == 1
    assert len(_records(_run_dir(planning), "start")) == 1
    assert planning.corpus.latest_spec() == _spec()


@pytest.mark.parametrize("change", ["cost", "segments", "tokens", "incomplete"])
def test_inconsistent_plan_outcome_blocks_publication(planning, monkeypatch, change):
    run_plan = plan.run_plan

    def inconsistent(*args, **kwargs):
        outcome = run_plan(*args, **kwargs)
        assert outcome.accepted
        pricing = outcome.pricing_evidence
        if change == "incomplete":
            return replace(outcome, execution_completeness=replace(
                outcome.execution_completeness, terminal_complete=False,
            ))
        if change == "cost":
            return replace(outcome, cost_usd=math.nextafter(outcome.cost_usd, 0))
        if change == "segments":
            reordered = replace(pricing, segments=pricing.segments[::-1])
            return replace(outcome, pricing_evidence=reordered)
        return replace(
            outcome, input_tokens=outcome.input_tokens + 1,
            pricing_evidence=replace(pricing, complete=False),
        )

    monkeypatch.setattr(plan, "run_plan", inconsistent)
    with pytest.raises(AttemptReceiptError, match="usage differs"):
        plan.main([*planning.args, "--record-attempts"])
    assert len(planning.calls) == 3 and planning.corpus.latest_spec() == _spec()
    assert _summary(planning)["cost_usd_is_lower_bound"]
    assert not _summary(planning)["attempt_receipts"]["complete"]


def test_concurrent_advance_cannot_rebase_recorded_evidence(planning, monkeypatch):
    publish = plan.commit_staged_spec

    def advance(corpus, **kwargs):
        corpus.commit(lifecycle_events=(LifecycleEvent(
            kind="concurrent_update", reason="independent change", affected_versions=(1,),
            execution=plan.exec_ctx_now("test"),
        ),))
        return publish(corpus, **kwargs)

    monkeypatch.setattr(plan, "commit_staged_spec", advance)
    assert plan.main([*planning.args, "--record-attempts"]) == 3
    assert _summary(planning)["status"] == "concurrent_spec_change"
    latest = planning.corpus.latest_spec()
    assert latest.version == 1 and latest.tier_dag is None


def test_run_manifest_must_name_the_planners_base_spec(planning, monkeypatch):
    latest = Corpus.latest_spec

    def initial_selection(self):
        monkeypatch.setattr(Corpus, "latest_spec", latest)
        return replace(latest(self), intent="a different base")

    monkeypatch.setattr(Corpus, "latest_spec", initial_selection)
    with pytest.raises(AttemptReceiptError):
        plan.main([*planning.args, "--record-attempts"])
    assert not planning.calls and planning.corpus.latest_spec() == _spec()


def test_success_without_a_recorded_judge_cannot_publish(planning, monkeypatch):
    invoke = plan._CompletedPlanCallBackend.invoke

    def bypass_judge(self, invocation):
        if self._role == "plan_judge":
            return _reply(self._backend, text=_pass_review(invocation, critic=False))
        return invoke(self, invocation)

    monkeypatch.setattr(plan._CompletedPlanCallBackend, "invoke", bypass_judge)
    with pytest.raises(AttemptReceiptError, match="lacks recorded role"):
        plan.main([*planning.args, "--record-attempts"])
    assert len(planning.calls) == 2
    assert planning.corpus.latest_spec() == _spec()
    assert not _summary(planning)["attempt_receipts"]["complete"]


def test_swallowed_verification_error_blocks_next_role_and_commit(planning, monkeypatch):
    run_plan = plan.run_plan

    def fail_check(self):
        raise AttemptReceiptError("interrupted check")

    def swallow(spec, **kwargs):
        outcome = run_plan(spec, **kwargs)
        assert outcome.accepted
        # Simulate a caught error after a completed and debited call. The
        # recorder itself is healthy again when control returns to the owner.
        with monkeypatch.context() as local:
            local.setattr(plan.AttemptRecorder, "verify", fail_check)
            with pytest.raises(AttemptReceiptError, match="interrupted check"):
                kwargs["planner_backend"].invoke(_invocation())
        with pytest.raises(AttemptReceiptError, match="unsettled"):
            kwargs["critic_backend"].invoke(_invocation())
        return outcome

    monkeypatch.setattr(plan, "run_plan", swallow)
    with pytest.raises(AttemptReceiptError, match="unsettled"):
        plan.main([*planning.args, "--record-attempts"])
    assert len(planning.calls) == 4
    assert planning.corpus.latest_spec() == _spec()
    summary = _summary(planning)
    assert not summary["attempt_receipts"]["complete"]
    assert summary["cost_usd"] == pytest.approx(sum(r.usage.cost_usd for _, r in planning.calls))


@pytest.mark.parametrize("failure", [
    "missing_diagnostic", "interrupt", "paid_retry", "logical_undercharge",
])
def test_failed_call_keeps_one_logical_debit_and_all_debt(planning, monkeypatch, failure):
    expected = AttemptReceiptError
    if failure == "missing_diagnostic":
        monkeypatch.setattr(codex.SdkDebugSink, "dump", lambda *a, **kw: None)
    elif failure == "logical_undercharge":
        invoke = codex.CodexBackend.invoke

        def undercharge(self, invocation):
            result = invoke(self, invocation)
            counts = dict(
                input_tokens=4, output_tokens=2, cache_creation_tokens=0, cache_read_tokens=1,
            )
            charge = float(pricing.pricing_for_model(self.model).decimal_response_cost(**counts))
            (segment,) = result.pricing_evidence.segments
            return replace(
                result, usage=replace(result.usage, **counts, cost_usd=charge),
                pricing_evidence=replace(
                    result.pricing_evidence, segments=(replace(segment, **counts, cost_usd=charge),),
                ),
            )

        monkeypatch.setattr(codex.CodexBackend, "invoke", undercharge)
    elif failure == "interrupt":
        invoke = codex.CodexBackend.invoke

        def interrupt(self, invocation):
            invoke(self, invocation)
            raise KeyboardInterrupt

        monkeypatch.setattr(codex.CodexBackend, "invoke", interrupt)
        expected = KeyboardInterrupt
    else:
        sleep = asyncio.sleep

        async def no_backoff(delay):
            await sleep(0)

        async def retry(backend, *args, **kwargs):
            result = _reply(
                backend, tokens=7 + len(planning.calls),
                error=None if planning.calls else TransportError(),
            )
            planning.calls.append((backend, result))
            return result

        monkeypatch.setattr(asyncio, "sleep", no_backoff)
        monkeypatch.setattr(codex.CodexBackend, "_invoke_once", retry)
    with pytest.raises(expected):
        plan.main([*planning.args, "--record-attempts"])
    assert len(planning.calls) == (2 if failure == "paid_retry" else 1)
    assert planning.corpus.latest_spec() == _spec()
    cost = sum(r.usage.cost_usd for _, r in planning.calls)
    summary = _summary(planning)
    assert summary["status"] == "failed" and summary["cost_usd_is_lower_bound"]
    assert not summary["attempt_receipts"]["complete"]
    ledger = summary["costs"]
    assert ledger["by_role"]["plan_planner"]["calls"] == 1
    assert ledger["total_usd"] == pytest.approx(cost)
    assert set(ledger["accounting_debt_by_role"]["plan_planner"]) == {
        "cost_complete", "token_usage_complete",
    }
    assert len(ledger["pricing_evidence"]["segments"]) == len(planning.calls)
    for leaf in ("summary.json", "result.json", "outcome.json"):
        terminal = json.loads((_run_dir(planning) / leaf).read_bytes())
        assert terminal["cost_usd"] == pytest.approx(cost)
