# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Benchmark generation provenance cannot be inferred from an old accepted DAG."""

from __future__ import annotations

import json
import inspect
import math
from dataclasses import FrozenInstanceError, replace
from importlib import import_module
from pathlib import Path

import pytest

from assay import ExecutionCompleteness
from assay.canonical import hash_record, parse, serialize
from assay.corpus.store import Corpus
from assay.primitives.plan import _serialize_tier_dag
from assay.types.artifacts import LifecycleEvent

from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import DIAGNOSTIC_COST_POLICY, SERVER_ERROR_BOUND_POLICY
from crucible.workflows import _benchmark_planning as planning
from crucible.workflows._diagnostic_cost import server_error_excess_usd
from crucible.workflows._run import exec_ctx_now
from tests.test_plan_selection import _dag, _spec
from tests.test_server_error_bound import MODEL as SRV_MODEL, ROW as SRV_ROW, srv_result


assay_plan = import_module("assay.primitives.plan")


def _stage(corpus, base, *, kind="planned"):
    event = LifecycleEvent(
        kind=kind,
        reason="fresh deterministic test outcome",
        affected_versions=(base.version + 1,),
        execution=exec_ctx_now("plan"),
    )
    ref = corpus.put_record(event, kind="lifecycle_events")
    return base.with_appended_refs(tier_dag=_dag(), lifecycle_event_refs=(ref,))


def _corpus(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    base = _spec()
    corpus.put_spec(base)
    return corpus, base


def _competition(corpus, base, staged, policy, *, mode="select", change=None):
    candidate_ref = corpus.put_artifact(
        _serialize_tier_dag(staged.tier_dag), kind="plan_candidates",
    )
    report = {
        "schema_version": "crucible.plan-competition.v1",
        "planner_count": policy.planner_count,
        "status": "accepted",
        "accounting_complete": True,
        "source_identity": {"spec": str(hash_record(base))},
        "implementation_sources": {
            name: policy.identity()["planning_recipe"]["modules"]["workflows/" + name]
            for name in (
                "_plan_competition.py", "_plan_selection.py", "_plan_source_snapshot.py",
            )
        },
        "candidates": [
            {
                "id": f"planner-{index}", "accepted": True, "status": "accepted",
                "candidate_ref": str(candidate_ref),
                "digest": str(hash_record(staged.tier_dag)),
            }
            for index in range(policy.planner_count)
        ],
        "selected_id": "planner-0" if mode == "select" else None,
        "comparison": {"mode": mode, "selected_id": "planner-0" if mode == "select" else None},
        "synthesis": {
            "accepted": True, "status": "accepted", "candidate_ref": str(candidate_ref),
        },
    }
    if change is not None:
        change(report)
    report_ref = corpus.put_artifact(json.dumps(report).encode(), kind="plan_competitions")
    event = LifecycleEvent(
        kind="plan_competition",
        reason=json.dumps({"report_ref": str(report_ref), "source_spec": str(hash_record(base))}),
        affected_versions=(staged.version,),
        execution=exec_ctx_now("plan_competition"),
    )
    ref = corpus.put_record(event, kind="lifecycle_events")
    return replace(staged, lifecycle_event_refs=(*staged.lifecycle_event_refs, ref))


@pytest.mark.parametrize("kwargs", [
    {"planner_count": 0}, {"planner_count": 9}, {"planner_count": True},
    {"planner_count": 3.0}, {"planning_budget_share": 0},
    {"planning_budget_share": 1.01}, {"planning_budget_share": float("nan")},
    {"planning_budget_share": float("inf")}, {"planning_budget_share": True},
    {"execution_fingerprint": "sha256:" + "A" * 64},
    {"execution_fingerprint": "1" * 64},
])
def test_invalid_policy_is_rejected_before_execution(kwargs):
    with pytest.raises(ValueError):
        planning.BenchmarkPlanningPolicy(**kwargs)


def test_identity_is_frozen_per_execution_and_returned_as_independent_copies(monkeypatch):
    policy = planning.BenchmarkPlanningPolicy(execution_fingerprint="sha256:" + "1" * 64)
    original = policy.identity()
    exposed = policy.identity()
    exposed["planning_recipe"]["modules"].clear()
    assert policy.identity() == original
    with pytest.raises(FrozenInstanceError):
        policy.planner_count = 1
    monkeypatch.setattr(planning, "_digest_file", lambda path: "sha256:" + "2" * 64)
    assert policy.identity() == original
    assert planning.BenchmarkPlanningPolicy(
        execution_fingerprint=policy.execution_fingerprint,
    ).identity() != original
    semantic = planning.benchmark_planning_identity(3)
    assert "execution_fingerprint" not in semantic
    assert semantic["planning_budget_share"] == 0.40
    assert planning.benchmark_planning_identity(1, planning_budget_share=None)["mode"] == "single_track"


def test_checkpoint_recipe_preserves_hash_callback_and_covers_planning_authority():
    root = Path(planning.__file__).resolve().parents[1]
    visited = []

    def digest(path):
        assert path.is_file()
        visited.append(path)
        return {"digest": path.name}

    recipe = planning.planning_recipe_identity(root, digest_file=digest)
    modules = recipe["modules"]
    assert modules["workflows/_benchmark_planning.py"] == {"digest": "_benchmark_planning.py"}
    assert {
        "workflows/architect.py", "workflows/plan.py", "workflows/_development_budget.py",
        "workflows/_plan_competition.py", "workflows/_plan_draft_notes.py",
        "workflows/_plan_selection.py",
        "workflows/_plan_source_snapshot.py", "workflows/_plan_provenance.py",
        "workflows/_plan_validation.py", "workflows/_readonly_scheduler.py",
        "workflows/_atomic_persistence.py", "common/read_only_sources.py", "common/cost.py",
        "common/_usd.py",
    } <= modules.keys()
    assert "rules/read_only_references.py" in recipe["rules"]
    assert {
        "primitives/plan.py", "primitives/review.py", "primitives/validate.py",
        "canonical/serialize.py", "canonical/registry.py", "corpus/store.py",
        "types/spec.py", "types/dag.py", "types/findings.py", "types/policy.py",
    } <= recipe["assay"]["modules"].keys()
    assert recipe["assay"]["modules"]["primitives/plan.py"] == {"digest": "plan.py"}
    assert len(set(visited)) == len(visited)


def test_actual_imported_assay_source_changes_checkpoint_recipe_and_new_policy(tmp_path, monkeypatch):
    root = Path(planning.__file__).resolve().parents[1]
    imported_plan = Path(inspect.getsourcefile(assay_plan)).resolve(strict=True)
    original_digest = planning._digest_file
    before_bytes = imported_plan.read_bytes()
    before_recipe = planning.planning_recipe_identity(root, digest_file=original_digest)
    policy = planning.BenchmarkPlanningPolicy(planner_count=1)
    frozen = policy.identity()
    corpus, base = _corpus(tmp_path)
    bound = planning.bind_benchmark_planning_policy(corpus, _stage(corpus, base), policy)

    def changed_digest(path):
        return "sha256:" + "7" * 64 if path == imported_plan else original_digest(path)

    monkeypatch.setattr(planning, "_digest_file", changed_digest)
    after_recipe = planning.planning_recipe_identity(root, digest_file=changed_digest)
    assert after_recipe["modules"] == before_recipe["modules"]
    assert after_recipe["rules"] == before_recipe["rules"]
    assert before_recipe["assay"]["modules"]["primitives/plan.py"] == original_digest(imported_plan)
    assert after_recipe["assay"]["modules"]["primitives/plan.py"] == "sha256:" + "7" * 64
    assert hash_record(after_recipe) != hash_record(before_recipe)
    assert policy.identity() == frozen
    assert not planning.benchmark_plan_matches_policy(
        corpus, bound, planning.BenchmarkPlanningPolicy(planner_count=1),
    )
    with pytest.raises(ValueError, match="source recipe changed during execution"):
        planning.bind_benchmark_planning_policy(corpus, _stage(corpus, base), policy)
    assert not planning.benchmark_plan_matches_policy(corpus, bound, policy)
    with pytest.raises(ValueError, match="source recipe changed during execution"):
        planning.bind_benchmark_planning_policy(corpus, bound, policy)
    assert corpus.latest_spec() == base
    assert imported_plan.read_bytes() == before_bytes


def test_the_kept_after_cut_rule_moves_the_planning_and_backend_recipes(tmp_path):
    from crucible.backends import openai_compat
    from crucible.workflows import _plan_competition as competition
    from crucible.workflows._backend_recipe import backend_recipe_identity

    root = Path(planning.__file__).resolve().parents[1]
    opt_in = competition._draft_finalization(_spec(), tmp_path, {})
    rule = Path(inspect.getsourcefile(opt_in.keeps_after_cut)).resolve(strict=True)
    # The re-ask's rule lives beside the keep, so changing it moves the same
    # planning identity; the adapter that sends it is in the backend recipe.
    assert Path(inspect.getsourcefile(opt_in.keeps_after_reask)).resolve() == rule
    assert Path(inspect.getsourcefile(opt_in.records_after_cut)).resolve() == rule
    adapter = Path(
        inspect.getsourcefile(openai_compat._draft_verdict_after_cut)
    ).resolve(strict=True)
    assert Path(
        inspect.getsourcefile(openai_compat._draft_keeps_after_reask)
    ).resolve() == adapter
    assert rule.relative_to(root).as_posix() in planning._RECIPE_PATHS
    original = planning._digest_file

    def changed(path):
        return "sha256:" + "7" * 64 if path.resolve() == rule else original(path)

    before = planning.planning_recipe_identity(root, digest_file=original)
    after = planning.planning_recipe_identity(root, digest_file=changed)
    assert hash_record(after) != hash_record(before)
    backends = backend_recipe_identity(root, digest_file=original)
    assert backends["backend_modules"][adapter.name] == original(adapter)


@pytest.mark.parametrize("missing", ["package", "planner"])
def test_imported_assay_recipe_fails_closed_without_actual_source(monkeypatch, missing):
    original_source = planning.inspect.getsourcefile

    def missing_source(module):
        if module is (planning.assay if missing == "package" else assay_plan):
            return None
        return original_source(module)

    monkeypatch.setattr(planning.inspect, "getsourcefile", missing_source)
    with pytest.raises(ValueError, match="Assay.*source.*unavailable"):
        planning.BenchmarkPlanningPolicy()


def test_old_published_single_track_plan_cannot_acquire_new_policy(tmp_path):
    corpus, base = _corpus(tmp_path)
    accepted = _stage(corpus, base)
    corpus.put_spec(accepted)
    for count in (1, 3):
        policy = planning.BenchmarkPlanningPolicy(planner_count=count)
        assert not planning.benchmark_plan_matches_policy(corpus, accepted, policy)
        with pytest.raises(ValueError, match="fresh staged"):
            planning.bind_benchmark_planning_policy(corpus, accepted, policy)
    assert corpus.latest_spec() == accepted


@pytest.mark.parametrize("count,mode", [(1, None), (3, "select"), (3, "synthesize")])
def test_fresh_acceptance_stages_one_exact_idempotent_stamp_without_publication(tmp_path, count, mode):
    corpus, base = _corpus(tmp_path)
    policy = planning.BenchmarkPlanningPolicy(planner_count=count)
    staged = _stage(corpus, base)
    if mode is not None:
        staged = _competition(corpus, base, staged, policy, mode=mode)
    bound = planning.bind_benchmark_planning_policy(corpus, staged, policy)
    assert corpus.latest_spec() == base
    assert bound.version == staged.version
    assert len(bound.lifecycle_event_refs) == len(staged.lifecycle_event_refs) + 1
    assert planning.bind_benchmark_planning_policy(corpus, bound, policy) is bound
    assert planning.benchmark_plan_matches_policy(corpus, bound, policy)
    event = corpus.get_record(bound.lifecycle_event_refs[-1], as_type=LifecycleEvent)
    payload = json.loads(event.reason)
    assert payload["planned_event_ref"] == str(staged.lifecycle_event_refs[0])
    assert event.affected_versions == (bound.version,)
    corpus.put_spec(bound)
    later = bound.with_appended_refs()
    assert planning.benchmark_plan_matches_policy(corpus, later, policy)


def test_any_generation_identity_change_requires_fresh_planning(tmp_path, monkeypatch):
    corpus, base = _corpus(tmp_path)
    policy = planning.BenchmarkPlanningPolicy(planner_count=1)
    bound = planning.bind_benchmark_planning_policy(corpus, _stage(corpus, base), policy)
    alternatives = [
        planning.BenchmarkPlanningPolicy(planner_count=3),
        planning.BenchmarkPlanningPolicy(planner_count=1, planning_budget_share=None),
        planning.BenchmarkPlanningPolicy(planner_count=1, planning_budget_share=0.30),
        planning.BenchmarkPlanningPolicy(planner_count=1, execution_fingerprint="sha256:" + "3" * 64),
    ]
    monkeypatch.setattr(planning, "_digest_file", lambda path: "sha256:" + "4" * 64)
    alternatives.append(planning.BenchmarkPlanningPolicy(planner_count=1))
    for changed in alternatives:
        assert not planning.benchmark_plan_matches_policy(corpus, bound, changed)
        with pytest.raises(ValueError, match="fresh accepted|source recipe changed"):
            planning.bind_benchmark_planning_policy(corpus, bound, changed)
    assert not planning.benchmark_plan_matches_policy(corpus, bound, policy)


def test_stamps_bind_terminal_dag_version_and_current_success(tmp_path):
    corpus, base = _corpus(tmp_path)
    policy = planning.BenchmarkPlanningPolicy(planner_count=1)
    staged = _stage(corpus, base)
    with pytest.raises(ValueError, match="fresh staged"):
        planning.bind_benchmark_planning_policy(corpus, replace(
            staged, parent="sha256:" + "e" * 64,
        ), policy)
    bound = planning.bind_benchmark_planning_policy(corpus, staged, policy)
    assert not planning.benchmark_plan_matches_policy(corpus, replace(bound, tier_dag=_dag("other")), policy)
    stamp = corpus.get_record(bound.lifecycle_event_refs[-1], as_type=LifecycleEvent)
    bad_ref = corpus.put_record(replace(stamp, affected_versions=(99,)), kind="lifecycle_events")
    assert not planning.benchmark_plan_matches_policy(corpus, replace(
        bound, lifecycle_event_refs=(*bound.lifecycle_event_refs[:-1], bad_ref),
    ), policy)
    for kind in ("planned", "plan_rejected", "plan_inconclusive"):
        later = _stage(corpus, bound, kind=kind)
        # Even moving an old stamp after a new planned event cannot rebind it.
        later = replace(later, lifecycle_event_refs=(*later.lifecycle_event_refs, bound.lifecycle_event_refs[-1]))
        assert not planning.benchmark_plan_matches_policy(corpus, later, policy)
    missing = replace(bound, lifecycle_event_refs=(*bound.lifecycle_event_refs, "sha256:" + "f" * 64))
    assert not planning.benchmark_plan_matches_policy(corpus, missing, policy)


@pytest.mark.parametrize("change", [
    lambda r: r.update(schema_version="crucible.plan-competition.v0"),
    lambda r: r.update(planner_count=1),
    lambda r: r.update(status="plan_competition_inconclusive"),
    lambda r: r.update(accounting_complete=False),
    lambda r: r.update(candidates=r["candidates"][:1]),
    lambda r: r["candidates"][1].update(id="planner-0"),
    lambda r: r.update(selected_id="missing"),
    lambda r: r["candidates"][0].update(digest="sha256:" + "a" * 64),
    lambda r: r["candidates"][0].update(accepted=False),
    lambda r: r["implementation_sources"].update({"_plan_competition.py": "sha256:" + "b" * 64}),
    lambda r: r["source_identity"].update(spec="sha256:" + "c" * 64),
])
def test_competition_binding_rejects_wrong_or_incomplete_generation_proof(tmp_path, change):
    corpus, base = _corpus(tmp_path)
    policy = planning.BenchmarkPlanningPolicy()
    staged = _competition(corpus, base, _stage(corpus, base), policy, change=change)
    with pytest.raises(ValueError):
        planning.bind_benchmark_planning_policy(corpus, staged, policy)
    assert corpus.latest_spec() == base


def test_competition_requires_current_report_and_exact_final_candidate(tmp_path):
    corpus, base = _corpus(tmp_path)
    policy = planning.BenchmarkPlanningPolicy()
    staged = _stage(corpus, base)
    with pytest.raises(ValueError, match="current competition evidence"):
        planning.bind_benchmark_planning_policy(corpus, staged, policy)
    wrong_ref = corpus.put_artifact(_serialize_tier_dag(_dag("other")), kind="plan_candidates")
    for mode in ("select", "synthesize"):
        altered = _competition(
            corpus, base, staged, policy, mode=mode,
            change=lambda report, mode=mode: (
                report["candidates"][0] if mode == "select" else report["synthesis"]
            ).update(candidate_ref=str(wrong_ref)),
        )
        with pytest.raises(ValueError, match="final candidate differs"):
            planning.bind_benchmark_planning_policy(corpus, altered, policy)
    valid = _competition(corpus, base, staged, policy)
    with pytest.raises(ValueError, match="current competition evidence"):
        planning.bind_benchmark_planning_policy(corpus, replace(
            valid, lifecycle_event_refs=tuple(reversed(valid.lifecycle_event_refs)),
        ), policy)
    event = corpus.get_record(valid.lifecycle_event_refs[-1], as_type=LifecycleEvent)
    old_ref = corpus.put_record(replace(event, affected_versions=(99,)), kind="lifecycle_events")
    with pytest.raises(ValueError, match="current competition evidence"):
        planning.bind_benchmark_planning_policy(corpus, replace(
            valid, lifecycle_event_refs=(*staged.lifecycle_event_refs, old_ref),
        ), policy)
    with pytest.raises(ValueError, match="single-track"):
        planning.bind_benchmark_planning_policy(
            corpus, valid, planning.BenchmarkPlanningPolicy(planner_count=1),
        )


def _revised_draft(report):
    """No draft was accepted at first; the second, revised, was accepted."""

    for row in report["candidates"]:
        row.update(accepted=False, status="candidate_revision_required")
    report["candidates"][1].update(
        accepted=True, status="accepted", revision={"status": "reviewed"},
    )
    report["selected_id"] = "planner-1"
    report["revision"] = {"trigger": "no_draft_accepted", "accepted_id": "planner-1"}
    if report["comparison"]["mode"] == "synthesize":
        report["synthesis"].update(accepted=False, status="candidate_rejected")


@pytest.mark.parametrize("mode", ["none", "synthesize"])
@pytest.mark.parametrize("refusal,message", [
    (None, None),
    (
        lambda r: r["candidates"][1].update(accepted=False, status="candidate_rejected"),
        {"none": "winner did not pass", "synthesize": "winner did not pass"},
    ),
    (
        lambda r: r.update(selected_id="planner-0"),
        {"none": "no unique revised candidate", "synthesize": "no unique revised candidate"},
    ),
    (
        lambda r: r["candidates"][1].update(digest="sha256:" + "a" * 64),
        {"none": "another revised DAG", "synthesize": "another revised DAG"},
    ),
    (
        lambda r: r["candidates"][1]["revision"].update(status="revised"),
        {"none": "another revised DAG", "synthesize": "another revised DAG"},
    ),
    (
        # Without the revision block the comparison names the winner: none in
        # mode none, and the rejected merged plan in mode synthesize.
        lambda r: r["revision"].update(accepted_id=None),
        {"none": "did not select or synthesize", "synthesize": "winner did not pass"},
    ),
], ids=[
    "accepted", "row_not_accepted", "selected_differs", "digest_differs",
    "revision_not_reviewed", "no_accepted_id",
])
def test_competition_binding_accepts_an_accepted_revised_draft_and_refuses_an_unaccepted_one(
    tmp_path, mode, refusal, message,
):
    corpus, base = _corpus(tmp_path)
    policy = planning.BenchmarkPlanningPolicy()

    def change(report):
        _revised_draft(report)
        if refusal is not None:
            refusal(report)

    staged = _competition(corpus, base, _stage(corpus, base), policy, mode=mode, change=change)
    if refusal is None:
        bound = planning.bind_benchmark_planning_policy(corpus, staged, policy)
        assert planning.benchmark_plan_matches_policy(corpus, bound, policy)
        return
    with pytest.raises(ValueError, match=message[mode]):
        planning.bind_benchmark_planning_policy(corpus, staged, policy)
    assert corpus.latest_spec() == base


@pytest.mark.parametrize("accepted", [True, False], ids=["accepted", "sent_back_again"])
def test_competition_binding_takes_a_revised_merged_plan_from_the_synthesis_row(
    tmp_path, accepted,
):
    corpus, base = _corpus(tmp_path)
    policy = planning.BenchmarkPlanningPolicy()

    def change(report):
        # The merged plan was sent back and revised; its row, updated in
        # place, describes the revised plan.
        for row in report["candidates"]:
            row.update(accepted=False, status="candidate_revision_required")
        report["synthesis"]["revision"] = {"status": "reviewed"}
        report["revision"] = {"trigger": "synthesis_sent_back", "accepted_id": "synthesis"}
        if not accepted:
            report["synthesis"].update(accepted=False, status="candidate_revision_required")

    staged = _competition(
        corpus, base, _stage(corpus, base), policy, mode="synthesize", change=change,
    )
    if accepted:
        bound = planning.bind_benchmark_planning_policy(corpus, staged, policy)
        assert planning.benchmark_plan_matches_policy(corpus, bound, policy)
        return
    with pytest.raises(ValueError, match="winner did not pass"):
        planning.bind_benchmark_planning_policy(corpus, staged, policy)
    assert corpus.latest_spec() == base


_LEFT_OUT = {
    "reason": "no_ruling", "role": "judge", "loss": "judge_protocol_failure",
    "ruled_against": False,
}


@pytest.mark.parametrize("mode", ["select", "revised"])
def test_competition_binding_refuses_a_winner_left_out_of_the_comparison(tmp_path, mode):
    corpus, base = _corpus(tmp_path)
    policy = planning.BenchmarkPlanningPolicy()

    def change(report):
        if mode == "revised":
            _revised_draft(report)
        winner = report["candidates"][1 if mode == "revised" else 0]
        winner["excluded_from_comparison"] = dict(_LEFT_OUT)

    staged = _competition(corpus, base, _stage(corpus, base), policy, change=change)
    with pytest.raises(ValueError, match="left out of the comparison"):
        planning.bind_benchmark_planning_policy(corpus, staged, policy)
    assert corpus.latest_spec() == base


def test_competition_binding_accepts_a_winner_beside_a_left_out_draft(tmp_path):
    # A report written before the marker existed carries none: it verifies as
    # it did (see the fresh-acceptance test); a marked sibling changes nothing.
    corpus, base = _corpus(tmp_path)
    policy = planning.BenchmarkPlanningPolicy()

    def change(report):
        report["candidates"][2].update(
            accepted=False, status="judge_protocol_failure",
            excluded_from_comparison=dict(_LEFT_OUT),
        )
        report["left_out"] = report["comparison"]["left_out"] = ["planner-2"]

    staged = _competition(corpus, base, _stage(corpus, base), policy, change=change)
    bound = planning.bind_benchmark_planning_policy(corpus, staged, policy)
    assert planning.benchmark_plan_matches_policy(corpus, bound, policy)


# --- a competition published under an admitted recovered server error -------

REFUSED = "does not establish this planning policy"


@pytest.fixture
def price_row(monkeypatch):
    row = {"value": SRV_ROW}

    def lookup(model):
        if model != SRV_MODEL:
            raise ValueError("no price row")
        return row["value"]

    monkeypatch.setattr(seb, "pricing_for_model", lookup)
    return row


def _complete_result():
    served = srv_result(lost=())
    return replace(
        served,
        usage=replace(served.usage, cost_bounds=None),
        completeness=ExecutionCompleteness(
            token_usage_complete=True, cost_complete=True,
            terminal_complete=True, trace_complete=True,
        ),
        pricing_evidence=replace(served.pricing_evidence, complete=True),
    )


def _with_other_policy(result):
    """Two causes in one call: a server-error segment beside another policy's."""

    lost, exact = result.usage.cost_bounds.segments
    other = replace(lost, policy=DIAGNOSTIC_COST_POLICY, upper_bound_usd=0.0)
    bounds = replace(result.usage.cost_bounds, segments=(lost, other, exact))
    return replace(result, usage=replace(result.usage, cost_bounds=bounds))


def _rows(corpus, results):
    return [
        {
            "role": "plan_role",
            "result_ref": str(
                corpus.put_artifact(serialize(result), kind="plan_competition_calls")
            ),
            "invocation_ref": "sha256:" + "0" * 64,
        }
        for result in results
    ]


def _block(admitted, *, cost):
    excess = math.fsum(server_error_excess_usd(r.usage.cost_bounds) for r in admitted)
    return {
        "policy": SERVER_ERROR_BOUND_POLICY,
        "admitted_calls": len(admitted),
        "lost_attempts": sum(
            len(seb.server_error_segments(r.usage.cost_bounds)) for r in admitted
        ),
        "excess_usd": excess,
        "cost_upper_usd": cost + excess,
    }


def _published_under_server_error(
    corpus, base, results, *, admitted=None, edit=None, cost=1.0, budget=10.0,
):
    """A report shaped as the competition writes it under an admitted bound."""

    policy = planning.BenchmarkPlanningPolicy()
    if admitted is None:
        admitted = [r for r in results if seb.server_error_segments(r.usage.cost_bounds)]

    def change(report):
        report.update(
            accounting_complete=False, cost_usd=cost, budget_usd=budget,
            calls=_rows(corpus, results),
        )
        report["server_error_publication"] = _block(admitted, cost=cost)
        if edit is not None:
            edit(report)

    return policy, _competition(corpus, base, _stage(corpus, base), policy, change=change)


def _refused(corpus, base, staged, policy, match=REFUSED):
    with pytest.raises(ValueError, match=match):
        planning.bind_benchmark_planning_policy(corpus, staged, policy)
    assert corpus.latest_spec() == base


@pytest.mark.parametrize("results,admitted_calls,lost_attempts", [
    (lambda: [_complete_result(), srv_result()], 1, 1),
    (lambda: [srv_result(), _complete_result(), srv_result(served=((300, 40),))], 2, 2),
    (
        lambda: [srv_result(lost=((503, 5000, 1000), (502, 7000, 2000))), _complete_result()],
        1, 2,
    ),
], ids=["one_covered_call", "two_covered_calls", "two_lost_attempts_in_one_call"])
def test_server_error_publication_binds_when_every_call_recounts(
    tmp_path, price_row, results, admitted_calls, lost_attempts,
):
    corpus, base = _corpus(tmp_path)
    policy, staged = _published_under_server_error(corpus, base, results())
    binding = json.loads(corpus.get_record(
        staged.lifecycle_event_refs[-1], as_type=LifecycleEvent,
    ).reason)
    block = json.loads(corpus.get_artifact(binding["report_ref"]))["server_error_publication"]
    assert (block["admitted_calls"], block["lost_attempts"]) == (admitted_calls, lost_attempts)
    bound = planning.bind_benchmark_planning_policy(corpus, staged, policy)
    assert len(bound.lifecycle_event_refs) == len(staged.lifecycle_event_refs) + 1
    assert planning.benchmark_plan_matches_policy(corpus, bound, policy)


def test_complete_accounting_beside_a_server_error_block_is_refused(tmp_path, price_row):
    corpus, base = _corpus(tmp_path)
    policy, staged = _published_under_server_error(
        corpus, base, [_complete_result(), srv_result()],
        edit=lambda r: r.update(accounting_complete=True),
    )
    _refused(corpus, base, staged, policy)


def _bump(name, amount):
    def edit(report):
        report["server_error_publication"][name] += amount
    return edit


@pytest.mark.parametrize("edit", [
    lambda r: r.update(accounting_complete=0),
    lambda r: r.update(accounting_complete=None),
    lambda r: r.update(server_error_publication=None),
    lambda r: r.update(server_error_publication=[]),
    lambda r: r["server_error_publication"].pop("lost_attempts"),
    lambda r: r["server_error_publication"].update(version=1),
    lambda r: r["server_error_publication"].update(policy=DIAGNOSTIC_COST_POLICY),
    lambda r: r["server_error_publication"].update(admitted_calls=True),
    lambda r: r["server_error_publication"].update(lost_attempts=True),
    lambda r: r["server_error_publication"].update(excess_usd="0.0"),
    lambda r: r["server_error_publication"].update(cost_upper_usd="1.0"),
    lambda r: r.update(cost_usd="1.0"),
    lambda r: r.update(budget_usd=None),
    _bump("admitted_calls", 1),
    _bump("lost_attempts", 1),
    lambda r: (_bump("excess_usd", 1e-6)(r), _bump("cost_upper_usd", 1e-6)(r)),
    _bump("cost_upper_usd", 1e-6),
    lambda r: r.update(budget_usd=r["server_error_publication"]["cost_upper_usd"] - 1e-6),
    lambda r: r.update(calls=None),
    lambda r: r.update(calls=[]),
    lambda r: r.update(
        calls=[{"role": "plan_role", "usage_complete": False}, *r["calls"]],
    ),
], ids=[
    "accounting_zero", "accounting_none", "block_none", "block_list", "missing_key",
    "extra_key", "other_policy", "admitted_bool", "lost_bool", "excess_text", "upper_text",
    "cost_text", "budget_none", "admitted_off_by_one", "lost_off_by_one", "excess_off",
    "upper_not_cost_plus_excess", "upper_above_budget", "calls_none", "calls_empty",
    "call_that_raised",
])
def test_server_error_publication_with_a_block_that_does_not_recount_is_refused(
    tmp_path, price_row, edit,
):
    corpus, base = _corpus(tmp_path)
    policy, staged = _published_under_server_error(
        corpus, base, [_complete_result(), srv_result()], edit=edit,
    )
    _refused(corpus, base, staged, policy)


@pytest.mark.parametrize("other", [
    # A lost usage record or a status-less retry: incomplete, with no bound.
    lambda: replace(
        _complete_result(),
        completeness=replace(
            _complete_result().completeness, token_usage_complete=False, cost_complete=False,
        ),
        pricing_evidence=replace(_complete_result().pricing_evidence, complete=False),
    ),
    # Complete flags beside pricing evidence that is not complete.
    lambda: replace(_complete_result(), pricing_evidence=replace(
        _complete_result().pricing_evidence, complete=False,
    )),
    # A bound that does not replay against its trace and the price row.
    lambda: srv_result(upper_scale=1.5),
    # A discarded attempt on another backend.
    lambda: srv_result(backend="another_backend"),
    lambda: _with_other_policy(srv_result()),
    # A complete call that still carries a server-error segment.
    lambda: replace(
        srv_result(), completeness=_complete_result().completeness,
        pricing_evidence=_complete_result().pricing_evidence,
    ),
], ids=[
    "unbounded_incomplete", "evidence_incomplete", "bound_not_replaying", "other_backend",
    "two_causes_one_call", "complete_with_server_error_segment",
])
@pytest.mark.parametrize("count", [1, 2], ids=["one_covered", "two_covered"])
def test_server_error_publication_beside_any_other_incomplete_call_is_refused(
    tmp_path, price_row, other, count,
):
    # The block counts exactly the covered calls; one more call is neither
    # complete nor covered by the exact policy.
    corpus, base = _corpus(tmp_path)
    covered = [srv_result() for _ in range(count)]
    policy, staged = _published_under_server_error(
        corpus, base, [*covered, other(), _complete_result()], admitted=covered,
    )
    _refused(corpus, base, staged, policy)


def test_a_block_that_belongs_to_other_calls_is_refused(tmp_path, price_row):
    corpus, base = _corpus(tmp_path)
    policy, staged = _published_under_server_error(
        corpus, base, [_complete_result(), _complete_result()],
        edit=lambda r: r.update(server_error_publication={
            "policy": SERVER_ERROR_BOUND_POLICY, "admitted_calls": 0, "lost_attempts": 0,
            "excess_usd": 0.0, "cost_upper_usd": 1.0,
        }),
    )
    _refused(corpus, base, staged, policy)
    policy, staged = _published_under_server_error(
        corpus, base, [srv_result(), _complete_result()],
        admitted=[srv_result(), srv_result()],
    )
    _refused(corpus, base, staged, policy)


def test_a_price_row_changed_after_publication_is_refused(tmp_path, price_row):
    corpus, base = _corpus(tmp_path)
    policy, staged = _published_under_server_error(corpus, base, [srv_result()])
    price_row["value"] = replace(SRV_ROW, output_per_mtok=SRV_ROW.output_per_mtok * 2)
    _refused(corpus, base, staged, policy)


def test_a_covered_call_stored_without_its_execution_trace_is_refused(tmp_path, price_row):
    # The bound is admitted only when it replays against the call's own trace;
    # a stored record of a covered call without one is never admitted.
    corpus, base = _corpus(tmp_path)

    def drop_trace(report):
        row = report["calls"][0]
        record = parse(corpus.get_artifact(row["result_ref"]))
        del record["execution_trace"]
        row["result_ref"] = str(
            corpus.put_artifact(serialize(record), kind="plan_competition_calls")
        )

    policy, staged = _published_under_server_error(
        corpus, base, [srv_result()], edit=drop_trace,
    )
    _refused(corpus, base, staged, policy, match="execution_trace")


@pytest.mark.parametrize("edit,match", [
    (lambda r: r["source_identity"].update(spec="sha256:" + "c" * 64), REFUSED),
    (lambda r: r.update(status="plan_competition_inconclusive"), REFUSED),
    (lambda r: r["candidates"][0].update(digest="sha256:" + "a" * 64), "selected another DAG"),
    (
        lambda r: r["implementation_sources"].update(
            {"_plan_competition.py": "sha256:" + "b" * 64},
        ),
        "another planning implementation",
    ),
    (lambda r: r["calls"][0].update(result_ref="sha256:" + "9" * 64), "malformed"),
], ids=["source_spec", "status", "winner_digest", "implementation", "missing_call_record"])
def test_server_error_publication_keeps_every_other_clause(tmp_path, price_row, edit, match):
    corpus, base = _corpus(tmp_path)
    policy, staged = _published_under_server_error(corpus, base, [srv_result()], edit=edit)
    _refused(corpus, base, staged, policy, match=match)
