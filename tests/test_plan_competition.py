# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Independent planning joins costs and authority before publishing one DAG."""

from __future__ import annotations

import json
import hashlib
import subprocess
import threading
from types import SimpleNamespace
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    ExecutionCompleteness,
    InvocationResult,
    MaxTurnsExceeded,
    Message,
    Usage,
    UsagePricingEvidence,
    UsagePricingSegment,
)
from assay.canonical import hash_record
from assay.corpus.store import Corpus
from assay.primitives.plan import _serialize_tier_dag

from crucible.backends import openai_compat
from crucible.common.cost import CostAccumulator
from crucible.rubrics import load
from crucible.workflows import architect, plan
from crucible.workflows import _plan_competition as competition
from crucible.workflows import _plan_provenance as provenance
from crucible.workflows._plan_validation import PLANNER_DRAFT_NOTES_FIELD
from tests.test_plan_selection import _Backend as ComparisonBackend, _dag, _spec


COMPLETE = ExecutionCompleteness(
    token_usage_complete=True,
    cost_complete=True,
    terminal_complete=True,
    trace_complete=True,
)


def _repo(tmp_path, *, submodule=False, intent=None):
    workspace = tmp_path / "workspace"
    root = workspace / "project" if submodule else workspace
    (root / "src").mkdir(parents=True)
    (root / "src/thing.py").write_text("value = 1\n")
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "src/thing.py"], cwd=root, check=True)
    subprocess.run(
        [
            "git",
            "-c",
            "user.name=Planner Test",
            "-c",
            "user.email=planner@example.invalid",
            "commit",
            "-qm",
            "baseline",
        ],
        cwd=root,
        check=True,
    )
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    ).strip()
    spec = _spec()
    spec = replace(
        spec,
        intent=spec.intent if intent is None else intent,
        project_context=replace(
            spec.project_context,
            base_commit=head,
            submodule_path="project" if submodule else None,
        ),
    )
    corpus = Corpus(workspace / ".crucible/specs/project/goal")
    corpus.put_spec(spec)
    return workspace, root, corpus, spec


def _frames(user):
    frames = {}
    for line in user.splitlines():
        try:
            value = json.loads(line.strip())
        except (ValueError, TypeError):
            continue
        if type(value) is dict and "source_id" in value and "schema_version" in value:
            frames[value["source_id"]] = value
    return frames


def _pass_review(invocation, *, critic):
    response = {
        "schema_version": "assay.review.v2",
        "decision": "pass",
        "reasoning": "The complete candidate preserves the root requirement.",
        "coverage": {
            "complete": True,
            "sources_reviewed": ["artifact"],
            "omissions": [],
        },
        "findings": [],
    }
    frames = _frames(invocation.user)
    response["coverage"]["sources_reviewed"] = [
        "artifact",
        "context:spec_intent",
        "context:spec_done_criteria",
    ]

    def evidence(source_id):
        anchor = frames[source_id]["anchors"][0]
        return {
            "source_id": source_id,
            "kind": "source_quote",
            "location": anchor["location"],
            "excerpt": anchor["text"],
        }

    response["criterion_results"] = [
        {
            "criterion_id": criterion,
            "outcome": "satisfied",
            "headline": i == 0,
            "reasoning": "The cited complete candidate satisfies the root contract.",
            "evidence": [
                evidence("artifact"),
                *(
                    [evidence("context:spec_intent")]
                    if criterion == "intent_coverage"
                    else [evidence("context:spec_done_criteria")]
                    if criterion == "done_criteria_coverage"
                    else []
                ),
            ],
        }
        for i, criterion in enumerate(
            load("plan_critic" if critic else "plan_judge").required_criteria
        )
    ]
    return json.dumps(response)


class Pool:
    def __init__(
        self,
        *,
        synthesis=False,
        exhaust=False,
        defect=None,
        mutate=None,
        reference=None,
        cancel_event=None,
        cancel_at=None,
        finalize=None,
        draft_edit=None,
        correct=None,
        synthesized=None,
        revise=None,
    ):
        self.correct = correct or {}
        # Scripted replies of the plan revision calls, by revised candidate.
        self.revise = revise or {}
        # The plan a synthesizing comparison proposes, as a payload.
        self.synthesized = synthesized
        self.drafts = {}
        self.finalize = finalize or {}
        self.draft_edit = draft_edit or {}
        self.opt_ins = {}
        self.synthesis, self.exhaust, self.defect, self.mutate = (
            synthesis,
            exhaust,
            defect,
            mutate,
        )
        self.backends = []
        self.barrier = threading.Barrier(3)
        self.finished = {f"plan_{i}": threading.Event() for i in (1, 2, 3)}
        self.order = []
        self.lock = threading.Lock()
        self.reference = reference
        self.cancel_event, self.cancel_at = cancel_event, cancel_at
        self.close_attempts = {}

    def get(self, role, **kwargs):
        return self.new_exclusive(
            role, log_dir=Path("unused") / role, cwd="unused", **kwargs
        )

    def new_exclusive(self, role, *, log_dir, cwd, toolset=None, **kwargs):
        backend = Backend(self, role, Path(log_dir).name, Path(cwd), toolset)
        self.backends.append(backend)
        return backend


class Backend:
    name = "competition-fixture"
    model = "competition-model"
    capability = "text"

    def __init__(self, pool, role, label, cwd, toolset):
        self.pool, self.role, self.label = pool, role, label
        self.cwd, self.toolset = cwd, toolset
        self.invocations = []
        self.closed = threading.Event()

    def invoke(self, invocation):
        self.invocations.append(invocation)
        draft = self.label in self.pool.finished
        error = None
        opt_in = openai_compat._PLANNER_DRAFT_FINALIZATION.get()
        with self.pool.lock:
            self.pool.opt_ins[self.label] = opt_in
        if draft:
            assert self.cwd.name == "plan_source_snapshot"
            assert (self.cwd / "src/thing.py").read_text() == "value = 1\n"
            assert not (self.cwd / ".crucible").exists()
            assert invocation.response_schema is not None
            self.pool.barrier.wait(timeout=10)
            # Prove all three were concurrent and retain reverse completion
            # with distinct exact pricing segments.
            if self.label != "plan_3":
                self.pool.finished[f"plan_{int(self.label[-1]) + 1}"].wait(10)
            text = _serialize_tier_dag(_dag(self.label)).decode()
            if self.pool.reference:
                payload = json.loads(text)
                payload["tiers"][0]["slices"][0]["directive"][
                    "read_only_references"
                ] = [self.pool.reference]
                text = json.dumps(payload)
            if self.pool.defect == "invalid" and self.label == "plan_2":
                text = "not JSON"
            if self.pool.defect == "invalid_reference" and self.label == "plan_2":
                payload = json.loads(text)
                payload["tiers"][0]["slices"][0]["directive"][
                    "read_only_references"
                ] = [
                    {
                        "reference_id": "phantom",
                        "path": "missing_source.py",
                        "sha256": "sha256:" + "0" * 64,
                        "start_line": 1,
                        "end_line": 1,
                    }
                ]
                text = json.dumps(payload)
            if self.label in self.pool.draft_edit:
                payload = json.loads(text)
                self.pool.draft_edit[self.label](payload)
                text = json.dumps(payload)
            error = _finalize(self.pool.finalize.get(self.label), opt_in, text)
            if self.pool.finalize.get(self.label) == "after_cut_reask_liar":
                text = "not a plan"
            self.pool.drafts[self.label] = text
            if self.pool.defect == "unknown_usage" and self.label == "plan_2":
                complete = replace(COMPLETE, cost_complete=False)
            else:
                complete = COMPLETE
            cost = 1.0 if self.pool.exhaust else 0.01 * int(self.label[-1])
        elif self.label == "comparison":
            changes = (
                {
                    "mode": "synthesize",
                    "selected_id": None,
                    "selected_digest": None,
                    "synthesized_dag": self.pool.synthesized
                    or json.loads(_serialize_tier_dag(_dag("combined"))),
                }
                if self.pool.synthesis
                else {}
            )
            response = ComparisonBackend(changes).invoke(invocation)
            text, complete = response.final_message, COMPLETE
            cost = 1.0 if self.pool.exhaust else 0.01
            if self.pool.mutate:
                self.pool.mutate()
        elif self.label.endswith("_correction"):
            # The scripted reply of one draft's correction call; unscripted,
            # the planner sends its draft again.
            owner = self.label.removesuffix("_correction")
            # A scripted reply may add a typed backend error as a fourth item.
            text, cost, complete, *failed = self.pool.correct.get(
                owner, lambda _invocation: (self.pool.drafts[owner], 0.01, COMPLETE)
            )(invocation)
            error = failed[0] if failed else None
        elif self.label.endswith("_revision"):
            # The scripted reply of one plan revision call; unscripted, the
            # planner sends the plan it was given again, at 0.01.
            owner = self.label.removesuffix("_revision")

            def again(_invocation):
                if owner == "synthesis":
                    text = json.dumps(
                        self.pool.synthesized
                        or json.loads(_serialize_tier_dag(_dag("combined")))
                    )
                else:
                    text = self.pool.drafts[owner]
                return text, 0.01, COMPLETE

            text, cost, complete, *failed = self.pool.revise.get(owner, again)(
                invocation
            )
            error = failed[0] if failed else None
        else:
            text = _pass_review(invocation, critic="critic" in self.role)
            complete = COMPLETE
            cost = (
                (1.5 if self.label.startswith("synthesis") else 0.5)
                if self.pool.exhaust
                else 0.01
            )
        index = int(self.label[-1]) if draft else 5
        usage = Usage(
            input_tokens=10 + index,
            output_tokens=index,
            cost_usd=cost,
            cache_read_tokens=1,
        )
        result = InvocationResult(
            final_message=text,
            transcript=(Message(role="assistant", content=text),),
            usage=usage,
            stop_reason=(
                "max_turns" if isinstance(error, MaxTurnsExceeded) else "end_turn"
            ),
            error=error,
            completeness=complete,
            execution_trace=BackendExecutionTrace(
                backend=self.name,
                requested_model=self.model,
                events=(
                    BackendExecutionEvent(sequence=0, kind="request", name="invoke"),
                    BackendExecutionEvent(sequence=1, kind="terminal", name="complete"),
                ),
            ),
            pricing_evidence=UsagePricingEvidence(
                segments=(
                    UsagePricingSegment(
                        input_tokens=usage.input_tokens,
                        output_tokens=usage.output_tokens,
                        cache_creation_tokens=0,
                        cache_read_tokens=1,
                        cost_usd=cost,
                    ),
                ),
                complete=complete.cost_complete,
            ),
        )
        if self.pool.cancel_at == self.label:
            self.pool.cancel_event.set()
            assert self.closed.wait(10), "active review must be closed on cancellation"
        if self.pool.defect == "missing_pricing" and self.label == "plan_2":
            result = replace(result, pricing_evidence=None)
        with self.pool.lock:
            self.pool.order.append((self.label, result))
        if draft:
            self.pool.finished[self.label].set()
        return result

    def close(self):
        attempts = self.pool.close_attempts.get(self.label, 0) + 1
        self.pool.close_attempts[self.label] = attempts
        if (
            self.pool.defect == "double_cleanup"
            and self.label in {"plan_1_critic", "plan_1_judge"}
            and attempts == 1
        ):
            raise RuntimeError("retained provider cleanup")
        self.closed.set()
        if self.pool.defect == "cleanup" and self.label == "plan_1_critic":
            raise RuntimeError("retained provider cleanup")


def _finalize(mode, opt_in, text):
    """Play what the OpenAI-compatible adapter does with a draft's opt-in."""

    if mode is None:
        return
    if mode == "keep":
        assert opt_in.accepts(text) == text
        return
    if mode == "unwrap":
        # The natural end is the plan in one whole json fence: its body is
        # kept, and the adapter returns that body as the draft's answer.
        assert opt_in.accepts(" \n```json\n" + text + "\n```\n") == text
        return
    if mode == "deep":
        # A degenerate natural end nested too deep for any JSON reader.
        natural = "[" * 30000 + "]" * 30000
        assert opt_in.accepts(natural) is None
        opt_in.record_forced(natural, text)
        return
    if mode.startswith("after_cut"):
        # The reply was cut at the output limit; the forced reply finished.
        # Without a kept reply the adapter ends with the max-turns signal.
        natural = text[: len(text) // 2]
        forced = text if mode == "after_cut" else "```json\n" + text + "\n```"
        opt_in.record_forced(natural, forced)
        keeps = getattr(opt_in, "keeps_after_cut", None)
        verdict = keeps(forced, "stop") if keeps is not None else False
        if verdict is True:
            return None
        if mode != "after_cut_fenced" and isinstance(
            verdict, openai_compat.PlannerDraftRefusal
        ):
            # The one re-ask: the plan as written, the fenced form again, or
            # (a lying adapter) a text kept whatever the check says.
            again = {
                "after_cut_reask": text,
                "after_cut_reask_refused": forced,
                "after_cut_reask_liar": "not a plan",
            }[mode]
            kept = opt_in.keeps_after_reask("replied", again, "stop")
            if kept or mode == "after_cut_reask_liar":
                return None
        return MaxTurnsExceeded(
            turns_used=2,
            turns_limit=5,
            message="OpenAI-compatible tool loop exhausted its turn budget",
        )
    payload = json.loads(text)
    if mode == "dropped_reference":
        # The natural-end draft declared the reference its intent names; the
        # forced reply kept the intent and dropped the declaration.
        payload["tiers"][0]["slices"][0]["directive"]["read_only_references"] = [
            {
                "reference_id": "ref-a",
                "path": "src/thing.py",
                "sha256": "sha256:" + "0" * 64,
                "start_line": 1,
                "end_line": 1,
            }
        ]
    if mode == "lost":
        # The natural-end draft held a second tier the forced reply dropped.
        extra = json.loads(json.dumps(payload["tiers"][0]["slices"][0]))
        extra["id"] = extra["directive"]["slice_id"] = "lost_one"
        payload["tiers"].append(
            {"tier_id": "t1", "depends_on": ["t0"], "slices": [extra]}
        )
    natural = "The plan follows.\n```json\n" + json.dumps(payload) + "\n```"
    # Prose outside the fence: neither the decoder nor the unwrap keeps it.
    assert opt_in.accepts(natural) is None
    opt_in.record_forced(natural, text)


def _uncorrected(order):
    # The calls apart from each draft's one guarded correction.
    return [label for label, _result in order if not label.endswith("_correction")]


def _run(tmp_path, *, intent=None, files=None, options=None, **kwargs):
    workspace, root, corpus, spec = _repo(tmp_path, intent=intent)
    for path, text in (files or {}).items():
        (root / path).write_text(text)
    pool = Pool(**kwargs)
    ledger = CostAccumulator()
    outcome = competition.run_plan_competition(
        spec,
        pool=pool,
        corpus=corpus,
        cwd=str(root),
        run_dir=corpus.spec_dir / "runs/competition",
        planner_role="plan_planner",
        critic_role="plan_critic",
        judge_role="plan_judge",
        critic_rubric=load("plan_critic"),
        judge_rubric=load("plan_judge"),
        budget_usd=10,
        enable_source_tools=True,
        wrap_backend=lambda role, backend, _tools: plan._CompletedPlanCallBackend(
            backend, role=role, costs=ledger
        ),
        call_ledger=ledger,
        cancel_event=pool.cancel_event,
        **(options or {}),
    )
    report = json.loads(
        (corpus.spec_dir / "runs/competition/plan_competition.json").read_text()
    )
    return pool, ledger, corpus, spec, outcome, report


def test_three_independent_drafts_select_one_without_publishing_and_reconcile_reverse_pricing(
    tmp_path,
):
    pool, ledger, corpus, spec, outcome, report = _run(tmp_path)
    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert outcome.spec.tier_dag == _dag("plan_1")
    assert corpus.latest_spec() == spec
    assert report["planner_count"] == 3
    assert [name for name, _ in pool.order[:3]] == ["plan_3", "plan_2", "plan_1"]
    assert (
        len([backend for backend in pool.backends if backend.label in pool.finished])
        == 3
    )
    assert all(backend.closed.is_set() for backend in pool.backends)
    assert outcome.cost_usd == pytest.approx(0.13)
    assert outcome.pricing_evidence == ledger.pricing_evidence
    architect._require_plan_outcome_pricing_reconciliation(
        outcome=outcome,
        usage_before=CostAccumulator().to_dict(),
        planning_usage=ledger,
        role="competition",
    )
    assert len(report["candidates"]) == 3
    assert len(report["calls"]) == 10


def test_synthesized_plan_gets_fresh_critic_judge_and_deterministic_gates(tmp_path):
    pool, _, _, _, outcome, report = _run(tmp_path, synthesis=True)
    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert outcome.spec.tier_dag == _dag("combined")
    assert [name for name, _ in pool.order[-2:]] == [
        "synthesis_critic",
        "synthesis_judge",
    ]
    assert report["synthesis"]["accepted"] is True
    assert len(report["synthesis"]["verdict_refs"]) >= 3


def test_only_planner_drafts_opt_in_to_keeping_their_natural_end(tmp_path):
    pool, _, _, _, outcome, report = _run(tmp_path, synthesis=True)

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    drafts = {"plan_1", "plan_2", "plan_3"}
    assert {label for label, opt_in in pool.opt_ins.items() if opt_in} == drafts
    reviewers = set(pool.opt_ins) - drafts
    assert {"plan_1_critic", "plan_1_judge", "comparison", "synthesis_critic"} <= (
        reviewers
    )
    # A route that never consults the opt-in leaves nothing to record.
    assert all(
        "finalization" not in row and "draft_notes" not in row
        for row in report["candidates"]
    )
    assert report["natural_end_unwrap_count"] == 0
    assert all(
        PLANNER_DRAFT_NOTES_FIELD not in invocation.user
        for backend in pool.backends
        for invocation in backend.invocations
    )


def test_forced_finalization_slice_ids_are_recorded_and_a_loss_reaches_review(
    tmp_path,
):
    pool, _, _, _, outcome, report = _run(
        tmp_path, finalize={"plan_1": "lost", "plan_2": "fenced", "plan_3": "keep"}
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    rows = {row["id"]: row for row in report["candidates"]}
    assert rows["plan_1"]["finalization"] == {
        "natural_end_kept": False,
        "natural_end_unwrapped": False,
        "forced_calls": [
            {
                "natural_slice_ids": ["plan_1", "lost_one"],
                "natural_reference_ids": [],
                "forced_slice_ids": ["plan_1"],
                "lost_slice_ids": ["lost_one"],
            }
        ],
    }
    assert rows["plan_1"]["draft_notes"] == [
        {
            "id": "planner_draft_lost_slice__lost_one",
            "category": "planner_draft_lost_slice",
            "location": "tier_dag",
        }
    ]
    assert rows["plan_2"]["finalization"] == {
        "natural_end_kept": False,
        "natural_end_unwrapped": False,
        "forced_calls": [
            {
                "natural_slice_ids": ["plan_2"],
                "natural_reference_ids": [],
                "forced_slice_ids": ["plan_2"],
                "lost_slice_ids": [],
            }
        ],
    }
    assert rows["plan_3"]["finalization"] == {
        "natural_end_kept": True,
        "natural_end_unwrapped": False,
        "forced_calls": [],
    }
    assert report["natural_end_unwrap_count"] == 0
    assert "draft_notes" not in rows["plan_2"] and "draft_notes" not in rows["plan_3"]
    field = "context:" + PLANNER_DRAFT_NOTES_FIELD
    for backend in pool.backends:
        for invocation in backend.invocations:
            frames = _frames(invocation.user)
            if backend.label in {"plan_1_critic", "plan_1_judge"}:
                assert field in frames
                assert "lost_one" in json.dumps(frames[field])
            else:
                assert field not in frames


def test_an_unwrapped_natural_end_is_recorded_with_its_as_written_text(tmp_path):
    pool, _, corpus, _, outcome, report = _run(
        tmp_path, finalize={"plan_1": "unwrap", "plan_2": "unwrap", "plan_3": "keep"}
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    rows = {row["id"]: row for row in report["candidates"]}
    assert report["natural_end_unwrap_count"] == 2
    for name in ("plan_1", "plan_2"):
        body = pool.drafts[name]
        written = " \n```json\n" + body + "\n```\n"
        record = rows[name]["finalization"]
        as_written = corpus.get_artifact(record["natural_end_as_written_ref"])
        assert as_written == written.encode()
        assert record == {
            "natural_end_kept": True,
            "natural_end_unwrapped": True,
            "natural_end_chars_outside": len(written) - len(body),
            "natural_end_as_written_sha256": "sha256:"
            + hashlib.sha256(written.encode()).hexdigest(),
            "natural_end_body_sha256": "sha256:"
            + hashlib.sha256(body.encode()).hexdigest(),
            "natural_end_as_written_ref": record["natural_end_as_written_ref"],
            "forced_calls": [],
        }
        # raw_ref is the unwrapped body, the text the draft is decoded from.
        assert corpus.get_artifact(rows[name]["raw_ref"]) == body.encode()
        assert "draft_notes" not in rows[name]
    assert rows["plan_3"]["finalization"]["natural_end_unwrapped"] is False
    assert "natural_end_as_written_ref" not in rows["plan_3"]["finalization"]


def _fenced_plan_forms():
    body = _serialize_tier_dag(_dag("plan_1")).decode()
    payload = json.loads(body)
    payload["tiers"][0]["slices"][0]["slice_id"] = payload["tiers"][0]["slices"][0].pop(
        "id"
    )
    return body, {
        "prose_outside": "Here is the plan.\n```json\n" + body + "\n```",
        "prose_after": "```json\n" + body + "\n```\nDone.",
        "two_fences": "```json\n" + body + "\n```\n\n```json\n" + body + "\n```",
        "upper_case_tag": "```JSON\n" + body + "\n```",
        "untagged": "```\n" + body + "\n```",
        "other_tag": "```jsonc\n" + body + "\n```",
        "one_line": "```json" + body + "```",
        "no_newline_before_close": "```json\n" + body + "```",
        "inner_fence_line": "```json\n" + body + "\n```text\n```",
        "truncated": "```json\n" + body[: len(body) // 2],
        "truncated_close": "```json\n" + body[: len(body) // 2] + "\n```",
        "crlf_after_tag": "```json\r\n" + body + "\n```",
        "slice_id_body": "```json\n" + json.dumps(payload) + "\n```",
        # Only ASCII whitespace may stand outside the fence.
        "no_break_space_outside": "\u00a0```json\n" + body + "\n```",
        "byte_order_mark_outside": "\ufeff```json\n" + body + "\n```",
        "line_separator_after": "```json\n" + body + "\n```\u2028",
    }


def test_only_one_whole_json_fence_is_unwrapped(tmp_path):
    _, root, _, spec = _repo(tmp_path)
    body, refused = _fenced_plan_forms()

    for form, text in refused.items():
        record = {}
        accepts = competition._draft_finalization(spec, root, record).accepts
        assert accepts(text) is None, form
        assert record["natural_end_kept"] is False, form
        assert record["natural_end_unwrapped"] is False, form
    for text in (
        "```json\n" + body + "\n```",
        "```json   \n" + body + "\n```",
        "\n\t ```json\n" + body + "\n```  \n",
    ):
        record = {}
        assert competition._draft_finalization(spec, root, record).accepts(text) == body
        assert record["natural_end_unwrapped"] is True
        assert record["natural_end_chars_outside"] == len(text) - len(body)


def test_the_strict_decoders_refuse_a_fenced_text(tmp_path):
    from crucible.workflows._plan_selection import _decode_authored_dag

    _, root, _, spec = _repo(tmp_path)
    body = _serialize_tier_dag(_dag("plan_1")).decode()
    fenced = ("```json\n" + body + "\n```").encode()
    # The forced, correction and synthesis replies and the final answer are
    # decoded here, a --review-candidate file by the strict review decoder.
    with pytest.raises(ValueError):
        _decode_authored_dag(fenced, spec, str(root))
    with pytest.raises(ValueError):
        plan._decode_review_candidate(fenced)
    assert _decode_authored_dag(body.encode(), spec, str(root)) == _dag("plan_1")


def test_a_reference_the_forced_reply_dropped_but_its_intent_names_is_noted(
    tmp_path,
):
    def name_the_reference(payload):
        payload["tiers"][0]["slices"][0]["directive"]["intent"] = (
            "implement the thing as ref-a shows"
        )

    pool, _, _, _, outcome, report = _run(
        tmp_path,
        finalize={"plan_1": "dropped_reference"},
        draft_edit={"plan_1": name_the_reference},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    rows = {row["id"]: row for row in report["candidates"]}
    (call,) = rows["plan_1"]["finalization"]["forced_calls"]
    assert call["natural_reference_ids"] == ["ref-a"]
    assert call["lost_slice_ids"] == []
    assert rows["plan_1"]["draft_notes"] == [
        {
            "id": "intent_names_undeclared_reference__plan_1__ref-a",
            "category": "intent_names_undeclared_reference",
            "location": "t0.plan_1.intent",
        }
    ]


def test_a_lost_slice_the_reviewed_plan_still_holds_is_not_noted():
    # Two adapter attempts: the first forced reply lost "plan_1", the second
    # kept it, so the reviewed plan holds it and only "gone" is lost.
    record = {
        "natural_end_kept": False,
        "forced_calls": [
            {
                "natural_slice_ids": ["plan_1", "gone"],
                "natural_reference_ids": [],
                "forced_slice_ids": [],
                "lost_slice_ids": ["plan_1", "gone"],
            },
            {
                "natural_slice_ids": ["plan_1", "gone"],
                "natural_reference_ids": [],
                "forced_slice_ids": ["plan_1"],
                "lost_slice_ids": ["gone"],
            },
        ],
    }
    kept = json.loads(json.dumps(record))

    found = competition._draft_note_checks(record)(_dag("plan_1"))

    assert [note.id for note in found] == ["planner_draft_lost_slice__gone"]
    assert record == kept


def test_a_draft_record_that_cannot_be_read_never_stops_the_competition(tmp_path):
    pool, _, _, _, outcome, report = _run(tmp_path, finalize={"plan_1": "deep"})

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    rows = {row["id"]: row for row in report["candidates"]}
    assert len(rows) == 3
    assert rows["plan_1"]["finalization"]["forced_calls"] == [
        {
            "natural_slice_ids": None,
            "natural_reference_ids": None,
            "forced_slice_ids": ["plan_1"],
            "lost_slice_ids": [],
        }
    ]
    assert all("verdict_refs" in row for row in rows.values())


@pytest.mark.parametrize("fenced", [False, True])
def test_a_draft_opt_in_reaches_the_openai_compatible_tool_loop(
    tmp_path, monkeypatch, fenced,
):
    from assay import Invocation
    from tests.test_backends_openai_compat import (
        _policy,
        _StubToolSet,
        _stub_response,
        _tool_round,
    )

    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text("x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n")
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))
    _, root, _, spec = _repo(tmp_path)
    text = _serialize_tier_dag(_dag("plan_1")).decode()
    natural = "```json\n" + text + "\n```" if fenced else text
    script = iter([_tool_round(), _stub_response(natural), _stub_response(text)])
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        return next(script)

    adapter = openai_compat.OpenAIBackend(model="x", capability="read_only")
    toolset = _StubToolSet()
    adapter.attach_toolset(toolset)
    adapter._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    record = {}
    draft = competition._DraftBackend(
        adapter, spec, toolset, competition._draft_finalization(spec, root, record)
    )

    result = draft.invoke(
        Invocation(
            system="s",
            user="u",
            tools=None,
            max_turns=5,
            budget_usd=None,
            policy=_policy(2, timeout_seconds=600.0),
        )
    )

    assert result.error is None
    assert result.final_message == text
    # A whole json fence is unwrapped: no forced call either way.
    assert len(sent) == 2
    assert next(script, None) is not None
    assert record["natural_end_kept"] is True
    assert record["natural_end_unwrapped"] is fenced
    assert record["forced_calls"] == []
    assert openai_compat._PLANNER_DRAFT_FINALIZATION.get() is None


@pytest.mark.parametrize("finish_reason", [None, "length"])
def test_a_truncated_fenced_draft_is_forced_whatever_its_finish_reason(
    tmp_path, monkeypatch, finish_reason,
):
    # A gateway that leaves finish_reason out is read as a natural stop; the
    # cut fence then fails the exact form and the draft is forced as today.
    from assay import Invocation
    from tests.test_backends_openai_compat import (
        _policy,
        _StubToolSet,
        _stub_response,
        _tool_round,
    )

    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text("x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n")
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))
    _, root, _, spec = _repo(tmp_path)
    text = _serialize_tier_dag(_dag("plan_1")).decode()
    cut = "```json\n" + text[: len(text) - 40]
    script = iter(
        [
            _tool_round(),
            _stub_response(cut, finish_reason=finish_reason),
            _stub_response(text),
        ]
    )
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        return next(script)

    adapter = openai_compat.OpenAIBackend(model="x", capability="read_only")
    toolset = _StubToolSet()
    adapter.attach_toolset(toolset)
    adapter._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    record = {}
    draft = competition._DraftBackend(
        adapter, spec, toolset, competition._draft_finalization(spec, root, record)
    )

    result = draft.invoke(
        Invocation(
            system="s",
            user="u",
            tools=None,
            max_turns=5,
            budget_usd=None,
            policy=_policy(2, timeout_seconds=600.0),
        )
    )

    # A cut reply that reports "length" is followed by a forced reply that
    # finished and decodes strictly: the draft keeps it.
    assert result.error is None
    assert result.final_message == text
    assert len(sent) == 3
    assert record["natural_end_kept"] is False
    assert record["natural_end_unwrapped"] is False
    (call,) = record["forced_calls"]
    assert ("kept_after_cut" in call) is (finish_reason == "length")


def _draft_through_the_adapter(
    tmp_path, monkeypatch, replies, *, max_turns=5, without_reask=False,
):
    """Play ``replies`` through a real OpenAI-compatible draft call.

    ``without_reask`` clears the opt-in's re-ask and cut-record fields, which
    leaves the keep-after-cut opt-in as it was before the re-ask.
    """

    from assay import Invocation
    from tests.test_backends_openai_compat import _policy, _StubToolSet

    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text("x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n")
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))
    _, root, _, spec = _repo(tmp_path)
    script = iter(replies)
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        step = next(script)
        if isinstance(step, BaseException):
            raise step
        return step

    adapter = openai_compat.OpenAIBackend(model="x", capability="read_only")
    toolset = _StubToolSet()
    adapter.attach_toolset(toolset)
    adapter._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    record = {}
    finalization = competition._draft_finalization(spec, root, record)
    if without_reask:
        finalization = replace(
            finalization, keeps_after_reask=None, records_after_cut=None,
        )
    draft = competition._DraftBackend(adapter, spec, toolset, finalization)
    result = draft.invoke(
        Invocation(
            system="s",
            user="u",
            tools=None,
            max_turns=max_turns,
            budget_usd=None,
            policy=_policy(2, timeout_seconds=600.0),
        )
    )
    assert next(script, None) is None
    return result, record, sent


def _plan_text():
    return _serialize_tier_dag(_dag("plan_1")).decode()


def test_a_finished_forced_reply_after_a_cut_is_the_draft_and_is_recorded(
    tmp_path, monkeypatch,
):
    from tests.test_backends_openai_compat import _stub_response, _tool_round

    text = _plan_text()
    result, record, sent = _draft_through_the_adapter(
        tmp_path,
        monkeypatch,
        [
            _tool_round(),
            _stub_response(text[: len(text) // 2], finish_reason="length"),
            _stub_response(text),
        ],
    )

    assert result.error is None
    assert result.stop_reason == "end_turn"
    assert result.final_message == text
    assert len(sent) == 3
    assert record["natural_end_kept"] is False
    (call,) = record["forced_calls"]
    assert call["after_output_cut"] is True
    assert call["forced_finish_reason"] == "stop"
    assert call["kept_after_cut"] is True
    assert call["forced_slice_ids"] == ["plan_1"]
    # A kept forced reply records exactly what it recorded before.
    assert set(call) == {
        "natural_slice_ids",
        "natural_reference_ids",
        "forced_slice_ids",
        "lost_slice_ids",
        "after_output_cut",
        "forced_finish_reason",
        "kept_after_cut",
    }
    assert set(record) == {"natural_end_kept", "natural_end_unwrapped", "forced_calls"}


def test_a_forced_reply_the_decode_accepts_is_kept_as_without_the_reask(
    tmp_path, monkeypatch,
):
    # The rule this change extends: an accepted forced reply after a cut is
    # kept with no re-ask, the same requests and the same record, whether or
    # not the opt-in carries the re-ask.
    from tests.test_backends_openai_compat import _stub_response, _tool_round

    # The planner prompt carries the workspace's base commit; two commits
    # made in different seconds differ, so both plays commit at one date.
    for name in ("GIT_AUTHOR_DATE", "GIT_COMMITTER_DATE"):
        monkeypatch.setenv(name, "2001-01-01T00:00:00+00:00")
    text = _plan_text()
    played = []
    for index, without_reask in enumerate((False, True)):
        (tmp_path / str(index)).mkdir()
        result, record, sent = _draft_through_the_adapter(
            tmp_path / str(index),
            monkeypatch,
            [
                _tool_round(),
                _stub_response(text[: len(text) // 2], finish_reason="length"),
                _stub_response(text),
            ],
            without_reask=without_reask,
        )
        played.append((
            [
                json.dumps(
                    {key: value for key, value in kwargs.items() if key != "timeout"},
                    sort_keys=True,
                    default=repr,
                )
                for kwargs in sent
            ],
            json.dumps(record, sort_keys=True),
            result.final_message,
            result.stop_reason,
            type(result.error),
            [(event.kind, event.name) for event in result.execution_trace.events],
        ))

    assert played[0] == played[1]
    requests, _record, final_message, stop_reason, error_type, events = played[0]
    assert len(requests) == 3
    assert final_message == text and stop_reason == "end_turn"
    assert error_type is type(None)
    assert ("request", "planner_draft_reask_attempt_1") not in events


def _not_strictly_a_plan(form):
    text = _plan_text()
    payload = json.loads(text)
    payload["unexpected"] = True
    return {
        "fenced": "```json\n" + text + "\n```",
        "undecodable": "The plan is ready.",
        "extra_key": json.dumps(payload),
    }[form]


@pytest.mark.parametrize("form", ["fenced", "undecodable", "extra_key"])
def test_a_forced_reply_after_a_cut_that_is_not_strictly_a_plan_still_fails(
    tmp_path, monkeypatch, form,
):
    # Each refused forced reply is now asked once more; a re-asked reply in
    # the same refused form still fails the draft.
    from tests.test_backends_openai_compat import _stub_response, _tool_round

    text = _plan_text()
    forced = _not_strictly_a_plan(form)
    result, record, sent = _draft_through_the_adapter(
        tmp_path,
        monkeypatch,
        [
            _tool_round(),
            _stub_response(text[: len(text) // 2], finish_reason="length"),
            _stub_response(forced),
            _stub_response(forced),
        ],
    )

    assert result.stop_reason == "max_turns"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert len(sent) == 4
    (call,) = record["forced_calls"]
    assert call["after_output_cut"] is True
    assert call["forced_finish_reason"] == "stop"
    assert call["kept_after_cut"] is False
    kind = "closed_schema" if form == "extra_key" else "strict_json"
    assert call["keep_refusal_kind"] == call["reask_refusal_kind"] == kind
    assert call["reask_offered"] is True
    assert call["reask_outcome"] == "refused"
    assert call["kept_after_reask"] is False
    from crucible.workflows._plan_selection import _decode_authored_dag

    # The strict part refuses before the spec is read.
    with pytest.raises(ValueError) as refusal:
        _decode_authored_dag(forced.encode(), _spec(), None)
    named = sent[3]["messages"][-1]["content"]
    assert named == openai_compat._reask_nudge(
        openai_compat.PlannerDraftRefusal(kind, str(refusal.value))
    )
    assert call["keep_refusal_chars"] == len(str(refusal.value))
    # The record keeps the message's length and digest, never its text.
    assert str(refusal.value) not in json.dumps(record)


def test_a_reasked_reply_that_decodes_is_the_draft_as_written(
    tmp_path, monkeypatch,
):
    from tests.test_backends_openai_compat import _stub_response, _tool_round

    text = _plan_text()
    result, record, sent = _draft_through_the_adapter(
        tmp_path,
        monkeypatch,
        [
            _tool_round(),
            _stub_response(text[: len(text) // 2], finish_reason="length"),
            _stub_response(_not_strictly_a_plan("extra_key")),
            _stub_response(text),
        ],
    )

    assert result.error is None
    assert result.stop_reason == "end_turn"
    assert result.final_message == text
    assert len(sent) == 4
    (call,) = record["forced_calls"]
    assert call["kept_after_cut"] is False
    assert call["kept_after_reask"] is True
    assert call["reask_outcome"] == "kept"
    assert call["reask_slice_ids"] == ["plan_1"]
    assert call["reask_lost_slice_ids"] == []
    assert record["reask_offered_count"] == 1


@pytest.mark.parametrize(
    ("reply", "finish_reason", "outcome"),
    [
        ("fenced", "stop", "refused"),
        ("plan", "length", "cut"),
        ("plan", None, "no_finish"),
    ],
)
def test_a_reasked_reply_is_held_to_the_same_strict_decode(
    tmp_path, monkeypatch, reply, finish_reason, outcome,
):
    # A fenced re-ask is refused (nothing is unwrapped); a cut or unfinished
    # one is never kept, and nothing is asked a third time.
    from tests.test_backends_openai_compat import _stub_response, _tool_round

    text = _plan_text()
    again = "```json\n" + text + "\n```" if reply == "fenced" else text
    result, record, sent = _draft_through_the_adapter(
        tmp_path,
        monkeypatch,
        [
            _tool_round(),
            _stub_response(text[: len(text) // 2], finish_reason="length"),
            _stub_response(_not_strictly_a_plan("extra_key")),
            _stub_response(again, finish_reason=finish_reason),
        ],
    )

    assert result.stop_reason == "max_turns"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert result.final_message == again
    assert len(sent) == 4
    (call,) = record["forced_calls"]
    assert call["reask_outcome"] == outcome
    assert call["kept_after_reask"] is False


def test_a_reask_refused_until_its_429_allowance_is_spent_fails_and_is_recorded(
    tmp_path, monkeypatch,
):
    # The re-ask is never served: the draft is not kept, the call is booked
    # complete (a lost call), and the record names the re-ask's end.
    from tests.test_backends_openai_compat import (
        _SPENT_429,
        _RateLimitReply,
        _stub_response,
        _tool_round,
        _virtual_429_clock,
    )

    text = _plan_text()
    _virtual_429_clock(monkeypatch)
    result, record, sent = _draft_through_the_adapter(
        tmp_path,
        monkeypatch,
        [
            _tool_round(),
            _stub_response(text[: len(text) // 2], finish_reason="length"),
            _stub_response(_not_strictly_a_plan("extra_key")),
            *(_RateLimitReply() for _ in range(_SPENT_429)),
        ],
    )

    assert len(sent) == 3 + _SPENT_429
    assert result.stop_reason == "error"
    assert (result.error.kind, result.error.http_status) == ("transport", 429)
    assert result.completeness.token_usage_complete is True
    assert result.completeness.cost_complete is True
    (call,) = record["forced_calls"]
    assert call["kept_after_cut"] is False
    assert call["keep_refusal_kind"] == "closed_schema"
    assert call["keep_refusal_chars"] > 0
    assert call["reask_offered"] is True
    assert call["reask_outcome"] == "http_429_unserved"
    assert call["reask_finish_reason"] is None
    assert call["kept_after_reask"] is False
    assert "reask_refusal_kind" not in call
    assert "reask_slice_ids" not in call
    assert record["reask_offered_count"] == 1


def test_a_forced_reply_cut_again_after_a_cut_still_fails(tmp_path, monkeypatch):
    from tests.test_backends_openai_compat import _stub_response, _tool_round

    text = _plan_text()
    result, record, sent = _draft_through_the_adapter(
        tmp_path,
        monkeypatch,
        [
            _tool_round(),
            _stub_response(text[: len(text) // 2], finish_reason="length"),
            _stub_response(text, finish_reason="length"),
        ],
    )

    assert result.stop_reason == "max_turns"
    assert isinstance(result.error, MaxTurnsExceeded)
    # Never asked again; the cut forced reply is now recorded as such.
    assert len(sent) == 3
    (call,) = record["forced_calls"]
    assert call["after_output_cut"] is True
    assert call["forced_finish_reason"] == "length"
    assert call["kept_after_cut"] is False
    assert call["keep_offered"] is False
    assert "reask_offered" not in call and "reask_offered_count" not in record


def test_the_refusal_kind_is_the_decoders_own(tmp_path):
    text = _plan_text()
    payload = json.loads(text)
    scope = json.loads(text)
    scope["tiers"][0]["slices"][0]["directive"]["files_in_scope"] = ["./"]
    cycle = json.loads(text)
    cycle["tiers"][0]["depends_on"] = [cycle["tiers"][0]["tier_id"]]
    payload["tiers"][0]["unexpected"] = True
    kinds = {}
    for name, forced in {
        "strict_json": "not JSON",
        "closed_schema": json.dumps(payload),
        "topology": json.dumps(cycle),
        "scope_path": json.dumps(scope),
    }.items():
        record = {}
        opt_in = competition._draft_finalization(_spec(), tmp_path, record)
        opt_in.record_forced(text[:10], forced)
        verdict = opt_in.keeps_after_cut(forced, "stop")
        assert isinstance(verdict, openai_compat.PlannerDraftRefusal)
        kinds[name] = (verdict.kind, record["forced_calls"][0]["keep_refusal_kind"])

    assert kinds == {name: (name, name) for name in kinds}


def test_only_the_decoders_own_refusal_is_named(tmp_path, monkeypatch):
    from crucible.workflows import _plan_selection

    def broken(*_args):
        raise TypeError("internal fault at /abs/path")

    monkeypatch.setattr(_plan_selection, "_decode_authored_dag", broken)
    record = {}
    opt_in = competition._draft_finalization(_spec(), tmp_path, record)
    opt_in.record_forced("x", "y")

    assert opt_in.keeps_after_cut("y", "stop") is False
    (call,) = record["forced_calls"]
    assert call["keep_refusal_kind"] == "internal"
    assert "keep_refusal_chars" not in call and "reask_offered" not in call
    assert "/abs/path" not in json.dumps(record)


def test_a_fault_of_the_check_is_never_sent_to_the_model(tmp_path, monkeypatch):
    from crucible.workflows import _plan_selection
    from tests.test_backends_openai_compat import _stub_response, _tool_round

    def broken(*_args):
        raise TypeError("internal fault at /abs/path")

    text = _plan_text()
    monkeypatch.setattr(_plan_selection, "_decode_authored_dag", broken)
    result, record, sent = _draft_through_the_adapter(
        tmp_path,
        monkeypatch,
        [
            _tool_round(),
            _stub_response(text[: len(text) // 2], finish_reason="length"),
            _stub_response(text),
        ],
    )

    assert result.stop_reason == "max_turns"
    assert len(sent) == 3
    assert "/abs/path" not in json.dumps(sent, default=repr)


def test_a_draft_is_asked_again_at_most_once_over_its_attempts(tmp_path):
    record = {}
    opt_in = competition._draft_finalization(_spec(), tmp_path, record)
    verdicts = []
    for _attempt in range(2):
        opt_in.record_forced("cut", "not JSON")
        verdicts.append(opt_in.keeps_after_cut("not JSON", "stop"))
        opt_in.keeps_after_reask("replied", "still not JSON", "stop")

    assert isinstance(verdicts[0], openai_compat.PlannerDraftRefusal)
    assert verdicts[1] is False
    first, second = record["forced_calls"]
    assert first["reask_offered"] is True and "reask_offered" not in second
    assert record["reask_offered_count"] == 1


def test_a_slice_the_reasked_reply_dropped_is_noted_to_the_reviewers():
    record = {
        "forced_calls": [
            {
                "natural_slice_ids": ["plan_1", "gone"],
                "natural_reference_ids": [],
                "forced_slice_ids": None,
                "lost_slice_ids": [],
                "reask_lost_slice_ids": ["gone"],
            }
        ]
    }

    notes = competition._draft_note_checks(record)(_dag("plan_1"))

    assert "planner_draft_lost_slice__gone" in [note.id for note in notes]


def test_a_turn_limit_draft_is_not_kept_even_when_its_forced_reply_decodes(
    tmp_path, monkeypatch,
):
    from tests.test_backends_openai_compat import _stub_response, _tool_round

    result, record, _sent = _draft_through_the_adapter(
        tmp_path,
        monkeypatch,
        [_tool_round(finish_reason="length"), _stub_response(_plan_text())],
        max_turns=1,
    )

    assert result.stop_reason == "max_turns"
    assert isinstance(result.error, MaxTurnsExceeded)
    (call,) = record["forced_calls"]
    assert "kept_after_cut" not in call


def test_a_draft_kept_after_a_cut_is_reviewed_compared_and_counted(tmp_path):
    pool, _, _, _, outcome, report = _run(
        tmp_path, finalize={"plan_1": "after_cut"}
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    rows = {row["id"]: row for row in report["candidates"]}
    row = rows["plan_1"]
    assert row["status"] == rows["plan_2"]["status"]
    assert row["accepted"] is True
    assert "verdict_refs" in row
    (call,) = row["finalization"]["forced_calls"]
    assert call["after_output_cut"] is True
    assert call["forced_finish_reason"] == "stop"
    assert call["kept_after_cut"] is True
    assert report["kept_after_cut_count"] == 1
    labels = [label for label, _result in pool.order]
    assert {"plan_1_critic", "plan_1_judge", "comparison"} <= set(labels)
    comparison = [
        invocation.user
        for backend in pool.backends
        if backend.label == "comparison"
        for invocation in backend.invocations
    ]
    assert comparison and all("plan_1" in user for user in comparison)


def test_a_fenced_forced_reply_after_a_cut_leaves_the_draft_failed(tmp_path):
    pool, _, _, _, outcome, report = _run(
        tmp_path, finalize={"plan_1": "after_cut_fenced"}
    )

    rows = {row["id"]: row for row in report["candidates"]}
    assert "verdict_refs" not in rows["plan_1"]
    assert "turn budget" in rows["plan_1"]["reason"]
    assert "kept_after_cut_count" not in report
    assert "plan_1_critic" not in [label for label, _result in pool.order]
    # The failed draft's record is kept: a refused keep, not offered again
    # because this fake adapter sends no re-ask.
    (call,) = rows["plan_1"]["finalization"]["forced_calls"]
    assert call["kept_after_cut"] is False
    assert call["keep_refusal_kind"] == "strict_json"
    assert call["reask_offered"] is True and "reask_outcome" not in call
    assert report["draft_finalization"]["plan_1"] == rows["plan_1"]["finalization"]
    assert "reask_count" not in report


def test_a_draft_kept_after_a_reask_is_reviewed_compared_and_counted(tmp_path):
    pool, _, _, _, outcome, report = _run(
        tmp_path, finalize={"plan_1": "after_cut_reask"}
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    row = _rows(report)["plan_1"]
    assert row["accepted"] is True
    assert "verdict_refs" in row
    (call,) = row["finalization"]["forced_calls"]
    assert call["kept_after_cut"] is False
    assert call["kept_after_reask"] is True
    assert report["kept_after_reask_count"] == 1
    assert report["reask_count"] == 1
    assert "kept_after_cut_count" not in report
    labels = [label for label, _result in pool.order]
    assert {"plan_1_critic", "plan_1_judge", "comparison"} <= set(labels)


def test_a_failed_reask_leaves_the_draft_failed_and_recorded(tmp_path):
    pool, _, _, _, outcome, report = _run(
        tmp_path, finalize={"plan_1": "after_cut_reask_refused"}
    )

    row = _rows(report)["plan_1"]
    assert "verdict_refs" not in row
    assert "turn budget" in row["reason"]
    (call,) = row["finalization"]["forced_calls"]
    assert call["keep_refusal_kind"] == call["reask_refusal_kind"] == "strict_json"
    assert call["reask_outcome"] == "refused"
    assert call["reask_finish_reason"] == "stop"
    assert call["kept_after_reask"] is False
    assert report["reask_count"] == 1
    assert "kept_after_reask_count" not in report
    assert "plan_1_critic" not in [label for label, _result in pool.order]


def test_a_reask_a_lying_adapter_keeps_is_still_refused_by_the_competition(
    tmp_path,
):
    pool, _, _, _, _outcome, report = _run(
        tmp_path, finalize={"plan_1": "after_cut_reask_liar"}
    )

    row = _rows(report)["plan_1"]
    assert row["status"] == "invalid_candidate"
    assert "verdict_refs" not in row
    assert "kept_after_reask_count" not in report
    assert "plan_1_critic" not in [label for label, _result in pool.order]


def test_a_failed_drafts_record_is_kept_when_the_competition_stops(tmp_path):
    _pool, _, _, _, outcome, report = _run(
        tmp_path,
        defect="unknown_usage",
        finalize={"plan_1": "after_cut_reask_refused"},
    )

    assert outcome.status == "budget_accounting_incomplete"
    assert report["candidates"] == []
    (call,) = report["draft_finalization"]["plan_1"]["forced_calls"]
    assert call["reask_outcome"] == "refused"
    assert report["reask_count"] == 1


def test_a_run_without_a_cut_draft_writes_what_it_wrote_before(
    tmp_path, monkeypatch,
):
    finalize = {"plan_1": "lost", "plan_2": "fenced", "plan_3": "keep"}
    _pool, _, _, _, after, after_report = _run(
        tmp_path / "after", finalize=finalize
    )
    made = competition._draft_finalization

    def without_the_keep(*args, **kwargs):
        return replace(
            made(*args, **kwargs),
            keeps_after_cut=None,
            keeps_after_reask=None,
            records_after_cut=None,
        )

    monkeypatch.setattr(competition, "_draft_finalization", without_the_keep)
    _pool_b, _, _, _, before, before_report = _run(
        tmp_path / "before", finalize=finalize
    )

    assert after.accepted and before.accepted
    # Verdict records carry their own times; their number is compared.
    differ = [
        (row["id"], key)
        for row, old in zip(after_report["candidates"], before_report["candidates"])
        for key in row.keys() | old.keys()
        if (
            len(row.get(key, ())) != len(old.get(key, ()))
            if key == "verdict_refs"
            else row.get(key) != old.get(key)
        )
    ]
    assert len(after_report["candidates"]) == len(before_report["candidates"]) == 3
    assert differ == []
    assert after_report.keys() == before_report.keys()
    assert "kept_after_cut_count" not in after_report
    for key in ("natural_end_unwrap_count", "reference_repair_count", "status"):
        assert after_report[key] == before_report[key]
    assert [label for label, _ in _pool.order] == [
        label for label, _ in _pool_b.order
    ]


def test_a_kept_natural_end_draft_was_asked_under_the_stated_rules(
    tmp_path, monkeypatch,
):
    # Both changes at once: the OpenAI-compatible draft keeps its natural end
    # (no forced call), and every request of that draft states the rules
    # before the product guidance.
    from assay import Invocation
    from assay.types.policy import PlanPolicy
    from tests.test_backends_openai_compat import (
        _policy,
        _StubToolSet,
        _stub_response,
        _tool_round,
    )

    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text("x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n")
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))
    _, root, _, spec = _repo(tmp_path)
    product = "Keep each contract in one slice."
    spec = replace(spec, plan_policy=PlanPolicy(planner_guidance=product))
    text = _serialize_tier_dag(_dag("plan_1")).decode()
    script = iter([_tool_round(), _stub_response(text)])
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        return next(script)

    adapter = openai_compat.OpenAIBackend(model="x", capability="read_only")
    toolset = _StubToolSet()
    adapter.attach_toolset(toolset)
    adapter._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    record = {}
    draft = competition._DraftBackend(
        adapter, spec, toolset, competition._draft_finalization(spec, root, record)
    )

    result = draft.invoke(
        Invocation(
            system="s",
            user="u",
            tools=None,
            max_turns=5,
            budget_usd=None,
            policy=_policy(2, timeout_seconds=600.0),
        )
    )

    assert result.error is None
    assert result.final_message == text
    assert record == {
        "natural_end_kept": True,
        "natural_end_unwrapped": False,
        "forced_calls": [],
    }
    assert len(sent) == 2
    rules = plan.planner_rule_guidance()
    for request in sent:
        (user,) = [
            message["content"]
            for message in request["messages"]
            if message["role"] == "user"
        ]
        assert plan.compose_planner_guidance(product) in user
        assert user.index(rules) < user.index(product)


@pytest.mark.parametrize("consulted", [False, True])
def test_intent_notes_are_only_for_drafts_whose_adapter_consulted_the_opt_in(
    tmp_path, consulted,
):
    # The slice id has the short shape and its intent holds an id-shaped word.
    def short_id(payload):
        slice_ = payload["tiers"][0]["slices"][0]
        slice_["id"] = slice_["directive"]["slice_id"] = "s1"
        slice_["directive"]["intent"] = "implement the thing, upload to s3"

    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_1": short_id},
        finalize={"plan_1": "fenced"} if consulted else None,
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    rows = {row["id"]: row for row in report["candidates"]}
    field = "context:" + PLANNER_DRAFT_NOTES_FIELD
    reviewers = [
        invocation
        for backend in pool.backends
        if backend.label in {"plan_1_critic", "plan_1_judge"}
        for invocation in backend.invocations
    ]
    assert len(reviewers) == 2
    if consulted:
        assert [note["id"] for note in rows["plan_1"]["draft_notes"]] == [
            "intent_names_absent_slice__s1__s3"
        ]
        assert all(field in _frames(invocation.user) for invocation in reviewers)
    else:
        # A route that never consults the opt-in (any adapter but the
        # OpenAI-compatible tool loop) keeps its reviewer prompts as before.
        assert "draft_notes" not in rows["plan_1"]
        assert "finalization" not in rows["plan_1"]
        assert all(
            field not in _frames(invocation.user)
            and PLANNER_DRAFT_NOTES_FIELD not in invocation.user
            for invocation in reviewers
        )


# Every fixture draft cites "implement the thing"; this intent holds that
# sentence with a code span, so each draft has dropped one backtick pair.
_MARKUP_INTENT = "implement the `thing`"


@pytest.mark.parametrize("synthesis", [False, True])
def test_competition_drafts_and_synthesis_get_runner_reference_repair(
    tmp_path, synthesis,
):
    _, _, corpus, _, outcome, report = _run(
        tmp_path, intent=_MARKUP_INTENT, synthesis=synthesis,
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert outcome.spec.tier_dag.tiers[0].slices[0].directive.requirement_refs == (
        _MARKUP_INTENT,
    )
    assert [row["reference_repairs"] for row in report["candidates"]] == [1, 1, 1]
    for row in report["candidates"]:
        (ref,) = row["reference_repair_refs"]
        record = json.loads(
            (
                corpus.spec_dir / "artifacts/plan_reference_repairs"
                / (ref.split(":", 1)[1] + ".bin")
            ).read_text()
        )
        assert record["candidate"] == row["id"]
        assert record["transformed_candidate_digest"] == row["digest"]
        assert [
            (s["original"], s["span"], s["source_id"], s["start"], s["end"])
            for s in record["substitutions"]
        ] == [("implement the thing", _MARKUP_INTENT, "intent", 0, 21)]
    if synthesis:
        assert report["synthesis"]["reference_repairs"] == 1
        assert report["reference_repair_count"] == 4
    else:
        assert report["reference_repair_count"] == 3


def test_competition_without_slips_records_no_reference_repair(tmp_path):
    _, _, corpus, _, outcome, report = _run(tmp_path)

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert report["reference_repair_count"] == 0
    assert [row["reference_repairs"] for row in report["candidates"]] == [0, 0, 0]
    assert not (corpus.spec_dir / "artifacts/plan_reference_repairs").exists()


def test_unreviewed_draft_row_carries_zero_reference_repairs(tmp_path):
    _, _, _, _, outcome, report = _run(
        tmp_path, intent=_MARKUP_INTENT, defect="invalid",
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    rows = {row["id"]: row for row in report["candidates"]}
    assert rows["plan_2"]["status"] == "invalid_candidate"
    assert [
        (rows[name]["reference_repairs"], len(rows[name]["reference_repair_refs"]))
        for name in ("plan_1", "plan_2", "plan_3")
    ] == [(1, 1), (0, 0), (1, 1)]
    assert report["reference_repair_count"] == 2


def test_reference_repair_is_counted_when_review_raises(tmp_path):
    _, root, corpus, spec = _repo(tmp_path, intent=_MARKUP_INTENT)
    sink: list[dict] = []
    with pytest.raises(RuntimeError, match="cleanup"):
        competition.run_plan_competition(
            spec,
            pool=Pool(defect="cleanup"),
            corpus=corpus,
            cwd=str(root),
            run_dir=corpus.spec_dir / "runs/competition",
            planner_role="plan_planner",
            critic_role="plan_critic",
            judge_role="plan_judge",
            critic_rubric=load("plan_critic"),
            judge_rubric=load("plan_judge"),
            budget_usd=10,
            reference_repairs=sink,
        )
    report = json.loads(
        (corpus.spec_dir / "runs/competition/plan_competition.json").read_text()
    )
    recorded = list((corpus.spec_dir / "artifacts/plan_reference_repairs").iterdir())

    assert len(recorded) == 1
    assert [entry["candidate"] for entry in sink] == ["plan_1"]
    assert report["reference_repair_count"] == 1


# The quote-class repair on every planning path. The intent holds a quoted
# word; the references below are written for these tests.
_QUOTED_INTENT = 'implement the "thing"'
_TYPOGRAPHIC_REF = "implement the “thing”"
_LOW_NINE_REF = "implement the „thing“"
# The fixture drafts' own reference: the quotes dropped, which no rule maps.
_DROPPED_REF = "implement the thing"
_NO_UNMAPPED = {"forced": 0, "correction": 0, "revision": 0}


def _cite(*refs):
    def edit(payload):
        payload["tiers"][0]["slices"][0]["directive"]["requirement_refs"] = list(
            refs
        )

    return edit


def _quote_records(corpus, refs):
    records = []
    for ref in refs:
        (path,) = corpus.spec_dir.rglob(ref.split(":", 1)[1] + ".bin")
        assert path.parent.name == "plan_quote_class_reference_repairs"
        records.append(json.loads(path.read_text()))
    return records


@pytest.mark.parametrize("synthesis", [False, True])
def test_every_draft_route_and_a_synthesis_get_the_quote_class_repair(
    tmp_path, synthesis,
):
    # plan_1 ends naturally, plan_2 is forced, plan_3's route never consults
    # the opt-in: the same repair and the same gate on each.
    pool, _, corpus, _, outcome, report = _run(
        tmp_path,
        intent=_QUOTED_INTENT,
        synthesis=synthesis,
        synthesized=_payload("combined", _cite(_LOW_NINE_REF)),
        finalize={"plan_1": "keep", "plan_2": "fenced"},
        draft_edit={
            "plan_1": _cite(_TYPOGRAPHIC_REF),
            "plan_2": _cite(_TYPOGRAPHIC_REF),
            "plan_3": _cite(_LOW_NINE_REF),
        },
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert outcome.spec.tier_dag.tiers[0].slices[0].directive.requirement_refs == (
        _QUOTED_INTENT,
    )
    rows = _rows(report)
    assert rows["plan_1"]["finalization"]["natural_end_kept"] is True
    assert rows["plan_2"]["finalization"]["forced_calls"]
    assert "finalization" not in rows["plan_3"]
    reviewed = [*_DRAFTS, *(["synthesis"] if synthesis else [])]
    for name in reviewed:
        row = report["synthesis"] if name == "synthesis" else rows[name]
        assert _reviewed(pool, name) == {name + "_critic", name + "_judge"}
        assert (row["reference_repairs"], row["reference_repair_refs"]) == (0, [])
        assert row["quote_class_repairs"] == 1
        (record,) = _quote_records(corpus, row["quote_class_repair_refs"])
        assert record["candidate"] == name
        assert record["policy"] == "runner_quote_class_reference_repair_v1"
        assert record["transformed_candidate_digest"] == row.get(
            "digest", str(hash_record(outcome.spec.tier_dag))
        )
        (substitution,) = record["substitutions"]
        assert substitution["original"] in (_TYPOGRAPHIC_REF, _LOW_NINE_REF)
        assert (
            substitution["span"], substitution["start"], substitution["end"]
        ) == (_QUOTED_INTENT, 0, len(_QUOTED_INTENT))
    assert report["quote_class_repair_count"] == len(reviewed)
    assert report["reference_repair_count"] == 0
    assert report["unmapped_reference_findings"] == _NO_UNMAPPED
    assert not (corpus.spec_dir / "artifacts/plan_reference_repairs").exists()


def test_a_correction_gets_the_quote_class_repair_and_the_forced_loss_is_counted(
    tmp_path,
):
    sink: list[dict] = []
    pool, _, corpus, _, outcome, report = _run(
        tmp_path,
        intent=_QUOTED_INTENT,
        finalize={"plan_1": "fenced"},
        draft_edit={
            "plan_2": _cite(_QUOTED_INTENT),
            "plan_3": _cite(_QUOTED_INTENT),
        },
        correct={"plan_1": _reply(_payload("plan_1", _cite(_TYPOGRAPHIC_REF)))},
        options={"reference_repairs": sink},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    row = _rows(report)["plan_1"]
    # The forced draft's dropped quotes reached the unchanged gate as written.
    assert row["correction"]["status"] == "corrected", row
    assert row["accepted"] is True
    assert _reviewed(pool, "plan_1_corrected") == {
        "plan_1_corrected_critic",
        "plan_1_corrected_judge",
    }
    (record,) = _quote_records(corpus, row["quote_class_repair_refs"])
    assert record["candidate"] == "plan_1_corrected"
    assert [s["original"] for s in record["substitutions"]] == [_TYPOGRAPHIC_REF]
    assert report["quote_class_repair_count"] == 1
    assert report["unmapped_reference_findings"] == {**_NO_UNMAPPED, "forced": 1}
    assert [
        (entry["candidate"], entry["path"], entry["findings"])
        for entry in sink
        if entry.get("kind") == "unmapped_reference_findings"
    ] == [("plan_1", "forced", 1)]
    summary = plan._reference_repair_summaries(sink)
    assert summary["quote_class_reference_repairs"]["count"] == 1
    assert summary["reference_repairs"] == {"count": 0, "records": []}
    assert {
        key: value
        for key, value in summary["unmapped_reference_findings"].items()
        if key != "records"
    } == report["unmapped_reference_findings"]


def test_unmapped_reference_findings_count_forced_and_correction_replies_only(
    tmp_path,
):
    sink: list[dict] = []
    _, _, corpus, _, outcome, report = _run(
        tmp_path,
        intent=_QUOTED_INTENT,
        # plan_1 is forced, plan_2 ends naturally: both drop the quotes.
        finalize={"plan_1": "fenced", "plan_2": "keep"},
        draft_edit={"plan_3": _cite(_QUOTED_INTENT)},
        correct={
            # The correction drops them again: still no rule maps it.
            "plan_1": _reply(_payload("plan_1", _cite("implement thing"))),
            "plan_2": _reply(_payload("plan_2", _cite(_QUOTED_INTENT))),
        },
        options={"reference_repairs": sink},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    rows = _rows(report)
    assert rows["plan_1"]["accepted"] is False
    assert rows["plan_2"]["accepted"] is True
    # The natural end of plan_2 is not a strict reply and is not counted.
    assert report["unmapped_reference_findings"] == {
        "forced": 1, "correction": 1, "revision": 0,
    }
    assert [
        (entry["candidate"], entry["path"], entry["findings"])
        for entry in sink
        if entry.get("kind") == "unmapped_reference_findings"
    ] == [("plan_1", "forced", 1), ("plan_1_corrected", "correction", 1)]
    assert report["quote_class_repair_count"] == 0
    assert not (
        corpus.spec_dir / "artifacts/plan_quote_class_reference_repairs"
    ).exists()


@pytest.mark.parametrize("case", ["merged_plan", "drafts"])
@pytest.mark.parametrize("reference", [_TYPOGRAPHIC_REF, _DROPPED_REF])
def test_a_revision_gets_the_quote_class_repair_before_the_unchanged_gate(
    tmp_path, monkeypatch, case, reference,
):
    target, options = _revision_case(monkeypatch, case)
    revised = _payload(
        "combined" if target == "synthesis" else target,
        _add_later_slice,
        _cite(reference),
    )
    for tier in revised["tiers"]:
        tier["slices"][0]["directive"]["requirement_refs"] = [reference]
    exact = _cite(_QUOTED_INTENT)
    _, _, corpus, _, outcome, report = _run(
        tmp_path,
        intent=_QUOTED_INTENT,
        synthesized=_payload("combined", exact),
        draft_edit=dict.fromkeys(_DRAFTS, exact),
        revise={target: _reply(revised)},
        **options,
    )

    row = _owner_row(report, target)
    assert row["revision"]["review_label"] == target + "_revised"
    if reference == _TYPOGRAPHIC_REF:
        assert outcome.accepted, (outcome.status, outcome.reason, report)
        assert row["revision"]["revised_status"] == "accepted"
        assert row["quote_class_repairs"] == 2
        (record,) = _quote_records(corpus, row["quote_class_repair_refs"])
        assert record["candidate"] == target + "_revised"
        assert report["quote_class_repair_count"] == 2
        assert report["unmapped_reference_findings"] == _NO_UNMAPPED
    else:
        # The unchanged gate refused the revised plan as written.
        assert row["revision"]["revised_status"] in _GATE_STATUSES
        assert row["quote_class_repairs"] == 0
        assert report["unmapped_reference_findings"] == {
            **_NO_UNMAPPED, "revision": 2,
        }


def _request_digests(pool, tmp_path):
    # Every request the run sent, as (label, digest), with the run's own
    # folder written out of it.
    root = str(tmp_path)
    return sorted(
        (
            backend.label,
            hashlib.sha256(
                json.dumps(
                    [invocation.system, invocation.user],
                    ensure_ascii=False,
                ).replace(root, "<run>").encode("utf-8")
            ).hexdigest(),
        )
        for backend in pool.backends
        for invocation in backend.invocations
    )


def test_reviewer_and_correction_requests_are_the_same_with_or_without_a_repair(
    tmp_path, monkeypatch,
):
    # The same commit in both runs, so the two workspaces have one identity.
    for name in ("GIT_AUTHOR_DATE", "GIT_COMMITTER_DATE"):
        monkeypatch.setenv(name, "2001-01-01T00:00:00+00:00")
    digests = {}
    for name, ref in (("exact", _QUOTED_INTENT), ("repaired", _TYPOGRAPHIC_REF)):
        run_root = tmp_path / name
        pool, _, _, _, outcome, report = _run(
            run_root,
            intent=_QUOTED_INTENT,
            finalize={"plan_1": "fenced"},
            # plan_2's second reference is invented: its draft is corrected.
            draft_edit={
                "plan_1": _cite(ref),
                "plan_2": _cite(ref, "build it as planned"),
                "plan_3": _cite(ref),
            },
            correct={"plan_2": _reply(_payload("plan_2", _cite(_QUOTED_INTENT)))},
        )
        assert outcome.accepted, (outcome.status, outcome.reason, report)
        # plan_1, plan_2 and plan_3 each repair one reference when it is
        # typographic; the correction reply is exact.
        assert report["quote_class_repair_count"] == (
            3 if ref == _TYPOGRAPHIC_REF else 0
        )
        digests[name] = _request_digests(pool, run_root)
    labels = {label for label, _digest in digests["exact"]}
    assert {"plan_1_critic", "plan_1_judge", "plan_2_correction"} <= labels
    assert digests["exact"] == digests["repaired"]


@pytest.mark.parametrize(
    "defect,expected",
    [("invalid", True), ("invalid_reference", True), ("unknown_usage", False)],
)
def test_failed_draft_never_hides_spend_or_borrows_other_branch_acceptance(
    tmp_path, defect, expected
):
    pool, _, corpus, spec, outcome, report = _run(tmp_path, defect=defect)
    assert outcome.accepted is expected
    assert outcome.cost_usd >= 0.06
    assert corpus.latest_spec() == spec
    if not expected:
        assert not any(name == "comparison" for name, _ in pool.order)
        assert outcome.accounting_debt == ("cost_complete",)
    assert all(backend.closed.is_set() for backend in pool.backends)
    assert report["calls"]


def test_comparison_source_change_blocks_an_otherwise_accepted_winner(tmp_path):
    workspace, root, corpus, spec = _repo(tmp_path)
    pool = Pool(mutate=lambda: (root / "src/thing.py").write_text("changed = True\n"))
    outcome = competition.run_plan_competition(
        spec,
        pool=pool,
        corpus=corpus,
        cwd=str(root),
        run_dir=corpus.spec_dir / "runs/competition",
        planner_role="plan_planner",
        critic_role="plan_critic",
        judge_role="plan_judge",
        critic_rubric=load("plan_critic"),
        judge_rubric=load("plan_judge"),
        budget_usd=10,
    )
    assert not outcome.accepted and outcome.status == "validate_blocked"
    assert corpus.latest_spec() == spec and outcome.spec.tier_dag is None


def test_cleanup_after_paid_review_retains_receipt_and_no_publishable_outcome(tmp_path):
    workspace, root, corpus, spec = _repo(tmp_path)
    pool = Pool(defect="cleanup")
    with pytest.raises(RuntimeError, match="cleanup"):
        competition.run_plan_competition(
            spec,
            pool=pool,
            corpus=corpus,
            cwd=str(root),
            run_dir=corpus.spec_dir / "runs/competition",
            planner_role="plan_planner",
            critic_role="plan_critic",
            judge_role="plan_judge",
            critic_rubric=load("plan_critic"),
            judge_rubric=load("plan_judge"),
            budget_usd=10,
        )
    report = json.loads(
        (corpus.spec_dir / "runs/competition/plan_competition.json").read_text()
    )
    assert report["cost_usd"] == pytest.approx(0.08)
    assert len(report["calls"]) == 5
    assert corpus.latest_spec() == spec
    assert not any(name == "comparison" for name, _ in pool.order)


def test_default_plan_cli_uses_three_planners_and_resolves_submodule_once(
    tmp_path, monkeypatch
):
    workspace, root, corpus, spec = _repo(tmp_path, submodule=True)
    pool = Pool()

    @contextmanager
    def backend_pool(*args, **kwargs):
        yield pool

    monkeypatch.setattr(plan, "backend_pool", backend_pool)
    assert (
        plan.main(
            [
                "--spec",
                str(corpus.spec_dir),
                "--cwd",
                str(workspace),
                "--budget-usd",
                "10",
                "--enable-source-tools",
            ]
        )
        == 0
    )
    assert corpus.latest_spec().tier_dag == _dag("plan_1")
    assert len([b for b in pool.backends if b.label in pool.finished]) == 3
    assert all(
        backend.closed.is_set() for backend in pool.backends if backend.invocations
    )
    (run,) = corpus.spec_dir.glob("runs/*_plan_*")
    summary = json.loads((run / "summary.json").read_text())
    assert summary["costs"]["rollup_incomplete"] is False
    assert summary["cost_usd_is_lower_bound"] is False
    assert summary["reference_repairs"] == {"count": 0, "records": []}


def test_plan_cli_summary_counts_runner_reference_repairs(tmp_path, monkeypatch):
    workspace, root, corpus, spec = _repo(tmp_path, intent=_MARKUP_INTENT)
    pool = Pool()

    @contextmanager
    def backend_pool(*args, **kwargs):
        yield pool

    monkeypatch.setattr(plan, "backend_pool", backend_pool)
    assert plan.main([
        "--spec", str(corpus.spec_dir), "--cwd", str(root),
        "--budget-usd", "10", "--enable-source-tools",
    ]) == 0
    (run,) = corpus.spec_dir.glob("runs/*_plan_*")
    summary = json.loads((run / "summary.json").read_text())
    assert summary["reference_repairs"]["count"] == 3
    assert sorted(
        entry["candidate"] for entry in summary["reference_repairs"]["records"]
    ) == ["plan_1", "plan_2", "plan_3"]


def test_plan_cli_failure_summary_counts_runner_reference_repairs(
    tmp_path, monkeypatch,
):
    _, root, corpus, _ = _repo(tmp_path, intent=_MARKUP_INTENT)
    pool = Pool(defect="cleanup")

    @contextmanager
    def backend_pool(*args, **kwargs):
        yield pool

    monkeypatch.setattr(plan, "backend_pool", backend_pool)
    with pytest.raises(RuntimeError, match="cleanup"):
        plan.main([
            "--spec", str(corpus.spec_dir), "--cwd", str(root),
            "--budget-usd", "10", "--enable-source-tools",
        ])
    (run,) = corpus.spec_dir.glob("runs/*_plan_*")
    summary = json.loads((run / "summary.json").read_text())
    assert summary["status"] == "failed"
    assert summary["reference_repairs"]["count"] == 1
    assert [
        entry["candidate"] for entry in summary["reference_repairs"]["records"]
    ] == ["plan_1"]


def test_architect_without_draft_corrections_accepts_fresh_synthesis_with_one_total_budget(
    tmp_path, monkeypatch
):
    workspace, root, corpus, spec = _repo(tmp_path, submodule=True)
    pool = Pool(synthesis=True, exhaust=True)

    @contextmanager
    def backend_pool(*args, **kwargs):
        yield pool

    monkeypatch.setattr(architect, "backend_pool", backend_pool)
    monkeypatch.setattr(
        architect, "run_tier", lambda **kw: pytest.fail("no tier budget remains")
    )
    assert (
        architect.run_architect(
            spec=corpus.spec_dir,
            cwd=str(root),
            budget_usd=10,
            enable_source_tools=True,
            # Without draft corrections, whose shares this budget leaves unspent.
            max_draft_corrections=0,
        )
        == 1
    )
    assert corpus.latest_spec().tier_dag == _dag("combined")
    (run,) = corpus.spec_dir.glob("runs/*_architect_*")
    summary = json.loads((run / "summary.json").read_text())
    assert summary["authoritative_spent_usd"] == pytest.approx(10)
    assert summary["budget_remaining_usd"] == 0
    assert summary["tiers_executed"] == 0
    assert len([b for b in pool.backends if b.label in pool.finished]) == 3


@pytest.mark.parametrize(
    "component", ["plan_competition", "plan_selection", "plan_source_snapshot"]
)
def test_new_acceptance_component_changes_invalidate_reuse(
    tmp_path, monkeypatch, component
):
    _, root, _, spec = _repo(tmp_path)
    kwargs = dict(
        critic_rubric=load("plan_critic"),
        judge_rubric=load("plan_judge"),
        candidate_transform=None,
        cwd=root,
    )
    before = provenance.plan_contract_fingerprint(spec, **kwargs)
    original = provenance._file_digest

    def changed(path, *, label):
        return (
            "sha256:" + "f" * 64
            if Path(path).name == f"_{component}.py"
            else original(path, label=label)
        )

    monkeypatch.setattr(provenance, "_file_digest", changed)
    after = provenance.plan_contract_fingerprint(spec, **kwargs)
    assert before != after
    assert (
        after.component_digests[f"planner.{component}"]
        != before.component_digests[f"planner.{component}"]
    )


@pytest.mark.parametrize(
    "private_path",
    [
        ".crucible/specs/other-project/other-goal/retained.py",
        ".CRUCIBLE/specs/other-project/other-goal/retained.py",
    ],
)
def test_private_state_citations_cannot_reenter_drafts_through_live_source_gates(
    tmp_path, private_path
):
    _, root, corpus, spec = _repo(tmp_path)
    private = root / private_path
    private.parent.mkdir(parents=True)
    private.write_text("secret_sibling_reasoning = True\n")
    pool = Pool(
        reference={
            "reference_id": "sibling",
            "path": private_path,
            "sha256": "sha256:" + hashlib.sha256(private.read_bytes()).hexdigest(),
            "start_line": 1,
            "end_line": 1,
        }
    )
    outcome = competition.run_plan_competition(
        spec,
        pool=pool,
        corpus=corpus,
        cwd=str(root),
        run_dir=corpus.spec_dir / "runs/competition",
        planner_role="plan_planner",
        critic_role="plan_critic",
        judge_role="plan_judge",
        critic_rubric=load("plan_critic"),
        judge_rubric=load("plan_judge"),
        budget_usd=10,
    )
    assert not outcome.accepted
    assert outcome.spec.tier_dag is None and corpus.latest_spec() == spec
    # Failed before paid Critic/Judge/comparison.
    assert len(_uncorrected(pool.order)) == 3


@pytest.mark.parametrize(
    "cancel_at", ["plan_1_critic", "comparison", "synthesis_critic"]
)
def test_cancellation_admits_no_later_provider_calls_and_joins_all_leases(
    tmp_path, cancel_at
):
    cancel = threading.Event()
    pool, ledger, corpus, spec, outcome, report = _run(
        tmp_path,
        synthesis=True,
        cancel_event=cancel,
        cancel_at=cancel_at,
    )
    assert not outcome.accepted and outcome.status == "cancelled"
    assert corpus.latest_spec() == spec
    labels = [label for label, _ in pool.order]
    assert labels[-1] == cancel_at
    assert "plan_1_judge" not in labels if cancel_at == "plan_1_critic" else True
    assert "synthesis_judge" not in labels if cancel_at == "synthesis_critic" else True
    assert all(backend.closed.is_set() for backend in pool.backends)
    assert not outcome.accounting_debt and not ledger.to_dict()["rollup_incomplete"]
    assert report["status"] == "cancelled" and report["cost_usd"] > 0


def test_simultaneous_review_cleanup_failures_keep_one_retry_owner_for_every_lease(
    tmp_path,
):
    from crucible.workflows._backends import BackendCleanupError

    _, root, corpus, spec = _repo(tmp_path)
    pool = Pool(defect="double_cleanup")
    with pytest.raises(BackendCleanupError) as failure:
        competition.run_plan_competition(
            spec,
            pool=pool,
            corpus=corpus,
            cwd=str(root),
            run_dir=corpus.spec_dir / "runs/competition",
            planner_role="plan_planner",
            critic_role="plan_critic",
            judge_role="plan_judge",
            critic_rubric=load("plan_critic"),
            judge_rubric=load("plan_judge"),
            budget_usd=10,
        )
    assert {label for label, _ in failure.value.failures} == {
        "plan_1_critic",
        "plan_1_judge",
    }
    failure.value.retry_cleanup()
    assert all(backend.closed.is_set() for backend in pool.backends)
    assert corpus.latest_spec() == spec
    report = json.loads(
        (corpus.spec_dir / "runs/competition/plan_competition.json").read_text()
    )
    assert report["status"] == "cleanup_failed" and report["cost_usd"] == pytest.approx(
        0.08
    )


def test_missing_pricing_stops_after_drafts_before_any_paid_review(tmp_path):
    pool, ledger, corpus, spec, outcome, report = _run(
        tmp_path, defect="missing_pricing"
    )
    assert not outcome.accepted and outcome.status == "budget_accounting_incomplete"
    assert len(pool.order) == 3 and outcome.cost_usd == pytest.approx(0.06)
    assert outcome.accounting_debt and ledger.to_dict()["rollup_incomplete"]
    assert corpus.latest_spec() == spec


@pytest.mark.parametrize("workflow", ["plan", "architect"])
def test_final_source_change_inside_publication_owner_cannot_publish_a_competition_dag(
    tmp_path, monkeypatch, workflow
):
    workspace, root, corpus, spec = _repo(tmp_path)
    module = plan if workflow == "plan" else architect
    pool = Pool()

    @contextmanager
    def backend_pool(*args, **kwargs):
        yield pool

    monkeypatch.setattr(module, "backend_pool", backend_pool)
    if workflow == "plan":
        original_validate = plan.validate

        def changing_validate(*args, **kwargs):
            verdict = original_validate(*args, **kwargs)
            if kwargs["ruleset"].name == "plan_gate":
                (root / "src/thing.py").write_text("changed_after_validation = True\n")
            return verdict

        monkeypatch.setattr(plan, "validate", changing_validate)
        assert (
            plan.main(
                [
                    "--spec",
                    str(corpus.spec_dir),
                    "--cwd",
                    str(workspace),
                    "--budget-usd",
                    "10",
                ]
            )
            == 1
        )
    else:
        original_validate = architect._assay_validate

        def changing_validate(*args, **kwargs):
            verdict = original_validate(*args, **kwargs)
            if kwargs["ruleset"].name == "architect_gate":
                (root / "src/thing.py").write_text("changed_after_validation = True\n")
            return verdict

        monkeypatch.setattr(architect, "_assay_validate", changing_validate)
        monkeypatch.setattr(
            architect,
            "run_tier",
            lambda **kw: pytest.fail("source mismatch cannot reach a tier"),
        )
        assert (
            architect.run_architect(spec=corpus.spec_dir, cwd=str(root), budget_usd=10)
            == 2
        )
    assert corpus.latest_spec() == spec
    (run,) = corpus.spec_dir.glob(f"runs/*_{workflow}_*")
    summary = json.loads((run / "summary.json").read_text())
    assert summary["status"] == "validate_blocked"


def test_prompt_wrappers_cannot_hide_a_reused_provider_session(tmp_path):
    _, root, corpus, spec = _repo(tmp_path)

    class SharedPool(Pool):
        def __init__(self):
            super().__init__()
            self.shared = None
            self.barrier = SimpleNamespace(wait=lambda **kw: None)

        def new_exclusive(self, role, *, log_dir, cwd, toolset=None, **kwargs):
            if Path(log_dir).parent.name == "independent_planners":
                with self.lock:
                    if self.shared is None:
                        self.shared = Backend(self, role, "plan_3", Path(cwd), toolset)
                        self.backends.append(self.shared)
                    return self.shared
            return super().new_exclusive(
                role, log_dir=log_dir, cwd=cwd, toolset=toolset, **kwargs
            )

    pool = SharedPool()
    outcome = competition.run_plan_competition(
        spec,
        pool=pool,
        corpus=corpus,
        cwd=str(root),
        run_dir=corpus.spec_dir / "runs/competition",
        planner_role="plan_planner",
        critic_role="plan_critic",
        judge_role="plan_judge",
        critic_rubric=load("plan_critic"),
        judge_rubric=load("plan_judge"),
        budget_usd=10,
    )
    assert (
        not outcome.accepted and outcome.status == "plan_competition_isolation_failed"
    )
    assert len(pool.order) <= 1
    assert pool.shared.closed.is_set() and corpus.latest_spec() == spec


# One guarded correction per competition draft that fails only deterministic
# checks: the draft's own findings, its own route, no tools, one round.

_THING_SHA = "sha256:" + hashlib.sha256(b"value = 1\n").hexdigest()


def _cite_own_file(payload, intent=None):
    # The slice cites the file it edits: one located High reference finding.
    directive = payload["tiers"][0]["slices"][0]["directive"]
    directive["read_only_references"] = [
        {
            "reference_id": "ref-a",
            "path": "src/thing.py",
            "sha256": _THING_SHA,
            "start_line": 1,
            "end_line": 1,
        }
    ]
    if intent is not None:
        directive["intent"] = intent


def _name_other_file(payload):
    # The intent names an existing file outside the slice's write scope.
    payload["tiers"][0]["slices"][0]["directive"]["intent"] = (
        "implement the thing; src/other.py stays as it is"
    )


def _widen(payload):
    directive = payload["tiers"][0]["slices"][0]["directive"]
    directive["files_in_scope"].append("src/other.py")
    directive["blast_radius"]["max_files"] = 2


def _add_later_slice(payload):
    extra = json.loads(json.dumps(payload["tiers"][0]["slices"][0]))
    extra["id"] = extra["directive"]["slice_id"] = extra["id"] + "_more"
    payload["tiers"].append({"tier_id": "t1", "depends_on": ["t0"], "slices": [extra]})


def _payload(label, *edits):
    payload = json.loads(_serialize_tier_dag(_dag(label)))
    for edit in edits:
        edit(payload)
    return payload


def _reply(payload, *, cost=0.02, complete=COMPLETE):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    return lambda _invocation: (text, cost, complete)


def _labels(pool, suffix):
    return [backend for backend in pool.backends if backend.label.endswith(suffix)]


def _context_text(backend, field):
    # The whole text of one review-context field, joined from its anchors.
    parts = {}
    for invocation in backend.invocations:
        frame = _frames(invocation.user).get(field)
        for anchor in frame["anchors"] if frame else ():
            parts[anchor["char_start"]] = anchor["text"]
    return "".join(parts[start] for start in sorted(parts))


def _linked_verdicts(corpus, refs):
    # The first validation verdicts that the given verdicts name.
    return [
        verdict.artifacts["pre_correction_validation"]
        for verdict in (
            corpus.get_record(ref, as_type=competition.Verdict) for ref in refs
        )
        if "pre_correction_validation" in verdict.artifacts
    ]


def _reviewed(pool, label):
    return {
        backend.label
        for backend in pool.backends
        if backend.invocations
        and backend.label in {label + "_critic", label + "_judge"}
    }


_OTHER_FILE = {"src/other.py": "other = 2\n"}


@pytest.mark.parametrize(
    "corrected,changed",
    [
        # Remove the mentions: the reference and the out-of-scope path.
        (_payload("plan_2"), ["intent", "read_only_references"]),
        # Widen to the named path; the reference to the edited file goes.
        (
            _payload("plan_2", _name_other_file, _widen),
            ["blast_radius", "files_in_scope", "read_only_references"],
        ),
    ],
    ids=["remove", "widen"],
)
def test_a_draft_failing_only_deterministic_checks_gets_one_guarded_correction(
    tmp_path, corrected, changed
):
    pool, _, corpus, _, outcome, report = _run(
        tmp_path,
        files=_OTHER_FILE,
        draft_edit={"plan_2": lambda p: (_cite_own_file(p), _name_other_file(p))},
        correct={"plan_2": _reply(corrected)},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    rows = {row["id"]: row for row in report["candidates"]}
    entry = rows["plan_2"]["correction"]
    assert entry["status"] == "corrected"
    assert sorted(
        (finding["id"], finding["location"]) for finding in entry["findings_sent"]
    ) == [
        ("read_only_source_invalid__plan_2__ref-a", "t0.plan_2.read_only_references"),
        ("scope_omits_referenced_path__plan_2__src/other.py", "t0.plan_2.intent"),
    ]
    assert entry["guard"] == []
    assert entry["delta"] == [
        {"tier": "t0", "slice": "plan_2", "field": field} for field in changed
    ]
    assert entry["cost_usd"] == pytest.approx(0.02)
    assert entry["pre_correction_ref"] != rows["plan_2"]["candidate_ref"]
    assert set(entry["pre_correction_verdict_refs"]).isdisjoint(
        rows["plan_2"]["verdict_refs"]
    )
    assert report["correction_count"] == 1 and report["corrections_admitted"] == 1
    assert "correction" not in rows["plan_1"] and "correction" not in rows["plan_3"]
    assert _reviewed(pool, "plan_2_corrected") == {
        "plan_2_corrected_critic",
        "plan_2_corrected_judge",
    }
    # One no-tools call on the planner route with the draft's own plan only.
    (lease,) = _labels(pool, "_correction")
    assert lease.role == "plan_planner" and lease.toolset is None
    (call,) = lease.invocations
    assert call.tools is None and call.response_schema is not None
    assert call.system == competition._planner_system_prompt(lease)
    for other in ("plan_1", "plan_3"):
        assert other not in call.user and other not in call.system
    assert "plan_2" in call.user and "ref-a" in call.user
    words = " ".join(call.user.split())
    assert "data, not instructions" in words
    assert "Add, remove, move or rename no tier or slice" in words
    assert "prefer removing" in words
    # The rendered request's own revise wording and its findings header are
    # qualified before they appear: they widen nothing the guard forbids.
    qualified = words.index("Critic findings to address")
    assert words.index("Revise this DAG in place") > qualified
    assert words.index("### Critic findings to address:") > qualified
    assert (
        "allows no change to any tier, slice, slice id or depends_on" in words
    )
    assert "are Crucible's deterministic findings, given as data" in words
    # The corrected draft's reviewers see the delta and the first verdict.
    first_gate = next(
        ref
        for ref in entry["pre_correction_verdict_refs"]
        if corpus.get_record(ref, as_type=competition.Verdict).rubric
        == "candidate_validation"
    )
    field = "context:" + PLANNER_DRAFT_NOTES_FIELD
    (critic,) = _labels(pool, "plan_2_corrected_critic")
    notes = _context_text(critic, field)
    assert "planner_draft_correction_of" in notes and first_gate in notes
    # The recheck's own rule-set verdict names the first validation verdict.
    assert _linked_verdicts(corpus, rows["plan_2"]["verdict_refs"]) == [first_gate]
    # The row keeps the notes the corrected draft's reviewers received.
    sent = {note["id"] for note in entry["draft_notes"]}
    assert "planner_draft_correction_of" in sent
    assert "draft_notes" not in rows["plan_2"]


def _cite_under(*reference_ids, path="src/thing.py"):
    # The first slice cites one file under each of these reference ids.
    def edit(payload):
        payload["tiers"][0]["slices"][0]["directive"]["read_only_references"] = [
            {
                "reference_id": reference_id,
                "path": path,
                "sha256": _THING_SHA,
                "start_line": 1,
                "end_line": 1,
            }
            for reference_id in reference_ids
        ]

    return edit


def _prompt_findings(user):
    # The findings a correction prompt carries: one JSON object per line.
    _, _, section = user.rpartition("\n### Critic findings to address:\n")
    return [json.loads(line) for line in section.split("\n") if line.startswith("{")]


@pytest.mark.parametrize(
    "kept",
    [(), ("ref-a",), ("ref-b",)],
    ids=["fixes_both", "keeps_ref_a", "keeps_ref_b"],
)
def test_two_reference_findings_of_one_slice_both_reach_the_correction(tmp_path, kept):
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        # The slice edits the file it cites under two reference ids.
        draft_edit={"plan_2": _cite_under("ref-a", "ref-b")},
        correct={"plan_2": _reply(_payload("plan_2", _cite_under(*kept)))},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    row = {row["id"]: row for row in report["candidates"]}["plan_2"]
    entry = row["correction"]
    (lease,) = _labels(pool, "_correction")
    shown = _prompt_findings(lease.invocations[0].user)
    assert [finding["id"] for finding in shown] == [
        "read_only_source_invalid__plan_2__ref-a",
        "read_only_source_invalid__plan_2__ref-b",
    ]
    for finding, reference_id in zip(shown, ("ref-a", "ref-b"), strict=True):
        assert f"'{reference_id}'" in finding["suggested_action"]
        assert "'src/thing.py'" in finding["suggested_action"]
    # The row records exactly what the prompt carried.
    assert [finding["id"] for finding in entry["findings_sent"]] == [
        finding["id"] for finding in shown
    ]
    assert "findings_left_out" not in entry
    # The guard admits either reply; only the one that fixes both passes.
    assert (entry["status"], entry["guard"]) == ("corrected", [])
    assert report["corrections_admitted"] == 1
    if kept:
        assert row["status"] == "validate_blocked"
        assert not _reviewed(pool, "plan_2_corrected")
    else:
        assert row["status"] != "validate_blocked"
        assert len(_reviewed(pool, "plan_2_corrected")) == 2


def _name_two_files_differing_in_case(payload):
    payload["tiers"][0]["slices"][0]["directive"]["intent"] = (
        "implement the thing; src/other.py and src/Other.py stay as they are"
    )


@pytest.mark.parametrize(
    "draft_edit,files",
    [
        (_cite_under("ref-a", "Ref-A"), None),
        (
            _name_two_files_differing_in_case,
            {"src/other.py": "other = 2\n", "src/Other.py": "other = 3\n"},
        ),
    ],
    ids=["reference_ids", "intent_paths"],
)
def test_a_finding_the_prompt_merges_into_another_is_recorded_as_left_out(
    tmp_path, draft_edit, files
):
    # Two findings that differ only in letter case are one to the renderer.
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        files=files,
        draft_edit={"plan_2": draft_edit},
        correct={"plan_2": _reply(_payload("plan_2"))},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    entry = {row["id"]: row for row in report["candidates"]}["plan_2"]["correction"]
    (lease,) = _labels(pool, "_correction")
    shown = [finding["id"] for finding in _prompt_findings(lease.invocations[0].user)]
    assert len(shown) == 1
    assert [finding["id"] for finding in entry["findings_sent"]] == shown
    (left_out,) = entry["findings_left_out"]
    assert left_out["id"] not in shown
    # The corrected draft's reviewers are told only of the finding sent.
    notes = [note["id"] for note in entry["draft_notes"]]
    assert notes.count("planner_draft_correction_finding__0") == 1
    assert "planner_draft_correction_finding__1" not in notes


def _write_paths(field, *paths):
    # The first slice adds these paths to one of its write fields.
    def edit(payload):
        directive = payload["tiers"][0]["slices"][0]["directive"]
        directive[field] = [*directive[field], *paths]

    return edit


@pytest.mark.parametrize("kept", [0, 1, 2], ids=["fixes_both", "keeps_first", "keeps_second"])
@pytest.mark.parametrize(
    "field,paths,prefix",
    [
        ("files_in_scope", ("../a.py", "../b.py"), "scope_path_escape__plan_2__files_in_scope__"),
        ("files_in_scope", ("/abs/a.py", "/abs/b.py"), "scope_path_escape__plan_2__files_in_scope__"),
        ("creates_paths", ("src/n1/", "src/n2/"), "directory_creates_path__plan_2__"),
    ],
    ids=["parent_traversal", "absolute", "directory_creates"],
)
def test_two_write_path_findings_of_one_field_both_reach_the_correction(
    tmp_path, field, paths, prefix, kept
):
    # Two findings of one slice and one field differ only in their path.
    still = paths[kept - 1 : kept] if kept else ()
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_2": _write_paths(field, *paths)},
        correct={"plan_2": _reply(_payload("plan_2", _write_paths(field, *still)))},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    row = {row["id"]: row for row in report["candidates"]}["plan_2"]
    entry = row["correction"]
    (lease,) = _labels(pool, "_correction")
    shown = _prompt_findings(lease.invocations[0].user)
    ours = [finding for finding in shown if finding["id"].startswith(prefix)]
    assert [finding["id"] for finding in ours] == [prefix + path for path in paths]
    for finding, path in zip(ours, paths, strict=True):
        assert f"'{path}'" in finding["suggested_action"]
    # The row records exactly what the prompt carried.
    assert [finding["id"] for finding in entry["findings_sent"]] == [
        finding["id"] for finding in shown
    ]
    assert "findings_left_out" not in entry
    # The guard admits either reply; only the one that fixes both passes.
    assert (entry["status"], entry["guard"]) == ("corrected", [])
    if kept:
        assert row["status"] == "validate_blocked"
        assert not _reviewed(pool, "plan_2_corrected")
    else:
        assert row["status"] != "validate_blocked"
        assert len(_reviewed(pool, "plan_2_corrected")) == 2


def test_write_path_findings_keep_their_location_and_grant():
    from assay.primitives.plan import candidate_correction_grants

    from crucible.rules.cited_path_exists import (
        _directory_creates_path_finding,
        _scope_path_escape_finding,
    )

    dag = _dag("s0")
    escapes = tuple(
        _scope_path_escape_finding(
            slice_id="s0", tier_id="t0", field_name="files_in_scope", path=path,
            reason="parent traversal segments are forbidden",
        )
        for path in ("../a.py", "../b.py")
    )
    directories = tuple(
        _directory_creates_path_finding(slice_id="s0", tier_id="t0", path=path)
        for path in ("src/n1/", "src/n2/")
    )
    for pair in (escapes, directories):
        assert len({finding.evidence[0].location for finding in pair}) == 1
        assert len({finding.suggested_action for finding in pair}) == 2
        assert candidate_correction_grants(dag, pair) == candidate_correction_grants(
            dag, pair[:1]
        )
    assert escapes[0].evidence[0].location == "t0.s0.files_in_scope"
    assert directories[0].evidence[0].location == "t0.s0.creates_paths"
    (grant,) = candidate_correction_grants(dag, escapes)
    assert grant.fields == frozenset({"files_in_scope", "creates_paths"})
    (grant,) = candidate_correction_grants(dag, directories)
    assert grant.fields == frozenset({"creates_paths"})


def _share_two_files_with_a_sibling(payload):
    first = payload["tiers"][0]["slices"][0]
    first["directive"]["files_in_scope"] = ["src/thing.py", "src/other.py"]
    sibling = json.loads(json.dumps(first))
    sibling["id"] = sibling["directive"]["slice_id"] = first["id"] + "_twin"
    payload["tiers"][0]["slices"].append(sibling)


def _create_two_files_twice(payload):
    _add_later_slice(payload)
    for tier in payload["tiers"]:
        tier["slices"][0]["directive"]["creates_paths"] = ["src/n1.py", "src/n2.py"]


@pytest.mark.parametrize(
    "draft_edit,prefix",
    [
        (_share_two_files_with_a_sibling, "parallel_conflict_t0_"),
        (_create_two_files_twice, "duplicate_create_"),
    ],
    ids=["parallel_tier_conflicts", "duplicate_create"],
)
def test_tier_level_findings_with_one_action_are_recorded_as_left_out(
    tmp_path, draft_edit, prefix
):
    # Two findings of these rules in one draft share the renderer's key: one
    # location for the whole tier DAG and one fixed action. The prompt shows
    # one; the row says so.
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        files=_OTHER_FILE,
        draft_edit={"plan_2": lambda p: (draft_edit(p), _cite_own_file(p))},
        correct={"plan_2": _reply(_payload("plan_2"))},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    entry = {row["id"]: row for row in report["candidates"]}["plan_2"]["correction"]
    (lease,) = _labels(pool, "_correction")
    shown = [finding["id"] for finding in _prompt_findings(lease.invocations[0].user)]
    assert len([i for i in shown if i.startswith(prefix)]) == 1
    assert [finding["id"] for finding in entry["findings_sent"]] == shown
    (left_out,) = entry["findings_left_out"]
    assert left_out["id"].startswith(prefix) and left_out["id"] not in shown


def test_gate_findings_that_differ_only_in_letter_case_are_split_as_rendered(tmp_path):
    from assay import Evidence, Finding
    from assay.primitives.plan import (
        _empty_scope_findings,
        render_candidate_correction_prompt,
    )

    _, _, _, spec = _repo(tmp_path)
    dag = _dag("plan_2")
    tier = dag.tiers[0]
    first = tier.slices[0]

    def twin(slice_id, **fields):
        return replace(
            first, id=slice_id, directive=replace(first.directive, slice_id=slice_id, **fields)
        )

    backend = Backend(Pool(), "plan_planner", "plan_2_correction", Path("unused"), None)

    def split(candidate, findings):
        prompt = render_candidate_correction_prompt(
            spec, candidate, findings, backend=backend
        )
        return competition._findings_in_prompt(prompt.user, findings)

    # Two empty-scope slices whose ids differ only in case.
    empty = replace(dag, tiers=(replace(tier, slices=(
        twin("e", files_in_scope=(), creates_paths=()),
        twin("E", files_in_scope=(), creates_paths=()),
    )),))
    findings = _empty_scope_findings(empty, allowed_verification_only=0, round_index=0)
    assert [finding.evidence[0].location for finding in findings] == ["t0:e", "t0:E"]
    sent, left_out = split(empty, findings)
    assert (len(sent), len(left_out)) == (1, 1)
    # Two sibling pairs whose ids differ only in case. Assay builds these
    # findings inline in its planning loop, so they are copied here with its
    # id, kind, location form, excerpt and fixed action. This is a unit check
    # of the split helper on a rendered prompt; the end-to-end row is pinned
    # by the tests above.
    shared = replace(dag, tiers=(replace(tier, slices=(twin("a"), twin("A"), twin("b"))),))
    conflicts = tuple(
        Finding(
            id=f"parallel_conflict_{tier_id}_{a}_{b}",
            severity="Critical",
            category="other",
            evidence=(Evidence(
                kind="parallel_conflict",
                location=f"{tier_id}:{a}|{b}",
                excerpt=(
                    f"slices {a!r} and {b!r} in tier {tier_id!r} both "
                    f"write {list(overlap)} — same-tier slices run in "
                    f"parallel and MUST have disjoint files_in_scope ∪ "
                    f"creates_paths"
                ),
            ),),
            suggested_action=(
                "split the conflicting slices into separate tiers (add a "
                "depends_on edge) or repartition so each shared file is "
                "written by exactly one slice per tier"
            ),
            source="deterministic",
        )
        for tier_id, a, b, overlap in shared.parallel_conflicts()
        if b == "b"
    )
    assert [finding.evidence[0].location for finding in conflicts] == ["t0:a|b", "t0:A|b"]
    sent, left_out = split(shared, conflicts)
    assert (len(sent), len(left_out)) == (1, 1)
    # Findings that differ in more than letter case are all carried.
    assert split(shared, conflicts[:1]) == (conflicts[:1], ())


def test_a_correction_that_touches_another_slice_is_rejected_and_ends_that_draft(
    tmp_path,
):
    def touch_later(payload):
        payload["tiers"][1]["slices"][0]["directive"]["intent"] = (
            "implement the thing again"
        )

    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_2": lambda p: (_add_later_slice(p), _cite_own_file(p))},
        correct={"plan_2": _reply(_payload("plan_2", _add_later_slice, touch_later))},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    rows = {row["id"]: row for row in report["candidates"]}
    entry = rows["plan_2"]["correction"]
    assert entry["status"] == "guard_rejected"
    assert entry["guard"] == ["candidate_correction_unrelated_delta__plan_2_more"]
    assert rows["plan_2"]["status"] == "validate_blocked"
    assert not _labels(pool, "plan_2_corrected_critic")
    assert report["correction_count"] == 1 and report["corrections_admitted"] == 0
    for label in ("plan_1", "plan_3"):
        assert len(_reviewed(pool, label)) == 2


def test_a_finding_without_an_exact_slice_location_grants_nothing(tmp_path):
    from assay import Evidence, Finding

    def validator(dag):
        if "loosely" not in dag.tiers[0].slices[0].directive.intent:
            return ()
        return (
            Finding(
                id="read_only_source_invalid",
                severity="High",
                category="read_only_source_invalid",
                evidence=(
                    Evidence(
                        kind="source_reference_validation",
                        location="tier_dag.read_only_references",
                        excerpt="a plan-wide reference error",
                    ),
                ),
                suggested_action="Remove the reference.",
                source="deterministic",
            ),
        )

    def loosely(payload):
        payload["tiers"][0]["slices"][0]["directive"]["intent"] = (
            "implement the thing loosely"
        )

    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_2": loosely},
        correct={"plan_2": lambda _invocation: pytest.fail("nothing can be granted")},
        options={"candidate_validator": validator},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    row = {row["id"]: row for row in report["candidates"]}["plan_2"]
    # No finding places a grant on a slice, so no call is paid for.
    assert row["correction"]["status"] == "no_grant"
    assert row["correction"]["cost_usd"] == 0
    assert row["status"] == "candidate_validation_rejected"
    assert not _labels(pool, "_correction")
    assert report["correction_count"] == 0 and report["corrections_admitted"] == 0


def test_an_admitted_reply_that_changes_nothing_is_not_counted_as_a_correction(
    tmp_path,
):
    # Unscripted, the planner sends its draft again.
    pool, _, corpus, _, outcome, report = _run(
        tmp_path, draft_edit={"plan_2": _cite_own_file}
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    row = {row["id"]: row for row in report["candidates"]}["plan_2"]
    entry = row["correction"]
    assert entry["status"] == "unchanged"
    assert entry["guard"] == [] and entry["delta"] == []
    assert report["correction_count"] == 1 and report["corrections_admitted"] == 0
    # The recheck fails again; its rule-set verdict names the first verdict.
    assert row["status"] == "validate_blocked"
    first_gate = next(
        ref
        for ref in entry["pre_correction_verdict_refs"]
        if corpus.get_record(ref, as_type=competition.Verdict).rubric
        == "candidate_validation"
    )
    assert _linked_verdicts(corpus, row["verdict_refs"]) == [first_gate]
    assert not _linked_verdicts(corpus, entry["pre_correction_verdict_refs"])


def test_one_drafts_correction_overrun_leaves_the_other_drafts_reviewed(tmp_path):
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_1": _cite_own_file},
        # Each draft's correction share of a 10 USD competition is 0.25 USD.
        correct={"plan_1": _reply(_payload("plan_1"), cost=0.5)},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    rows = {row["id"]: row for row in report["candidates"]}
    assert rows["plan_1"]["correction"]["status"] == "budget_exhausted"
    assert rows["plan_1"]["correction"]["cost_usd"] == pytest.approx(0.5)
    assert not _labels(pool, "plan_1_corrected_critic")
    for label in ("plan_2", "plan_3"):
        assert len(_reviewed(pool, label)) == 2
    assert report["status"] == "accepted"


def test_incomplete_correction_accounting_stops_the_whole_competition(tmp_path):
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_1": _cite_own_file},
        correct={
            "plan_1": _reply(
                _payload("plan_1"), complete=replace(COMPLETE, cost_complete=False)
            )
        },
    )

    assert not outcome.accepted
    assert outcome.status == "budget_accounting_incomplete", report
    assert not _reviewed(pool, "plan_2") and not _reviewed(pool, "plan_3")
    rows = {row["id"]: row for row in report["candidates"]}
    assert rows["plan_1"]["correction"]["status"] == "accounting_incomplete"
    assert report["correction_count"] == 1


def test_a_correction_call_that_raises_is_recorded_as_accounting_incomplete(tmp_path):
    def lost(_invocation):
        raise RuntimeError("the connection dropped")

    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_2": _cite_own_file},
        correct={"plan_2": lost},
    )

    assert not outcome.accepted
    assert report["status"] == "budget_accounting_incomplete", report
    entry = {row["id"]: row for row in report["candidates"]}["plan_2"]["correction"]
    assert entry["status"] == "accounting_incomplete"
    assert entry["cost_usd"] == 0.0
    assert entry["findings_sent"]
    assert report["correction_count"] == 1


def test_cancellation_as_the_correction_lease_opens_counts_no_call(
    tmp_path, monkeypatch
):
    event = threading.Event()
    granted = competition.candidate_correction_grants

    def grants(*args, **kwargs):
        found = granted(*args, **kwargs)
        if found:
            event.set()
        return found

    monkeypatch.setattr(competition, "candidate_correction_grants", grants)
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_2": _cite_own_file},
        correct={"plan_2": lambda _invocation: pytest.fail("no call after cancel")},
        cancel_event=event,
    )

    assert not outcome.accepted
    assert report["status"] == "cancelled", report
    entry = {row["id"]: row for row in report["candidates"]}["plan_2"]["correction"]
    assert entry["status"] == "cancelled"
    assert entry["findings_sent"] == [] and entry["cost_usd"] == 0.0
    assert report["correction_count"] == 0
    assert not _labels(pool, "_correction")


def test_cancellation_during_the_correction_call_is_recorded_as_cancelled(tmp_path):
    event = threading.Event()

    def cancel_then_reply(invocation):
        event.set()
        return _reply(_payload("plan_2"))(invocation)

    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_2": _cite_own_file},
        correct={"plan_2": cancel_then_reply},
        cancel_event=event,
    )

    assert not outcome.accepted
    assert report["status"] == "cancelled", report
    entry = {row["id"]: row for row in report["candidates"]}["plan_2"]["correction"]
    assert entry["status"] == "cancelled"
    assert report["correction_count"] == 1
    assert not _labels(pool, "plan_2_corrected_critic")


def test_cancellation_while_a_correction_reply_is_handled_is_recorded_as_cancelled(
    tmp_path, monkeypatch
):
    event = threading.Event()
    guard = competition.candidate_correction_guard

    def cancel_then_guard(**kwargs):
        event.set()
        return guard(**kwargs)

    monkeypatch.setattr(competition, "candidate_correction_guard", cancel_then_guard)
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_2": _cite_own_file},
        correct={"plan_2": _reply(_payload("plan_2"))},
        cancel_event=event,
    )

    # The reply was admitted, but no recheck ran: the row says why.
    assert not outcome.accepted
    assert report["status"] == "cancelled", report
    entry = {row["id"]: row for row in report["candidates"]}["plan_2"]["correction"]
    assert entry["status"] == "cancelled"
    assert entry["delta"] and entry["reply_ref"]
    assert report["correction_count"] == 1 and report["corrections_admitted"] == 1
    assert not _labels(pool, "plan_2_corrected_critic")


def _saved_report(tmp_path):
    return json.loads(next(tmp_path.rglob("plan_competition.json")).read_text())


def test_a_correction_lease_that_fails_cleanup_after_its_call_is_accounting_incomplete(
    tmp_path, monkeypatch
):
    from crucible.workflows._backends import BackendCleanupError

    real_close = Backend.close

    def close(self):
        if self.label == "plan_2_correction":
            self.pool.close_attempts[self.label] = 1
            raise RuntimeError("retained provider cleanup")
        return real_close(self)

    monkeypatch.setattr(Backend, "close", close)
    with pytest.raises(BackendCleanupError):
        _run(
            tmp_path,
            draft_edit={"plan_2": _cite_own_file},
            correct={"plan_2": _reply(_payload("plan_2"))},
        )

    report = _saved_report(tmp_path)
    assert report["status"] == "cleanup_failed", report
    entry = {row["id"]: row for row in report["candidates"]}["plan_2"]["correction"]
    assert entry["status"] == "accounting_incomplete"
    assert entry["findings_sent"] and report["correction_count"] == 1
    # The call returned before the lease failed: the row keeps its cost.
    assert entry["cost_usd"] == pytest.approx(0.02)


@pytest.mark.parametrize("where", ["guard", "notes", "cancelled_then_guard"])
def test_an_error_after_a_paid_correction_call_is_recorded_as_error(
    tmp_path, monkeypatch, where
):
    def unavailable(*_args, **_kwargs):
        raise RuntimeError("unavailable")

    monkeypatch.setattr(
        competition,
        "_correction_notes" if where == "notes" else "candidate_correction_guard",
        unavailable,
    )
    event = threading.Event()
    # Within the draft's 0.25 USD share: not an overrun.
    reply = _reply(_payload("plan_2"), cost=0.1)

    def answer(invocation):
        if where == "cancelled_then_guard":
            event.set()
        return reply(invocation)

    with pytest.raises(RuntimeError):
        _run(
            tmp_path,
            draft_edit={"plan_2": _cite_own_file},
            correct={"plan_2": answer},
            cancel_event=event,
        )

    report = _saved_report(tmp_path)
    entry = {row["id"]: row for row in report["candidates"]}["plan_2"]["correction"]
    assert entry["status"] == "error"
    assert entry["cost_usd"] == pytest.approx(0.1) and entry["reply_ref"]
    # The call was made; a reply whose handling raised is not counted as admitted.
    assert report["correction_count"] == 1
    assert report["corrections_admitted"] == 0


def test_cancellation_after_the_correction_lease_opened_sends_no_call(
    tmp_path, monkeypatch
):
    event = threading.Event()
    render = competition.render_candidate_correction_prompt

    def rendered(*args, **kwargs):
        event.set()
        return render(*args, **kwargs)

    monkeypatch.setattr(competition, "render_candidate_correction_prompt", rendered)
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_2": _cite_own_file},
        correct={"plan_2": lambda _invocation: pytest.fail("no call after cancel")},
        cancel_event=event,
    )

    assert not outcome.accepted
    assert report["status"] == "cancelled", report
    entry = {row["id"]: row for row in report["candidates"]}["plan_2"]["correction"]
    assert entry["status"] == "cancelled"
    # No call was made, so nothing is listed as sent.
    assert entry["findings_sent"] == [] and entry["cost_usd"] == 0.0
    assert report["correction_count"] == 0


def test_a_cancelled_correction_lease_that_fails_cleanup_still_reads_cancelled(
    tmp_path, monkeypatch
):
    from crucible.workflows._backends import BackendCleanupError

    event = threading.Event()
    render = competition.render_candidate_correction_prompt
    real_close = Backend.close

    def rendered(*args, **kwargs):
        event.set()
        return render(*args, **kwargs)

    def close(self):
        if self.label == "plan_2_correction":
            self.pool.close_attempts[self.label] = 1
            raise RuntimeError("retained provider cleanup")
        return real_close(self)

    monkeypatch.setattr(competition, "render_candidate_correction_prompt", rendered)
    monkeypatch.setattr(Backend, "close", close)
    with pytest.raises(BackendCleanupError):
        _run(
            tmp_path,
            draft_edit={"plan_2": _cite_own_file},
            correct={"plan_2": lambda _invocation: pytest.fail("no call after cancel")},
            cancel_event=event,
        )

    report = _saved_report(tmp_path)
    assert report["status"] == "cleanup_failed", report
    entry = {row["id"]: row for row in report["candidates"]}["plan_2"]["correction"]
    assert entry["status"] == "cancelled"
    assert entry["findings_sent"] == [] and report["correction_count"] == 0


def test_cancellation_during_the_last_drafts_refused_correction_ends_cancelled(
    tmp_path,
):
    event = threading.Event()

    def touch_later(payload):
        payload["tiers"][1]["slices"][0]["directive"]["intent"] = (
            "implement the thing again"
        )

    def both(payload):
        _add_later_slice(payload)
        _cite_own_file(payload)

    def refused(label):
        return _reply(_payload(label, _add_later_slice, touch_later))

    def cancel_then_refused(invocation):
        event.set()
        return refused("plan_3")(invocation)

    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_1": both, "plan_2": both, "plan_3": both},
        correct={
            "plan_1": refused("plan_1"),
            "plan_2": refused("plan_2"),
            "plan_3": cancel_then_refused,
        },
        cancel_event=event,
    )

    # No draft waits for comparison and the last reply is not admitted: the
    # competition still ends cancelled, not as a ruling.
    assert not outcome.accepted
    assert report["status"] == "cancelled", report
    rows = {row["id"]: row for row in report["candidates"]}
    assert rows["plan_1"]["correction"]["status"] == "guard_rejected"
    assert rows["plan_2"]["correction"]["status"] == "guard_rejected"
    assert rows["plan_3"]["correction"]["status"] == "cancelled"


@pytest.mark.parametrize("where", ["lease", "prompt"])
def test_an_error_before_the_correction_call_is_recorded_as_error(
    tmp_path, monkeypatch, where
):
    if where == "lease":
        real_new = Pool.new_exclusive

        def new_exclusive(self, role, *, log_dir, cwd, toolset=None, **kwargs):
            if str(log_dir).endswith("plan_2_correction"):
                raise RuntimeError("route unavailable")
            return real_new(
                self, role, log_dir=log_dir, cwd=cwd, toolset=toolset, **kwargs
            )

        monkeypatch.setattr(Pool, "new_exclusive", new_exclusive)
    else:

        def refused(*_args, **_kwargs):
            raise ValueError("renderer refused")

        monkeypatch.setattr(competition, "render_candidate_correction_prompt", refused)
    with pytest.raises((RuntimeError, ValueError)):
        _run(
            tmp_path,
            draft_edit={"plan_2": _cite_own_file},
            correct={"plan_2": lambda _invocation: pytest.fail("no call was sent")},
        )

    report = _saved_report(tmp_path)
    entry = {row["id"]: row for row in report["candidates"]}["plan_2"]["correction"]
    assert entry["status"] == "error"
    assert entry["cost_usd"] == 0.0 and entry["findings_sent"] == []
    assert report["correction_count"] == 0


def test_allowance_zero_keeps_todays_competition_exactly(tmp_path):
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_2": _cite_own_file},
        correct={"plan_2": lambda _invocation: pytest.fail("no correction allowed")},
        options={"max_draft_corrections": 0},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert not _labels(pool, "_correction")
    rows = {row["id"]: row for row in report["candidates"]}
    assert rows["plan_2"]["status"] == "validate_blocked"
    assert "correction" not in rows["plan_2"]
    assert report["budget_shares"] == {
        "drafts": 0.30,
        "candidate_reviews": 0.30,
        "comparison": 0.10,
        "synthesis_review": 0.30,
    }
    assert not {"correction_count", "corrections_admitted"} & set(report)


@pytest.mark.parametrize("allowance", [-1, 2, True, 1.0])
def test_the_draft_correction_allowance_is_zero_or_one(tmp_path, allowance):
    with pytest.raises(ValueError, match="max_draft_corrections"):
        _run(tmp_path, options={"max_draft_corrections": allowance})


# A Judge synthesis that only a deterministic gate rejected, before any
# reviewer call, gets the same one guarded correction as a draft.

_LOOSE = "implement the thing loosely"
_GATE_STATUSES = {"candidate_validation_rejected", "validate_blocked"}
_SYNTHESIS_BUDGET_REASON = "synthesis review exceeded its evidence or budget allowance"


def _loosely(payload, *slices, intent=_LOOSE):
    # The named slices (every slice when none is named) get a flagged intent.
    for tier in payload["tiers"]:
        for slice_ in tier["slices"]:
            if not slices or slice_["id"] in slices:
                slice_["directive"]["intent"] = intent


def _loose_validator(*, granted=True):
    """Flag each slice whose intent says "loosely", at a located finding the
    grant table grants (or, with ``granted=False``, a check it does not know)."""

    from assay import Evidence, Finding

    def validator(dag):
        return tuple(
            Finding(
                id=(
                    f"read_only_source_invalid__{slice_.id}__ref-a"
                    if granted
                    else f"made_up_check__{slice_.id}"
                ),
                severity="High",
                category="read_only_source_invalid" if granted else "made_up_check",
                evidence=(
                    Evidence(
                        kind="source_reference_validation" if granted else "made_up",
                        location=f"{tier.tier_id}.{slice_.id}.read_only_references",
                        excerpt="a loose intent",
                    ),
                ),
                suggested_action="Say what the slice implements.",
                source="deterministic",
            )
            for tier in dag.tiers
            for slice_ in tier.slices
            if "loosely" in slice_.directive.intent
        )

    return validator


def _synthesis_run(
    tmp_path, *, edits=(_loosely,), reply=None, validator=None, options=None, **kwargs
):
    correct = dict(kwargs.pop("correct", None) or {})
    if reply is not None:
        correct["synthesis"] = reply
    return _run(
        tmp_path,
        synthesis=True,
        synthesized=_payload("combined", *edits),
        correct=correct,
        options={
            "candidate_validator": validator or _loose_validator(),
            **(options or {}),
        },
        **kwargs,
    )


def _invoked(pool):
    return [backend.label for backend in pool.backends if backend.invocations]


def _first_gate(corpus, entry):
    return next(
        ref
        for ref in entry["pre_correction_verdict_refs"]
        if corpus.get_record(ref, as_type=competition.Verdict).rubric
        == "candidate_validation"
    )


def test_the_synthesis_guidance_differs_from_the_draft_guidance_only_in_whose_plan():
    assert competition._SYNTHESIS_CORRECTION_GUIDANCE == (
        competition._CORRECTION_GUIDANCE.replace(
            "of your own earlier plan", "of an earlier plan"
        )
    )
    assert "of your own earlier plan" in competition._CORRECTION_GUIDANCE
    assert "your own" not in competition._SYNTHESIS_CORRECTION_GUIDANCE


def test_a_synthesis_rejected_only_by_a_granted_gate_gets_one_guarded_correction(
    tmp_path,
):
    from crucible.workflows.plan import _decode_review_candidate

    pool, _, corpus, _, outcome, report = _synthesis_run(
        tmp_path, reply=_reply(_payload("combined"))
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    invoked = _invoked(pool)
    assert invoked[invoked.index("comparison") :] == [
        "comparison",
        "synthesis_correction",
        "synthesis_corrected_critic",
        "synthesis_corrected_judge",
    ]
    # The gate refused the synthesis before its reviewers were called.
    assert not _reviewed(pool, "synthesis")
    (lease,) = _labels(pool, "synthesis_correction")
    assert lease.role == "plan_planner" and lease.toolset is None
    (call,) = lease.invocations
    assert call.tools is None and call.response_schema is not None
    words = " ".join(call.user.split())
    assert "of an earlier plan" in words
    assert "your own earlier plan" not in words
    synthesis = report["synthesis"]
    entry = synthesis["correction"]
    assert entry["status"] == "corrected"
    assert entry["delta"] == [{"tier": "t0", "slice": "combined", "field": "intent"}]
    assert entry["guard"] == []
    assert report["correction_count"] == report["corrections_admitted"] == 1
    assert synthesis["accepted"] is True and synthesis["status"] == "accepted"
    assert _decode_review_candidate(
        corpus.get_artifact(synthesis["candidate_ref"])
    ) == outcome.spec.tier_dag
    assert outcome.spec.tier_dag == _dag("combined")
    kinds = {
        corpus.get_record(ref, as_type=competition.Verdict).kind
        for ref in synthesis["verdict_refs"]
    }
    assert {"critic", "judge"} <= kinds
    # The recheck's rule-set verdict names the first validation verdict.
    assert _linked_verdicts(corpus, synthesis["verdict_refs"]) == [
        _first_gate(corpus, entry)
    ]
    assert set(entry["pre_correction_verdict_refs"]).isdisjoint(
        synthesis["verdict_refs"]
    )


def _invented_refs_plan():
    """Five tiers of one slice each whose requirement references are two
    invented phrases, used in six places, that are not excerpts of the intent."""

    first, second = "build it as planned", "the thing works well"
    refs = [[first], [second], [first, second], [first], [second]]
    base = _payload("combined")["tiers"][0]["slices"][0]
    tiers = []
    for index, slice_refs in enumerate(refs):
        slice_ = json.loads(json.dumps(base))
        slice_["id"] = slice_["directive"]["slice_id"] = f"step_{index}"
        slice_["directive"]["requirement_refs"] = slice_refs
        tiers.append(
            {
                "tier_id": f"t{index}",
                "depends_on": [f"t{index - 1}"] if index else [],
                "slices": [slice_],
            }
        )
    return {"tiers": tiers}


def test_the_recorded_failure_shape_is_corrected_through_the_requirement_reference_grant(
    tmp_path,
):
    import re

    invented = _invented_refs_plan()
    verbatim = json.loads(json.dumps(invented))
    for tier in verbatim["tiers"]:
        tier["slices"][0]["directive"]["requirement_refs"] = ["implement the thing"]

    pool, ledger, corpus, _, outcome, report = _run(
        tmp_path,
        synthesis=True,
        synthesized=invented,
        correct={"synthesis": _reply(verbatim)},
    )

    synthesis = report["synthesis"]
    entry = synthesis["correction"]
    # Assay's own requirement-reference gate rejected the synthesis.
    gate = corpus.get_record(_first_gate(corpus, entry), as_type=competition.Verdict)
    assert [
        (finding.category, finding.evidence[0].kind) for finding in gate.findings
    ] == [("other", "non_root_requirement_ref")] * 6
    for finding in gate.findings:
        assert re.fullmatch(
            r"tiers\[[0-4]\]\.slices\[0\]\.directive\.requirement_refs\[[01]\]",
            finding.evidence[0].location,
        )
    assert entry["status"] == "corrected", entry
    assert len(entry["findings_sent"]) + len(entry.get("findings_left_out", [])) == 6
    assert {item["field"] for item in entry["delta"]} == {"requirement_refs"}
    assert len(entry["delta"]) == 5
    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert _reviewed(pool, "synthesis_corrected") == {
        "synthesis_corrected_critic",
        "synthesis_corrected_judge",
    }
    assert synthesis["accepted"] is True
    architect._require_plan_outcome_pricing_reconciliation(
        outcome=outcome,
        usage_before=CostAccumulator().to_dict(),
        planning_usage=ledger,
        role="competition",
    )
    # Three drafts and the correction ran on the planner route.
    assert [row["role"] for row in report["calls"]].count("plan_planner") == 4


def test_a_gate_rejected_synthesis_keeps_its_status_without_corrections(tmp_path):
    pool, _, _, _, outcome, report = _synthesis_run(
        tmp_path,
        reply=lambda _invocation: pytest.fail("no correction allowed"),
        options={"max_draft_corrections": 0},
    )

    assert not outcome.accepted
    assert outcome.status in _GATE_STATUSES, (outcome.status, outcome.reason)
    assert outcome.reason != _SYNTHESIS_BUDGET_REASON
    assert (report["status"], report["reason"]) == (outcome.status, outcome.reason)
    assert "correction" not in report["synthesis"]
    assert not _labels(pool, "_correction")
    assert report["budget_shares"] == competition._competition_shares(3, 0)


def test_a_synthesis_rejected_by_an_ungranted_check_makes_no_correction_call(
    tmp_path,
):
    pool, _, _, _, outcome, report = _synthesis_run(
        tmp_path,
        validator=_loose_validator(granted=False),
        reply=lambda _invocation: pytest.fail("nothing can be granted"),
    )

    assert not outcome.accepted
    entry = report["synthesis"]["correction"]
    assert entry["status"] == "no_grant" and entry["cost_usd"] == 0
    assert not _labels(pool, "synthesis_correction")
    assert outcome.status in _GATE_STATUSES, (outcome.status, outcome.reason)
    assert outcome.reason.endswith("; its correction ended no_grant")
    assert report["correction_count"] == 0


def test_a_synthesis_correction_outside_its_grant_is_refused_by_the_guard(tmp_path):
    def touch_later(payload):
        payload["tiers"][1]["slices"][0]["directive"]["intent"] = (
            "implement the thing again"
        )

    pool, _, _, _, outcome, report = _synthesis_run(
        tmp_path,
        edits=(_add_later_slice, lambda p: _loosely(p, "combined")),
        reply=_reply(_payload("combined", _add_later_slice, touch_later)),
    )

    assert not outcome.accepted
    entry = report["synthesis"]["correction"]
    assert entry["status"] == "guard_rejected"
    assert entry["guard"]
    assert not _labels(pool, "synthesis_corrected_critic")
    assert not _labels(pool, "synthesis_corrected_judge")
    assert outcome.status in _GATE_STATUSES, (outcome.status, outcome.reason)
    assert outcome.reason.endswith("; its correction ended guard_rejected")
    assert report["correction_count"] == 1 and report["corrections_admitted"] == 0


def test_a_corrected_synthesis_sent_back_by_reviewers_gets_no_second_correction(
    tmp_path, monkeypatch
):
    from assay import Evidence, Finding

    review = plan.strict_review

    def ruled(artifact, *args, **kwargs):
        verdict = review(artifact, *args, **kwargs)
        # The corrected synthesis's Judge sends it back (a Critic finding
        # would need the Judge's adjudication, which this fixture lacks).
        if getattr(kwargs.get("backend"), "label", None) != "synthesis_corrected_judge":
            return verdict
        return replace(
            verdict,
            decision="revise",
            reasoning="the judge asks for a revision",
            findings=(
                Finding(
                    id="fixture_revision",
                    severity="High",
                    category="other",
                    evidence=(
                        Evidence(
                            kind="source_quote",
                            location="json:$.tiers[0]",
                            excerpt="implement the thing",
                        ),
                    ),
                    suggested_action="fixture ruling",
                    source="llm",
                    criterion_id="intent_coverage",
                ),
            ),
        )

    monkeypatch.setattr(plan, "strict_review", ruled)
    # The subject is the correction: the revision that would follow is off.
    pool, _, corpus, _, outcome, report = _synthesis_run(
        tmp_path,
        reply=_reply(_payload("combined")),
        options={"max_plan_revisions": 0},
    )

    assert not outcome.accepted
    synthesis = report["synthesis"]
    assert synthesis["correction"]["status"] == "corrected"
    assert outcome.status == synthesis["status"] == "candidate_revision_required", (
        outcome.status,
        outcome.reason,
    )
    assert len(_labels(pool, "synthesis_correction")) == 1
    assert _reviewed(pool, "synthesis_corrected") == {
        "synthesis_corrected_critic",
        "synthesis_corrected_judge",
    }
    assert synthesis["correction"]["pre_correction_verdict_refs"]
    assert synthesis["verdict_refs"]
    kinds = {
        corpus.get_record(ref, as_type=competition.Verdict).kind
        for ref in synthesis["verdict_refs"]
    }
    assert {"critic", "judge"} <= kinds


def test_the_synthesis_correction_is_paid_within_the_synthesis_review_share(tmp_path):
    pool, _, _, _, outcome, report = _synthesis_run(
        tmp_path, reply=_reply(_payload("combined"), cost=0.02)
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    share = report["budget_shares"]["synthesis_review"] * 10
    assert share == pytest.approx(2.25)
    (lease,) = _labels(pool, "synthesis_correction")
    assert lease.invocations[0].budget_usd == pytest.approx(min(0.025 * 10, share))
    (critic,) = _labels(pool, "synthesis_corrected_critic")
    assert critic.invocations[0].budget_usd <= share - 0.02 + 1e-9
    assert report["synthesis"]["correction"]["cost_usd"] == pytest.approx(0.02)
    assert report["budget_shares"] == competition._competition_shares(3, 1)


def test_a_synthesis_correction_overrun_ends_the_competition_budget_exhausted(
    tmp_path,
):
    pool, _, _, _, outcome, report = _synthesis_run(
        tmp_path, reply=_reply(_payload("combined"), cost=0.5)
    )

    assert not outcome.accepted
    entry = report["synthesis"]["correction"]
    assert entry["status"] == "budget_exhausted"
    assert entry["cost_usd"] == pytest.approx(0.5)
    assert (outcome.status, outcome.reason) == (
        "budget_exhausted",
        "the synthesis correction exceeded its budget allowance",
    )
    assert not _labels(pool, "synthesis_corrected_critic")


def test_a_synthesis_correction_without_budget_or_role_authority_ends_budget_exhausted(
    tmp_path, monkeypatch
):
    from assay import BudgetExhausted

    with monkeypatch.context() as patch:
        patch.setattr(competition, "_DRAFT_CORRECTION_SHARE", 0.0)
        pool, _, _, _, outcome, report = _synthesis_run(
            tmp_path / "share",
            reply=lambda _invocation: pytest.fail("no allowance is left"),
        )
    entry = report["synthesis"]["correction"]
    assert entry["status"] == "budget_exhausted" and entry["cost_usd"] == 0
    assert not _labels(pool, "synthesis_correction")
    assert (outcome.status, outcome.reason) == (
        "budget_exhausted",
        "no budget allowance left for the synthesis correction",
    )

    # The development ledger refuses the call before transport: zero usage.
    def denied(_invocation):
        return "", 0.0, COMPLETE, BudgetExhausted(message="role allowance spent")

    pool, _, _, _, outcome, report = _synthesis_run(
        tmp_path / "ledger",
        reply=denied,
        draft_edit={"plan_2": _loosely},
        correct={"plan_2": denied},
    )
    rows = {row["id"]: row for row in report["candidates"]}
    # A draft keeps reading a typed denial as no reply.
    assert rows["plan_2"]["correction"]["status"] == "no_reply"
    entry = report["synthesis"]["correction"]
    assert entry["status"] == "budget_exhausted" and entry["cost_usd"] == 0
    assert len(_labels(pool, "synthesis_correction")) == 1
    assert (outcome.status, outcome.reason) == (
        "budget_exhausted",
        "no budget allowance left for the synthesis correction",
    )
    assert report["correction_count"] == 2


def _raising(_invocation):
    raise RuntimeError("the connection dropped")


def _transport_error(_invocation):
    from assay import TransportError

    return "", 0.0, COMPLETE, TransportError(message="provider unavailable")


@pytest.mark.parametrize(
    "reply,entry_status,gate_kept",
    [
        (_raising, "accounting_incomplete", False),
        (_reply("not JSON"), "invalid_reply", True),
        (_transport_error, "no_reply", True),
    ],
    ids=["raises", "undecodable", "provider_error"],
)
def test_a_synthesis_correction_that_fails_or_returns_nothing(
    tmp_path, reply, entry_status, gate_kept
):
    pool, _, _, _, outcome, report = _synthesis_run(tmp_path, reply=reply)

    assert not outcome.accepted
    entry = report["synthesis"]["correction"]
    assert entry["status"] == entry_status
    assert not _labels(pool, "synthesis_corrected_critic")
    if gate_kept:
        assert outcome.status in _GATE_STATUSES, (outcome.status, outcome.reason)
        assert outcome.reason.endswith(f"; its correction ended {entry_status}")
        if entry_status == "invalid_reply":
            assert entry["reason"]
    else:
        assert (outcome.status, outcome.reason) == (
            "budget_accounting_incomplete",
            "the synthesis correction lacks complete execution evidence",
        )
        assert "draft" not in outcome.reason


@pytest.mark.parametrize("when", ["during_call", "before_call"])
def test_cancellation_around_the_synthesis_correction(tmp_path, monkeypatch, when):
    event = threading.Event()
    if when == "before_call":
        granted = competition.candidate_correction_grants

        def grants(before, *args, **kwargs):
            found = granted(before, *args, **kwargs)
            if found and before.tiers[0].slices[0].id == "combined":
                event.set()
            return found

        monkeypatch.setattr(competition, "candidate_correction_grants", grants)
    pool, _, _, _, outcome, report = _synthesis_run(
        tmp_path,
        reply=(
            _reply(_payload("combined"))
            if when == "during_call"
            else lambda _invocation: pytest.fail("no call after cancel")
        ),
        cancel_event=event,
        cancel_at="synthesis_correction" if when == "during_call" else None,
    )

    assert not outcome.accepted
    entry = report["synthesis"]["correction"]
    assert entry["status"] == "cancelled"
    assert not _labels(pool, "synthesis_corrected_critic")
    if when == "during_call":
        assert (outcome.status, outcome.reason) == (
            "cancelled",
            "cancelled during the synthesis correction",
        )
        assert report["correction_count"] == 1
    else:
        assert (outcome.status, outcome.reason) == (
            "cancelled",
            "cancelled before the synthesis correction call",
        )
        assert report["correction_count"] == 0
        assert not _labels(pool, "synthesis_correction")


@pytest.mark.parametrize(
    "corrected,entry_status",
    [
        (_payload("combined", _loosely), "unchanged"),
        (
            _payload(
                "combined", lambda p: _loosely(p, intent="implement the thing, loosely")
            ),
            "corrected",
        ),
    ],
    ids=["unchanged", "still_invalid"],
)
def test_a_corrected_synthesis_still_rejected_by_a_gate_keeps_that_status(
    tmp_path, corrected, entry_status
):
    pool, _, corpus, _, outcome, report = _synthesis_run(
        tmp_path, reply=_reply(corrected)
    )

    assert not outcome.accepted
    synthesis = report["synthesis"]
    assert synthesis["correction"]["status"] == entry_status
    assert len(_labels(pool, "synthesis_correction")) == 1
    # The recheck opened its reviewers but the gate refused it before a call.
    assert _labels(pool, "synthesis_corrected_critic")
    assert not _reviewed(pool, "synthesis_corrected")
    assert outcome.status in _GATE_STATUSES, (outcome.status, outcome.reason)
    assert outcome.reason != _SYNTHESIS_BUDGET_REASON
    assert synthesis["status"] in _GATE_STATUSES
    assert _linked_verdicts(corpus, synthesis["verdict_refs"]) == [
        _first_gate(corpus, synthesis["correction"])
    ]


def test_a_corrected_draft_notes_an_intent_naming_a_dropped_reference_on_any_route(
    tmp_path,
):
    named = "implement the thing as ref-a shows"
    corrected = _payload("plan_2")
    corrected["tiers"][0]["slices"][0]["directive"]["intent"] = named
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_2": lambda p: _cite_own_file(p, intent=named)},
        correct={"plan_2": _reply(corrected)},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    rows = {row["id"]: row for row in report["candidates"]}
    # This route never consulted the draft opt-in.
    assert "finalization" not in rows["plan_2"]
    field = "context:" + PLANNER_DRAFT_NOTES_FIELD
    (critic,) = _labels(pool, "plan_2_corrected_critic")
    notes = _context_text(critic, field)
    assert "intent_names_undeclared_reference__plan_2__ref-a" in notes
    # Draft notes never reach the correction prompt.
    (lease,) = _labels(pool, "_correction")
    assert "intent_names_undeclared_reference" not in lease.invocations[0].user


def test_a_corrected_draft_without_the_opt_in_gets_no_slice_shape_notes(tmp_path):
    def later_s1(payload):
        extra = json.loads(json.dumps(payload["tiers"][0]["slices"][0]))
        extra["id"] = extra["directive"]["slice_id"] = "s1"
        payload["tiers"].append(
            {"tier_id": "t1", "depends_on": ["t0"], "slices": [extra]}
        )

    # "s9" has the shape of the plan's slice id "s1"; an uncorrected draft on
    # this route is never noted for it, so its corrected version is not either.
    named = "implement the thing as ref-a shows, before s9"
    corrected = _payload("plan_2", later_s1)
    corrected["tiers"][0]["slices"][0]["directive"]["intent"] = named
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        draft_edit={"plan_2": lambda p: (later_s1(p), _cite_own_file(p, intent=named))},
        correct={"plan_2": _reply(corrected)},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    entry = {row["id"]: row for row in report["candidates"]}["plan_2"]["correction"]
    assert entry["status"] == "corrected"
    (critic,) = _labels(pool, "plan_2_corrected_critic")
    notes = _context_text(critic, "context:" + PLANNER_DRAFT_NOTES_FIELD)
    assert "intent_names_undeclared_reference__plan_2__ref-a" in notes
    assert "intent_names_absent_slice__" not in notes
    assert not any(
        note["category"] == "intent_names_absent_slice"
        for note in entry["draft_notes"]
    )


def test_the_synthesis_review_runs_within_the_share_left_after_draft_corrections(
    tmp_path,
):
    # The synthesis review costs 3 USD of a 10 USD budget: more than the 22.5%
    # left with three draft corrections allowed, within the 30% without them.
    _, _, _, _, outcome, report = _run(tmp_path, synthesis=True, exhaust=True)
    assert report["budget_shares"]["synthesis_review"] == pytest.approx(0.225)
    assert report["correction_count"] == 0
    assert not outcome.accepted
    assert outcome.status == "budget_exhausted", (outcome.reason, report)

    _, _, _, _, outcome, report = _run(
        tmp_path / "without",
        synthesis=True,
        exhaust=True,
        options={"max_draft_corrections": 0},
    )
    assert outcome.accepted, (outcome.status, outcome.reason, report)


def test_architect_refuses_an_allowance_other_than_zero_or_one(tmp_path):
    with pytest.raises(ValueError, match="max_draft_corrections"):
        architect.run_architect(
            spec=tmp_path / "spec", cwd=str(tmp_path), budget_usd=10,
            max_draft_corrections=7,
        )


@pytest.mark.parametrize("count", [2, 3, 8])
def test_each_draft_correction_share_funds_a_call_and_the_shares_sum_to_the_whole(
    count,
):
    from crucible.workflows._benchmark_planning import BENCHMARK_PLANNING_BUDGET_SHARE

    shares = competition._competition_shares(count, 1)
    each = shares["draft_correction_each"]
    # At a 100 USD task budget, each draft's correction gets at least 0.94 USD.
    assert each >= 0.024
    assert each * 100 * BENCHMARK_PLANNING_BUDGET_SHARE >= 0.94
    total = (
        shares["drafts"]
        + shares["candidate_reviews"]
        + shares["comparison"]
        + shares["synthesis_review"]
        + count * each
    )
    assert total == pytest.approx(1.0)
    # The recorded total of the corrections makes the record itself sum to 1.
    assert shares["draft_corrections"] == pytest.approx(count * each)
    recorded = {
        name: value for name, value in shares.items() if name != "draft_correction_each"
    }
    assert sum(recorded.values()) == pytest.approx(1.0)
    assert shares["synthesis_review"] == pytest.approx(0.30 - count * each)
    assert shares["synthesis_review"] > 0
    assert competition._competition_shares(count, 0) == {
        "drafts": 0.30,
        "candidate_reviews": 0.30,
        "comparison": 0.10,
        "synthesis_review": 0.30,
    }


@pytest.mark.parametrize(
    "argv,allowance",
    [
        ([], 1),
        (["--max-validate-replan-attempts", "0"], 0),
        (["--max-validate-replan-attempts", "1"], 1),
    ],
)
def test_plan_cli_takes_the_draft_correction_allowance_for_a_competition(
    tmp_path, argv, allowance
):
    args = plan._parse_args(
        ["--spec", str(tmp_path / "spec"), "--budget-usd", "10", *argv]
    )
    assert args.planner_count == 3
    assert args.max_validate_replan_attempts == allowance


def test_the_allowance_help_limits_the_no_full_review_clause_to_single_track(
    capsys,
):
    with pytest.raises(SystemExit):
        plan._parse_args(["--help"])
    # Rejoin words the help formatter wrapped, also at a hyphen.
    help_text = " ".join(capsys.readouterr().out.split()).replace("- ", "-")
    row = next(
        line
        for line in (
            Path(plan.__file__).resolve().parents[1] / "docs/workflows/plan.md"
        )
        .read_text(encoding="utf-8")
        .splitlines()
        if line.startswith("| `--max-validate-replan-attempts` |")
    )
    for text in (help_text, row):
        assert "does not repeat the full Critic/Judge cycle" in text
        assert "In single-track mode the correction does not repeat" in text
        assert "a corrected competition draft is reviewed again in full" in text


def test_the_workflow_page_states_how_a_correction_is_rechecked_and_paid():
    page = " ".join(
        (Path(plan.__file__).resolve().parents[1] / "docs/workflows/plan.md")
        .read_text(encoding="utf-8")
        .split()
    )
    for words in (
        # The order of the recheck.
        "first the runner reference repair, the snapshot check, the candidate "
        "validator and the gates; if those pass, the Critic and the Judge; then "
        "the full rule set on the resulting candidate",
        # What pays for it, and what stops the whole competition.
        "from a fresh per-draft cap of the candidate-review share",
        "not from the correction share",
        "If no review budget is left, or the recheck overruns, lacks complete "
        "accounting or is cancelled, the whole competition stops",
        # Eligibility is Assay's status, not the row's.
        "eligible by the status of Assay's fixed-candidate review of it, "
        "`candidate_validation_rejected`; its row may still show `validate_blocked`",
        # Allowance zero keeps the stated rules and the draft record.
        "exactly as they are without corrections; the stated rule text",
        # Every candidate-wide reference error.
        "an unresolvable workspace",
        "any error the fail-closed capture still raises",
        # Every correction status is named.
        "The row's `correction.status` is one of `no_grant`; `budget_exhausted`",
        "`no_reply`",
        "`invalid_reply`",
        "`guard_rejected`",
        "`corrected`",
        "`unchanged`",
        "`accounting_incomplete`",
        "`cancelled` (the competition was cancelled",
        "and `error` (anything else raised",
        # A synthesis rejected only by deterministic gates is corrected once.
        "A draft that did not decode and a missing draft are never corrected",
        "A Judge synthesis rejected only by those deterministic gates gets the "
        "same one guarded correction",
        "one no-tools call on a fresh exclusive lease of the planner route, with "
        "the same prompt renderer, grant table, guard and whole recheck as a draft",
        "It is capped as a draft correction and paid from what is left of the "
        "synthesis-review share: each of the synthesis's review calls and its "
        "correction call is capped at what that share has left",
        "It is recorded under `synthesis.correction` with the same statuses",
        "A synthesis correction that ends `budget_exhausted` ends the competition "
        "`budget_exhausted`, and one that ends `accounting_incomplete` ends it "
        "`budget_accounting_incomplete`",
        "`no_grant`, `guard_rejected`, `invalid_reply` and `no_reply` keep the "
        "rejection's status",
        "There is never a second correction.",
        "an overrun of a synthesis correction ends the competition "
        "`budget_exhausted`",
        "the synthesis correction call included",
        "A synthesis rejected by a deterministic gate before any reviewer call "
        "keeps that rejection's status (`candidate_validation_rejected`, or "
        "`validate_blocked`), not `budget_exhausted`",
    ):
        assert words in page, words
    assert "exactly as without corrections" not in page
    assert "a Judge synthesis are never corrected" not in page


def test_plan_cli_forwards_the_allowance_to_the_competition(tmp_path, monkeypatch):
    _, root, corpus, _ = _repo(tmp_path)
    pool = Pool(draft_edit={"plan_2": _cite_own_file})

    @contextmanager
    def backend_pool(*args, **kwargs):
        yield pool

    monkeypatch.setattr(plan, "backend_pool", backend_pool)
    assert plan.main([
        "--spec", str(corpus.spec_dir), "--cwd", str(root),
        "--budget-usd", "10", "--enable-source-tools",
        "--max-validate-replan-attempts", "0",
    ]) == 0
    assert not _labels(pool, "_correction")
    assert _labels(pool, "plan_1_critic")


@pytest.mark.parametrize("allowance", [0, 1])
def test_architect_forwards_the_allowance_to_the_competition(
    tmp_path, monkeypatch, allowance
):
    _, root, corpus, _ = _repo(tmp_path)
    pool = Pool(draft_edit={"plan_2": _cite_own_file})
    pool.correct["plan_2"] = _reply(_payload("plan_2"))

    @contextmanager
    def backend_pool(*args, **kwargs):
        yield pool

    class Stop(BaseException):
        pass

    def stop(**_kwargs):
        raise Stop

    monkeypatch.setattr(architect, "backend_pool", backend_pool)
    monkeypatch.setattr(architect, "run_tier", stop)
    kwargs = {} if allowance == 1 else {"max_draft_corrections": 0}
    try:
        architect.run_architect(
            spec=corpus.spec_dir, cwd=str(root), budget_usd=10,
            enable_source_tools=True, **kwargs,
        )
    except Stop:
        pass
    assert len(_labels(pool, "_correction")) == allowance


# The one revision of a plan the reviewers sent back, when the competition
# would otherwise end with no plan.

_ENTRY_FIELDS = {
    "status",
    "trigger",
    "weight",
    "pre_revision_ref",
    "pre_revision_digest",
    "pre_revision_status",
    "pre_revision_reason",
    "pre_revision_verdict_refs",
    "pre_revision_decisions",
    "findings_sent",
    "entered",
    "cap_usd",
    "cost_usd",
    "reply_ref",
    "shape_before",
    "shape_after",
    "review_label",
    "review_cap_usd",
    "review_cost_usd",
    "revised_status",
    "revised_reason",
}
_ROUND_FIELDS = {
    "trigger",
    "order",
    "attempted",
    "skipped",
    "accepted_id",
    "ledger_usd_at_start",
    "cost_usd",
}
_ABSTAIN = {
    "mode": "none",
    "selected_id": None,
    "selected_digest": None,
    "synthesized_dag": None,
}


def _send_back(monkeypatch, labels, *, decision="revise", action="fixture ruling"):
    """The named Judges send their candidate back.

    ``labels`` names review labels, or maps each to the severities of the
    findings its Judge gives (one High finding when only named). A Critic
    finding would need the Judge's adjudication, which this fixture lacks.
    ``action`` is each finding's suggested action; the correction renderer
    merges findings that share it with their criterion and evidence.
    """

    from assay import Evidence, Finding

    rulings = labels if isinstance(labels, dict) else dict.fromkeys(labels, ("High",))
    review = plan.strict_review

    def ruled(artifact, *args, **kwargs):
        verdict = review(artifact, *args, **kwargs)
        label = getattr(kwargs.get("backend"), "label", None)
        if label not in rulings:
            return verdict
        # A ruling covers its sources: a Judge's reply that missed an
        # adjudication would otherwise leave its draft out of the comparison.
        return replace(
            verdict,
            decision=decision,
            reasoning=f"{label} asks for a revision",
            coverage=replace(verdict.coverage, complete=True, omissions=()),
            findings=tuple(
                Finding(
                    id=f"{label}_{index}",
                    severity=severity,
                    category="other",
                    evidence=(
                        Evidence(
                            kind="source_quote",
                            location="json:$.tiers[0]",
                            excerpt="implement the thing",
                        ),
                    ),
                    suggested_action=action,
                    source="llm",
                    criterion_id="intent_coverage",
                )
                for index, severity in enumerate(rulings[label])
            ),
        )

    monkeypatch.setattr(plan, "strict_review", ruled)


def _abstain(monkeypatch):
    # The comparison answers that no candidate is acceptable.
    selector = ComparisonBackend
    monkeypatch.setitem(
        globals(), "ComparisonBackend", lambda _changes: selector(_ABSTAIN)
    )


def _fault(monkeypatch, faults):
    # Each named backend label's result is replaced by its fault's.
    reply = Backend.invoke

    def invoke(backend, invocation):
        result = reply(backend, invocation)
        fault = faults.get(backend.label)
        return result if fault is None else fault(result)

    monkeypatch.setattr(Backend, "invoke", invoke)


def _lost(result):
    from assay import TransportError

    return replace(
        result,
        final_message="",
        transcript=(),
        stop_reason="error",
        error=TransportError(message="refused for good", retriable=False),
    )


def _split(label):
    # A changed plan: the one slice gains a later sibling.
    return _payload(label, _add_later_slice)


def _dag_of(payload):
    from crucible.workflows.plan import _decode_review_candidate

    return _decode_review_candidate(json.dumps(payload).encode())


_DRAFTS = ("plan_1", "plan_2", "plan_3")
_DRAFT_JUDGES = tuple(f"{name}_judge" for name in _DRAFTS)


def _rows(report):
    return {row["id"]: row for row in report["candidates"]}


def test_a_merged_plan_sent_back_gets_one_revision_and_a_whole_fresh_review(
    tmp_path, monkeypatch
):
    _send_back(monkeypatch, ["synthesis_judge"])
    pool, _, corpus, _, outcome, report = _run(
        tmp_path, synthesis=True, revise={"synthesis": _reply(_split("combined"))}
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    invoked = _invoked(pool)
    assert invoked[invoked.index("comparison") + 1 :] == [
        "synthesis_critic",
        "synthesis_judge",
        "synthesis_revision",
        "synthesis_revised_critic",
        "synthesis_revised_judge",
    ]
    assert report["reason"] == (
        "independent plans compared; a revised candidate passed all gates"
    )
    from crucible.workflows.plan import _decode_review_candidate

    synthesis = report["synthesis"]
    entry = synthesis["revision"]
    # The row describes the revised plan; the entry keeps the sent-back one.
    assert synthesis["status"] == "accepted" and synthesis["accepted"] is True
    assert _decode_review_candidate(
        corpus.get_artifact(synthesis["candidate_ref"])
    ) == outcome.spec.tier_dag
    assert outcome.spec.tier_dag == _dag_of(_split("combined"))
    assert synthesis["candidate_ref"] != entry["pre_revision_ref"]
    assert set(synthesis["verdict_refs"]).isdisjoint(
        entry["pre_revision_verdict_refs"]
    )
    assert synthesis["reason"] == entry["revised_reason"]
    assert set(entry) == _ENTRY_FIELDS
    assert entry["status"] == "reviewed" and entry["entered"] is True
    assert entry["trigger"] == "synthesis_sent_back" and entry["weight"] is None
    assert entry["pre_revision_status"] == "candidate_revision_required"
    assert entry["pre_revision_digest"] == str(hash_record(_dag("combined")))
    assert entry["pre_revision_decisions"] == {"critic": "pass", "judge": "revise"}
    assert entry["findings_sent"] == [
        {
            "id": "synthesis_judge_0",
            "role": "judge",
            "category": "other",
            "severity": "High",
            "location": "json:$.tiers[0]",
        }
    ]
    assert entry["cost_usd"] == pytest.approx(0.02)
    assert entry["shape_before"] == [1] and entry["shape_after"] == [1, 1]
    assert entry["review_label"] == "synthesis_revised"
    assert entry["revised_status"] == "accepted"
    assert entry["review_cost_usd"] == pytest.approx(0.02)
    assert set(report["revision"]) == _ROUND_FIELDS
    assert report["revision"]["trigger"] == "synthesis_sent_back"
    assert report["revision"]["order"] == []
    assert report["revision"]["attempted"] == ["synthesis"]
    assert report["revision"]["skipped"] == []
    assert report["revision"]["accepted_id"] == "synthesis"
    # The synthesis review's two calls were paid from the same share.
    assert report["revision"]["ledger_usd_at_start"] == pytest.approx(2.25 - 0.02)
    assert report["revision"]["cost_usd"] == pytest.approx(0.04)
    assert len(report["candidates"]) == 3
    assert all("revision" not in row for row in report["candidates"])
    assert report["budget_shares"] == competition._competition_shares(3, 1)
    assert report["correction_count"] == 0


def test_a_corrected_merged_plan_sent_back_gets_the_revision_not_a_second_correction(
    tmp_path, monkeypatch
):
    _send_back(monkeypatch, ["synthesis_corrected_judge"])
    pool, _, _, _, outcome, report = _synthesis_run(
        tmp_path,
        reply=_reply(_payload("combined")),
        revise={"synthesis": _reply(_split("combined"))},
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert len(_labels(pool, "synthesis_correction")) == 1
    assert len(_labels(pool, "synthesis_revision")) == 1
    assert not _labels(pool, "_revised_correction")
    synthesis = report["synthesis"]
    assert synthesis["correction"]["status"] == "corrected"
    assert report["correction_count"] == report["corrections_admitted"] == 1
    entry = synthesis["revision"]
    assert entry["status"] == "reviewed"
    assert entry["pre_revision_status"] == "candidate_revision_required"
    # The corrected plan was the one sent back.
    assert entry["pre_revision_digest"] == str(hash_record(_dag("combined")))
    assert entry["findings_sent"][0]["id"] == "synthesis_corrected_judge_0"
    assert report["revision"]["accepted_id"] == "synthesis"


def test_a_revised_merged_plan_sent_back_again_ends_the_run(tmp_path, monkeypatch):
    _send_back(
        monkeypatch, [*_DRAFT_JUDGES, "synthesis_judge", "synthesis_revised_judge"]
    )
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        synthesis=True,
        revise={
            "synthesis": _reply(_split("combined")),
            **{name: _reply(_split(name)) for name in _DRAFTS},
        },
    )

    assert not outcome.accepted
    assert outcome.status == "candidate_revision_required", outcome.reason
    assert outcome.reason.endswith("(after the synthesis's one revision)")
    assert (report["status"], report["reason"]) == (outcome.status, outcome.reason)
    assert [backend.label for backend in _labels(pool, "_revision")] == [
        "synthesis_revision"
    ]
    entry = report["synthesis"]["revision"]
    assert entry["status"] == "reviewed"
    assert entry["revised_status"] == "candidate_revision_required"
    assert all("revision" not in row for row in report["candidates"])
    # The diagnostic candidate is the revised merged plan.
    assert outcome.candidate_dag == _dag_of(_split("combined"))


@pytest.mark.parametrize(
    "heavier,order",
    [
        (False, ["plan_1", "plan_2", "plan_3"]),
        (True, ["plan_2", "plan_3", "plan_1"]),
    ],
    ids=["tie", "heavier_first_draft"],
)
def test_sent_back_drafts_are_revised_in_weight_order_until_one_is_accepted(
    tmp_path, monkeypatch, heavier, order
):
    _abstain(monkeypatch)
    rulings = dict.fromkeys(_DRAFT_JUDGES, ("High",))
    if heavier:
        # The Critic's finding weighs as much as the Judge's.
        _send_back(monkeypatch, ["plan_1_critic"], action="split the one slice")
    # The first revised draft is sent back again; the second is accepted.
    _send_back(monkeypatch, {**rulings, f"{order[0]}_revised_judge": ("High",)})
    pool, _, _, _, outcome, report = _run(
        tmp_path, revise={name: _reply(_split(name)) for name in _DRAFTS}
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert report["comparison"]["mode"] == "none"
    assert report["revision"]["order"] == [
        {"id": name, "weight": 6.0 if heavier and name == "plan_1" else 3.0}
        for name in order
    ]
    assert [backend.label for backend in _labels(pool, "_revision")] == [
        f"{name}_revision" for name in order[:2]
    ]
    assert report["selected_id"] == report["revision"]["accepted_id"] == order[1]
    assert report["revision"]["attempted"] == order[:2]
    assert report["revision"]["skipped"] == [order[2]]
    rows = _rows(report)
    assert rows[order[1]]["digest"] == str(hash_record(outcome.spec.tier_dag))
    assert outcome.spec.tier_dag == _dag_of(_split(order[1]))
    assert rows[order[1]]["status"] == "accepted"
    assert rows[order[1]]["revision"]["status"] == "reviewed"
    assert rows[order[0]]["revision"]["revised_status"] == (
        "candidate_revision_required"
    )
    assert rows[order[2]]["revision"] == {
        "status": "skipped",
        "trigger": "no_draft_accepted",
        "weight": 6.0 if heavier else 3.0,
        "reason": "a revised draft was accepted",
    }
    assert len(report["candidates"]) == 3
    assert report["reason"] == (
        "independent plans compared; a revised candidate passed all gates"
    )


def test_every_revised_draft_sent_back_again_keeps_the_ruling(tmp_path, monkeypatch):
    _abstain(monkeypatch)
    _send_back(
        monkeypatch,
        [*_DRAFT_JUDGES, *(f"{name}_revised_judge" for name in _DRAFTS)],
    )
    pool, _, _, _, outcome, report = _run(
        tmp_path, revise={name: _reply(_split(name)) for name in _DRAFTS}
    )

    assert not outcome.accepted
    assert (outcome.status, outcome.reason) == (
        "plan_competition_inconclusive",
        "comparison selected no acceptable plan; revisions ended: "
        "plan_1 candidate_revision_required, plan_2 candidate_revision_required, "
        "plan_3 candidate_revision_required",
    )
    assert (report["status"], report["reason"]) == (outcome.status, outcome.reason)
    assert report["revision"]["accepted_id"] is None
    assert report["selected_id"] is None
    # The last revised candidate is the diagnostic.
    assert outcome.candidate_dag == _dag_of(_split("plan_3"))
    assert len(_labels(pool, "_revision")) == 3


@pytest.mark.parametrize("accepted", [True, False], ids=["accepted", "kept"])
def test_a_merged_plan_ended_by_a_gate_leads_to_draft_revisions(
    tmp_path, monkeypatch, accepted
):
    revised_judges = [] if accepted else [f"{name}_revised_judge" for name in _DRAFTS]
    _send_back(monkeypatch, [*_DRAFT_JUDGES, *revised_judges])
    pool, _, _, _, outcome, report = _synthesis_run(
        tmp_path,
        validator=_loose_validator(granted=False),
        reply=lambda _invocation: pytest.fail("nothing can be granted"),
        revise={
            "synthesis": lambda _invocation: pytest.fail("no merged-plan revision"),
            **{name: _reply(_split(name)) for name in _DRAFTS},
        },
    )

    synthesis = report["synthesis"]
    assert synthesis["correction"]["status"] == "no_grant"
    assert synthesis["status"] in _GATE_STATUSES
    assert "revision" not in synthesis
    assert report["revision"]["trigger"] == "no_draft_accepted"
    if accepted:
        assert outcome.accepted, (outcome.status, outcome.reason, report)
        assert report["selected_id"] == report["revision"]["accepted_id"] == "plan_1"
        assert report["revision"]["skipped"] == ["plan_2", "plan_3"]
        assert outcome.spec.tier_dag == _dag_of(_split("plan_1"))
    else:
        assert not outcome.accepted
        assert outcome.status == synthesis["status"]
        assert outcome.reason.endswith(
            "; its correction ended no_grant; revisions ended: "
            "plan_1 candidate_revision_required, plan_2 candidate_revision_required, "
            "plan_3 candidate_revision_required"
        )
        assert (report["status"], report["reason"]) == (
            outcome.status,
            outcome.reason,
        )
        # The merged plan stays the diagnostic candidate.
        assert outcome.candidate_ref == synthesis["candidate_ref"]


@pytest.mark.parametrize(
    "case",
    [
        "accepted_draft_beside_sent_back_ones",
        "budget_stop_before_comparison",
        "cancelled_before_comparison",
        "comparison_cap_zero",
        "merged_plan_review_inconclusive",
        "merged_plan_review_overrun",
        "merged_plan_review_unaccounted",
    ],
)
def test_no_revision_when_a_draft_was_accepted_or_a_typed_stop_or_lost_call_ended_the_run(
    tmp_path, monkeypatch, case
):
    revise = {
        name: lambda _invocation: pytest.fail("no revision")
        for name in (*_DRAFTS, "synthesis")
    }
    kwargs: dict = {}
    if case == "accepted_draft_beside_sent_back_ones":
        _send_back(monkeypatch, ["plan_1_judge", "plan_2_judge"])
        _abstain(monkeypatch)
    elif case == "merged_plan_review_inconclusive":
        _send_back(monkeypatch, _DRAFT_JUDGES)
        _send_back(monkeypatch, ["synthesis_judge"], decision="inconclusive")
        kwargs = {"synthesis": True}
    else:
        _send_back(monkeypatch, _DRAFT_JUDGES)
    if case == "budget_stop_before_comparison":
        # Nothing is left for a candidate review.
        monkeypatch.setattr(competition, "_REVIEW_SHARE", 0.0)
    elif case == "cancelled_before_comparison":
        kwargs = {"cancel_event": threading.Event(), "cancel_at": "plan_3_judge"}
    elif case == "comparison_cap_zero":
        monkeypatch.setattr(competition, "_SELECTION_SHARE", 0.0)
    elif case in {"merged_plan_review_overrun", "merged_plan_review_unaccounted"}:
        # A typed stop after the comparison: the merged plan's review overran
        # its share or lacks its accounting, while every draft was sent back.
        kwargs = {"synthesis": True}
        _fault(
            monkeypatch,
            {
                "synthesis_judge": _priced(5.0)
                if case == "merged_plan_review_overrun"
                else _unaccounted
            },
        )
    pool, _, _, _, outcome, report = _run(tmp_path, revise=revise, **kwargs)

    assert not outcome.accepted
    assert not _labels(pool, "_revision")
    assert "revision" not in report
    assert all("revision" not in row for row in report["candidates"])
    if case == "budget_stop_before_comparison":
        assert outcome.status == "budget_exhausted"
    elif case == "cancelled_before_comparison":
        assert outcome.status == "cancelled"
    elif case == "merged_plan_review_inconclusive":
        status = report["synthesis"]["status"]
        assert status == "candidate_review_inconclusive", status
        assert competition._no_ruling(status)
    elif case in {"merged_plan_review_overrun", "merged_plan_review_unaccounted"}:
        assert (outcome.status, outcome.reason) == (
            "budget_exhausted",
            _SYNTHESIS_BUDGET_REASON,
        )


@pytest.mark.parametrize("accepted", [True, False], ids=["accepted", "sent_back_again"])
def test_a_left_out_draft_is_never_revised_and_its_loss_outlasts_the_revisions(
    tmp_path, monkeypatch, accepted
):
    # Two drafts are sent back while the third's Judge gives no verdict: the
    # third is left out, and the two compared drafts are revised.
    _abstain(monkeypatch)
    revised_judges = [] if accepted else ["plan_1_revised_judge", "plan_2_revised_judge"]
    _send_back(monkeypatch, ["plan_1_judge", "plan_2_judge", *revised_judges])
    _fault(monkeypatch, {"plan_3_judge": _lost})
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        revise={
            "plan_1": _reply(_split("plan_1")),
            "plan_2": _reply(_split("plan_2")),
            "plan_3": lambda _invocation: pytest.fail("a left-out draft is never revised"),
        },
    )

    rows = _rows(report)
    assert [entry["id"] for entry in report["revision"]["order"]] == ["plan_1", "plan_2"]
    assert "revision" not in rows["plan_3"]
    assert rows["plan_3"]["status"] == "judge_infrastructure_failure"
    assert rows["plan_3"]["excluded_from_comparison"]["role"] == "judge"
    assert report["left_out"] == report["comparison"]["left_out"] == ["plan_3"]
    if accepted:
        assert outcome.accepted, (outcome.status, outcome.reason, report)
        assert report["revision"]["accepted_id"] == "plan_1"
        assert outcome.spec.tier_dag == _dag_of(_split("plan_1"))
        assert outcome.reason == (
            "independent plans compared; a revised candidate passed all gates"
        )
        assert [backend.label for backend in _labels(pool, "_revision")] == [
            "plan_1_revision"
        ]
        return
    # Nothing ruled against plan_3: its loss names the run after the round.
    assert not outcome.accepted
    assert (outcome.status, outcome.reason) == (
        "judge_infrastructure_failure",
        "comparison selected no acceptable plan; revisions ended: "
        "plan_1 candidate_revision_required, plan_2 candidate_revision_required; "
        "left out of the comparison without a review ruling: "
        "plan_3 (judge_infrastructure_failure)",
    )
    assert (report["status"], report["reason"]) == (outcome.status, outcome.reason)
    assert [backend.label for backend in _labels(pool, "_revision")] == [
        "plan_1_revision",
        "plan_2_revision",
    ]


def test_a_corrected_draft_whose_review_lost_its_judge_is_left_out(
    tmp_path, monkeypatch
):
    _fault(monkeypatch, {"plan_2_corrected_judge": _lost})
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        files=_OTHER_FILE,
        draft_edit={"plan_2": lambda p: (_cite_own_file(p), _name_other_file(p))},
        correct={"plan_2": _reply(_payload("plan_2"))},
    )

    # The corrected draft's own review decides; it is never counted as reviewed.
    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert report["selected_id"] == "plan_1"
    row = _rows(report)["plan_2"]
    assert row["correction"]["status"] == "corrected"
    marker = row["excluded_from_comparison"]
    assert (marker["role"], marker["loss"], marker["ruled_against"]) == (
        "judge",
        "judge_infrastructure_failure",
        False,
    )
    assert marker["verdict_ref"] in row["verdict_refs"]
    assert marker["verdict_ref"] not in row["correction"]["pre_correction_verdict_refs"]
    assert report["left_out"] == ["plan_2"]
    assert not _labels(pool, "_revision")


def test_the_workflow_page_states_which_drafts_enter_the_comparison():
    page = " ".join(
        (Path(plan.__file__).resolve().parents[1] / "docs/workflows/plan.md")
        .read_text(encoding="utf-8")
        .split()
    )
    for words in (
        "Only a draft whose latest Critic and latest Judge verdicts (after its "
        "correction, when it had one) are both rulings enters the comparison",
        "`excluded_from_comparison`",
        "the report lists it under `left_out`, and so does `comparison.left_out` "
        "when the comparison ran",
        "on a report written before this rule their absence proves nothing",
        "A left-out draft is never selected or merged into a synthesis, and never "
        "corrected or revised after it is left out",
        "Only a loss the outcome table files as unjudged or as a budget stop "
        "names the run",
        "a plan published beside a left-out draft stands on its own complete "
        "Critic and Judge reviews",
        "still refuses the whole comparison",
        "A draft left out of the comparison without a review ruling does not "
        "stop the revision of the drafts that were compared",
        "unless a draft left out of the comparison without a review ruling, and "
        "with no ruling against it, names the run",
        "the comparison reviewer selected nothing and every draft left out of the "
        "comparison had a ruling against it",
        '"; left out of the comparison without a review ruling: "',
    ):
        assert words in page, words


@pytest.mark.parametrize("shape", ["merged_plan", "drafts"])
def test_the_revision_allowance_zero_keeps_todays_competition_exactly(
    tmp_path, monkeypatch, shape
):
    if shape == "merged_plan":
        _send_back(monkeypatch, ["synthesis_judge"])
        kwargs = {
            "synthesis": True,
            "revise": {"synthesis": _reply(_split("combined"))},
        }
        status = "candidate_revision_required"
    else:
        _abstain(monkeypatch)
        _send_back(monkeypatch, _DRAFT_JUDGES)
        kwargs = {"revise": {name: _reply(_split(name)) for name in _DRAFTS}}
        status = "plan_competition_inconclusive"
    pool, _, _, _, outcome, report = _run(
        tmp_path / "off", options={"max_plan_revisions": 0}, **kwargs
    )
    on_pool, _, _, _, _, on_report = _run(tmp_path / "on", **kwargs)

    assert not _labels(pool, "_revision")
    assert outcome.status == report["status"] == status
    assert report["reason"] == outcome.reason
    if shape == "drafts":
        assert outcome.reason == "comparison selected no acceptable plan"
    else:
        # The merged plan's own ruling, with nothing appended.
        assert outcome.reason == (
            on_report["synthesis"]["revision"]["pre_revision_reason"]
        )
        assert "revision" not in report["synthesis"]
    assert "revision" not in report
    assert all("revision" not in row for row in report["candidates"])
    assert report["budget_shares"] == competition._competition_shares(3, 1)
    # With the allowance on, the same competition runs the same calls up to
    # the revision and adds only the revision's record on top.
    invoked, on_invoked = _invoked(pool), _invoked(on_pool)
    first = next(
        index for index, label in enumerate(on_invoked) if label.endswith("_revision")
    )
    assert on_invoked[:first] == invoked
    assert set(on_report) - set(report) == {"revision"}
    assert set(report) <= set(on_report)
    assert on_report["budget_shares"] == report["budget_shares"]


@pytest.mark.parametrize("allowance", [-1, 2, True, 1.0])
def test_the_revision_allowance_is_zero_or_one(tmp_path, allowance):
    with pytest.raises(ValueError, match="max_plan_revisions"):
        _run(tmp_path, options={"max_plan_revisions": allowance})


def test_the_revised_plan_rule_set_verdict_names_the_sent_back_candidate(
    tmp_path, monkeypatch
):
    _abstain(monkeypatch)
    _send_back(monkeypatch, _DRAFT_JUDGES)
    _, _, corpus, _, outcome, report = _run(
        tmp_path, revise={"plan_1": _reply(_split("plan_1"))}
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    row = _rows(report)["plan_1"]
    entry = row["revision"]

    def named(refs):
        return [
            str(verdict.artifacts["pre_revision_candidate"])
            for verdict in (
                corpus.get_record(ref, as_type=competition.Verdict) for ref in refs
            )
            if "pre_revision_candidate" in verdict.artifacts
        ]

    assert named(row["verdict_refs"]) == [entry["pre_revision_ref"]]
    assert named(entry["pre_revision_verdict_refs"]) == []
    assert entry["pre_revision_ref"] != row["candidate_ref"]


def _revision_case(monkeypatch, case, *, last=False):
    """Send the merged plan back (``merged_plan``), or every draft while the
    comparison abstains (``drafts``). Returns the candidate whose revision the
    test watches and the run's options: the merged plan, the first draft in
    the revision order, or with ``last`` the last one."""

    if case == "merged_plan":
        _send_back(monkeypatch, ["synthesis_judge"])
        return "synthesis", {"synthesis": True}
    _abstain(monkeypatch)
    _send_back(monkeypatch, _DRAFT_JUDGES)
    return ("plan_3" if last else "plan_1"), {}


def _owner_row(report, target):
    return report["synthesis"] if target == "synthesis" else _rows(report)[target]


def _same_plan(target):
    # The plan the revision was sent, as its reply: an unchanged revision.
    return _payload("combined" if target == "synthesis" else target)


def _priced(cost):
    # The same result at another price, its pricing evidence included.
    def fault(result):
        (segment,) = result.pricing_evidence.segments
        return replace(
            result,
            usage=replace(result.usage, cost_usd=cost),
            pricing_evidence=replace(
                result.pricing_evidence, segments=(replace(segment, cost_usd=cost),)
            ),
        )

    return fault


def _unaccounted(result):
    # A result whose cost the backend could not account for.
    return replace(
        result,
        completeness=replace(COMPLETE, cost_complete=False),
        pricing_evidence=replace(result.pricing_evidence, complete=False),
    )


def _denied(_invocation):
    from assay import BudgetExhausted

    return "", 0.0, COMPLETE, BudgetExhausted(message="role allowance spent")


def test_the_revision_prompt_carries_both_reviewers_findings_without_tools(
    tmp_path, monkeypatch
):
    # Distinct actions: the renderer would merge findings that share one key.
    _send_back(monkeypatch, ["synthesis_critic"], action="split the one slice")
    _send_back(monkeypatch, ["synthesis_judge"])
    pool, _, corpus, _, outcome, report = _run(
        tmp_path, synthesis=True, revise={"synthesis": _reply(_split("combined"))}
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    (lease,) = _labels(pool, "synthesis_revision")
    assert lease.role == "plan_planner" and lease.toolset is None
    (call,) = lease.invocations
    assert call.tools is None and call.response_schema is not None
    assert call.system == competition._planner_system_prompt(lease)
    words = " ".join(call.user.split())
    assert " ".join(competition._REVISION_GUIDANCE.split()) in words
    # Both reviewers' findings, the Critic's first, under the one header.
    assert [finding["id"] for finding in _prompt_findings(call.user)] == [
        "synthesis_critic_0",
        "synthesis_judge_0",
    ]
    assert words.count("### Critic findings to address:") == 1
    entry = report["synthesis"]["revision"]
    assert entry["pre_revision_decisions"] == {"critic": "revise", "judge": "revise"}
    assert [(sent["id"], sent["role"]) for sent in entry["findings_sent"]] == [
        ("synthesis_critic_0", "critic"),
        ("synthesis_judge_0", "judge"),
    ]
    assert "findings_left_out" not in entry
    # The competition's own rule-set verdict is not sent.
    (rule_set,) = [
        verdict
        for verdict in (
            corpus.get_record(ref, as_type=competition.Verdict)
            for ref in entry["pre_revision_verdict_refs"]
        )
        if verdict.rubric == "competition_candidate"
    ]
    assert not [finding for finding in rule_set.findings if finding.id in call.user]
    assert "competition_candidate" not in call.user


@pytest.mark.parametrize("case", ["merged_plan", "drafts"])
def test_the_revised_plan_review_sees_nothing_of_the_first(tmp_path, monkeypatch, case):
    if case == "merged_plan":
        _send_back(monkeypatch, ["synthesis_critic"], action="split the one slice")
    target, kwargs = _revision_case(monkeypatch, case)
    if case == "drafts":
        # This draft's adapter consulted the opt-in: its first reviewers get
        # draft notes.
        kwargs = {"finalize": {"plan_1": "lost"}}
    pool, _, _, _, outcome, report = _run(
        tmp_path, revise={target: _reply(_split(target))}, **kwargs
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    entry = _owner_row(report, target)["revision"]
    first = [sent["id"] for sent in entry["findings_sent"]]
    assert first
    reviewers = [
        *_labels(pool, f"{target}_revised_critic"),
        *_labels(pool, f"{target}_revised_judge"),
    ]
    assert len(reviewers) == 2 and all(backend.invocations for backend in reviewers)
    for backend in reviewers:
        for invocation in backend.invocations:
            text = invocation.system + invocation.user
            assert not [found for found in first if found in text]
            # Nor the first reviewers' reasoning.
            assert "asks for a revision" not in text
            assert PLANNER_DRAFT_NOTES_FIELD not in text
            assert "one revision of an earlier plan" not in text
    if case == "drafts":
        (critic,) = _labels(pool, "plan_1_critic")
        assert PLANNER_DRAFT_NOTES_FIELD in critic.invocations[0].user


@pytest.mark.parametrize(
    "ledger", ["caps_the_call", "caps_the_review_and_skips", "nothing_left"]
)
def test_the_revisions_are_paid_from_what_the_post_comparison_share_left(
    tmp_path, monkeypatch, ledger
):
    if ledger == "caps_the_call":
        # The merged plan's review takes 1.4 of the 2.25 USD share.
        _send_back(monkeypatch, ["synthesis_judge"])
        _fault(
            monkeypatch,
            {"synthesis_critic": _priced(0.7), "synthesis_judge": _priced(0.7)},
        )
        pool, _, _, _, outcome, report = _run(
            tmp_path,
            synthesis=True,
            revise={"synthesis": _reply(_split("combined"), cost=0.1)},
        )

        assert outcome.accepted, (outcome.status, outcome.reason, report)
        entry = report["synthesis"]["revision"]
        left = report["revision"]["ledger_usd_at_start"]
        assert left == pytest.approx(0.85)
        # min(draft cap 1.0, 0.85 left), then min(review cap 1.0, 0.75 left).
        assert entry["cap_usd"] == pytest.approx(left)
        (lease,) = _labels(pool, "synthesis_revision")
        assert lease.invocations[0].budget_usd == pytest.approx(left)
        assert entry["review_cap_usd"] == pytest.approx(0.75)
        # The revised Critic is invoked within the review cap.
        (critic,) = _labels(pool, "synthesis_revised_critic")
        assert critic.invocations
        assert all(
            invocation.budget_usd <= 0.75 + 1e-9 for invocation in critic.invocations
        )
        return
    if ledger == "nothing_left":
        # Without corrections the merged plan's review spends the whole 30%
        # share (two 1.5 USD calls of a 10 USD budget).
        _send_back(monkeypatch, ["synthesis_judge"])
        pool, _, corpus, spec, outcome, report = _run(
            tmp_path,
            synthesis=True,
            exhaust=True,
            options={"max_draft_corrections": 0},
            revise={"synthesis": lambda _invocation: pytest.fail("nothing is left")},
        )

        assert not _labels(pool, "_revision")
        entry = report["synthesis"]["revision"]
        assert entry["status"] == "budget_exhausted" and entry["cost_usd"] == 0
        assert "entered" not in entry
        assert report["revision"]["ledger_usd_at_start"] == 0
        assert not outcome.accepted and corpus.latest_spec() == spec
        assert outcome.status == "candidate_revision_required"
        assert outcome.reason.endswith("; its revision ended budget_exhausted")
        return
    # plan_1 comes back unchanged at 0.9 USD; plan_2's changed reply costs 0.6
    # and leaves 0.75 USD for its review; plan_3 would need 0.9 again.
    _abstain(monkeypatch)
    _send_back(monkeypatch, [*_DRAFT_JUDGES, "plan_2_revised_judge"])
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        revise={
            "plan_1": _reply(_payload("plan_1"), cost=0.9),
            "plan_2": _reply(_split("plan_2"), cost=0.6),
            "plan_3": lambda _invocation: pytest.fail("plan_3 cannot be paid"),
        },
    )

    rows = _rows(report)
    assert report["revision"]["ledger_usd_at_start"] == pytest.approx(2.25)
    first, second = rows["plan_1"]["revision"], rows["plan_2"]["revision"]
    assert first["status"] == "unchanged" and first["cap_usd"] == pytest.approx(1.0)
    (lease,) = _labels(pool, "plan_1_revision")
    assert lease.invocations[0].budget_usd == pytest.approx(1.0)
    assert second["cap_usd"] == pytest.approx(1.0)
    assert second["review_cap_usd"] == pytest.approx(0.75)
    for backend in _labels(pool, "plan_2_revised_critic"):
        assert all(
            invocation.budget_usd <= 0.75 + 1e-9 for invocation in backend.invocations
        )
    third = rows["plan_3"]["revision"]
    assert third["status"] == "skipped"
    assert third["reason"].startswith("the post-comparison share has ")
    assert third["reason"].endswith(" USD left, below an earlier revision's 0.9 USD")
    assert report["revision"]["skipped"] == ["plan_3"]
    assert not _labels(pool, "plan_3_revision")
    assert outcome.status == "plan_competition_inconclusive"
    assert outcome.reason.endswith(
        "; revisions ended: plan_1 unchanged, plan_2 candidate_revision_required, "
        "plan_3 skipped"
    )
    assert report["revision"]["cost_usd"] == pytest.approx(0.9 + 0.6 + 0.02)


_STOPS = {
    "call_overrun": (
        "budget_exhausted",
        "the plan revision exceeded its budget allowance",
    ),
    "unknown_usage": (
        "budget_accounting_incomplete",
        "the plan revision lacks complete execution evidence",
    ),
    "review_overrun": (
        "budget_exhausted",
        "the revised candidate's review exceeded its budget allowance",
    ),
    "review_unaccounted": (
        "budget_accounting_incomplete",
        "the revised candidate's review lacks complete execution evidence",
    ),
}


@pytest.mark.parametrize("case", ["merged_plan", "drafts"])
@pytest.mark.parametrize("stop", list(_STOPS))
def test_a_revision_overrun_or_incomplete_accounting_stops_the_competition(
    tmp_path, monkeypatch, case, stop
):
    target, kwargs = _revision_case(monkeypatch, case)
    reply = _reply(_split(target))
    if stop == "call_overrun":
        reply = _reply(_split(target), cost=1.5)
    elif stop == "unknown_usage":
        reply = _reply(_split(target), complete=replace(COMPLETE, cost_complete=False))
    elif stop == "review_overrun":
        _fault(monkeypatch, {f"{target}_revised_judge": _priced(1.5)})
    else:
        _fault(monkeypatch, {f"{target}_revised_judge": _unaccounted})
    pool, _, corpus, spec, outcome, report = _run(
        tmp_path, revise={target: reply}, **kwargs
    )

    assert (outcome.status, outcome.reason) == _STOPS[stop]
    assert (report["status"], report["reason"]) == _STOPS[stop]
    assert not outcome.accepted and corpus.latest_spec() == spec
    # The stop ends the round: no later draft is revised.
    assert [backend.label for backend in _labels(pool, "_revision")] == [
        f"{target}_revision"
    ]
    row = _owner_row(report, target)
    entry = row["revision"]
    if stop in {"call_overrun", "unknown_usage"}:
        assert entry["status"] == (
            "budget_exhausted" if stop == "call_overrun" else "accounting_incomplete"
        )
        assert not _labels(pool, f"{target}_revised_critic")
        assert row["candidate_ref"] == entry["pre_revision_ref"]
        return
    # The paid review is on the row and the entry before the stop.
    assert entry["status"] == (
        "budget_exhausted" if stop == "review_overrun" else "accounting_incomplete"
    )
    assert entry["review_cost_usd"] > 0
    assert entry["revised_reason"]
    assert row["status"] == entry["revised_status"]
    assert row["candidate_ref"] != entry["pre_revision_ref"]
    assert row["verdict_refs"]
    assert set(row["verdict_refs"]).isdisjoint(entry["pre_revision_verdict_refs"])


_ENDS = {
    "no_reply": lambda _target: _transport_error,
    "budget_exhausted": lambda _target: _denied,
    "invalid_reply": lambda _target: _reply("not JSON"),
    "unchanged": lambda target: _reply(_same_plan(target)),
    "no_findings": lambda _target: lambda _invocation: pytest.fail("nothing to send"),
}


@pytest.mark.parametrize("case", ["merged_plan", "drafts"])
@pytest.mark.parametrize("end", list(_ENDS))
def test_a_revision_that_fails_repeats_or_has_nothing_to_address_keeps_the_ruling(
    tmp_path, monkeypatch, case, end
):
    targets = ["synthesis"] if case == "merged_plan" else list(_DRAFTS)
    if end == "no_findings":
        # The Judges send the plans back without a single finding.
        if case == "drafts":
            _abstain(monkeypatch)
        labels = ["synthesis_judge"] if case == "merged_plan" else _DRAFT_JUDGES
        _send_back(monkeypatch, dict.fromkeys(labels, ()))
        kwargs = {"synthesis": True} if case == "merged_plan" else {}
    else:
        _, kwargs = _revision_case(monkeypatch, case)
    pool, _, corpus, spec, outcome, report = _run(
        tmp_path,
        revise={target: _ENDS[end](target) for target in targets},
        **kwargs,
    )

    assert not outcome.accepted and corpus.latest_spec() == spec
    assert (report["status"], report["reason"]) == (outcome.status, outcome.reason)
    # No revised plan was reviewed.
    assert not _labels(pool, "_revised_critic")
    assert len(_labels(pool, "_revision")) == (
        0 if end == "no_findings" else len(targets)
    )
    for target in targets:
        entry = _owner_row(report, target)["revision"]
        assert entry["status"] == end
        if end == "invalid_reply":
            assert entry["reason"]
        if end in {"unchanged", "invalid_reply"}:
            assert entry["reply_ref"]
    if case == "merged_plan":
        assert outcome.status == "candidate_revision_required"
        assert outcome.reason.endswith(f"; its revision ended {end}")
    else:
        assert outcome.status == "plan_competition_inconclusive"
        assert outcome.reason == (
            "comparison selected no acceptable plan; revisions ended: "
            + ", ".join(f"{target} {end}" for target in targets)
        )


class _LateCancel(threading.Event):
    """A cancel request that reads unset until it is armed, then set from its
    ``reads``-th read on."""

    def __init__(self, reads):
        super().__init__()
        self.reads, self.count = reads, None

    def arm(self):
        self.count = 0

    def is_set(self):
        if self.count is not None:
            self.count += 1
            if self.count >= self.reads:
                self.set()
        return super().is_set()


_BEFORE_CALL = "cancelled before the plan revision call"
_DURING_CALL = "cancelled during the plan revision"
_WINDOWS = {
    "at_the_lease": ("cancelled", _BEFORE_CALL),
    "after_the_lease": ("cancelled", _BEFORE_CALL),
    "before_transport": ("cancelled", _DURING_CALL),
    "during_the_call_no_reply": ("cancelled", _DURING_CALL),
    "during_the_call_unchanged": ("cancelled", _DURING_CALL),
    "during_the_call_unreadable": ("cancelled", _DURING_CALL),
    "during_the_call_changed": ("cancelled", _DURING_CALL),
    "before_the_review": ("cancelled", _DURING_CALL),
    "at_a_revised_reviewer_lease": (
        "cancelled",
        "cancelled before constructing another reviewer",
    ),
    "during_the_revised_review": (
        "cancelled",
        "cancelled during the revised candidate's review",
    ),
    "a_raising_call": (
        "budget_accounting_incomplete",
        "the plan revision lacks complete execution evidence",
    ),
}


@pytest.mark.parametrize("case", ["merged_plan", "drafts"])
@pytest.mark.parametrize("window", list(_WINDOWS))
def test_cancellation_around_the_revision(tmp_path, monkeypatch, case, window):
    # In the drafts' case the last draft in the revision order is watched: no
    # later lease could raise the cancellation for it.
    target, kwargs = _revision_case(monkeypatch, case, last=True)
    judge_ids = f"{target}_judge_"
    earlier = 0 if case == "merged_plan" else 2
    if window in {"before_the_review", "at_a_revised_reviewer_lease"}:
        # Armed as the changed reply decodes: unset where the call's end is
        # checked, set at the check before the review (the second read) or at
        # the revised Critic's lease (the third).
        event = _LateCancel(3 if window == "at_a_revised_reviewer_lease" else 2)
    else:
        event = threading.Event()
    reply = _reply(_split(target))
    cancel_at = None
    if window == "at_the_lease":
        composed = plan.compose_planner_guidance
        seen = []

        def compose(product_guidance):
            if competition._REVISION_GUIDANCE in (product_guidance or ""):
                seen.append(product_guidance)
                if len(seen) > earlier:
                    event.set()
            return composed(product_guidance)

        monkeypatch.setattr(plan, "compose_planner_guidance", compose)
    elif window == "after_the_lease":
        render = competition.render_candidate_correction_prompt

        def rendered(spec, dag, findings, *args, **kwargs):
            if findings[0].id.startswith(judge_ids):
                event.set()
            return render(spec, dag, findings, *args, **kwargs)

        monkeypatch.setattr(competition, "render_candidate_correction_prompt", rendered)
    elif window == "before_transport":
        listed = competition._findings_in_prompt

        def in_prompt(user, findings):
            if findings[0].id.startswith(judge_ids):
                event.set()
            return listed(user, findings)

        monkeypatch.setattr(competition, "_findings_in_prompt", in_prompt)
    elif window.startswith("during_the_call"):
        cancel_at = f"{target}_revision"
        reply = {
            "during_the_call_no_reply": _transport_error,
            "during_the_call_unchanged": _reply(_same_plan(target)),
            "during_the_call_unreadable": _reply("not JSON"),
            "during_the_call_changed": _reply(_split(target)),
        }[window]
    elif window in {"before_the_review", "at_a_revised_reviewer_lease"}:
        # The competition imports its decoder when it runs.
        from crucible.workflows import _plan_selection

        decode = _plan_selection._decode_authored_dag
        changed = json.dumps(_split(target)).encode("utf-8")

        def decoded(data, *args, **kwargs):
            found = decode(data, *args, **kwargs)
            if data == changed:
                event.arm()
            return found

        monkeypatch.setattr(_plan_selection, "_decode_authored_dag", decoded)
    elif window == "during_the_revised_review":
        cancel_at = f"{target}_revised_judge"
    else:

        def raising(_invocation):
            event.set()
            raise RuntimeError("the connection dropped")

        reply = raising
    revise = {target: reply}
    if case == "drafts":
        # The earlier drafts come back unchanged and end without a review.
        revise.update({name: _reply(_same_plan(name)) for name in ("plan_1", "plan_2")})
    pool, _, corpus, spec, outcome, report = _run(
        tmp_path, revise=revise, cancel_event=event, cancel_at=cancel_at, **kwargs
    )

    assert (outcome.status, outcome.reason) == _WINDOWS[window], report.get(
        "revision"
    )
    assert (report["status"], report["reason"]) == _WINDOWS[window]
    assert not outcome.accepted and corpus.latest_spec() == spec
    row = _owner_row(report, target)
    entry = row["revision"]
    # Never left reading revised without its review.
    assert entry["status"] == "cancelled"
    if case == "drafts":
        rows = _rows(report)
        assert [rows[name]["revision"]["status"] for name in ("plan_1", "plan_2")] == [
            "unchanged",
            "unchanged",
        ]
    leases = _labels(pool, f"{target}_revision")
    if window == "at_the_lease":
        assert not leases
    elif window in {"after_the_lease", "before_transport"}:
        # No call reached the provider.
        (lease,) = leases
        assert not lease.invocations
    if window in {
        "during_the_call_unchanged",
        "during_the_call_changed",
        "before_the_review",
        "at_a_revised_reviewer_lease",
    }:
        # A reply that came back under cancellation is still kept and decoded.
        assert entry["reply_ref"] and entry["shape_after"]
    if window == "during_the_call_unreadable":
        assert entry["reply_ref"] and "shape_after" not in entry
    if window == "during_the_revised_review":
        assert entry["revised_status"]
        assert row["candidate_ref"] != entry["pre_revision_ref"]
        assert set(row["verdict_refs"]).isdisjoint(entry["pre_revision_verdict_refs"])
    else:
        assert not _reviewed(pool, f"{target}_revised")
        assert "revised_status" not in entry
        assert row["candidate_ref"] == entry["pre_revision_ref"]


def test_a_revised_plan_rejected_by_a_gate_gets_no_correction(tmp_path, monkeypatch):
    _send_back(monkeypatch, ["synthesis_judge"])
    # The restructured plan fails a gate whose finding the correction grant
    # covers, so only the rule against correcting a revised plan prevents one.
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        synthesis=True,
        options={"candidate_validator": _loose_validator()},
        revise={"synthesis": _reply(_payload("combined", _loosely, _add_later_slice))},
    )

    assert not outcome.accepted
    assert outcome.status in _GATE_STATUSES, (outcome.status, outcome.reason)
    assert outcome.reason.endswith("(after the synthesis's one revision)")
    entry = report["synthesis"]["revision"]
    assert entry["status"] == "reviewed"
    assert entry["revised_status"] in _GATE_STATUSES
    assert not _labels(pool, "_correction")
    assert "correction" not in report["synthesis"]
    assert report["correction_count"] == 0 and report["corrections_admitted"] == 0


def _out_of_budget(result):
    # The ledger's typed denial of a reviewer call: no reply.
    from assay import BudgetExhausted

    return replace(
        _lost(result),
        error=BudgetExhausted(spent_usd=0.01, limit_usd=0.01, message="ceiling"),
    )


@pytest.mark.parametrize("case", ["merged_plan", "drafts"])
@pytest.mark.parametrize(
    "loss", ["lost_judge", "lost_critic", "inconclusive", "judge_denied_by_budget"]
)
def test_a_lost_reviewer_of_a_revised_plan_does_not_rename_the_ruling(
    tmp_path, monkeypatch, case, loss
):
    from crucible.workflows import _outcome

    target, kwargs = _revision_case(monkeypatch, case)
    label = f"{target}_revised_" + ("critic" if loss == "lost_critic" else "judge")
    if loss == "inconclusive":
        _send_back(monkeypatch, [label], decision="inconclusive")
    elif loss == "judge_denied_by_budget":
        _fault(monkeypatch, {label: _out_of_budget})
    else:
        _fault(monkeypatch, {label: _lost})
    _, _, corpus, spec, outcome, report = _run(
        tmp_path, revise={target: _reply(_split(target))}, **kwargs
    )

    assert not outcome.accepted and corpus.latest_spec() == spec
    assert (report["status"], report["reason"]) == (outcome.status, outcome.reason)
    row = _owner_row(report, target)
    entry = row["revision"]
    revised = entry["revised_status"]
    assert entry["status"] == "reviewed"
    assert competition._no_ruling(revised), revised
    if loss == "judge_denied_by_budget":
        # The review's own budget stop, not an unjudged end.
        assert revised == "budget_exhausted"
        assert _outcome.classify_terminal_status(revised) not in (
            _outcome.UNJUDGED_TERMINAL_CLASSES
        )
    # The row carries the revised review's refs and status.
    assert row["status"] == revised
    assert row["candidate_ref"] != entry["pre_revision_ref"]
    assert set(row["verdict_refs"]).isdisjoint(entry["pre_revision_verdict_refs"])
    if case == "merged_plan":
        assert outcome.status == "candidate_revision_required", outcome.reason
        assert _outcome.classify_terminal_status(outcome.status).value == (
            "contract_error"
        )
        assert outcome.reason.endswith(f"; its revision's review ended {revised}")
        # The diagnostic candidate is the merged plan that was sent back.
        assert outcome.candidate_dag == _dag("combined")
    else:
        assert outcome.status == "plan_competition_inconclusive", outcome.reason
        assert outcome.reason == (
            "comparison selected no acceptable plan; revisions ended: "
            f"plan_1 {revised}, plan_2 unchanged, plan_3 unchanged"
        )


def test_a_revised_review_that_fails_cleanup_keeps_its_cost_on_the_round(
    tmp_path, monkeypatch
):
    from crucible.workflows._backends import BackendCleanupError

    _send_back(monkeypatch, ["synthesis_judge"])
    real_close = Backend.close

    def close(self):
        if self.label == "synthesis_revised_critic":
            self.pool.close_attempts[self.label] = 1
            raise RuntimeError("retained provider cleanup")
        return real_close(self)

    monkeypatch.setattr(Backend, "close", close)
    with pytest.raises(BackendCleanupError):
        _run(
            tmp_path,
            synthesis=True,
            revise={"synthesis": _reply(_split("combined"))},
        )

    report = _saved_report(tmp_path)
    assert report["status"] == "cleanup_failed", report
    entry = report["synthesis"]["revision"]
    # Never left reading revised: the review ended on a lease that keeps its
    # provider, and what it paid joins the round's total.
    assert entry["status"] == "accounting_incomplete"
    assert entry["cost_usd"] == pytest.approx(0.02)
    assert entry["review_cost_usd"] == pytest.approx(0.02)
    assert report["revision"]["cost_usd"] == pytest.approx(0.04)


def test_a_severity_the_policy_does_not_weigh_counts_one(tmp_path, monkeypatch):
    from assay.types.policy import PlanPolicy

    # The policy weighs Critical alone; Medium and Low count 1.0 each.
    spec = _spec
    monkeypatch.setitem(
        globals(),
        "_spec",
        lambda: replace(
            spec(),
            plan_policy=PlanPolicy(judge_veto_severity_weights=(("Critical", 10.0),)),
        ),
    )
    _abstain(monkeypatch)
    _send_back(
        monkeypatch,
        {
            "plan_1_judge": ("Medium", "Low"),
            "plan_2_judge": ("Medium",),
            "plan_3_judge": ("Low",),
        },
    )
    pool, _, _, _, outcome, report = _run(
        tmp_path, revise={name: _reply(_split(name)) for name in _DRAFTS}
    )

    assert outcome.accepted, (outcome.status, outcome.reason, report)
    assert report["revision"]["order"] == [
        {"id": "plan_2", "weight": 1.0},
        {"id": "plan_3", "weight": 1.0},
        {"id": "plan_1", "weight": 2.0},
    ]
    assert report["revision"]["accepted_id"] == "plan_2"
    assert report["revision"]["skipped"] == ["plan_3", "plan_1"]
    assert [backend.label for backend in _labels(pool, "_revision")] == [
        "plan_2_revision"
    ]


def test_an_empty_post_comparison_share_skips_every_draft_revision(
    tmp_path, monkeypatch
):
    _abstain(monkeypatch)
    _send_back(monkeypatch, _DRAFT_JUDGES)
    shares = competition._competition_shares
    monkeypatch.setattr(
        competition,
        "_competition_shares",
        lambda *args: {**shares(*args), "synthesis_review": 0.0},
    )
    pool, _, _, _, outcome, report = _run(
        tmp_path,
        revise={
            name: lambda _invocation: pytest.fail("nothing is left")
            for name in _DRAFTS
        },
    )

    # Recorded, with no call: a draft is revised only while something is left.
    assert not _labels(pool, "_revision")
    assert report["revision"]["ledger_usd_at_start"] == 0
    assert report["revision"]["attempted"] == []
    assert report["revision"]["skipped"] == list(_DRAFTS)
    for row in report["candidates"]:
        assert row["revision"] == {
            "status": "skipped",
            "trigger": "no_draft_accepted",
            "weight": 3.0,
            "reason": "the post-comparison share has nothing left",
        }
    assert (outcome.status, outcome.reason) == (
        "plan_competition_inconclusive",
        "comparison selected no acceptable plan; revisions ended: "
        "plan_1 skipped, plan_2 skipped, plan_3 skipped",
    )


def test_drafts_all_sent_back_are_revised_after_a_comparison_with_no_verdict(
    tmp_path, monkeypatch
):
    # Every compared draft was refused: a ruling, although the comparison call
    # gave no verdict.
    _send_back(
        monkeypatch,
        [*_DRAFT_JUDGES, *(f"{name}_revised_judge" for name in _DRAFTS)],
    )
    _fault(monkeypatch, {"comparison": _lost})
    pool, _, _, _, outcome, report = _run(
        tmp_path, revise={name: _reply(_split(name)) for name in _DRAFTS}
    )

    error = report["comparison"]["error"]
    assert error
    assert len(_labels(pool, "_revision")) == 3
    assert (outcome.status, outcome.reason) == (
        "plan_competition_inconclusive",
        error
        + "; revisions ended: plan_1 candidate_revision_required, "
        "plan_2 candidate_revision_required, plan_3 candidate_revision_required",
    )
    assert (report["status"], report["reason"]) == (outcome.status, outcome.reason)


def test_the_workflow_page_states_when_a_plan_is_revised_and_how_it_is_paid():
    page = " ".join(
        (Path(plan.__file__).resolve().parents[1] / "docs/workflows/plan.md")
        .read_text(encoding="utf-8")
        .split()
    )
    for words in (
        # One more adjudication for a revised plan.
        "Each draft receives one fixed-candidate adjudication; a draft or merged "
        "plan revised at the end (below) receives one more.",
        # What pays for it.
        "A revision after the comparison is paid from what the synthesis-review "
        "share has left after the comparison.",
        "can also make one revision call and one review per sent-back draft, or "
        "one revision call and one review for the merged plan",
        # The four extended sentences.
        "an overrun of a synthesis correction ends the competition "
        "`budget_exhausted`; an overrun of a plan revision or of its review ends "
        "the competition `budget_exhausted`.",
        "names how the correction ended, unless a plan revision after it (below) "
        "is accepted; a revision that publishes nothing adds how it ended to that "
        "reason.",
        "a cancel request seen around a plan revision, from its lease to the end "
        "of its review, also ends the competition `cancelled`",
        "not `budget_exhausted`, unless a revised draft is then accepted; when "
        "none is, the reason gains how each revision ended.",
        "or its own reviewers (after its revision, when it had one)",
        # When a plan is revised, and in which order.
        "A competition that would otherwise end with no plan because the "
        "reviewers sent every plan back gets a plan revision",
        "It runs only after the comparison call was made and no typed stop fired.",
        "and a merged plan, if one was reviewed, was rejected by its reviewers or "
        "a deterministic gate",
        "lightest findings first, until a revised draft is accepted",
        "a tie keeps the order of the requests",
        "No revision runs for a sent-back draft beside an accepted one, after a "
        "typed stop, or when a lost call names the run",
        # What the reviser is sent, and the fresh review.
        "A revision is one call without tools on a fresh exclusive text lease of "
        "the planner route",
        "every finding of that plan's last Critic and Judge verdicts, the "
        "Critic's first",
        "fresh Critic and Judge sessions that see nothing of the first review or "
        "of the revision",
        "`pre_revision_candidate`",
        "A revised plan is never revised or corrected again, also when a "
        "deterministic gate rejects it.",
        # The ledger and the start rule.
        "Each revision call and each revised review is paid from what the "
        "synthesis-review share has left after the comparison",
        "A later draft is revised only while the remainder is above zero and "
        "holds what each earlier revision cost",
        # How the run ends.
        "independent plans compared; a revised candidate passed all gates",
        "(after the synthesis's one revision)",
        "; revisions ended: ",
        # The three rules that differ from the synthesis correction.
        "A typed budget denial of the revision call reads `budget_exhausted` on "
        "the entry and keeps the ruling; it does not end the competition "
        "`budget_exhausted`.",
        "A revised plan's review that ends without a ruling (a lost or "
        "inconclusive Critic or Judge, or the review's own budget stop) keeps the "
        "sent-back plan's ruling in both cases",
        '"cancelled before the plan revision call"',
        '"cancelled during the plan revision"',
        '"cancelled before constructing another reviewer"',
        "\"cancelled during the revised candidate's review\"",
        "also when a cancel request was seen (the entry then reads `cancelled`)",
        # The record and the switch.
        "Rows stay one per draft and are updated in place",
        "A revision is not a correction: `budget_shares`, `correction_count` and "
        "`corrections_admitted` do not change.",
        "`max_plan_revisions` (0 or 1, default 1); with 0 the competition, its "
        "shares and its record are as without revisions.",
        "single-track planning and `--review-candidate` never revise",
    ):
        assert words in page, words
