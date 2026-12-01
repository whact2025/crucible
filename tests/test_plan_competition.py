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
    ):
        self.correct = correct or {}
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
            _finalize(self.pool.finalize.get(self.label), opt_in, text)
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
            stop_reason="end_turn",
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

    # A cut reply that reports "length" keeps today's max-turns outcome.
    assert (result.error is None) is (finish_reason is None)
    assert result.final_message == text
    assert len(sent) == 3
    assert record["natural_end_kept"] is False
    assert record["natural_end_unwrapped"] is False
    assert len(record["forced_calls"]) == 1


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
    pool, _, corpus, _, outcome, report = _synthesis_run(
        tmp_path, reply=_reply(_payload("combined"))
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
