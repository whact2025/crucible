# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Re-ask of a review reply cut at the output limit, on every model.

On the OpenAI-compatible backend a review of any family whose reply ended with
``finish_reason=length`` gets one fresh call in its own slot. The cut text is
never parsed or accepted. A second cut ends as the same typed backend error;
outside the planning family its terminal reason names the output cut. Calls
without a cut are unchanged.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import MaxTurnsExceeded
from assay.corpus.store import Corpus

from crucible.rubrics import contract, load
from crucible.workflows import _review as review_module
from crucible.workflows._resilience import is_transport_failure_verdict
from crucible.workflows._review import (
    OUTPUT_LENGTH_EXHAUSTED_REASON,
    is_output_length_exhausted_verdict,
    output_length_cut_visible_chars,
    review,
)

from tests.test_review_response_retry import (
    _ARTIFACT,
    _PLAN_ARTIFACT,
    _Reply,
    _call_telemetry,
    _glm_sequence_backend,
    _pass_response,
    _plan_judge_context,
    _plan_judge_response,
    _plan_target_ledger_context,
    _reply_with_accounting_debt,
    _retry_manifest,
)

# A made-up model id on the OpenAI-compatible backend, other than the ids
# that had the re-ask before.
_OPEN_MODEL = "example-org/open-weight-model-1"
_EXISTING_MODEL = "nvidia/zai-org/glm-5.3"
_NEW_FEEDBACK = (
    "backend output ended with finish_reason=length before a complete "
    "structured response object; return one complete replacement object"
)
_EXISTING_FEEDBACK = (
    "backend output ended with finish_reason=length before a complete "
    "structured response object; return one concise complete replacement "
    "object without trailing padding"
)


def _cut(final: str = "cut reply", cost_usd: float = 0.10) -> _Reply:
    return _Reply(
        final,
        cost_usd,
        MaxTurnsExceeded(
            turns_used=1,
            turns_limit=1,
            message="server returned finish_reason=length",
        ),
    )


def _open_backend(*replies: _Reply, model: str = _OPEN_MODEL):
    return _glm_sequence_backend(*replies, model=model)


def test_cut_reply_on_another_model_is_reasked_once_and_never_accepted(
    tmp_path,
):
    corpus = Corpus(tmp_path / "corpus")
    private_partial = "PRIVATE_CUT_REPLY_MUST_NOT_BE_REPLAYED"
    backend = _open_backend(
        _cut(private_partial),
        _Reply(json.dumps(_pass_response()), 0.20),
    )

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        budget_usd=1.0,
        response_retry_budget=2,
    )

    assert verdict.decision == "pass"
    assert len(backend.invocations) == 2
    assert [invocation.budget_usd for invocation in backend.invocations] == [
        pytest.approx(1.0),
        pytest.approx(0.9),
    ]
    assert private_partial not in backend.invocations[1].system
    assert private_partial not in backend.invocations[1].user
    manifest = _retry_manifest(corpus, verdict)
    assert manifest["terminal_reason"] == "repaired"
    feedback = manifest["attempts"][0]["validation_error"]
    assert feedback == _NEW_FEEDBACK
    assert "concise" not in feedback and "short" not in feedback
    assert manifest["attempts"][1]["validation_error"] is None


def test_complete_object_in_a_cut_reply_is_never_accepted(tmp_path):
    """A cut reply whose text decodes as a ruling is still not a ruling."""

    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(
        _cut(json.dumps(_pass_response())),
        _cut(json.dumps(_pass_response())),
    )

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        budget_usd=1.0,
        response_retry_budget=2,
    )

    assert verdict.decision == "inconclusive"
    assert [finding.id for finding in verdict.findings] == [
        "backend_max_turns"
    ]
    assert verdict.findings[0].source == "deterministic"
    assert verdict.findings[0].category == "backend_error"
    assert len(backend.invocations) == 2
    # The verdict keeps its fail-closed typing; only the reason names the cut.
    assert is_transport_failure_verdict(verdict)
    manifest = _retry_manifest(corpus, verdict)
    assert manifest["terminal_reason"] == OUTPUT_LENGTH_EXHAUSTED_REASON
    assert manifest["attempts"][0]["validation_error"] == _NEW_FEEDBACK
    assert manifest["attempts"][1]["validation_error"] is None
    telemetry = _call_telemetry(corpus, verdict)
    assert telemetry["terminal_reason"] == "output_length_exhausted"
    assert is_output_length_exhausted_verdict(verdict, corpus=corpus)


@pytest.mark.parametrize("model", [_OPEN_MODEL, _EXISTING_MODEL])
def test_cut_without_a_retry_budget_ends_as_today(tmp_path, model):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut(), model=model)

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
    )

    assert verdict.decision == "inconclusive"
    assert len(backend.invocations) == 1
    assert "review_retry_manifest" not in verdict.artifacts
    assert _call_telemetry(corpus, verdict)["terminal_reason"] == (
        "backend_error"
    )
    assert not is_output_length_exhausted_verdict(verdict, corpus=corpus)


@pytest.mark.parametrize("model", [_OPEN_MODEL, _EXISTING_MODEL])
def test_cut_without_remaining_usd_ends_as_today(tmp_path, model):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut(cost_usd=0.10), model=model)

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        budget_usd=0.10,
        response_retry_budget=2,
    )

    assert verdict.decision == "inconclusive"
    assert len(backend.invocations) == 1
    assert _call_telemetry(corpus, verdict)["terminal_reason"] == (
        "budget_exhausted_after_deterministic_terminal"
    )
    assert not is_output_length_exhausted_verdict(verdict, corpus=corpus)


def test_existing_model_keeps_its_feedback_and_names_the_exhausted_cut(
    tmp_path,
):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut(), _cut(), model=_EXISTING_MODEL)

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        response_retry_budget=2,
    )

    assert verdict.decision == "inconclusive"
    assert len(backend.invocations) == 2
    manifest = _retry_manifest(corpus, verdict)
    assert manifest["attempts"][0]["validation_error"] == _EXISTING_FEEDBACK
    assert manifest["terminal_reason"] == "output_length_exhausted"


def test_other_backends_get_no_reask(tmp_path):
    backend = _open_backend(_cut())
    backend.name = "review-response-retry-stub"

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=Corpus(tmp_path / "corpus"),
        response_retry_budget=2,
    )

    assert verdict.decision == "inconclusive"
    assert len(backend.invocations) == 1
    assert "review_retry_manifest" not in verdict.artifacts


# --- planning reviews take the same re-ask on every model --------------------


def test_plan_judge_cut_on_another_model_is_reasked_once(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut(), _cut())

    verdict = review(
        _PLAN_ARTIFACT,
        load("plan_judge"),
        backend=backend,
        corpus=corpus,
        context=_plan_target_ledger_context(),
        response_retry_budget=2,
    )

    assert verdict.decision == "inconclusive"
    assert len(backend.invocations) == 2
    manifest = _retry_manifest(corpus, verdict)
    assert manifest["attempts"][0]["validation_error"] == _NEW_FEEDBACK
    assert manifest["attempts"][1]["validation_error"] is None
    # The planning family keeps its exhausted-cut terminal reason.
    assert manifest["terminal_reason"] == "backend_error"
    assert _call_telemetry(corpus, verdict)["terminal_reason"] == (
        "backend_error"
    )


def test_plan_judge_on_existing_model_keeps_its_reask_and_reason(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut(), _cut(), model=_EXISTING_MODEL)

    verdict = review(
        _PLAN_ARTIFACT,
        load("plan_judge"),
        backend=backend,
        corpus=corpus,
        context=_plan_target_ledger_context(),
        response_retry_budget=2,
    )

    assert verdict.decision == "inconclusive"
    assert len(backend.invocations) == 2
    manifest = _retry_manifest(corpus, verdict)
    assert manifest["attempts"][0]["validation_error"] == _EXISTING_FEEDBACK
    assert manifest["terminal_reason"] == "backend_error"


@pytest.mark.parametrize(
    "rubric_name",
    ["plan_critic", "plan_judge", "plan_selection"],
)
@pytest.mark.parametrize(
    ("model", "expected"),
    [(_OPEN_MODEL, _NEW_FEEDBACK), (_EXISTING_MODEL, _EXISTING_FEEDBACK)],
)
def test_planning_family_predicate_accepts_every_model(
    rubric_name, model, expected,
):
    assert contract(rubric_name).family == "planning"
    backend = SimpleNamespace(name="openai_compat", model=model)
    verdict = SimpleNamespace(
        decision="inconclusive",
        findings=(SimpleNamespace(
            id="backend_max_turns",
            source="deterministic",
            category="backend_error",
            evidence=(SimpleNamespace(
                excerpt="server returned finish_reason=length",
            ),),
        ),),
    )

    feedback = review_module._retryable_output_length_error(
        backend=backend,
        verdict=verdict,
        planning_review=True,
    )

    assert feedback == expected
    assert review_module._retryable_output_length_error(
        backend=backend,
        verdict=verdict,
        planning_review=False,
    ) == expected


def test_plan_review_runtime_identity_moves_for_the_widened_reask():
    assert review_module.PLAN_REVIEW_RUNTIME_ABI == (
        "crucible.plan-review-adapter-runtime.v13"
    )


# --- calls without a cut are byte for byte unchanged ------------------------


def _corpus_digest(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _requests_digest(backend) -> str:
    return hashlib.sha256(json.dumps([
        [
            invocation.system,
            invocation.user,
            invocation.max_turns,
            invocation.budget_usd,
            invocation.response_schema,
        ]
        for invocation in backend.invocations
    ], sort_keys=True).encode("utf-8")).hexdigest()


# Digests recorded on the code before this change: the same requests and the
# same records, on both models.
_NO_CUT_DIGESTS = {
    _OPEN_MODEL: (
        "a672dbf176cc3c1e040d7df292804317b88adec0fae86d86be0576a657c69207",
        "9cf1e7b34f82137cde4b2f8c7ac4a411b6c844605db6e9221d7253a4c6b6cb0b",
    ),
    _EXISTING_MODEL: (
        "6f86e8fdeefa96d541a54d1fd08fe5c274d6d6659b0d1dfd298fea71f60853ba",
        "deb5088de5eb9dba3a0ce97d35193542be40d4a932a32ceddb61e82cf363a327",
    ),
}


@pytest.mark.parametrize("model", [_OPEN_MODEL, _EXISTING_MODEL])
def test_call_without_a_cut_is_byte_for_byte_unchanged(tmp_path, model):
    root = tmp_path / "corpus"
    backend = _open_backend(
        _Reply(json.dumps(_pass_response()), 0.10),
        model=model,
    )

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=Corpus(root),
        budget_usd=1.0,
        response_retry_budget=2,
    )

    assert verdict.decision == "pass"
    assert len(backend.invocations) == 1
    observed = (_requests_digest(backend), _corpus_digest(root))
    assert observed == _NO_CUT_DIGESTS[model], observed


# --- visible size of each attempt of an exhausted cut -----------------------


def test_visible_size_is_zero_for_two_cuts_with_no_text(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut(""), _cut(""))

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        response_retry_budget=2,
    )

    assert is_output_length_exhausted_verdict(verdict, corpus=corpus)
    assert output_length_cut_visible_chars(verdict, corpus=corpus) == (0, 0)


def test_visible_size_counts_partial_text(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut("partial é"), _cut(""))

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        response_retry_budget=2,
    )

    visible = output_length_cut_visible_chars(verdict, corpus=corpus)
    assert visible == (len("partial é".encode("utf-8")), 0)
    assert visible != (0, 0)


def test_whitespace_is_visible(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut(" "), _cut("\n"))

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        response_retry_budget=2,
    )

    assert output_length_cut_visible_chars(verdict, corpus=corpus) == (1, 1)


class _NoAssistantBackend:
    """Wrap a scripted backend; its transcripts keep no assistant message."""

    def __init__(self, inner) -> None:
        self._inner = inner
        self.name = inner.name
        self.model = inner.model
        self.capability = inner.capability
        self.supports_review_evidence_anchors = False
        self.invocations = inner.invocations

    def invoke(self, invocation):
        import dataclasses

        result = self._inner.invoke(invocation)
        return dataclasses.replace(result, transcript=tuple(
            message for message in result.transcript
            if message.role != "assistant"
        ))


def test_visible_size_is_unreadable_without_an_assistant_message(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    backend = _NoAssistantBackend(_open_backend(_cut(""), _cut("")))

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        response_retry_budget=2,
    )

    assert is_output_length_exhausted_verdict(verdict, corpus=corpus)
    assert output_length_cut_visible_chars(verdict, corpus=corpus) == (
        None, None,
    )


def test_visible_size_of_a_repair_then_two_cuts_is_not_two_zeros(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(
        _Reply("not a structured object", 0.10), _cut(""), _cut(""),
    )

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        response_retry_budget=3,
    )

    visible = output_length_cut_visible_chars(verdict, corpus=corpus)
    assert visible is None or (len(visible) == 3 and visible[0] > 0)
    assert visible != (0, 0)


def test_visible_size_is_none_for_other_terminals(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    # A single cut without a re-ask budget is not the exhausted event.
    once = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=_open_backend(_cut("")),
        corpus=corpus,
    )
    assert output_length_cut_visible_chars(once, corpus=corpus) is None
    # A ruling is not a cut.
    passed = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=_open_backend(_Reply(json.dumps(_pass_response()), 0.10)),
        corpus=corpus,
    )
    assert output_length_cut_visible_chars(passed, corpus=corpus) is None


def test_visible_size_refuses_a_chunked_cut_and_unreadable_telemetry(
    tmp_path, monkeypatch,
):
    import dataclasses

    corpus = Corpus(tmp_path / "corpus")
    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=_open_backend(_cut(""), _cut("")),
        corpus=corpus,
        response_retry_budget=2,
    )
    assert output_length_cut_visible_chars(verdict, corpus=corpus) == (0, 0)

    chunked = dataclasses.replace(verdict, findings=(dataclasses.replace(
        verdict.findings[0], id="chunk_backend_max_turns",
    ),))
    assert is_output_length_exhausted_verdict(chunked, corpus=corpus)
    assert output_length_cut_visible_chars(chunked, corpus=corpus) is None

    def _attempts_payload(attempts) -> object:
        telemetry = _call_telemetry(corpus, verdict)
        telemetry["attempts"] = attempts
        ref = corpus.put_artifact(
            json.dumps(telemetry).encode("utf-8"),
            kind="review_call_telemetry",
            name_hint="forged.json",
        )
        return dataclasses.replace(verdict, artifacts={
            **dict(verdict.artifacts), "review_call_telemetry": ref,
        })

    good = _call_telemetry(corpus, verdict)["attempts"]
    assert output_length_cut_visible_chars(
        _attempts_payload("not a list"), corpus=corpus,
    ) is None
    assert output_length_cut_visible_chars(
        _attempts_payload([good[0], "row"]), corpus=corpus,
    ) is None
    assert output_length_cut_visible_chars(
        _attempts_payload([
            {**good[0], "raw_response_bytes": False},
            {**good[1], "raw_response_ref": None},
        ]),
        corpus=corpus,
    ) == (None, None)

    def _unreadable(*_args, **_kwargs):
        raise OSError("telemetry unreadable")

    monkeypatch.setattr(corpus, "get_artifact", _unreadable)
    assert output_length_cut_visible_chars(verdict, corpus=corpus) is None


# --- the per-call output-limit re-ask count ----------------------------------


def _malformed(cost_usd: float = 0.10) -> _Reply:
    return _Reply(json.dumps({"schema_version": "assay.review.v2"}), cost_usd)


def test_zero_output_slot_makes_one_request_on_a_cut(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut(""))

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        budget_usd=1.0,
        response_retry_budget=2,
        output_length_retry_budget=0,
    )

    assert len(backend.invocations) == 1
    assert verdict.decision == "inconclusive"
    assert is_transport_failure_verdict(verdict)
    assert _call_telemetry(corpus, verdict)["terminal_reason"] == (
        OUTPUT_LENGTH_EXHAUSTED_REASON
    )
    assert is_output_length_exhausted_verdict(verdict, corpus=corpus)
    assert output_length_cut_visible_chars(verdict, corpus=corpus) == (0,)


def test_zero_output_slot_keeps_the_schema_repairs(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(
        _malformed(),
        _malformed(),
        _Reply(json.dumps(_pass_response()), 0.10),
    )

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        budget_usd=1.0,
        response_retry_budget=2,
        output_length_retry_budget=0,
    )

    assert verdict.decision == "pass"
    assert len(backend.invocations) == 3
    attempts = _call_telemetry(corpus, verdict)["attempts"]
    assert [bool(item["repair_cause"]) for item in attempts] == [
        True, True, False,
    ]


def test_zero_output_slot_repair_that_is_cut_ends_exhausted(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_malformed(), _cut(""))

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        budget_usd=1.0,
        response_retry_budget=2,
        output_length_retry_budget=0,
    )

    assert len(backend.invocations) == 2
    assert _call_telemetry(corpus, verdict)["terminal_reason"] == (
        OUTPUT_LENGTH_EXHAUSTED_REASON
    )


def test_explicit_default_output_slot_is_the_default(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut(""), _cut(""))

    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        response_retry_budget=2,
        output_length_retry_budget=review_module._OUTPUT_LENGTH_RETRY_BUDGET,
    )

    assert len(backend.invocations) == 2
    assert is_output_length_exhausted_verdict(verdict, corpus=corpus)


@pytest.mark.parametrize(
    "value",
    [-1, 2, True, False, 0.0, 1.0, "0", None],
    ids=lambda value: repr(value),
)
def test_output_slot_keyword_is_validated_before_any_request(tmp_path, value):
    backend = _open_backend()

    with pytest.raises(ValueError, match="output_length_retry_budget"):
        review(
            _ARTIFACT,
            load("spec_clarity"),
            backend=backend,
            corpus=Corpus(tmp_path / "corpus"),
            response_retry_budget=2,
            output_length_retry_budget=value,
        )
    assert backend.invocations == []


def test_output_slot_keyword_can_only_lower_the_shared_slot(
    tmp_path, monkeypatch,
):
    """The bound is the shared constant itself, read at the call."""

    monkeypatch.setattr(review_module, "_OUTPUT_LENGTH_RETRY_BUDGET", 0)
    with pytest.raises(ValueError, match="output_length_retry_budget"):
        review(
            _ARTIFACT,
            load("spec_clarity"),
            backend=_open_backend(),
            corpus=Corpus(tmp_path / "corpus"),
            response_retry_budget=2,
            output_length_retry_budget=1,
        )


@pytest.mark.parametrize("extra_slot", [False, True], ids=["as_built", "teeth"])
@pytest.mark.parametrize(
    ("model", "requests"),
    [(_EXISTING_MODEL, 2), (_OPEN_MODEL, 2)],
    ids=["exact_model", "other_model"],
)
def test_planning_review_triple_cut_makes_at_most_two_requests(
    tmp_path, monkeypatch, model, requests, extra_slot,
):
    """A guard of unchanged behaviour; widening the shared slot turns it red,
    so it would fail if a planning review gained a second re-ask. The
    other-model case is the same bound for a model outside the exact ids."""

    more = 0
    if extra_slot:
        monkeypatch.setattr(review_module, "_OUTPUT_LENGTH_RETRY_BUDGET", 2)
        more = 1
    backend = _open_backend(_cut(), _cut(), _cut(), model=model)

    verdict = review(
        _PLAN_ARTIFACT,
        load("plan_judge"),
        backend=backend,
        corpus=Corpus(tmp_path / "corpus"),
        context=_plan_target_ledger_context(),
        response_retry_budget=2,
    )

    assert verdict.decision == "inconclusive"
    assert len(backend.invocations) == requests + more


# --- every planning-family rubric, through the real review call ---------------

_PLANNING_RUBRICS = (
    "deepswe_plan_critic",
    "plan_critic",
    "plan_judge",
    "plan_selection",
    "swebench_plan_critic",
)
_RULED_PLANNING_RUBRICS = ("plan_critic", "plan_judge", "plan_selection")
_PLAN_INTENT = "Load configuration values"
_PLAN_DONE = "Validate alias mappings"
_PLAN_CRITIC_SOURCES = [
    "artifact",
    "context:spec_intent",
    "context:spec_constraints",
    "context:spec_done_criteria",
]
_PLAN_JUDGE_SOURCES = [
    *_PLAN_CRITIC_SOURCES,
    "context:prior_critic_findings",
    "context:prior_judge_findings",
]
_ENVELOPE_MARK = "BEGIN_UNTRUSTED_RESPONSE_REPAIR_ENVELOPE"


def _planning_call(rubric_name: str) -> tuple[bytes, dict[str, object]]:
    """Return the artifact and context keywords for one planning rubric."""

    if rubric_name == "plan_selection":
        return _ARTIFACT, {}
    if rubric_name == "plan_judge":
        return _PLAN_ARTIFACT, {"context": _plan_judge_context()}
    if rubric_name == "plan_critic":
        return _PLAN_ARTIFACT, {"context": {
            "spec_intent": _PLAN_INTENT,
            "spec_constraints": "[]",
            "spec_done_criteria": _PLAN_DONE,
        }}
    return _PLAN_ARTIFACT, {"context": {"spec_intent": _PLAN_INTENT}}


def _plan_critic_ruling() -> str:
    excerpts = {
        "artifact": "tiers",
        "context:spec_intent": _PLAN_INTENT,
        "context:spec_done_criteria": _PLAN_DONE,
    }
    results = []
    for index, criterion_id in enumerate(
        load("plan_critic").required_criteria
    ):
        sources = ["artifact"]
        if criterion_id == "intent_coverage":
            sources.append("context:spec_intent")
        elif criterion_id == "done_criteria_coverage":
            sources.append("context:spec_done_criteria")
        results.append({
            "criterion_id": criterion_id,
            "outcome": "satisfied",
            "reasoning": "Checked against the retained plan.",
            "evidence": [
                {
                    "source_id": source,
                    "kind": "source_quote",
                    "location": source,
                    "excerpt": excerpts[source],
                }
                for source in sources
            ],
            "headline": index == 0,
        })
    return json.dumps({
        "schema_version": "assay.review.v2",
        "decision": "pass",
        "reasoning": "The complete plan covers the intent.",
        "coverage": {
            "complete": True,
            "sources_reviewed": _PLAN_CRITIC_SOURCES,
            "omissions": [],
        },
        "findings": [],
        "criterion_results": results,
    })


def _plan_judge_ruling() -> str:
    return _plan_judge_response(
        decision="revise",
        disposition="confirmed",
        sources_reviewed=_PLAN_JUDGE_SOURCES,
    )


def _plan_selection_ruling() -> str:
    evidence = [{
        "source_id": "artifact",
        "kind": "source_quote",
        "location": "artifact",
        "excerpt": "ORIGINAL REVIEW INPUT",
    }]
    return json.dumps({
        "schema_version": "assay.review.v2",
        "decision": "pass",
        "reasoning": "Compared the complete input.",
        "coverage": {
            "complete": True,
            "sources_reviewed": ["artifact"],
            "omissions": [],
        },
        "findings": [{
            "id": "plan_selection",
            "criterion_id": "plan_choice",
            "severity": "Low",
            "confidence": 1.0,
            "disposition": "addressed",
            "category": "selected",
            "targets": [],
            "evidence": evidence,
            "proposal": {
                "action": "Choose the complete plan.",
                "replacement": "made-up selection payload",
            },
            "attack_spec": None,
        }],
        "criterion_results": [{
            "criterion_id": "plan_choice",
            "outcome": "satisfied",
            "reasoning": "Compared the complete input.",
            "evidence": evidence,
            "headline": True,
        }],
    })


_RULINGS = {
    "plan_critic": (_plan_critic_ruling, "pass"),
    "plan_judge": (_plan_judge_ruling, "revise"),
    "plan_selection": (_plan_selection_ruling, "pass"),
}


def _envelope_feedback(feedback: str) -> str:
    """The exact bytes the re-ask's repair envelope carries for ``feedback``."""

    digest = hashlib.sha256(feedback.encode("utf-8")).hexdigest()
    return (
        '"validation_error":' + json.dumps(feedback, ensure_ascii=False)
        + ',"validation_error_sha256":"sha256:' + digest + '"'
    )


def _plan_review(rubric_name: str, backend, corpus: Corpus, **kwargs):
    artifact, call = _planning_call(rubric_name)
    return review(
        artifact,
        load(rubric_name),
        backend=backend,
        corpus=corpus,
        **call,
        **kwargs,
    )


def test_every_named_planning_rubric_is_planning_family():
    assert {
        rubric for rubric in _PLANNING_RUBRICS
        if contract(rubric).family == "planning"
    } == set(_PLANNING_RUBRICS)


@pytest.mark.parametrize("rubric_name", _RULED_PLANNING_RUBRICS)
def test_planning_cut_on_another_model_is_reasked_and_the_reask_rules(
    tmp_path, rubric_name,
):
    ruling, decision = _RULINGS[rubric_name]
    corpus = Corpus(tmp_path / "corpus")
    private_partial = "MADE_UP_CUT_TEXT_NEVER_REPLAYED"
    backend = _open_backend(
        _cut(private_partial),
        _Reply(ruling(), 0.20),
    )

    verdict = _plan_review(
        rubric_name, backend, corpus,
        budget_usd=1.0,
        response_retry_budget=2,
    )

    assert len(backend.invocations) == 2
    assert verdict.decision == decision
    assert all(
        finding.category != "backend_error" for finding in verdict.findings
    )
    first, second = backend.invocations
    assert _ENVELOPE_MARK not in first.user
    assert second.user.count(_ENVELOPE_MARK) == 1
    assert second.user.count(_envelope_feedback(_NEW_FEEDBACK)) == 1
    assert _envelope_feedback(_EXISTING_FEEDBACK) not in second.user
    assert private_partial not in second.system
    assert private_partial not in second.user
    manifest = _retry_manifest(corpus, verdict)
    assert manifest["terminal_reason"] == "repaired"
    assert [
        attempt["validation_error"] for attempt in manifest["attempts"]
    ] == [_NEW_FEEDBACK, None]


@pytest.mark.parametrize(
    ("model", "feedback"),
    [(_OPEN_MODEL, _NEW_FEEDBACK), (_EXISTING_MODEL, _EXISTING_FEEDBACK)],
    ids=["other_model", "exact_model"],
)
@pytest.mark.parametrize("rubric_name", _PLANNING_RUBRICS)
def test_planning_cut_twice_ends_as_the_typed_backend_error(
    tmp_path, rubric_name, model, feedback,
):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut(), _cut(), model=model)

    verdict = _plan_review(
        rubric_name, backend, corpus, response_retry_budget=2,
    )

    assert len(backend.invocations) == 2
    assert verdict.decision == "inconclusive"
    assert [finding.id for finding in verdict.findings] == [
        "backend_max_turns"
    ]
    assert verdict.findings[0].source == "deterministic"
    assert verdict.findings[0].category == "backend_error"
    assert is_transport_failure_verdict(verdict)
    assert backend.invocations[1].user.count(_envelope_feedback(feedback)) == 1
    manifest = _retry_manifest(corpus, verdict)
    assert [
        attempt["validation_error"] for attempt in manifest["attempts"]
    ] == [feedback, None]
    assert manifest["terminal_reason"] == "backend_error"
    assert _call_telemetry(corpus, verdict)["terminal_reason"] == (
        "backend_error"
    )
    assert not is_output_length_exhausted_verdict(verdict, corpus=corpus)


@pytest.mark.parametrize("rubric_name", _RULED_PLANNING_RUBRICS)
def test_complete_object_in_a_cut_planning_reply_is_never_a_ruling(
    tmp_path, rubric_name,
):
    ruling, _decision = _RULINGS[rubric_name]
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut(ruling()), _cut(ruling()))

    verdict = _plan_review(
        rubric_name, backend, corpus, response_retry_budget=2,
    )

    assert len(backend.invocations) == 2
    assert verdict.decision == "inconclusive"
    assert [finding.id for finding in verdict.findings] == [
        "backend_max_turns"
    ]
    assert ruling() not in backend.invocations[1].user
    assert ruling() not in backend.invocations[1].system


# --- the gates hold for a planning review of another model ---------------------


@pytest.mark.parametrize("rubric_name", _PLANNING_RUBRICS)
def test_planning_cut_without_a_retry_budget_sends_no_reask(
    tmp_path, rubric_name,
):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut())

    verdict = _plan_review(rubric_name, backend, corpus)

    assert len(backend.invocations) == 1
    assert verdict.decision == "inconclusive"
    assert "review_retry_manifest" not in verdict.artifacts
    assert _call_telemetry(corpus, verdict)["terminal_reason"] == (
        "backend_error"
    )


@pytest.mark.parametrize("rubric_name", _PLANNING_RUBRICS)
def test_planning_cut_without_remaining_usd_sends_no_reask(
    tmp_path, rubric_name,
):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut(cost_usd=0.10))

    verdict = _plan_review(
        rubric_name, backend, corpus,
        budget_usd=0.10,
        response_retry_budget=2,
    )

    assert len(backend.invocations) == 1
    assert verdict.decision == "inconclusive"
    assert _call_telemetry(corpus, verdict)["terminal_reason"] == (
        "budget_exhausted_after_deterministic_terminal"
    )


@pytest.mark.parametrize("rubric_name", _PLANNING_RUBRICS)
def test_planning_cut_with_a_zero_output_slot_sends_no_reask(
    tmp_path, rubric_name,
):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut())

    verdict = _plan_review(
        rubric_name, backend, corpus,
        response_retry_budget=2,
        output_length_retry_budget=0,
    )

    assert len(backend.invocations) == 1
    assert verdict.decision == "inconclusive"
    # The planning family keeps its exhausted-cut terminal reason.
    assert _call_telemetry(corpus, verdict)["terminal_reason"] == (
        "backend_error"
    )


@pytest.mark.parametrize("rubric_name", _PLANNING_RUBRICS)
def test_planning_cut_with_accounting_debt_stops_before_the_reask(
    tmp_path, rubric_name,
):
    debt = _reply_with_accounting_debt("cut reply", cost_usd=0.10)
    backend = _open_backend(
        _Reply(
            debt.final,
            debt.cost_usd,
            MaxTurnsExceeded(
                turns_used=1,
                turns_limit=1,
                message="server returned finish_reason=length",
            ),
            debt.completeness,
            debt.execution_trace,
        ),
        _Reply(json.dumps(_pass_response()), 0.20),
    )
    corpus = Corpus(tmp_path / "corpus")

    verdict = _plan_review(
        rubric_name, backend, corpus,
        budget_usd=1.0,
        response_retry_budget=2,
    )

    assert len(backend.invocations) == 1
    assert verdict.decision == "inconclusive"
    assert _retry_manifest(corpus, verdict)["terminal_reason"] == (
        "accounting_debt_before_retry"
    )
    telemetry = _call_telemetry(corpus, verdict)
    assert telemetry["terminal_reason"] == "accounting_debt_before_retry"
    assert [item["repair_cause"] for item in telemetry["attempts"]] == [
        _NEW_FEEDBACK
    ]


@pytest.mark.parametrize("rubric_name", _PLANNING_RUBRICS)
def test_planning_turn_limit_that_is_not_a_cut_sends_no_reask(
    tmp_path, rubric_name,
):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_Reply(
        "",
        0.10,
        MaxTurnsExceeded(
            turns_used=5,
            turns_limit=5,
            message="review exhausted its configured turns",
        ),
    ))

    verdict = _plan_review(
        rubric_name, backend, corpus, response_retry_budget=2,
    )

    assert len(backend.invocations) == 1
    assert [finding.id for finding in verdict.findings] == [
        "backend_max_turns"
    ]
    assert "review_retry_manifest" not in verdict.artifacts


@pytest.mark.parametrize("rubric_name", _PLANNING_RUBRICS)
def test_planning_cut_on_another_backend_sends_no_reask(
    tmp_path, rubric_name,
):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut())
    backend.name = "review-response-retry-stub"

    verdict = _plan_review(
        rubric_name, backend, corpus, response_retry_budget=2,
    )

    assert len(backend.invocations) == 1
    assert verdict.decision == "inconclusive"
    assert "review_retry_manifest" not in verdict.artifacts


def test_planning_predicate_refuses_a_cut_beside_another_finding():
    """Decision-function pin: a second finding beside the cut gets no re-ask."""

    length_finding = SimpleNamespace(
        id="backend_max_turns",
        source="deterministic",
        category="backend_error",
        evidence=(SimpleNamespace(
            excerpt="server returned finish_reason=length",
        ),),
    )
    other_finding = SimpleNamespace(
        id="made_up_other_finding",
        source="deterministic",
        category="backend_error",
        evidence=(),
    )
    backend = SimpleNamespace(name="openai_compat", model=_OPEN_MODEL)
    for findings in ((length_finding, other_finding), (other_finding,)):
        verdict = SimpleNamespace(decision="inconclusive", findings=findings)
        for planning_review in (True, False):
            assert review_module._retryable_output_length_error(
                backend=backend,
                verdict=verdict,
                planning_review=planning_review,
            ) is None


# --- a re-asked reply passes the same validation as a first reply ------------


@pytest.mark.parametrize("rubric_name", _RULED_PLANNING_RUBRICS)
def test_reasked_planning_reply_is_refused_as_a_first_reply_is(
    tmp_path, rubric_name,
):
    after_cut = _open_backend(_cut(), _malformed(), _malformed(), _malformed())
    first = _open_backend(_malformed(), _malformed(), _malformed())
    cut_corpus = Corpus(tmp_path / "cut")
    first_corpus = Corpus(tmp_path / "first")

    reasked = _plan_review(
        rubric_name, after_cut, cut_corpus, response_retry_budget=2,
    )
    direct = _plan_review(
        rubric_name, first, first_corpus, response_retry_budget=2,
    )

    assert len(after_cut.invocations) == 4
    assert len(first.invocations) == 3
    assert reasked.decision == direct.decision == "inconclusive"
    assert [finding.id for finding in reasked.findings] == [
        finding.id for finding in direct.findings
    ]
    reasked_manifest = _retry_manifest(cut_corpus, reasked)
    direct_manifest = _retry_manifest(first_corpus, direct)
    assert reasked_manifest["attempts"][0]["validation_error"] == _NEW_FEEDBACK
    assert [
        attempt["validation_error"]
        for attempt in reasked_manifest["attempts"][1:]
    ] == [
        attempt["validation_error"] for attempt in direct_manifest["attempts"]
    ]
    assert reasked_manifest["terminal_reason"] == (
        direct_manifest["terminal_reason"]
    )
