# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Re-ask of a review reply cut at the output limit, on every model.

On the OpenAI-compatible backend a non-planning review whose reply ended with
``finish_reason=length`` gets one fresh call in its own slot. The cut text is
never parsed or accepted. A second cut ends as the same typed backend error
whose terminal reason names the output cut. Planning-family reviews keep the
exact model-id rule, and calls without a cut are unchanged.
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
    review,
)

from tests.test_review_response_retry import (
    _ARTIFACT,
    _PLAN_ARTIFACT,
    _Reply,
    _call_telemetry,
    _glm_sequence_backend,
    _pass_response,
    _plan_target_ledger_context,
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


# --- planning reviews keep the exact model-id rule -------------------------


def test_plan_judge_cut_on_another_model_stays_terminal(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    backend = _open_backend(_cut())

    verdict = review(
        _PLAN_ARTIFACT,
        load("plan_judge"),
        backend=backend,
        corpus=corpus,
        context=_plan_target_ledger_context(),
        response_retry_budget=2,
    )

    assert verdict.decision == "inconclusive"
    assert len(backend.invocations) == 1
    assert "review_retry_manifest" not in verdict.artifacts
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
    ("model", "eligible"),
    [(_OPEN_MODEL, False), (_EXISTING_MODEL, True)],
)
def test_planning_family_predicate_keeps_the_model_id_rule(
    rubric_name, model, eligible,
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

    assert (feedback is not None) is eligible
    assert review_module._retryable_output_length_error(
        backend=backend,
        verdict=verdict,
        planning_review=False,
    ) is not None


def test_plan_review_runtime_identity_does_not_move():
    assert review_module.PLAN_REVIEW_RUNTIME_ABI == (
        "crucible.plan-review-adapter-runtime.v12"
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
