# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""One more request for a gating review whose reply and re-ask were both cut.

On the OpenAI-compatible backend a review reply cut at the output limit gets
one re-ask inside the review call. When a gating ``diff_scope`` or
``tier_completeness`` review ends ``output_length_exhausted`` with both of
those replies cut with no visible text, the tier asks once more: one request
with no output-limit re-ask of its own and with the normal form repairs, once
per gating rubric per tier run, after the accounting-debt, budget and
role-capacity checks. A further cut fails the tier closed as before.

Every end-to-end test here drives the real review call through a scripted
backend whose cut has the adapter's shape (an empty assistant message and
the length error); none patches the review function.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    InvocationResult,
    MaxTurnsExceeded,
    Message,
    Usage,
    Verdict,
)
from assay.corpus.store import Corpus

from crucible.common.cost import CostAccumulator
from crucible.common.policies import ReviewPolicy
from crucible.workflows import _review as review_module
from crucible.workflows import tier as tier_mod
from crucible.workflows._review import (
    is_output_length_exhausted_verdict,
    output_length_cut_visible_chars,
)

from tests.test_workflows_tier_review_retry import (
    _COMPLETE_EXECUTION,
    _DEFAULT_TIER_RESPONSE_RETRY_BUDGET,
    _FIRST_ROW_KEYS,
    _REASK_HEADING,
    _TWO_GATES,
    _ConflictResolutionBackend,
    _FallbackShapeBackend,
    _ScriptedReviewBackend,
    _events,
    _reask_ledger,
    _review_reply,
    _run,
    _run_fallback,
    _run_public_export_conflict,
)

_MODEL = "example-org/open-weight-model-1"
_REASON = "gating_reply_and_reask_cut_without_text"
_CUT_ROW_KEYS = [
    *_FIRST_ROW_KEYS,
    "review_cut_reask_reason",
    "review_cut_reask_of",
    "review_cut_reask_prior_visible_chars",
    "review_cut_reask_call_attempts",
    "review_request_slots",
    "review_cut_reask_terminal_reason",
]


def _trace() -> BackendExecutionTrace:
    return BackendExecutionTrace(
        backend="openai_compat",
        requested_model=_MODEL,
        events=(
            BackendExecutionEvent(sequence=0, kind="terminal", name="end_turn"),
        ),
    )


def _cut_result(invocation, visible: str | None) -> InvocationResult:
    """A reply cut at the output limit, in the adapter's shape.

    ``visible`` is the assistant message's text; ``None`` records no
    assistant message, so its visible size cannot be read.
    """

    return InvocationResult(
        final_message=visible or "",
        transcript=(
            (Message(role="user", content=invocation.user),)
            + (
                (Message(role="assistant", content=visible),)
                if visible is not None
                else ()
            )
        ),
        usage=Usage(input_tokens=10, output_tokens=20, cost_usd=0.01),
        stop_reason="max_turns",
        error=MaxTurnsExceeded(
            turns_used=1,
            turns_limit=1,
            message="server returned finish_reason=length",
        ),
        completeness=_COMPLETE_EXECUTION,
        execution_trace=BackendExecutionTrace(
            backend="openai_compat",
            requested_model=_MODEL,
            events=(
                BackendExecutionEvent(
                    sequence=0, kind="terminal", name="max_turns",
                ),
            ),
        ),
    )


_CUTS = {"cut": "", "cut_text": "{\"decision\": \"pa", "cut_unreadable": None}


def _rubric_of(invocation) -> str:
    system = " ".join((getattr(invocation, "system", "") or "").split())
    if "adversarial reviewer of implementer diffs" in system:
        return "diff_scope"
    if "reviewer of engineering specs" in system:
        return "spec_clarity"
    assert "tier-level implementation completeness" in system
    return "tier_completeness"


class _CutBackend(_ScriptedReviewBackend):
    """The scripted tier backend on the OpenAI-compatible backend name.

    Each reviewer request of a rubric takes that rubric's next step; the
    last step repeats. ``requests`` lists the rubric of every request.
    """

    name = "openai_compat"
    model = _MODEL

    def __init__(self, repo: Path):
        super().__init__(repo)
        self.requests: list[str] = []

    def invoke(self, invocation) -> InvocationResult:
        if not self._is_review(invocation):
            result = super().invoke(invocation)
            return replace(result, execution_trace=_trace())
        self.review_calls += 1
        rubric = _rubric_of(invocation)
        index = self._steps.get(rubric, 0)
        self._steps[rubric] = index + 1
        steps = self.script[rubric]
        step = steps[min(index, len(steps) - 1)]
        self.requests.append(rubric)
        self.review_prompts.append(
            (rubric, getattr(invocation, "user", "") or "")
        )
        if step in _CUTS:
            return _cut_result(invocation, _CUTS[step])
        return replace(_review_reply(step, rubric), execution_trace=_trace())


def _cut_backend(**script: tuple[str, ...]) -> type[_CutBackend]:
    return type("_Cut", (_CutBackend,), {"script": dict(script)})


_COMPLETENESS = ReviewPolicy(rubrics=("tier_completeness",), retry_budget=1)


def _run_cut(tmp_path, monkeypatch, *, policy=_COMPLETENESS, **kwargs):
    script = kwargs.pop("script")
    return _run(
        tmp_path,
        monkeypatch,
        retry_budget=policy.retry_budget,
        review_policy=policy,
        backend_type=_cut_backend(**script),
        **kwargs,
    )


def _verdicts(tmp_path: Path) -> tuple[Corpus, list[Verdict]]:
    corpus = Corpus(tmp_path / "corpus" / "spec1")
    latest = corpus.latest_spec()
    assert latest is not None
    return corpus, [
        corpus.get_record(ref, as_type=Verdict) for ref in latest.verdict_refs
    ]


def _cut_rows(summary: dict) -> list[dict]:
    return [
        row for row in summary["phase_4_reviews"]
        if "review_cut_reask_reason" in row
    ]


def _telemetry(corpus: Corpus, verdict: Verdict) -> dict:
    return json.loads(
        corpus.get_artifact(verdict.artifacts["review_call_telemetry"])
    )


# --- the fixture's cut is the product's cut ---------------------------------


def test_product_shape_cut_reads_as_two_empty_attempts(tmp_path, monkeypatch):
    _rc, _summary, _backend = _run_cut(
        tmp_path, monkeypatch, script={"tier_completeness": ("cut", "cut", "pass")},
    )

    corpus, verdicts = _verdicts(tmp_path)
    assert is_output_length_exhausted_verdict(verdicts[0], corpus=corpus)
    assert output_length_cut_visible_chars(verdicts[0], corpus=corpus) == (
        0, 0,
    )


# --- the extra request -------------------------------------------------------


def test_gating_twice_cut_then_good_reply_passes_the_rubric(
    tmp_path, monkeypatch,
):
    rc, summary, backend = _run_cut(
        tmp_path, monkeypatch, script={"tier_completeness": ("cut", "cut", "pass")},
    )

    assert rc == 0, summary.get("status")
    assert summary["status"] == "complete"
    assert backend.requests == ["tier_completeness"] * 3
    # The extra request is the same review: the same prompt as the first.
    assert backend.review_prompts[2][1] == backend.review_prompts[0][1]
    first, second = summary["phase_4_reviews"]
    assert sorted(first) == sorted(_FIRST_ROW_KEYS)
    assert first["passed"] is False
    assert first["infrastructure_failure"] is True
    assert sorted(second) == sorted(_CUT_ROW_KEYS)
    assert second["rubric"] == "tier_completeness"
    assert second["passed"] is True
    assert second["infrastructure_failure"] is False
    assert second["review_attempt"] == 0
    assert second["review_cut_reask_reason"] == _REASON
    assert second["review_cut_reask_of"] == "review"
    assert second["review_cut_reask_prior_visible_chars"] == [0, 0]
    assert second["review_cut_reask_call_attempts"] == 1
    assert second["review_request_slots"] == ["gating_cut_reask"]
    assert second["review_cut_reask_terminal_reason"] != (
        "output_length_exhausted"
    )
    assert "phase_4_review_cut_reask_refusals" not in summary
    corpus, verdicts = _verdicts(tmp_path)
    assert [v.decision for v in verdicts] == ["inconclusive", "pass"]
    events = _events(tmp_path)
    before = [e for e in events if e.get("review_cut_reask")]
    assert before == [{
        "phase": 4,
        "rubric": "tier_completeness",
        "review_cut_reask": _REASON,
        "review_attempt": 0,
        "review_cut_reask_of": "review",
        "review_cut_reask_prior_visible_chars": [0, 0],
    }]
    after = [e for e in events if e.get("review_cut_reask_reason")]
    assert len(after) == 1 and after[0]["passed"] is True
    assert after[0]["review_request_slots"] == ["gating_cut_reask"]
    assert events.index(before[0]) < events.index(after[0])


def test_gating_triple_cut_fails_the_tier_closed_as_today(
    tmp_path, monkeypatch,
):
    rc, summary, backend = _run_cut(
        tmp_path, monkeypatch, script={"tier_completeness": ("cut",)},
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert summary["phase_4_review_inconclusive"] == {
        "rubric": "tier_completeness",
        "domain": "infrastructure",
    }
    assert backend.implement_calls == 1
    assert backend.requests == ["tier_completeness"] * 3
    first, second = summary["phase_4_reviews"]
    assert first["infrastructure_failure"] is True
    assert second["infrastructure_failure"] is True
    assert second["passed"] is False
    assert second["review_cut_reask_terminal_reason"] == (
        "output_length_exhausted"
    )
    assert second["review_request_slots"] == ["gating_cut_reask"]
    corpus, verdicts = _verdicts(tmp_path)
    assert is_output_length_exhausted_verdict(verdicts[1], corpus=corpus)
    assert output_length_cut_visible_chars(verdicts[1], corpus=corpus) == (0,)


def test_cut_reask_is_one_request_without_an_output_slot(tmp_path, monkeypatch):
    """A cut extra request makes no re-ask of its own: three, not four."""

    _rc, summary, backend = _run_cut(
        tmp_path,
        monkeypatch,
        script={"tier_completeness": ("cut", "cut", "cut", "cut")},
    )

    assert backend.review_calls == 3
    (row,) = _cut_rows(summary)
    assert row["review_cut_reask_call_attempts"] == 1
    corpus, verdicts = _verdicts(tmp_path)
    assert len(_telemetry(corpus, verdicts[1])["attempts"]) == 1


def test_cut_reask_keeps_its_schema_repairs(tmp_path, monkeypatch):
    rc, summary, backend = _run_cut(
        tmp_path,
        monkeypatch,
        script={"tier_completeness": ("cut", "cut", "malformed", "pass")},
    )

    assert rc == 0, summary.get("status")
    assert backend.review_calls == 4
    (row,) = _cut_rows(summary)
    assert row["passed"] is True
    assert row["review_cut_reask_call_attempts"] == 2
    assert row["review_request_slots"] == [
        "gating_cut_reask", "response_repair",
    ]


def test_cut_reask_repair_that_is_cut_ends_output_length_exhausted(
    tmp_path, monkeypatch,
):
    rc, summary, backend = _run_cut(
        tmp_path,
        monkeypatch,
        script={"tier_completeness": ("cut", "cut", "malformed", "cut", "pass")},
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert backend.review_calls == 4
    (row,) = _cut_rows(summary)
    assert row["review_cut_reask_terminal_reason"] == "output_length_exhausted"
    assert row["review_request_slots"] == [
        "gating_cut_reask", "response_repair",
    ]


@pytest.mark.parametrize(
    ("steps", "requests"),
    [
        (("cut_text", "cut", "pass"), 2),
        (("cut", "cut_text", "pass"), 2),
        (("cut_unreadable", "cut_unreadable", "pass"), 2),
        (("malformed", "cut", "cut", "pass"), 3),
    ],
    ids=["text_first", "text_second", "unreadable", "repair_then_two_cuts"],
)
def test_cut_reask_needs_two_cuts_without_text(
    tmp_path, monkeypatch, steps, requests,
):
    rc, summary, backend = _run_cut(
        tmp_path, monkeypatch, script={"tier_completeness": steps},
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert backend.review_calls == requests
    assert _cut_rows(summary) == []
    assert "phase_4_review_cut_reask_refusals" not in summary
    assert not [e for e in _events(tmp_path) if e.get("review_cut_reask")]


def test_cut_reask_is_spent_once_per_rubric_per_tier_run(tmp_path, monkeypatch):
    rc, summary, backend = _run_cut(
        tmp_path,
        monkeypatch,
        script={"tier_completeness": ("cut", "cut", "revise", "cut", "cut")},
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert backend.review_calls == 5
    assert backend.implement_calls == 2
    assert len(_cut_rows(summary)) == 1
    assert summary["phase_4_review_cut_reask_refusals"] == [{
        "rubric": "tier_completeness",
        "review_attempt": 1,
        "reason": "spent",
        "review_cut_reask_of": "review",
    }]
    refused = [e for e in _events(tmp_path) if e.get("review_cut_reask_refused")]
    assert [e["review_cut_reask_refused"] for e in refused] == ["spent"]


def test_each_gating_rubric_gets_one_cut_reask(tmp_path, monkeypatch):
    rc, summary, backend = _run_cut(
        tmp_path,
        monkeypatch,
        policy=_TWO_GATES,
        script={
            "diff_scope": ("cut", "cut", "pass"),
            "tier_completeness": ("cut", "cut", "pass"),
        },
    )

    assert rc == 0, summary.get("status")
    assert backend.review_calls == 6
    assert [
        (row["rubric"], "review_cut_reask_reason" in row)
        for row in summary["phase_4_reviews"]
    ] == [
        ("diff_scope", False),
        ("diff_scope", True),
        ("tier_completeness", False),
        ("tier_completeness", True),
    ]


# --- advisory reviews keep one output-limit re-ask -----------------------------


def _teeth(monkeypatch, extra_slot: bool) -> int:
    """With ``extra_slot`` the shared slot is widened to two: a guard that
    counts requests must then read one more, so it can fail on a leak."""

    if extra_slot:
        monkeypatch.setattr(review_module, "_OUTPUT_LENGTH_RETRY_BUDGET", 2)
        return 1
    return 0


@pytest.mark.parametrize("extra_slot", [False, True], ids=["as_built", "teeth"])
@pytest.mark.parametrize(
    ("policy", "rubric"),
    [
        (
            ReviewPolicy(
                rubrics=("tier_completeness", "spec_clarity"), retry_budget=0,
            ),
            "spec_clarity",
        ),
        (
            ReviewPolicy(
                rubrics=("tier_completeness",),
                advisory_rubrics=("tier_completeness",),
                retry_budget=0,
            ),
            "tier_completeness",
        ),
        (
            ReviewPolicy(
                rubrics=("diff_scope",),
                advisory_rubrics=("diff_scope",),
                retry_budget=0,
            ),
            "diff_scope",
        ),
    ],
    ids=["spec_clarity", "completeness_as_advisory", "scope_as_advisory"],
)
def test_advisory_twice_cut_makes_two_requests(
    tmp_path, monkeypatch, policy, rubric, extra_slot,
):
    more = _teeth(monkeypatch, extra_slot)
    script = {name: ("pass",) for name in policy.rubrics}
    script[rubric] = ("cut",)
    rc, summary, backend = _run_cut(
        tmp_path, monkeypatch, policy=policy, script=script,
    )

    assert rc == 0, summary.get("status")
    assert backend.requests.count(rubric) == 2 + more
    assert _cut_rows(summary) == []
    assert "phase_4_review_cut_reask_refusals" not in summary


# --- the post-conflict and fallback re-reviews keep one output-limit re-ask -----


def _named(result: InvocationResult, backend) -> InvocationResult:
    """``result`` with an execution trace that names ``backend``."""

    trace = result.execution_trace
    if trace is None:
        return result
    return replace(
        result,
        execution_trace=replace(
            trace, backend=backend.name, requested_model=backend.model,
        ),
    )


def _system(invocation) -> str:
    return " ".join((getattr(invocation, "system", "") or "").split())


class _CutFreshScopeConflictBackend(_ConflictResolutionBackend):
    """The review-conflict chain on the OpenAI-compatible backend name.

    Every scope review after the first, that is the scope review of the
    post-conflict re-review, is cut with no text.
    """

    name = "openai_compat"
    model = _MODEL

    def __init__(self, repo: Path, **kwargs):
        super().__init__(repo, **kwargs)
        self.rereview_requests = 0

    def invoke(self, invocation) -> InvocationResult:
        if (
            "adversarial reviewer of implementer diffs" in _system(invocation)
            and self.diff_scope_calls >= 1
        ):
            self.review_calls += 1
            self.diff_scope_calls += 1
            self.rereview_requests += 1
            return _cut_result(invocation, "")
        return _named(super().invoke(invocation), self)


class _CutFallbackBackend(_FallbackShapeBackend):
    """The pre-breach fallback chain on the OpenAI-compatible backend name.

    The post-breach candidate's review and its re-ask end coverage-only
    inconclusive; every review of the restored candidate, that is the
    fallback re-review, is cut with no text.
    """

    name = "openai_compat"
    model = _MODEL

    def __init__(self, repo: Path):
        super().__init__(repo)
        self.rereview_requests = 0

    def invoke(self, invocation) -> InvocationResult:
        if (
            "assay.review.v2" in (getattr(invocation, "system", "") or "")
            and "defender final" not in (getattr(invocation, "user", "") or "")
        ):
            self.review_calls += 1
            self.rereview_requests += 1
            return _cut_result(invocation, "")
        return _named(super().invoke(invocation), self)


@pytest.mark.timeout(300)
@pytest.mark.parametrize("extra_slot", [False, True], ids=["as_built", "teeth"])
@pytest.mark.parametrize("path", ["post_conflict", "fallback"])
def test_fallback_and_conflict_rereviews_never_cut_reask(
    tmp_path, monkeypatch, path, extra_slot,
):
    """A gating re-review cut with no text keeps the one in-call re-ask."""

    more = _teeth(monkeypatch, extra_slot)
    if path == "post_conflict":
        rc, summary, backend, _gates, _repo, _corpus = (
            _run_public_export_conflict(
                tmp_path,
                monkeypatch,
                backend_type=_CutFreshScopeConflictBackend,
            )
        )
        assert summary["status"] == "review_inconclusive"
        assert summary["phase_4_review_conflict_authority"]["status"] == (
            "fresh_reviews_failed"
        )
    else:
        rc, summary, backend = _run_fallback(
            tmp_path, monkeypatch, _CutFallbackBackend,
        )
        fallback = summary["phase_4_pre_breach_fallback"]
        assert fallback["status"] == "review_failed"
        assert fallback["infrastructure_failure"] is True

    assert rc == 3
    assert backend.rereview_requests == 2 + more
    assert _cut_rows(summary) == []
    assert "phase_4_review_cut_reask_refusals" not in summary


# --- another backend never makes the extra request -------------------------------


class _NamedCutBackend(_CutBackend):
    """The scripted tier backend whose traces name the backend's own name."""

    def invoke(self, invocation) -> InvocationResult:
        return _named(super().invoke(invocation), self)


@pytest.mark.parametrize(
    ("name", "requests"),
    [("stub-other-backend", 1), ("openai_compat", 3)],
    ids=["as_built", "teeth"],
)
def test_other_backend_never_cut_reasks(tmp_path, monkeypatch, name, requests):
    """Only the OpenAI-compatible backend types a cut; another backend's cut
    makes one request. The teeth case names the OpenAI-compatible backend:
    the in-call re-ask and the extra request then appear."""

    backend_type = type(
        "_Named",
        (_NamedCutBackend,),
        {"name": name, "script": {"tier_completeness": ("cut",)}},
    )
    rc, summary, backend = _run(
        tmp_path,
        monkeypatch,
        retry_budget=_COMPLETENESS.retry_budget,
        review_policy=_COMPLETENESS,
        backend_type=backend_type,
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert backend.requests == ["tier_completeness"] * requests
    assert len(_cut_rows(summary)) == (0 if requests == 1 else 1)
    assert "phase_4_review_cut_reask_refusals" not in summary


# --- the checks before the extra request ---------------------------------------


def test_uncovered_accounting_debt_refuses_the_cut_reask():
    verdict = SimpleNamespace(accounting_debt=("cost_complete",), cost_usd=0.1)

    assert tier_mod._gating_cut_reask_refusal(
        verdict,
        CostAccumulator(),
        rubric_name="tier_completeness",
        diagnostic_cost_policy=None,
        development_budget_ledger=None,
    ) == "accounting_debt"


def test_covered_accounting_debt_takes_the_server_error_predicate(monkeypatch):
    seen: list = []

    def covered(value, *, policy, require_replay=True):
        seen.append(require_replay)
        return True

    monkeypatch.setattr(tier_mod, "call_accounting_covered", covered)
    verdict = SimpleNamespace(accounting_debt=("cost_complete",), cost_usd=0.1)

    assert tier_mod._gating_cut_reask_refusal(
        verdict,
        CostAccumulator(server_error_admission=True),
        rubric_name="tier_completeness",
        diagnostic_cost_policy=None,
        development_budget_ledger=None,
    ) is None
    assert seen == [False]


class _Capacity:
    def __init__(self, value):
        self.value = value

    def role_dispatch_capacity(self, role, *, requested_cost_usd):
        if isinstance(self.value, Exception):
            raise self.value
        return self.value


@pytest.mark.parametrize(
    ("costs", "cost_usd", "ledger", "reason"),
    [
        (CostAccumulator(max_cost_usd=0.0), 0.1, None, "paid_work_terminal"),
        (CostAccumulator(), float("nan"), None, "cost_unreadable"),
        (CostAccumulator(), None, None, "cost_unreadable"),
        (CostAccumulator(), True, None, "cost_unreadable"),
        (CostAccumulator(), -0.1, None, "cost_unreadable"),
        (CostAccumulator(max_cost_usd=0.05), 0.1, None, "budget"),
        (CostAccumulator(), 0.1, _Capacity(0.05), "role_capacity"),
        (CostAccumulator(), 0.1, _Capacity(0.0), "role_capacity"),
        (CostAccumulator(), 0.1, _Capacity(ValueError("no role")), "role_capacity"),
        (CostAccumulator(max_cost_usd=1.0), 0.1, _Capacity(0.5), None),
        (CostAccumulator(), 0.0, None, None),
    ],
)
def test_budget_and_role_capacity_refuse_the_cut_reask(
    costs, cost_usd, ledger, reason,
):
    verdict = SimpleNamespace(accounting_debt=(), cost_usd=cost_usd)

    assert tier_mod._gating_cut_reask_refusal(
        verdict,
        costs,
        rubric_name="tier_completeness",
        diagnostic_cost_policy=None,
        development_budget_ledger=ledger,
    ) == reason


def test_role_capacity_refusal_ends_the_tier_as_today(tmp_path, monkeypatch):
    rc, summary, backend = _run_cut(
        tmp_path,
        monkeypatch,
        development_budget_ledger=_reask_ledger(2),
        script={"tier_completeness": ("cut", "cut", "pass")},
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert backend.review_calls == 2
    assert _cut_rows(summary) == []
    assert [
        item["reason"] for item in summary["phase_4_review_cut_reask_refusals"]
    ] == ["role_capacity"]


def test_budget_refusal_ends_the_tier_as_today(tmp_path, monkeypatch):
    rc, summary, backend = _run_cut(
        tmp_path,
        monkeypatch,
        budget_usd=0.035,
        script={"tier_completeness": ("cut", "cut", "pass")},
    )

    assert rc == 3
    assert backend.review_calls == 2
    assert _cut_rows(summary) == []
    assert [
        item["reason"] for item in summary["phase_4_review_cut_reask_refusals"]
    ] == ["budget"]


# --- counted apart from the coverage re-ask ------------------------------------


def test_cut_reask_is_counted_apart_from_the_coverage_reask(
    tmp_path, monkeypatch,
):
    rc, summary, backend = _run_cut(
        tmp_path,
        monkeypatch,
        script={"tier_completeness": ("cut", "cut", "shape", "pass")},
    )

    assert rc == 0, summary.get("status")
    assert backend.review_calls == 4
    assert [
        (
            "review_cut_reask_reason" in row,
            "review_reask_reason" in row,
            row["passed"],
        )
        for row in summary["phase_4_reviews"]
    ] == [(False, False, False), (True, False, False), (False, True, True)]


def test_cut_reask_after_a_cut_coverage_reask(tmp_path, monkeypatch):
    rc, summary, backend = _run_cut(
        tmp_path,
        monkeypatch,
        script={"tier_completeness": ("shape", "cut", "cut", "pass")},
    )

    assert rc == 0, summary.get("status")
    assert backend.review_calls == 4
    (row,) = _cut_rows(summary)
    assert row["review_cut_reask_of"] == "coverage_reask"
    assert row["passed"] is True
    # The extra request resends the coverage re-ask's own prompt.
    assert _REASK_HEADING in backend.review_prompts[3][1]
    assert backend.review_prompts[3][1] == backend.review_prompts[1][1]


def test_cut_reask_spent_then_coverage_reask_twice_cut_fails_closed(
    tmp_path, monkeypatch,
):
    rc, summary, backend = _run_cut(
        tmp_path,
        monkeypatch,
        script={"tier_completeness": ("cut", "cut", "shape", "cut", "cut")},
    )

    assert rc == 3
    assert summary["status"] == "review_inconclusive"
    assert backend.review_calls == 5
    assert len(_cut_rows(summary)) == 1
    assert summary["phase_4_review_cut_reask_refusals"] == [{
        "rubric": "tier_completeness",
        "review_attempt": 0,
        "reason": "spent",
        "review_cut_reask_of": "coverage_reask",
    }]


# --- after a cut scope re-review -----------------------------------------------


def _install_cut_rereview(monkeypatch):
    """Scope findings outside the tier's change, a re-review that is cut
    twice through the real review call, then a passing extra request."""

    from tests.test_review_output_length_reask import _cut, _open_backend
    from tests.test_workflows_tier_review_diff import (
        _review_verdict,
        _scope_finding,
    )

    real = review_module.review
    seen: list = []

    def scripted(artifact, rubric, *, corpus, **kwargs):
        rendered = bytes(artifact)
        seen.append((
            rubric.name,
            rendered,
            kwargs.get("output_length_retry_budget", "default"),
            rubric.user_template,
        ))
        scope_calls = sum(1 for item in seen if item[0] == "diff_scope")
        if rubric.name == "diff_scope" and scope_calls == 1:
            verdict = _review_verdict(rubric, rendered, corpus, decision="revise")
            return replace(
                verdict, findings=(_scope_finding("accepted_a0 = 1"),),
            )
        if rubric.name == "diff_scope" and scope_calls == 2:
            return real(
                artifact,
                rubric,
                corpus=corpus,
                **{**kwargs, "backend": _open_backend(_cut(""), _cut(""))},
            )
        return _review_verdict(rubric, rendered, corpus, decision="pass")

    monkeypatch.setattr(tier_mod, "review", scripted)
    return seen


def test_cut_reask_after_a_cut_scope_rereview(tmp_path, monkeypatch):
    from tests.test_workflows_tier_review_diff import (
        _ACCEPTED,
        _CANDIDATE,
        _PLUGIN,
        _run_chain,
    )

    rc, summary, _events_seen, reviews, _run_dir, _writer, _repo = _run_chain(
        tmp_path,
        monkeypatch,
        base_files={"README.md": "seed\n", _PLUGIN: "base = 0\n"},
        first_writes={_PLUGIN: _ACCEPTED},
        second_writes=[{_PLUGIN: _CANDIDATE}],
        rubrics=("diff_scope", "tier_completeness"),
        retry_budget=1,
        install_review=_install_cut_rereview,
    )

    assert rc == 0, summary
    scope_calls = [item for item in reviews if item[0] == "diff_scope"]
    assert len(scope_calls) == 3
    # The extra request resends the re-review's own input and rubric, with
    # no output-limit re-ask of its own.
    assert scope_calls[2][1] == scope_calls[1][1]
    assert scope_calls[2][3] == scope_calls[1][3]
    assert "This scope review is asked once more." in scope_calls[2][3]
    assert [item[2] for item in scope_calls] == ["default", "default", 0]
    (row,) = _cut_rows(summary)
    assert row["review_cut_reask_of"] == "scope_rereview"
    assert row["passed"] is True
    rereview = next(
        item for item in summary["phase_4_reviews"]
        if "review_rereview_reason" in item
    )
    assert rereview["infrastructure_failure"] is True
    assert row["review_diff_sha256"] == rereview["review_diff_sha256"]


# --- the predicate ---------------------------------------------------------------


def test_eligibility_is_gating_single_prompt_and_readable_only(tmp_path):
    import dataclasses

    from crucible.rubrics import load
    from tests.test_review_output_length_reask import _cut, _open_backend
    from tests.test_review_response_retry import _ARTIFACT

    corpus = Corpus(tmp_path / "corpus")
    verdict = review_module.review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=_open_backend(_cut(""), _cut("")),
        corpus=corpus,
        response_retry_budget=2,
    )
    eligible = tier_mod._gating_cut_reask_eligible

    assert eligible(
        verdict,
        rubric_name="tier_completeness",
        advisory_rubrics=(),
        corpus=corpus,
    )
    assert eligible(
        verdict, rubric_name="diff_scope", advisory_rubrics=(), corpus=corpus,
    )
    for rubric_name in ("spec_clarity", "api_contract_fidelity"):
        assert not eligible(
            verdict, rubric_name=rubric_name, advisory_rubrics=(), corpus=corpus,
        )
    assert not eligible(
        verdict,
        rubric_name="tier_completeness",
        advisory_rubrics=("tier_completeness",),
        corpus=corpus,
    )
    chunked = dataclasses.replace(verdict, findings=(dataclasses.replace(
        verdict.findings[0], id="chunk_backend_max_turns",
    ),))
    assert not eligible(
        chunked,
        rubric_name="tier_completeness",
        advisory_rubrics=(),
        corpus=corpus,
    )

    class _Unreadable:
        def get_artifact(self, ref):
            raise OSError("unreadable")

    assert not eligible(
        verdict,
        rubric_name="tier_completeness",
        advisory_rubrics=(),
        corpus=_Unreadable(),
    )


# --- a tier without an eligible twice-cut is unchanged --------------------------

# Volatile fields left out of the golden digest: clock times, durations, run
# and record identities, digests of records that carry them, and temporary
# paths. Every other key and value is compared.
_VOLATILE_KEYS = frozenset({
    "started_at",
    "finished_at",
    "ended_at",
    "created_at",
    "timestamp",
    "ts",
    "time",
    "duration_s",
    "duration_seconds",
    "elapsed_s",
    "wall_seconds",
    "run_id",
    "run_dir",
    "spec_ref",
    "spec_digest",
    "spec_sha256",
    "parent_ref",
    "verdict_ref",
    "implementation_ref",
    "lifecycle_ref",
    "record_ref",
    "ref",
    "refs",
    "pid",
})
_HEX = re.compile(r"\b[0-9a-f]{40,64}\b")
_ISO = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?")


def _normalise(value, tmp: str):
    if isinstance(value, dict):
        return {
            key: _normalise(item, tmp)
            for key, item in sorted(value.items())
            if key not in _VOLATILE_KEYS
            and not key.endswith(("_at", "_ref", "_refs", "_seconds", "_s"))
        }
    if isinstance(value, list):
        return [_normalise(item, tmp) for item in value]
    if isinstance(value, str):
        text = value.replace(tmp, "<tmp>")
        text = _HEX.sub("<hex>", text)
        return _ISO.sub("<time>", text)
    if isinstance(value, float):
        return round(value, 9)
    return value


def _golden(tmp_path: Path, summary: dict, backend) -> dict[str, str]:
    tmp = str(tmp_path)
    events = _events(tmp_path)
    requests = [
        [rubric, prompt.replace(tmp, "<tmp>")]
        for rubric, prompt in backend.review_prompts
    ]
    parts = {
        "summary": _normalise(
            {
                key: summary.get(key)
                for key in (
                    "status",
                    "phase_4_reviews",
                    "phase_4_review_inconclusive",
                    "phase_4_review_cut_reask_refusals",
                    "phase_4_advisory_skips",
                )
            },
            tmp,
        ),
        "events": _normalise(
            [event for event in events if event.get("phase") == 4], tmp,
        ),
        "requests": _normalise(requests, tmp),
    }
    return {
        "review_calls": str(backend.review_calls),
        **{
            name: hashlib.sha256(
                json.dumps(part, sort_keys=True).encode("utf-8")
            ).hexdigest()
            for name, part in parts.items()
        },
    }


# Recorded on the main line before this change (06b9d11d), by this test.
_UNCHANGED_GOLDEN = {
    "review_calls": "8",
    "summary": "895fd3f25111fd7df5e3736eede90d0c904a061288cb502c2027a5d226b4ca5f",
    "events": "4138e36a29fe8ba179a7d622a6334734d88e9b8ccc4dbeffe1925a1fd446fdc9",
    "requests": "af8dea9702cfb0f8b23cc854238717a15c19f7fd0a62454902f58849e934ef10",
}


def test_tier_without_a_gating_twice_cut_is_byte_for_byte_unchanged(
    tmp_path, monkeypatch,
):
    """Pass, revise then pass, a coverage re-ask, a single cut rescued by the
    in-call re-ask and an advisory twice-cut: no extra request anywhere."""

    rc, summary, backend = _run_cut(
        tmp_path,
        monkeypatch,
        policy=ReviewPolicy(
            rubrics=("diff_scope", "tier_completeness", "spec_clarity"),
            retry_budget=1,
        ),
        script={
            "diff_scope": ("pass", "cut", "pass"),
            "tier_completeness": ("shape", "revise", "pass"),
            "spec_clarity": ("cut",),
        },
    )

    assert rc == 0, summary.get("status")
    observed = _golden(tmp_path, summary, backend)
    assert observed == _UNCHANGED_GOLDEN, " ".join(
        f"{key}={value}" for key, value in sorted(observed.items())
    )


# --- the rule states its backend ----------------------------------------------


def test_cut_reask_rule_states_its_backend():
    text = (
        Path(__file__).resolve().parents[1] / "docs" / "workflows" / "tier.md"
    ).read_text(encoding="utf-8")
    paragraph = next(
        block for block in text.split("\n\n")
        if "`gating_reply_and_reask_cut_without_text`" in block
    )
    flat = " ".join(paragraph.split())
    assert "only on the OpenAI-compatible backend" in flat
    assert "output_length_exhausted" in flat
    assert "once per gating rubric per tier run" in flat


def test_default_response_retry_budget_leaves_room_for_a_repair():
    # The schema-repair tests above need at least one repair per call.
    assert _DEFAULT_TIER_RESPONSE_RETRY_BUDGET >= 1
