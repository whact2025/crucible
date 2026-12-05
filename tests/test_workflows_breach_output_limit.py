# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A breach judging reply cut at the output limit, on any model.

The attack-authority and entailment reviews re-ask a reply cut at the output
limit once. When the re-ask is cut too, the round is skipped as
authority-inconclusive with the round cause ``output_limit``; it is not a
transport failure, so the breach ends ``inconclusive_authority`` (exit 3)
before any attack is written, run or defended. A Breaker reply cut twice
skips the round as Breaker-inconclusive with the same round cause, not as a
Breaker transport failure, so the breach ends ``inconclusive_breaker``.
"""

from __future__ import annotations

import json
from pathlib import Path

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    ExecutionCompleteness,
    Invocation,
    InvocationResult,
    MaxTurnsExceeded,
    Message,
    TransportError,
    Usage,
)

from tests.test_workflows_breach import (
    ScriptedBackend,
    _authority_cli,
    _authority_response,
    _breaker_with_attacks,
    _entailment_response,
    _patch_backend,
    _patch_successful_shipping_gate,
    _setup_authority_corpus,
)

_CUT = object()
_TRANSPORT = object()


class _OpenWeightScriptedBackend(ScriptedBackend):
    """The scripted breach backend on the OpenAI-compatible backend name."""

    name = "openai_compat"
    model = "example-org/open-weight-model-1"

    def invoke(self, invocation: Invocation) -> InvocationResult:
        if self._responses and self._responses[0] in (_CUT, _TRANSPORT):
            cut = self._responses.pop(0) is _CUT
            self.calls.append(invocation)
            return InvocationResult(
                final_message="",
                transcript=(Message(role="user", content=invocation.user),),
                usage=Usage(input_tokens=10, output_tokens=20, cost_usd=0.01),
                stop_reason="max_turns" if cut else "error",
                error=MaxTurnsExceeded(
                    turns_used=1,
                    turns_limit=1,
                    message="server returned finish_reason=length",
                ) if cut else TransportError(
                    http_status=None,
                    message="connection reset before a response",
                    retriable=False,
                ),
                completeness=ExecutionCompleteness(
                    token_usage_complete=True,
                    cost_complete=True,
                    terminal_complete=True,
                    trace_complete=True,
                ),
                execution_trace=BackendExecutionTrace(
                    backend=self.name,
                    requested_model=self.model,
                    events=(
                        BackendExecutionEvent(
                            sequence=0,
                            kind="terminal",
                            name="max_turns" if cut else "error",
                        ),
                    ),
                ),
            )
        return super().invoke(invocation)


def _run(tmp_path: Path, monkeypatch, responses):
    corpus, diff = _setup_authority_corpus(tmp_path)
    authority_args, _ = _authority_cli(tmp_path)
    source_before = (tmp_path / "file").read_bytes()
    scripted = _OpenWeightScriptedBackend(responses, mutate_production=True)
    _patch_backend(monkeypatch, scripted)
    _patch_successful_shipping_gate(monkeypatch)
    monkeypatch.chdir(tmp_path)

    from crucible.workflows.breach import main

    code = main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        "--response-retry-budget", "2",
        *authority_args,
    ])
    run_dir = sorted((corpus.spec_dir / "runs").glob("*breach*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    events_path = run_dir / "events.jsonl"
    events = [
        json.loads(line)
        for line in events_path.read_text().splitlines()
        if line.strip()
    ] if events_path.is_file() else []
    _CORPORA[tmp_path] = corpus
    return code, summary, scripted.calls, events, source_before


_CORPORA: dict[Path, object] = {}


def _assert_nothing_written(tmp_path: Path, calls, source_before: bytes):
    assert not any(
        "# BREACH TEST AUTHOR" in call.user
        or "# BREACH DEFENDER" in call.user
        for call in calls
    )
    assert (tmp_path / "file").read_bytes() == source_before
    assert not (tmp_path / "tests" / "test_breach.py").exists()


def test_entailment_reply_cut_is_reasked_and_its_ruling_used(
    tmp_path, monkeypatch,
):
    code, summary, calls, _, _ = _run(tmp_path, monkeypatch, [
        _breaker_with_attacks("race_a"),
        _authority_response({"race_a": "inconclusive"}),
        _CUT,
        _entailment_response({"race_a": "not_entailed"}),
    ])

    assert code == 0
    assert len(calls) == 4
    # The fresh call carries the same entailment request and the re-ask
    # feedback, which asks only for a complete replacement object.
    assert calls[3].user.startswith(calls[2].user)
    assert "return one complete replacement object" in (
        calls[3].system + calls[3].user
    )
    assert "concise complete replacement" not in (
        calls[3].system + calls[3].user
    )
    assert summary["status"] == "no_attacks"
    round_summary = summary["rounds"][0]
    assert round_summary["admitted_findings"] == 0
    assert round_summary["authority_errors"] == []
    assert "round_cause" not in round_summary


def test_entailment_reply_cut_twice_is_an_output_limit_not_transport(
    tmp_path, monkeypatch,
):
    code, summary, calls, events, source_before = _run(
        tmp_path, monkeypatch, [
            _breaker_with_attacks("race_a"),
            _authority_response({"race_a": "inconclusive"}),
            _CUT,
            _CUT,
        ],
    )

    assert code == 3
    assert len(calls) == 4
    _assert_nothing_written(tmp_path, calls, source_before)
    assert summary["status"] == "inconclusive_authority"
    assert summary["transport_failure_rounds"] == 0
    round_summary = summary["rounds"][0]
    assert round_summary["defender_classification"] == (
        "round_skipped_authority_inconclusive"
    )
    assert round_summary["skip_reason"] == "authority_inconclusive"
    assert round_summary["round_cause"] == "output_limit"
    assert round_summary["sdk_transport_failure"] is False
    assert round_summary["admitted_findings"] == 0
    assert round_summary["authority_errors"][-1] == (
        "attack-entailment output limit (finish_reason=length)"
    )
    assert not any(
        "transport failure" in error
        for error in round_summary["authority_errors"]
    )
    skipped = [
        event for event in events
        if event.get("status") == "inconclusive_authority"
    ]
    assert [event["round_cause"] for event in skipped] == ["output_limit"]


def test_authority_reply_cut_twice_is_an_output_limit_not_transport(
    tmp_path, monkeypatch,
):
    code, summary, calls, _, source_before = _run(tmp_path, monkeypatch, [
        _breaker_with_attacks("race_a"),
        _CUT,
        _CUT,
    ])

    assert code == 3
    assert len(calls) == 3
    _assert_nothing_written(tmp_path, calls, source_before)
    assert summary["status"] == "inconclusive_authority"
    assert summary["transport_failure_rounds"] == 0
    round_summary = summary["rounds"][0]
    assert round_summary["skip_reason"] == "authority_inconclusive"
    assert round_summary["round_cause"] == "output_limit"
    assert round_summary["sdk_transport_failure"] is False
    assert round_summary["authority_errors"] == [
        "attack-authority adjudicator output limit (finish_reason=length)"
    ]


def _outcome_and_lifecycle(corpus) -> tuple[dict, str]:
    from assay import LifecycleEvent

    run_dir = sorted((corpus.spec_dir / "runs").glob("*breach*"))[-1]
    outcome = json.loads((run_dir / "outcome.json").read_text())
    latest = corpus.latest_spec()
    assert latest is not None
    event = corpus.get_record(
        latest.lifecycle_event_refs[-1], as_type=LifecycleEvent,
    )
    return outcome, event.kind


def test_breaker_reply_cut_twice_is_an_output_limit_not_transport(
    tmp_path, monkeypatch,
):
    code, summary, calls, events, source_before = _run(
        tmp_path, monkeypatch, [_CUT, _CUT],
    )

    assert code == 3
    # The Breaker call and its one re-ask; no admission, author or Defender.
    assert len(calls) == 2
    assert "return one complete replacement object" in (
        calls[1].system + calls[1].user
    )
    _assert_nothing_written(tmp_path, calls, source_before)
    assert summary["status"] == "inconclusive_breaker"
    assert summary["transport_failure_rounds"] == 0
    round_summary = summary["rounds"][0]
    assert round_summary["defender_classification"] == (
        "round_skipped_breaker_inconclusive"
    )
    assert round_summary["skip_reason"] == "breaker_inconclusive"
    assert round_summary["round_cause"] == "output_limit"
    assert round_summary["sdk_transport_failure"] is False
    skipped = [
        event for event in events
        if event.get("status") == "breaker_inconclusive"
    ]
    assert [
        (event["round_cause"], event["error"]) for event in skipped
    ] == [("output_limit", "Breaker output limit (finish_reason=length)")]
    outcome, lifecycle = _outcome_and_lifecycle(_CORPORA.pop(tmp_path))
    assert outcome["detail_status"] == "inconclusive_breaker"
    assert outcome["terminal_class"] == "inconclusive"
    assert lifecycle == "abandoned"


def test_breaker_transport_failure_keeps_its_transport_typing(
    tmp_path, monkeypatch,
):
    code, summary, calls, events, _ = _run(
        tmp_path, monkeypatch, [_TRANSPORT],
    )

    assert code == 3
    assert len(calls) == 1
    assert summary["status"] == "inconclusive_transport_failed"
    assert summary["transport_failure_rounds"] == 1
    round_summary = summary["rounds"][0]
    assert round_summary["skip_reason"] == "breaker_transport"
    assert round_summary["sdk_transport_failure"] is True
    assert "round_cause" not in round_summary
    skipped = [
        event for event in events
        if event.get("status") == "breaker_inconclusive"
    ]
    assert [event["skip_reason"] for event in skipped] == [
        "breaker_transport"
    ]
    assert not any(
        "round_cause" in event or "error" in event for event in skipped
    )


def test_entailment_transport_failure_keeps_its_transport_typing(
    tmp_path, monkeypatch,
):
    code, summary, calls, _, _ = _run(tmp_path, monkeypatch, [
        _breaker_with_attacks("race_a"),
        _authority_response({"race_a": "inconclusive"}),
        _TRANSPORT,
    ])

    assert code == 3
    assert len(calls) == 3
    assert summary["status"] == "inconclusive_transport_failed"
    assert summary["transport_failure_rounds"] == 1
    round_summary = summary["rounds"][0]
    assert round_summary["skip_reason"] == "authority_inconclusive"
    assert "round_cause" not in round_summary
    assert round_summary["authority_errors"][-1] == (
        "attack-entailment transport failure"
    )
