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

import pytest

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
# A cut whose reply keeps an assistant message: empty, or with visible text.
_CUT_EMPTY = object()
_CUT_TEXT = object()
_CUTS = (_CUT, _CUT_EMPTY, _CUT_TEXT)


class _OpenWeightScriptedBackend(ScriptedBackend):
    """The scripted breach backend on the OpenAI-compatible backend name."""

    name = "openai_compat"
    model = "example-org/open-weight-model-1"

    def invoke(self, invocation: Invocation) -> InvocationResult:
        if self._responses and any(
            self._responses[0] is marker for marker in (*_CUTS, _TRANSPORT)
        ):
            marker = self._responses.pop(0)
            cut = marker is not _TRANSPORT
            self.calls.append(invocation)
            visible = {_CUT_EMPTY: "", _CUT_TEXT: "{\"findings\": ["}
            return InvocationResult(
                final_message=visible.get(marker, ""),
                transcript=(
                    (Message(role="user", content=invocation.user),)
                    + (
                        (Message(role="assistant", content=visible[marker]),)
                        if marker in visible else ()
                    )
                ),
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
    # The cut replies record no assistant message: their visible length
    # cannot be read, so no not-attacked record is written.
    assert "breaker_cut_without_text" not in round_summary
    assert not any("visible_chars" in event for event in skipped)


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
    assert not any("visible_chars" in event for event in events)
    assert "breaker_cut_without_text" not in round_summary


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


# ----------------------------------------------------------------------
# The round-0 Breaker cut twice with no visible text
# ----------------------------------------------------------------------

_CUT_WITHOUT_TEXT = {
    "schema": "crucible.breach.breaker-cut-without-text.v1",
    "round": 0,
    "role": "impl_breaker",
    "calls": 2,
    "visible_chars": [0, 0],
    "terminal_reason": "output_length_exhausted",
}


def test_breaker_cut_twice_without_text_records_the_event(
    tmp_path, monkeypatch,
):
    code, summary, calls, events, source_before = _run(
        tmp_path, monkeypatch, [_CUT_EMPTY, _CUT_EMPTY],
    )

    # Everything the breach did before is unchanged ...
    assert code == 3
    assert len(calls) == 2
    _assert_nothing_written(tmp_path, calls, source_before)
    assert summary["status"] == "inconclusive_breaker"
    assert summary["rounds_run"] == 1
    assert summary["transport_failure_rounds"] == 0
    round_summary = summary["rounds"][0]
    assert round_summary["skip_reason"] == "breaker_inconclusive"
    assert round_summary["round_cause"] == "output_limit"
    assert round_summary["sdk_transport_failure"] is False
    assert round_summary["admitted_findings"] == 0
    assert round_summary["attack_ledger"] == []
    outcome, lifecycle = _outcome_and_lifecycle(_CORPORA.pop(tmp_path))
    assert outcome["detail_status"] == "inconclusive_breaker"
    assert outcome["terminal_class"] == "inconclusive"
    assert lifecycle == "abandoned"
    # ... and the round records the cut without visible text.
    assert round_summary["breaker_cut_without_text"] == _CUT_WITHOUT_TEXT
    skipped = [
        event for event in events
        if event.get("status") == "breaker_inconclusive"
    ]
    assert [event["visible_chars"] for event in skipped] == [[0, 0]]


@pytest.mark.parametrize(
    "replies",
    [[_CUT_TEXT, _CUT_EMPTY], [_CUT_EMPTY, _CUT_TEXT], [_CUT, _CUT_EMPTY]],
    ids=["first_has_text", "second_has_text", "first_unreadable"],
)
def test_breaker_cut_with_text_or_unreadable_length_records_nothing(
    tmp_path, monkeypatch, replies,
):
    code, summary, calls, events, _ = _run(tmp_path, monkeypatch, replies)

    assert code == 3
    assert len(calls) == 2
    assert summary["status"] == "inconclusive_breaker"
    round_summary = summary["rounds"][0]
    assert round_summary["round_cause"] == "output_limit"
    assert "breaker_cut_without_text" not in round_summary
    assert not any("visible_chars" in event for event in events)


def test_breaker_cut_without_text_in_a_later_round_records_nothing(
    tmp_path, monkeypatch,
):
    """Round 0 admits an attack the Judge confirms; the round-1 Breaker is
    cut twice with no text. Only round 0 may carry the record."""

    from tests.test_workflows_breach import (
        _implementation_response,
        _judge_confirms,
        _patch_repeated_named_attack_runs,
        _setup_corpus,
    )

    corpus, diff = _setup_corpus(tmp_path)
    scripted = _OpenWeightScriptedBackend([
        _breaker_with_attacks("a1"),
        _implementation_response(),
        _implementation_response(),
        _judge_confirms("a1"),
        _CUT_EMPTY,
        _CUT_EMPTY,
    ])
    _patch_backend(monkeypatch, scripted)
    _patch_repeated_named_attack_runs(monkeypatch, "a1", 2)
    monkeypatch.chdir(tmp_path)

    from crucible.workflows.breach import main

    code = main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "2",
        "--persistence-veto-threshold", "10",
        "--response-retry-budget", "2",
    ])
    run_dir = sorted((corpus.spec_dir / "runs").glob("*breach*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text().splitlines()
        if line.strip()
    ]

    assert code == 3
    assert summary["status"] == "inconclusive_breaker"
    assert summary["rounds_run"] == 2
    first, second = summary["rounds"]
    assert first["admitted_findings"] >= 1
    assert second["round_cause"] == "output_limit"
    assert "breaker_cut_without_text" not in first
    assert "breaker_cut_without_text" not in second
    assert not any("visible_chars" in event for event in events)


def test_breaker_cut_without_text_with_an_owed_attack_records_nothing(
    tmp_path, monkeypatch,
):
    from crucible.workflows import breach as breach_mod

    from tests.test_workflows_breach_attack_deferral import (
        _authority_args,
        _destination_dag,
        _engine_directive,
        _owed_record,
    )
    from tests.test_workflows_breach_transport_reask import (
        _ISSUE,
        _setup_corpus,
    )

    dag = _destination_dag()
    corpus, diff = _setup_corpus(tmp_path, intent=_ISSUE, tier_dag=dag)
    scripted = _OpenWeightScriptedBackend([_CUT_EMPTY, _CUT_EMPTY])
    _patch_backend(monkeypatch, scripted)
    monkeypatch.chdir(tmp_path)

    code = breach_mod.main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        "--response-retry-budget", "2",
        *_authority_args(
            tmp_path,
            tier_id="t1",
            directive=_engine_directive(("file",)),
            owed_attacks=(_owed_record(dag=dag),),
        ),
    ])
    run_dir = sorted((corpus.spec_dir / "runs").glob("*breach*"))[-1]
    summary = json.loads((run_dir / "summary.json").read_text())

    assert code == 3
    assert len(scripted.calls) == 2
    assert summary["status"] == "inconclusive_breaker"
    assert "owed_attacks" in summary
    round_summary = summary["rounds"][0]
    assert round_summary["round_cause"] == "output_limit"
    assert "breaker_cut_without_text" not in round_summary


@pytest.mark.parametrize("extra_slot", [False, True], ids=["as_built", "teeth"])
@pytest.mark.parametrize(
    ("role", "prefix"),
    [
        ("breaker", ()),
        ("authority", ("breaker",)),
        ("entailment", ("breaker", "authority")),
    ],
)
def test_attack_side_calls_make_at_most_two_requests(
    tmp_path, monkeypatch, role, prefix, extra_slot,
):
    """A reply cut three times is asked for at most twice on the attack side.

    A guard of unchanged behaviour: the gating tier reviews' extra request
    never reaches these calls. Widening the shared slot turns it red, so it
    would fail if an attack-side call gained a second re-ask.
    """

    from crucible.workflows import _review as review_module

    more = 0
    if extra_slot:
        monkeypatch.setattr(review_module, "_OUTPUT_LENGTH_RETRY_BUDGET", 2)
        more = 1
    replies = {
        "breaker": _breaker_with_attacks("race_a"),
        "authority": _authority_response({"race_a": "inconclusive"}),
    }
    code, _summary, calls, _, _ = _run(tmp_path, monkeypatch, [
        *(replies[name] for name in prefix),
        _CUT_EMPTY,
        _CUT_EMPTY,
        _CUT_EMPTY,
        _CUT_EMPTY,
    ])

    assert code == 3
    assert len(calls) == len(prefix) + 2 + more
