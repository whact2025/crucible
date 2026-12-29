# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""An opt-in setting gives a planner draft one closing reply at its source limit.

With the setting on, a planner draft whose source tool call is denied at the
draft's source tool-call limit does not end at once. The denied call and every
later call of the same reply get one fixed denial result, in emitted order,
after the real results of the earlier calls; none of them is dispatched. Then
exactly one request without tools asks for the closing reply, with the
draft's response schema and the call's per-reply output limit. The reply is
offered to the draft's unchanged strict plan decode only when it has text, a
finish reason other than the output limit, and the call is within its budget.
A reply that is kept ends the call normally; anything else ends the call as
the denial does without the setting. No re-ask and no other request follows.

With the setting off (the default) every request, prompt and record is as
before. Every other kind of denial ends exactly as before.

The request bodies of the closing request and of today's forced request after
cut replies are captured at the HTTP transport of the adapter's own client and
pinned byte for byte against committed files. When a committed body file is
absent, the pin test prints one ``BODY <file> <sha256> <base64>`` line and
fails; it never writes the file. Every name, text and model id is made up.
"""

from __future__ import annotations

import argparse
import base64
import contextlib
import hashlib
import inspect
import json
import os
import subprocess
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from assay import Invocation, MaxTurnsExceeded
from assay.canonical import parse
from assay.corpus.store import Corpus
from assay.primitives.plan import _serialize_tier_dag

from crucible.backends import openai_compat
from crucible.common.cost import CostAccumulator
from crucible.rubrics import load
from crucible.tools._dispatch_budget import (
    BoundedReadOnlyToolSet,
    ProgressBoundedMutatingToolSet,
    ToolDispatchBudgetExceeded,
)
from crucible.tools.source import build_source_tools
from crucible.workflows import _plan_competition as competition
from crucible.workflows import architect
from crucible.workflows import deepswe as wf
from crucible.workflows._development_budget import DevelopmentBudgetLedger

from tests.test_backends_openai_compat import (
    _CutToolSet,
    _policy,
    _StubToolSet,
    _stub_response,
    _tool_call,
)
from tests.test_plan_competition import Pool, _dag, _repo
from tests.test_plan_selection import _spec
from tests.test_workflows_deepswe import _build_corpus
from tests.transport_loss_play import sdk_connection_error

# ---------- the route values the pinned bodies carry (one block) ----------

# A made-up model id, zero-priced below; and a made-up priced one.
_MODEL = "placeholder-model"
_PRICED = "placeholder-priced-model"
# The planner's per-reply output limit (the adapter default), no effort field
# and no schema keyword left out.
_ROUTE = {
    "max_tokens": 16_384,
    "reasoning_effort": None,
    "provider_schema_omit_keywords": None,
}

# ---------- fixed facts of the setting ----------

_LABEL = "source_limit_closing_reply"
_CONTINUATION_PREFIX = "output_limit_continuation_round_"
_DENIED = (
    "ERROR: the source tool-call limit of this call is reached; this call "
    "was not run, and no later call of this reply is run."
)
_TODAYS_SENTENCE = "A denied call terminally ends planning; never test the boundary. "
_CLOSING_SENTENCE = (
    "A call denied at the source tool-call limit is not dispatched, and no "
    "later call of the same reply is dispatched; source reading then ends, "
    "and one closing request without tools follows when the call's budget "
    "and time allow it, in which only the required structured candidate can "
    "be returned. Any other denied call terminally ends planning. Never test "
    "the boundary. "
)
_LIMIT_MESSAGE = (
    "OpenAI tool loop stopped at a terminal dispatch boundary: planner "
    "tool-call limit exhausted (3/3 active, 3 total); underlying dispatch was "
    "not started"
)
_FIXTURES = Path(__file__).parent / "fixtures"
_FIXED_DATE = "2001-02-03T04:05:06+00:00"

# What the base sends and records, digested (see ``_evidence``), for scripts
# the setting must leave as they are.
_BASE_DIGESTS = {
    "denied_off": (
        "16d9f6d8d48769c7a6c7941a50bbffa4"
        "833f1d0e89afc5ccf3ba9595d3ae7d6e"
    ),
    "closed": (
        "c6df1c93508f3e40f62581715ffe3c53"
        "e5ef2a5bcfaab9a857a32122ab0add02"
    ),
    "result_bytes": (
        "80414ca26e97f3b58af8bb21f6376826"
        "0abf5d39236bd64aa85cbf07cfa1345e"
    ),
    "tranche": (
        "1cba4bb11d1f0bc4efd66d83eae186a4"
        "20aee528bcd62b0b13e31164c5e7c9f6"
    ),
    "cut": (
        "1d66787031d66c36dfaac560f8fc644b"
        "324ae44e0e2539286ca8d0b6531cd38c"
    ),
    "cut_reask": (
        "974fc0986ab37262c4581f672651924d"
        "b79b936887a0d8040396e830d3fd21eb"
    ),
    "turn_limit": (
        "40292125a059bb3b413d5641e1203e7e"
        "8d62cd6c0220854dba92e21a35b30771"
    ),
    "carried_cut_off": (
        "4aaf16c8294547f10885b796760beb35"
        "69ba6396147d072caa105a04db2bbd3a"
    ),
}


# The pricing table the test run itself names, if any.
_RUN_PRICING = os.environ.get("CRUCIBLE_PRICING_CONFIG")


@pytest.fixture(autouse=True)
def _priced_placeholders(monkeypatch, tmp_path_factory):
    for name in (
        "INFER_BASE_URL", "INFER_AUTH_TOKEN",
        "CRUCIBLE_LOCAL_URL", "CRUCIBLE_LOCAL_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    pricing = tmp_path_factory.mktemp("pricing") / "pricing.yaml"
    pricing.write_text(
        f"{_MODEL}:\n  input_per_mtok: 0\n  output_per_mtok: 0\n"
        f"{_PRICED}:\n  input_per_mtok: 1000000\n  output_per_mtok: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


def _opt(fn, name: str, on: bool) -> dict:
    """``{name: True}`` when ``on`` and ``fn`` takes ``name``, else ``{}``."""

    return {name: True} if on and name in inspect.signature(fn).parameters else {}


def _closing():
    return getattr(
        openai_compat, "source_limit_closing_reply", contextlib.nullcontext,
    )


def _plan_text(label: str = "plan_1") -> str:
    return _serialize_tier_dag(_dag(label)).decode()


# ---------- one draft call through the real adapter (scripted client) ----------


def _call(index: int):
    return _tool_call(f"call_{index}", "lookup", json.dumps({"q": f"item {index}"}))


def _reply(text, *, calls=None, finish="stop", reasoning=None, out=20, model=_MODEL):
    return _stub_response(
        text,
        tool_calls=calls,
        finish_reason=finish,
        reasoning_content=reasoning,
        out_tokens=out,
        model=model,
    )


def _denied(*closing, mid_batch=False, model=_MODEL):
    """Two calls, then a reply whose second call is denied at the limit."""

    second = [_call(3), _call(4)] + ([_call(5)] if mid_batch else [])
    return [
        _reply(None, calls=[_call(1), _call(2)], finish="tool_calls", model=model),
        _reply("last reads", calls=second, finish="tool_calls", model=model),
        *closing,
    ]


def _draft_call(
    tmp_path,
    replies,
    *,
    setting: bool,
    model: str = _MODEL,
    budget_usd: float | None = None,
    retry_budget: int = 2,
    max_calls: int = 3,
    tranches: tuple[int, ...] | None = None,
    max_result_bytes: int = 100_000,
    closed: bool = False,
    max_turns: int = 8,
    ledger_wrap=None,
):
    _, root, _, spec = _repo(tmp_path)
    script = list(replies)
    bodies: list[dict] = []

    def create(**kwargs):
        bodies.append(json.loads(json.dumps(
            {key: value for key, value in kwargs.items() if key != "timeout"},
            default=repr,
        )))
        reply = script.pop(0)
        if isinstance(reply, BaseException):
            raise reply
        return reply

    inner = _StubToolSet()
    toolset = BoundedReadOnlyToolSet(
        inner,
        max_calls=max_calls,
        max_result_bytes=max_result_bytes,
        call_tranches=tranches or (max_calls,),
    )
    if closed:
        toolset.close_source_authority()
    adapter = openai_compat.OpenAIBackend(
        model=model, capability="read_only", **_ROUTE,
    )
    adapter.attach_toolset(toolset)
    adapter._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    record: dict = {}
    finalization = competition._draft_finalization(
        spec, root, record,
        **_opt(competition._draft_finalization, "source_limit_closing", setting),
    )
    draft = competition._DraftBackend(
        adapter if ledger_wrap is None else ledger_wrap(adapter),
        spec,
        toolset,
        finalization,
        continued_cuts=[],
        **_opt(competition._DraftBackend.__init__, "closing_reply", setting),
    )
    result = draft.invoke(
        Invocation(
            system="s",
            user="u",
            tools=None,
            max_turns=max_turns,
            budget_usd=budget_usd,
            policy=_policy(retry_budget, timeout_seconds=600.0),
        )
    )
    assert getattr(openai_compat, "_SOURCE_LIMIT_CLOSING_REPLY", None) is None or (
        openai_compat._SOURCE_LIMIT_CLOSING_REPLY.get() is False
    )
    return SimpleNamespace(
        result=result, record=record, bodies=bodies, inner=inner,
        ledger=toolset, left=script, spec=spec, tmp=tmp_path,
    )


def _request_names(result) -> list[str]:
    return [
        event.name
        for event in result.execution_trace.events
        if event.kind == "request"
    ]


def _is_closing_request(body: dict) -> bool:
    return (
        "tools" not in body
        and "response_format" in body
        and body["max_tokens"] == _ROUTE["max_tokens"]
        and body["messages"][-1]
        == {"role": "user", "content": openai_compat._FORCED_AFTER_LOOP_NUDGE}
    )


def _assert_ends_at_the_limit(result, *, turns_used: int = 2) -> None:
    """Today's ending of a draft denied at its source limit."""

    assert result.stop_reason == "tool_budget_exhausted"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert result.error.turns_used == turns_used
    assert result.error.message == _LIMIT_MESSAGE


def _closing_entries(record) -> list[dict]:
    return record.get("source_limit_closing_replies", [])


def _evidence(run) -> str:
    """One digest of what a draft call sent, recorded and returned."""

    result = run.result
    error = result.error
    payload = {
        "bodies": run.bodies,
        "record": run.record,
        "stop_reason": result.stop_reason,
        "error": None if error is None else [
            type(error).__name__, str(getattr(error, "message", error)),
        ],
        "final_message": result.final_message,
        "transcript": [[m.role, m.content] for m in result.transcript],
        "events": [[e.kind, e.name] for e in result.execution_trace.events],
        "dispatched": run.inner.dispatched,
        "left": len(run.left),
    }
    text = json.dumps(payload, sort_keys=True, default=repr)
    text = text.replace(run.spec.project_context.base_commit, "<base>")
    text = text.replace(str(run.tmp), "<tmp>")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _assert_base_digest(key: str, digest: str) -> None:
    assert _BASE_DIGESTS[key] == digest, f"{key} digest {digest}"


# ---------- (a) the order of the messages ----------


@pytest.mark.parametrize("mid_batch", [False, True])
def test_the_denial_results_follow_the_real_results_in_emitted_order(
    tmp_path, mid_batch,
):
    run = _draft_call(
        tmp_path,
        _denied(_reply(_plan_text()), mid_batch=mid_batch),
        setting=True,
    )

    assert len(run.bodies) == 3
    closing = run.bodies[2]
    assert _is_closing_request(closing)
    messages = closing["messages"]
    assert [m["role"] for m in messages] == [
        "system", "user",
        "assistant", "tool", "tool",
        "assistant", "tool", "tool", *(["tool"] if mid_batch else []),
        "user",
    ]
    tool_messages = [m for m in messages if m["role"] == "tool"]
    ids = ["call_1", "call_2", "call_3", "call_4"] + (
        ["call_5"] if mid_batch else []
    )
    assert [m["tool_call_id"] for m in tool_messages] == ids
    # The real results of the earlier calls, then the fixed denial.
    assert all(_DENIED not in m["content"] for m in tool_messages[:3])
    assert [m["content"] for m in tool_messages[3:]] == [_DENIED] * (
        2 if mid_batch else 1
    )
    assert _replay_order_holds(messages)


# ---------- (b) a denied call in mid-batch ----------


def test_a_call_after_the_denied_one_is_never_dispatched(tmp_path):
    run = _draft_call(
        tmp_path,
        _denied(_reply(_plan_text()), mid_batch=True),
        setting=True,
    )

    assert len(run.bodies) == 3 and _is_closing_request(run.bodies[2])
    # Three calls dispatched; the denied one reached the ledger and was
    # refused; the one after it reached neither.
    assert run.inner.dispatched == [
        ("lookup", {"q": "item 1"}),
        ("lookup", {"q": "item 2"}),
        ("lookup", {"q": "item 3"}),
    ]
    snapshot = run.ledger.snapshot()
    assert snapshot.calls_used == 3
    assert snapshot.denied_calls == 1
    assert snapshot.exhausted_by == "call_count"
    tool_ids = [
        m["tool_call_id"] for m in run.bodies[2]["messages"] if m["role"] == "tool"
    ]
    assert tool_ids[-2:] == ["call_4", "call_5"]


# ---------- (c) one request ----------


def test_a_refused_closing_reply_gets_no_reask(tmp_path):
    run = _draft_call(
        tmp_path,
        _denied(_reply("not a plan"), _reply(_plan_text())),
        setting=True,
    )

    assert len(run.bodies) == 3
    assert _is_closing_request(run.bodies[2])
    assert len(run.left) == 1
    assert _request_names(run.result) == [
        "tool_round_1_attempt_1",
        "tool_round_2_attempt_1",
        f"{_LABEL}_attempt_1",
    ]
    _assert_ends_at_the_limit(run.result)
    assert _closing_entries(run.record) == [
        {
            "outcome": "refused",
            "finish_reason": "stop",
            "offered": True,
            "kept": False,
            "refusal_kind": "strict_json",
        }
    ]


def test_an_unserved_attempt_is_sent_again_as_the_same_request(tmp_path):
    run = _draft_call(
        tmp_path,
        _denied(
            sdk_connection_error(),
            _reply(_plan_text()),
            _reply(_plan_text("plan_2")),
        ),
        setting=True,
        retry_budget=3,
    )

    # Two sends after the denial: attempts 1 and 2 of one request, the same
    # body; no attempt 3 and the third reply never taken.
    assert len(run.bodies) == 4
    assert run.bodies[2] == run.bodies[3]
    assert _is_closing_request(run.bodies[3])
    assert len(run.left) == 1
    names = _request_names(run.result)
    assert names[2:] == [f"{_LABEL}_attempt_1", f"{_LABEL}_attempt_2"]
    assert f"{_LABEL}_attempt_3" not in names
    assert run.result.error is None
    assert run.result.final_message == _plan_text()


# ---------- (d) a closing reply that is not offered ----------


@pytest.mark.parametrize(
    "closing,outcome,finish",
    [
        (_reply(_plan_text(), finish="length"), "cut", "length"),
        (_reply(""), "no_text", "stop"),
        (_reply(None), "no_text", "stop"),
        (_reply(_plan_text(), finish=None), "no_finish_reason", None),
    ],
)
def test_a_closing_reply_that_cannot_be_kept_is_not_offered(
    tmp_path, closing, outcome, finish,
):
    run = _draft_call(tmp_path, _denied(closing), setting=True)

    # The closing request was sent; its reply was not offered to the decode.
    assert len(run.bodies) == 3 and _is_closing_request(run.bodies[2])
    _assert_ends_at_the_limit(run.result)
    assert _closing_entries(run.record) == [
        {"outcome": outcome, "finish_reason": finish, "offered": False, "kept": False}
    ]


def test_a_closing_reply_past_the_budget_is_not_offered(tmp_path):
    # Each reply costs 10 USD: 20 spent before the closing request, 30 after.
    run = _draft_call(
        tmp_path,
        _denied(_reply(_plan_text(), model=_PRICED), model=_PRICED),
        setting=True,
        model=_PRICED,
        budget_usd=25.0,
    )

    assert len(run.bodies) == 3 and _is_closing_request(run.bodies[2])
    assert run.result.stop_reason == "tool_budget_exhausted"
    assert run.result.usage.cost_usd == pytest.approx(30.0)
    assert _closing_entries(run.record) == [
        {
            "outcome": "past_budget",
            "finish_reason": "stop",
            "offered": False,
            "kept": False,
        }
    ]


def test_no_closing_request_is_sent_once_the_budget_is_spent(tmp_path):
    run = _draft_call(
        tmp_path,
        _denied(_reply(_plan_text(), model=_PRICED), model=_PRICED),
        setting=True,
        model=_PRICED,
        budget_usd=15.0,
    )

    assert len(run.bodies) == 2
    assert len(run.left) == 1
    _assert_ends_at_the_limit(run.result)
    assert _closing_entries(run.record) == [
        {
            "outcome": "not_sent_budget",
            "finish_reason": None,
            "offered": False,
            "kept": False,
        }
    ]


# ---------- (e) the ending of its own ----------


def test_a_kept_closing_reply_ends_the_call_with_its_own_ending(tmp_path):
    run = _draft_call(
        tmp_path, _denied(_reply(_plan_text())), setting=True,
    )

    assert len(run.bodies) == 3
    assert run.result.error is None
    assert run.result.stop_reason == "end_turn"
    assert run.result.final_message == _plan_text()
    assert _closing_entries(run.record) == [
        {"outcome": "kept", "finish_reason": "stop", "offered": True, "kept": True}
    ]
    # Never an ending of the cut path or a natural end.
    assert run.record["natural_end_kept"] is False
    assert len(run.record["forced_calls"]) == 1
    text = json.dumps(run.record)
    for name in (
        "after_output_cut", "kept_after_cut", "forced_finish_reason",
        "keep_offered", "reask_offered", "reask_outcome",
    ):
        assert name not in text


def test_the_after_cut_fields_are_unchanged_beside_a_closing_reply(tmp_path):
    # A refused closing reply records only its own entry.
    run = _draft_call(tmp_path, _denied(_reply("not a plan")), setting=True)

    assert set(run.record) == {
        "natural_end_kept",
        "natural_end_unwrapped",
        "forced_calls",
        "source_limit_closing_replies",
    }
    assert set(run.record["forced_calls"][0]) == {
        "natural_slice_ids",
        "natural_reference_ids",
        "forced_slice_ids",
        "lost_slice_ids",
    }


# ---------- (f) a later planner call refused on its allowance ----------


def test_a_later_planner_call_refused_on_its_output_allowance_is_recorded(
    tmp_path,
):
    ledger = DevelopmentBudgetLedger(
        wf._deepswe_development_budget_policy(
            12.0, planner_count=3, planner_output_limit_continuation=True,
        )
    )
    allowance = 10 * _ROUTE["max_tokens"] * (
        1 + openai_compat.OUTPUT_LIMIT_CUT_BOUND
    )
    wrapped = []

    def wrap(adapter):
        wrapped.append(ledger.wrap("architect_planner", adapter))
        return wrapped[-1]

    # The two tool-call replies spend 20 output tokens each; the closing
    # reply spends the rest of the planner role's derived output allowance.
    run = _draft_call(
        tmp_path,
        _denied(_reply(_plan_text(), out=allowance - 40)),
        setting=True,
        budget_usd=12.0,
        ledger_wrap=wrap,
    )

    assert run.result.error is None
    assert _closing_entries(run.record)[0]["outcome"] == "kept"
    later = wrapped[0].invoke(
        Invocation(system="s", user="u", tools=None, max_turns=1, budget_usd=12.0)
    )
    assert later.error is not None
    assert later.error.message == (
        "role allocation exhausted before transport: output_tokens"
    )
    summary = ledger.to_summary()["roles"]["architect_planner"]
    assert summary["exhausted_by"] == "output_tokens"
    assert len(run.bodies) == 3


# ---------- (g) exclusive by role with the write turn at the read limit ----------


def test_the_setting_cannot_be_entered_inside_the_write_turn():
    with openai_compat.read_limit_write_turn():
        with pytest.raises(ValueError, match="read_limit_write_turn"):
            with _closing()():
                pass
    with openai_compat.read_limit_write_turn(before_any_write=True):
        with pytest.raises(ValueError, match="read_limit_write_turn"):
            with _closing()():
                pass


def test_a_draft_inside_the_write_turn_ends_at_its_denial(tmp_path):
    # The same draft with the same contexts outside the write turn gets its
    # closing request; inside the write turn it ends at its denial.
    outside, outside_record, outside_result = _draft_in_contexts(
        tmp_path / "outside", write_turn=False,
    )
    assert len(outside) == 3
    assert _is_closing_request(json.loads(json.dumps(
        {k: v for k, v in outside[2].items() if k != "timeout"}, default=repr,
    )))
    assert outside_result.stop_reason == "end_turn"
    assert [e["outcome"] for e in _closing_entries(outside_record)] == ["kept"]

    sent, record, result = _draft_in_contexts(tmp_path / "inside", write_turn=True)

    assert len(sent) == 2
    _assert_ends_at_the_limit(result)
    assert _closing_entries(record) == []


def _draft_in_contexts(tmp_path, *, write_turn: bool):
    tmp_path.mkdir(parents=True)
    _, root, _, spec = _repo(tmp_path)
    script = _denied(_reply(_plan_text()))
    sent = []

    def create(**kwargs):
        sent.append(kwargs)
        return script.pop(0)

    toolset = BoundedReadOnlyToolSet(
        _StubToolSet(), max_calls=3, max_result_bytes=100_000,
    )
    adapter = openai_compat.OpenAIBackend(
        model=_MODEL, capability="read_only", **_ROUTE,
    )
    adapter.attach_toolset(toolset)
    adapter._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    record: dict = {}
    finalization = competition._draft_finalization(
        spec, root, record,
        **_opt(competition._draft_finalization, "source_limit_closing", True),
    )
    with contextlib.ExitStack() as stack:
        stack.enter_context(openai_compat.planner_draft_finalization(finalization))
        stack.enter_context(openai_compat.output_limit_continuation())
        stack.enter_context(_closing()())
        if write_turn:
            stack.enter_context(openai_compat.read_limit_write_turn())
        result = adapter.invoke(
            Invocation(
                system="s", user="u", tools=None, max_turns=8, budget_usd=None,
                response_schema=competition._tier_dag_response_schema(),
            )
        )
    return sent, record, result


def _implementer(replies, *, closing: bool):
    class _Writes(_CutToolSet):
        def dispatch(self, name, args):
            self.dispatched.append((name, args))
            return "context" if name == "lookup" else "OK: applied"

    def wreply(*names, text=""):
        calls = [
            _tool_call(
                f"c{index}", name,
                '{"patch":"p"}' if name == "apply_patch" else "{}",
            )
            for index, name in enumerate(names)
        ]
        return _reply(
            text, calls=calls or None, finish="tool_calls" if calls else "stop",
        )

    inner = _Writes()
    backend = openai_compat.OpenAIBackend(model=_MODEL, capability="workspace_write")
    backend.attach_toolset(
        ProgressBoundedMutatingToolSet(inner, max_consecutive_read_calls=2)
    )
    script = [wreply(*names) for names in replies] + [_reply("DONE")]
    sent: list[dict] = []

    def create(**kwargs):
        sent.append(json.loads(json.dumps(
            {k: v for k, v in kwargs.items() if k != "timeout"}, default=repr,
        )))
        return script.pop(0)

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    finalization = openai_compat.PlannerDraftFinalization(
        accepts=lambda text: None,
        record_forced=lambda natural, forced: None,
        **(
            {"closes_after_source_limit": lambda *args: True}
            if "closes_after_source_limit"
            in openai_compat.PlannerDraftFinalization.__dataclass_fields__
            else {}
        ),
    )
    with contextlib.ExitStack() as stack:
        if closing:
            stack.enter_context(
                openai_compat.planner_draft_finalization(finalization)
            )
            stack.enter_context(_closing()())
        stack.enter_context(openai_compat.read_limit_write_turn())
        result = backend.invoke(
            Invocation(system="s", user="u", tools=None, max_turns=30, budget_usd=None)
        )
    return result, inner.dispatched, sent


def test_the_write_turn_acts_alone_in_an_implementer_call():
    replies = [("lookup", "lookup", "lookup"), ("apply_patch",)]
    alone = _implementer(replies, closing=False)
    beside = _implementer(replies, closing=True)

    assert beside[2] == alone[2]
    assert beside[1] == alone[1]
    assert beside[0].stop_reason == alone[0].stop_reason == "end_turn"
    assert len(alone[2]) == 3
    assert alone[2][1]["tool_choice"] == "required"


# ---------- (h) the contract text ----------


def _contract(closing_reply: bool) -> str:
    toolset = BoundedReadOnlyToolSet(
        _StubToolSet(), max_calls=32, max_result_bytes=100_000,
    )
    method = toolset.source_budget_contract_text
    return method(**_opt(method, "closing_reply", closing_reply))


def test_the_contract_text_changes_only_for_a_closing_reply():
    today = _contract(False)
    closing = _contract(True)

    assert _TODAYS_SENTENCE in today and _CLOSING_SENTENCE not in today
    assert closing == today.replace(_TODAYS_SENTENCE, _CLOSING_SENTENCE)
    assert "is not dispatched" in closing
    assert "Never test the boundary." in closing
    # Only the denial at the source tool-call limit gets the closing request;
    # any other denial still ends planning, and the text says so.
    assert "A call denied at the source tool-call limit is not" in closing
    assert "Any other denied call terminally ends planning." in closing
    assert "A denied call is not dispatched" not in closing


def _planning_wrap(usage, *, closing: bool):
    product = getattr(architect, "_competition_planning_backend", None)

    def wrap(role, backend, toolset):
        if product is not None:
            return product(
                role, backend, toolset, usage=usage,
                **({"source_limit_closing_reply": True} if closing else {}),
            )
        # The base's observer body.
        return architect._PlanningUsageBackend(
            backend, role=role, usage=usage,
            tool_budget=(
                toolset if isinstance(toolset, BoundedReadOnlyToolSet) else None
            ),
        )

    return wrap


class _Seen:
    """A backend that keeps the invocation it gets."""

    name = "seen"
    model = _MODEL
    capability = "read_only"

    def __init__(self, gives: bool | None):
        if gives is not None:
            self.gives_source_limit_closing_reply = gives
        self.invocations = []

    def invoke(self, invocation):
        self.invocations.append(invocation)
        raise RuntimeError("seen")


@pytest.mark.parametrize(
    "closing,gives,expected",
    [
        (True, True, _CLOSING_SENTENCE),
        (True, None, _TODAYS_SENTENCE),
        (True, False, _TODAYS_SENTENCE),
        (False, True, _TODAYS_SENTENCE),
    ],
)
def test_the_planning_wrapper_asks_for_the_closing_contract_only_where_it_acts(
    closing, gives, expected,
):
    backend = _Seen(gives)
    toolset = BoundedReadOnlyToolSet(
        _StubToolSet(), max_calls=32, max_result_bytes=100_000,
    )
    tracked = _planning_wrap(CostAccumulator(), closing=closing)(
        "architect_planner", backend, toolset,
    )
    with pytest.raises(RuntimeError, match="seen"):
        tracked.invoke(
            Invocation(system="s", user="u", tools=None, max_turns=1, budget_usd=1.0)
        )

    system = backend.invocations[0].system
    assert expected in system
    other = _CLOSING_SENTENCE if expected == _TODAYS_SENTENCE else _TODAYS_SENTENCE
    assert other not in system


def test_only_the_tool_loop_adapter_gives_the_closing_reply():
    from crucible.backends import claude, codex, deepseek, kimi

    assert getattr(
        openai_compat.OpenAIBackend, "gives_source_limit_closing_reply", False,
    ) is True
    for module in (claude, codex, deepseek, kimi):
        for value in vars(module).values():
            if isinstance(value, type) and value is not openai_compat.OpenAIBackend:
                assert getattr(
                    value, "gives_source_limit_closing_reply", False,
                ) is not True


# ---------- (j) the setting off ----------


def test_with_the_setting_off_a_denied_draft_ends_as_before(tmp_path):
    off = _draft_call(tmp_path / "off", _denied(_reply(_plan_text())), setting=False)

    assert len(off.bodies) == 2
    assert len(off.left) == 1
    _assert_ends_at_the_limit(off.result)
    assert off.record == {
        "natural_end_kept": False,
        "natural_end_unwrapped": False,
        "forced_calls": [],
    }
    _assert_base_digest("denied_off", _evidence(off))


def test_the_setting_off_builds_the_draft_exactly_as_before(tmp_path):
    _, root, _, spec = _repo(tmp_path)
    record: dict = {}
    finalization = competition._draft_finalization(spec, root, record)

    assert finalization.accepts is not None
    assert getattr(finalization, "closes_after_source_limit", None) is None
    assert record == {
        "natural_end_kept": False,
        "natural_end_unwrapped": False,
        "forced_calls": [],
    }
    assert "_SOURCE_LIMIT_CLOSING_REPLY" not in vars(openai_compat) or (
        openai_compat._SOURCE_LIMIT_CLOSING_REPLY.get() is False
    )


# ---------- (k) every other denial kind ----------


@pytest.mark.parametrize(
    "kind,options,requests",
    [
        ("closed", {"closed": True}, 1),
        ("result_bytes", {"max_result_bytes": 10}, 1),
        ("tranche", {"max_calls": 6, "tranches": (3, 3)}, 2),
    ],
)
def test_every_other_denial_ends_as_before(tmp_path, kind, options, requests):
    runs = {
        setting: _draft_call(
            tmp_path / str(setting),
            _denied(_reply(_plan_text())),
            setting=setting,
            **options,
        )
        for setting in (False, True)
    }

    for run in runs.values():
        assert len(run.bodies) == requests
        assert run.result.stop_reason == "tool_budget_exhausted"
        assert _closing_entries(run.record) == []
    assert _evidence(runs[True]) == _evidence(runs[False])
    _assert_base_digest(kind, _evidence(runs[False]))


def test_surrogate_argument_cannot_reopen_a_closed_draft(tmp_path):
    call = _tool_call("call_1", "lookup", r'{"q":"\ud800"}')
    run = _draft_call(
        tmp_path,
        [_reply(None, calls=[call], finish="tool_calls"), _reply(_plan_text())],
        setting=True, closed=True,
    )
    assert run.inner.dispatched == []
    assert run.ledger.snapshot().denied_calls == 1
    assert run.result.stop_reason == "tool_budget_exhausted"
    assert len(run.bodies) == len(run.left) == 1


def test_repeating_reads_stop_the_batch_without_a_closing_request(tmp_path):
    calls = [
        _tool_call(f"call_{i}", "lookup", '{"q":"same"}')
        for i in range(6)
    ]
    calls.append(_call(7))
    run = _draft_call(
        tmp_path,
        [_reply(None, calls=calls, finish="tool_calls"), _reply(_plan_text())],
        setting=True, max_calls=16,
    )
    assert run.inner.dispatched == [("lookup", {"q": "same"})] * 5
    assert run.ledger.snapshot().denied_repeated_reads == 1
    assert run.result.stop_reason == "tool_budget_exhausted"
    assert len(run.bodies) == len(run.left) == 1
    assert _closing_entries(run.record) == []


def test_only_the_denial_at_the_total_call_limit_says_so():
    from crucible.tools._dispatch_budget import _SharedDispatchBudget

    def denial(**limits):
        budget = _SharedDispatchBudget(**limits)
        tools = _StubToolSet()
        with pytest.raises(ToolDispatchBudgetExceeded) as exc:
            for _ in range(10):
                budget.dispatch(tools, "lookup", {})
        return exc.value

    at_limit = denial(max_calls=2, max_result_bytes=1_000, call_tranches=(2,))
    tranche = denial(max_calls=4, max_result_bytes=1_000, call_tranches=(2, 2))
    result_bytes = denial(max_calls=9, max_result_bytes=5, call_tranches=(9,))

    assert getattr(at_limit, "at_source_call_limit", None) is True
    assert getattr(tranche, "at_source_call_limit", None) is False
    assert getattr(result_bytes, "at_source_call_limit", None) is False
    assert ToolDispatchBudgetExceeded("x").at_source_call_limit is False


# ---------- (m) no figure moves ----------


def test_no_figure_or_derivation_moves():
    assert openai_compat.OUTPUT_LIMIT_CUT_BOUND == 3
    assert wf.DEFAULT_PLANNER_TOOL_CALL_LIMIT == 32
    assert "planner_source_limit_closing_reply" not in inspect.signature(
        wf._deepswe_development_budget_policy
    ).parameters
    policy = wf._deepswe_development_budget_policy(
        12.0, planner_count=3, planner_output_limit_continuation=True,
    )
    planner = next(r for r in policy.roles if r.role == "architect_planner")
    assert planner.max_output_tokens == 10 * 16_384 * 4
    assert planner.max_wall_seconds == 3_600.0 * 4
    assert openai_compat._FORCED_AFTER_LOOP_NUDGE == (
        "Tool exploration is complete. Produce the final answer now in the "
        "exact structured format the system prompt requires. Return only that "
        "final structured response."
    )


# ---------- (n) the cut path, its re-ask and the turn-limit path ----------


def _cut(text="partial plan", reasoning=None):
    return _reply(text, finish="length", reasoning=reasoning)


@pytest.mark.parametrize(
    "kind,replies,max_turns",
    [
        ("cut", [_cut(), _cut(), _cut(), _reply(_plan_text())], 8),
        (
            "cut_reask",
            [_cut(), _cut(), _cut(), _reply("not a plan"), _reply(_plan_text())],
            8,
        ),
        (
            "turn_limit",
            [
                _reply(None, calls=[_call(1)], finish="tool_calls"),
                _reply(None, calls=[_call(2)], finish="tool_calls"),
                _reply(_plan_text()),
            ],
            2,
        ),
    ],
)
def test_the_cut_path_and_the_turn_limit_path_are_unchanged(
    tmp_path, kind, replies, max_turns,
):
    runs = {
        setting: _draft_call(
            tmp_path / str(setting), list(replies), setting=setting,
            max_turns=max_turns,
        )
        for setting in (False, True)
    }

    for run in runs.values():
        assert not run.left
        assert _closing_entries(run.record) == []
        assert f"{_LABEL}_attempt_1" not in _request_names(run.result)
    assert _evidence(runs[True]) == _evidence(runs[False])
    _assert_base_digest(kind, _evidence(runs[False]))


# ---------- the real planner path, captured at the transport ----------


class _InventedSource:
    """The real source tools' catalog; every result is made up."""

    def __init__(self, real):
        self._real = real
        self.dispatched = []

    def to_anthropic_tools(self):
        return self._real.to_anthropic_tools()

    def to_openai_tools(self):
        return self._real.to_openai_tools()

    def dispatch(self, name, arguments):
        self.dispatched.append((name, arguments))
        line = arguments.get("start_line", 1) if isinstance(arguments, dict) else 1
        return f"{line}: invented source line {line}"

    def __getattr__(self, name):
        return getattr(self._real, name)


def _source_tools(context):
    return BoundedReadOnlyToolSet(
        _InventedSource(build_source_tools(context)),
        max_calls=3,
        max_result_bytes=200_000,
        call_tranches=(3,),
    )


def _completion(index, *, text=None, calls=(), finish="tool_calls",
                reasoning=None, out=20):
    message: dict = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = [
            {
                "id": f"call_{n}",
                "type": "function",
                "function": {
                    "name": "read_source",
                    "arguments": json.dumps(
                        {"file_path": "src/thing.py", "start_line": n}
                    ),
                },
            }
            for n in calls
        ]
    if reasoning:
        message["reasoning_content"] = f"invented reasoning of reply {index}"
    return {
        "id": f"reply-{index}",
        "object": "chat.completion",
        "created": 0,
        "model": _MODEL,
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": out,
            "total_tokens": 10 + out,
        },
    }


class _AdapterPool(Pool):
    """Drafts lease the real adapter on a scripted transport; reviews do not."""

    def __init__(self, scripts):
        super().__init__()
        self.scripts = {label: list(script) for label, script in scripts.items()}
        self.sent: dict[str, list[bytes]] = {}
        self.log_dirs: dict[str, Path] = {}
        self.toolsets: dict[str, object] = {}
        for label in ("plan_1", "plan_2", "plan_3"):
            self.drafts[label] = _plan_text(label)

    def new_exclusive(self, role, *, log_dir, cwd, toolset=None, **kwargs):
        label = Path(log_dir).name
        if label not in self.scripts:
            return super().new_exclusive(
                role, log_dir=log_dir, cwd=cwd, toolset=toolset, **kwargs,
            )
        adapter = openai_compat.OpenAIBackend(
            model=_MODEL,
            base_url="https://example.invalid/v1",
            api_key="placeholder",
            capability="read_only",
            log_dir=log_dir,
            **_ROUTE,
        )
        adapter.attach_toolset(toolset, context_budget=kwargs.get("context_budget"))
        client = adapter._get_client()
        script = self.scripts[label]
        sent = self.sent.setdefault(label, [])
        self.log_dirs[label] = Path(log_dir)
        self.toolsets[label] = toolset

        def handler(request):
            sent.append(request.content)
            return httpx.Response(200, json=script.pop(0))

        client._client = httpx.Client(transport=httpx.MockTransport(handler))
        self.backends.append(adapter)
        return adapter


def _fixed_repo(tmp_path):
    """A repository whose commit is the same on every run."""

    workspace = tmp_path / "workspace"
    (workspace / "src").mkdir(parents=True)
    (workspace / "src/thing.py").write_bytes(b"value = 1\n")
    env = {
        **os.environ,
        "GIT_AUTHOR_DATE": _FIXED_DATE,
        "GIT_COMMITTER_DATE": _FIXED_DATE,
    }
    git = [
        "git", "-c", "user.name=Planner Test",
        "-c", "user.email=planner@example.invalid",
        "-c", "commit.gpgsign=false", "-c", "core.autocrlf=false",
    ]
    subprocess.run([*git, "init", "-q"], cwd=workspace, check=True, env=env)
    subprocess.run(
        [*git, "add", "src/thing.py"], cwd=workspace, check=True, env=env,
    )
    subprocess.run(
        [*git, "commit", "-qm", "baseline"], cwd=workspace, check=True, env=env,
    )
    head = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=workspace, text=True, env=env,
    ).strip()
    spec = _spec()
    spec = replace(
        spec,
        project_context=replace(spec.project_context, base_commit=head),
    )
    corpus = Corpus(workspace / ".crucible/specs/project/goal")
    corpus.put_spec(spec)
    return workspace, corpus, spec


def _compete(tmp_path, plan_1, *, closing: bool, continuation: bool = True):
    root, corpus, spec = _fixed_repo(tmp_path)
    natural = {
        label: [_completion(1, text=_plan_text(label), finish="stop")]
        for label in ("plan_2", "plan_3")
    }
    pool = _AdapterPool({"plan_1": plan_1, **natural})
    usage = CostAccumulator()
    options = {}
    if continuation:
        options["planner_output_limit_continuation"] = True
    options.update(
        _opt(
            competition.run_plan_competition,
            "planner_source_limit_closing_reply",
            closing,
        )
    )
    outcome = competition.run_plan_competition(
        spec,
        pool=pool,
        corpus=corpus,
        cwd=str(root),
        run_dir=corpus.spec_dir / "runs/competition",
        planner_role="architect_planner",
        critic_role="architect_critic",
        judge_role="architect_judge",
        critic_rubric=load("plan_critic"),
        judge_rubric=load("plan_judge"),
        planner_count=3,
        budget_usd=10,
        max_turns=8,
        enable_source_tools=True,
        wrap_backend=_planning_wrap(usage, closing=closing),
        source_toolset_factory=_source_tools,
        call_ledger=usage,
        **options,
    )
    report = json.loads(
        (corpus.spec_dir / "runs/competition/plan_competition.json").read_text()
    )
    for label, script in pool.scripts.items():
        assert not script, (label, len(script))
    return SimpleNamespace(
        pool=pool, outcome=outcome, report=report, corpus=corpus,
        spec=spec, tmp=tmp_path,
    )


def _statuses(report) -> dict[str, str]:
    return {
        child["child_id"]: child["status"]
        for child in report["drafts"]["children"]
    }


def _sdk_results(log_dir: Path) -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))["result"]
        for path in sorted(log_dir.glob("sdk_*_openai_compat.json"))
    ]


def _plan_1_script(kind: str, reasoning: bool) -> list[dict]:
    if kind == "baseline":
        # Three consecutive cut replies, then today's forced request.
        return [
            _completion(1, text="partial plan one", finish="length", reasoning=reasoning),
            _completion(2, text="partial plan two", finish="length", reasoning=reasoning),
            _completion(3, text="partial plan three", finish="length", reasoning=reasoning),
            _completion(4, text=_plan_text(), finish="stop", reasoning=reasoning),
        ]
    second = (3, 4, 5) if kind == "mid_batch" else (3, 4)
    return [
        _completion(1, calls=(1, 2), reasoning=reasoning),
        _completion(2, calls=second, reasoning=reasoning),
        _completion(3, text=_plan_text(), finish="stop", reasoning=reasoning),
    ]


def _replay_order_holds(messages) -> bool:
    """Each tool-call turn is followed by one tool message per id, in order."""

    index = 0
    while index < len(messages):
        message = messages[index]
        calls = message.get("tool_calls") if message.get("role") == "assistant" else None
        if not calls:
            index += 1
            continue
        ids = [call["id"] for call in calls]
        following = messages[index + 1:index + 1 + len(ids)]
        if [m.get("role") for m in following] != ["tool"] * len(ids):
            return False
        if [m.get("tool_call_id") for m in following] != ids:
            return False
        index += 1 + len(ids)
    return True


def _pin(name: str, body: bytes) -> None:
    path = _FIXTURES / f"source_limit_closing_{name}.json"
    if not path.exists():
        print(
            f"BODY {path.name} {hashlib.sha256(body).hexdigest()} "
            f"{base64.b64encode(body).decode('ascii')}"
        )
        pytest.fail(f"no committed body file {path.name}")
    assert path.read_bytes() == body


_VARIANTS = ("with_reasoning", "without_reasoning")


@pytest.mark.parametrize("variant", _VARIANTS)
@pytest.mark.parametrize("kind", ["denied_last", "mid_batch", "baseline"])
def test_the_forced_request_bodies_are_pinned(tmp_path, kind, variant):
    reasoning = variant == "with_reasoning"
    run = _compete(
        tmp_path, _plan_1_script(kind, reasoning), closing=kind != "baseline",
    )
    sent = run.pool.sent["plan_1"]

    assert len(sent) == (4 if kind == "baseline" else 3)
    body = sent[-1]
    assert str(tmp_path).encode() not in body
    parsed = json.loads(body)
    assert _is_closing_request(parsed)
    assert "reasoning_effort" not in parsed
    assert parsed["model"] == _MODEL
    assert _replay_order_holds(parsed["messages"])
    assistants = [m for m in parsed["messages"] if m["role"] == "assistant"]
    assert assistants
    assert all(("reasoning_content" in m) is reasoning for m in assistants)
    system = parsed["messages"][0]["content"]
    if kind == "baseline":
        assert _TODAYS_SENTENCE in system and _CLOSING_SENTENCE not in system
    else:
        assert _CLOSING_SENTENCE in system and _TODAYS_SENTENCE not in system
    assert _statuses(run.report)["plan_1"] == "succeeded"
    _pin(f"{kind}_{variant}", body)


_JSON_FORMS = (
    {"separators": (",", ":"), "ensure_ascii": False},
    {"separators": (",", ":")},
    {},
    {"ensure_ascii": False},
)


@pytest.mark.parametrize("variant", _VARIANTS)
def test_the_order_check_refuses_the_control_made_from_the_mid_batch_body(variant):
    mid_path = _FIXTURES / f"source_limit_closing_mid_batch_{variant}.json"
    if not mid_path.exists():
        pytest.fail(f"no committed body file {mid_path.name}")
    raw = mid_path.read_bytes()
    forms = [
        form for form in _JSON_FORMS
        if json.dumps(json.loads(raw), **form).encode("utf-8") == raw
    ]
    assert forms, "no JSON form reproduces the committed mid-batch body"
    body = json.loads(raw)
    denied = [
        m for m in body["messages"]
        if m.get("role") == "tool" and m.get("tool_call_id") == "call_4"
    ]
    assert len(denied) == 1 and denied[0]["content"] == _DENIED
    body["messages"].remove(denied[0])
    control = json.dumps(body, **forms[0]).encode("utf-8")

    assert _replay_order_holds(json.loads(raw)["messages"])
    assert not _replay_order_holds(body["messages"])
    _pin(f"control_{variant}", control)


@pytest.mark.parametrize("variant", _VARIANTS)
def test_the_closing_request_has_the_form_of_todays_forced_request(variant):
    paths = {
        kind: _FIXTURES / f"source_limit_closing_{kind}_{variant}.json"
        for kind in ("denied_last", "baseline")
    }
    for path in paths.values():
        if not path.exists():
            pytest.fail(f"no committed body file {path.name}")
    closing, baseline = (json.loads(p.read_bytes()) for p in paths.values())

    assert set(closing) == set(baseline)
    for key in set(closing) - {"messages"}:
        assert closing[key] == baseline[key]
    assert closing["messages"][-1] == baseline["messages"][-1]
    assert closing["messages"][1] == baseline["messages"][1]


# ---------- (o), (p), (q) after a carried continuation cut ----------


def _after_a_cut(*closing):
    return [
        _completion(1, text="partial plan", finish="length"),
        _completion(2, calls=(1, 2)),
        _completion(3, calls=(3, 4, 5)),
        *closing,
    ]


def _assert_counts(run) -> None:
    """The counts each draft's call record names."""

    results = {
        label: _sdk_results(run.pool.log_dirs[label])
        for label in ("plan_1", "plan_2", "plan_3")
    }
    for label, records in results.items():
        assert len(records) == 1, label
        assert "forced_write_continue_returns" not in records[0], label
    assert results["plan_1"][0]["output_limit_continuation_requests"] == 1
    assert "output_limit_continuation_requests" not in results["plan_2"][0]
    assert "output_limit_continuation_requests" not in results["plan_3"][0]
    assert run.report["planner_output_limit_continuation"] == {
        "enabled": True,
        "continued_cuts": {"plan_1": 1, "plan_2": 0, "plan_3": 0},
    }


def _capture_draft_records(monkeypatch) -> list[dict]:
    """Keep each draft's record as the competition hands it to the draft."""

    records: list[dict] = []
    real = competition._draft_finalization

    def kept(spec, root, record, *args, **kwargs):
        records.append(record)
        return real(spec, root, record, *args, **kwargs)

    monkeypatch.setattr(competition, "_draft_finalization", kept)
    return records


def _request_names_of_calls(run) -> list[str]:
    """The request names of every stored call of the competition."""

    names: list[str] = []
    for row in run.report["calls"]:
        if "result_ref" not in row:
            continue
        stored = parse(run.corpus.get_artifact(row["result_ref"]))
        for event in (stored.get("execution_trace") or {}).get("events", ()):
            if event.get("kind") == "request" and isinstance(event.get("name"), str):
                names.append(event["name"])
    return names


_AFTER_CUT_KEYS = frozenset({
    "after_output_cut", "forced_finish_reason", "kept_after_cut",
    "keep_offered", "reask_offered", "reask_outcome",
})


def _assert_closing_after_a_cut(run, records) -> None:
    """The closing request's order, its one label, and no after-cut record."""

    closing = json.loads(run.pool.sent["plan_1"][-1])
    assert _replay_order_holds(closing["messages"])
    assert [
        m["tool_call_id"] for m in closing["messages"] if m["role"] == "tool"
    ][-3:] == ["call_3", "call_4", "call_5"]
    # The denied call_4 and the later call_5 reach no source read.
    dispatched = run.pool.toolsets["plan_1"].dispatched
    assert len(dispatched) == 3
    assert [arguments["start_line"] for _, arguments in dispatched] == [1, 2, 3]
    assert run.pool.toolsets["plan_1"].snapshot().denied_calls == 1
    names = _request_names_of_calls(run)
    assert any(name.startswith(_CONTINUATION_PREFIX) for name in names)
    assert [name for name in names if name.startswith(_LABEL)] == [
        f"{_LABEL}_attempt_1"
    ]
    for key in (
        "kept_after_cut_count", "kept_after_reask_count", "reask_count",
        "draft_finalization",
    ):
        assert key not in run.report
    forced = [
        call for record in records for call in record.get("forced_calls", ())
    ]
    assert len(forced) == 1
    for call in forced:
        assert not _AFTER_CUT_KEYS & set(call)


def test_a_denial_after_a_carried_cut_gets_its_closing_reply(
    tmp_path, monkeypatch,
):
    records = _capture_draft_records(monkeypatch)
    run = _compete(
        tmp_path,
        _after_a_cut(_completion(4, text=_plan_text(), finish="stop")),
        closing=True,
    )

    assert len(run.pool.sent["plan_1"]) == 4
    assert _is_closing_request(json.loads(run.pool.sent["plan_1"][-1]))
    _assert_closing_after_a_cut(run, records)
    _assert_counts(run)
    assert _statuses(run.report)["plan_1"] == "succeeded"
    assert run.report["planner_source_limit_closing_reply"] == {
        "enabled": True,
        "closing_replies": {
            "plan_1": [
                {
                    "outcome": "kept",
                    "finish_reason": "stop",
                    "offered": True,
                    "kept": True,
                }
            ],
            "plan_2": [],
            "plan_3": [],
        },
    }
    assert "draft_finalization" not in run.report


def test_a_closing_reply_cut_after_a_carried_cut_is_not_kept(
    tmp_path, monkeypatch,
):
    records = _capture_draft_records(monkeypatch)
    run = _compete(
        tmp_path,
        _after_a_cut(_completion(4, text=_plan_text(), finish="length")),
        closing=True,
    )

    assert len(run.pool.sent["plan_1"]) == 4
    _assert_closing_after_a_cut(run, records)
    _assert_counts(run)
    assert _statuses(run.report)["plan_1"] != "succeeded"
    assert run.report["planner_source_limit_closing_reply"]["closing_replies"][
        "plan_1"
    ] == [
        {"outcome": "cut", "finish_reason": "length", "offered": False, "kept": False}
    ]
    assert "draft_finalization" not in run.report


def _carried_digest(run) -> str:
    """One digest of what the competition sent and recorded for the drafts.

    Rows of the report's calls and the request names are sorted, because
    the drafts run side by side; the source digests the report carries are
    left out, since they name the files' bytes and not the run.
    """

    report = {
        key: value
        for key, value in run.report.items()
        if key != "implementation_sources"
    }
    report["calls"] = sorted(
        run.report["calls"], key=lambda row: json.dumps(row, sort_keys=True),
    )
    payload = {
        "sent": [body.decode("utf-8") for body in run.pool.sent["plan_1"]],
        "names": sorted(_request_names_of_calls(run)),
        "record": _sdk_results(run.pool.log_dirs["plan_1"]),
        "report": report,
    }
    text = json.dumps(payload, sort_keys=True, default=repr)
    text = text.replace(run.spec.project_context.base_commit, "<base>")
    text = text.replace(str(run.tmp), "<tmp>")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_with_the_setting_off_a_denial_after_a_carried_cut_ends_as_before(tmp_path):
    run = _compete(tmp_path, _after_a_cut(), closing=False)

    assert len(run.pool.sent["plan_1"]) == 3
    assert [
        record["stop_reason"] for record in _sdk_results(run.pool.log_dirs["plan_1"])
    ] == ["tool_budget_exhausted"]
    _assert_base_digest("carried_cut_off", _carried_digest(run))
    _assert_counts(run)
    assert _statuses(run.report)["plan_1"] != "succeeded"
    assert "planner_source_limit_closing_reply" not in run.report
    assert "draft_finalization" not in run.report


# ---------- where a run turns it on ----------


def test_the_competition_refuses_the_setting_without_the_continuation(tmp_path):
    if "planner_source_limit_closing_reply" not in inspect.signature(
        competition.run_plan_competition
    ).parameters:
        pytest.fail("the competition has no planner_source_limit_closing_reply")
    root, corpus, spec = _fixed_repo(tmp_path)
    with pytest.raises(ValueError, match="planner_output_limit_continuation"):
        competition.run_plan_competition(
            spec, pool=Pool(), corpus=corpus, cwd=str(root),
            run_dir=corpus.spec_dir / "runs/competition",
            planner_role="architect_planner", critic_role="architect_critic",
            judge_role="architect_judge", critic_rubric=load("plan_critic"),
            judge_rubric=load("plan_judge"), budget_usd=10,
            planner_source_limit_closing_reply=True,
        )


def test_the_option_defaults_off_and_refuses_other_values(tmp_path):
    base = ["--spec", str(tmp_path / "s"), "--dataset", str(tmp_path / "d"),
            "--list"]
    assert wf._parse_args(base).planner_source_limit_closing_reply == "off"
    assert wf._parse_args(
        [*base, "--planner-output-limit-continuation", "on",
         "--planner-source-limit-closing-reply", "on"]
    ).planner_source_limit_closing_reply == "on"
    with pytest.raises(SystemExit) as exc:
        wf._parse_args([*base, "--planner-source-limit-closing-reply", "yes"])
    assert exc.value.code == 2


@pytest.mark.parametrize(
    "extra,message",
    [
        (
            [],
            "--planner-source-limit-closing-reply on requires "
            "--planner-output-limit-continuation on",
        ),
        (
            ["--single-call", "--lifecycle-out", "rows.jsonl"],
            "--single-call does not accept --planner-source-limit-closing-reply",
        ),
    ],
)
def test_the_option_is_refused_where_no_draft_would_carry_it(
    tmp_path, capsys, extra, message,
):
    argv = [
        "--spec", str(tmp_path / "s"), "--dataset", str(tmp_path / "d"),
        "--implement", "--budget-usd-per-instance", "12",
        "--planner-source-limit-closing-reply", "on", *extra,
    ]
    with pytest.raises(SystemExit) as exc:
        wf._parse_args(argv)
    assert exc.value.code == 2
    last_line = capsys.readouterr().err.strip().splitlines()[-1]
    assert last_line.endswith(f"error: {message}")


def _argv(tmp_path: Path, manifest: Path) -> list[str]:
    return [
        "--spec", str(tmp_path / "s"), "--dataset", str(manifest),
        "--implement", "--budget-usd-per-instance", "12",
        "--planner-output-limit-continuation", "on",
    ]


def _without(namespace, name: str):
    values = dict(vars(namespace))
    values.pop(name)
    return argparse.Namespace(**values)


def _use_run_pricing(monkeypatch) -> None:
    """The run's own pricing table, not this module's made-up one."""

    if _RUN_PRICING is None:
        monkeypatch.delenv("CRUCIBLE_PRICING_CONFIG", raising=False)
    else:
        monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", _RUN_PRICING)


def test_the_option_on_is_recorded_in_the_task_identity_and_off_is_not(
    tmp_path, monkeypatch,
):
    _use_run_pricing(monkeypatch)
    manifest = _build_corpus(tmp_path)
    off = wf._parse_args(_argv(tmp_path, manifest))
    inst = wf._load_and_filter(off)[0]
    before = _without(off, "planner_source_limit_closing_reply")
    on = wf._parse_args(
        [*_argv(tmp_path, manifest), "--planner-source-limit-closing-reply", "on"]
    )

    def fingerprint(args):
        return wf._deepswe_checkpoint_fingerprint(
            inst, args=args, child_budget_usd=12.0,
        )

    assert fingerprint(off) == fingerprint(before)
    assert fingerprint(on) != fingerprint(off)


def test_the_option_reaches_architect_only_when_on_and_moves_no_figure(tmp_path):
    manifest = _build_corpus(tmp_path)
    kwargs = {}
    for setting in ("off", "on"):
        args = wf._parse_args(
            [*_argv(tmp_path, manifest),
             "--planner-source-limit-closing-reply", setting]
        )
        inst = wf._load_and_filter(args)[0]
        kwargs[setting] = wf._build_run_architect_kwargs(
            args=args, inst=inst, instance_spec_dir=tmp_path / "instance",
            container_id="author", instance_log_dir=tmp_path / "logs",
            host_workspace=tmp_path / "workspace", budget_usd=12.0,
        )

    assert "planner_source_limit_closing_reply" not in kwargs["off"]
    assert kwargs["on"]["planner_source_limit_closing_reply"] is True
    assert (
        kwargs["on"]["development_budget_policy"]
        == kwargs["off"]["development_budget_policy"]
    )
    assert set(kwargs["on"]) - {"planner_source_limit_closing_reply"} == set(
        kwargs["off"]
    )


def test_architect_passes_the_setting_to_the_competition_only_when_on(
    tmp_path, monkeypatch,
):
    from tests.test_workflows_architect_costs import _ctx

    class _Backend:
        name = "codex"
        model = "gpt-test"
        features = SimpleNamespace(usd_limit="post_hoc")

    class _Pool:
        def get(self, role, **kwargs):
            return _Backend()

    seen: list[dict] = []

    def _competition(spec, **kwargs):
        seen.append(kwargs)
        raise RuntimeError("competition reached")

    _use_run_pricing(monkeypatch)
    monkeypatch.setattr(architect, "backend_pool", lambda *a, **k: _ctx(_Pool()))
    monkeypatch.setattr(architect, "run_plan_competition", _competition)

    for index, setting in enumerate((None, True)):
        _workspace, root, corpus, _spec_ = _repo(tmp_path / str(index))
        extra = {} if setting is None else {"planner_source_limit_closing_reply": True}
        with pytest.raises(RuntimeError, match="competition reached"):
            architect.run_architect(
                planner_count=3,
                spec=Path(corpus.spec_dir),
                cwd=str(root),
                budget_usd=1.0,
                planner_output_limit_continuation=True,
                **extra,
            )

    assert "planner_source_limit_closing_reply" not in seen[0]
    assert seen[1]["planner_source_limit_closing_reply"] is True
    assert {
        key for key in seen[1] if key != "planner_source_limit_closing_reply"
    } == set(seen[0])


def test_architect_refuses_the_setting_without_the_continuation(tmp_path):
    with pytest.raises(ValueError, match="planner_output_limit_continuation"):
        architect.run_architect(
            planner_count=3,
            spec=tmp_path / "missing",
            cwd=str(tmp_path),
            planner_source_limit_closing_reply=True,
        )
