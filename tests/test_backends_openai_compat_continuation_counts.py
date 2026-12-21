# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The OpenAI-compatible tool loop's two continuation counts in its record.

The call's ``sdk_<seq>_openai_compat.json`` record keeps, under ``result``,
``output_limit_continuation_requests`` (how many times the call went on in the
same conversation after a reply cut at the output limit) and
``forced_write_continue_returns`` (how many times it returned to its normal
loop after an accepted write in a write-only turn that a cut reply led to).
Each key is written only when its count is not zero, so a call with no such
cut writes the same record as before. The counts hold over the whole call,
across its attempts, and nothing in the product reads them.

Every script below is played through the adapter's real tool loop on a
scripted client; the counts are read from the written record file. Tool
names and texts are made up.
"""

from __future__ import annotations

import copy
import json
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    Invocation,
    InvocationResult,
    MaxTurnsExceeded,
    Usage,
)
from crucible.backends import _sdk_debug, openai_compat
from crucible.backends.openai_compat import OpenAIBackend
from crucible.tools._dispatch_budget import ProgressBoundedMutatingToolSet

from tests.test_backends_openai_compat import (
    _CutToolSet,
    _cut_reply,
    _lookup_reply,
    _patch_reply,
    _stub_response,
)
from tests.test_single_call_read_limit_write_turn import (
    _ScriptedWrites,
    _zero_priced_test_model,  # noqa: F401 (autouse fixture)
)
from tests.test_workflows_tier_empty_diff_retry import (
    _COMPLETE_EXECUTION,
    _run as _run_tier,
)

_CONTINUATIONS = "output_limit_continuation_requests"
_RETURNS = "forced_write_continue_returns"
_COUNT_KEYS = (_CONTINUATIONS, _RETURNS)
# The made-up fixture's limit of consecutive reads without a write.
_READ_LIMIT = 2
_MAX_TOKENS = 16384
_BOTH = ("apply_patch", "lookup")
_WRITE = ("apply_patch",)
# What the record's result holds at the base for a tool-loop call that
# received a tool call and ended with no stop on an exception.
_TOOL_LOOP_KEYS = {
    "final_message",
    "transcript",
    "usage",
    "pricing_evidence",
    "stop_reason",
    "error",
    "finish_reasons",
    "reply_reasoning_tokens",
    "tool_call_arguments",
}
# The fields of a record that differ from one run to the next.
_RUN_FIELDS = ("started_at", "duration_s")


class _RaisingRound:
    """A served reply whose choices raise a connection error when read."""

    id = "request-raising"
    model = "x"
    usage = SimpleNamespace(prompt_tokens=10, completion_tokens=20)

    @property
    def choices(self):
        raise ConnectionError("made-up connection loss")


def _drop_counts(backend: OpenAIBackend) -> None:
    """Write the record as the base builds it: the counts are not handed."""

    dump = backend._sdk_sink.dump

    def _dump(**kwargs):
        for name in _COUNT_KEYS:
            kwargs.pop(name, None)
        return dump(**kwargs)

    backend._sdk_sink.dump = _dump


def _scripted(backend: OpenAIBackend, replies) -> list[dict]:
    calls: list[dict] = []
    script = iter(replies)

    def _create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        return next(script)

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    return calls


def _play(
    replies,
    log_dir: Path,
    *,
    continuation: bool,
    read_limit: bool = False,
    read_limit_reads: int | None = None,
    write_results=(),
    max_turns: int = 24,
    model: str = "x",
    budget_usd: float | None = None,
    hand_over: bool = True,
):
    """Play ``replies`` in one call; the opt-ins nest as the single call's."""

    inner = _ScriptedWrites(write_results)
    toolset = (
        inner
        if read_limit_reads is None
        else ProgressBoundedMutatingToolSet(
            inner, max_consecutive_read_calls=read_limit_reads,
        )
    )
    backend = OpenAIBackend(
        model=model, capability="workspace_write", log_dir=log_dir,
    )
    backend.attach_toolset(toolset)
    if not hand_over:
        _drop_counts(backend)
    calls = _scripted(backend, replies)
    invocation = Invocation(
        system="s", user="u", tools=None, max_turns=max_turns,
        budget_usd=budget_usd,
    )
    with ExitStack() as stack:
        if continuation:
            stack.enter_context(openai_compat.output_limit_continuation())
        if read_limit:
            stack.enter_context(openai_compat.read_limit_write_turn())
        result = backend.invoke(invocation)
    return result, calls, inner.dispatched


def _records(log_dir: Path) -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(log_dir.glob("sdk_*_openai_compat.json"))
    ]


def _record_bytes(log_dir: Path) -> list[bytes]:
    """Each record's bytes with only the run-dependent fields removed."""

    out = []
    for record in _records(log_dir):
        for field in _RUN_FIELDS:
            record.pop(field)
        out.append(
            json.dumps(record, ensure_ascii=False, indent=2).encode("utf-8")
        )
    return out


def _request_names(result) -> list[str | None]:
    return [
        event.name
        for event in result.execution_trace.events
        if event.kind == "request"
    ]


def _limit_events(result) -> list[str | None]:
    return [
        event.name
        for event in result.execution_trace.events
        if event.kind == "limit"
    ]


def _shape(calls) -> list[tuple]:
    """Per request: messages sent, tools offered, tool_choice, max_tokens."""

    return [
        (
            len(call["messages"]),
            tuple(sorted(tool["function"]["name"] for tool in call["tools"])),
            call.get("tool_choice"),
            call["max_tokens"],
        )
        for call in calls
    ]


def _counts(record: dict) -> dict:
    return {
        name: record["result"][name]
        for name in _COUNT_KEYS
        if name in record["result"]
    }


# ---------- T1: a cut in the continuation phase ----------


def test_one_cut_continued_before_the_implementation_phase_counts_one(
    tmp_path,
):
    result, calls, _dispatched = _play(
        [
            _lookup_reply("r1"),
            _patch_reply("w1"),
            _cut_reply(),
            _stub_response("DONE"),
        ],
        tmp_path,
        continuation=True,
    )

    assert _request_names(result) == [
        "tool_round_1_attempt_1",
        "tool_round_2_attempt_1",
        "tool_round_3_attempt_1",
        "output_limit_continuation_round_4_attempt_1",
    ]
    assert _shape(calls) == [
        (2, _BOTH, None, _MAX_TOKENS),
        (4, _BOTH, None, _MAX_TOKENS),
        (6, _BOTH, None, _MAX_TOKENS),
        (8, _BOTH, None, _MAX_TOKENS),
    ]
    assert calls[3]["messages"][-1] == {
        "role": "user",
        "content": openai_compat._OUTPUT_LIMIT_CONTINUATION_NUDGE,
    }
    assert result.stop_reason == "end_turn"
    (record,) = _records(tmp_path)
    assert _counts(record) == {_CONTINUATIONS: 1}


def test_two_cuts_continued_in_a_row_count_two(tmp_path):
    result, calls, _dispatched = _play(
        [
            _lookup_reply("r1"),
            _patch_reply("w1"),
            _cut_reply(),
            _cut_reply(),
            _stub_response("DONE"),
        ],
        tmp_path,
        continuation=True,
    )

    assert _request_names(result) == [
        "tool_round_1_attempt_1",
        "tool_round_2_attempt_1",
        "tool_round_3_attempt_1",
        "output_limit_continuation_round_4_attempt_1",
        "output_limit_continuation_round_5_attempt_1",
    ]
    assert _shape(calls) == [
        (2, _BOTH, None, _MAX_TOKENS),
        (4, _BOTH, None, _MAX_TOKENS),
        (6, _BOTH, None, _MAX_TOKENS),
        (8, _BOTH, None, _MAX_TOKENS),
        (10, _BOTH, None, _MAX_TOKENS),
    ]
    assert result.stop_reason == "end_turn"
    (record,) = _records(tmp_path)
    assert _counts(record) == {_CONTINUATIONS: 2}


# ---------- T2: a cut inside the implementation phase ----------


def test_a_cut_continued_inside_the_implementation_phase_counts_one(tmp_path):
    reads = [_lookup_reply(f"r{index}") for index in range(1, 9)]
    result, calls, dispatched = _play(
        [*reads, _patch_reply("w1"), _cut_reply(), _stub_response("DONE")],
        tmp_path,
        continuation=True,
    )

    names = _request_names(result)
    assert names == [
        *(f"tool_round_{turn}_attempt_1" for turn in range(1, 9)),
        "implementation_phase_round_9_attempt_1",
        "implementation_phase_round_10_attempt_1",
        "implementation_phase_round_11_attempt_1",
    ]
    # A counter of request names would read zero here.
    assert not any(name.startswith("output_limit_continuation") for name in names)
    assert not any(name.startswith("read_limit") for name in names)
    assert _shape(calls) == [
        *((2 + 2 * index, _BOTH, None, _MAX_TOKENS) for index in range(8)),
        (19, _WRITE, "required", _MAX_TOKENS),
        (21, _WRITE, None, _MAX_TOKENS),
        (23, _WRITE, None, _MAX_TOKENS),
    ]
    assert calls[10]["messages"][-1] == {
        "role": "user",
        "content": openai_compat._OUTPUT_LIMIT_CONTINUATION_NUDGE,
    }
    assert dispatched == [("lookup", {})] * 8 + [("apply_patch", {"patch": "p"})]
    assert result.stop_reason == "end_turn"
    (record,) = _records(tmp_path)
    assert _counts(record) == {_CONTINUATIONS: 1}


# ---------- T3: forced-write-then-continue returns ----------


def test_the_length_write_recovery_return_counts_one_when_opted_in(tmp_path):
    result, calls, _dispatched = _play(
        [
            _lookup_reply("r1"),
            _cut_reply(),
            _patch_reply("w1"),
            _stub_response("DONE"),
        ],
        tmp_path,
        continuation=True,
    )

    assert _request_names(result) == [
        "tool_round_1_attempt_1",
        "tool_round_2_attempt_1",
        "length_write_recovery_round_3_attempt_1",
        "tool_round_4_attempt_1",
    ]
    assert _shape(calls) == [
        (2, _BOTH, None, _MAX_TOKENS),
        (4, _BOTH, None, _MAX_TOKENS),
        (6, _WRITE, "required", _MAX_TOKENS),
        (8, _BOTH, None, _MAX_TOKENS),
    ]
    assert result.stop_reason == "end_turn"
    (record,) = _records(tmp_path)
    assert _counts(record) == {_RETURNS: 1}


def test_the_length_write_recovery_without_the_opt_in_ends_and_counts_none(
    tmp_path,
):
    result, calls, _dispatched = _play(
        [
            _lookup_reply("r1"),
            _cut_reply(),
            _patch_reply("w1"),
            _stub_response("never sent"),
        ],
        tmp_path,
        continuation=False,
    )

    assert _request_names(result) == [
        "tool_round_1_attempt_1",
        "tool_round_2_attempt_1",
        "length_write_recovery_round_3_attempt_1",
    ]
    assert _shape(calls) == [
        (2, _BOTH, None, _MAX_TOKENS),
        (4, _BOTH, None, _MAX_TOKENS),
        (6, _WRITE, "required", _MAX_TOKENS),
    ]
    assert result.stop_reason == "max_turns"
    assert isinstance(result.error, MaxTurnsExceeded)
    (record,) = _records(tmp_path)
    assert _counts(record) == {}


def test_the_read_limit_turn_cut_recovery_return_counts_one(tmp_path):
    result, calls, dispatched = _play(
        [
            _lookup_reply("r1"),
            _lookup_reply("r2"),
            _lookup_reply("r3"),
            _cut_reply(),
            _patch_reply("w1"),
            _stub_response("DONE"),
        ],
        tmp_path,
        continuation=False,
        read_limit=True,
        read_limit_reads=_READ_LIMIT,
    )

    assert _request_names(result) == [
        "tool_round_1_attempt_1",
        "tool_round_2_attempt_1",
        "tool_round_3_attempt_1",
        "read_limit_write_turn_round_4_attempt_1",
        "read_limit_length_recovery_round_5_attempt_1",
        "tool_round_6_attempt_1",
    ]
    assert _shape(calls) == [
        (2, _BOTH, None, _MAX_TOKENS),
        (4, _BOTH, None, _MAX_TOKENS),
        (6, _BOTH, None, _MAX_TOKENS),
        (9, _WRITE, "required", _MAX_TOKENS),
        (11, _WRITE, "required", _MAX_TOKENS),
        (13, _BOTH, None, _MAX_TOKENS),
    ]
    assert dispatched == [
        ("lookup", {}), ("lookup", {}), ("apply_patch", {"patch": "p"}),
    ]
    assert result.stop_reason == "end_turn"
    (record,) = _records(tmp_path)
    # The plain form of the opt-in keeps no turn record.
    assert "read_limit_write_turn" not in record["result"]
    assert _counts(record) == {_RETURNS: 1}


def test_the_rejected_write_recovery_after_a_cut_recovery_counts_one(
    tmp_path,
):
    result, calls, dispatched = _play(
        [
            _lookup_reply("r1"),
            _cut_reply(),
            _patch_reply("w1"),
            _patch_reply("w2"),
            _stub_response("DONE"),
        ],
        tmp_path,
        continuation=True,
        write_results=("ERROR: made-up refusal",),
    )

    assert _request_names(result) == [
        "tool_round_1_attempt_1",
        "tool_round_2_attempt_1",
        "length_write_recovery_round_3_attempt_1",
        "rejected_write_recovery_round_4_attempt_1",
        "tool_round_5_attempt_1",
    ]
    assert _shape(calls) == [
        (2, _BOTH, None, _MAX_TOKENS),
        (4, _BOTH, None, _MAX_TOKENS),
        (6, _WRITE, "required", _MAX_TOKENS),
        (9, _WRITE, "required", _MAX_TOKENS),
        (11, _BOTH, None, _MAX_TOKENS),
    ]
    assert [name for name, _args in dispatched] == [
        "lookup", "apply_patch", "apply_patch",
    ]
    assert result.stop_reason == "end_turn"
    (record,) = _records(tmp_path)
    assert _counts(record) == {_RETURNS: 1}


# ---------- T4: one real call path of the tier ----------


class _TierRecordedAdapter:
    """A tier implementer backend whose call runs the real tool loop.

    The adapter writes its record in the log directory the tier hands to
    the backend resolver; its source-edit tool writes in the repository.
    """

    name = "stub-writer"
    model = "stub-writer-model"

    def __init__(self, script) -> None:
        self.repo: Path | None = None
        self.log_dir: Path | None = None
        self._script = list(script)
        self.opt_in_seen: list[bool] = []
        self.requests: list[int] = []

    def attach_toolset(self, toolset, *, context_budget=None) -> None:
        pass

    def close(self) -> None:
        pass

    def invoke(self, invocation: Invocation) -> InvocationResult:
        self.opt_in_seen.append(openai_compat._OUTPUT_LIMIT_CONTINUATION.get())
        repo = self.repo

        class _RepoToolSet(_CutToolSet):
            def dispatch(self, name, args):
                if name == "apply_patch":
                    assert repo is not None
                    (repo / "target.py").write_text(
                        "value = 2\n", encoding="utf-8",
                    )
                return super().dispatch(name, args)

        adapter = OpenAIBackend(
            model="x", capability="workspace_write", log_dir=self.log_dir,
        )
        adapter.attach_toolset(_RepoToolSet())
        calls = _scripted(adapter, self._script)
        loop = adapter.invoke(Invocation(
            system="s",
            user=invocation.user,
            tools=None,
            max_turns=invocation.max_turns,
            budget_usd=None,
        ))
        self.requests.append(len(calls))
        return InvocationResult(
            final_message=loop.final_message or "",
            transcript=(),
            usage=Usage(input_tokens=13, output_tokens=4, cost_usd=0.25),
            stop_reason=loop.stop_reason,
            error=loop.error,
            completeness=_COMPLETE_EXECUTION,
            execution_trace=BackendExecutionTrace(
                backend=self.name,
                requested_model=self.model,
                served_model=self.model,
                events=(
                    BackendExecutionEvent(sequence=0, kind="request"),
                    BackendExecutionEvent(
                        sequence=1, kind="terminal", name=loop.stop_reason,
                    ),
                ),
            ),
        )


def test_the_tier_first_call_record_counts_its_continued_cut(
    tmp_path, monkeypatch,
):
    backend = _TierRecordedAdapter(
        [_patch_reply("w1"), _cut_reply(), _stub_response("DONE")],
    )
    handed: list[object] = []

    def _resolve(role, *args, **kwargs):
        handed.append(kwargs.get("log_dir"))
        backend.log_dir = Path(kwargs["log_dir"])
        return backend

    rc, summary, _repo = _run_tier(
        tmp_path, monkeypatch, backend, budget_usd=12, max_turns=90,
        backend_resolver=_resolve,
    )

    assert rc == 0
    assert backend.opt_in_seen == [True]
    # The write, the cut reply, then the continuation that ends the call.
    assert backend.requests == [3]
    assert summary["phase_1_slices"][0]["classification"].startswith("success")
    run_dir = next(
        path
        for path in (tmp_path / "corpus" / "runs").iterdir()
        if "tier" in path.name
    )
    assert backend.log_dir is not None
    assert backend.log_dir.resolve() == run_dir.resolve()
    (record,) = _records(backend.log_dir)
    assert record["result"]["stop_reason"] == "end_turn"
    assert _counts(record) == {_CONTINUATIONS: 1}


# ---------- T5: no cut, the record the base writes ----------


def _same_record_without_the_hand_over(tmp_path, play) -> list[dict]:
    """Play twice; the bytes match the record written as the base does."""

    play(tmp_path / "counted", True)
    play(tmp_path / "base_form", False)
    assert _record_bytes(tmp_path / "counted") == _record_bytes(
        tmp_path / "base_form"
    )
    records = _records(tmp_path / "counted")
    for record in records:
        assert _counts(record) == {}
    return records


def test_no_cut_inside_the_opt_in_writes_the_base_record(tmp_path):
    def play(log_dir, hand_over):
        result, _calls, _dispatched = _play(
            [_lookup_reply("r1"), _patch_reply("w1"), _stub_response("DONE")],
            log_dir, continuation=True, hand_over=hand_over,
        )
        assert result.stop_reason == "end_turn"

    (record,) = _same_record_without_the_hand_over(tmp_path, play)
    assert set(record["result"]) == _TOOL_LOOP_KEYS


def test_no_cut_without_the_opt_in_writes_the_base_record(tmp_path):
    def play(log_dir, hand_over):
        result, _calls, _dispatched = _play(
            [_lookup_reply("r1"), _patch_reply("w1"), _stub_response("DONE")],
            log_dir, continuation=False, hand_over=hand_over,
        )
        assert result.stop_reason == "end_turn"

    (record,) = _same_record_without_the_hand_over(tmp_path, play)
    assert set(record["result"]) == _TOOL_LOOP_KEYS


def test_a_cut_without_the_opt_in_writes_the_base_record(tmp_path):
    def play(log_dir, hand_over):
        result, calls, _dispatched = _play(
            [_patch_reply("w1"), _cut_reply()],
            log_dir, continuation=False, hand_over=hand_over,
        )
        assert len(calls) == 2
        assert result.stop_reason == "max_turns"
        assert isinstance(result.error, MaxTurnsExceeded)

    (record,) = _same_record_without_the_hand_over(tmp_path, play)
    assert set(record["result"]) == _TOOL_LOOP_KEYS


def test_a_cut_ended_at_the_budget_before_continuing_writes_the_base_record(
    tmp_path,
):
    def play(log_dir, hand_over):
        result, calls, _dispatched = _play(
            [
                _patch_reply("w1"),
                _stub_response(
                    "", in_tokens=10_000_000, out_tokens=10_000_000,
                    finish_reason="length",
                ),
            ],
            log_dir,
            continuation=True,
            model="priced",
            budget_usd=0.01,
            hand_over=hand_over,
        )
        assert len(calls) == 2
        assert result.stop_reason == "budget_exhausted"
        # The continuation's own budget check ended the call; the check
        # between rounds did not act first.
        assert _limit_events(result) == ["budget_usd"]

    (record,) = _same_record_without_the_hand_over(tmp_path, play)
    assert set(record["result"]) == _TOOL_LOOP_KEYS
    assert record["result"]["stop_reason"] == "budget_exhausted"


def test_a_single_completion_without_tools_writes_the_base_record(tmp_path):
    def play(log_dir, hand_over):
        backend = OpenAIBackend(model="x", log_dir=log_dir)
        if not hand_over:
            _drop_counts(backend)
        _scripted(backend, [_stub_response("answer")])
        with openai_compat.output_limit_continuation():
            result = backend.invoke(Invocation(
                system="s", user="u", tools=None, max_turns=1,
                budget_usd=None,
            ))
        assert result.stop_reason == "end_turn"

    (record,) = _same_record_without_the_hand_over(tmp_path, play)
    assert set(record["result"]) == {
        "final_message",
        "transcript",
        "usage",
        "pricing_evidence",
        "stop_reason",
        "error",
        "finish_reasons",
        "reply_reasoning_tokens",
    }


def test_a_call_retried_whole_with_no_cut_writes_the_base_records(tmp_path):
    def play(log_dir, hand_over):
        result, calls, _dispatched = _play(
            [_patch_reply("w1"), _RaisingRound(), _stub_response("DONE")],
            log_dir, continuation=True, hand_over=hand_over,
        )
        assert len(calls) == 3
        assert result.stop_reason == "end_turn"

    first, second = _same_record_without_the_hand_over(tmp_path, play)
    assert [first["attempt"], second["attempt"]] == [0, 1]
    assert set(first["result"]) == _TOOL_LOOP_KEYS | {"retry_exceptions"}
    assert set(second["result"]) == _TOOL_LOOP_KEYS | {"retry_exceptions"}


# ---------- T6: whole-call attempts ----------


def test_counts_hold_over_the_attempts_of_one_call(tmp_path):
    result, calls, _dispatched = _play(
        [
            _lookup_reply("r1"),
            _patch_reply("w1"),
            _cut_reply(),
            _RaisingRound(),
            _stub_response("DONE"),
        ],
        tmp_path,
        continuation=True,
    )

    assert len(calls) == 5
    # The retried attempt starts a new conversation.
    assert _shape(calls)[4] == (2, _BOTH, None, _MAX_TOKENS)
    assert result.stop_reason == "end_turn"
    first, second = _records(tmp_path)
    assert [first["attempt"], second["attempt"]] == [0, 1]
    # Each record carries the count reached when it was written.
    assert _counts(first) == {_CONTINUATIONS: 1}
    assert _counts(second) == {_CONTINUATIONS: 1}


# ---------- T7: nothing else moves ----------


def test_the_bound_and_the_record_versions_are_unchanged():
    assert openai_compat.OUTPUT_LIMIT_CUT_BOUND == 3
    assert _sdk_debug._SCHEMA_VERSION == "crucible.sdk-debug.v2"
    assert _sdk_debug._RESULT_ARTIFACT_SCHEMA_VERSION == (
        "crucible.sdk-debug-result-artifact.v2"
    )


def test_no_other_product_file_names_the_counts():
    root = Path(__file__).resolve().parents[1]
    sources = [*root.glob("*.py")]
    for package in ("backends", "common", "products", "scripts", "tools", "workflows"):
        for path in (root / package).rglob("*.py"):
            parts = path.relative_to(root).parts
            if any(part.startswith(".") or part == "__pycache__" for part in parts):
                continue
            sources.append(path)
    holders = {
        path.relative_to(root).as_posix()
        for path in sources
        if any(
            name in path.read_text(encoding="utf-8", errors="replace")
            for name in _COUNT_KEYS
        )
    }
    assert holders <= {"backends/openai_compat.py", "backends/_sdk_debug.py"}


# ---------- T8: a read-limit return after an earlier cut ----------


def test_a_read_limit_return_after_an_earlier_cut_is_not_counted(tmp_path):
    result, calls, dispatched = _play(
        [
            _lookup_reply("r1"),
            _cut_reply(),
            _patch_reply("w1"),
            _lookup_reply("r2"),
            _lookup_reply("r3"),
            _lookup_reply("r4"),
            _patch_reply("w2"),
            _stub_response("DONE"),
        ],
        tmp_path,
        continuation=True,
        read_limit=True,
        read_limit_reads=_READ_LIMIT,
    )

    assert _request_names(result) == [
        "tool_round_1_attempt_1",
        "tool_round_2_attempt_1",
        "length_write_recovery_round_3_attempt_1",
        "tool_round_4_attempt_1",
        "tool_round_5_attempt_1",
        "tool_round_6_attempt_1",
        "read_limit_write_turn_round_7_attempt_1",
        "tool_round_8_attempt_1",
    ]
    assert _shape(calls) == [
        (2, _BOTH, None, _MAX_TOKENS),
        (4, _BOTH, None, _MAX_TOKENS),
        (6, _WRITE, "required", _MAX_TOKENS),
        (8, _BOTH, None, _MAX_TOKENS),
        (10, _BOTH, None, _MAX_TOKENS),
        (12, _BOTH, None, _MAX_TOKENS),
        (15, _WRITE, "required", _MAX_TOKENS),
        (17, _BOTH, None, _MAX_TOKENS),
    ]
    assert [name for name, _args in dispatched] == [
        "lookup", "apply_patch", "lookup", "lookup", "apply_patch",
    ]
    assert result.stop_reason == "end_turn"
    (record,) = _records(tmp_path)
    # The length-write return is counted; the read-limit return is not.
    assert _counts(record) == {_RETURNS: 1}


def test_a_read_limit_return_with_no_cut_counts_none(tmp_path):
    for continuation in (True, False):
        log_dir = tmp_path / f"continuation_{continuation}"
        result, _calls, _dispatched = _play(
            [
                _lookup_reply("r1"),
                _lookup_reply("r2"),
                _lookup_reply("r3"),
                _patch_reply("w1"),
                _stub_response("DONE"),
            ],
            log_dir,
            continuation=continuation,
            read_limit=True,
            read_limit_reads=_READ_LIMIT,
        )

        assert _request_names(result) == [
            "tool_round_1_attempt_1",
            "tool_round_2_attempt_1",
            "tool_round_3_attempt_1",
            "read_limit_write_turn_round_4_attempt_1",
            "tool_round_5_attempt_1",
        ]
        assert result.stop_reason == "end_turn"
        (record,) = _records(log_dir)
        assert _counts(record) == {}


def test_a_read_limit_rejected_write_recovery_with_no_cut_counts_none(
    tmp_path,
):
    for continuation in (True, False):
        log_dir = tmp_path / f"continuation_{continuation}"
        result, _calls, _dispatched = _play(
            [
                _lookup_reply("r1"),
                _lookup_reply("r2"),
                _lookup_reply("r3"),
                _patch_reply("w1"),
                _patch_reply("w2"),
                _stub_response("DONE"),
            ],
            log_dir,
            continuation=continuation,
            read_limit=True,
            read_limit_reads=_READ_LIMIT,
            write_results=("ERROR: made-up refusal",),
        )

        assert _request_names(result) == [
            "tool_round_1_attempt_1",
            "tool_round_2_attempt_1",
            "tool_round_3_attempt_1",
            "read_limit_write_turn_round_4_attempt_1",
            "rejected_write_recovery_round_5_attempt_1",
            "tool_round_6_attempt_1",
        ]
        assert result.stop_reason == "end_turn"
        (record,) = _records(log_dir)
        assert _counts(record) == {}


# ---------- The bound, and the read-limit cut recovery opted in ----------


def test_a_third_cut_in_a_row_at_the_bound_is_not_counted(tmp_path):
    result, calls, _dispatched = _play(
        [
            _lookup_reply("r1"),
            _patch_reply("w1"),
            _cut_reply(),
            _cut_reply(),
            _cut_reply(),
            _stub_response("never sent"),
        ],
        tmp_path,
        continuation=True,
    )

    assert openai_compat.OUTPUT_LIMIT_CUT_BOUND == 3
    assert _request_names(result) == [
        "tool_round_1_attempt_1",
        "tool_round_2_attempt_1",
        "tool_round_3_attempt_1",
        "output_limit_continuation_round_4_attempt_1",
        "output_limit_continuation_round_5_attempt_1",
    ]
    assert _shape(calls) == [
        (2, _BOTH, None, _MAX_TOKENS),
        (4, _BOTH, None, _MAX_TOKENS),
        (6, _BOTH, None, _MAX_TOKENS),
        (8, _BOTH, None, _MAX_TOKENS),
        (10, _BOTH, None, _MAX_TOKENS),
    ]
    # The third cut reaches the bound: the call ends and it is not counted.
    assert result.stop_reason == "max_turns"
    (record,) = _records(tmp_path)
    assert _counts(record) == {_CONTINUATIONS: 2}


def test_the_read_limit_turn_cut_recovery_opted_in_counts_one(tmp_path):
    result, calls, dispatched = _play(
        [
            _lookup_reply("r1"),
            _lookup_reply("r2"),
            _lookup_reply("r3"),
            _cut_reply(),
            _patch_reply("w1"),
            _stub_response("DONE"),
        ],
        tmp_path,
        continuation=True,
        read_limit=True,
        read_limit_reads=_READ_LIMIT,
    )

    assert _request_names(result) == [
        "tool_round_1_attempt_1",
        "tool_round_2_attempt_1",
        "tool_round_3_attempt_1",
        "read_limit_write_turn_round_4_attempt_1",
        "read_limit_length_recovery_round_5_attempt_1",
        "tool_round_6_attempt_1",
    ]
    assert _shape(calls) == [
        (2, _BOTH, None, _MAX_TOKENS),
        (4, _BOTH, None, _MAX_TOKENS),
        (6, _BOTH, None, _MAX_TOKENS),
        (9, _WRITE, "required", _MAX_TOKENS),
        (11, _WRITE, "required", _MAX_TOKENS),
        (13, _BOTH, None, _MAX_TOKENS),
    ]
    assert dispatched == [
        ("lookup", {}), ("lookup", {}), ("apply_patch", {"patch": "p"}),
    ]
    assert result.stop_reason == "end_turn"
    (record,) = _records(tmp_path)
    assert "read_limit_write_turn" not in record["result"]
    # The cut reply of the write-only turn is not a continuation, and the
    # one return to the loop is counted once.
    assert _counts(record) == {_RETURNS: 1}
