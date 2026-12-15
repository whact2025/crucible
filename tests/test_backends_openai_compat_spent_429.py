# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A call of ``OpenAIBackend`` that ends because its HTTP 429 allowance is spent.

Every reply of the last request was a 429 read from the reply itself, a
refusal before service: that request consumed nothing. The call is booked
with the completeness of its served requests, the refused request as a typed
zero (a ``usage`` event naming the cause and the number of refusals), and
it still ends as a transport error with status 429. Any other unknown in the
same call keeps it incomplete. The waits are unchanged; each 429 reply's
asked wait and rate-limit headers are kept in the SDK debug record only.

The client is stubbed and the clock is virtual (one test drives the real SDK
client against a local loopback server): nothing sleeps and nothing goes out.
"""

from __future__ import annotations

import http.server
import json
import math
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import BackendPolicy, Invocation, MaxTurnsExceeded
from crucible.backends import _sdk_debug, openai_compat
from crucible.backends.openai_compat import OpenAIBackend
from crucible.common.cost import CostAccumulator
from crucible.workflows import architect
from crucible.workflows._development_budget import DevelopmentBudgetLedger
from crucible.workflows._diagnostic_cost import accounting_blocks_paid_work

from .test_server_error_bound import _Backend as _LedgerBackend
from .test_server_error_bound import _invocation as _ledger_invocation
from .test_server_error_bound import _ledger_policy

MODEL = "example-priced-model"
_WALL = 3600.0
_FULL = openai_compat._RATE_LIMIT_MAX_WAITS + 1
_SCHEDULE = [4.0, 8.0, 16.0, 32.0, 60.0, 60.0, 60.0, 60.0]
# The typed zero of the refused request: this prefix and the refusal count.
_PREFIX = "http_429_unserved:"


@pytest.fixture(autouse=True)
def _priced_model(monkeypatch, tmp_path):
    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        f"{MODEL}:\n  input_per_mtok: 2.0\n  output_per_mtok: 10.0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


@pytest.fixture
def clock(monkeypatch):
    """A virtual clock that only the adapter's waits move."""

    state = {"now": 1000.0}

    def _sleep(delay):
        state["now"] += delay

    monkeypatch.setattr(
        "crucible.backends.openai_compat.time.monotonic",
        lambda: state["now"],
    )
    monkeypatch.setattr("crucible.backends.openai_compat.time.sleep", _sleep)
    return state


class RateLimitError(Exception):
    """An SDK status error that carries the provider's 429 reply."""

    def __init__(self, headers=None):
        super().__init__("Error code: 429 - rate limit exceeded")
        self.status_code = 429
        self.response = SimpleNamespace(status_code=429, headers=dict(headers or {}))


class StatusError(Exception):
    """An SDK status error; ``reply_status`` is what its reply reports."""

    def __init__(self, status, *, reply_status=None, reply=True):
        super().__init__(f"Error code: {status}")
        self.status_code = status
        if reply:
            self.response = SimpleNamespace(
                status_code=status if reply_status is None else reply_status,
                headers={},
            )


def _response(text, *, tool_calls=None, usage=(10, 20)):
    return SimpleNamespace(
        id="request-1",
        model=MODEL,
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=text,
                tool_calls=tool_calls,
                reasoning_content=None,
                provider_specific_fields=None,
            ),
            finish_reason="stop",
        )],
        usage=(
            None if usage is None
            else SimpleNamespace(prompt_tokens=usage[0], completion_tokens=usage[1])
        ),
    )


def _tool_round(usage=(10, 20)):
    return _response(
        "",
        usage=usage,
        tool_calls=[SimpleNamespace(
            id="c1",
            type="function",
            function=SimpleNamespace(name="lookup", arguments="{}"),
        )],
    )


class _ToolSet:
    domain = "test"
    write_names: set[str] = set()

    @property
    def read_only_names(self):
        return {"lookup"}

    def to_openai_tools(self):
        return [
            {"type": "function", "function": {"name": "lookup", "parameters": {}}},
        ]

    def to_anthropic_tools(self):
        return [{"name": "lookup", "description": "", "input_schema": {}}]

    def dispatch(self, name, args):
        del args
        return f"result-of-{name}"


_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
}


def _play(
    clock,
    script,
    *,
    tools=False,
    chat=False,
    max_turns=1,
    retry_budget=3,
    wall=_WALL,
    schema=None,
    backend=None,
    log_dir=None,
):
    """Play ``script``; return the result and the clock at each request."""

    backend = backend or OpenAIBackend(
        model=MODEL, capability="read_only", log_dir=log_dir,
    )
    if tools:
        backend.attach_toolset(_ToolSet())
    steps = iter(script)
    sent: list[float] = []

    def _create(**_kwargs):
        sent.append(clock["now"])
        step = next(steps)
        if isinstance(step, BaseException):
            raise step
        return step

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    invocation = Invocation(
        system="s",
        user="u",
        tools=None,
        max_turns=max_turns,
        budget_usd=None,
        response_schema=schema,
        policy=BackendPolicy(
            retry_budget=retry_budget,
            timeout_seconds=wall,
            on_cancellation="convert_to_backend_error",
            on_max_turns="raise",
        ),
    )
    if chat:
        result = backend.chat_with_tools(
            invocation, _ToolSet(), retry_budget=retry_budget,
        )
    else:
        result = backend.invoke(invocation)
    assert next(steps, None) is None, "script not played to its end"
    return result, sent


def _waits(sent):
    return [later - earlier for earlier, later in zip(sent, sent[1:])]


def _events(result):
    return [(event.kind, event.name) for event in result.execution_trace.events]


def _unserved(result):
    return [
        name for kind, name in _events(result)
        if kind == "usage" and name is not None and name.startswith(_PREFIX)
    ]


def _refusals(result):
    return [name for kind, name in _events(result) if (kind, name) == ("retry", "http_429")]


def _assert_spent_429(result):
    assert result.stop_reason == "error"
    assert result.error is not None
    assert result.error.kind == "transport"
    assert result.error.http_status == 429
    assert result.error.retriable is True


def _assert_booked(result, *, segments, refusals):
    """Complete: the served requests' segments, and the refused one a zero."""

    _assert_spent_429(result)
    assert result.completeness.token_usage_complete is True
    assert result.completeness.cost_complete is True
    assert result.completeness.terminal_complete is True
    assert result.completeness.trace_complete is True
    evidence = result.pricing_evidence
    assert evidence is not None and evidence.complete is True
    assert len(evidence.segments) == segments
    assert evidence.reconciles(result.usage)
    assert result.usage.cost_usd == pytest.approx(
        math.fsum(segment.cost_usd for segment in evidence.segments), rel=1e-12,
    )
    assert result.usage.cost_bounds is None
    assert _unserved(result) == [f"{_PREFIX}{refusals}"]
    # The typed zero is the last event before the terminal.
    assert _events(result)[-2:] == [
        ("usage", f"{_PREFIX}{refusals}"),
        ("terminal", "error"),
    ]


def _assert_incomplete(result):
    assert result.completeness.token_usage_complete is False
    assert result.completeness.cost_complete is False
    assert _unserved(result) == []


# ----------------------------------------------------------------------
# Booked complete at each terminal return
# ----------------------------------------------------------------------


def test_tool_loop_spent_allowance_after_priced_requests_books_complete(clock):
    served = [_tool_round(usage=(100 * n, 7 * n)) for n in range(1, 4)]
    result, sent = _play(
        clock,
        [*served, *(RateLimitError() for _ in range(_FULL))],
        tools=True,
        max_turns=10,
    )

    assert len(sent) == 3 + _FULL
    assert _waits(sent)[3:] == pytest.approx(_SCHEDULE)
    _assert_booked(result, segments=3, refusals=_FULL)
    assert result.usage.input_tokens == 600
    assert result.usage.output_tokens == 42
    assert len(_refusals(result)) == openai_compat._RATE_LIMIT_MAX_WAITS


def test_tool_loop_spent_allowance_on_the_first_request_books_a_zero(clock):
    result, _sent = _play(
        clock, [RateLimitError() for _ in range(_FULL)], tools=True, max_turns=5,
    )

    _assert_booked(result, segments=0, refusals=_FULL)
    assert result.usage.cost_usd == 0.0


def test_single_shot_spent_allowance_books_a_complete_zero(clock):
    result, sent = _play(clock, [RateLimitError() for _ in range(_FULL)])

    assert _waits(sent) == pytest.approx(_SCHEDULE)
    _assert_booked(result, segments=0, refusals=_FULL)
    assert result.usage.input_tokens == 0
    assert result.usage.cost_usd == 0.0


def test_chat_with_tools_spent_allowance_books_complete(clock):
    result, _sent = _play(
        clock,
        [_tool_round(), *(RateLimitError() for _ in range(_FULL))],
        chat=True,
        max_turns=5,
    )

    _assert_booked(result, segments=1, refusals=_FULL)


def test_turn_limit_finalization_spent_allowance_books_complete(clock):
    result, sent = _play(
        clock,
        [_tool_round(), *(RateLimitError() for _ in range(_FULL))],
        tools=True,
        max_turns=1,
    )

    assert _waits(sent)[1:] == pytest.approx(_SCHEDULE)
    _assert_booked(result, segments=1, refusals=_FULL)
    assert ("limit", "max_turns") in _events(result)
    assert not isinstance(result.error, MaxTurnsExceeded)


def test_schema_finalization_spent_allowance_books_complete(clock):
    result, _sent = _play(
        clock,
        [_response("not the structured answer"), *(RateLimitError() for _ in range(_FULL))],
        tools=True,
        max_turns=3,
        schema=_SCHEMA,
    )

    _assert_booked(result, segments=1, refusals=_FULL)


@pytest.mark.parametrize("site", ["single_shot", "tool_loop"])
def test_retry_budget_one_books_its_only_refusal(clock, site):
    result, sent = _play(
        clock, [RateLimitError()], tools=site == "tool_loop", max_turns=3,
        retry_budget=1,
    )

    assert len(sent) == 1
    _assert_booked(result, segments=0, refusals=1)
    assert _refusals(result) == []


# ----------------------------------------------------------------------
# The rest of the path: rollup, reconciliation, budget, recovery predicate
# ----------------------------------------------------------------------


def test_booked_call_reaches_the_rollup_the_reconciliation_and_the_budget(clock):
    served = [_tool_round(usage=(1000 + n, 50 + n)) for n in range(5)]
    result, _sent = _play(
        clock,
        [*served, *(RateLimitError() for _ in range(_FULL))],
        tools=True,
        max_turns=10,
    )
    _assert_booked(result, segments=5, refusals=_FULL)

    costs = CostAccumulator()
    costs.record(
        role="implementer", usage=result.usage, backend_name="openai_compat",
        model=MODEL, pricing_evidence=result.pricing_evidence,
    )
    summary = costs.to_dict()
    assert summary["accounting_debt"] is False
    assert summary["total_usd"] == pytest.approx(result.usage.cost_usd)
    assert accounting_blocks_paid_work(costs) is False
    projection = architect._pricing_summary_projection(summary, label="tier t0")
    assert projection.active is True
    assert projection.valid is True, projection.error

    ledger = DevelopmentBudgetLedger(_ledger_policy())
    returned = ledger.wrap("implementer", _LedgerBackend([result])).invoke(
        _ledger_invocation(),
    )
    assert returned is result
    assert ledger.to_summary()["authority_revoked"] is False


# ----------------------------------------------------------------------
# Stays incomplete: each case beside the same sequence without the fault
# ----------------------------------------------------------------------


def _spent(*, tools):
    return [*([_tool_round()] if tools else []), *(RateLimitError() for _ in range(_FULL))]


def _with_fault_first(fault, *, tools):
    return [
        *([_tool_round()] if tools else []),
        fault,
        *(RateLimitError() for _ in range(_FULL)),
    ]


_LIARS = {
    "status_without_reply": lambda: StatusError(429, reply=False),
    "reply_status_not_429": lambda: StatusError(429, reply_status=503),
    "connection_error": lambda: ConnectionError("connection reset"),
    "read_timeout": lambda: TimeoutError("read timed out"),
    "request_timeout_408": lambda: StatusError(408),
    "server_error_503": lambda: StatusError(503),
}


@pytest.mark.parametrize("liar", sorted(_LIARS))
@pytest.mark.parametrize("tools", [False, True], ids=["single_shot", "tool_loop"])
def test_a_spent_allowance_beside_another_fault_stays_incomplete(clock, liar, tools):
    probe, _ = _play(clock, _spent(tools=tools), tools=tools, max_turns=5)
    result, _ = _play(
        clock,
        _with_fault_first(_LIARS[liar](), tools=tools),
        tools=tools,
        max_turns=5,
    )

    _assert_booked(probe, segments=int(tools), refusals=_FULL)
    _assert_spent_429(result)
    _assert_incomplete(result)
    assert result.usage.cost_bounds is None


@pytest.mark.parametrize("liar", sorted(_LIARS))
def test_finalization_spent_allowance_beside_another_fault_stays_incomplete(
    clock, liar,
):
    probe, _ = _play(clock, _spent(tools=True), tools=True, max_turns=1)
    result, _ = _play(
        clock,
        [_tool_round(), _LIARS[liar](), *(RateLimitError() for _ in range(_FULL))],
        tools=True,
        max_turns=1,
    )

    _assert_booked(probe, segments=1, refusals=_FULL)
    _assert_incomplete(result)
    # A finalization fault other than a booked refusal ends as before.
    assert result.stop_reason == "max_turns"


def test_a_spent_allowance_after_a_served_reply_without_usage_stays_incomplete(clock):
    probe, _ = _play(clock, _spent(tools=True), tools=True, max_turns=5)
    result, _ = _play(
        clock,
        [_tool_round(usage=None), *(RateLimitError() for _ in range(_FULL))],
        tools=True,
        max_turns=5,
    )

    _assert_booked(probe, segments=1, refusals=_FULL)
    _assert_spent_429(result)
    _assert_incomplete(result)


def test_an_earlier_request_with_a_retried_fault_keeps_the_call_incomplete(clock):
    probe, _ = _play(
        clock,
        [_tool_round(), _tool_round(), *(RateLimitError() for _ in range(_FULL))],
        tools=True,
        max_turns=5,
    )
    result, _ = _play(
        clock,
        [
            TimeoutError("read timed out"),
            _tool_round(),
            _tool_round(),
            *(RateLimitError() for _ in range(_FULL)),
        ],
        tools=True,
        max_turns=5,
    )

    _assert_booked(probe, segments=2, refusals=_FULL)
    _assert_incomplete(result)


@pytest.mark.parametrize("tools", [False, True], ids=["single_shot", "tool_loop"])
def test_a_non_429_ending_after_429_waits_stays_incomplete(clock, tools):
    probe, _ = _play(clock, _spent(tools=tools), tools=tools, max_turns=5)
    result, _ = _play(
        clock,
        [
            *([_tool_round()] if tools else []),
            RateLimitError(),
            RateLimitError(),
            StatusError(400),
        ],
        tools=tools,
        max_turns=5,
    )

    _assert_booked(probe, segments=int(tools), refusals=_FULL)
    assert result.stop_reason == "error"
    assert result.error.http_status == 400
    _assert_incomplete(result)


@pytest.mark.parametrize("tools", [False, True], ids=["single_shot", "tool_loop"])
def test_a_wall_during_a_429_wait_stays_incomplete(clock, tools):
    probe, _ = _play(clock, _spent(tools=tools), tools=tools, max_turns=5)
    result, sent = _play(
        clock,
        [*([_tool_round()] if tools else []), RateLimitError({"retry-after": "30"})],
        tools=tools,
        max_turns=5,
        wall=10.0,
    )

    _assert_booked(probe, segments=int(tools), refusals=_FULL)
    assert len(sent) == 1 + int(tools)
    assert result.stop_reason == "timeout"
    _assert_incomplete(result)


def test_a_409_ending_stays_incomplete(clock):
    probe, _ = _play(clock, _spent(tools=False))
    result, _ = _play(
        clock, [RateLimitError(), StatusError(409), StatusError(409)], retry_budget=2,
    )

    _assert_booked(probe, segments=0, refusals=_FULL)
    _assert_incomplete(result)


# ----------------------------------------------------------------------
# The waits are unchanged; the asked wait and the headers are recorded only
# ----------------------------------------------------------------------


def _records(log_dir: Path):
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(log_dir.glob("sdk_*.json"))
    ]


def test_asked_wait_is_recorded_and_not_honoured(clock, tmp_path):
    headers = {"retry-after": "120", "x-ratelimit-remaining-requests": "0"}
    result, sent = _play(
        clock,
        [
            _tool_round(),
            RateLimitError(headers),
            RateLimitError(),
            _response("DONE"),
        ],
        tools=True,
        max_turns=5,
        log_dir=tmp_path / "log",
    )

    # The reply asked for 120 s; the wait is capped at 60 s, then the
    # schedule's second wait, exactly as without the record.
    assert _waits(sent)[1:] == pytest.approx([60.0, 8.0])
    assert result.error is None
    assert result.completeness.token_usage_complete is True
    (record,) = _records(tmp_path / "log")
    assert record["result"]["rate_limit_replies"] == [
        {
            "asked_wait_seconds": 120.0,
            "rate_limit_headers": {
                "retry-after": "120",
                "x-ratelimit-remaining-requests": "0",
            },
        },
        {"asked_wait_seconds": None, "rate_limit_headers": {}},
    ]


def test_spent_allowance_records_every_refusal(clock, tmp_path):
    result, _sent = _play(
        clock,
        [RateLimitError({"retry-after-ms": "90000"}) for _ in range(6)],
        log_dir=tmp_path / "log",
    )

    _assert_booked(result, segments=0, refusals=6)
    last = _records(tmp_path / "log")[-1]
    assert last["result"]["rate_limit_replies"] == [
        {"asked_wait_seconds": 90.0, "rate_limit_headers": {"retry-after-ms": "90000"}},
    ] * 6
    assert last["result"]["pricing_evidence"]["complete"] is True


def test_a_call_without_a_429_reply_has_no_record_key(clock, tmp_path):
    _play(clock, [_response("answer")], log_dir=tmp_path / "log")

    (record,) = _records(tmp_path / "log")
    assert "rate_limit_replies" not in record["result"]


def test_only_rate_limit_headers_without_identity_are_kept():
    error = RateLimitError({
        "Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT",
        "retry-after-ms": "1500",
        "x-ratelimit-limit-requests": "60",
        "x-ratelimit-remaining-tokens": "149984",
        "x-ratelimit-reset-requests": "6m0s",
        "x-ratelimit-reset-tokens": "20ms",
        "x-rate-limit-limit": "100",
        "RateLimit": "limit=100, remaining=0, reset=30",
        "ratelimit-policy": '"default";q=100;w=60',
        "x-ratelimit-key": "15",
        "x-ratelimit-org-limit": "10",
        "x-ratelimit-project-id": "42",
        "x-ratelimit-user": "7",
        "x-ratelimit-account_remaining": "3",
        "x-ratelimit-scope": "example-org-name",
        "x-ratelimit-limit-tokens": "1000 per key abc",
        "x-request-id": "12345",
        "content-type": "application/json",
    })

    assert openai_compat._rate_limit_headers(error) == {
        "retry-after": "Wed, 21 Oct 2026 07:28:00 GMT",
        "retry-after-ms": "1500",
        "x-ratelimit-limit-requests": "60",
        "x-ratelimit-remaining-tokens": "149984",
        "x-ratelimit-reset-requests": "6m0s",
        "x-ratelimit-reset-tokens": "20ms",
        "x-rate-limit-limit": "100",
        "ratelimit": "limit=100, remaining=0, reset=30",
    }


@pytest.mark.parametrize(
    "headers",
    [None, SimpleNamespace(), {"retry-after": 5}, {7: "1"}],
    ids=["absent", "no_items", "non_text_value", "non_text_name"],
)
def test_an_odd_reply_records_nothing_and_fails_nothing(headers):
    error = RateLimitError()
    error.response = SimpleNamespace(status_code=429, headers=headers)

    record = openai_compat._rate_limit_reply_record(error)

    assert record["rate_limit_headers"] == {}


def test_no_reader_of_the_record_outside_the_adapter_and_the_dump():
    import assay
    import crucible

    crucible_root = Path(crucible.__file__).resolve().parent
    assay_root = Path(assay.__file__).resolve().parent
    writers = {
        crucible_root / "backends" / "openai_compat.py",
        crucible_root / "backends" / "_sdk_debug.py",
    }
    found = set()
    for root in (crucible_root, assay_root):
        for path in root.rglob("*.py"):
            relative = path.relative_to(root).parts
            if any(part.startswith(".") or part == "tests" for part in relative):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "rate_limit_replies" in text or "asked_wait_seconds" in text:
                found.add(path)
    assert found == writers
    adapter = (crucible_root / "backends" / "openai_compat.py").read_text(
        encoding="utf-8",
    )
    # Written in one place only: the record it builds.
    assert adapter.count('"asked_wait_seconds"') == 1
    assert _sdk_debug.__doc__ is not None and "rate_limit_replies" in _sdk_debug.__doc__


# ----------------------------------------------------------------------
# A local server that answers 429, through the real SDK client
# ----------------------------------------------------------------------


class _RefusingEndpoint(http.server.BaseHTTPRequestHandler):
    """Answers each POST from the server's script: 429 (with headers) or 200."""

    def log_message(self, *args):
        del args

    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        self.rfile.read(length)
        step = self.server.script.pop(0)
        self.server.answered.append(step[0])
        if step[0] == 429:
            body = json.dumps({"error": {"message": "rate limited", "code": 429}})
            self.send_response(429)
            for name, value in step[1].items():
                self.send_header(name, value)
        else:
            body = json.dumps({
                "id": "local-1",
                "object": "chat.completion",
                "created": 0,
                "model": MODEL,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "served"},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 11,
                    "completion_tokens": 3,
                    "total_tokens": 14,
                },
            })
            self.send_response(200)
        encoded = body.encode("utf-8")
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)


def _serve(script):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RefusingEndpoint)
    server.script = list(script)
    server.answered = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server


def _play_server(monkeypatch, script, log_dir):
    waits: list[float] = []
    monkeypatch.setattr(
        "crucible.backends.openai_compat.time.sleep",
        lambda delay: waits.append(delay),
    )
    server = _serve(script)
    try:
        backend = OpenAIBackend(
            model=MODEL,
            capability="read_only",
            base_url=f"http://127.0.0.1:{server.server_port}/v1",
            api_key="local-placeholder",
            log_dir=log_dir,
        )
        invocation = Invocation(
            system="s",
            user="u",
            tools=None,
            max_turns=1,
            budget_usd=None,
            policy=BackendPolicy(
                retry_budget=3,
                timeout_seconds=None,
                on_cancellation="convert_to_backend_error",
                on_max_turns="raise",
            ),
        )
        result = backend.invoke(invocation)
        backend.close()
    finally:
        server.shutdown()
        server.server_close()
    assert server.script == []
    return result, waits, server.answered


def test_local_server_waits_are_unchanged_and_asked_waits_recorded(monkeypatch, tmp_path):
    result, waits, answered = _play_server(
        monkeypatch,
        [
            (429, {"retry-after": "2"}),
            (429, {}),
            (429, {"retry-after": "75", "x-ratelimit-remaining-requests": "0"}),
            (200, {}),
        ],
        tmp_path / "log",
    )

    assert answered == [429, 429, 429, 200]
    # As read: 2 s; none (the schedule's second wait, 8 s); 75 s capped at 60.
    assert sum(waits) == pytest.approx(2.0 + 8.0 + 60.0)
    assert result.error is None
    assert result.final_message == "served"
    assert result.completeness.token_usage_complete is True
    replies = _records(tmp_path / "log")[-1]["result"]["rate_limit_replies"]
    assert [reply["asked_wait_seconds"] for reply in replies] == [2.0, None, 75.0]
    assert replies[2]["rate_limit_headers"] == {
        "retry-after": "75",
        "x-ratelimit-remaining-requests": "0",
    }


def test_local_server_spent_allowance_books_a_complete_zero(monkeypatch, tmp_path):
    result, waits, answered = _play_server(
        monkeypatch,
        [(429, {"retry-after": "100"})] * 6,
        tmp_path / "log",
    )

    assert answered == [429] * 6
    assert sum(waits) == pytest.approx(300.0)
    _assert_booked(result, segments=0, refusals=6)
    replies = _records(tmp_path / "log")[-1]["result"]["rate_limit_replies"]
    assert [reply["asked_wait_seconds"] for reply in replies] == [100.0] * 6


# ----------------------------------------------------------------------
# Beside the reading of a reply cut at the output limit
# ----------------------------------------------------------------------
#
# A spent allowance ends the call on a transport error, never on a cut: its
# result keeps no assistant message, and a review whose re-ask meets it is a
# transport failure, not the exhausted output-limit cut. A 429 that was
# waited on and then served leaves the reading of the served reply as it is.


def _cut_response(text, *, tool_calls=None):
    response = _response(text, tool_calls=tool_calls)
    response.choices[0].finish_reason = "length"
    return response


def _unreadable_tool_calls():
    return [SimpleNamespace(
        id="c1",
        type="function",
        function=SimpleNamespace(name="lookup", arguments="{}"),
    )]


def test_spent_allowance_keeps_no_assistant_message(clock):
    result, _sent = _play(clock, [RateLimitError() for _ in range(_FULL)])

    _assert_booked(result, segments=0, refusals=_FULL)
    assert result.transcript == ()


@pytest.mark.parametrize("readable", [True, False])
def test_a_cut_reply_after_a_waited_429_is_read_as_without_it(clock, readable):
    cut = _cut_response(
        "", tool_calls=None if readable else _unreadable_tool_calls(),
    )
    result, sent = _play(clock, [RateLimitError(), cut])

    assert _waits(sent) == pytest.approx(_SCHEDULE[:1])
    assert result.stop_reason == "max_turns"
    assert isinstance(result.error, MaxTurnsExceeded)
    assert [message.role for message in result.transcript] == (
        ["user", "assistant"] if readable else ["user"]
    )
    assert result.completeness.token_usage_complete is True
    assert result.completeness.cost_complete is True
    assert _unserved(result) == []


def _scripted_backend(clock, script):
    backend = OpenAIBackend(model=MODEL, capability="text")
    steps = iter(script)
    sent: list[float] = []

    def _create(**_kwargs):
        sent.append(clock["now"])
        step = next(steps)
        if isinstance(step, BaseException):
            raise step
        return step

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    return backend, steps, sent


def _review_once(tmp_path, backend):
    from assay.corpus.store import Corpus

    from crucible.rubrics import load
    from crucible.workflows._review import review

    from .test_review_response_retry import _ARTIFACT

    corpus = Corpus(tmp_path / "corpus")
    verdict = review(
        _ARTIFACT,
        load("spec_clarity"),
        backend=backend,
        corpus=corpus,
        response_retry_budget=2,
    )
    return verdict, corpus


def test_a_reask_that_spends_its_allowance_is_not_the_exhausted_cut(
    clock, tmp_path,
):
    from crucible.workflows._resilience import is_transport_failure_verdict
    from crucible.workflows._review import (
        is_output_length_exhausted_verdict,
        output_length_cut_visible_chars,
    )

    backend, steps, sent = _scripted_backend(
        clock, [_cut_response(""), *(RateLimitError() for _ in range(_FULL))],
    )

    verdict, corpus = _review_once(tmp_path, backend)

    assert next(steps, None) is None
    assert len(sent) == 1 + _FULL
    assert verdict.decision == "inconclusive"
    # Not the output-limit event: the round is a Breaker transport failure,
    # so no cut-without-text record and no not-attacked exit can follow.
    assert not is_output_length_exhausted_verdict(verdict, corpus=corpus)
    assert output_length_cut_visible_chars(verdict, corpus=corpus) is None
    assert is_transport_failure_verdict(verdict)
    # Both calls are booked complete: the cut reply as served, the refused
    # request as a typed zero.
    assert not verdict.accounting_debt


def test_a_waited_429_leaves_two_cuts_without_text_as_they_are(
    clock, tmp_path,
):
    from crucible.workflows._review import (
        is_output_length_exhausted_verdict,
        output_length_cut_visible_chars,
    )

    backend, steps, sent = _scripted_backend(
        clock, [RateLimitError(), _cut_response(""), _cut_response("")],
    )

    verdict, corpus = _review_once(tmp_path, backend)

    assert next(steps, None) is None
    assert len(sent) == 3
    assert is_output_length_exhausted_verdict(verdict, corpus=corpus)
    assert output_length_cut_visible_chars(verdict, corpus=corpus) == (0, 0)
    assert not verdict.accounting_debt
