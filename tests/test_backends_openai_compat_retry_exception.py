# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""What the OpenAI-compatible call record keeps of a retried transport error.

When a request ends on a transport error with no HTTP status and the adapter
retries it (a request without tools, a tool loop or a final-answer request),
the SDK debug record of the call keeps ``result.retry_exceptions``: for each
such retried error, the class name of the exception's cause, the request
phase typed from the HTTP client's exception classes on the chain of causes
only, and whether a response had arrived. It is record only. The result the
adapter returns, and so everything booked, retried or decided on it, is the
same as without it; ``result.stop_exception`` stays a stop's field; a 429 or
server-error reply adds nothing; a call without such a retry writes the same
record bytes as before.

The client is scripted and the clock is virtual: nothing sleeps and nothing
goes out.
"""

from __future__ import annotations

import datetime as real_datetime
import json
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from assay import BackendPolicy, Invocation
from assay.canonical import serialize
from crucible.backends import _sdk_debug, openai_compat
from crucible.backends.openai_compat import OpenAIBackend
from crucible.workflows._diagnostic_cost import call_accounting_covered

_WALL = 3600.0
_REQUEST = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
# Text that an error carries and the record must never hold.
_MARKER = "marker-text-of-an-error"
_FIELDS = {"cause_class", "phase", "response_received"}

_TABLE = [
    ("ConnectError", "connect_or_pool", False),
    ("ConnectTimeout", "connect_or_pool", False),
    ("PoolTimeout", "connect_or_pool", False),
    ("WriteError", "write", None),
    ("WriteTimeout", "write", None),
    ("ReadError", "read_or_protocol", None),
    ("ReadTimeout", "read_or_protocol", None),
    ("RemoteProtocolError", "read_or_protocol", None),
]


@pytest.fixture(autouse=True)
def _zero_priced_model(monkeypatch, tmp_path):
    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


class _FixedDateTime(real_datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)


def _response(text, *, tool_calls=None):
    return SimpleNamespace(
        id="request-1",
        model="x",
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=text,
                tool_calls=tool_calls,
                reasoning_content=None,
                provider_specific_fields=None,
            ),
            finish_reason="stop",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20),
    )


def _tool_round():
    return _response(
        "",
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


def _chained(outer: BaseException, cause: BaseException | None):
    outer.__cause__ = cause
    return outer


def _sdk_error(cause_name: str | None, *, message: str = _MARKER):
    """The SDK's error for a cause of the HTTP client, as the SDK raises it."""

    if cause_name is None:
        return openai.APIConnectionError(message=message, request=_REQUEST)
    cause = getattr(httpx, cause_name)(_MARKER)
    if cause_name.endswith("Timeout"):
        return _chained(openai.APITimeoutError(request=_REQUEST), cause)
    return _chained(
        openai.APIConnectionError(message=message, request=_REQUEST), cause,
    )


def _status_error(status: int):
    return openai.InternalServerError(
        _MARKER,
        response=httpx.Response(status, request=_REQUEST),
        body=None,
    )


class _RateLimited(Exception):
    """An SDK status error that carries the provider's 429 reply."""

    def __init__(self):
        super().__init__(_MARKER)
        self.status_code = 429
        self.response = SimpleNamespace(
            status_code=429, headers={"retry-after": "1"},
        )


def _past_the_wall_then(raised):
    def _step(clock):
        clock["now"] += _WALL + 1.0
        raise raised

    return _step


# Where the retried request is sent: (play keywords, replies before the
# request, its reply when served).
_SITES = {
    "single_shot": (dict(), lambda: [], lambda: [_response("answer")]),
    "tool_loop": (
        dict(tools=True, max_turns=5),
        lambda: [_tool_round()],
        lambda: [_response("DONE")],
    ),
    "finalization": (
        dict(tools=True, max_turns=1),
        lambda: [_tool_round()],
        lambda: [_response("forced answer")],
    ),
}


def _site_script(site, *raised):
    _, before, after = _SITES[site]
    return [*before(), *raised, *after()]


def _play(
    monkeypatch,
    log_dir: Path,
    script,
    *,
    tools: bool = False,
    max_turns: int = 1,
    retry_budget: int = 3,
    as_main: bool = False,
):
    """Play ``script`` (replies, exceptions, or steps given the clock).

    ``as_main`` calls the debug sink exactly as the adapter called it before
    the record kept the field, so the two plays are compared within one
    commit.
    """

    clock = {"now": 1000.0}
    backend = OpenAIBackend(model="x", capability="read_only", log_dir=log_dir)
    if tools:
        backend.attach_toolset(_ToolSet())
    steps = iter(script)
    sent = []

    def _create(**kwargs):
        sent.append(kwargs.get("timeout"))
        step = next(steps)
        if callable(step):
            return step(clock)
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
        policy=BackendPolicy(
            retry_budget=retry_budget,
            timeout_seconds=_WALL,
            on_cancellation="convert_to_backend_error",
            on_max_turns="raise",
        ),
    )
    with monkeypatch.context() as patch:
        patch.setattr(
            "crucible.backends.openai_compat.time.monotonic",
            lambda: clock["now"],
        )
        patch.setattr(
            "crucible.backends.openai_compat.time.sleep",
            lambda delay: clock.__setitem__("now", clock["now"] + delay),
        )
        patch.setattr(
            openai_compat,
            "datetime",
            SimpleNamespace(
                datetime=_FixedDateTime,
                timezone=real_datetime.timezone,
            ),
        )
        if as_main:
            original = _sdk_debug.SdkDebugSink.dump

            def _dump_as_main(self, **kwargs):
                kwargs.pop("retry_exceptions", None)
                return original(self, **kwargs)

            patch.setattr(_sdk_debug.SdkDebugSink, "dump", _dump_as_main)
        result = backend.invoke(invocation)
    assert next(steps, None) is None, "script not played to its end"
    return SimpleNamespace(result=result, sent=sent)


def _site_play(monkeypatch, log_dir, site, *raised, as_main=False):
    keywords, _, _ = _SITES[site]
    return _play(
        monkeypatch, log_dir, _site_script(site, *raised),
        as_main=as_main, **keywords,
    )


def _records(log_dir: Path) -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(log_dir.glob("sdk_*_openai_compat.json"))
    ]


def _all_bytes(log_dir: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(log_dir)): path.read_bytes()
        for path in sorted(log_dir.rglob("*")) if path.is_file()
    }


def _events(result):
    return [(e.kind, e.name) for e in result.execution_trace.events]


def _assert_same_outcome(now, main):
    """Result, usage, completeness, retries and booking are the same."""

    assert now.sent == main.sent
    assert now.result == main.result
    assert serialize(now.result) == serialize(main.result)
    assert now.result.usage == main.result.usage
    assert now.result.completeness == main.result.completeness
    assert now.result.pricing_evidence == main.result.pricing_evidence
    assert now.result.error == main.result.error
    assert _events(now.result) == _events(main.result)
    assert call_accounting_covered(now.result, policy=None) is (
        call_accounting_covered(main.result, policy=None)
    )


def _records_without_the_field(log_dir: Path) -> list[dict]:
    records = _records(log_dir)
    for record in records:
        record["result"].pop("retry_exceptions", None)
        # The kept full result differs by the field, so its reference does.
        for key in ("full_redacted_result_ref", "full_redacted_result_path"):
            record.pop(key)
    return records


# ----------------------------------------------------------------------
# The phase table, typed from the client library's classes only
# ----------------------------------------------------------------------


def test_pinned_http_client_has_each_class_of_the_table():
    for name, _phase, _received in _TABLE:
        assert issubclass(getattr(httpx, name), httpx.TransportError)


@pytest.mark.parametrize(("cause_name", "phase", "received"), _TABLE)
def test_each_class_of_the_table_types_its_phase(cause_name, phase, received):
    evidence = openai_compat._retry_exception_evidence(_sdk_error(cause_name))

    assert evidence == {
        "cause_class": cause_name,
        "phase": phase,
        "response_received": received,
    }


def test_the_phase_is_found_further_down_the_chain_of_causes():
    cause = _chained(RuntimeError(_MARKER), httpx.WriteError(_MARKER))
    raised = _chained(openai.APIConnectionError(request=_REQUEST), cause)

    assert openai_compat._retry_exception_evidence(raised) == {
        "cause_class": "RuntimeError",
        "phase": "write",
        "response_received": None,
    }


class ConnectError(Exception):
    """Named like the client's class, but not one of its classes."""


@pytest.mark.parametrize(
    ("raised", "cause_class"),
    [
        # A bare SDK connection error with no cause, whose text names a phase.
        (
            openai.APIConnectionError(
                message="connect failed: connection refused", request=_REQUEST,
            ),
            None,
        ),
        # A lookalike class name is not the client's class.
        (
            _chained(
                openai.APIConnectionError(request=_REQUEST),
                ConnectError("connect"),
            ),
            "ConnectError",
        ),
        # An operating-system error the adapter retries, with no cause.
        (ConnectionRefusedError("connect refused"), None),
        # Another client class, outside the table.
        (
            _chained(
                openai.APIConnectionError(request=_REQUEST),
                httpx.LocalProtocolError("connect"),
            ),
            "LocalProtocolError",
        ),
    ],
    ids=["bare_no_cause", "lookalike_name", "os_error", "outside_the_table"],
)
def test_what_the_classes_do_not_type_is_unknown(raised, cause_class):
    assert openai_compat._retry_exception_evidence(raised) == {
        "cause_class": cause_class,
        "phase": "unknown",
        "response_received": None,
    }


def test_text_naming_another_phase_is_never_read():
    """The liar case: the text says connect, the cause class says read."""

    raised = _chained(
        openai.APIConnectionError(
            message="connect timeout while connecting", request=_REQUEST,
        ),
        httpx.ReadError("connect error before any byte was sent"),
    )

    assert openai_compat._retry_exception_evidence(raised) == {
        "cause_class": "ReadError",
        "phase": "read_or_protocol",
        "response_received": None,
    }


def test_a_fault_while_typing_gives_unknown(monkeypatch):
    def _raise(exc):
        raise RuntimeError("typing failed")

    monkeypatch.setattr(openai_compat, "_retry_exception_fields", _raise)

    assert openai_compat._retry_exception_evidence(_sdk_error("ConnectError")) == {
        "cause_class": None,
        "phase": "unknown",
        "response_received": None,
    }


# ----------------------------------------------------------------------
# Every retry site writes the field, never the stop's field
# ----------------------------------------------------------------------


@pytest.mark.parametrize("site", sorted(_SITES))
def test_a_retried_transport_error_writes_the_field_at_each_site(
    monkeypatch, tmp_path, site,
):
    play = _site_play(monkeypatch, tmp_path, site, _sdk_error("ConnectError"))

    assert play.result.error is None or site == "finalization"
    records = _records(tmp_path)
    assert records[-1]["result"]["retry_exceptions"] == [{
        "cause_class": "ConnectError",
        "phase": "connect_or_pool",
        "response_received": False,
    }]
    assert all("stop_exception" not in record["result"] for record in records)


@pytest.mark.parametrize("site", sorted(_SITES))
def test_two_retried_errors_are_kept_in_order(monkeypatch, tmp_path, site):
    _site_play(
        monkeypatch, tmp_path, site,
        _sdk_error("ReadTimeout"), _sdk_error(None),
    )

    assert _records(tmp_path)[-1]["result"]["retry_exceptions"] == [
        {
            "cause_class": "ReadTimeout",
            "phase": "read_or_protocol",
            "response_received": None,
        },
        {"cause_class": None, "phase": "unknown", "response_received": None},
    ]


@pytest.mark.parametrize("site", sorted(_SITES))
def test_the_record_holds_no_text_of_an_error(monkeypatch, tmp_path, site):
    _site_play(
        monkeypatch, tmp_path, site,
        _sdk_error("RemoteProtocolError", message=_MARKER),
    )

    for record in _records(tmp_path):
        entries = record["result"].get("retry_exceptions", [])
        assert _MARKER not in json.dumps(entries)
        for entry in entries:
            assert set(entry) == _FIELDS
            assert entry["cause_class"] is None or isinstance(
                entry["cause_class"], str,
            )
            assert entry["phase"] in {
                "connect_or_pool", "write", "read_or_protocol", "unknown",
            }
            assert entry["response_received"] in (False, None)


@pytest.mark.parametrize("site", sorted(_SITES))
def test_the_outcome_is_the_same_as_on_the_main_line(monkeypatch, tmp_path, site):
    now = _site_play(
        monkeypatch, tmp_path / "now", site, _sdk_error("ConnectError"),
    )
    main = _site_play(
        monkeypatch, tmp_path / "main", site, _sdk_error("ConnectError"),
        as_main=True,
    )

    _assert_same_outcome(now, main)
    assert ("retry", "transport") in _events(now.result)
    assert now.result.completeness.token_usage_complete is False
    assert now.result.completeness.cost_complete is False
    assert not call_accounting_covered(now.result, policy=None)
    assert all(
        "retry_exceptions" not in record["result"]
        for record in _records(tmp_path / "main")
    )
    assert _records_without_the_field(tmp_path / "now") == (
        _records_without_the_field(tmp_path / "main")
    )


@pytest.mark.parametrize("site", sorted(_SITES))
def test_a_fault_while_typing_changes_no_outcome(monkeypatch, tmp_path, site):
    def _raise(exc):
        raise RuntimeError("typing failed")

    with monkeypatch.context() as patch:
        patch.setattr(openai_compat, "_retry_exception_fields", _raise)
        now = _site_play(
            monkeypatch, tmp_path / "now", site, _sdk_error("ConnectError"),
        )
    main = _site_play(
        monkeypatch, tmp_path / "main", site, _sdk_error("ConnectError"),
        as_main=True,
    )

    _assert_same_outcome(now, main)
    assert _records(tmp_path / "now")[-1]["result"]["retry_exceptions"] == [
        {"cause_class": None, "phase": "unknown", "response_received": None},
    ]
    assert _records_without_the_field(tmp_path / "now") == (
        _records_without_the_field(tmp_path / "main")
    )


# ----------------------------------------------------------------------
# Nothing else writes it, and a stop keeps its own field
# ----------------------------------------------------------------------


@pytest.mark.parametrize("site", sorted(_SITES))
def test_a_call_with_no_retried_transport_error_writes_the_same_bytes(
    monkeypatch, tmp_path, site,
):
    now = _site_play(monkeypatch, tmp_path / "now", site)
    main = _site_play(monkeypatch, tmp_path / "main", site, as_main=True)

    _assert_same_outcome(now, main)
    assert _all_bytes(tmp_path / "now") == _all_bytes(tmp_path / "main")
    assert all(
        "retry_exceptions" not in record["result"]
        for record in _records(tmp_path / "now")
    )


@pytest.mark.parametrize(
    "raised",
    [_RateLimited, lambda: _status_error(503), lambda: _status_error(500)],
    ids=["429", "503", "500"],
)
@pytest.mark.parametrize("site", sorted(_SITES))
def test_a_status_reply_retry_writes_nothing_new(
    monkeypatch, tmp_path, site, raised,
):
    now = _site_play(monkeypatch, tmp_path / "now", site, raised())
    main = _site_play(monkeypatch, tmp_path / "main", site, raised(), as_main=True)

    _assert_same_outcome(now, main)
    assert _all_bytes(tmp_path / "now") == _all_bytes(tmp_path / "main")
    assert all(
        "retry_exceptions" not in record["result"]
        for record in _records(tmp_path / "now")
    )


def test_a_stop_still_writes_the_stop_field_as_before(monkeypatch, tmp_path):
    script = [
        _sdk_error("ConnectError"),
        _past_the_wall_then(
            _chained(
                openai.APITimeoutError(request=_REQUEST),
                httpx.ReadTimeout(_MARKER),
            ),
        ),
    ]
    now = _play(monkeypatch, tmp_path / "now", list(script))
    main = _play(monkeypatch, tmp_path / "main", list(script), as_main=True)

    _assert_same_outcome(now, main)
    assert now.result.stop_reason == "timeout"
    first, last = _records(tmp_path / "now")
    assert "stop_exception" not in first["result"]
    assert last["result"]["stop_exception"] == {
        "exception_class": "APITimeoutError",
        "cause_class": "ReadTimeout",
        "phase": "read",
        "response_received": None,
        "limit": "call_wall",
    }
    entry = {
        "cause_class": "ConnectError",
        "phase": "connect_or_pool",
        "response_received": False,
    }
    assert first["result"]["retry_exceptions"] == [entry]
    assert last["result"]["retry_exceptions"] == [entry]
    assert [
        record["result"]["stop_exception"]
        for record in _records(tmp_path / "main")
        if "stop_exception" in record["result"]
    ] == [last["result"]["stop_exception"]]
    assert _records_without_the_field(tmp_path / "now") == (
        _records_without_the_field(tmp_path / "main")
    )


def test_no_reader_of_the_field_outside_the_record_and_the_dump():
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
            if "retry_exception" in text:
                found.add(path)
    assert found == writers


def test_the_returned_result_has_no_slot_for_the_field(monkeypatch, tmp_path):
    play = _site_play(
        monkeypatch, tmp_path, "single_shot", _sdk_error("ConnectError"),
    )

    assert "retry_exception" not in json.dumps(
        json.loads(serialize(play.result)), sort_keys=True,
    )


def test_the_debug_record_module_describes_the_field():
    doc = _sdk_debug.__doc__ or ""
    assert "result.retry_exceptions" in doc
    for word in ("connect_or_pool", "write", "read_or_protocol", "unknown"):
        assert word in doc
