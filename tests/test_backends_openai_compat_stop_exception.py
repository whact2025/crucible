# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""What the OpenAI-compatible call record keeps of a request a stop cut short.

When the call's wall deadline or a stop ends a call while a request raised,
the SDK debug record of that call keeps ``result.stop_exception``: the caught
exception's class, its cause's class, the request phase from the HTTP
client's typed timeout classes, and whether a response had arrived. It is
diagnostic only. The result the adapter returns, and so everything booked,
decided or retried on it, is the same as without it, and a call that does not
end this way writes the same record bytes as before.

The client is scripted and the clock is virtual: nothing sleeps and nothing
goes out.
"""

from __future__ import annotations

import asyncio
import datetime as real_datetime
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest

from assay import BackendPolicy, Invocation, InvocationResult
from assay.canonical import serialize
from crucible.backends import _sdk_debug, openai_compat
from crucible.backends.openai_compat import OpenAIBackend

_WALL = 10.0
_REQUEST = httpx.Request("POST", "https://example.invalid/v1/chat/completions")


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


def _response(text):
    return SimpleNamespace(
        id="request-1",
        model="x",
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=text,
                tool_calls=None,
                reasoning_content=None,
                provider_specific_fields=None,
            ),
            finish_reason="stop",
        )],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=20),
    )


def _chained(outer: BaseException, cause: BaseException | None):
    outer.__cause__ = cause
    return outer


def _timeout(cause: BaseException | None) -> BaseException:
    return _chained(openai.APITimeoutError(request=_REQUEST), cause)


# What the stop does while the request is in flight.
def _past_the_wall(clock, backend):
    del backend
    clock["now"] += _WALL + 1.0


def _closed(clock, backend):
    del clock
    backend._close_event.set()


def _play(
    monkeypatch,
    log_dir: Path,
    raised: BaseException | None,
    *,
    stop=_past_the_wall,
    retry_budget: int = 3,
    as_today: bool = False,
) -> InvocationResult:
    """Play one call whose only request raises ``raised`` at a stop.

    ``raised=None`` plays a served call instead. ``as_today`` calls the debug
    sink exactly as the adapter called it before the record kept the field,
    so the two plays are compared within one commit.
    """

    clock = {"now": 1000.0}
    backend = OpenAIBackend(model="x", capability="read_only", log_dir=log_dir)

    def _create(**_kwargs):
        if raised is None:
            return _response("ok")
        stop(clock, backend)
        raise raised

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    invocation = Invocation(
        system="s",
        user="u",
        tools=None,
        max_turns=1,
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
        if as_today:
            original = _sdk_debug.SdkDebugSink.dump

            def _dump_as_today(self, **kwargs):
                kwargs.pop("stop_exception", None)
                return original(self, **kwargs)

            patch.setattr(_sdk_debug.SdkDebugSink, "dump", _dump_as_today)
        return backend.invoke(invocation)


def _record(log_dir: Path) -> dict:
    (path,) = log_dir.glob("sdk_*_openai_compat.json")
    return json.loads(path.read_text(encoding="utf-8"))


def _stop_exception(log_dir: Path):
    return _record(log_dir)["result"].get("stop_exception")


# ----------------------------------------------------------------------
# What the field records
# ----------------------------------------------------------------------


def test_pinned_http_client_has_a_typed_timeout_for_each_phase():
    for name in ("ConnectTimeout", "WriteTimeout", "ReadTimeout", "PoolTimeout"):
        assert issubclass(getattr(httpx, name), httpx.TimeoutException)


def test_read_timeout_records_its_class_its_cause_and_phase_read(
    monkeypatch, tmp_path,
):
    result = _play(monkeypatch, tmp_path, _timeout(httpx.ReadTimeout("t")))

    assert result.stop_reason == "timeout"
    assert _stop_exception(tmp_path) == {
        "exception_class": "APITimeoutError",
        "cause_class": "ReadTimeout",
        "phase": "read",
        # A read timeout does not tell whether the headers had come.
        "response_received": None,
        "limit": "call_wall",
    }


@pytest.mark.parametrize(
    ("cause", "phase"),
    [
        (httpx.ConnectTimeout("t"), "connect"),
        (httpx.PoolTimeout("t"), "pool"),
    ],
    ids=["connect", "pool"],
)
def test_connect_and_pool_timeouts_record_their_phase_and_no_response(
    monkeypatch, tmp_path, cause, phase,
):
    _play(monkeypatch, tmp_path, _timeout(cause))

    assert _stop_exception(tmp_path) == {
        "exception_class": "APITimeoutError",
        "cause_class": type(cause).__name__,
        "phase": phase,
        "response_received": False,
        "limit": "call_wall",
    }


def test_write_timeout_records_phase_write(monkeypatch, tmp_path):
    _play(monkeypatch, tmp_path, _timeout(httpx.WriteTimeout("t")))

    assert _stop_exception(tmp_path) == {
        "exception_class": "APITimeoutError",
        "cause_class": "WriteTimeout",
        "phase": "write",
        "response_received": None,
        "limit": "call_wall",
    }


def test_phase_is_found_further_down_the_chain_of_causes(monkeypatch, tmp_path):
    cause = _chained(RuntimeError("wrapped"), httpx.ConnectTimeout("t"))
    _play(monkeypatch, tmp_path, _timeout(cause))

    assert _stop_exception(tmp_path) == {
        "exception_class": "APITimeoutError",
        "cause_class": "RuntimeError",
        "phase": "connect",
        "response_received": False,
        "limit": "call_wall",
    }


class ReadTimeout(Exception):
    """Named like the client's class, but not one of its typed classes."""


@pytest.mark.parametrize(
    ("raised", "exception_class", "cause_class"),
    [
        (TimeoutError("read timed out"), "TimeoutError", None),
        (_timeout(ReadTimeout("t")), "APITimeoutError", "ReadTimeout"),
        (
            _chained(
                openai.APIConnectionError(request=_REQUEST),
                httpx.ReadError("t"),
            ),
            "APIConnectionError",
            "ReadError",
        ),
    ],
    ids=["no_cause", "lookalike_name", "typed_non_timeout"],
)
def test_a_cause_the_code_cannot_type_records_unknown(
    monkeypatch, tmp_path, raised, exception_class, cause_class,
):
    _play(monkeypatch, tmp_path, raised)

    assert _stop_exception(tmp_path) == {
        "exception_class": exception_class,
        "cause_class": cause_class,
        "phase": "unknown",
        "response_received": None,
        "limit": "call_wall",
    }


def test_an_exception_holding_the_reply_records_a_response(monkeypatch, tmp_path):
    raised = openai.InternalServerError(
        "server error",
        response=httpx.Response(500, request=_REQUEST),
        body=None,
    )
    _play(monkeypatch, tmp_path, raised)

    assert _stop_exception(tmp_path) == {
        "exception_class": "InternalServerError",
        "cause_class": None,
        "phase": "unknown",
        "response_received": True,
        "limit": "call_wall",
    }


def test_a_stop_records_what_the_code_knows(monkeypatch, tmp_path):
    raised = _chained(
        openai.APIConnectionError(request=_REQUEST), httpx.ReadError("t"),
    )
    result = _play(monkeypatch, tmp_path, raised, stop=_closed)

    assert result.stop_reason == "cancelled"
    assert _stop_exception(tmp_path) == {
        "exception_class": "APIConnectionError",
        "cause_class": "ReadError",
        "phase": "unknown",
        "response_received": None,
        "limit": None,
    }


def test_a_cancelled_request_records_what_the_code_knows(monkeypatch, tmp_path):
    def _no_stop(clock, backend):
        del clock, backend

    result = _play(
        monkeypatch, tmp_path, asyncio.CancelledError(),
        stop=_no_stop, retry_budget=1,
    )

    assert result.stop_reason == "cancelled"
    assert _stop_exception(tmp_path) == {
        "exception_class": "CancelledError",
        "cause_class": None,
        "phase": "unknown",
        "response_received": None,
        "limit": None,
    }


# ----------------------------------------------------------------------
# Nothing else changes
# ----------------------------------------------------------------------


_STOPS = {
    "read": (_timeout(httpx.ReadTimeout("t")), _past_the_wall),
    "connect": (_timeout(httpx.ConnectTimeout("t")), _past_the_wall),
    "untyped": (TimeoutError("t"), _past_the_wall),
    "closed": (
        _chained(openai.APIConnectionError(request=_REQUEST), httpx.ReadError("t")),
        _closed,
    ),
}


@pytest.mark.parametrize("name", sorted(_STOPS))
def test_the_returned_result_is_the_same_as_today(monkeypatch, tmp_path, name):
    raised, stop = _STOPS[name]
    now = _play(monkeypatch, tmp_path / "now", raised, stop=stop)
    today = _play(monkeypatch, tmp_path / "today", raised, stop=stop, as_today=True)

    assert now == today
    assert serialize(now) == serialize(today)
    assert now.usage == today.usage
    assert now.completeness == today.completeness
    assert now.error == today.error
    assert now.pricing_evidence == today.pricing_evidence
    if name == "closed":
        assert now.stop_reason == "cancelled"
    else:
        assert now.stop_reason == "timeout"
        assert now.error.retriable is False
        assert now.error.http_status is None
    assert now.completeness.token_usage_complete is False
    assert now.completeness.cost_complete is False


@pytest.mark.parametrize("name", sorted(_STOPS))
def test_the_record_differs_from_today_only_by_the_field(
    monkeypatch, tmp_path, name,
):
    raised, stop = _STOPS[name]
    _play(monkeypatch, tmp_path / "now", raised, stop=stop)
    _play(monkeypatch, tmp_path / "today", raised, stop=stop, as_today=True)

    now = _record(tmp_path / "now")
    today = _record(tmp_path / "today")
    assert "stop_exception" not in today["result"]
    assert now["result"].pop("stop_exception")["exception_class"]
    # The kept full result differs by the field, so its reference does too.
    for key in ("full_redacted_result_ref", "full_redacted_result_path"):
        now.pop(key)
        today.pop(key)
    assert now == today


def test_a_served_call_writes_the_same_record_bytes_as_today(monkeypatch, tmp_path):
    now_result = _play(monkeypatch, tmp_path / "now", None)
    today_result = _play(monkeypatch, tmp_path / "today", None, as_today=True)

    assert serialize(now_result) == serialize(today_result)
    now_files = sorted(
        path.relative_to(tmp_path / "now")
        for path in (tmp_path / "now").rglob("*") if path.is_file()
    )
    today_files = sorted(
        path.relative_to(tmp_path / "today")
        for path in (tmp_path / "today").rglob("*") if path.is_file()
    )
    assert now_files == today_files
    for relative in now_files:
        assert (tmp_path / "now" / relative).read_bytes() == (
            tmp_path / "today" / relative
        ).read_bytes()
    assert "stop_exception" not in _record(tmp_path / "now")["result"]


def test_breach_books_and_skips_the_round_as_today(monkeypatch, tmp_path):
    """The attack round run on each result books the same debt and skip."""

    from tests.test_workflows_breach import (
        ScriptedBackend,
        _breaker_with_attacks,
        _implementation_response,
        _patch_backend,
        _setup_corpus,
    )

    raised, stop = _STOPS["read"]
    results = {
        "now": _play(monkeypatch, tmp_path / "logs-now", raised, stop=stop),
        "today": _play(
            monkeypatch, tmp_path / "logs-today", raised, stop=stop,
            as_today=True,
        ),
    }

    class _StoppedBreaker(ScriptedBackend):
        def __init__(self, first: InvocationResult):
            super().__init__([_breaker_with_attacks("a"), _implementation_response()])
            self.first = first

        def invoke(self, invocation):
            if not self.calls:
                self.calls.append(invocation)
                self._responses.pop(0)
                return self.first
            return super().invoke(invocation)

    outcomes = {}
    for label, first in results.items():
        root = tmp_path / label
        root.mkdir()
        corpus, diff = _setup_corpus(root)
        scripted = _StoppedBreaker(first)
        with monkeypatch.context() as patch:
            _patch_backend(patch, scripted)
            patch.setattr(
                "crucible.workflows.breach._build_verify.build_and_verify",
                lambda *args, **kwargs: pytest.fail(
                    "accounting debt must stop before executable follow-up"
                ),
            )
            patch.chdir(root)
            from crucible.workflows import breach as breach_mod

            rc = breach_mod.main([
                "--spec", str(corpus.spec_dir), "--diff", str(diff),
                "--max-rounds", "1",
            ])
        run_dir = sorted((corpus.spec_dir / "runs").glob("*breach*"))[-1]
        summary = json.loads((run_dir / "summary.json").read_text())
        outcomes[label] = (rc, len(scripted.calls), summary)

    rc, calls, summary = outcomes["now"]
    assert rc == 3
    assert calls == 1
    assert summary["status"] == "incomplete_accounting"
    assert summary["rounds"][0]["skip_reason"] == "breaker_accounting_debt"
    assert summary["costs"]["accounting_debt"] is True
    assert outcomes["today"][:2] == (rc, calls)
    today = outcomes["today"][2]
    for key in ("status", "rounds", "costs"):
        assert json.dumps(summary[key], sort_keys=True) == json.dumps(
            today[key], sort_keys=True,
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
            if "stop_exception" in text:
                found.add(path)
    assert found == writers


def test_the_returned_result_has_no_slot_for_the_field(monkeypatch, tmp_path):
    result = _play(monkeypatch, tmp_path, _timeout(httpx.ReadTimeout("t")))

    assert "stop_exception" not in json.dumps(
        json.loads(serialize(result)), sort_keys=True,
    )
    with pytest.raises(TypeError):
        replace(result, stop_exception={})
