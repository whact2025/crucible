# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Streamed tool-less single-shot requests, a per-role route option.

With ``stream_single_shot`` a role's tool-less single-shot request is sent
streamed and its reply assembled. The reply counts as served only when the
stream ends with exactly one finish chunk followed by exactly one usage
chunk; a served reply is then read by the same code as a reply that is not
streamed. Any other ending after the response headers ends the call exactly
as its wall deadline does: usage unknown, no retry, no partial text kept.

The requests go through the real SDK client and its stream decoder over an
in-memory HTTP transport that plays scripted server-sent event bytes. The
clock is virtual: a scripted wait longer than the client's read timeout
raises the client's read timeout after advancing the clock by that timeout,
as the HTTP connection does. Nothing sleeps and nothing goes out.
"""

from __future__ import annotations

import datetime as real_datetime
import json
import math
from dataclasses import replace
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
import yaml

from assay import BackendPolicy, Invocation
from assay.canonical import serialize
from crucible.backends import openai_compat
from crucible.backends.config import (
    BackendRouting,
    RoleConfig,
    lint_routing_config,
    load_routing,
    resolve_for_role,
    routing_fingerprint,
)
from crucible.backends.openai_compat import OpenAIBackend

_BASE = "https://example.invalid/v1"
_WALL = 2700.0
_SCHEMA = {
    "type": "object",
    "properties": {"tags": {"type": "array", "items": {"type": "string"}}},
    "required": ["tags"],
    "additionalProperties": False,
}
_USAGE = {
    "prompt_tokens": 10,
    "completion_tokens": 20,
    "total_tokens": 30,
    "prompt_tokens_details": {"cached_tokens": 4},
}
_HIDDEN = "HIDDEN-MARKER-7f3"
_VISIBLE = "VISIBLE-MARKER-2c9"


@pytest.fixture(autouse=True)
def _zero_priced_model(monkeypatch, tmp_path):
    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 1\n  output_per_mtok: 2\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


class _FixedDateTime(real_datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)


def _bounds() -> tuple[float, float]:
    return openai_compat._stream_single_shot_bounds()


# ----------------------------------------------------------------------
# Replies
# ----------------------------------------------------------------------


def _chunk(
    *,
    content=None,
    finish=None,
    usage=None,
    choices=True,
    model="x",
    cid="reply-1",
    index=0,
    delta=None,
):
    body = {"id": cid, "object": "chat.completion.chunk", "created": 1,
            "model": model}
    if choices:
        payload = dict(delta or {})
        if content is not None:
            payload["content"] = content
        body["choices"] = [
            {"index": index, "delta": payload, "finish_reason": finish},
        ]
    else:
        body["choices"] = []
    body["usage"] = usage
    return body


def _data(body):
    return ("data", body)


_DONE = ("bytes", b"data: [DONE]\n\n")


def _served_steps(text="ok", finish="stop", usage=_USAGE, parts=None):
    pieces = parts if parts is not None else [text[:1], text[1:]]
    steps = [
        _data(_chunk(delta={"role": "assistant"})),
        _data(_chunk(delta={"reasoning_content": _HIDDEN})),
    ]
    steps += [_data(_chunk(content=piece)) for piece in pieces if piece]
    steps += [
        _data(_chunk(finish=finish)),
        _data(_chunk(choices=False, usage=usage)),
        _DONE,
    ]
    return steps


def _completion(text="ok", finish="stop", usage=_USAGE):
    return {
        "id": "reply-1",
        "object": "chat.completion",
        "created": 1,
        "model": "x",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": finish,
        }],
        "usage": usage,
    }


class _Server:
    """Answers each request from its script, on the virtual clock.

    A script entry is one of:
    ``("json", seconds, body)``: a reply that is not streamed;
    ``("status", code, body)``: an HTTP error status;
    ``("raise", exc)``: the HTTP client raising before any response;
    ``("silent",)``: no response before the client's read timeout;
    ``("stream", seconds, steps)``: response headers after ``seconds``,
    then the body steps ``("data", chunk)``, ``("bytes", raw)``,
    ``("gap", seconds)``, ``("raise", exc)`` and ``("call", fn)``.
    """

    def __init__(self, clock, script):
        self.clock = clock
        self.script = list(script)
        self.requests: list[httpx.Request] = []
        self.timeouts_sent: list[dict] = []
        self.body_read_timeouts: list[float | None] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        entry = self.script[len(self.requests)]
        self.requests.append(request)
        timeouts = request.extensions["timeout"]
        self.timeouts_sent.append(dict(timeouts))
        kind = entry[0]
        if kind == "json":
            self.clock["now"] += entry[1]
            return httpx.Response(200, json=entry[2])
        if kind == "status":
            return httpx.Response(entry[1], json=entry[2])
        if kind == "raise":
            raise entry[1]
        if kind == "silent":
            self.clock["now"] += timeouts["read"]
            raise httpx.ReadTimeout("t")
        seconds, steps = entry[1], entry[2]
        if seconds > timeouts["read"]:
            self.clock["now"] += timeouts["read"]
            raise httpx.ReadTimeout("t")
        self.clock["now"] += seconds
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=self._body(request, steps),
        )

    def _body(self, request, steps):
        # Like the HTTP connection, the read timeout is taken when the body
        # is first read.
        read = request.extensions["timeout"]["read"]
        self.body_read_timeouts.append(read)
        for kind, value in steps:
            if kind == "gap":
                if read is not None and value > read:
                    self.clock["now"] += read
                    raise httpx.ReadTimeout("t")
                self.clock["now"] += value
            elif kind == "data":
                yield b"data: " + json.dumps(value).encode("utf-8") + b"\n\n"
            elif kind == "bytes":
                yield value
            elif kind == "raise":
                raise value
            elif kind == "call":
                value()


def _play(
    monkeypatch,
    log_dir: Path,
    script,
    *,
    option=True,
    wall: float | None = _WALL,
    max_tokens: int | None = None,
    retry_budget: int = 3,
    schema=None,
    holder=None,
):
    """Play one call; ``option=None`` leaves the option out."""

    clock = {"now": 1000.0}
    server = _Server(clock, script)
    kwargs = {} if option is None else {"stream_single_shot": option}
    backend = OpenAIBackend(
        model="x", base_url=_BASE, api_key="unused", capability="read_only",
        log_dir=log_dir, max_tokens=max_tokens, **kwargs,
    )
    if holder is not None:
        holder["backend"] = backend
    backend._client = openai.OpenAI(
        base_url=_BASE,
        api_key="unused",
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(server)),
    )
    invocation = Invocation(
        system="s",
        user="u",
        tools=None,
        max_turns=1,
        budget_usd=None,
        response_schema=schema,
        policy=BackendPolicy(
            retry_budget=retry_budget,
            timeout_seconds=wall,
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
        result = backend.invoke(invocation)
    return SimpleNamespace(
        result=result, server=server, elapsed=clock["now"] - 1000.0,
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


def _without_stream(record: dict) -> dict:
    record = json.loads(json.dumps(record))
    for key in ("duration_s", "full_redacted_result_ref",
                "full_redacted_result_path"):
        record.pop(key, None)
    if isinstance(record.get("result"), dict):
        record["result"].pop("stream", None)
    return record


def _body(request: httpx.Request) -> dict:
    return json.loads(request.content)


def _wall_expiry(monkeypatch, log_dir: Path):
    """Today's terminal of a request that never answers, ended at the wall."""

    return _play(monkeypatch, log_dir, [("silent",)], option=None, wall=300.0)


# ----------------------------------------------------------------------
# The bounds and the option
# ----------------------------------------------------------------------


def _rule(figure) -> float:
    seconds = Fraction(str(figure))
    return float(math.ceil(max(2 * seconds, 60) / 60) * 60)


def test_the_bounds_are_the_rule_applied_to_the_two_figures():
    assert _bounds() == (
        _rule(openai_compat._STREAM_LONGEST_HEADERS_SECONDS),
        _rule(openai_compat._STREAM_LONGEST_SILENT_WAIT_SECONDS),
    )


def test_the_measured_figures_and_the_bounds_in_use_are_pinned():
    # Nothing patched: the module's own figures, as measured, and the two
    # bounds they give. A drift in any of them turns this red.
    assert (
        openai_compat._STREAM_LONGEST_HEADERS_SECONDS,
        openai_compat._STREAM_LONGEST_SILENT_WAIT_SECONDS,
        openai_compat._STREAM_BYTES_DURING_HIDDEN_OUTPUT,
    ) == (5.18, 5.09, True)
    assert openai_compat._STREAM_BYTES_DURING_HIDDEN_OUTPUT is True
    assert openai_compat._STREAM_BOUND_REFUSAL_SECONDS == 240
    assert openai_compat._stream_single_shot_bounds() == (60.0, 60.0)


@pytest.mark.parametrize(
    ("figure", "bound"),
    [
        (0.4, 60.0),     # at least a minute
        (30, 60.0),      # twice is exactly a minute: not pushed up
        (30.5, 120.0),   # just over: rounded up to the next minute
        (45, 120.0),
        (60.01, 180.0),
        (120, 240.0),    # the largest figure the rule accepts
    ],
)
def test_each_bound_is_twice_its_figure_at_least_a_minute_rounded_up(
    monkeypatch, figure, bound,
):
    monkeypatch.setattr(openai_compat, "_STREAM_LONGEST_HEADERS_SECONDS", figure)
    monkeypatch.setattr(
        openai_compat, "_STREAM_LONGEST_SILENT_WAIT_SECONDS", figure,
    )
    assert _bounds() == (bound, bound)


@pytest.mark.parametrize("figure", [0, -1, 120.01, 500])
@pytest.mark.parametrize(
    "name",
    ["_STREAM_LONGEST_HEADERS_SECONDS", "_STREAM_LONGEST_SILENT_WAIT_SECONDS"],
)
def test_the_rule_refuses_a_figure_and_no_route_can_stream(
    monkeypatch, name, figure,
):
    monkeypatch.setattr(openai_compat, name, figure)
    with pytest.raises(ValueError, match="refuse"):
        openai_compat._stream_single_shot_bounds()
    with pytest.raises(ValueError, match="refuse"):
        OpenAIBackend(model="x", stream_single_shot=True)
    # A route without the option does not size them.
    OpenAIBackend(model="x")


@pytest.mark.parametrize("fact", [False, None, 1, "yes"])
def test_the_rule_refuses_a_model_silent_from_the_send_through_hidden_output(
    monkeypatch, fact,
):
    # Response headers only after 28.6 s, nothing before them, the hidden
    # output in one burst after them: the two figures alone would size a
    # minute each, so only the measured fact can refuse them.
    monkeypatch.setattr(openai_compat, "_STREAM_LONGEST_HEADERS_SECONDS", 28.6)
    monkeypatch.setattr(openai_compat, "_STREAM_LONGEST_SILENT_WAIT_SECONDS", 3.0)
    assert (_rule(28.6), _rule(3.0)) == (60.0, 60.0)
    monkeypatch.setattr(
        openai_compat, "_STREAM_BYTES_DURING_HIDDEN_OUTPUT", fact,
    )
    with pytest.raises(ValueError, match="refuse"):
        openai_compat._stream_single_shot_bounds()
    with pytest.raises(ValueError, match="refuse"):
        OpenAIBackend(model="x", stream_single_shot=True)
    OpenAIBackend(model="x")


def test_the_rule_sizes_a_minute_each_for_a_model_sending_bytes_throughout(
    monkeypatch,
):
    monkeypatch.setattr(openai_compat, "_STREAM_LONGEST_HEADERS_SECONDS", 5.18)
    monkeypatch.setattr(openai_compat, "_STREAM_LONGEST_SILENT_WAIT_SECONDS", 5.09)
    monkeypatch.setattr(
        openai_compat, "_STREAM_BYTES_DURING_HIDDEN_OUTPUT", True,
    )
    assert _bounds() == (60.0, 60.0)


@pytest.mark.parametrize("value", ["yes", 1, 0, None])
def test_the_option_must_be_a_bool(value):
    with pytest.raises(ValueError, match="stream_single_shot must be a bool"):
        OpenAIBackend(model="x", stream_single_shot=value)


def _write_route(path: Path, backend: str, extra: dict) -> Path:
    doc = {
        "schema_version": "crucible.backend-routing.v1",
        "default": {"backend": backend, "model": "model"},
        "roles": {"implementer": {"extra": extra}},
    }
    path.write_text(yaml.safe_dump(doc), encoding="utf-8")
    return path


@pytest.mark.parametrize("backend", ["local", "openai_compat"])
@pytest.mark.parametrize("value", [True, False])
def test_routes_accept_the_option_per_role(tmp_path, monkeypatch, backend, value):
    monkeypatch.delenv("CRUCIBLE_BACKEND_CONFIG", raising=False)
    path = _write_route(
        tmp_path / "route.yaml", backend, {"stream_single_shot": value},
    )

    routing = load_routing(config_path=path)
    lint_routing_config(path)
    built = resolve_for_role("implementer", config_path=path)

    assert routing.for_role("implementer").extra == {"stream_single_shot": value}
    assert routing.for_role("breach_judge").extra == {}
    assert built._stream_single_shot is value


@pytest.mark.parametrize("value", ["true", 1, None, [True]])
def test_routes_refuse_a_value_that_is_not_a_bool(tmp_path, monkeypatch, value):
    monkeypatch.delenv("CRUCIBLE_BACKEND_CONFIG", raising=False)
    path = _write_route(
        tmp_path / "route.yaml", "openai_compat", {"stream_single_shot": value},
    )

    with pytest.raises(ValueError, match="stream_single_shot must be a bool"):
        load_routing(config_path=path)
    with pytest.raises(ValueError, match="stream_single_shot must be a bool"):
        lint_routing_config(path)


def test_other_backends_and_misspellings_are_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("CRUCIBLE_BACKEND_CONFIG", raising=False)
    codex = _write_route(
        tmp_path / "codex.yaml", "codex", {"stream_single_shot": True},
    )
    typo = _write_route(
        tmp_path / "typo.yaml", "openai_compat", {"stream_single_shots": True},
    )

    with pytest.raises(ValueError, match="unsupported 'codex' extra fields"):
        load_routing(config_path=codex)
    with pytest.raises(ValueError, match="extra fields"):
        load_routing(config_path=typo)


def test_the_option_moves_the_fingerprint_only_of_a_route_that_sets_it():
    def _routing(extra):
        return BackendRouting(
            default=RoleConfig(backend="openai_compat", model="m"),
            roles={"breach_judge": RoleConfig(extra=extra)},
        )

    assert routing_fingerprint(_routing({})) == routing_fingerprint(_routing({}))
    assert routing_fingerprint(_routing({})) != routing_fingerprint(
        _routing({"stream_single_shot": True})
    )
    assert routing_fingerprint(
        _routing({"stream_single_shot": True})
    ) != routing_fingerprint(_routing({"stream_single_shot": False}))


# ----------------------------------------------------------------------
# Without the option nothing changes
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "script",
    [
        [("json", 1.0, _completion())],
        [("json", 1.0, _completion("cut", "length"))],
        [("silent",)],
        [("status", 503, {"error": {"message": "busy"}}),
         ("json", 1.0, _completion())],
    ],
    ids=["served", "cut", "silent", "503_then_served"],
)
def test_the_option_off_sends_and_writes_what_a_route_without_it_does(
    monkeypatch, tmp_path, script,
):
    off = _play(monkeypatch, tmp_path / "off", script, option=False)
    absent = _play(monkeypatch, tmp_path / "absent", script, option=None)

    assert [_body(r) for r in off.server.requests] == [
        _body(r) for r in absent.server.requests
    ]
    assert [dict(r.headers) for r in off.server.requests] == [
        dict(r.headers) for r in absent.server.requests
    ]
    assert off.server.timeouts_sent == absent.server.timeouts_sent
    assert serialize(off.result) == serialize(absent.result)
    assert _all_bytes(tmp_path / "off") == _all_bytes(tmp_path / "absent")
    for record in _records(tmp_path / "off"):
        assert record["result"] is None or "stream" not in record["result"]


# One call per terminal a route without the option can reach. The digests
# were taken from these plays on the adapter as it was before the option
# existed; a route without the option must still send, return and write
# exactly that.
_TODAYS_PLAYS = {
    "served": {"script": [("json", 1.0, _completion())]},
    "served_schema": {
        "script": [("json", 1.0, _completion('{"tags":[]}'))],
        "schema": _SCHEMA,
    },
    "cut": {"script": [("json", 1.0, _completion("cut", "length"))]},
    "empty_then_served": {
        "script": [("json", 1.0, _completion("")),
                   ("json", 1.0, _completion())],
    },
    "usage_incomplete": {
        "script": [("json", 1.0, _completion(usage={"prompt_tokens": 10}))],
    },
    "usage_absent": {"script": [("json", 1.0, _completion(usage=None))]},
    "silent_until_the_wall": {"script": [("silent",)], "wall": 300.0},
    "silent_until_the_request_bound": {"script": [("silent",)]},
    "server_error_then_served": {
        "script": [("status", 503, {"error": {"message": "busy"}}),
                   ("json", 1.0, _completion())],
    },
    "server_error_with_usage_then_served": {
        "script": [("status", 503, {"error": {"message": "busy"},
                                    "usage": _USAGE}),
                   ("json", 1.0, _completion())],
    },
    "server_errors_until_the_budget": {
        "script": [("status", 503, {"error": {"message": "busy"}})] * 3,
    },
    "rate_limited_then_served": {
        "script": [("status", 429, {"error": {"message": "slow down"}}),
                   ("json", 1.0, _completion())],
    },
    "client_error": {
        "script": [("status", 400, {"error": {"message": "bad"}})],
    },
    "connect_error_then_served": {
        "script": [("raise", httpx.ConnectError("refused")),
                   ("json", 1.0, _completion())],
    },
}

_TODAYS_DIGESTS = {
    "served": (
        "96853325758c1a56e65389f9de322588"
        "c0f4834eb50a3ad4d8086211028b7e15"
    ),
    "served_schema": (
        "21c167ada582cdfa7903cbfd4fb5a508"
        "4bf28a0ad6dc44ab9eac0a4426930015"
    ),
    "cut": (
        "460f792c44ab0f595b53a6e81b0dda68"
        "f71a0619285760e5c5ccbc2a44a6ee5c"
    ),
    "empty_then_served": (
        "fcfb2c2f8c6ab5477b5c15138ab4ea6f"
        "bfed3dac60f6b9a72c7778425add3ca5"
    ),
    "usage_incomplete": (
        "97ec64d9ccf74d76217032ce079b1f57"
        "308cddf806d50ff8853e4a3258394b1a"
    ),
    "usage_absent": (
        "6df55a9bf2e2c47c881790211a3d3ff4"
        "f5129bc266cb3457c44776d5d93e5095"
    ),
    "silent_until_the_wall": (
        "b9555021009ef96d548aa8834af8bbe4"
        "b58bcbcb34202b07b0c34de23776f2b0"
    ),
    "silent_until_the_request_bound": (
        "db04c3b2a335f0b536cb6f26686e7654"
        "d3ca0bedec896cbe636265a544c7096a"
    ),
    "server_error_then_served": (
        "e6d61f540af5a302853e254e4230269e"
        "1e0189872aa63864a39f3f4702e8b6bb"
    ),
    "server_error_with_usage_then_served": (
        "66333e5b8cd767bbdb85f7482b5405c0"
        "d99688843794d4db3c852e21fed7688f"
    ),
    "server_errors_until_the_budget": (
        "4646ad6fda5bf52c94291bad1f730b34"
        "d69480b10ef96df49b61a04de4e5015b"
    ),
    "rate_limited_then_served": (
        "886b6a7c20e184a742d072f0733c7fa7"
        "57b2f2abe53f4c187071e0902330e948"
    ),
    "client_error": (
        "36e52665cbf015f381213c0dbccf4b5f"
        "4056453b538fee7d5f042b7961b234c9"
    ),
    "connect_error_then_served": (
        "038d17c6f25c1a492214cf21ea70f151"
        "93a2101a75e06762982880e7759f6e79"
    ),
}


def _observation(play, log_dir: Path) -> dict:
    """What a call sent, returned and wrote, free of host-dependent bytes."""

    def _text(raw: bytes) -> str:
        return raw.decode("utf-8").replace(str(log_dir), "<log>")

    return {
        "requests": [
            {
                "body": _body(request),
                "content_type": request.headers.get("content-type"),
                "read_timeout": request.headers.get("x-stainless-read-timeout"),
                "timeouts": timeouts,
            }
            for request, timeouts in zip(
                play.server.requests, play.server.timeouts_sent, strict=True,
            )
        ],
        "result": _text(serialize(play.result)),
        "records": {
            name: _text(raw) for name, raw in _all_bytes(log_dir).items()
        },
        "elapsed": play.elapsed,
    }


@pytest.mark.parametrize("name", sorted(_TODAYS_PLAYS))
def test_without_the_option_every_terminal_is_todays(
    monkeypatch, tmp_path, name,
):
    import hashlib

    log_dir = tmp_path / "log"
    play = _play(monkeypatch, log_dir, option=None, **_TODAYS_PLAYS[name])
    observed = json.dumps(
        _observation(play, log_dir), sort_keys=True, ensure_ascii=True,
    )
    digest = hashlib.sha256(observed.encode("ascii")).hexdigest()

    assert digest == _TODAYS_DIGESTS[name], observed[:4000]


def test_a_role_with_tools_never_streams(monkeypatch, tmp_path):
    from tests.test_backends_openai_compat import _StubToolSet

    sent: list[dict] = []

    def _create(**kwargs):
        sent.append(kwargs)
        return SimpleNamespace(
            id="reply-1",
            model="x",
            choices=[SimpleNamespace(
                message=SimpleNamespace(
                    content="done",
                    tool_calls=None,
                    reasoning_content=None,
                    provider_specific_fields=None,
                ),
                finish_reason="stop",
            )],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    backend = OpenAIBackend(
        model="x", capability="read_only", log_dir=tmp_path,
        stream_single_shot=True,
    )
    backend.attach_toolset(_StubToolSet())
    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    result = backend.invoke(Invocation(
        system="s", user="u", tools=None, max_turns=2, budget_usd=None,
    ))

    assert result.final_message == "done"
    assert sent
    for kwargs in sent:
        assert not {"stream", "stream_options", "extra_headers"} & set(kwargs)
        assert not hasattr(kwargs["timeout"], "read")


# ----------------------------------------------------------------------
# The streamed request
# ----------------------------------------------------------------------


def test_the_request_adds_only_the_stream_keys_and_announces_the_wall(
    monkeypatch, tmp_path,
):
    first_byte, idle = _bounds()
    on = _play(
        monkeypatch, tmp_path / "on", [("stream", 1.0, _served_steps())],
        schema=_SCHEMA,
    )
    off = _play(
        monkeypatch, tmp_path / "off", [("json", 1.0, _completion())],
        option=None, schema=_SCHEMA,
    )

    (on_request,) = on.server.requests
    (off_request,) = off.server.requests
    on_body = _body(on_request)
    assert on_body.pop("stream") is True
    assert on_body.pop("stream_options") == {"include_usage": True}
    assert on_body == _body(off_request)
    # The wall left when the request was built, not the first-byte bound.
    assert on_request.headers["x-stainless-read-timeout"] == str(_WALL)
    assert off_request.headers["x-stainless-read-timeout"] == "540.0"
    assert on.server.timeouts_sent == [{
        "connect": first_byte, "read": first_byte,
        "write": first_byte, "pool": first_byte,
    }]
    # The body is read under the idle bound.
    assert on.server.body_read_timeouts == [idle]
    assert on.result.stop_reason == "end_turn"


def test_both_bounds_are_capped_by_what_is_left_of_the_wall(
    monkeypatch, tmp_path,
):
    first_byte, idle = _bounds()
    wall = first_byte / 2
    play = _play(
        monkeypatch, tmp_path, [("stream", 1.0, _served_steps())], wall=wall,
    )

    assert play.server.timeouts_sent[0]["read"] == wall
    assert play.server.body_read_timeouts == [min(idle, wall - 1.0)]
    assert play.result.stop_reason == "end_turn"


def test_without_a_wall_no_read_timeout_is_announced(monkeypatch, tmp_path):
    first_byte, idle = _bounds()
    play = _play(
        monkeypatch, tmp_path, [("stream", 1.0, _served_steps())], wall=None,
    )

    (request,) = play.server.requests
    assert "x-stainless-read-timeout" not in request.headers
    assert play.server.timeouts_sent[0]["connect"] == first_byte
    assert play.server.body_read_timeouts == [idle]
    assert play.result.stop_reason == "end_turn"


# ----------------------------------------------------------------------
# A served stream is read as a reply that is not streamed
# ----------------------------------------------------------------------


def test_a_served_stream_gives_the_result_of_the_same_reply_not_streamed(
    monkeypatch, tmp_path,
):
    text = '{"tags":["caf\u00e9","a\\"b","\\u00e9"]}'
    parts = [text[i:i + 1] for i in range(len(text))]
    on = _play(
        monkeypatch, tmp_path / "on",
        [("stream", 1.0, _served_steps(text, parts=parts))], schema=_SCHEMA,
    )
    off = _play(
        monkeypatch, tmp_path / "off", [("json", 1.0, _completion(text))],
        option=None, schema=_SCHEMA,
    )

    assert on.result.final_message == text
    assert serialize(on.result) == serialize(off.result)
    assert on.result.usage.input_tokens == 10
    assert on.result.usage.output_tokens == 20
    assert on.result.pricing_evidence.complete is True
    (segment,) = on.result.pricing_evidence.segments
    assert (segment.cache_creation_tokens, segment.cache_read_tokens) == (0, 0)
    assert [_without_stream(r) for r in _records(tmp_path / "on")] == [
        _without_stream(r) for r in _records(tmp_path / "off")
    ]
    (record,) = _records(tmp_path / "on")
    stream = record["result"]["stream"]
    assert stream["served"] is True
    assert stream["reason"] == "served"
    assert stream["content_chunks"] == len(parts)
    assert stream["content_chars"] == len(text)
    assert stream["finish_chunks"] == 1
    assert stream["usage_chunks"] == 1
    assert stream["hidden_chunks"] == 2
    assert stream["headers_s"] == 1.0
    # The full redacted copy carries it too.
    sidecar = json.loads(
        (tmp_path / "on" / record["full_redacted_result_path"]).read_text(
            encoding="utf-8",
        )
    )
    assert sidecar["result"]["stream"] == stream


def test_hidden_output_never_reaches_the_result_or_a_record(
    monkeypatch, tmp_path,
):
    steps = [
        _data(_chunk(delta={"role": "assistant"})),
        _data(_chunk(delta={"reasoning_content": _HIDDEN})),
        _data(_chunk(delta={"reasoning": [{"type": "opaque", "data": _HIDDEN}]})),
        _data(_chunk(delta={"provider_specific_fields": {"x": _HIDDEN}})),
        _data(_chunk(delta={"refusal": _HIDDEN})),
        _data(_chunk(delta={"tool_calls": [{
            "index": 0, "id": "call-1", "type": "function",
            "function": {"name": "f", "arguments": _HIDDEN},
        }]})),
        _data(_chunk(content="ok")),
        _data(_chunk(finish="stop")),
        _data(_chunk(choices=False, usage=_USAGE)),
        _DONE,
    ]
    play = _play(monkeypatch, tmp_path, [("stream", 1.0, steps)])

    assert play.result.final_message == "ok"
    assert _HIDDEN not in serialize(play.result).decode("utf-8")
    for content in _all_bytes(tmp_path).values():
        assert _HIDDEN.encode("utf-8") not in content
    (record,) = _records(tmp_path)
    assert record["result"]["stream"]["hidden_chunks"] == 6


def test_a_cut_stream_is_the_typed_cut_of_a_reply_not_streamed(
    monkeypatch, tmp_path,
):
    on = _play(
        monkeypatch, tmp_path / "on",
        [("stream", 1.0, _served_steps("cut", finish="length"))],
    )
    off = _play(
        monkeypatch, tmp_path / "off",
        [("json", 1.0, _completion("cut", "length"))], option=None,
    )

    assert on.result.stop_reason == "max_turns"
    assert "finish_reason=length" in on.result.error.message
    assert serialize(on.result) == serialize(off.result)


def test_an_empty_served_reply_is_retried_as_today(monkeypatch, tmp_path):
    on = _play(
        monkeypatch, tmp_path / "on",
        [("stream", 1.0, _served_steps("", parts=[])),
         ("stream", 1.0, _served_steps())],
    )
    off = _play(
        monkeypatch, tmp_path / "off",
        [("json", 1.0, _completion("")), ("json", 1.0, _completion())],
        option=None,
    )

    assert len(on.server.requests) == 2
    assert on.result.final_message == "ok"
    assert serialize(on.result) == serialize(off.result)


@pytest.mark.parametrize(
    "usage",
    [
        {"prompt_tokens": "10", "completion_tokens": 20},
        {"prompt_tokens": 10},
        {"prompt_tokens": 10, "completion_tokens": 2.0},
    ],
    ids=["string", "missing", "float"],
)
def test_incomplete_usage_is_booked_as_for_a_reply_not_streamed(
    monkeypatch, tmp_path, usage,
):
    on = _play(
        monkeypatch, tmp_path / "on",
        [("stream", 1.0, _served_steps(usage=usage))],
    )
    off = _play(
        monkeypatch, tmp_path / "off",
        [("json", 1.0, _completion(usage=usage))], option=None,
    )

    assert on.result.completeness.token_usage_complete is False
    assert serialize(on.result) == serialize(off.result)


def test_usage_beside_a_choice_is_never_booked(monkeypatch, tmp_path):
    steps = [
        _data(_chunk(content="ok", usage={
            "prompt_tokens": 999, "completion_tokens": 999,
        })),
        _data(_chunk(finish="stop")),
        _data(_chunk(choices=False, usage=_USAGE)),
    ]
    play = _play(monkeypatch, tmp_path, [("stream", 1.0, steps)])

    assert play.result.usage.input_tokens == 10
    assert play.result.usage.output_tokens == 20
    (record,) = _records(tmp_path)
    assert record["result"]["stream"]["progress_usage_chunks"] == 1


def test_choiceless_chunks_after_the_finish_are_allowed_before_the_usage(
    monkeypatch, tmp_path,
):
    steps = [
        _data(_chunk(content="ok")),
        _data(_chunk(finish="stop")),
        _data(_chunk(choices=False)),
        _data(_chunk(choices=False, usage=_USAGE)),
        ("bytes", b": keep-alive\n\n"),
    ]
    play = _play(monkeypatch, tmp_path, [("stream", 1.0, steps)])

    assert play.result.stop_reason == "end_turn"


def _usage_chunk_with_choice(usage=_USAGE, *, choice=None):
    """A usage chunk that carries one choice; by default one adding nothing."""

    body = _chunk(usage=usage)
    if choice is not None:
        body["choices"] = [choice]
    return body


# Usage chunks whose one choice adds nothing to the reply.
_EMPTY_CHOICES = {
    "empty_delta": {"index": 0, "delta": {}, "finish_reason": None},
    "null_content": {"index": 0, "delta": {"content": None}, "finish_reason": None},
    "empty_content": {"index": 0, "delta": {"content": ""}, "finish_reason": None},
    "role_only": {
        "index": 0, "delta": {"role": "assistant"}, "finish_reason": None,
    },
    "empty_fields": {
        "index": 0,
        "delta": {"tool_calls": [], "refusal": None, "reasoning_content": ""},
        "finish_reason": None,
    },
    "no_delta": {"index": 0, "finish_reason": None},
    "same_finish_reason": {"index": 0, "delta": {}, "finish_reason": "stop"},
}


@pytest.mark.parametrize("case", sorted(_EMPTY_CHOICES))
def test_a_usage_chunk_whose_choice_adds_nothing_is_the_usage_chunk(
    monkeypatch, tmp_path, case,
):
    text = '{"tags":["a"]}'
    steps = _served_steps(text)
    steps[-2] = _data(_usage_chunk_with_choice(choice=_EMPTY_CHOICES[case]))
    on = _play(monkeypatch, tmp_path / "on", [("stream", 1.0, steps)],
               schema=_SCHEMA)
    off = _play(
        monkeypatch, tmp_path / "off", [("json", 1.0, _completion(text))],
        option=None, schema=_SCHEMA,
    )

    assert on.result.final_message == text
    assert serialize(on.result) == serialize(off.result)
    assert on.result.usage.input_tokens == 10
    assert on.result.usage.output_tokens == 20
    assert on.result.pricing_evidence.complete is True
    assert [_without_stream(r) for r in _records(tmp_path / "on")] == [
        _without_stream(r) for r in _records(tmp_path / "off")
    ]
    (record,) = _records(tmp_path / "on")
    stream = record["result"]["stream"]
    assert (stream["served"], stream["reason"]) == (True, "served")
    assert (stream["finish_chunks"], stream["usage_chunks"]) == (1, 1)


def test_the_measured_shape_of_a_cut_reply_is_the_typed_cut(
    monkeypatch, tmp_path,
):
    steps = _served_steps("cut", finish="length")
    steps[-2] = _data(_usage_chunk_with_choice())
    on = _play(monkeypatch, tmp_path / "on", [("stream", 1.0, steps)])
    off = _play(
        monkeypatch, tmp_path / "off",
        [("json", 1.0, _completion("cut", "length"))], option=None,
    )

    assert on.result.stop_reason == "max_turns"
    assert serialize(on.result) == serialize(off.result)


@pytest.mark.parametrize("shape", ["choice_adds_nothing", "no_choices"])
def test_an_extra_numeric_usage_key_books_the_same_usage_and_cost(
    monkeypatch, tmp_path, shape,
):
    def steps(usage):
        played = _served_steps(usage=usage)
        if shape == "choice_adds_nothing":
            played[-2] = _data(_usage_chunk_with_choice(usage))
        return played

    plain = _play(monkeypatch, tmp_path / "plain", [("stream", 1.0, steps(_USAGE))])
    extra = _play(
        monkeypatch, tmp_path / "extra",
        [("stream", 1.0, steps({**_USAGE, "cost": 0.0125}))],
    )
    off = _play(
        monkeypatch, tmp_path / "off",
        [("json", 1.0, _completion(usage={**_USAGE, "cost": 0.0125}))],
        option=None,
    )

    assert extra.result.stop_reason == "end_turn"
    assert extra.result.usage == plain.result.usage
    assert extra.result.pricing_evidence == plain.result.pricing_evidence
    assert serialize(extra.result) == serialize(plain.result)
    assert serialize(extra.result) == serialize(off.result)


@pytest.mark.parametrize("max_tokens", [16_384, 65_536])
def test_a_live_stream_outlasts_the_bound_of_a_reply_not_streamed(
    monkeypatch, tmp_path, max_tokens,
):
    idle = _bounds()[1]
    beats = math.ceil(900 / (idle - 1)) + 1
    steps = [_data(_chunk(delta={"role": "assistant"}))]
    for _ in range(beats):
        steps += [("gap", idle - 1), _data(_chunk(delta={"reasoning_content": "r"}))]
    steps += _served_steps()[2:]
    play = _play(
        monkeypatch, tmp_path, [("stream", 1.0, steps)], max_tokens=max_tokens,
    )

    assert play.elapsed > 780.0
    assert play.result.stop_reason == "end_turn"
    assert len(play.server.requests) == 1


# ----------------------------------------------------------------------
# Every other ending is the wall's terminal
# ----------------------------------------------------------------------


_NOT_SERVED = {
    "finish_without_usage": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(finish="stop")), _DONE],
        "no_usage_chunk",
    ),
    "done_before_usage": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(finish="stop")), _DONE,
         _data(_chunk(choices=False, usage=_USAGE))],
        "no_usage_chunk",
    ),
    "body_ends_without_finish": (
        [_data(_chunk(content=_VISIBLE))],
        "no_finish_reason",
    ),
    "usage_before_finish": (
        [_data(_chunk(content=_VISIBLE)),
         _data(_chunk(choices=False, usage=_USAGE)),
         _data(_chunk(finish="stop"))],
        "usage_before_finish",
    ),
    "usage_twice": (
        [_data(_chunk(content=_VISIBLE, finish="stop")),
         _data(_chunk(choices=False, usage=_USAGE)),
         _data(_chunk(choices=False, usage=_USAGE))],
        "usage_repeated",
    ),
    "content_after_usage": (
        [_data(_chunk(content=_VISIBLE, finish="stop")),
         _data(_chunk(choices=False, usage=_USAGE)),
         _data(_chunk(content="more"))],
        "data_after_usage",
    ),
    "choiceless_after_usage": (
        [_data(_chunk(content=_VISIBLE, finish="stop")),
         _data(_chunk(choices=False, usage=_USAGE)),
         _data(_chunk(choices=False))],
        "data_after_usage",
    ),
    "second_finish": (
        [_data(_chunk(content=_VISIBLE, finish="stop")),
         _data(_chunk(finish="stop")),
         _data(_chunk(choices=False, usage=_USAGE))],
        "choice_after_finish",
    ),
    "content_after_finish": (
        [_data(_chunk(content=_VISIBLE, finish="stop")),
         _data(_chunk(content="more")),
         _data(_chunk(choices=False, usage=_USAGE))],
        "choice_after_finish",
    ),
    # A choice in the usage chunk that adds anything to the reply.
    "usage_choice_content": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(finish="stop")),
         _data(_usage_chunk_with_choice(choice={
             "index": 0, "delta": {"content": "a"}, "finish_reason": None,
         }))],
        "choice_after_finish",
    ),
    "usage_choice_tool_call": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(finish="stop")),
         _data(_usage_chunk_with_choice(choice={
             "index": 0,
             "delta": {"tool_calls": [{
                 "index": 0, "id": "call-1", "type": "function",
                 "function": {"name": "f", "arguments": "{}"},
             }]},
             "finish_reason": None,
         }))],
        "choice_after_finish",
    ),
    "usage_choice_refusal": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(finish="stop")),
         _data(_usage_chunk_with_choice(choice={
             "index": 0, "delta": {"refusal": "r"}, "finish_reason": None,
         }))],
        "choice_after_finish",
    ),
    "usage_choice_other_field": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(finish="stop")),
         _data(_usage_chunk_with_choice(choice={
             "index": 0, "delta": {"reasoning_content": "r"},
             "finish_reason": None,
         }))],
        "choice_after_finish",
    ),
    "usage_choice_other_finish": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(finish="stop")),
         _data(_usage_chunk_with_choice(choice={
             "index": 0, "delta": {}, "finish_reason": "length",
         }))],
        "choice_after_finish",
    ),
    "usage_choice_second_index": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(finish="stop")),
         _data(_usage_chunk_with_choice(choice={
             "index": 1, "delta": {}, "finish_reason": None,
         }))],
        "invalid_chunk",
    ),
    "empty_choice_without_usage_after_finish": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(finish="stop")),
         _data(_chunk()), _data(_chunk(choices=False, usage=_USAGE))],
        "choice_after_finish",
    ),
    "usage_choice_twice": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(finish="stop")),
         _data(_usage_chunk_with_choice()), _data(_usage_chunk_with_choice())],
        "usage_repeated",
    ),
    "data_after_usage_choice": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(finish="stop")),
         _data(_usage_chunk_with_choice()), _data(_chunk(choices=False))],
        "data_after_usage",
    ),
    "two_choices": (
        [_data({**_chunk(content=_VISIBLE), "choices": [
            {"index": 0, "delta": {"content": "a"}, "finish_reason": None},
            {"index": 1, "delta": {"content": "b"}, "finish_reason": None},
        ]})],
        "invalid_chunk",
    ),
    "second_index": (
        [_data(_chunk(content=_VISIBLE, index=1))],
        "invalid_chunk",
    ),
    "content_not_a_string": (
        [_data(_chunk(content=[{"type": "text", "text": _VISIBLE}]))],
        "invalid_chunk",
    ),
    "empty_finish_reason": (
        [_data(_chunk(content=_VISIBLE, finish=""))],
        "invalid_chunk",
    ),
    "model_changed": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(content="b", model="y"))],
        "model_changed",
    ),
    "id_changed": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(content="b", cid="reply-2"))],
        "id_changed",
    ),
    "error_event": (
        [_data(_chunk(content=_VISIBLE)), _data({"error": {"message": "busy"}})],
        "stream_error_event",
    ),
    "error_event_before_the_first_chunk": (
        [_data({"error": {"message": "busy", "code": 503}})],
        "stream_error_event",
    ),
    "error_event_with_usage_after_the_finish": (
        [_data(_chunk(content=_VISIBLE)), _data(_chunk(finish="stop")),
         _data({"error": {"message": "busy", "code": 503}, "usage": _USAGE})],
        "stream_error_event",
    ),
    "empty_data_line": (
        [_data(_chunk(content=_VISIBLE)), ("bytes", b"data:\n\n")],
        "invalid_chunk",
    ),
    "body_cut": (
        [_data(_chunk(content=_VISIBLE)),
         ("raise", httpx.RemoteProtocolError("peer closed connection"))],
        "transport_error",
    ),
}


@pytest.mark.parametrize("case", sorted(_NOT_SERVED))
def test_a_stream_that_is_not_served_ends_as_at_the_wall(
    monkeypatch, tmp_path, case,
):
    steps, reason = _NOT_SERVED[case]
    play = _play(monkeypatch, tmp_path / "now", [("stream", 1.0, steps)])
    wall = _wall_expiry(monkeypatch, tmp_path / "wall")

    # One request, no retry, the wall's result exactly.
    assert len(play.server.requests) == 1
    assert serialize(play.result) == serialize(wall.result)
    assert play.result.final_message == ""
    assert play.result.transcript == ()
    assert play.result.stop_reason == "timeout"
    assert play.result.completeness.token_usage_complete is False
    (record,) = _records(tmp_path / "now")
    assert record["result"]["stream"]["served"] is False
    assert record["result"]["stream"]["reason"] == reason
    assert record["result"]["stop_exception"]["limit"] == "stream_incomplete"
    assert record["result"]["finish_reasons"] == []
    for content in _all_bytes(tmp_path / "now").values():
        assert _VISIBLE.encode("utf-8") not in content


def test_an_idle_stream_ends_at_the_idle_bound(monkeypatch, tmp_path):
    idle = _bounds()[1]
    steps = [_data(_chunk(content=_VISIBLE)), ("gap", idle + 5)]
    play = _play(monkeypatch, tmp_path / "now", [("stream", 1.0, steps)])
    wall = _wall_expiry(monkeypatch, tmp_path / "wall")

    assert len(play.server.requests) == 1
    assert play.elapsed == 1.0 + idle
    assert serialize(play.result) == serialize(wall.result)
    (record,) = _records(tmp_path / "now")
    assert record["result"]["stop_exception"] == {
        "exception_class": "StreamedReplyNotServed",
        "cause_class": "ReadTimeout",
        "phase": "read",
        "response_received": True,
        "limit": "idle_bound",
    }
    assert record["result"]["stream"]["reason"] == "idle_bound"
    assert record["result"]["stream"]["idle_bound_s"] == idle


def test_headers_that_never_come_end_at_the_first_byte_bound(
    monkeypatch, tmp_path,
):
    first_byte = _bounds()[0]
    play = _play(
        monkeypatch, tmp_path / "now",
        [("stream", first_byte + 10, _served_steps())],
    )
    wall = _wall_expiry(monkeypatch, tmp_path / "wall")

    assert len(play.server.requests) == 1
    assert play.elapsed == first_byte
    assert serialize(play.result) == serialize(wall.result)
    (record,) = _records(tmp_path / "now")
    assert record["result"]["stop_exception"] == {
        "exception_class": "StreamedReplyNotServed",
        "cause_class": "APITimeoutError",
        "phase": "read",
        "response_received": None,
        "limit": "first_byte_bound",
    }
    stream = record["result"]["stream"]
    assert stream["reason"] == "first_byte_bound"
    assert stream["headers_s"] is None
    assert stream["idle_bound_s"] is None


def test_a_wall_shorter_than_the_first_byte_bound_is_the_wall(
    monkeypatch, tmp_path,
):
    first_byte = _bounds()[0]
    wall = first_byte / 2
    play = _play(
        monkeypatch, tmp_path, [("stream", first_byte + 10, [])], wall=wall,
    )

    assert play.elapsed == wall
    assert play.result.stop_reason == "timeout"
    (record,) = _records(tmp_path)
    assert record["result"]["stop_exception"]["limit"] == "call_wall"
    assert record["result"]["stream"]["reason"] == "stopped"


def test_the_wall_ends_a_stream_of_choiceless_chunks(monkeypatch, tmp_path):
    steps = [_data(_chunk(delta={"role": "assistant"}))]
    for _ in range(60):
        steps += [("gap", 10.0), _data(_chunk(choices=False))]
    steps += _served_steps()[2:]
    play = _play(monkeypatch, tmp_path / "now", [("stream", 1.0, steps)], wall=300.0)
    wall = _wall_expiry(monkeypatch, tmp_path / "wall")

    assert len(play.server.requests) == 1
    assert 300.0 <= play.elapsed <= 310.0
    assert serialize(play.result) == serialize(wall.result)
    (record,) = _records(tmp_path / "now")
    assert record["result"]["stop_exception"]["limit"] == "call_wall"
    assert record["result"]["stream"]["reason"] == "stopped"


def test_closing_the_backend_during_a_stream_is_the_cancellation(
    monkeypatch, tmp_path,
):
    holder: dict = {}
    steps = [
        _data(_chunk(content=_VISIBLE)),
        ("call", lambda: holder["backend"].close()),
    ] + _served_steps()[2:]
    play = _play(monkeypatch, tmp_path, [("stream", 1.0, steps)], holder=holder)

    assert len(play.server.requests) == 1
    assert play.result.stop_reason == "cancelled"
    assert play.result.final_message == ""
    (record,) = _records(tmp_path)
    assert record["result"]["stream"]["reason"] == "stopped"


# ----------------------------------------------------------------------
# Before the headers a request is handled as one that is not streamed
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "refusal",
    [
        ("raise", httpx.ConnectTimeout("t")),
        ("raise", httpx.ConnectError("refused")),
        ("status", 503, {"error": {"message": "busy"}}),
    ],
    ids=["connect_timeout", "connect_error", "503"],
)
def test_an_error_before_the_headers_takes_todays_retry(
    monkeypatch, tmp_path, refusal,
):
    on = _play(
        monkeypatch, tmp_path / "on", [refusal, ("stream", 1.0, _served_steps())],
    )
    off = _play(
        monkeypatch, tmp_path / "off", [refusal, ("json", 1.0, _completion())],
        option=None,
    )

    assert len(on.server.requests) == 2
    assert on.result.final_message == "ok"
    on_events = [(e.kind, e.name) for e in on.result.execution_trace.events]
    off_events = [(e.kind, e.name) for e in off.result.execution_trace.events]
    if refusal[0] == "status":
        # The bound of the refused attempt counts every byte of the body it
        # serialises, the two stream keys included: a larger over-count.
        on_bound = next(n for k, n in on_events if n and "server_error" in n)
        off_bound = next(n for k, n in off_events if n and "server_error" in n)
        on_input = int(on_bound.split(":")[2])
        off_input = int(off_bound.split(":")[2])
        extra = len(',"stream":true,"stream_options":{"include_usage":true}')
        assert on_input == off_input + extra
        on_events = [e for e in on_events if e[1] != on_bound]
        off_events = [e for e in off_events if e[1] != off_bound]
        # Only the attempt's upper bound moves with it.
        on_bounds = on.result.usage.cost_bounds.segments
        off_bounds = off.result.usage.cost_bounds.segments
        assert on_bounds[0].upper_bound_usd > off_bounds[0].upper_bound_usd
        assert replace(
            on.result.usage,
            cost_bounds=replace(
                on.result.usage.cost_bounds,
                segments=(
                    replace(
                        on_bounds[0],
                        upper_bound_usd=off_bounds[0].upper_bound_usd,
                    ),
                    *on_bounds[1:],
                ),
            ),
        ) == off.result.usage
        assert on.result.completeness == off.result.completeness
    else:
        assert serialize(on.result) == serialize(off.result)
    assert on_events == off_events
    first, second = _records(tmp_path / "on")
    assert first["result"]["stream"]["reason"] == "request_error"
    assert second["result"]["stream"]["reason"] == "served"


# ----------------------------------------------------------------------
# The record field is read by nothing
# ----------------------------------------------------------------------


def test_no_reader_of_the_record_outside_the_adapter_and_the_dump():
    import assay
    import crucible

    crucible_root = Path(crucible.__file__).resolve().parent
    assay_root = Path(assay.__file__).resolve().parent
    found = set()
    for root in (crucible_root, assay_root):
        for path in root.rglob("*.py"):
            relative = path.relative_to(root).parts
            if any(part.startswith(".") or part == "tests" for part in relative):
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "stream_record" in text or 'result_payload["stream"]' in text:
                found.add(path)
    assert found == {
        crucible_root / "backends" / "openai_compat.py",
        crucible_root / "backends" / "_sdk_debug.py",
    }


def test_the_returned_result_has_no_slot_for_the_record(monkeypatch, tmp_path):
    play = _play(monkeypatch, tmp_path, [("stream", 1.0, _served_steps())])

    with pytest.raises(TypeError):
        replace(play.result, stream={})
