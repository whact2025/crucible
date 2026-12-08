# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The bounds of a streamed single-shot request on a real loopback socket.

A streamed request is handed its first-byte bound as the client timeout;
once the response headers arrive the adapter sets the read timeout of the
body to the idle bound, which the HTTP connection takes when the body is
first read. These tests show on the locked HTTP client that the headers are
bounded by the first-byte bound, the body by the idle bound, that any byte
(a keep-alive comment line too) keeps a stream alive, and that the call
wall ends a stream that keeps sending bytes the adapter never sees as
chunks. The server runs on 127.0.0.1 in a thread; bounds are shortened so
the file takes a few seconds of real time.
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.metadata import version
from pathlib import Path

import pytest

from assay import BackendPolicy, Invocation
from crucible.backends.openai_compat import OpenAIBackend

_FIRST_BYTE = 0.5
_IDLE = 1.5


@pytest.fixture(autouse=True)
def _loopback_only(monkeypatch, tmp_path):
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY",
                 "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


def _event(body) -> bytes:
    return b"data: " + json.dumps(body).encode("utf-8") + b"\n\n"


def _chunk(content=None, finish=None, usage=None, choices=True):
    body = {"id": "reply-1", "object": "chat.completion.chunk", "created": 1,
            "model": "x", "usage": usage}
    if choices:
        delta = {} if content is None else {"content": content}
        body["choices"] = [{"index": 0, "delta": delta, "finish_reason": finish}]
    else:
        body["choices"] = []
    return body


_ENDING = [
    _event(_chunk(content="ok")),
    _event(_chunk(finish="stop")),
    _event(_chunk(choices=False, usage={"prompt_tokens": 1,
                                         "completion_tokens": 1})),
    b"data: [DONE]\n\n",
]


class _Script:
    """What the server does: a delay before the headers, then body steps."""

    headers_after = 0.0
    steps: list = []
    stop = threading.Event()


def _handler(script: type[_Script]):
    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # silence the server log
            del args

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            if script.stop.wait(script.headers_after):
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                for step in script.steps:
                    if isinstance(step, (int, float)):
                        if script.stop.wait(step):
                            return
                        continue
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(step), step))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
            except OSError:
                return

    return _Handler


@pytest.fixture
def server():
    class Script(_Script):
        steps: list = []
        stop = threading.Event()

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _handler(Script))
    httpd.daemon_threads = True
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    Script.url = f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    try:
        yield Script
    finally:
        Script.stop.set()
        httpd.shutdown()
        httpd.server_close()


def _call(server, log_dir: Path, *, wall: float = 30.0):
    backend = OpenAIBackend(
        model="x", base_url=server.url, api_key="unused",
        capability="read_only", log_dir=log_dir, stream_single_shot=True,
    )
    backend._stream_bounds = (_FIRST_BYTE, _IDLE)
    try:
        result = backend.invoke(Invocation(
            system="s", user="u", tools=None, max_turns=1, budget_usd=None,
            policy=BackendPolicy(
                retry_budget=1,
                timeout_seconds=wall,
                on_cancellation="convert_to_backend_error",
                on_max_turns="raise",
            ),
        ))
    finally:
        backend.close()
    (path,) = log_dir.glob("sdk_*_openai_compat.json")
    record = json.loads(path.read_text(encoding="utf-8"))["result"]
    return result, record


def test_the_locked_http_client_is_the_one_these_tests_read():
    assert version("httpx") == "0.28.1"
    assert version("httpcore") == "1.0.9"
    assert version("openai") == "2.44.0"


def test_late_headers_end_at_the_first_byte_bound(server, tmp_path):
    server.headers_after = 4.0
    server.steps = list(_ENDING)

    result, record = _call(server, tmp_path)

    assert result.stop_reason == "timeout"
    assert record["stop_exception"]["limit"] == "first_byte_bound"
    # Ended by the bound, long before the headers would have come.
    assert _FIRST_BYTE <= record["stream"]["ended_s"] < 4.0


def test_the_body_is_bounded_by_the_idle_bound_not_the_first_byte_bound(
    server, tmp_path,
):
    server.steps = [1.0, _event(_chunk(content="o")), 1.0] + list(_ENDING)

    result, record = _call(server, tmp_path)

    assert result.stop_reason == "end_turn"
    assert result.final_message == "ook"
    assert record["stream"]["served"] is True


def test_a_body_gap_longer_than_the_idle_bound_ends_the_stream(server, tmp_path):
    server.steps = [_event(_chunk(content="o")), 5.0] + list(_ENDING)

    result, record = _call(server, tmp_path)

    assert result.stop_reason == "timeout"
    assert record["stop_exception"]["limit"] == "idle_bound"
    assert record["stream"]["reason"] == "idle_bound"
    assert _IDLE <= record["stream"]["ended_s"] < 5.0


def test_comment_lines_keep_a_silent_stream_alive(server, tmp_path):
    keep_alive = [step for _ in range(4) for step in (1.0, b": keep-alive\n\n")]
    server.steps = [_event(_chunk(content="o"))] + keep_alive + list(_ENDING)

    result, record = _call(server, tmp_path)

    assert result.stop_reason == "end_turn"
    assert record["stream"]["served"] is True
    # The comment lines never reached the adapter as chunks.
    assert record["stream"]["max_chunk_gap_s"] > _IDLE


def test_the_wall_ends_a_stream_that_only_sends_comment_lines(server, tmp_path):
    keep_alive = [step for _ in range(40) for step in (0.3, b": keep-alive\n\n")]
    server.steps = [_event(_chunk(content="o"))] + keep_alive + list(_ENDING)

    result, record = _call(server, tmp_path, wall=2.0)

    assert result.stop_reason == "timeout"
    assert result.final_message == ""
    assert record["stop_exception"]["limit"] == "call_wall"
    assert record["stream"]["reason"] == "stopped"
    # Ended at the first byte after the wall, well before the body's end
    # (about 12 seconds away).
    assert record["stream"]["ended_s"] < 2.0 + _IDLE
