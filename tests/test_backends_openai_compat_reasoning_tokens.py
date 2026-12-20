# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""What the OpenAI-compatible call record keeps of a reply's reasoning count.

A served reply may report ``usage.completion_tokens_details.reasoning_tokens``.
The SDK debug record of the call keeps ``result.reply_reasoning_tokens``: one
entry per served reply of the call, in request order, holding the count the
reply reported, or ``null`` where it reported none or a malformed one (never a
zero it did not report). It is record only. Reading it never raises, and the
result the adapter returns, and so everything booked, bounded, retried or
decided on it, is the same as for the same replies without the detail. A
call with no served reply writes the same record bytes as before, and a call
with one differs from the record written before only by this key.

The adapter sends every request without a stream, so a request without
tools, a tool-loop round and a final-answer request are its only paths.

The client is scripted and the clock is virtual: nothing sleeps and nothing
goes out.
"""

from __future__ import annotations

import copy
import datetime as real_datetime
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from openai.types.completion_usage import CompletionTokensDetails, CompletionUsage

from assay import BackendPolicy, Invocation
from assay.canonical import serialize
from crucible.backends import _sdk_debug, openai_compat
from crucible.backends.openai_compat import OpenAIBackend
from crucible.workflows._diagnostic_cost import call_accounting_covered

_KEY = "reply_reasoning_tokens"
_WALL = 3600.0
_REQUEST = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
_MISSING = object()


@pytest.fixture(autouse=True)
def _priced_model(monkeypatch, tmp_path):
    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 2.0\n  output_per_mtok: 10.0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


class _FixedDateTime(real_datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return cls(2026, 1, 2, 3, 4, 5, tzinfo=tz)


# ----------------------------------------------------------------------
# Usage forms
# ----------------------------------------------------------------------


def _attr_usage(details=_MISSING):
    fields = {"prompt_tokens": 10, "completion_tokens": 20}
    if details is not _MISSING:
        fields["completion_tokens_details"] = details
    return SimpleNamespace(**fields)


def _map_usage(details=_MISSING):
    usage = {"prompt_tokens": 10, "completion_tokens": 20}
    if details is not _MISSING:
        usage["completion_tokens_details"] = details
    return usage


def _sdk_usage(details=None):
    return CompletionUsage(
        prompt_tokens=10,
        completion_tokens=20,
        total_tokens=30,
        completion_tokens_details=details,
    )


class _RaisingDetail:
    @property
    def reasoning_tokens(self):
        raise RuntimeError("detail cannot be read")


class _RaisingMapping(Mapping):
    def __getitem__(self, key):
        raise RuntimeError("detail cannot be read")

    def __iter__(self) -> Iterator[str]:
        raise RuntimeError("detail cannot be read")

    def __len__(self) -> int:
        return 1

    def get(self, key, default=None):
        raise RuntimeError("detail cannot be read")


# (id, usage factory with the detail, usage factory without it, recorded)
_PRESENT = [
    ("attribute", lambda: _attr_usage(SimpleNamespace(reasoning_tokens=7)),
     _attr_usage, 7),
    ("mapping", lambda: _map_usage({"reasoning_tokens": 7}), _map_usage, 7),
    ("attribute_usage_mapping_detail",
     lambda: _attr_usage({"reasoning_tokens": 7}), _attr_usage, 7),
    ("mapping_usage_attribute_detail",
     lambda: _map_usage(SimpleNamespace(reasoning_tokens=7)), _map_usage, 7),
    ("sdk_types",
     lambda: _sdk_usage(CompletionTokensDetails(reasoning_tokens=7)),
     _sdk_usage, 7),
    ("reported_zero", lambda: _attr_usage(SimpleNamespace(reasoning_tokens=0)),
     _attr_usage, 0),
]

_ABSENT = [
    ("attribute_no_detail", _attr_usage, _attr_usage),
    ("mapping_no_detail", _map_usage, _map_usage),
    ("attribute_detail_none", lambda: _attr_usage(None), _attr_usage),
    ("mapping_detail_none", lambda: _map_usage(None), _map_usage),
    ("sdk_detail_none", _sdk_usage, _sdk_usage),
    ("sdk_count_none",
     lambda: _sdk_usage(CompletionTokensDetails(reasoning_tokens=None)),
     _sdk_usage),
    ("attribute_detail_without_count",
     lambda: _attr_usage(SimpleNamespace(audio_tokens=3)), _attr_usage),
    ("mapping_detail_without_count", lambda: _map_usage({}), _map_usage),
]

_MALFORMED = [
    ("detail_string", lambda: _attr_usage("7"), _attr_usage),
    ("detail_number", lambda: _attr_usage(7), _attr_usage),
    ("detail_list", lambda: _map_usage([7]), _map_usage),
    ("detail_boolean", lambda: _map_usage(True), _map_usage),
    ("count_negative",
     lambda: _attr_usage(SimpleNamespace(reasoning_tokens=-1)), _attr_usage),
    ("count_true", lambda: _map_usage({"reasoning_tokens": True}), _map_usage),
    ("count_false",
     lambda: _attr_usage(SimpleNamespace(reasoning_tokens=False)), _attr_usage),
    ("count_string", lambda: _map_usage({"reasoning_tokens": "7"}), _map_usage),
    ("count_float",
     lambda: _attr_usage(SimpleNamespace(reasoning_tokens=7.0)), _attr_usage),
    ("count_list", lambda: _map_usage({"reasoning_tokens": [7]}), _map_usage),
    ("count_mapping",
     lambda: _attr_usage({"reasoning_tokens": {"n": 7}}), _attr_usage),
    ("detail_attribute_raises", lambda: _attr_usage(_RaisingDetail()),
     _attr_usage),
    ("detail_mapping_raises", lambda: _map_usage(_RaisingMapping()),
     _map_usage),
]


# ----------------------------------------------------------------------
# Replies, sites and the play
# ----------------------------------------------------------------------


def _response(text, usage, *, tool_calls=None):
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
        usage=usage,
    )


def _tool_round(usage):
    return _response(
        "",
        usage,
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


def _status_error(status: int):
    return openai.InternalServerError(
        "status reply",
        response=httpx.Response(status, request=_REQUEST),
        body=None,
    )


def _connect_error():
    error = openai.APIConnectionError(message="lost", request=_REQUEST)
    error.__cause__ = httpx.ConnectError("lost")
    return error


# Where the replies are served: (play keywords, replies given a usage
# factory, number of served replies).
_SITES = {
    "single_shot": (dict(), lambda u: [_response("answer", u())], 1),
    "tool_loop": (
        dict(tools=True, max_turns=5),
        lambda u: [_tool_round(u()), _response("DONE", u())],
        2,
    ),
    "finalization": (
        dict(tools=True, max_turns=1),
        lambda u: [_tool_round(u()), _response("forced answer", u())],
        2,
    ),
}


def _play(
    monkeypatch,
    log_dir: Path,
    script,
    *,
    tools: bool = False,
    max_turns: int = 1,
    retry_budget: int = 3,
    as_main: bool = False,
    reader=None,
):
    """Play ``script`` (replies or exceptions) and return what it gave.

    ``as_main`` calls the debug sink exactly as the adapter called it before
    the record kept the key, so the two plays are compared within one
    commit. ``reader`` replaces the inner reader of the detail.
    """

    clock = {"now": 1000.0}
    backend = OpenAIBackend(model="x", capability="read_only", log_dir=log_dir)
    if tools:
        backend.attach_toolset(_ToolSet())
    steps = iter(script)
    sent = []

    def _create(**kwargs):
        sent.append(copy.deepcopy(kwargs))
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
        if reader is not None:
            patch.setattr(openai_compat, "_reasoning_tokens_field", reader)
        if as_main:
            original = _sdk_debug.SdkDebugSink.dump

            def _dump_as_main(self, **kwargs):
                kwargs.pop(_KEY, None)
                return original(self, **kwargs)

            patch.setattr(_sdk_debug.SdkDebugSink, "dump", _dump_as_main)
        result = backend.invoke(invocation)
    assert next(steps, None) is None, "script not played to its end"
    return SimpleNamespace(result=result, sent=sent)


def _site_play(monkeypatch, log_dir, site, usage, *, before=(), **options):
    keywords, replies, _ = _SITES[site]
    script = replies(usage)
    # A raised step goes before the last reply: the request it retries.
    script[-1:-1] = list(before)
    return _play(monkeypatch, log_dir, script, **keywords, **options)


def _records(log_dir: Path) -> list[dict]:
    return [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(log_dir.glob("sdk_*_openai_compat.json"))
    ]


def _artifacts(log_dir: Path) -> list[dict]:
    return [
        json.loads((log_dir / record["full_redacted_result_path"]).read_text(
            encoding="utf-8",
        ))
        for record in _records(log_dir)
    ]


def _all_bytes(log_dir: Path) -> dict[str, bytes]:
    return {
        str(path.relative_to(log_dir)): path.read_bytes()
        for path in sorted(log_dir.rglob("*")) if path.is_file()
    }


def _recorded(log_dir: Path):
    """The key of the call's last record (a call's records repeat it)."""

    return _records(log_dir)[-1]["result"].get(_KEY, _MISSING)


def _events(result):
    return [(e.kind, e.name) for e in result.execution_trace.events]


def _assert_same_outcome(now, other):
    """Result, usage, cost, completeness, bounds and requests are the same."""

    assert now.sent == other.sent
    assert now.result == other.result
    assert serialize(now.result) == serialize(other.result)
    assert now.result.usage == other.result.usage
    assert now.result.usage.cost_usd == other.result.usage.cost_usd
    assert now.result.completeness == other.result.completeness
    assert now.result.pricing_evidence == other.result.pricing_evidence
    assert now.result.error == other.result.error
    assert now.result.stop_reason == other.result.stop_reason
    assert _events(now.result) == _events(other.result)
    assert call_accounting_covered(now.result, policy=None) is (
        call_accounting_covered(other.result, policy=None)
    )


def _without_the_key(log_dir: Path) -> tuple[list[dict], list[dict]]:
    records = _records(log_dir)
    for record in records:
        record["result"].pop(_KEY, None)
        # The kept full result differs by the key, so its reference does.
        for key in ("full_redacted_result_ref", "full_redacted_result_path"):
            record.pop(key)
    artifacts = _artifacts(log_dir)
    for artifact in artifacts:
        artifact["result"].pop(_KEY, None)
    return records, artifacts


def _ids(cases):
    return [case[0] for case in cases]


# ----------------------------------------------------------------------
# What is recorded
# ----------------------------------------------------------------------


@pytest.mark.parametrize("case", _PRESENT, ids=_ids(_PRESENT))
@pytest.mark.parametrize("site", sorted(_SITES))
def test_a_reported_count_is_recorded_at_each_site(
    monkeypatch, tmp_path, site, case,
):
    _, with_detail, _, count = case
    _site_play(monkeypatch, tmp_path, site, with_detail)

    assert _recorded(tmp_path) == [count] * _SITES[site][2]


@pytest.mark.parametrize("case", _ABSENT, ids=_ids(_ABSENT))
@pytest.mark.parametrize("site", sorted(_SITES))
def test_an_absent_detail_is_recorded_as_absent_at_each_site(
    monkeypatch, tmp_path, site, case,
):
    _, without_count, _ = case
    _site_play(monkeypatch, tmp_path, site, without_count)

    assert _recorded(tmp_path) == [None] * _SITES[site][2]


@pytest.mark.parametrize("case", _MALFORMED, ids=_ids(_MALFORMED))
@pytest.mark.parametrize("site", sorted(_SITES))
def test_a_malformed_detail_is_recorded_as_absent_and_changes_nothing(
    monkeypatch, tmp_path, site, case,
):
    _, malformed, plain = case
    now = _site_play(monkeypatch, tmp_path / "now", site, malformed)
    other = _site_play(monkeypatch, tmp_path / "plain", site, plain)

    _assert_same_outcome(now, other)
    assert _recorded(tmp_path / "now") == [None] * _SITES[site][2]
    assert _all_bytes(tmp_path / "now") == _all_bytes(tmp_path / "plain")


def test_the_entries_follow_the_served_replies_in_order(monkeypatch, tmp_path):
    script = [
        _tool_round(_attr_usage(SimpleNamespace(reasoning_tokens=3))),
        _tool_round(_map_usage()),
        _tool_round(_attr_usage(SimpleNamespace(reasoning_tokens=-4))),
        _response("DONE", _map_usage({"reasoning_tokens": 5})),
    ]
    _play(monkeypatch, tmp_path, script, tools=True, max_turns=6)

    assert _recorded(tmp_path) == [3, None, None, 5]
    assert _records(tmp_path)[-1]["result"]["finish_reasons"] == ["stop"] * 4


# ----------------------------------------------------------------------
# The key is the only difference
# ----------------------------------------------------------------------


@pytest.mark.parametrize("case", _PRESENT, ids=_ids(_PRESENT))
@pytest.mark.parametrize("site", sorted(_SITES))
def test_the_key_is_the_only_difference_against_the_call_without_the_detail(
    monkeypatch, tmp_path, site, case,
):
    _, with_detail, plain, count = case
    now = _site_play(monkeypatch, tmp_path / "now", site, with_detail)
    other = _site_play(monkeypatch, tmp_path / "plain", site, plain)

    _assert_same_outcome(now, other)
    served = _SITES[site][2]
    assert _recorded(tmp_path / "now") == [count] * served
    assert _recorded(tmp_path / "plain") == [None] * served
    assert _without_the_key(tmp_path / "now") == (
        _without_the_key(tmp_path / "plain")
    )


@pytest.mark.parametrize("site", sorted(_SITES))
def test_the_record_differs_from_the_record_before_only_by_the_key(
    monkeypatch, tmp_path, site,
):
    with_detail = _PRESENT[0][1]
    now = _site_play(monkeypatch, tmp_path / "now", site, with_detail)
    main = _site_play(
        monkeypatch, tmp_path / "main", site, with_detail, as_main=True,
    )

    _assert_same_outcome(now, main)
    assert all(_KEY not in record["result"] for record in _records(tmp_path / "main"))
    assert all(_KEY in record["result"] for record in _records(tmp_path / "now"))
    assert _without_the_key(tmp_path / "now") == _without_the_key(tmp_path / "main")


def test_a_call_with_no_served_reply_writes_the_same_bytes(monkeypatch, tmp_path):
    script = [_status_error(503), _status_error(503)]
    now = _play(monkeypatch, tmp_path / "now", list(script), retry_budget=2)
    main = _play(
        monkeypatch, tmp_path / "main", list(script), retry_budget=2,
        as_main=True,
    )

    _assert_same_outcome(now, main)
    assert now.result.error is not None
    assert _all_bytes(tmp_path / "now") == _all_bytes(tmp_path / "main")
    assert all(_KEY not in record["result"] for record in _records(tmp_path / "now"))


# ----------------------------------------------------------------------
# Nothing booked, bounded or decided changes
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "raised", [lambda: _status_error(503), _connect_error], ids=["503", "transport"],
)
@pytest.mark.parametrize("site", sorted(_SITES))
def test_a_retried_request_is_booked_and_bounded_the_same(
    monkeypatch, tmp_path, site, raised,
):
    with_detail = _PRESENT[0][1]
    plain = _PRESENT[0][2]
    now = _site_play(
        monkeypatch, tmp_path / "now", site, with_detail, before=[raised()],
    )
    other = _site_play(
        monkeypatch, tmp_path / "plain", site, plain, before=[raised()],
    )

    _assert_same_outcome(now, other)
    assert any(kind == "retry" for kind, _ in _events(now.result))
    assert _recorded(tmp_path / "now") == [7] * _SITES[site][2]
    assert _without_the_key(tmp_path / "now") == (
        _without_the_key(tmp_path / "plain")
    )


@pytest.mark.parametrize("site", sorted(_SITES))
def test_a_fault_while_reading_records_absent_and_changes_nothing(
    monkeypatch, tmp_path, site,
):
    def _raise(response):
        raise RuntimeError("reading failed")

    with_detail = _PRESENT[0][1]
    now = _site_play(
        monkeypatch, tmp_path / "now", site, with_detail, reader=_raise,
    )
    main = _site_play(
        monkeypatch, tmp_path / "main", site, with_detail, as_main=True,
    )

    _assert_same_outcome(now, main)
    assert _recorded(tmp_path / "now") == [None] * _SITES[site][2]
    assert _without_the_key(tmp_path / "now") == _without_the_key(tmp_path / "main")


def test_a_reply_without_usage_is_recorded_as_absent(monkeypatch, tmp_path):
    now = _play(monkeypatch, tmp_path, [_response("answer", None)])

    assert now.result.completeness.token_usage_complete is False
    assert _recorded(tmp_path) == [None]


@pytest.mark.parametrize("site", sorted(_SITES))
def test_no_request_of_the_adapter_asks_for_a_stream(monkeypatch, tmp_path, site):
    play = _site_play(monkeypatch, tmp_path, site, _PRESENT[0][1])

    assert play.sent
    for request in play.sent:
        assert "stream" not in request
        assert "stream_options" not in request


# ----------------------------------------------------------------------
# Nothing reads it
# ----------------------------------------------------------------------


def test_no_reader_of_the_key_outside_the_record_and_the_dump():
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
            if _KEY in text:
                found.add(path)
    assert found == writers


def test_the_returned_result_has_no_slot_for_the_key(monkeypatch, tmp_path):
    play = _site_play(monkeypatch, tmp_path, "single_shot", _PRESENT[0][1])

    assert _KEY not in json.dumps(
        json.loads(serialize(play.result)), sort_keys=True,
    )


def test_the_debug_record_module_describes_the_key():
    doc = _sdk_debug.__doc__ or ""
    assert f"result.{_KEY}" in doc
    assert "completion_tokens_details.reasoning_tokens" in doc


# ----------------------------------------------------------------------
# The tool-call echo beside the reasoning it carries
# ----------------------------------------------------------------------


_ECHO_KEYS = (
    "tool_call_arguments",
    "provider_error_type",
    "provider_error_code",
    "provider_error_field",
)


def _reasoning_tool_round(usage, *, reasoning_fields):
    reply = _response(
        "",
        usage,
        tool_calls=[SimpleNamespace(
            id="c1",
            type="function",
            function=SimpleNamespace(
                name="lookup", arguments='{ "made_up" : [1, 2.50] }',
            ),
        )],
    )
    for name, value in reasoning_fields.items():
        setattr(reply.choices[0].message, name, value)
    return reply


@pytest.mark.parametrize(
    "reasoning_fields",
    [
        {"reasoning_content": "opaque-reasoning-state"},
        {"provider_specific_fields": {"reasoning_content": "opaque-reasoning-state"}},
    ],
    ids=["attribute", "provider_fields"],
)
def test_echo_keeps_the_reasoning_field_and_the_reasoning_count(
    monkeypatch, tmp_path, reasoning_fields,
):
    usage = _sdk_usage(CompletionTokensDetails(reasoning_tokens=5))
    play = _play(
        monkeypatch,
        tmp_path,
        [
            _reasoning_tool_round(usage, reasoning_fields=reasoning_fields),
            _response("DONE", _sdk_usage(CompletionTokensDetails(reasoning_tokens=3))),
        ],
        tools=True,
        max_turns=5,
    )

    assert play.sent[1]["messages"][2] == {
        "role": "assistant",
        "content": "",
        "tool_calls": [{
            "id": "c1",
            "type": "function",
            # A tool without declared properties: the whole object, canonical.
            "function": {"name": "lookup", "arguments": '{"made_up":[1,2.5]}'},
        }],
        "reasoning_content": "opaque-reasoning-state",
    }
    result = _records(tmp_path)[-1]["result"]
    assert result[_KEY] == [5, 3]
    assert result["tool_call_arguments"] == [{
        "raw_length": len('{ "made_up" : [1, 2.50] }'),
        "strict_parse": True,
        "top_type": "object",
        "undeclared_keys": None,
        "non_identifier_keys": 0,
        "duplicate_keys": 0,
        "lone_surrogate": False,
        "echo": "whole",
        "echo_changed": True,
    }]
    assert "opaque-reasoning-state" not in json.dumps(result)
    assert play.result.stop_reason == "end_turn"


@pytest.mark.parametrize("key", _ECHO_KEYS)
def test_no_reader_of_the_echo_record_outside_the_record_and_the_dump(key):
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
            if key in text:
                found.add(path)
    assert found == writers


def test_the_debug_record_module_describes_the_echo_record():
    doc = _sdk_debug.__doc__ or ""
    assert "result.tool_call_arguments" in doc
    for field in (
        "provider_error_type", "provider_error_code", "provider_error_field",
    ):
        assert field in doc
