# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The time bound of one tool-less single-shot OpenAI-compatible request.

A request the adapter sends without tools, as one completion and not
streamed, is handed the smaller of the call's remaining wall and a bound
sized from its own output limit. When that bound runs out the call ends
exactly as it ends when the wall runs out: the same result, no second
request, and so the same booking by every caller. Any other timeout or
error, and every request of a tool loop, takes the path it took before.

"Before" is played within this commit by turning the bound off, so every
comparison is between two plays of the same scripted events. The client is
scripted and the clock is virtual: nothing sleeps and nothing goes out.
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
from crucible.backends import openai_compat
from crucible.backends.openai_compat import OpenAIBackend

_WALL = 2700.0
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


def _response(text="ok"):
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


# ----------------------------------------------------------------------
# Scripted transports: (clock, request kwargs, request number) -> reply
# ----------------------------------------------------------------------


def _silent(clock, kwargs, number):
    """Never answers: the client gives up when its timeout runs out."""

    del number
    clock["now"] += kwargs["timeout"]
    raise _timeout(httpx.ReadTimeout("t"))


def _answers_after(seconds):
    def _transport(clock, kwargs, number):
        del kwargs, number
        clock["now"] += seconds
        return _response()

    return _transport


def _first_raises_then_answers(raised, seconds):
    def _transport(clock, kwargs, number):
        del kwargs
        clock["now"] += seconds
        if number == 1:
            raise raised
        return _response()

    return _transport


def _play(
    monkeypatch,
    log_dir: Path,
    transport,
    *,
    wall: float | None = _WALL,
    max_tokens: int | None = None,
    toolset=None,
    retry_budget: int = 3,
    bound: bool = True,
    max_turns: int = 1,
    capability: str = "read_only",
):
    """Play one call; ``bound=False`` plays it with the bound turned off."""

    clock = {"now": 1000.0}
    sent: list[float | None] = []
    backend = OpenAIBackend(
        model="x", capability=capability, log_dir=log_dir,
        max_tokens=max_tokens,
    )
    if toolset is not None:
        backend.attach_toolset(toolset)

    def _create(**kwargs):
        sent.append(kwargs["timeout"])
        return transport(clock, kwargs, len(sent))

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
        if not bound:
            patch.setattr(
                openai_compat,
                "_single_shot_request_bound",
                lambda max_tokens: None,
                raising=False,
            )
        result = backend.invoke(invocation)
    return SimpleNamespace(
        result=result, sent=sent, elapsed=clock["now"] - 1000.0,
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


# ----------------------------------------------------------------------
# The bound
# ----------------------------------------------------------------------


def test_the_measured_figures_and_the_wall():
    assert openai_compat._SINGLE_SHOT_LONGEST_SERVED_SECONDS == 243.1
    assert openai_compat._SINGLE_SHOT_SLOWEST_LARGE_TOKENS_PER_SECOND == 86.3
    # The cumulative wall keeps its value.
    assert openai_compat._DEFAULT_TIMEOUT_SECONDS == 2700.0


@pytest.mark.parametrize(
    ("max_tokens", "seconds"),
    [
        (16_384, 540.0),   # twice the longest served request: 486.2 s
        (32_768, 540.0),   # 379.7 s at the slowest speed; 486.2 s wins
        (65_536, 780.0),   # 759.4 s at the slowest speed
        (50_000, 600.0),   # 579.4 s lands between minutes: rounded up
        (51_780, 600.0),   # exactly 600 s: a full minute is not rounded up
        (51_781, 660.0),   # just over a full minute
    ],
)
def test_the_bound_of_an_output_limit(max_tokens, seconds):
    assert openai_compat._single_shot_request_bound(max_tokens) == seconds


@pytest.mark.parametrize(
    ("wall", "handed"),
    [(300.0, 300.0), (539.0, 539.0), (541.0, 540.0), (_WALL, 540.0)],
)
def test_the_request_is_handed_the_smaller_of_the_wall_and_the_bound(
    monkeypatch, tmp_path, wall, handed,
):
    play = _play(monkeypatch, tmp_path, _answers_after(1.0), wall=wall)

    assert play.sent == [handed]
    assert play.result.stop_reason == "end_turn"


# ----------------------------------------------------------------------
# A silent single-shot request ends at the bound, as at the wall
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("max_tokens", "bound"),
    [(None, 540.0), (32_768, 540.0), (65_536, 780.0)],
    ids=["adapter_default", "32768", "65536"],
)
def test_a_silent_request_ends_at_the_bound_exactly_as_at_the_wall(
    monkeypatch, tmp_path, max_tokens, bound,
):
    now = _play(monkeypatch, tmp_path / "now", _silent, max_tokens=max_tokens)
    wall = _play(
        monkeypatch, tmp_path / "wall", _silent, max_tokens=max_tokens,
        bound=False,
    )

    # One request, handed the bound, given up at the bound.
    assert now.sent == [bound]
    assert now.elapsed == bound
    # Without the bound the same request waits for the whole wall.
    assert wall.sent == [_WALL]
    assert wall.elapsed == _WALL
    # The call ends exactly as the wall ends it.
    assert now.result == wall.result
    assert serialize(now.result) == serialize(wall.result)
    assert now.result.stop_reason == "timeout"
    assert now.result.error.kind == "transport"
    assert now.result.error.retriable is False
    assert now.result.error.http_status is None
    assert now.result.completeness.token_usage_complete is False
    assert now.result.completeness.cost_complete is False
    # One record, one attempt: no retry and no second request.
    (record,) = _records(tmp_path / "now")
    assert record["attempt"] == 0


def test_the_record_names_the_bound_as_the_limit_that_ended_the_call(
    monkeypatch, tmp_path,
):
    _play(monkeypatch, tmp_path / "now", _silent)
    _play(monkeypatch, tmp_path / "wall", _silent, bound=False)

    (now,) = _records(tmp_path / "now")
    (wall,) = _records(tmp_path / "wall")
    assert now["result"]["stop_exception"] == {
        "exception_class": "APITimeoutError",
        "cause_class": "ReadTimeout",
        "phase": "read",
        "response_received": None,
        "limit": "request_bound",
    }
    assert wall["result"]["stop_exception"]["limit"] == "call_wall"
    # Otherwise the two records differ only by how long the wait was.
    assert now["duration_s"] == 540.0
    assert wall["duration_s"] == _WALL
    for record in (now, wall):
        record["result"].pop("stop_exception")
        for key in (
            "duration_s", "full_redacted_result_ref",
            "full_redacted_result_path",
        ):
            record.pop(key)
    assert now == wall


def test_the_attack_round_books_a_bound_expiry_as_a_wall_expiry(
    monkeypatch, tmp_path,
):
    """The same events through the attack phase: same debt, same skip."""

    from tests.test_workflows_breach import (
        ScriptedBackend,
        _breaker_with_attacks,
        _implementation_response,
        _patch_backend,
        _setup_corpus,
    )

    results = {
        "bound": _play(monkeypatch, tmp_path / "logs-bound", _silent).result,
        "wall": _play(
            monkeypatch, tmp_path / "logs-wall", _silent, bound=False,
        ).result,
    }

    class _SilentBreaker(ScriptedBackend):
        def __init__(self, first):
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
        scripted = _SilentBreaker(first)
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

    rc, calls, summary = outcomes["bound"]
    assert rc == 3
    assert calls == 1
    assert summary["status"] == "incomplete_accounting"
    assert summary["rounds"][0]["skip_reason"] == "breaker_accounting_debt"
    assert summary["costs"]["accounting_debt"] is True
    assert outcomes["wall"][:2] == (rc, calls)
    wall = outcomes["wall"][2]
    for key in ("status", "rounds", "costs"):
        assert json.dumps(summary[key], sort_keys=True) == json.dumps(
            wall[key], sort_keys=True,
        )


# ----------------------------------------------------------------------
# Everything else takes the path it took before
# ----------------------------------------------------------------------


def test_a_tool_loop_request_still_waits_for_the_wall(monkeypatch, tmp_path):
    from tests.test_backends_openai_compat import _StubToolSet

    now = _play(monkeypatch, tmp_path / "now", _silent, toolset=_StubToolSet())
    before = _play(
        monkeypatch, tmp_path / "before", _silent, toolset=_StubToolSet(),
        bound=False,
    )

    assert now.sent == [_WALL]
    assert now.elapsed == _WALL
    assert now.result.stop_reason == "timeout"
    assert serialize(now.result) == serialize(before.result)
    assert _all_bytes(tmp_path / "now") == _all_bytes(tmp_path / "before")


def test_a_request_served_just_under_the_bound_writes_the_same_bytes(
    monkeypatch, tmp_path,
):
    now = _play(monkeypatch, tmp_path / "now", _answers_after(539.9))
    before = _play(
        monkeypatch, tmp_path / "before", _answers_after(539.9), bound=False,
    )

    assert now.sent == [540.0]
    assert before.sent == [_WALL]
    assert now.result.stop_reason == "end_turn"
    assert serialize(now.result) == serialize(before.result)
    assert _all_bytes(tmp_path / "now") == _all_bytes(tmp_path / "before")


@pytest.mark.parametrize(
    "raised",
    [
        _timeout(httpx.ConnectTimeout("t")),
        _timeout(httpx.PoolTimeout("t")),
    ],
    ids=["connect", "pool"],
)
def test_a_timeout_of_another_origin_takes_the_retry_path(
    monkeypatch, tmp_path, raised,
):
    transport = _first_raises_then_answers(raised, 1.0)
    now = _play(monkeypatch, tmp_path / "now", transport)
    before = _play(monkeypatch, tmp_path / "before", transport, bound=False)

    # Retried as before and served by the second request.
    assert len(now.sent) == 2
    assert now.result.stop_reason == "end_turn"
    assert serialize(now.result) == serialize(before.result)
    assert _all_bytes(tmp_path / "now") == _all_bytes(tmp_path / "before")
    assert all(
        "stop_exception" not in record["result"]
        for record in _records(tmp_path / "now")
    )


def test_another_error_after_the_bound_has_passed_takes_the_retry_path(
    monkeypatch, tmp_path,
):
    raised = _chained(
        openai.APIConnectionError(request=_REQUEST), httpx.ReadError("t"),
    )
    transport = _first_raises_then_answers(raised, 600.0)
    now = _play(monkeypatch, tmp_path / "now", transport)
    before = _play(monkeypatch, tmp_path / "before", transport, bound=False)

    assert len(now.sent) == 2
    assert now.result.stop_reason == "end_turn"
    assert serialize(now.result) == serialize(before.result)
    assert _all_bytes(tmp_path / "now") == _all_bytes(tmp_path / "before")


def test_a_call_without_a_wall_is_not_bounded(monkeypatch, tmp_path):
    play = _play(monkeypatch, tmp_path, _answers_after(1.0), wall=None)

    assert play.sent == [None]


# ----------------------------------------------------------------------
# Requests that follow another request of the same role
# ----------------------------------------------------------------------


def _scripted(*served, then=_silent):
    """Serve each ``(seconds, reply)`` in turn, then play ``then``."""

    def _transport(clock, kwargs, number):
        if number <= len(served):
            seconds, reply = served[number - 1]
            clock["now"] += seconds
            return reply
        return then(clock, kwargs, number)

    return _transport


def test_a_continuation_after_a_cut_reply_still_waits_for_the_wall(
    monkeypatch, tmp_path,
):
    """The continuation of a cut reply is a tool-loop request: not bounded."""

    from tests.test_backends_openai_compat import (
        _CutToolSet,
        _cut_reply,
        _lookup_reply,
        _patch_reply,
    )

    def play(label, *, bound):
        transport = _scripted(
            (100.0, _lookup_reply("r1")),
            (100.0, _patch_reply("w1")),
            (100.0, _cut_reply()),
        )
        with openai_compat.output_limit_continuation():
            return _play(
                monkeypatch, tmp_path / label, transport,
                toolset=_CutToolSet(), max_turns=6,
                capability="workspace_write", bound=bound,
            )

    now = play("now", bound=True)
    before = play("before", bound=False)

    # Every request, the continuation after the cut included, is handed
    # what is left of the wall; the last one waits for the whole wall.
    assert now.sent == [_WALL, _WALL - 100.0, _WALL - 200.0, _WALL - 300.0]
    assert now.elapsed == _WALL
    assert now.result.stop_reason == "timeout"
    assert serialize(now.result) == serialize(before.result)
    assert _all_bytes(tmp_path / "now") == _all_bytes(tmp_path / "before")


def _review_play(monkeypatch, root: Path, transport, *, bound=True, **kwargs):
    """One review on the adapter; each of its calls is a single-shot call."""

    from assay.corpus.store import Corpus

    from crucible.rubrics import load
    from crucible.workflows import _review as review_module
    from tests.test_review_response_retry import _ARTIFACT

    clock = {"now": 1000.0}
    sent: list[float | None] = []
    assay_calls: list[dict] = []
    backend = OpenAIBackend(
        model="x", capability="text", log_dir=root / "logs",
    )

    def _create(**request):
        sent.append(request["timeout"])
        return transport(clock, request, len(sent))

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    assay_review = review_module._assay_review

    def _recording_assay_review(*args, **call_kwargs):
        assay_calls.append(dict(call_kwargs))
        return assay_review(*args, **call_kwargs)

    corpus = Corpus(root / "corpus")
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
        patch.setattr(review_module, "_assay_review", _recording_assay_review)
        if not bound:
            patch.setattr(
                openai_compat,
                "_single_shot_request_bound",
                lambda max_tokens: None,
                raising=False,
            )
        verdict = review_module.review(
            _ARTIFACT, load("spec_clarity"), backend=backend, corpus=corpus,
            **kwargs,
        )
    return SimpleNamespace(
        verdict=verdict, corpus=corpus, sent=sent, assay_calls=assay_calls,
    )


def _review_manifest(play) -> dict:
    ref = play.verdict.artifacts["review_retry_manifest"]
    return json.loads(play.corpus.get_artifact(ref))


def test_a_citation_retry_that_ends_at_the_bound_ends_as_at_the_wall(
    monkeypatch, tmp_path,
):
    """A review's citation retry is its own single-shot call with its bound."""

    from assay.canonical import hash_record

    from crucible.workflows._resilience import is_transport_failure_verdict
    from tests.test_review_response_retry import (
        _routed_bound_slot_response,
        _slot_catalog,
    )

    def play(label, *, bound):
        return _review_play(
            monkeypatch, tmp_path / label,
            _scripted((100.0, _response(_routed_bound_slot_response()))),
            bound=bound,
            response_retry_budget=1,
            bound_location_catalog=_slot_catalog(),
        )

    now = play("now", bound=True)
    before = play("before", bound=False)

    # The first reply is refused and the retry cites by location.
    assert "bound_location_catalog" not in now.assay_calls[0]
    assert now.assay_calls[1]["bound_location_catalog"] == _slot_catalog()
    # Each call has its own wall: the retry's request is handed the bound
    # (or, with the bound off, the whole wall), and no third request goes.
    assert now.sent == [540.0, 540.0]
    assert before.sent == [_WALL, _WALL]
    assert len(now.assay_calls) == len(before.assay_calls) == 2
    # The review ends exactly as when the retry's call ends at the wall.
    assert now.verdict.decision == "inconclusive"
    assert [finding.id for finding in now.verdict.findings] == [
        "backend_transport",
    ]
    assert is_transport_failure_verdict(now.verdict)
    assert hash_record(now.verdict) == hash_record(before.verdict)
    assert _review_manifest(now) == _review_manifest(before)


def test_a_reask_after_a_cut_reply_that_ends_at_the_bound_ends_as_at_the_wall(
    monkeypatch, tmp_path,
):
    """The one re-ask of a cut judging reply has its own wall and bound."""

    from assay.canonical import hash_record

    from crucible.workflows._resilience import is_transport_failure_verdict

    cut = _response("cut reply")
    cut.choices[0].finish_reason = "length"

    def play(label, *, bound):
        return _review_play(
            monkeypatch, tmp_path / label, _scripted((500.0, cut)),
            bound=bound, response_retry_budget=2,
        )

    now = play("now", bound=True)
    before = play("before", bound=False)

    manifest = _review_manifest(now)
    assert manifest["attempts"][0]["validation_error"].startswith(
        "backend output ended with finish_reason=length"
    )
    # The re-ask is a new call: with the bound off it is handed the whole
    # wall again, not what the cut call left of it; with the bound on, the
    # bound. Nothing is sent after it.
    assert now.sent == [540.0, 540.0]
    assert before.sent == [_WALL, _WALL]
    assert now.verdict.decision == "inconclusive"
    assert [finding.id for finding in now.verdict.findings] == [
        "backend_transport",
    ]
    assert is_transport_failure_verdict(now.verdict)
    assert hash_record(now.verdict) == hash_record(before.verdict)
    assert manifest == _review_manifest(before)
