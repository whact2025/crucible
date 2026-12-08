# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Fixed adapter call sequences without a bounded server-error reply.

``adapter_projections`` takes the adapter module, so the same sequences can
run against the code before and after recovered server-error attempts were
booked at their bound; ``tests/test_backends_openai_compat_server_error.py``
compares the result with the projection the code produced before that
change. Every sequence here (HTTP 429 waits included) must be unchanged,
except ``single_408_then_served``: a 408 reply was later bounded like a 504,
and that one entry of the base was edited by hand to book its bound.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

from assay import BackendPolicy, Invocation

GOLDEN_MODEL = "golden-priced-model"
GOLDEN_PRICING_YAML = (
    f"{GOLDEN_MODEL}:\n  input_per_mtok: 2.0\n  output_per_mtok: 10.0\n"
)


class StatusError(Exception):
    """An SDK status error; ``reply`` says whether it carries the reply."""

    def __init__(self, status: int, *, reply: bool = True, headers=None):
        super().__init__(f"Error code: {status}")
        self.status_code = status
        if reply:
            self.response = SimpleNamespace(
                status_code=status, headers=dict(headers or {}),
            )


def response(text, *, tool_calls=None, usage=(10, 20)):
    return SimpleNamespace(
        id="request-1",
        model=GOLDEN_MODEL,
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


def tool_round():
    return response(
        "",
        tool_calls=[SimpleNamespace(
            id="c1",
            type="function",
            function=SimpleNamespace(name="lookup", arguments="{}"),
        )],
    )


class ToolSet:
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


class _Clock:
    """A virtual clock that only the adapter's waits move."""

    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.now += delay

    def time(self) -> float:
        return 1_800_000_000.0 + self.now


def play(
    module: Any,
    script: list[Any],
    *,
    tools: bool = False,
    chat: bool = False,
    max_turns: int = 1,
    retry_budget: int = 3,
) -> tuple[Any, list[dict[str, Any]]]:
    """Play ``script``; return the result and each request as sent."""

    clock = _Clock()
    saved = module.time
    module.time = clock
    try:
        backend = module.OpenAIBackend(model=GOLDEN_MODEL, capability="read_only")
        if tools:
            backend.attach_toolset(ToolSet())
        steps = iter(script)
        sent: list[dict[str, Any]] = []

        def _create(**kwargs):
            sent.append(json.loads(json.dumps(
                {k: v for k, v in kwargs.items() if k != "timeout"},
                sort_keys=True,
            )))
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
                timeout_seconds=3600.0,
                on_cancellation="raise",
                on_max_turns="raise",
            ),
        )
        if chat:
            result = backend.chat_with_tools(
                invocation, ToolSet(), retry_budget=retry_budget,
            )
        else:
            result = backend.invoke(invocation)
        assert next(steps, None) is None, "script not played to its end"
        return result, sent
    finally:
        module.time = saved


def project(result: Any) -> dict[str, Any]:
    usage = result.usage
    evidence = result.pricing_evidence
    error = result.error
    trace = result.execution_trace
    return {
        "final_message": result.final_message,
        "stop_reason": result.stop_reason,
        "usage": [
            usage.input_tokens, usage.output_tokens,
            usage.cache_creation_tokens, usage.cache_read_tokens,
            usage.cost_usd, usage.cost_bounds is None,
        ],
        "completeness": [
            result.completeness.token_usage_complete,
            result.completeness.cost_complete,
            result.completeness.terminal_complete,
            result.completeness.trace_complete,
        ],
        "pricing_evidence": None if evidence is None else {
            "complete": evidence.complete,
            "segments": [
                [s.input_tokens, s.output_tokens, s.cache_creation_tokens,
                 s.cache_read_tokens, s.cost_usd]
                for s in evidence.segments
            ],
        },
        "error": None if error is None else [
            type(error).__name__,
            getattr(error, "kind", None),
            getattr(error, "http_status", None),
            getattr(error, "retriable", None),
            getattr(error, "message", None),
        ],
        "trace": [
            trace.backend, trace.requested_model, trace.served_model,
            trace.provider_request_id,
            [[e.sequence, e.kind, e.name] for e in trace.events],
        ],
        "transcript": [[m.role, m.content] for m in result.transcript],
    }


def adapter_projections(module: Any) -> dict[str, Any]:
    """Every sequence: no reply here but the 408 may be booked at a bound."""

    def run(script, **kwargs):
        result, sent = play(module, script, **kwargs)
        return {"result": project(result), "requests": sent}

    return {
        "single_served": run([response("answer")]),
        "single_429_then_served": run([StatusError(429), response("answer")]),
        "single_two_429_then_served": run(
            [StatusError(429), StatusError(429, headers={"retry-after": "2"}),
             response("answer")],
        ),
        "single_connection_then_served": run(
            [ConnectionError("refused"), response("answer")],
        ),
        "single_408_then_served": run([StatusError(408), response("answer")]),
        "single_409_then_served": run([StatusError(409), response("answer")]),
        "single_status_without_reply_then_served": run(
            [StatusError(503, reply=False), response("answer")],
        ),
        "single_connection_unrecovered": run(
            [ConnectionError("refused")] * 3,
        ),
        "single_empty_then_served": run([response(""), response("answer")]),
        "single_400": run([StatusError(400)]),
        "single_served_without_usage": run([response("answer", usage=None)]),
        "tool_loop_429_then_served": run(
            [tool_round(), StatusError(429), response("DONE")],
            tools=True, max_turns=5,
        ),
        "tool_loop_connection_then_served": run(
            [tool_round(), ConnectionError("refused"), response("DONE")],
            tools=True, max_turns=5,
        ),
        "tool_loop_unrecovered": run(
            [tool_round(), *[ConnectionError("refused")] * 3],
            tools=True, max_turns=5,
        ),
        "finalization_429_then_served": run(
            [tool_round(), StatusError(429), response("forced answer")],
            tools=True, max_turns=1,
        ),
        "finalization_connection_then_served": run(
            [tool_round(), ConnectionError("refused"), response("forced answer")],
            tools=True, max_turns=1,
        ),
        "chat_429_then_served": run(
            [tool_round(), StatusError(429), response("DONE")],
            chat=True, max_turns=5,
        ),
    }
