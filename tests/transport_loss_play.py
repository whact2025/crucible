# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A real adapter play of a request lost on a status-less connection fault.

``transport_loss_play`` runs ``OpenAIBackend.invoke`` for one request without
tools whose first attempt raises the SDK's own connection error (no HTTP
status) and whose retry is served. Everything the adapter books comes from its
own code; the client is scripted and the clock is virtual, so nothing sleeps
and nothing goes out. ``rerun_namespace`` lets a test module run the tests of
an existing admitting-site suite with that play in place of the suite's
synthetic recovered server error.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
import tempfile
from types import ModuleType, SimpleNamespace
from typing import Any

import httpx
import openai
import pytest

from assay import BackendPolicy, Invocation, UsageCostBounds

from crucible.backends import server_error_bound as seb
from crucible.backends.cost_bounds import SERVER_ERROR_BOUND_POLICY
from crucible.backends.openai_compat import OpenAIBackend

_REQUEST = httpx.Request("POST", "https://example.invalid/v1/chat/completions")


def sdk_connection_error() -> openai.APIConnectionError:
    """The SDK's send failure for a refused connection, as the SDK raises it."""

    error = openai.APIConnectionError(request=_REQUEST)
    error.__cause__ = httpx.ConnectError("refused")
    return error


def sdk_timeout_error() -> openai.APITimeoutError:
    """The SDK's send failure for a read that timed out."""

    error = openai.APITimeoutError(request=_REQUEST)
    error.__cause__ = httpx.ReadTimeout("slow")
    return error


def served_reply(
    model: str,
    *,
    usage: tuple[int, int] | None = (100, 20),
    text: str = "done",
) -> SimpleNamespace:
    return SimpleNamespace(
        id="request-1",
        model=model,
        choices=[SimpleNamespace(
            message=SimpleNamespace(
                content=text,
                tool_calls=None,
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


def transport_loss_play(
    *,
    model: str,
    rates: tuple[float, float] = (2.0, 10.0),
    input_bound: int | None = 5000,
    output_limit: int = 1000,
    served: tuple[int, int] | None = (100, 20),
    text: str = "done",
    fault: Callable[[], BaseException] = sdk_connection_error,
) -> Any:
    """Play a lost first attempt and a served retry through the real adapter.

    ``input_bound`` fixes the request's input bound so a caller can state the
    worst case it expects (``None`` keeps the bound the adapter computes from
    the request body); everything else is the adapter's own booking.
    """

    with tempfile.TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        pricing = Path(folder) / "pricing.yaml"
        pricing.write_text(
            f"{model}:\n  input_per_mtok: {rates[0]}\n  output_per_mtok: {rates[1]}\n",
            encoding="utf-8",
        )
        patch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))
        patch.delenv("INFER_BASE_URL", raising=False)
        patch.delenv("INFER_AUTH_TOKEN", raising=False)
        clock = {"now": 1000.0}
        patch.setattr(
            "crucible.backends.openai_compat.time.monotonic", lambda: clock["now"],
        )
        patch.setattr(
            "crucible.backends.openai_compat.time.sleep",
            lambda delay: clock.__setitem__("now", clock["now"] + delay),
        )
        if input_bound is not None:
            patch.setattr(
                seb, "request_input_bound_tokens", lambda _kwargs: input_bound,
            )
        backend = OpenAIBackend(
            model=model, capability="read_only", max_tokens=output_limit,
        )
        steps = iter([fault(), served_reply(model, usage=served, text=text)])

        def _create(**_kwargs):
            step = next(steps)
            if isinstance(step, BaseException):
                raise step
            return step

        backend._client = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
        )
        result = backend.invoke(Invocation(
            system="s",
            user="u",
            tools=None,
            max_turns=1,
            budget_usd=None,
            policy=BackendPolicy(
                retry_budget=3,
                timeout_seconds=3600.0,
                on_cancellation="raise",
                on_max_turns="raise",
            ),
        ))
        assert next(steps, None) is None, "script not played to its end"
    return result


def scaled_lost_segments(result: Any, scale: float) -> Any:
    """The same result with each lost attempt's upper bound scaled."""

    bounds = result.usage.cost_bounds
    if bounds is None or scale == 1.0:
        return result
    segments = tuple(
        replace(s, upper_bound_usd=s.upper_bound_usd * scale)
        if s.policy == SERVER_ERROR_BOUND_POLICY else s
        for s in bounds.segments
    )
    return replace(
        result,
        usage=replace(result.usage, cost_bounds=UsageCostBounds(segments, True)),
    )


def transport_srv_result(original: Callable[..., Any], model: str) -> Callable[..., Any]:
    """A drop-in for a suite's ``srv_result`` that plays the adapter instead.

    One lost attempt and one served reply come from ``transport_loss_play``
    with the suite's stated input bound and output limit; any other shape
    (no lost attempt, several, or several served replies) is the suite's own.
    """

    def _srv_result(
        *,
        lost: tuple[tuple[int, int, int], ...] = ((503, 5000, 1000),),
        served: tuple[tuple[int, int], ...] = ((100, 20),),
        backend: str = "openai_compat",
        upper_scale: float = 1.0,
    ) -> Any:
        if len(lost) != 1 or len(served) != 1:
            return original(
                lost=lost, served=served, backend=backend, upper_scale=upper_scale,
            )
        ((_status, input_bound, output_limit),) = lost
        result = transport_loss_play(
            model=model,
            input_bound=input_bound,
            output_limit=output_limit,
            served=served[0],
        )
        result = scaled_lost_segments(result, upper_scale)
        if backend != "openai_compat":
            result = replace(
                result,
                execution_trace=replace(result.execution_trace, backend=backend),
            )
        return result

    return _srv_result


def _is_fixture(value: Any) -> bool:
    return (
        getattr(value, "_pytestfixturefunction", None) is not None
        or type(value).__name__ == "FixtureFunctionDefinition"
    )


def rerun_namespace(
    suite: ModuleType,
    *,
    names: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """The tests (all, or ``names``) and the fixtures of ``suite``.

    A module that adds these to its own namespace collects the suite's tests
    again, so they can run with an autouse fixture of that module in place.
    """

    found: dict[str, Any] = {}
    for name, value in vars(suite).items():
        if _is_fixture(value):
            found[name] = value
        elif name.startswith("test_") and callable(value) and (
            names is None or name in names
        ):
            found[name] = value
    if names is not None:
        missing = set(names) - set(found)
        assert not missing, f"tests not found in the suite: {sorted(missing)}"
    return found
