# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A call bounded by its role's wall instead of the per-call wall.

Every adapter bounds one call by a wall of its own (its default, or the
wall its route sets): the per-call wall. A workflow whose role is given one
call for the whole task runs that call inside :func:`role_call_wall`; the
call is then bounded by the role's wall instead, when that is longer.

The per-call wall is not dropped: inside the block it becomes the bound of
each request of the call. A request that gets no answer within it still ends
the call, as the per-call wall would have; only a call whose requests keep
being answered runs on toward the role's wall. Near the end of the role's
wall a request gets the time that is left.

The attempts of one request share its bound (:class:`RequestBound`): a
retry gets only what is left of it, and waits before a retry count against
it, so a request that gets no reply ends the call there, retried or not.

An Invocation that carries its own policy keeps deciding its wall exactly
as without the block (an invocation-limit clamp is such a policy), and a
call outside the block is not changed in any way.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_ROLE_WALL: ContextVar[float | None] = ContextVar(
    "role_call_wall", default=None,
)


@contextmanager
def role_call_wall(seconds: float) -> Iterator[None]:
    """Bound the call made inside this block, on this thread, by ``seconds``.

    Only a workflow that gives one role a single call for the whole task
    enters the block; the adapters read it through :func:`call_wall`.
    """

    if (
        isinstance(seconds, bool)
        or not isinstance(seconds, (int, float))
        or not math.isfinite(float(seconds))
        or float(seconds) <= 0
    ):
        raise ValueError("role_call_wall needs a finite positive number")
    token = _ROLE_WALL.set(float(seconds))
    try:
        yield
    finally:
        _ROLE_WALL.reset(token)


def call_wall(
    per_call_wall: float | None,
    *,
    invocation_policy: object | None,
) -> tuple[float | None, float | None]:
    """Return ``(wall, request_bound)`` of one call.

    ``per_call_wall`` is the wall the adapter would use without the block;
    ``invocation_policy`` is the policy the Invocation itself carries.
    Outside the block, when the Invocation carries its own policy, when the
    call has no wall, or when the role's wall is not longer, the result is
    ``(per_call_wall, None)``: the call is bounded as before and its
    requests by what is left of its wall. Inside the block it is
    ``(role wall, per_call_wall)``.
    """

    role_wall = _ROLE_WALL.get()
    if (
        role_wall is None
        or invocation_policy is not None
        or per_call_wall is None
        or role_wall <= per_call_wall
    ):
        return per_call_wall, None
    return role_wall, float(per_call_wall)


class RequestBound:
    """The bound of one request of a call that runs to its role's wall.

    Every attempt of the request shares it. An adapter that sees each send
    counts it from the request's first send and clears it when a reply is
    served; a session adapter counts it from the last message or event the
    session sent. A retry and the wait before it get only what is left.
    """

    def __init__(self, seconds: float) -> None:
        self.seconds = float(seconds)
        self.deadline: float | None = None

    def start(self) -> None:
        """Begin counting, unless an earlier attempt already began it."""

        if self.deadline is None:
            self.restart()

    def restart(self) -> None:
        """Count the whole bound again from now."""

        self.deadline = time.monotonic() + self.seconds

    def clear(self) -> None:
        """Stop counting: the request was answered."""

        self.deadline = None

    def left(self) -> float | None:
        """Seconds left, or ``None`` when not counting."""

        if self.deadline is None:
            return None
        return self.deadline - time.monotonic()

    def spent(self) -> bool:
        """Whether the bound is counting and has run out."""

        left = self.left()
        return left is not None and left <= 0


__all__ = ["RequestBound", "call_wall", "role_call_wall"]
