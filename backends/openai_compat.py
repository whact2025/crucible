# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""OpenAIBackend — assay.Backend over an OpenAI-compatible HTTP endpoint.

Wraps any server that speaks the OpenAI ``/v1/chat/completions`` wire
protocol: local inference servers (vLLM, llama.cpp, Ollama, TGI,
lm-studio) AND hosted gateways like the **NVIDIA Inference Hub**
(`https://inference-api.nvidia.com`). The wire protocol is the same;
only ``base_url`` + ``api_key`` differ.

Hosted inference routes use this adapter's OpenAI tool-calling loop. They do
not pass through ``ClaudeBackend`` even when a gateway also exposes an
Anthropic-compatible endpoint, because Crucible requires structured OpenAI
``tool_calls`` and continuation messages on this route.

Capabilities:

- ``invoke()`` — single-shot completion, OR a multi-turn tool-use loop
  when a ToolSet has been attached via ``attach_toolset(...)``. The
  loop converts the crucible ToolSet to OpenAI function-calling tools,
  dispatches ``tool_calls``, feeds results back, and iterates until the
  model stops calling tools (bounded by ``max_turns`` + ``budget_usd``).
- ``attach_toolset()`` — stores the ToolSet so ``invoke()`` can expose
  it as OpenAI tools. (assay.plan / assay.implement attach out-of-band
  then call ``invoke()``; the tool loop lives inside ``invoke()``.)

URL + key plumbing follows env vars (constructor kwargs override):

- ``CRUCIBLE_LOCAL_URL`` / ``base_url=``    — endpoint base URL.
- ``CRUCIBLE_LOCAL_API_KEY`` / ``api_key=`` — bearer token. For the
  NVIDIA Inference Hub, point ``base_url`` at the hub and pass the
  hub key (operators commonly export it as ``NVIDIA_API_KEY`` and
  thread it into the routing YAML's ``api_key`` — but the key value
  itself is what this adapter holds, not the env-var name).

The ``model`` kwarg is required (the server exposes a model id you
must know to route correctly).
"""

from __future__ import annotations

import asyncio
import datetime
import email.utils
import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, replace as _replace
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from assay import (
    BackendExecutionEvent,
    BackendExecutionTrace,
    BackendPolicy,
    BudgetExhausted,
    ContentRejected,
    ExecutionCompleteness,
    ExternalCancellation,
    IncompleteEvidence,
    Invocation,
    InvocationResult,
    MaxTurnsExceeded,
    Message,
    TransportError,
    Usage,
    UsageCostBounds,
    UsageCostBoundSegment,
    UsagePricingEvidence,
    UsagePricingSegment,
)
from crucible.tools._dispatch_budget import (
    TerminalToolDispatchError,
    ToolDispatchBudgetExceeded,
    ToolMutationIndeterminate,
)

from ._classify import ClassifiedError, RETRIABLE_HTTP_STATUSES
from ._sdk_debug import SdkDebugSink
from .capabilities import toolset_write_names
from .call_wall import RequestBound, call_wall
from .call_wall_bound import (
    PendingCallWallBound,
    call_wall_bounds_replay_refusal,
    call_wall_bounds_shape_refusal,
    call_wall_event_name,
    pending_call_wall_bound,
)
from .cost_bounds import (
    CALL_WALL_BOUND_POLICY,
    EXACT_COST_BOUND_POLICY,
    SERVER_ERROR_BOUND_POLICY,
)
from .pricing import compute_cost
from .server_error_bound import (
    SERVER_ERROR_BOUND_EVENT_PREFIX,
    SERVER_ERROR_BOUND_STATUSES,
    PendingServerErrorBound,
    pending_bound,
    server_error_bounds_replay,
    server_error_bounds_shape_valid,
    server_error_event_name,
    transport_loss_event_name,
)

logger = logging.getLogger(__name__)

# Most local servers do not validate a key, but the OpenAI client requires a
# non-empty value. Explicit hosted routes must provide their real credential.
_DEFAULT_API_KEY = "not-needed"
_DEFAULT_MODEL = ""  # No safe default — caller must pass a model id.

_SOURCE_EDIT_TOOL_NAMES = frozenset({
    "apply_patch",
    "delete_source",
    "write_source",
})
_CONTROL_POLL_SECONDS = 0.05

# One wall for a whole call: every request of a tool loop, its retries and
# backoff, the tool dispatches between them and the forced finalization.
# Ten minutes is less than a multi-round planner or writer call may need,
# so the default is the 45 minutes of the Codex adapter. A route sets
# another wall with ``timeout_seconds``; a policy on the Invocation still
# decides the wall of that call. The wall is checked before and after each
# request, and what is left of it is handed to the SDK as the timeout of
# the request, which its HTTP client applies to the connect, to each read,
# to each write and to the wait for a connection separately. Only a
# tool-less single-shot request gets a shorter bound of its own (below);
# outside a role's wall (``backends/call_wall.py``) nothing shorter bounds a
# request of a tool loop, and a reply that keeps arriving is not cut at the
# wall. Inside it the call runs to the role's wall and this wall bounds each
# request instead.
_DEFAULT_TIMEOUT_SECONDS = 2700.0

# The time bound of one tool-less single-shot request (one completion sent
# without tools and not streamed: the judging and review roles). It was
# sized by a count made on 2026-12-06 of every kept served single-shot
# request of benchmark runs on this adapter: 1,275 served requests, none of
# which took longer than 300 seconds. The longest took 243.1 seconds, and
# the slowest reply of at least 4,096 output tokens ran at 86.3 output
# tokens per second. See ``_single_shot_request_bound``.
_SINGLE_SHOT_LONGEST_SERVED_SECONDS = 243.1
_SINGLE_SHOT_SLOWEST_LARGE_TOKENS_PER_SECOND = 86.3

_DEFAULT_POLICY = BackendPolicy(
    retry_budget=3,
    timeout_seconds=_DEFAULT_TIMEOUT_SECONDS,
    on_cancellation="convert_to_backend_error",
    on_max_turns="raise",
)

# A route may name JSON Schema keywords to leave out of the response schema
# it SENDS (``extra.provider_schema_omit_keywords``), for a provider whose
# constrained decoder refuses a request that carries one of them. Only
# validation keywords qualify, and they are removed only where removal widens
# what the provider's decoder admits (see _schema_without_keywords). The
# caller keeps its full schema and its own reply checks run unchanged,
# so an omitted keyword is enforced only where those checks enforce it. A
# structural keyword (type, properties, required, items, enum, const, the
# combinators, $ref, $defs, additionalProperties, ...) can never be named.
PROVIDER_SCHEMA_OMITTABLE_KEYWORDS = frozenset(
    {
        "exclusiveMaximum",
        "exclusiveMinimum",
        "format",
        "maxItems",
        "maxLength",
        "maxProperties",
        "maximum",
        "minItems",
        "minLength",
        "minProperties",
        "minimum",
        "multipleOf",
        "pattern",
        "uniqueItems",
    }
)
# The trace event that says a request's response schema left keywords out.
PROVIDER_SCHEMA_OMISSION_EVENT_PREFIX = "provider_response_schema_omitted_keywords:"
# Positions whose value is a subschema, a list of subschemas, or a map from a
# name (data, never a keyword) to a subschema. Every other value, such as the
# literals under enum, const, default or examples, is copied as data.
_SCHEMA_DIRECT_SUBSCHEMA_KEYS = (
    "additionalItems",
    "additionalProperties",
    "contains",
    "contentSchema",
    "else",
    "if",
    "items",
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
)
_SCHEMA_SUBSCHEMA_ARRAY_KEYS = ("allOf", "anyOf", "oneOf", "prefixItems")
_SCHEMA_NAMED_SUBSCHEMA_MAP_KEYS = (
    "$defs",
    "definitions",
    "dependentSchemas",
    "patternProperties",
    "properties",
)


def validate_provider_schema_omissions(
    value: object,
    *,
    field: str,
) -> tuple[str, ...]:
    """Return the validated keyword names a route leaves out, in given order."""

    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError(
            f"{field} must be a non-empty list of JSON Schema keyword names"
        )
    names: list[str] = []
    for item in value:
        if type(item) is not str or item not in PROVIDER_SCHEMA_OMITTABLE_KEYWORDS:
            raise ValueError(
                f"{field} names {item!r}; a route may leave out only the "
                "validation keywords "
                f"{sorted(PROVIDER_SCHEMA_OMITTABLE_KEYWORDS)}"
            )
        if item in names:
            raise ValueError(f"{field} names {item!r} twice")
        names.append(item)
    return tuple(names)


def _choice_types_are_disjoint(branches: list) -> bool:
    """Removing validation keywords cannot make disjoint JSON types overlap."""
    seen: set[str] = set()
    for branch in branches:
        if branch is False:
            continue
        if not isinstance(branch, dict) or "$ref" in branch:
            return False
        declared = branch.get("type")
        if isinstance(declared, str):
            declared = [declared]
        if not isinstance(declared, list) or not all(isinstance(t, str) for t in declared):
            return False
        kinds = set(declared)
        if "number" in kinds:
            kinds.add("integer")
        if kinds & seen:
            return False
        seen.update(kinds)
    return True


def _schema_children(node: dict) -> Iterator[tuple[tuple[str, ...], Any, bool]]:
    """Yield each subschema's pointer tokens, value and need for exact matching."""
    for key in _SCHEMA_DIRECT_SUBSCHEMA_KEYS:
        child = node.get(key)
        exact = key in {"not", "if"} or (key == "contains" and "maxContains" in node)
        if isinstance(child, (dict, bool)):
            yield (key,), child, exact
        elif key == "items" and isinstance(child, list):
            for i, item in enumerate(child):
                yield (key, str(i)), item, False
    for key in _SCHEMA_SUBSCHEMA_ARRAY_KEYS:
        children = node.get(key)
        if isinstance(children, list):
            exact = key == "oneOf" and len(children) > 1 and not _choice_types_are_disjoint(children)
            for i, item in enumerate(children):
                yield (key, str(i)), item, exact
    for key in (*_SCHEMA_NAMED_SUBSCHEMA_MAP_KEYS, "dependencies"):
        children = node.get(key)
        if isinstance(children, dict):
            for name, item in children.items():
                if isinstance(item, (dict, bool)):
                    yield (key, name), item, False


def _schema_without_keywords(
    schema: Any,
    keywords: frozenset[str],
) -> tuple[Any, tuple[str, ...]]:
    """Remove only constraints whose relaxation preserves every valid response.

    In a negation, a conditional test, an exclusive choice or an upper-bounded
    contains match, a newly matching value can invalidate its parent. Keep the
    whole predicate and any schema it references. Follow document-local JSON
    Pointers; send the original for reference scopes we cannot resolve here.
    """
    copied = deepcopy(schema)
    nodes: dict[tuple[str, ...], Any] = {}
    edges: dict[tuple[str, ...], list[tuple[str, ...]]] = {}
    references: dict[tuple[str, ...], tuple[str, ...]] = {}
    exact: list[tuple[str, ...]] = []
    pending: list[tuple[tuple[str, ...], Any]] = [((), copied)]
    nested_resource = False

    while pending:
        path, node = pending.pop()
        nodes[path] = node
        if not isinstance(node, dict):
            continue
        nested_resource |= bool(path and ("$id" in node or "id" in node))
        if "$dynamicRef" in node or "$recursiveRef" in node:
            return copied, ()
        if "$ref" in node:
            ref = node["$ref"]
            if not isinstance(ref, str) or not ref.startswith("#"):
                return copied, ()
            fragment = unquote(ref[1:])
            if fragment and not fragment.startswith("/"):
                return copied, ()
            references[path] = tuple(
                token.replace("~1", "/").replace("~0", "~")
                for token in fragment.split("/")[1:]
            )
        children = []
        edges[path] = children
        for tokens, child, needs_exact in _schema_children(node):
            child_path = path + tokens
            children.append(child_path)
            pending.append((child_path, child))
            if needs_exact:
                exact.append(child_path)

    # A nested resource can rebase a pointer. A pointer into arbitrary
    # keyword data (rather than a schema position) can target a removed value.
    if (nested_resource and references) or any(
        target not in nodes for target in references.values()
    ):
        return copied, ()
    for source, target in references.items():
        edges[source].append(target)
    protected: set[tuple[str, ...]] = set()
    while exact:
        path = exact.pop()
        if path not in protected:
            protected.add(path)
            exact.extend(edges.get(path, ()))

    # deepcopy preserves shared Python objects. A predicate reused in a
    # positive position still has to keep its exact constraints.
    protected_nodes = {id(nodes[path]) for path in protected}
    removed: set[str] = set()
    for node in nodes.values():
        if id(node) not in protected_nodes and isinstance(node, dict):
            omitted = keywords.intersection(node)
            for keyword in omitted:
                del node[keyword]
            removed.update(omitted)
    return copied, tuple(sorted(removed))


@dataclass(frozen=True)
class _ForcedFinalOutcome:
    """Provider evidence retained from one no-tools finalization call."""

    text: str
    input_tokens: int
    output_tokens: int
    served_model: str | None
    provider_request_id: str | None
    model_identity_error: IncompleteEvidence | None
    # Whether the reply itself reported both token counters, and whether an
    # earlier attempt of this finalization was discarded before it arrived.
    usage_complete: bool
    retried: bool
    # The finish reason the forced reply itself reported, if any.
    finish_reason: str | None = None
    # Opaque reasoning the reply carried; sent back only with a re-ask.
    reasoning_content: str | None = None


@dataclass(frozen=True)
class PlannerDraftRefusal:
    """A planner draft's strict decoder refusing a forced reply.

    ``kind`` is a fixed word, recorded only; ``message`` is the decoder's own
    error text, the only text a re-ask names.
    """

    kind: str
    message: str


@dataclass(frozen=True)
class PlannerDraftFinalization:
    """A planner draft's opt-in around the forced no-tools finalization.

    Set for one call with :func:`planner_draft_finalization`; every other
    call, and so every reviewer and other schema-bound role, is unchanged.
    When the tool loop ends naturally (not at the length limit) with text that
    ``accepts`` (the caller's own decoder) takes, the text ``accepts`` hands
    back is the answer (the transcript keeps the text as written) and no
    forced call is made; ``accepts`` returns ``None`` to refuse, and anything
    that is not a non-empty string, ``True`` included, is a refusal too.
    Otherwise the forced call runs as without the opt-in, and
    ``record_forced`` receives the text the model ended with and the forced
    reply's text (``None`` when no reply came back). The turn-limit
    finalization is recorded the same way.

    When the tool loop's last reply was cut at the output limit and the
    forced reply came back with text, finished with a reported reason other
    than the output limit, and stayed within the call's budget,
    ``keeps_after_cut`` (if set) receives that text and finish reason and
    returns ``True`` to keep the text as the call's answer: the call then
    ends normally instead of with the max-turns signal. Anything else, a
    failing check included, keeps the max-turns signal as without it. It is
    never consulted after a turn-limit, tool-limit or budget end.

    When ``keeps_after_cut`` returns a :class:`PlannerDraftRefusal` with a
    message and ``keeps_after_reask`` is set, the call asks once more: the
    forced request's messages, the forced reply as the assistant's turn, and
    one fixed user turn naming that message, with the same schema, output
    limit and no tools; it is sent only while a full-size reply's cost fits
    the call's remaining budget and the call's wall has not run out.
    ``keeps_after_reask`` receives the outcome (``replied``, or why nothing
    usable came back), the reply's text and its finish reason, and returns
    ``True`` to keep a reply that finished within the budget as the answer.
    ``records_after_cut`` (if set) receives the forced reply's finish reason
    and whether it was offered to ``keeps_after_cut``.

    ``closes_after_source_limit`` (if set) is used only inside
    :func:`source_limit_closing_reply`: after a source call denied at the
    source tool-call limit, it receives the closing reply's outcome
    (``offered`` when the reply has text, a finish reason other than the
    output limit and the call is within its budget; otherwise why it is not
    offered), the reply's text and its finish reason, and returns ``True`` to
    keep an offered reply as the call's answer.
    """

    accepts: Callable[[str], str | None]
    record_forced: Callable[[str, str | None], None]
    keeps_after_cut: (
        Callable[[str, str | None], bool | PlannerDraftRefusal] | None
    ) = None
    keeps_after_reask: Callable[[str, str | None, str | None], bool] | None = None
    records_after_cut: Callable[[str | None, bool], None] | None = None
    closes_after_source_limit: (
        Callable[[str, str | None, str | None], bool] | None
    ) = None


_PLANNER_DRAFT_FINALIZATION: ContextVar[PlannerDraftFinalization | None] = (
    ContextVar("planner_draft_finalization", default=None)
)


@contextmanager
def planner_draft_finalization(
    opt_in: PlannerDraftFinalization,
) -> Iterator[None]:
    """Opt the calls made inside this block, on this thread, in."""

    token = _PLANNER_DRAFT_FINALIZATION.set(opt_in)
    try:
        yield
    finally:
        _PLANNER_DRAFT_FINALIZATION.reset(token)


_OUTPUT_LIMIT_CONTINUATION: ContextVar[bool] = ContextVar(
    "output_limit_continuation", default=False,
)

# Consecutive tool-less replies cut at the output limit that an opted-in call
# survives; the reply that reaches the bound ends the call as before.
OUTPUT_LIMIT_CUT_BOUND = 3

_OUTPUT_LIMIT_CONTINUATION_NUDGE = (
    "Output limit: your previous reply was cut at its output limit before "
    "it finished. Continue the task from where it stopped. Make your next "
    "step a tool call, and keep each reply short enough to finish."
)


@contextmanager
def output_limit_continuation() -> Iterator[None]:
    """Opt the tool-loop call made inside this block, on this thread, in.

    Without the opt-in a tool-less reply cut at the output limit ends the
    call with the max-turns signal. With it, such a reply costs one turn and
    the call goes on while turns and budget remain, up to
    ``OUTPUT_LIMIT_CUT_BOUND`` consecutive cut replies.
    """

    token = _OUTPUT_LIMIT_CONTINUATION.set(True)
    try:
        yield
    finally:
        _OUTPUT_LIMIT_CONTINUATION.reset(token)


_READ_LIMIT_WRITE_TURN: ContextVar[bool | ReadLimitWriteTurnRecord] = (
    ContextVar("read_limit_write_turn", default=False)
)

_READ_LIMIT_DENIED_READ = (
    "ERROR: the limit of consecutive source reads without a successful write "
    "is reached; this read was not run. No further read runs in this reply, "
    "and reads open again only after a successful write."
)

_READ_LIMIT_WRITE_TURN_NUDGE = (
    "Read limit: this call reached its limit of consecutive source reads "
    "without a successful write, and reads are refused until a write "
    "succeeds. The next turn offers only the scoped write tools. Apply your "
    "best targeted source edit now with one of them; if no write is made, "
    "the call ends."
)

# The fixed nudge of the one write-only request that follows a tool-less reply
# cut at the output limit while a write is still owed. The write-only turn at
# the read limit gives a cut reply the same request with the same text.
_LENGTH_WRITE_COMPLETION_NUDGE = (
    "Bounded implementation completion: the previous response hit its output "
    "limit before applying a write. Investigation is over. Use one available "
    "scoped write tool NOW to complete the requested implementation. Do not "
    "read, test, or ask for another turn."
)


class ReadLimitWriteTurnRecord:
    """What the write-only turn at the read limit did in one call.

    Made by ``read_limit_write_turn(before_any_write=True)`` for the one
    tool-loop call of its block, and kept by that call alone, across the
    attempts of the call. It holds counts and words, never content. It also
    carries the call's own state of that form: whether an accepted write of
    the call came before the limit (then no turn is given) and whether the
    turn was given (at most once).
    """

    def __init__(self) -> None:
        self.call_wrote = False
        self.given = False
        self.denied_at_turn: int | None = None
        self.write_only_request_sent = False
        self.reply_cut = False
        self.cut_recovery_used = False
        self.rejected_write_recovery_used = False
        self.writes_accepted = 0
        self.writes_refused = 0
        self._files: set[str] = set()
        # ``ended_at_read_limit``: the turn ended the call with the ending
        # of the denial; ``returned_to_loop``: a write stood and the call
        # went on in its loop; ``ended_in_turn``: the call ended in the turn
        # in another way (its own stop reason and error say which).
        self.went_on = "ended_in_turn"

    def note_write(self, path: object, *, accepted: bool, in_turn: bool) -> None:
        """Count one dispatched write of the call."""

        if accepted:
            self.call_wrote = True
        if not in_turn:
            return
        if accepted:
            self.writes_accepted += 1
            if isinstance(path, str) and path:
                self._files.add(path)
        else:
            self.writes_refused += 1

    def as_record(self) -> dict[str, object] | None:
        """The record of the turn, or ``None`` when no turn was given."""

        if not self.given:
            return None
        return {
            "denied_at_turn": self.denied_at_turn,
            "write_only_request_sent": self.write_only_request_sent,
            "reply_cut": self.reply_cut,
            "cut_recovery_used": self.cut_recovery_used,
            "rejected_write_recovery_used": self.rejected_write_recovery_used,
            "writes_accepted": self.writes_accepted,
            "writes_refused": self.writes_refused,
            "files_written": len(self._files),
            "went_on": self.went_on,
        }


def _read_limit_write_turn_evidence(
    control: _InvocationControl,
) -> dict[str, object] | None:
    """The call record's ``read_limit_write_turn``: present once given."""

    record = control.read_limit_write_turn
    return None if record is None else record.as_record()


def _continuation_count_evidence(control: _InvocationControl) -> dict[str, int]:
    """The call record's two continuation counts (written when not zero)."""

    return {
        "output_limit_continuation_requests": (
            control.output_limit_continuation_requests
        ),
        "forced_write_continue_returns": control.forced_write_continue_returns,
    }


# The write-only turns granted after a reply cut at the output limit.
_CUT_RECOVERY_PHASES = frozenset({
    "length_write_recovery", "read_limit_length_recovery",
})


def _closes_cut_recovery_turn(request_phase: str, read_limit_turn: bool) -> bool:
    """Whether a write-only turn that returns to the loop follows a cut.

    True for the write-only turn granted after a cut reply and for the
    rejected-write recovery granted after that turn's refused write. The
    read-limit turn's own rejected-write recovery and every write-only turn
    granted with no cut of its own are not counted, so the count errs low.
    """

    return request_phase in _CUT_RECOVERY_PHASES or (
        request_phase == "rejected_write_recovery" and not read_limit_turn
    )


@contextmanager
def read_limit_write_turn(
    *, before_any_write: bool = False,
) -> Iterator[ReadLimitWriteTurnRecord | None]:
    """Opt the tool-loop call made inside this block, on this thread, in.

    Without the opt-in a read denied at the limit of consecutive reads ends
    the call with the max-turns signal. With it, the first such denial of the
    call gives it one write-only turn inside ``max_turns`` and the budget: the
    rest of the denied reply runs with its reads refused and its writes
    dispatched, then the next turn offers only the scoped write tools. No
    write in that turn, or a write still refused after the single
    rejected-write recovery, ends the call as the denial would have. A reply
    of the turn cut at the output limit with no tool call gets instead the
    one write-only request that follows such a cut elsewhere in the loop,
    with reads still refused; the call gets at most one such recovery,
    shared with the rejected-write recovery and with the write-only
    completion after a cut. After a successful write the call goes on in
    its normal loop; a later denial ends it as before.

    With ``before_any_write`` the turn is given only when the call has made
    no accepted write before the denial, and the block yields the call's
    ``ReadLimitWriteTurnRecord``, which the call record keeps once the turn
    is given. Without it the block yields ``None`` and the call records
    nothing more.
    """

    record = ReadLimitWriteTurnRecord() if before_any_write is True else None
    token = _READ_LIMIT_WRITE_TURN.set(True if record is None else record)
    try:
        yield record
    finally:
        _READ_LIMIT_WRITE_TURN.reset(token)


_SOURCE_LIMIT_CLOSING_REPLY: ContextVar[bool] = ContextVar(
    "source_limit_closing_reply", default=False,
)

# The result of a source call denied at the source tool-call limit, and of
# every later call of the same reply; none of them is dispatched.
_SOURCE_LIMIT_DENIED_CALL = (
    "ERROR: the source tool-call limit of this call is reached; this call "
    "was not run, and no later call of this reply is run."
)
_SOURCE_LIMIT_CLOSING_LABEL = "source_limit_closing_reply"


@contextmanager
def source_limit_closing_reply() -> Iterator[None]:
    """Opt the planner draft call made inside this block, on this thread, in.

    Without the opt-in a source call denied at the source tool-call limit
    ends the call with the max-turns signal. With it, and with a planner
    draft opt-in whose ``closes_after_source_limit`` is set, a call without
    write tools and with a response schema instead gives the denied call and
    every later call of the reply one fixed denial result, none of them
    dispatched, then sends exactly one request without tools for a closing
    reply. Only a reply the draft keeps ends the call normally; any other
    ending is the denial's. Every other denial is unchanged. It cannot be
    entered inside :func:`read_limit_write_turn`, and has no effect inside it.
    """

    if _READ_LIMIT_WRITE_TURN.get():
        raise ValueError(
            "source_limit_closing_reply cannot be entered inside "
            "read_limit_write_turn"
        )
    token = _SOURCE_LIMIT_CLOSING_REPLY.set(True)
    try:
        yield
    finally:
        _SOURCE_LIMIT_CLOSING_REPLY.reset(token)


def _source_limit_closing_opt_in(
    write_turn: Any, has_write_tools: bool, response_schema: Any,
) -> PlannerDraftFinalization | None:
    """The draft opt-in that closes after a source-limit denial, else None."""

    opt_in = _PLANNER_DRAFT_FINALIZATION.get()
    if (
        not _SOURCE_LIMIT_CLOSING_REPLY.get()
        or opt_in is None
        or opt_in.closes_after_source_limit is None
        or write_turn
        or has_write_tools
        or response_schema is None
    ):
        return None
    return opt_in


def _draft_closes_after_source_limit(
    opt_in: PlannerDraftFinalization,
    outcome: str,
    text: str | None,
    finish_reason: str | None,
) -> bool:
    """Hand a closing reply's outcome to the opt-in; only ``True`` keeps."""

    closes = opt_in.closes_after_source_limit
    if closes is None:
        return False
    try:
        return closes(outcome, text, finish_reason) is True
    except Exception:  # noqa: BLE001 - the opt-in never fails the call
        return False


def _response_finish_reason(response: Any) -> str | None:
    """The finish reason the provider reported for ``response``, if any."""

    try:
        reason = response.choices[0].finish_reason
    except (AttributeError, IndexError, KeyError, TypeError):
        return None
    return reason if isinstance(reason, str) and reason else None


def _draft_accepts(opt_in: PlannerDraftFinalization, text: str) -> str | None:
    """The text an opted-in draft keeps for ``text``, or ``None`` to force.

    Only a non-empty string is kept; a failing check forces as today.
    """

    try:
        kept = opt_in.accepts(text)
    except Exception:  # noqa: BLE001 - the opt-in never fails the call
        return None
    return kept if isinstance(kept, str) and kept else None


def _record_forced_draft(
    opt_in: PlannerDraftFinalization, natural: str, forced: str | None,
) -> None:
    """Hand a forced finalization to the opt-in; recording never fails the call."""

    try:
        opt_in.record_forced(natural, forced)
    except Exception:  # noqa: BLE001 - the record is recorded only
        pass


_FORCED_AFTER_LOOP_NUDGE = (
    "Tool exploration is complete. Produce the final "
    "answer now in the exact structured format the "
    "system prompt requires. Return only that final "
    "structured response."
)

# The decoder's message is named up to this many characters.
_REASK_ERROR_CHARS = 1000
# Added to a re-ask's input estimate for the two added turns' framing.
_REASK_INPUT_OVERHEAD_TOKENS = 64


def _reask_nudge(refusal: PlannerDraftRefusal) -> str:
    """The fixed re-ask text; only the decoder's own message is inserted."""

    message = refusal.message
    if len(message) > _REASK_ERROR_CHARS:
        message = message[:_REASK_ERROR_CHARS] + " [error text cut]"
    return (
        "Your previous answer was not used: the plan decoder refused it with "
        f"this error: {message}. Return the complete plan again with that "
        "corrected, in the exact structured format the system prompt "
        "requires. Return only that final structured response."
    )


def _offered_after_cut(
    opt_in: PlannerDraftFinalization, forced: _ForcedFinalOutcome | None,
) -> bool:
    """Whether a forced reply after a cut is offered to ``keeps_after_cut``."""

    return (
        opt_in.keeps_after_cut is not None
        and forced is not None
        and bool(forced.text)
        and forced.finish_reason is not None
        and forced.finish_reason != "length"
    )


def _record_cut_draft(
    opt_in: PlannerDraftFinalization,
    forced: _ForcedFinalOutcome | None,
    offered: bool,
) -> None:
    """Hand a forced reply after a cut to the opt-in; never fails the call."""

    if opt_in.records_after_cut is None:
        return
    try:
        opt_in.records_after_cut(
            None if forced is None else forced.finish_reason, offered,
        )
    except Exception:  # noqa: BLE001 - the record is recorded only
        pass


def _draft_verdict_after_cut(
    opt_in: PlannerDraftFinalization, forced: _ForcedFinalOutcome,
) -> bool | PlannerDraftRefusal:
    """Whether an opted-in draft keeps a forced reply that followed a cut.

    Only a reply with text that finished with a reported reason other than
    the output limit is offered; a failing check keeps the max-turns signal.
    A refusal with a message is returned, to re-ask once, only when the
    opt-in can judge the re-ask; every other result is ``False``.
    """

    keeps = opt_in.keeps_after_cut
    if keeps is None or not _offered_after_cut(opt_in, forced):
        return False
    try:
        verdict: Any = keeps(forced.text, forced.finish_reason)
    except Exception:  # noqa: BLE001 - the opt-in never fails the call
        return False
    if verdict is True:
        return True
    if (
        isinstance(verdict, PlannerDraftRefusal)
        and isinstance(verdict.message, str)
        and verdict.message
        and opt_in.keeps_after_reask is not None
    ):
        return verdict
    return False


def _draft_keeps_after_reask(
    opt_in: PlannerDraftFinalization,
    outcome: str,
    text: str | None,
    finish_reason: str | None,
) -> bool:
    """Hand a re-ask's outcome to the opt-in; only ``True`` keeps."""

    keeps = opt_in.keeps_after_reask
    if keeps is None:
        return False
    try:
        return keeps(outcome, text, finish_reason) is True
    except Exception:  # noqa: BLE001 - the opt-in never fails the call
        return False


@dataclass
class _ServerErrorAttempt:
    """One discarded attempt booked at its pre-send bound.

    ``status`` is the server-error reply's status, or ``None`` for an attempt
    lost on the SDK's own send failure with no status.
    """

    status: int | None
    bound: PendingServerErrorBound
    request_key: str
    served_segments_before: int
    checked: bool = False
    recovered: bool = False


# Links of an exception's chain of causes searched for the HTTP client's
# typed timeout; the chain the SDK builds is two or three links long.
_STOP_EXCEPTION_CHAIN_LIMIT = 8


def _single_shot_request_bound(max_tokens: int) -> float:
    """Return the time bound, in seconds, of one single-shot request.

    ``max_tokens`` is the output limit the request is sent with. The bound
    is the larger of twice the longest served request and that limit at the
    slowest measured speed of a large reply, rounded up to a full minute.
    The caller never hands the client more than the call's remaining wall.
    """

    longest = Fraction(str(_SINGLE_SHOT_LONGEST_SERVED_SECONDS))
    speed = Fraction(str(_SINGLE_SHOT_SLOWEST_LARGE_TOKENS_PER_SECOND))
    seconds = max(2 * longest, Fraction(max_tokens) / speed)
    return float(math.ceil(seconds / 60) * 60)


def _is_client_timeout(exc: BaseException) -> bool:
    """Whether the exception is, or is caused by, a client request timeout."""

    import httpx
    from openai import APITimeoutError

    link: BaseException | None = exc
    for _ in range(_STOP_EXCEPTION_CHAIN_LIMIT):
        if link is None:
            return False
        if isinstance(link, (APITimeoutError, httpx.TimeoutException)):
            return True
        link = link.__cause__
    return False


def _stop_exception_evidence(
    exc: BaseException,
    *,
    limit: str | None = None,
) -> dict[str, Any]:
    """Describe the exception caught when a deadline or stop ends a call.

    Diagnostic only: it is written to the call's SDK debug record and
    nothing books, decides or retries on it. ``phase`` is the HTTP client's
    typed timeout found on the exception or its chain of causes (connect,
    write, read or pool) and ``unknown`` for any other exception; it is never
    read from a message. ``response_received`` is ``False`` after a connect
    or pool timeout, where no connection carried the request, ``True`` when
    the exception holds the client's response, and ``None`` (unknown)
    otherwise: a read timeout does not tell whether headers had arrived.
    ``limit`` names the time limit that ended the call: ``call_wall`` (the
    cumulative wall), ``request_bound`` (the bound of one single-shot
    request) or ``None`` when a stop, not a time limit, ended it.
    """

    cause = exc.__cause__
    evidence: dict[str, Any] = {
        "exception_class": type(exc).__name__,
        "cause_class": None if cause is None else type(cause).__name__,
        "phase": "unknown",
        "response_received": None,
        "limit": limit,
    }
    try:
        import httpx
    except ImportError:  # pragma: no cover - the SDK depends on it
        return evidence
    typed_phases: tuple[tuple[type[BaseException], str], ...] = (
        (httpx.ConnectTimeout, "connect"),
        (httpx.WriteTimeout, "write"),
        (httpx.ReadTimeout, "read"),
        (httpx.PoolTimeout, "pool"),
    )
    link: BaseException | None = exc
    for _ in range(_STOP_EXCEPTION_CHAIN_LIMIT):
        if link is None:
            break
        phase = next(
            (name for cls, name in typed_phases if isinstance(link, cls)),
            None,
        )
        if phase is not None:
            evidence["phase"] = phase
            break
        link = link.__cause__
    if evidence["phase"] in ("connect", "pool"):
        evidence["response_received"] = False
    elif isinstance(getattr(exc, "response", None), httpx.Response):
        evidence["response_received"] = True
    return evidence


# The HTTP client's exception classes, by name in its module, for each phase a
# retried request's transport error is typed as. A write or protocol failure
# is never typed as connect: the request may have been sent in part or whole.
_RETRY_PHASE_CLASS_NAMES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("connect_or_pool", ("ConnectError", "ConnectTimeout", "PoolTimeout")),
    ("write", ("WriteError", "WriteTimeout")),
    ("read_or_protocol", ("ReadError", "ReadTimeout", "RemoteProtocolError")),
)

# What a retried transport error records when nothing could be typed.
_RETRY_EXCEPTION_UNKNOWN: dict[str, Any] = {
    "cause_class": None,
    "phase": "unknown",
    "response_received": None,
}


def _retry_exception_fields(exc: BaseException) -> dict[str, Any]:
    """Type a retried request's transport error; see the caller."""

    import httpx

    phase = "unknown"
    link: BaseException | None = exc
    for _ in range(_STOP_EXCEPTION_CHAIN_LIMIT):
        if link is None:
            break
        phase = next(
            (
                name
                for name, class_names in _RETRY_PHASE_CLASS_NAMES
                if isinstance(
                    link,
                    tuple(getattr(httpx, class_name) for class_name in class_names),
                )
            ),
            "unknown",
        )
        if phase != "unknown":
            break
        link = link.__cause__
    cause = exc.__cause__
    return {
        "cause_class": None if cause is None else type(cause).__name__,
        "phase": phase,
        "response_received": False if phase == "connect_or_pool" else None,
    }


def _retry_exception_evidence(exc: BaseException) -> dict[str, Any]:
    """Describe a request's transport error with no status that is retried.

    Record only: it is written to the call's SDK debug record under its own
    key, never as ``stop_exception``, and nothing books, retries, budgets or
    decides on it. ``cause_class`` is the class name of the exception's cause
    (``None`` when it has none). ``phase`` is typed only from the HTTP
    client's exception classes found on the exception or its chain of
    causes: ``connect_or_pool`` (``ConnectError``, ``ConnectTimeout``,
    ``PoolTimeout``), ``write`` (``WriteError``, ``WriteTimeout``),
    ``read_or_protocol`` (``ReadError``, ``ReadTimeout``,
    ``RemoteProtocolError``), else ``unknown``; it is never read from a
    message. ``response_received`` is ``False`` for ``connect_or_pool``,
    where no connection carried the request, and ``None`` (unknown)
    otherwise. It holds class names and these words only, never the text of
    an error. A fault while typing gives the unknown record and never
    reaches the call.
    """

    try:
        return _retry_exception_fields(exc)
    except Exception:  # noqa: BLE001 - a record fault changes no outcome
        return dict(_RETRY_EXCEPTION_UNKNOWN)


def _record_retried_transport_error(
    control: _InvocationControl,
    exc: BaseException,
    error: ClassifiedError | None,
) -> None:
    """Keep the record of a retried transport error that has no status."""

    if isinstance(error, TransportError) and error.http_status is None:
        control.retry_exceptions.append(_retry_exception_evidence(exc))


def _server_error_status(
    exc: BaseException,
    error: ClassifiedError | None,
) -> int | None:
    """Return the status of a retriable server-error reply, or ``None``.

    As for an HTTP 429, only an SDK status error that carries the reply
    itself counts: the classified status is one of the bounded server-error
    statuses and the exception's ``response`` reports that same status.
    """

    if (
        not isinstance(error, TransportError)
        or error.http_status not in SERVER_ERROR_BOUND_STATUSES
    ):
        return None
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if type(status) is not int or status != error.http_status:
        return None
    return status


def _transport_loss_eligible(
    exc: BaseException,
    error: ClassifiedError | None,
    pending: PendingServerErrorBound | None,
    control: _InvocationControl,
) -> bool:
    """Whether a lost attempt with no status may be booked at its bound.

    Only the SDK's own send failure (its connection error, or the time-out
    error derived from it) of a request whose bound was armed before the
    send, when nothing else of the call that ``control`` holds is unknown: no
    other bounded attempt, no unbounded one, no usage a status reply carried.
    A tool loop keeps an earlier round's unbounded loss and a status reply's
    usage in its own state, which this cannot see; such a call is refused
    when the bound is attached and when it is replayed.
    """

    if not isinstance(error, TransportError) or error.http_status is not None:
        return False
    try:
        from openai import APIConnectionError
    except ImportError:  # pragma: no cover - the SDK is the client
        return False
    return (
        isinstance(exc, APIConnectionError)
        and pending is not None
        and not control.server_error_bounds
        and control.unbounded_unknowns == 0
        and not control.reported_error_usage
    )


def _reported_error_usage(exc: BaseException) -> tuple[int, int, bool] | None:
    """Return the usage a server-error reply carries in its parsed body.

    ``None`` when the body names no usage. Otherwise the counters it reports
    (a missing or malformed counter reads as zero) and whether both were
    reported. Only the body the SDK already parsed is read.
    """

    body = getattr(exc, "body", None)
    if not isinstance(body, Mapping):
        return None
    usage = body.get("usage")
    if usage is None and isinstance(body.get("error"), Mapping):
        usage = body["error"].get("usage")
    if usage is None:
        return None
    if isinstance(usage, Mapping):
        raw_in = usage.get("prompt_tokens")
        raw_out = usage.get("completion_tokens")
    else:
        raw_in = getattr(usage, "prompt_tokens", None)
        raw_out = getattr(usage, "completion_tokens", None)
    in_known = type(raw_in) is int and raw_in >= 0
    out_known = type(raw_out) is int and raw_out >= 0
    return (
        raw_in if in_known else 0,
        raw_out if out_known else 0,
        in_known and out_known,
    )


def _nothing_unknown_in_call(
    *,
    all_usage_complete: bool,
    served_usage_complete: bool,
    control: _InvocationControl,
) -> bool:
    """Whether nothing of a tool-loop call is unknown.

    Every served reply reported its usage, no attempt was discarded, and the
    call holds no discarded attempt, server-error bound or error-reply usage.
    The one rule a request booked without a reply is held to: the request a
    spent 429 allowance ended, and the request in flight at the call's wall.
    """

    return (
        all_usage_complete
        and served_usage_complete
        and control.nothing_unknown()
    )


def _last_request_served_complete(
    events: list[BackendExecutionEvent],
) -> bool:
    """Whether the call's last request was served with its usage.

    True when the first ``usage`` event after the trace's last ``request``
    event is named ``complete``; False when no request was sent or the last
    one has no served usage after it (a stop during its wait or its send).
    """

    last = None
    for index, event in enumerate(events):
        if event.kind == "request":
            last = index
    if last is None:
        return False
    for event in events[last + 1:]:
        if event.kind == "usage":
            return event.name == "complete"
    return False


class _InvocationControl:
    """One absolute wall deadline plus backend-lifetime cancellation.

    OpenAI-compatible tool handlers are synchronous Python calls, so Crucible
    cannot safely preempt one halfway through a mutation.  The shared control
    is nevertheless checked before and after every provider request, retry
    delay, tool dispatch, and forced-finalization request.  That makes the
    route hard-deadline-aware for HTTP and backoff while retaining the honest
    ``boundary_only`` cancellation feature declaration for tool execution.
    """

    def __init__(
        self,
        *,
        timeout_seconds: float | None,
        close_event: threading.Event,
        request_bound: float | None = None,
    ) -> None:
        # The bound of each request of a call that runs to its role's wall
        # (``backends/call_wall.py``); ``None`` leaves each request the
        # remaining wall. The attempts of one request share it: it counts
        # from the request's first send until a reply is served.
        self.request_bound = request_bound
        self.shared_request_bound = (
            None if request_bound is None else RequestBound(request_bound)
        )
        if timeout_seconds is None:
            self.deadline: float | None = None
        else:
            if (
                isinstance(timeout_seconds, bool)
                or not isinstance(timeout_seconds, (int, float))
                or not math.isfinite(float(timeout_seconds))
                or float(timeout_seconds) <= 0
            ):
                raise ValueError(
                    "OpenAIBackend timeout_seconds must be finite and positive"
                )
            self.deadline = time.monotonic() + float(timeout_seconds)
        self._close_event = close_event
        self.events: list[BackendExecutionEvent] = []
        # The provider's finish reason of each served reply, in order
        # (``None`` where the reply reported none).
        self.finish_reasons: list[str | None] = []
        # Record only: the reasoning-token count each served reply reported,
        # in order (``None`` where it reported none; see
        # ``_reply_reasoning_tokens``). Written to the SDK debug record;
        # nothing books, bounds, retries or decides on it.
        self.reply_reasoning_tokens: list[int | None] = []
        # Recovered server-error accounting of this call (see
        # ``backends/server_error_bound.py``). The pending bound belongs to
        # the request whose ``request`` event was recorded last; a request
        # that returns normally clears it, and a handler takes it.
        self.pending_server_error_bound: PendingServerErrorBound | None = None
        self.server_error_bounds: list[_ServerErrorAttempt] = []
        # Discarded attempts and other gaps of this call that no bound
        # explains; any one keeps the call unbounded.
        self.unbounded_unknowns = 0
        # Set where a result is built: whether every served reply of the
        # call reported its usage and no attempt was discarded except
        # bounded server errors.
        self.served_usage_complete = False
        # Usage that a server-error reply carried, booked as it is and never
        # bounded; drained into the result of the call.
        self.reported_error_usage: list[tuple[int, int, bool]] = []
        # The call's record of the write-only turn at the read limit, set
        # only inside ``read_limit_write_turn(before_any_write=True)``.
        self.read_limit_write_turn: ReadLimitWriteTurnRecord | None = None
        # Record only, over the whole call: the continuations decided after a
        # reply cut at the output limit, and the returns to the loop that
        # close a write-only turn following such a cut (see
        # ``_closes_cut_recovery_turn``). Nothing books, bounds or decides on
        # them.
        self.output_limit_continuation_requests = 0
        self.forced_write_continue_returns = 0
        self._request_keys = 0
        # When the single-shot request in flight was handed its own bound
        # instead of the remaining wall: the time that bound runs out.
        self.request_bound_deadline: float | None = None
        # Record only: what each HTTP 429 reply of the call asked for (see
        # ``_rate_limit_reply_record``). Written to the SDK debug record;
        # nothing books, waits, retries or decides on it.
        self.rate_limit_replies: list[dict[str, Any]] = []
        # Record only: what is typed of each retried transport error with no
        # status in the call, in order (see ``_retry_exception_evidence``).
        # Written to the SDK debug record; nothing books, retries or decides
        # on it.
        self.retry_exceptions: list[dict[str, Any]] = []
        # Record only: text-free facts of each tool call's received arguments
        # and of how they were echoed (see ``_tool_call_echo``), and the fixed
        # fields of the last provider error reply classified in the call (see
        # ``_provider_error_fields``). Written to the SDK debug record;
        # nothing sends, books, retries or decides on them.
        self.tool_call_arguments: list[dict[str, Any]] = []
        self.provider_error: dict[str, Any] | None = None
        # Set by the forced finalization when its 429 allowance is spent
        # with no other fault: the number of 429 replies its request got.
        self.finalization_unserved_refusals = 0
        # Record only (see ``backends/call_wall_bound.py``): the call-wall
        # bound of the request whose ``request`` event was recorded last,
        # armed with its server-error bound before the send; the bound
        # recorded when the wall ended the call with that request in flight;
        # whether ``invoke()`` settles this call (only such a call records
        # one); and, when the wall ended the call without a record, why.
        self.pending_call_wall_bound: PendingCallWallBound | None = None
        self.call_wall_bound: PendingCallWallBound | None = None
        self.call_wall_booking = False
        self.call_wall_refusal: str | None = None

    def nothing_unknown(self) -> bool:
        """No discarded attempt, server-error bound or error-reply usage.

        A call ended by a spent 429 allowance is booked complete only when
        this holds: an unknown of any kind, bounded or not, keeps the call
        as it is booked without this rule.
        """

        return not (
            self.unbounded_unknowns
            or self.server_error_bounds
            or self.reported_error_usage
        )

    def book_unserved_refusal(self, refusals: int) -> None:
        """Book the request a spent 429 allowance ended as a typed zero."""

        self.record(
            "usage",
            name=f"{_RATE_LIMIT_UNSERVED_EVENT_PREFIX}{refusals}",
        )

    def new_request_key(self) -> str:
        """Name one logical request; its retries share the name."""

        self._request_keys += 1
        if self.shared_request_bound is not None:
            self.shared_request_bound.clear()
        return f"request-{self._request_keys}"

    def arm_server_error_bound(
        self,
        model: str,
        request_kwargs: Mapping[str, Any],
        max_tokens: Any,
    ) -> None:
        """Bound the request whose ``request`` event was just recorded."""

        self.pending_server_error_bound = pending_bound(
            model,
            request_kwargs,
            max_tokens,
            request_sequence=len(self.events) - 1,
        )
        self.pending_call_wall_bound = pending_call_wall_bound(
            model, self.pending_server_error_bound,
        )

    def book_call_wall_bound(self, refusal: str | None) -> str | None:
        """Record the request in flight at the wall at its pre-send bound.

        ``refusal`` is the tool loop's reason not to, or ``None``. Returns why
        nothing was recorded, or ``None`` when the bound was recorded: one
        ``usage`` event, before the wall's stop event. Both pending records
        are taken either way.
        """

        wall = self.pending_call_wall_bound
        self.pending_call_wall_bound = None
        server = self.take_server_error_bound()
        if refusal is not None:
            return refusal
        if not self.call_wall_booking:
            return "not_invoke_settled"
        if server is None or wall is None:
            return "no_pending_bound"
        if wall.request_sequence != server.request_sequence:
            return "pending_mismatch"
        if not self.nothing_unknown():
            return "unknown_in_call"
        if any(event.kind == "retry" for event in self.events):
            return "retry_in_trace"
        if any(
            isinstance(event.name, str)
            and event.name.startswith(SERVER_ERROR_BOUND_EVENT_PREFIX)
            for event in self.events
        ):
            return "server_error_bound_in_trace"
        self.call_wall_bound = wall
        self.record("usage", name=call_wall_event_name(wall))
        return None

    def take_server_error_bound(self) -> PendingServerErrorBound | None:
        """Take the pending bound if it belongs to the last request sent."""

        pending = self.pending_server_error_bound
        self.pending_server_error_bound = None
        if pending is None:
            return None
        last_request = next(
            (
                event.sequence
                for event in reversed(self.events)
                if event.kind == "request"
            ),
            None,
        )
        return pending if last_request == pending.request_sequence else None

    def record_server_error(
        self,
        status: int,
        bound: PendingServerErrorBound,
        *,
        request_key: str,
        served_segments_before: int,
    ) -> None:
        """Book one discarded attempt at its bound; a ``retry`` event follows."""

        self.server_error_bounds.append(_ServerErrorAttempt(
            status=status,
            bound=bound,
            request_key=request_key,
            served_segments_before=served_segments_before,
        ))
        self.record("usage", name=server_error_event_name(status, bound))

    def record_transport_loss(
        self,
        bound: PendingServerErrorBound,
        *,
        request_key: str,
        served_segments_before: int,
    ) -> None:
        """Book one attempt lost with no status; a ``retry`` event follows."""

        self.server_error_bounds.append(_ServerErrorAttempt(
            status=None,
            bound=bound,
            request_key=request_key,
            served_segments_before=served_segments_before,
        ))
        self.record("usage", name=transport_loss_event_name(bound))

    def check_served(self, request_key: str, response: Any) -> None:
        """Check each bound of this request against its served retry."""

        for attempt in self.server_error_bounds:
            if attempt.request_key != request_key or attempt.checked:
                continue
            attempt.checked = True
            input_tokens, output_tokens = _usage_tokens(response)
            if not _usage_is_complete(response):
                exceeded = "no usage"
            elif input_tokens > attempt.bound.input_bound_tokens:
                exceeded = "input tokens"
            elif output_tokens > attempt.bound.output_limit_tokens:
                exceeded = "output tokens"
            else:
                attempt.recovered = True
                continue
            self.unbounded_unknowns += 1
            if attempt.status is None:
                logger.warning(
                    "OpenAIBackend: the served retry after a transport loss "
                    "does not fit the attempt's bound (%s); the attempt stays "
                    "unbounded",
                    exceeded,
                )
                continue
            logger.warning(
                "OpenAIBackend: the served retry after a %d reply does not "
                "fit the attempt's bound (%s); the attempt stays unbounded",
                attempt.status,
                exceeded,
            )

    def record(
        self,
        kind: str,
        *,
        name: str | None = None,
        parent_id: str | None = None,
        child_id: str | None = None,
    ) -> None:
        self.events.append(
            BackendExecutionEvent(
                sequence=len(self.events),
                kind=kind,
                name=name,
                parent_id=parent_id,
                child_id=child_id,
            )
        )

    def record_stop(self, stopped: str) -> None:
        kind = "cancellation" if stopped == "cancellation" else "limit"
        name = "close" if stopped == "cancellation" else "deadline"
        if self.events and (
            self.events[-1].kind == kind and self.events[-1].name == name
        ):
            return
        self.record(kind, name=name)

    def stopped(self) -> str | None:
        if self._close_event.is_set():
            return "cancellation"
        if self.deadline is not None and time.monotonic() >= self.deadline:
            return "deadline"
        return None

    def _remaining_wall(self) -> float | None:
        """Return what is left of the wall.

        Callers must first check :meth:`stopped`; the tiny positive floor
        avoids handing a compatible SDK a zero timeout due solely to clock
        movement between the two calls.
        """

        if self.deadline is None:
            return None
        return max(self.deadline - time.monotonic(), 1e-6)

    def request_timeout(self) -> float | None:
        """Return the provider-request timeout of one attempt of a request.

        The remaining wall, or, in a call with a request bound, what is left
        of the bound the request's attempts share when that is smaller. The
        bound starts at the request's first send; a retry does not restart
        it. When it is the smaller, its deadline is kept so the client
        giving up there ends the call (:meth:`request_bound_expired`).
        """

        self.request_bound_deadline = None
        remaining = self._remaining_wall()
        shared = self.shared_request_bound
        if shared is None or remaining is None:
            return remaining
        shared.start()
        left = max(shared.left() or 0.0, 1e-6)
        if left >= remaining:
            return remaining
        self.request_bound_deadline = shared.deadline
        return left

    def request_served(self) -> None:
        """A reply was served: the request's bound stops counting."""

        self.request_bound_deadline = None
        if self.shared_request_bound is not None:
            self.shared_request_bound.clear()

    def request_bound_stopped(self) -> str | None:
        """``"deadline"`` once the bound of the request is spent.

        Only a call with a request bound, between the first send of a
        request and its served reply, has one counting. The stop is not the
        wall: ``stopped()`` still reports the wall alone.
        """

        shared = self.shared_request_bound
        if shared is not None and shared.spent():
            return "deadline"
        return None

    def bounded_request_timeout(self, bound: float | None) -> float | None:
        """Return the timeout of a request that has a bound of its own.

        The smallest of the remaining wall, ``bound`` and the call's request
        bound. The bound is kept only when it is the smaller; a call without
        a wall is not bounded.
        """

        self.request_bound_deadline = None
        remaining = self._remaining_wall()
        if self.request_bound is not None:
            bound = (
                self.request_bound
                if bound is None
                else min(bound, self.request_bound)
            )
        if bound is None or remaining is None or bound >= remaining:
            return remaining
        self.request_bound_deadline = time.monotonic() + bound
        return bound

    def request_bound_expired(self, exc: BaseException) -> bool:
        """Whether ``exc`` is the client giving up at the request's bound.

        True only for a client timeout raised once the bound has run out;
        any other exception, or a timeout raised before then, is not. The
        kept bound is cleared either way.
        """

        bound_deadline = self.request_bound_deadline
        self.request_bound_deadline = None
        return (
            bound_deadline is not None
            and time.monotonic() >= bound_deadline
            and _is_client_timeout(exc)
        )

    def wait(self, delay: float) -> str | None:
        """Wait interruptibly without extending the invocation deadline.

        Nor the bound of the request being retried: a wait counts against
        it and ends when it is spent.
        """

        remaining_delay = max(0.0, delay)
        while remaining_delay > 0:
            stopped = self.stopped() or self.request_bound_stopped()
            if stopped is not None:
                return stopped
            chunk = min(_CONTROL_POLL_SECONDS, remaining_delay)
            shared = self.shared_request_bound
            for end in (
                self.deadline,
                None if shared is None else shared.deadline,
            ):
                if end is None:
                    continue
                chunk = min(chunk, max(0.0, end - time.monotonic()))
                if chunk <= 0:
                    return "deadline"
            # Short polling bounds close() latency while retaining the
            # adapter's replaceable ``time.sleep`` seam for deterministic
            # retry tests.
            time.sleep(chunk)
            remaining_delay -= chunk
        return self.stopped() or self.request_bound_stopped()


def _mark_prior_attempts_incomplete(
    result: InvocationResult,
) -> InvocationResult:
    """Conservatively account for a discarded physical retry attempt."""

    return _replace(
        result,
        completeness=_replace(
            result.completeness,
            token_usage_complete=False,
            cost_complete=False,
        ),
        pricing_evidence=(
            None
            if result.pricing_evidence is None
            else _replace(result.pricing_evidence, complete=False)
        ),
    )


# Waiting on HTTP 429. A reply with status 429 is the provider's statement
# that it refused the request before serving it, so nothing was consumed and
# the request is sent again after a wait. Each request of a call (the
# single-shot request, one completion of the tool loop, the forced
# finalization) has its own allowance of 429 waits, separate from the
# attempts of ``policy.retry_budget`` that other transient faults use. The
# wall and a stop request bound every wait as they bound any other.
#
# At most this many waits for one request. With the schedule below they add
# up to the total bound exactly: 4, 8, 16, 32, then 60 four times.
_RATE_LIMIT_MAX_WAITS = 8
# At most this many seconds of 429 waits for one request. A wait that would
# go past it is not started and the 429 ends the call.
_RATE_LIMIT_TOTAL_WAIT_SECONDS = 300.0
# The first wait when the reply names none; each further one doubles. A rate
# limit is usually counted per minute, so a wait of seconds is the start.
_RATE_LIMIT_FIRST_WAIT_SECONDS = 4.0
# The longest single wait, whether the reply asked for it or the schedule
# chose it: a longer request is cut to this.
_RATE_LIMIT_MAX_WAIT_SECONDS = 60.0
# The shortest wait a reply may ask for: a request for no wait (or a fraction
# of a second) is raised to this, so refusals are never answered back to back.
_RATE_LIMIT_MIN_WAIT_SECONDS = 1.0
_RATE_LIMIT_EVENT_NAME = "http_429"
# When the allowance is spent, the 429 ends the call as a transport error
# (status 429, retriable). Every reply of that request was a refusal before
# service, so the request consumed nothing: it is booked as a typed zero, a
# ``usage`` event named with this prefix and the number of 429 replies it
# got, and the call keeps the completeness of its served requests. That holds
# only when nothing else of the call is unknown: a discarded attempt of any
# other kind (bounded or not), usage a server-error reply carried, a served
# reply without usage, or a 429 that is not read from the reply itself keeps
# the call incomplete. A wall or stop reached during a 429 wait ends the call
# as any wall or stop does.
_RATE_LIMIT_UNSERVED_EVENT_PREFIX = "http_429_unserved:"
# Record only: the rate-limit headers kept for each 429 reply. A header is
# kept when its lower-cased name starts with one of these prefixes, no part
# of its name (split on ``-`` and ``_``) is one of the identity words below,
# and its value is a number, a duration, an HTTP date, or a list of
# ``name=number`` items whose names are counters, not identities. Any other
# value could carry an account, key or organization and is left out with
# its name.
_RATE_LIMIT_HEADER_PREFIXES = (
    "x-ratelimit-",
    "x-rate-limit-",
    "ratelimit",
    "retry-after",
)
_RATE_LIMIT_IDENTITY_WORDS = frozenset({
    "account",
    "customer",
    "id",
    "key",
    "org",
    "organization",
    "owner",
    "partition",
    "pk",
    "project",
    "team",
    "tenant",
    "user",
})
_RATE_LIMIT_HEADER_VALUE = re.compile(
    r"[0-9]{1,12}(?:\.[0-9]{1,6})?"
    r"|(?:[0-9]{1,9}(?:\.[0-9]{1,6})?(?:ms|h|m|s)){1,4}"
    r"|[A-Z][a-z]{2}, [0-9]{2} [A-Z][a-z]{2} [0-9]{4} "
    r"[0-9]{2}:[0-9]{2}:[0-9]{2} GMT"
    r"|(?:limit|remaining|reset|r|t|q|w)=[0-9]{1,12}(?:\.[0-9]{1,6})?"
    r"(?: ?[,;] ?(?:limit|remaining|reset|r|t|q|w)=[0-9]{1,12}"
    r"(?:\.[0-9]{1,6})?){0,7}"
)
_RATE_LIMIT_HEADERS_KEPT = 32


def _is_rate_limit_refusal(
    exc: BaseException,
    error: ClassifiedError | None,
) -> bool:
    """Return whether ``exc`` is a real HTTP 429 reply from the provider.

    Only an SDK status error that carries the reply itself counts: the
    classified error has ``http_status`` 429 (a connection or timeout fault
    never has a status) and the exception's ``response`` reports 429.
    """

    if not isinstance(error, TransportError) or error.http_status != 429:
        return False
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return type(status) is int and status == 429


def _header_value(headers: Any, name: str) -> str | None:
    try:
        value = headers.get(name)
    except Exception:  # noqa: BLE001 - an odd header object names no wait
        return None
    if value is None and isinstance(headers, Mapping):
        for key, candidate in headers.items():
            if isinstance(key, str) and key.lower() == name:
                value = candidate
                break
    return value.strip() if isinstance(value, str) and value.strip() else None


def _retry_after_seconds(exc: BaseException) -> float | None:
    """Return the wait a 429 reply asks for, or ``None`` when it asks none.

    ``retry-after-ms`` is read first, then ``Retry-After`` in its seconds
    form or its HTTP-date form. A missing, negative, non-finite or
    unparsable value is ignored.
    """

    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None:
        return None
    raw_ms = _header_value(headers, "retry-after-ms")
    if raw_ms is not None:
        try:
            seconds = float(raw_ms) / 1000.0
        except ValueError:
            seconds = math.nan
        if math.isfinite(seconds) and seconds >= 0:
            return seconds
    raw = _header_value(headers, "retry-after")
    if raw is None:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        try:
            when = email.utils.parsedate_to_datetime(raw)
        except (TypeError, ValueError, IndexError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=datetime.timezone.utc)
        seconds = when.timestamp() - time.time()
    if math.isfinite(seconds) and seconds >= 0:
        return seconds
    return None


def _rate_limit_headers(exc: BaseException) -> dict[str, str]:
    """The rate-limit headers of a 429 reply that carry no identity."""

    headers = getattr(getattr(exc, "response", None), "headers", None)
    kept: dict[str, str] = {}
    try:
        items = list(headers.items()) if headers is not None else []
    except Exception:  # noqa: BLE001 - an odd header object keeps nothing
        return kept
    for name, value in items:
        if len(kept) >= _RATE_LIMIT_HEADERS_KEPT:
            break
        if not isinstance(name, str) or not isinstance(value, str):
            continue
        lowered = name.strip().lower()
        if not lowered.startswith(_RATE_LIMIT_HEADER_PREFIXES):
            continue
        if _RATE_LIMIT_IDENTITY_WORDS.intersection(re.split(r"[-_]", lowered)):
            continue
        value = value.strip()
        if _RATE_LIMIT_HEADER_VALUE.fullmatch(value) is None:
            continue
        kept[lowered] = value
    return kept


def _rate_limit_reply_record(exc: BaseException) -> dict[str, Any]:
    """Record only: the wait one 429 reply asked for and its headers.

    ``asked_wait_seconds`` is the wait as read from the reply, before any
    cap or floor, or ``None`` when it named none. Nothing reads it back.
    """

    try:
        asked = _retry_after_seconds(exc)
    except Exception:  # noqa: BLE001 - the record never fails the call
        asked = None
    try:
        headers = _rate_limit_headers(exc)
    except Exception:  # noqa: BLE001 - the record never fails the call
        headers = {}
    return {"asked_wait_seconds": asked, "rate_limit_headers": headers}


class _RateLimitWaits:
    """The HTTP 429 allowance of one provider request.

    A route whose retry budget is 1 is held to exactly one physical request
    per call, so it never waits and a 429 ends the call. ``refusals`` counts
    the 429 replies of the request; ``replies``, when given, receives the
    record of each.
    """

    def __init__(
        self,
        retry_budget: int,
        replies: list[dict[str, Any]] | None = None,
    ) -> None:
        self._enabled = retry_budget > 1
        self.count = 0
        self.waited_seconds = 0.0
        self.refusals = 0
        self._replies = replies

    def next_wait(self, exc: BaseException) -> float | None:
        """Return the wait before sending again, or ``None`` when spent.

        Called once for each 429 reply of the request.
        """

        self.refusals += 1
        if self._replies is not None:
            self._replies.append(_rate_limit_reply_record(exc))
        if not self._enabled or self.count >= _RATE_LIMIT_MAX_WAITS:
            return None
        asked = _retry_after_seconds(exc)
        delay = min(
            (
                _RATE_LIMIT_FIRST_WAIT_SECONDS * 2 ** self.count
                if asked is None
                else max(asked, _RATE_LIMIT_MIN_WAIT_SECONDS)
            ),
            _RATE_LIMIT_MAX_WAIT_SECONDS,
        )
        if self.waited_seconds + delay > _RATE_LIMIT_TOTAL_WAIT_SECONDS:
            return None
        self.count += 1
        self.waited_seconds += delay
        return delay

    def wait(
        self,
        control: _InvocationControl,
        delay: float,
        *,
        where: str,
    ) -> str | None:
        """Record the refusal and wait under the call's wall and stop."""

        logger.info(
            "OpenAIBackend: HTTP 429 on %s (refusal %d); sending again in "
            "%.1fs",
            where,
            self.count,
            delay,
        )
        control.record("retry", name=_RATE_LIMIT_EVENT_NAME)
        return control.wait(delay)


def _endpoint_identity(base_url: str) -> str | None:
    """Return a credential- and query-free endpoint identity."""

    try:
        parsed = urlsplit(base_url)
        hostname = parsed.hostname
        port = parsed.port
    except (TypeError, ValueError):
        return None
    if not parsed.scheme or not hostname:
        return None
    rendered_host = f"[{hostname}]" if ":" in hostname else hostname
    netloc = rendered_host if port is None else f"{rendered_host}:{port}"
    return f"{parsed.scheme}://{netloc}{parsed.path}"


def _provider_request_id(response: Any) -> str | None:
    """Return one exact non-empty provider request identifier."""

    response_id = getattr(response, "id", None)
    if isinstance(response_id, str) and response_id.strip():
        return response_id.strip()
    return None


class OpenAIBackend:
    """assay.Backend over an OpenAI-compatible HTTP server (local or hosted)."""

    name = "openai_compat"
    # A planner draft on this adapter gets one closing reply after a source
    # call denied at its source limit, inside ``source_limit_closing_reply``.
    gives_source_limit_closing_reply = True

    @property
    def features(self) -> Any:
        """Return the observed profile for this concrete HTTP route."""

        from .features import feature_profile_for_route

        return feature_profile_for_route(
            self.name,
            model=self.model,
            base_url=self._base_url,
        )

    def __init__(
        self,
        *,
        model: str = _DEFAULT_MODEL,
        base_url: str | None = None,
        api_key: str | None = None,
        cwd: str | None = None,
        log_dir: Path | str | None = None,
        reasoning_effort: str | None = None,
        max_tokens: int | None = None,
        expected_served_model: str | None = None,
        provider_schema_omit_keywords: list[str] | tuple[str, ...] | None = None,
        capability: str = "text",
        timeout_seconds: float = _DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        from .capabilities import normalize_capability

        self.capability = normalize_capability(capability)
        if (
            isinstance(timeout_seconds, bool)
            or not isinstance(timeout_seconds, (int, float))
            or not math.isfinite(timeout_seconds)
            or timeout_seconds <= 0
        ):
            raise ValueError(
                "OpenAIBackend timeout_seconds must be a finite positive number"
            )
        self._default_policy = _replace(
            _DEFAULT_POLICY,
            timeout_seconds=float(timeout_seconds),
        )
        if not model:
            env_model = os.environ.get("CRUCIBLE_LOCAL_MODEL", "").strip()
            if not env_model:
                raise ValueError(
                    "OpenAIBackend requires a model id — pass model=... "
                    "or set CRUCIBLE_LOCAL_MODEL"
                )
            model = env_model
        if not isinstance(model, str) or not model.strip():
            raise ValueError("OpenAIBackend model must be a non-empty string")
        self.model = model
        if expected_served_model is not None and (
            type(expected_served_model) is not str
            or not expected_served_model
            or expected_served_model != expected_served_model.strip()
        ):
            raise ValueError(
                "OpenAIBackend expected_served_model must be an exact "
                "non-empty string"
            )
        self._expected_served_model = expected_served_model
        # Opt-in per route; empty sends the response schema as it is.
        self._provider_schema_omissions: frozenset[str] = (
            frozenset()
            if provider_schema_omit_keywords is None
            else frozenset(
                validate_provider_schema_omissions(
                    provider_schema_omit_keywords,
                    field="OpenAIBackend provider_schema_omit_keywords",
                )
            )
        )
        # ``INFER_BASE_URL`` / ``INFER_AUTH_TOKEN`` are the workspace's
        # neutral NVIDIA-gateway vars (~/.config/crucible/env), shared with
        # the claude backend. They sit below explicit kwargs and the
        # CRUCIBLE_LOCAL_* overrides but above the localhost default, so the
        # hub is reached by default while a local vLLM/Ollama run can still
        # override via kwarg or CRUCIBLE_LOCAL_*.
        self._base_url = (
            base_url
            or os.environ.get("CRUCIBLE_LOCAL_URL", "").strip()
            or os.environ.get("INFER_BASE_URL", "").strip()
            or "http://localhost:8000/v1"
        )
        self._api_key = (
            api_key
            or os.environ.get("CRUCIBLE_LOCAL_API_KEY", "").strip()
            or os.environ.get("INFER_AUTH_TOKEN", "").strip()
            or _DEFAULT_API_KEY
        )
        # cwd is accepted for symmetry with ClaudeBackend / CodexBackend
        # so the resolve() factory can pass it uniformly. The OpenAI tool
        # loop dispatches through the attached ToolSet's own ToolContext
        # (which carries repo_root); this cwd is recorded for postmortem.
        self._cwd = cwd or os.getcwd()
        self._sdk_sink = SdkDebugSink(
            Path(log_dir) if log_dir is not None else None,
            backend_name="openai_compat",
        )
        self._client: Any = None
        self._client_lock = threading.RLock()
        self._close_event = threading.Event()
        # Reasoning-effort knob. The hub honors the top-level
        # ``reasoning_effort`` param (confirmed: low→high raises the
        # reasoning_content length for both deepseek-v4-pro + kimi-k2.6;
        # the nested ``reasoning: {...}`` block 400s as unsupported). When
        # set, it's sent on every chat-completions call so hosted
        # reasoning models run at the configured effort rather than the
        # hub default. Routed in from ``effort:`` in backends.yaml.
        self._reasoning_effort = reasoning_effort
        # Output-token cap. Reasoning models spend this budget on the
        # thinking block FIRST, then the visible answer — a small cap
        # truncates the answer (or yields empty content: kimi-k2.6 at
        # max_tokens=256/effort=high emits 756 reasoning chars and an
        # EMPTY visible message). Default generously so think+answer+
        # tool-args all fit.
        self._max_tokens = max_tokens if max_tokens is not None else 16384
        # Set by attach_toolset(...). When present, invoke() runs the
        # multi-turn tool-use loop instead of a single-shot completion.
        self._toolset: Any = None
        self._context_budget: int | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def invoke(self, invocation: Invocation) -> InvocationResult:
        if invocation.conversation is not None:
            raise NotImplementedError(
                "OpenAIBackend does not support provider conversation "
                "continuity"
            )
        from .pricing import pricing_for_model

        pricing_for_model(self.model)
        policy = invocation.policy or self._default_policy
        wall, request_bound = call_wall(
            policy.timeout_seconds, invocation_policy=invocation.policy,
        )
        control = _InvocationControl(
            timeout_seconds=wall,
            close_event=self._close_event,
            request_bound=request_bound,
        )
        control.call_wall_booking = True
        return self._settle_call_wall_bound(
            self._settle_server_errors(
                self._invoke_attempts(invocation, policy, control),
                control,
            ),
            control,
        )

    def _invoke_attempts(
        self,
        invocation: Invocation,
        policy: BackendPolicy,
        control: _InvocationControl,
    ) -> InvocationResult:
        # ``attempt`` counts the attempts of the retry budget; a wait on an
        # HTTP 429 refusal of the single-shot request uses its own allowance
        # and leaves both the count and the accounting of the call as they
        # were. Only a discarded attempt of another kind makes the usage of
        # a later reply a lower bound.
        rate_limits = _RateLimitWaits(
            policy.retry_budget, control.rate_limit_replies,
        )
        attempt_discarded = False
        attempt = 0
        while attempt < max(1, policy.retry_budget):
            stopped = control.stopped()
            if stopped is not None:
                return self._control_result(
                    stopped,
                    policy,
                    transcript=(),
                    usage=Usage(),
                    control=control,
                )
            started_iso = datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat(timespec="seconds")
            start_mono = time.monotonic()
            # Set only when a deadline or a stop ends the call on an
            # exception; written to the SDK debug record and read by nothing.
            stop_exception: dict[str, Any] | None = None
            control.request_bound_deadline = None
            try:
                result = self._invoke_once(invocation, policy, control)
            except asyncio.CancelledError as exc:
                if policy.on_cancellation == "raise":
                    raise
                stop_exception = _stop_exception_evidence(exc)
                result = self._control_result(
                    "cancellation",
                    policy,
                    transcript=(),
                    usage=Usage(),
                    message=f"OpenAI-compatible invocation cancelled: {exc}",
                    control=control,
                )
            except BaseException as exc:  # noqa: BLE001
                stopped = control.stopped()
                limit = "call_wall" if stopped == "deadline" else None
                # The client giving up at a single-shot request's own bound
                # ends the call exactly as the wall would: no retry.
                if control.request_bound_expired(exc) and stopped is None:
                    stopped = "deadline"
                    limit = "request_bound"
                if stopped is not None:
                    result = self._control_result(
                        stopped,
                        policy,
                        transcript=(),
                        usage=Usage(),
                        control=control,
                    )
                    self._sdk_sink.dump(
                        invocation=invocation,
                        result=result,
                        started_iso=started_iso,
                        duration_s=time.monotonic() - start_mono,
                        attempt=attempt,
                        finish_reasons=control.finish_reasons,
                        reply_reasoning_tokens=control.reply_reasoning_tokens,
                        stop_exception=_stop_exception_evidence(
                            exc, limit=limit,
                        ),
                        rate_limit_replies=control.rate_limit_replies,
                        retry_exceptions=control.retry_exceptions,
                        **_echo_record_evidence(control, result),
                        read_limit_write_turn=(
                            _read_limit_write_turn_evidence(control)
                        ),
                        **_continuation_count_evidence(control),
                    )
                    return result
                err = self._classify(exc)
                control.provider_error = _provider_error_fields(exc)
                if err is None:
                    self._sdk_sink.dump(
                        invocation=invocation, result=None,
                        started_iso=started_iso,
                        duration_s=time.monotonic() - start_mono,
                        re_raised=True, attempt=attempt,
                    )
                    raise
                # The bound of this attempt's request, if it was sent; a
                # server-error reply of the single-shot request may be
                # bounded, and usage it carries is booked as it is.
                pending = control.take_server_error_bound()
                server_error_status = (
                    _server_error_status(exc, err)
                    if self._toolset is None
                    else None
                )
                reported_usage = (
                    None
                    if server_error_status is None
                    else _reported_error_usage(exc)
                )
                if reported_usage is not None:
                    control.reported_error_usage.append(reported_usage)
                result = self._result_with_evidence(
                    final_message="",
                    transcript=(),
                    usage=Usage(),
                    stop_reason="error",
                    error=err,
                    usage_complete=False,
                    events=control.events,
                )
                # The tool loop waits on its own 429 refusals; one that
                # escaped it may follow served replies and is not waited on.
                if self._toolset is None and _is_rate_limit_refusal(exc, err):
                    delay = rate_limits.next_wait(exc)
                    if (
                        delay is None
                        and not attempt_discarded
                        and control.nothing_unknown()
                    ):
                        # The allowance is spent and every reply of the
                        # request was a 429: nothing was served.
                        control.book_unserved_refusal(rate_limits.refusals)
                        result = self._result_with_evidence(
                            final_message="",
                            transcript=(),
                            usage=Usage(),
                            stop_reason="error",
                            error=err,
                            usage_complete=True,
                            events=control.events,
                        )
                    self._sdk_sink.dump(
                        invocation=invocation, result=result,
                        started_iso=started_iso,
                        duration_s=time.monotonic() - start_mono,
                        attempt=attempt,
                        finish_reasons=control.finish_reasons,
                        reply_reasoning_tokens=control.reply_reasoning_tokens,
                        rate_limit_replies=control.rate_limit_replies,
                        retry_exceptions=control.retry_exceptions,
                        **_echo_record_evidence(control, result),
                    )
                    if delay is None:
                        return result
                    stopped = rate_limits.wait(
                        control, delay, where="single-shot request",
                    )
                    if stopped is not None:
                        return self._control_result(
                            stopped,
                            policy,
                            transcript=(),
                            usage=Usage(),
                            control=control,
                        )
                    continue
                if not err.retriable or attempt + 1 >= policy.retry_budget:
                    self._sdk_sink.dump(
                        invocation=invocation, result=result,
                        started_iso=started_iso,
                        duration_s=time.monotonic() - start_mono,
                        attempt=attempt,
                        finish_reasons=control.finish_reasons,
                        reply_reasoning_tokens=control.reply_reasoning_tokens,
                        rate_limit_replies=control.rate_limit_replies,
                        retry_exceptions=control.retry_exceptions,
                        **_echo_record_evidence(control, result),
                        read_limit_write_turn=(
                            _read_limit_write_turn_evidence(control)
                        ),
                        **_continuation_count_evidence(control),
                    )
                    return result
                _record_retried_transport_error(control, exc, err)
                self._sdk_sink.dump(
                    invocation=invocation, result=result,
                    started_iso=started_iso,
                    duration_s=time.monotonic() - start_mono,
                    attempt=attempt,
                    finish_reasons=control.finish_reasons,
                    reply_reasoning_tokens=control.reply_reasoning_tokens,
                    rate_limit_replies=control.rate_limit_replies,
                    retry_exceptions=control.retry_exceptions,
                    **_echo_record_evidence(control, result),
                    read_limit_write_turn=_read_limit_write_turn_evidence(control),
                    **_continuation_count_evidence(control),
                )
                backoff = min(2 ** attempt, 16) + (time.monotonic() % 1.0)
                logger.info(
                    "OpenAIBackend transient error on attempt %d (%s); "
                    "retrying in %.1fs",
                    attempt + 1, type(exc).__name__, backoff,
                )
                if (
                    server_error_status is not None
                    and reported_usage is None
                    and pending is not None
                ):
                    control.record_server_error(
                        server_error_status,
                        pending,
                        request_key="single_shot",
                        served_segments_before=0,
                    )
                elif self._toolset is None and _transport_loss_eligible(
                    exc, err, pending, control,
                ):
                    # Never a status-less error that escaped a tool loop.
                    control.record_transport_loss(
                        pending,
                        request_key="single_shot",
                        served_segments_before=0,
                    )
                else:
                    control.unbounded_unknowns += 1
                control.record(
                    "retry",
                    name=getattr(err, "kind", type(exc).__name__),
                )
                stopped = control.wait(backoff)
                if stopped is not None:
                    return self._control_result(
                        stopped,
                        policy,
                        transcript=(),
                        usage=Usage(),
                        control=control,
                    )
                attempt_discarded = True
                attempt += 1
                continue
            self._sdk_sink.dump(
                invocation=invocation, result=result,
                started_iso=started_iso,
                duration_s=time.monotonic() - start_mono,
                attempt=attempt,
                finish_reasons=control.finish_reasons,
                reply_reasoning_tokens=control.reply_reasoning_tokens,
                stop_exception=stop_exception,
                rate_limit_replies=control.rate_limit_replies,
                retry_exceptions=control.retry_exceptions,
                **_echo_record_evidence(control, result),
                read_limit_write_turn=_read_limit_write_turn_evidence(control),
                **_continuation_count_evidence(control),
            )
            # Single-shot calls can return a structured retriable error (the
            # empty-completion guard below is the current producer) without
            # raising. Honor the same retry budget as exception-driven
            # failures. Tool loops are excluded: they already retry each HTTP
            # completion in-place to preserve the accumulated conversation,
            # and retrying here would multiply the budget and restart it.
            if (
                self._toolset is None
                and result.error is not None
                and getattr(result.error, "retriable", False)
                and attempt + 1 < policy.retry_budget
            ):
                backoff = min(2 ** attempt, 16) + (time.monotonic() % 1.0)
                logger.info(
                    "OpenAIBackend retriable error in result on attempt "
                    "%d (%s); retrying in %.1fs",
                    attempt + 1,
                    getattr(result.error, "kind", type(result.error).__name__),
                    backoff,
                )
                control.unbounded_unknowns += 1
                control.record(
                    "retry",
                    name=getattr(
                        result.error,
                        "kind",
                        type(result.error).__name__,
                    ),
                )
                stopped = control.wait(backoff)
                if stopped is not None:
                    return self._control_result(
                        stopped,
                        policy,
                        transcript=result.transcript,
                        usage=result.usage,
                        pricing_segments=(
                            ()
                            if result.pricing_evidence is None
                            else result.pricing_evidence.segments
                        ),
                        control=control,
                    )
                attempt_discarded = True
                attempt += 1
                continue
            if not attempt_discarded:
                return result
            if self._toolset is None:
                # Whether the served reply itself was complete, before the
                # discarded attempts make the call incomplete.
                control.served_usage_complete = (
                    result.completeness.token_usage_complete is True
                    and result.completeness.cost_complete is True
                    and result.pricing_evidence is not None
                    and result.pricing_evidence.complete is True
                )
            return _mark_prior_attempts_incomplete(result)
        return self._result_with_evidence(
            final_message="",
            transcript=(),
            usage=Usage(),
            stop_reason="error",
            error=TransportError(
                message="retry loop exhausted with no result",
                retriable=False,
            ),
            usage_complete=False,
            events=control.events,
        )

    def attach_toolset(self, toolset: Any, *, context_budget: int | None = None) -> None:
        """Store a ToolSet so ``invoke()`` exposes it as OpenAI tools.

        ``assay.plan`` / ``assay.implement`` attach the toolset
        out-of-band, then call ``invoke()``; the multi-turn tool loop
        lives inside ``invoke()`` (see ``_invoke_with_tools``). Passing
        ``None`` detaches. ``context_budget`` is a hard per-invocation UTF-8
        byte ceiling on tool results fed back into the provider conversation.
        """
        from .capabilities import validate_toolset_capability

        validate_toolset_capability(self.capability, toolset)
        if context_budget is not None and (
            isinstance(context_budget, bool)
            or not isinstance(context_budget, int)
            or context_budget <= 0
        ):
            raise ValueError("context_budget must be a positive integer")
        self._toolset = toolset
        self._context_budget = context_budget if toolset is not None else None
        if toolset is not None:
            tool_count = "?"
            try:
                tool_count = str(len(toolset.to_openai_tools()))
            except (AttributeError, TypeError):
                pass
            logger.info(
                "OpenAIBackend: attached toolset %r exposing %s OpenAI tool(s)",
                getattr(toolset, "domain", "?"), tool_count,
            )

    def _tool_authority_digest(
        self,
        toolset: Any,
        *,
        context_budget: int | None,
    ) -> str:
        from .tool_authority import (
            APPROVAL_POLICY_PER_CALL_EXACT,
            TOOL_AUTHORITY_BRIDGE_PROTOCOL,
            TOOL_AUTHORITY_BRIDGE_VERSION,
            tool_authority_digest,
        )

        return tool_authority_digest(
            toolset,
            capability=self.capability,
            approval_policy=APPROVAL_POLICY_PER_CALL_EXACT,
            bridge_protocol=TOOL_AUTHORITY_BRIDGE_PROTOCOL,
            bridge_version=TOOL_AUTHORITY_BRIDGE_VERSION,
            context_budget=context_budget,
        )

    def chat_with_tools(
        self,
        invocation: Invocation,
        toolset: Any,
        *,
        cache: Any = None,
        max_rounds: int = 10,
        max_response_tokens: int = 16_000,
        retry_budget: int = 3,
        strict: bool = False,
    ) -> InvocationResult:
        """Direct OpenAI tool-use loop with an explicitly-passed toolset.

        Symmetric with ``ClaudeBackend.chat_with_tools``: drives the
        same multi-turn loop as ``invoke()``-with-attached-toolset, but
        takes the toolset as an argument rather than from a prior
        ``attach_toolset``. Provided so workflows that call
        ``chat_with_tools`` on a routed backend get a real tool loop on
        the OpenAI path instead of a silent fallback.

        ``max_rounds`` is an additional ceiling and can never widen the
        invocation's turn budget. Unsupported cache semantics are rejected
        before transport instead of being silently ignored.
        """
        if invocation.conversation is not None:
            raise NotImplementedError(
                "OpenAIBackend does not support provider conversation "
                "continuity"
            )
        if toolset is None:
            if strict:
                raise NotImplementedError(
                    "OpenAIBackend.chat_with_tools called with no toolset"
                )
            return self.invoke(invocation)
        from .capabilities import validate_toolset_capability

        validate_toolset_capability(self.capability, toolset)
        if cache is not None:
            raise NotImplementedError(
                "OpenAIBackend does not yet support ToolCallCache on the "
                "direct chat_with_tools path"
            )
        if max_rounds <= 0:
            raise ValueError("max_rounds must be positive")
        if max_response_tokens <= 0:
            raise ValueError("max_response_tokens must be positive")
        if retry_budget <= 0:
            raise ValueError("retry_budget must be positive")
        policy = invocation.policy or self._default_policy
        policy = _replace(
            policy,
            retry_budget=min(policy.retry_budget, retry_budget),
        )
        control = _InvocationControl(
            timeout_seconds=policy.timeout_seconds,
            close_event=self._close_event,
        )
        stopped = control.stopped()
        if stopped is not None:
            return self._control_result(
                stopped,
                policy,
                transcript=(),
                usage=Usage(),
                control=control,
            )
        max_turns = min(max(1, invocation.max_turns or 1), max_rounds)
        return self._settle_server_errors(
            self._invoke_with_tools(
                invocation,
                policy,
                toolset,
                max_turns=max_turns,
                max_response_tokens=min(
                    self._max_tokens,
                    max_response_tokens,
                ),
                control=control,
            ),
            control,
        )

    def close(self) -> None:
        """Release any held HTTP client state, retaining failed owners."""
        self._close_event.set()
        with self._client_lock:
            client = self._client
            if client is None:
                return
            close_fn = getattr(client, "close", None)
            if not callable(close_fn):
                raise RuntimeError(
                    "OpenAI HTTP client does not expose callable close; "
                    "transport settlement is unproved"
                )
            # A failed close is not a settlement receipt. Retain this exact
            # client so the workflow can retry provider cleanup.
            close_fn()
            if self._client is client:
                self._client = None

    # ------------------------------------------------------------------
    # Implementation
    # ------------------------------------------------------------------

    def _get_client(self) -> Any:
        with self._client_lock:
            if self._close_event.is_set():
                raise RuntimeError("OpenAIBackend is closed")
            if self._client is not None:
                return self._client
            try:
                import openai
            except ImportError as exc:  # pragma: no cover — install-time
                raise RuntimeError(
                    "OpenAIBackend requires the `openai` package. Install "
                    "via `uv add openai` or `pip install crucible[local]`."
                ) from exc
            self._client = openai.OpenAI(
                base_url=self._base_url,
                api_key=self._api_key,
                # Crucible owns the retry budget and records every attempt.
                # SDK retries would multiply one recorded attempt into three
                # unobservable HTTP requests.
                max_retries=0,
            )
            return self._client

    def _served_model_identity(
        self,
        response: Any,
    ) -> tuple[str | None, IncompleteEvidence | None]:
        """Return and, when configured, admit one exact served model id.

        Generic operator routes retain their historical observe-only behavior.
        Governed routes opt in with ``expected_served_model``; on those routes
        every physical response must report that exact identity before its
        content or tool calls can be admitted.
        """

        raw_model = getattr(response, "model", None)
        served_model = (
            raw_model.strip()
            if isinstance(raw_model, str) and raw_model.strip()
            else None
        )
        expected = self._expected_served_model
        if expected is None:
            return served_model, None
        if (
            type(raw_model) is not str
            or not raw_model
            or raw_model != raw_model.strip()
        ):
            return None, IncompleteEvidence(
                missing=("execution_trace.served_model",),
                message=(
                    "OpenAI-compatible provider response omitted an exact "
                    "served-model identity required by this route"
                ),
                retriable=False,
            )
        if raw_model != expected:
            return raw_model, IncompleteEvidence(
                missing=(
                    "execution_trace.served_model_matches_expected",
                ),
                message=(
                    "OpenAI-compatible provider served a different model "
                    "than this route expected"
                ),
                retriable=False,
            )
        return raw_model, None

    def _invoke_once(
        self,
        invocation: Invocation,
        policy: BackendPolicy,
        control: _InvocationControl,
    ) -> InvocationResult:
        # When a ToolSet is attached, run the multi-turn tool loop so the
        # planner / implementer / defender roles get real tool use on the
        # OpenAI path. Otherwise a single completion (judge / breaker
        # single-shot roles).
        if self._toolset is not None:
            return self._invoke_with_tools(
                invocation, policy, self._toolset,
                max_turns=max(1, invocation.max_turns or 1),
                control=control,
            )

        stopped = control.stopped()
        if stopped is not None:
            return self._control_result(
                stopped,
                policy,
                transcript=(),
                usage=Usage(),
                control=control,
            )
        client = self._get_client()
        messages = [
            {"role": "system", "content": invocation.system},
            {"role": "user", "content": invocation.user},
        ]
        structured_kwargs, omitted_keywords = self._structured_output_request(
            invocation.response_schema
        )
        create_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self._max_tokens,
            # The request's own bound when it is shorter than the wall.
            "timeout": control.bounded_request_timeout(
                _single_shot_request_bound(self._max_tokens)
            ),
            **self._reasoning_kwargs(),
            **structured_kwargs,
        }

        self._record_schema_omissions(control, omitted_keywords)
        control.record("request", name="single_shot")
        control.arm_server_error_bound(
            self.model, create_kwargs, create_kwargs["max_tokens"],
        )
        response = client.chat.completions.create(**create_kwargs)
        control.request_bound_deadline = None
        # Only a normal return clears the bound here; a raised error leaves
        # it for the handler in ``invoke()`` to take.
        control.pending_server_error_bound = None
        control.check_served("single_shot", response)
        in_tokens, out_tokens = _usage_tokens(response)
        usage = self._usage(in_tokens, out_tokens)
        pricing_segments = _pricing_segments(
            _usage_is_complete(response),
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=usage.cost_usd,
        )
        served_model, model_identity_error = self._served_model_identity(
            response
        )
        provider_request_id = _provider_request_id(response)
        control.record(
            "usage",
            name="complete" if _usage_is_complete(response) else "incomplete",
        )
        control.finish_reasons.append(_response_finish_reason(response))
        control.reply_reasoning_tokens.append(_reply_reasoning_tokens(response))
        stopped = control.stopped()
        if stopped is not None:
            return self._control_result(
                stopped,
                policy,
                transcript=(Message(role="user", content=invocation.user),),
                usage=usage,
                pricing_segments=pricing_segments,
                served_model=served_model,
                provider_request_id=provider_request_id,
                control=control,
            )

        if model_identity_error is not None:
            control.record("limit", name="served_model_identity")
            return self._result_with_evidence(
                final_message="",
                transcript=(Message(role="user", content=invocation.user),),
                usage=usage,
                stop_reason=(
                    "missing_model_identity"
                    if served_model is None
                    else "model_mismatch"
                ),
                error=model_identity_error,
                usage_complete=False,
                pricing_segments=pricing_segments,
                served_model=served_model,
                provider_request_id=provider_request_id,
                events=control.events,
            )

        choice = response.choices[0]
        text = _message_text(choice.message)
        finish_reason = choice.finish_reason or "stop"
        # A reply cut at the output limit whose visible length cannot be read
        # (content neither text nor absent, a refusal text, a tool call)
        # keeps no assistant message, so no visible count is derived from it.
        transcript = (
            (Message(role="user", content=invocation.user),)
            if finish_reason == "length"
            and not _visible_length_readable(choice.message)
            else (
                Message(role="user", content=invocation.user),
                Message(role="assistant", content=text),
            )
        )

        if (
            invocation.budget_usd is not None
            and usage.cost_usd > invocation.budget_usd
        ):
            control.record("limit", name="budget_usd")
            return self._result_with_evidence(
                final_message=text,
                transcript=transcript,
                usage=usage,
                stop_reason="budget_exhausted",
                error=BudgetExhausted(
                    spent_usd=usage.cost_usd,
                    limit_usd=invocation.budget_usd,
                    message=(
                        f"Invocation spent ${usage.cost_usd:.4f} exceeding "
                        f"budget ${invocation.budget_usd:.4f}"
                    ),
                ),
                response=response,
                pricing_segments=pricing_segments,
                events=control.events,
            )

        if finish_reason == "length" and policy.on_max_turns == "raise":
            control.record("limit", name="max_turns")
            return self._result_with_evidence(
                final_message=text,
                transcript=transcript,
                usage=usage,
                stop_reason="max_turns",
                error=MaxTurnsExceeded(
                    turns_used=invocation.max_turns,
                    turns_limit=invocation.max_turns,
                    message="server returned finish_reason=length",
                ),
                response=response,
                pricing_segments=pricing_segments,
                events=control.events,
            )

        # Stalled / empty completion guard — mirrors ClaudeBackend /
        # CodexBackend. A clean ``finish_reason=stop`` with empty visible
        # content (kimi-k2.6 et al. can burn the whole token budget on the
        # hidden reasoning block and emit an empty answer) is a
        # content-free stall: returned as-is it looks like success, the
        # retry loop never re-tries it, and downstream JSON-parsing
        # consumers (assay.review / assay.plan) fail the gate on a
        # parse_failure. Convert to a retriable TransportError. This is
        # the non-tool single-shot path only (judge / review / plan); the
        # tool loop is handled in ``_invoke_with_tools``. Not gated on
        # output_tokens — reasoning models legitimately spend tokens on
        # the hidden think block while leaving visible text empty.
        if not text and finish_reason not in ("length",):
            return self._result_with_evidence(
                final_message="",
                transcript=transcript,
                usage=usage,
                stop_reason=finish_reason,
                error=TransportError(
                    http_status=None,
                    message=(
                        f"empty completion (finish_reason={finish_reason}) "
                        "— server returned a clean but content-free message"
                    ),
                    retriable=True,
                ),
                response=response,
                pricing_segments=pricing_segments,
                events=control.events,
            )

        return self._result_with_evidence(
            final_message=text,
            transcript=transcript,
            usage=usage,
            stop_reason="max_turns" if finish_reason == "length" else "end_turn",
            response=response,
            pricing_segments=pricing_segments,
            events=control.events,
        )

    def _settle_server_errors(
        self,
        result: InvocationResult,
        control: _InvocationControl,
    ) -> InvocationResult:
        """Book what server-error replies of the call leave behind.

        Usage a reply carried is booked as it is, and the call stays
        incomplete. Attempts discarded after a server-error reply without
        usage are attached as a typed bound only when the call has no other
        gap, and so is the one attempt of a call lost on the SDK's own send
        failure with no status; their completeness flags stay false. Every
        other result is returned unchanged.
        """

        if control.reported_error_usage:
            result = self._with_reported_error_usage(result, control)
        if not control.server_error_bounds:
            return result
        return self._with_server_error_bounds(result, control)

    def _with_reported_error_usage(
        self,
        result: InvocationResult,
        control: _InvocationControl,
    ) -> InvocationResult:
        reported = list(control.reported_error_usage)
        control.reported_error_usage.clear()
        input_tokens = result.usage.input_tokens
        output_tokens = result.usage.output_tokens
        cost_usd = result.usage.cost_usd
        segments: list[UsagePricingSegment] = []
        for reported_in, reported_out, both_reported in reported:
            reported_cost = compute_cost(
                self.model,
                input_tokens=reported_in,
                output_tokens=reported_out,
            )
            input_tokens += reported_in
            output_tokens += reported_out
            cost_usd += reported_cost
            segments.extend(_pricing_segments(
                both_reported,
                input_tokens=reported_in,
                output_tokens=reported_out,
                cost_usd=reported_cost,
            ))
        served = (
            () if result.pricing_evidence is None
            else result.pricing_evidence.segments
        )
        return _replace(
            result,
            usage=_replace(
                result.usage,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cost_usd=cost_usd,
            ),
            completeness=_replace(
                result.completeness,
                token_usage_complete=False,
                cost_complete=False,
            ),
            pricing_evidence=UsagePricingEvidence(
                segments=(*segments, *served),
                complete=False,
            ),
        )

    def _with_server_error_bounds(
        self,
        result: InvocationResult,
        control: _InvocationControl,
    ) -> InvocationResult:
        attempts = control.server_error_bounds
        completeness = result.completeness
        evidence = result.pricing_evidence
        if (
            control.unbounded_unknowns
            or control.served_usage_complete is not True
            or not all(attempt.recovered for attempt in attempts)
            or completeness.terminal_complete is not True
            or completeness.trace_complete is not True
            or evidence is None
            or evidence.complete is not False
            or result.usage.cost_bounds is not None
        ):
            return result
        if any(attempt.status is None for attempt in attempts) and len(attempts) != 1:
            # An attempt lost with no status is bounded only as the one lost
            # attempt of its call.
            return result
        if completeness.token_usage_complete or completeness.cost_complete:
            logger.error(
                "OpenAIBackend: a call with discarded attempts reads complete; "
                "its server-error bounds are not attached",
            )
            return result
        segments: list[UsageCostBoundSegment] = []
        for index, served in enumerate((*evidence.segments, None)):
            segments.extend(
                UsageCostBoundSegment(
                    input_tokens=0,
                    output_tokens=0,
                    cache_creation_tokens=0,
                    cache_read_tokens=0,
                    lower_bound_usd=0.0,
                    upper_bound_usd=attempt.bound.upper_bound_usd,
                    policy=SERVER_ERROR_BOUND_POLICY,
                )
                for attempt in attempts
                if min(attempt.served_segments_before, len(evidence.segments))
                == index
            )
            if served is not None:
                segments.append(UsageCostBoundSegment(
                    input_tokens=served.input_tokens,
                    output_tokens=served.output_tokens,
                    cache_creation_tokens=served.cache_creation_tokens,
                    cache_read_tokens=served.cache_read_tokens,
                    lower_bound_usd=served.cost_usd,
                    upper_bound_usd=served.cost_usd,
                    policy=EXACT_COST_BOUND_POLICY,
                ))
        bounds = UsageCostBounds(segments=tuple(segments), coverage_complete=True)
        usage = _replace(result.usage, cost_bounds=bounds)
        if not (
            server_error_bounds_shape_valid(usage, bounds)
            and server_error_bounds_replay(result.execution_trace, bounds)
        ):
            logger.error(
                "OpenAIBackend: server-error bounds do not reconcile with the "
                "call's usage or trace; they are not attached",
            )
            return result
        return _replace(result, usage=usage)

    def _settle_call_wall_bound(
        self,
        result: InvocationResult,
        control: _InvocationControl,
    ) -> InvocationResult:
        """Attach the call-wall bound recorded at the wall, as a record only.

        The bound travels as a typed ``UsageCostBounds`` under
        ``CALL_WALL_BOUND_POLICY``: the served replies as exact segments, then
        the unanswered request. Nothing else of the result changes: the call
        stays a non-retriable transport timeout with incomplete accounting,
        and no reader admits the policy. Every other result is returned
        unchanged.
        """

        wall = control.call_wall_bound
        if wall is None:
            return result
        completeness = result.completeness
        evidence = result.pricing_evidence
        error = result.error
        if (
            result.stop_reason != "timeout"
            or type(error) is not TransportError
            or error.retriable is not False
            or error.http_status is not None
            or completeness.terminal_complete is not True
            or completeness.trace_complete is not True
            or completeness.token_usage_complete is not False
            or completeness.cost_complete is not False
            or evidence is None
            or evidence.complete is not False
            or result.usage.cost_bounds is not None
            or not control.nothing_unknown()
            or not UsagePricingEvidence(
                segments=evidence.segments, complete=True,
            ).reconciles(result.usage)
        ):
            logger.error(
                "OpenAIBackend: the call-wall bound does not fit the call's "
                "terminal; it is not attached",
            )
            return result
        segments = tuple(
            UsageCostBoundSegment(
                input_tokens=served.input_tokens,
                output_tokens=served.output_tokens,
                cache_creation_tokens=served.cache_creation_tokens,
                cache_read_tokens=served.cache_read_tokens,
                lower_bound_usd=served.cost_usd,
                upper_bound_usd=served.cost_usd,
                policy=EXACT_COST_BOUND_POLICY,
            )
            for served in evidence.segments
        ) + (
            UsageCostBoundSegment(
                input_tokens=0,
                output_tokens=0,
                cache_creation_tokens=0,
                cache_read_tokens=0,
                lower_bound_usd=0.0,
                upper_bound_usd=wall.upper_bound_usd,
                policy=CALL_WALL_BOUND_POLICY,
            ),
        )
        bounds = UsageCostBounds(segments=segments, coverage_complete=True)
        usage = _replace(result.usage, cost_bounds=bounds)
        refusal = call_wall_bounds_shape_refusal(
            usage, bounds,
        ) or call_wall_bounds_replay_refusal(result.execution_trace, bounds)
        if refusal is not None:
            logger.error(
                "OpenAIBackend: the call-wall bound does not replay against "
                "the call's usage or trace (%s); it is not attached",
                refusal,
            )
            return result
        return _replace(result, usage=usage)

    def _control_result(
        self,
        stopped: str,
        policy: BackendPolicy,
        *,
        transcript: tuple[Message, ...],
        usage: Usage,
        final_message: str = "",
        message: str | None = None,
        pricing_segments: tuple[UsagePricingSegment, ...] = (),
        served_model: str | None = None,
        provider_request_id: str | None = None,
        tool_authority_digest: str | None = None,
        control: _InvocationControl | None = None,
        call_wall_refusal: str | None = "not_in_flight",
        complete_between_requests: bool = False,
    ) -> InvocationResult:
        """Normalize one deadline/cancellation terminal at a safe boundary.

        At the wall, the tool loop's request in flight is recorded at its
        pre-send bound (record only) unless ``call_wall_refusal`` names why
        not; every other caller leaves it at its default.

        ``complete_between_requests`` is passed only by the tool loop, true
        when no request is in flight and nothing of the call is unknown. The
        call is then booked complete, but only at the wall itself; every other
        stop, and every other caller, books it incomplete.
        """

        error, stop_reason = self._control_error(stopped, policy, message=message)
        at_wall = (
            control is not None
            and stopped == "deadline"
            and control.stopped() == "deadline"
        )
        if control is not None and stopped == "deadline":
            # Re-read: the single-shot request's own bound and cancellation
            # are not the wall.
            control.call_wall_refusal = (
                control.book_call_wall_bound(call_wall_refusal)
                if at_wall
                else "not_at_wall"
            )
        if control is not None:
            control.record_stop(stopped)
        return self._result_with_evidence(
            final_message=final_message,
            transcript=transcript,
            usage=usage,
            stop_reason=stop_reason,
            error=error,
            usage_complete=bool(complete_between_requests and at_wall),
            pricing_segments=pricing_segments,
            served_model=served_model,
            provider_request_id=provider_request_id,
            tool_authority_digest=tool_authority_digest,
            events=None if control is None else control.events,
        )

    def _control_error(
        self,
        stopped: str,
        policy: BackendPolicy,
        *,
        message: str | None = None,
    ) -> tuple[TransportError | ExternalCancellation, str]:
        """Build a policy-aware interruption error and stop reason."""

        if stopped == "cancellation":
            detail = message or "OpenAI-compatible backend closed during invocation"
            if policy.on_cancellation == "raise":
                raise asyncio.CancelledError(detail)
            return ExternalCancellation(
                cause="OpenAIBackend.close",
                message=detail,
                retriable=True,
            ), "cancelled"
        if stopped == "deadline":
            return TransportError(
                http_status=None,
                message=(
                    message
                    or "OpenAI-compatible invocation exhausted its cumulative "
                    "wall deadline"
                ),
                retriable=False,
            ), "timeout"
        raise AssertionError(  # pragma: no cover - internal invariant
            f"unknown invocation control state {stopped!r}"
        )

    def _reasoning_kwargs(self) -> dict[str, Any]:
        """Per-call extra kwargs carrying the reasoning-effort signal.

        Empty when no effort configured (the hub then runs its default
        effort). The hub accepts the top-level ``reasoning_effort`` param
        for hosted reasoning models; the nested ``reasoning:`` block is
        rejected as unsupported.
        """
        if self._reasoning_effort:
            return {"reasoning_effort": self._reasoning_effort}
        return {}

    def _structured_output_kwargs(self, response_schema: Any) -> dict[str, Any]:
        """Translate Assay's vendor-neutral schema to OpenAI strict JSON."""

        return self._structured_output_request(response_schema)[0]

    def _structured_output_request(
        self,
        response_schema: Any,
    ) -> tuple[dict[str, Any], tuple[str, ...]]:
        """Return the request kwargs and the keywords left out of the schema.

        A route without ``provider_schema_omit_keywords`` sends an exact copy
        of the schema. With it, the named keywords are left out of the copy
        sent; the caller's schema and its own reply checks are untouched.
        """

        if response_schema is None:
            return {}, ()
        if self._provider_schema_omissions:
            schema, omitted = _schema_without_keywords(
                response_schema,
                self._provider_schema_omissions,
            )
        else:
            schema, omitted = deepcopy(response_schema), ()
        return {
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "assay_structured_response",
                    "strict": True,
                    "schema": schema,
                },
            }
        }, omitted

    @staticmethod
    def _record_schema_omissions(
        control: _InvocationControl,
        omitted: tuple[str, ...],
    ) -> None:
        """Say in the trace that the provider-side schema left keywords out."""

        if omitted:
            control.record(
                "limit",
                name=PROVIDER_SCHEMA_OMISSION_EVENT_PREFIX + ",".join(omitted),
            )

    def _invoke_with_tools(
        self,
        invocation: Invocation,
        policy: BackendPolicy,
        toolset: Any,
        *,
        max_turns: int,
        max_response_tokens: int | None = None,
        control: _InvocationControl,
    ) -> InvocationResult:
        """Multi-turn OpenAI function-calling loop over ``toolset``.

        Each round POSTs the running message list + the toolset's
        OpenAI tool catalog. If the model returns ``tool_calls`` we
        dispatch each through ``toolset.dispatch(name, args)``, append
        the results as ``role=tool`` messages, and iterate. The loop
        ends when the model stops calling tools, on ``finish_reason=
        length``, when ``max_turns`` is hit, or when accumulated cost
        exceeds ``invocation.budget_usd``. Inside
        :func:`output_limit_continuation` a tool-less ``length`` reply instead
        costs one turn while turns and budget remain, until
        ``OUTPUT_LIMIT_CUT_BOUND`` consecutive cut replies.
        """
        tool_authority_digest = self._tool_authority_digest(
            toolset,
            context_budget=(
                self._context_budget
                if toolset is self._toolset
                else None
            ),
        )
        stopped = control.stopped()
        if stopped is not None:
            return self._control_result(
                stopped,
                policy,
                transcript=(),
                usage=Usage(),
                tool_authority_digest=tool_authority_digest,
                control=control,
            )
        # Validate the complete, explicitly classified authority before even
        # constructing an SDK client. Missing or inconsistent ToolSet metadata
        # therefore fails closed before any provider transport can begin.
        client = self._get_client()
        response_token_limit = (
            self._max_tokens
            if max_response_tokens is None
            else min(self._max_tokens, max_response_tokens)
        )
        openai_tools = toolset.to_openai_tools()
        write_names = toolset_write_names(toolset) or set()
        source_edit_names = write_names & _SOURCE_EDIT_TOOL_NAMES
        write_tools = [
            descriptor
            for descriptor in openai_tools
            if descriptor.get("function", {}).get("name") in source_edit_names
        ]
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": invocation.system},
            {"role": "user", "content": invocation.user},
        ]
        transcript: list[Message] = [
            Message(role="user", content=invocation.user),
        ]
        total_in = 0
        total_out = 0
        total_cost_usd = 0.0
        # One segment per provider response that reported its usage, in order.
        pricing_segments: list[UsagePricingSegment] = []
        final_text = ""
        stop_reason = "end_turn"
        # True until the latest source-edit obligation is satisfied.  A later
        # rejected edit re-opens the obligation even if an earlier patch
        # succeeded; otherwise one partial write can mask an unresolved safety
        # rejection and let the model end in prose.
        source_edit_unresolved = bool(write_tools)
        source_edit_failure_recovery_used = False
        length_write_continuation_used = False
        write_only_continuation_pending = False
        # Opt-in (single-call path only): a tool-less reply cut at the output
        # limit costs one turn instead of ending the call, up to
        # OUTPUT_LIMIT_CUT_BOUND consecutive cut replies.
        continue_after_cut = _OUTPUT_LIMIT_CONTINUATION.get()
        consecutive_cut_replies = 0
        # Opt-in (the single call, and a cascade slice's first implementer
        # call): the first denial at the limit of consecutive reads gives the
        # call one write-only turn instead of ending it. ``read_limit_denial``
        # keeps that denial once the turn is granted; a call gets at most one.
        write_turn_at_read_limit = _READ_LIMIT_WRITE_TURN.get()
        # Its first-call form (``before_any_write``): the turn only for a
        # call with no accepted write before the denial; the call's record
        # keeps that state and what the turn did.
        first_call_turn = (
            write_turn_at_read_limit
            if isinstance(write_turn_at_read_limit, ReadLimitWriteTurnRecord)
            else None
        )
        if first_call_turn is not None:
            control.read_limit_write_turn = first_call_turn
        read_limit_denial: ToolDispatchBudgetExceeded | None = None
        read_limit_turn_pending = False
        # Opt-in (a planner draft, inside ``source_limit_closing_reply``): a
        # call denied at the source tool-call limit gets one closing reply.
        closing_opt_in = _source_limit_closing_opt_in(
            write_turn_at_read_limit,
            bool(write_tools),
            invocation.response_schema,
        )
        source_limit_denial: ToolDispatchBudgetExceeded | None = None
        turns_taken = 0
        implementation_phase_announced = False
        # Mutation-capable invocations promise the model a bounded
        # investigation window.  Enforce that boundary in the transport
        # instead of relying on prompt compliance: after the first third of
        # turns, retaining read tools causes every subsequent request to
        # replay an ever-growing body of source results and lets a partial
        # edit reopen unbounded exploration.
        implementation_phase_turn = max(1, (max_turns + 2) // 3)
        loop_exhausted = False
        context_result_bytes = 0
        saw_response = False
        all_usage_complete = True
        # ``all_usage_complete`` but for attempts booked at a server-error
        # bound: every served reply reported its usage and no other attempt
        # was discarded.
        served_usage_complete = True
        control.served_usage_complete = False
        served_model: str | None = None
        provider_request_id: str | None = None
        next_request_phase = "tool"

        def usage_complete_now() -> bool:
            """The result's usage completeness; also notes the served one."""

            control.served_usage_complete = (
                saw_response and served_usage_complete
            )
            return saw_response and all_usage_complete

        def book_reported_usage(reported: tuple[int, int, bool]) -> None:
            """Book usage a server-error reply carried; never bounded."""

            nonlocal all_usage_complete
            nonlocal served_usage_complete
            nonlocal total_cost_usd
            nonlocal total_in
            nonlocal total_out

            input_tokens, output_tokens, both_reported = reported
            cost_usd = compute_cost(
                self.model,
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            )
            total_in += input_tokens
            total_out += output_tokens
            total_cost_usd += cost_usd
            pricing_segments.extend(
                _pricing_segments(
                    both_reported,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cost_usd=cost_usd,
                )
            )
            all_usage_complete = False
            served_usage_complete = False

        def stopped_result(
            stopped: str,
            *,
            call_wall_refusal: str | None = "not_in_flight",
            request_in_flight: bool = False,
        ) -> InvocationResult:
            # No request in flight, at least one reply served, nothing of the
            # call unknown by the rule a spent 429 allowance is booked on, and
            # the last request served with its usage (not a stop during its
            # 429 wait or its backoff): the served replies are the call's
            # whole cost. Only a call ``invoke()`` settles is booked so.
            complete_between_requests = bool(
                not request_in_flight
                and control.call_wall_booking
                and saw_response
                and _nothing_unknown_in_call(
                    all_usage_complete=all_usage_complete,
                    served_usage_complete=served_usage_complete,
                    control=control,
                )
                and _last_request_served_complete(control.events)
            )
            return self._control_result(
                stopped,
                policy,
                transcript=tuple(transcript),
                usage=self._usage(
                    total_in,
                    total_out,
                    cost_usd=total_cost_usd,
                ),
                final_message=final_text,
                pricing_segments=tuple(pricing_segments),
                served_model=served_model,
                provider_request_id=provider_request_id,
                tool_authority_digest=tool_authority_digest,
                control=control,
                call_wall_refusal=call_wall_refusal,
                complete_between_requests=complete_between_requests,
            )

        def in_flight_at_wall_refusal(exc: BaseException) -> str | None:
            """Why the request in flight at the wall is not recorded, or None.

            Only the client giving up on its timeout leaves the request
            unanswered; at least one reply was served; and nothing else of
            the call is unknown, by the rule a spent 429 allowance is booked
            on.
            """

            if not _is_client_timeout(exc):
                return "not_a_client_timeout"
            if not saw_response:
                return "no_served_reply"
            if not _nothing_unknown_in_call(
                all_usage_complete=all_usage_complete,
                served_usage_complete=served_usage_complete,
                control=control,
            ):
                return "unknown_in_call"
            return None

        def read_limit_result(
            denial: ToolDispatchBudgetExceeded,
            turns_used: int,
            *,
            usage_complete: bool | None = None,
        ) -> InvocationResult:
            """The ending of a call stopped at the consecutive-read limit.

            The same result a denied read returns without the opt-in; the
            caller has recorded the limit event once, at the denial. A
            refused closing request after a source-limit denial gives its
            ``usage_complete`` as a failed forced request does.
            """

            return self._result_with_evidence(
                pricing_segments=tuple(pricing_segments),
                final_message=final_text,
                transcript=tuple(transcript),
                usage=self._usage(
                    total_in,
                    total_out,
                    cost_usd=total_cost_usd,
                ),
                stop_reason="tool_budget_exhausted",
                error=MaxTurnsExceeded(
                    turns_used=turns_used,
                    turns_limit=max_turns,
                    message=(
                        "OpenAI tool loop stopped at a terminal dispatch "
                        f"boundary: {denial}"
                    ),
                ),
                usage_complete=(
                    usage_complete_now()
                    if usage_complete is None
                    else usage_complete
                ),
                served_model=served_model,
                provider_request_id=provider_request_id,
                events=control.events,
                tool_authority_digest=tool_authority_digest,
            )

        def retain_forced_evidence(
            outcome: _ForcedFinalOutcome | None,
            error: ClassifiedError | None,
        ) -> None:
            """Retain what one detached finalization physically consumed."""

            nonlocal all_usage_complete
            nonlocal provider_request_id
            nonlocal served_model
            nonlocal served_usage_complete
            nonlocal total_cost_usd
            nonlocal total_in
            nonlocal total_out

            # Usage a server-error reply of the finalization carried.
            while control.reported_error_usage:
                book_reported_usage(control.reported_error_usage.pop(0))
            if outcome is None:
                # A classified failure can occur after the provider accepted
                # and billed the request but before its response envelope
                # reached Crucible. The prior aggregate is then only a known
                # lower bound. A budget skip returns neither outcome nor error
                # and therefore does not poison evidence.
                if error is not None:
                    all_usage_complete = False
                    served_usage_complete = False
                return
            # The finalization is one more provider response: the aggregate
            # stays complete only if its reply reported its usage and no
            # attempt of it was discarded.
            all_usage_complete = (
                all_usage_complete
                and outcome.usage_complete
                and not outcome.retried
            )
            served_usage_complete = (
                served_usage_complete and outcome.usage_complete
            )
            outcome_cost_usd = compute_cost(
                self.model,
                input_tokens=outcome.input_tokens,
                output_tokens=outcome.output_tokens,
            )
            total_in += outcome.input_tokens
            total_out += outcome.output_tokens
            total_cost_usd += outcome_cost_usd
            pricing_segments.extend(
                _pricing_segments(
                    outcome.usage_complete,
                    input_tokens=outcome.input_tokens,
                    output_tokens=outcome.output_tokens,
                    cost_usd=outcome_cost_usd,
                )
            )
            if (
                self._expected_served_model is not None
                or outcome.served_model is not None
            ):
                served_model = outcome.served_model
            if (
                self._expected_served_model is not None
                or outcome.provider_request_id is not None
            ):
                provider_request_id = outcome.provider_request_id

        def spent_allowance_refusals(
            outcome: _ForcedFinalOutcome | None,
            error: ClassifiedError | None,
        ) -> int:
            """The 429 replies of a no-tools request whose allowance was spent
            with nothing else of the call unknown (its request is then a typed
            zero), else 0. Read before ``retain_forced_evidence``."""

            return (
                control.finalization_unserved_refusals
                if outcome is None
                and error is not None
                and _nothing_unknown_in_call(
                    all_usage_complete=all_usage_complete,
                    served_usage_complete=served_usage_complete,
                    control=control,
                )
                else 0
            )

        for turn in range(max_turns + 1):
            stopped = control.stopped()
            if stopped is not None:
                return stopped_result(stopped)
            if turn == max_turns and not write_only_continuation_pending:
                loop_exhausted = True
                break
            turns_taken = min(turn + 1, max_turns)
            # A generic no-tools finalization can summarize an analytical
            # answer, but it cannot rescue an implementation that spent every
            # turn reading. Reserve the final in-budget tool turn for scoped
            # mutators when the role has not completed a write yet. Read-only
            # roles retain the historical all-tools loop and detached final
            # answer below.
            write_only_continuation_turn = write_only_continuation_pending
            write_only_continuation_pending = False
            # The opted-in write-only turn at the read limit (or its single
            # rejected-write or cut-reply recovery); also a write-only
            # continuation turn.
            read_limit_turn = read_limit_turn_pending
            read_limit_turn_pending = False
            read_limit_denied_in_reply = False
            read_limit_reply_wrote = False
            turn_source_edit_calls = 0
            request_phase = next_request_phase
            next_request_phase = "tool"
            require_tool_call = write_only_continuation_turn
            turn_tools = (
                write_tools if write_only_continuation_turn else openai_tools
            )
            implementation_phase_active = bool(
                write_tools
                and turn >= implementation_phase_turn
            )
            if (
                implementation_phase_active
                and not write_only_continuation_turn
            ):
                request_phase = "implementation_phase"
                turn_tools = write_tools
                # Once the latest edit obligation is satisfied, keep the
                # scoped write catalog but allow the model either to make
                # additional edits or to end. Until then, prose cannot consume
                # the implementation phase.
                require_tool_call = source_edit_unresolved
                if not implementation_phase_announced:
                    messages.append({
                        "role": "user",
                        "content": (
                            "Implementation phase: the bounded investigation "
                            "window is complete. Available tools are now "
                            "limited to scoped source edits. Apply the "
                            "requested implementation now; do not request "
                            "additional reads or test runs. You may make "
                            "multiple targeted edits, then return a concise "
                            "final answer. Deterministic workflow verification "
                            "will run afterward."
                        ),
                    })
                    implementation_phase_announced = True
            if (
                not write_only_continuation_turn
                and turn == max_turns - 1
                and write_tools
                and source_edit_unresolved
            ):
                request_phase = "final_write"
                turn_tools = write_tools
                require_tool_call = True
                messages.append({
                    "role": "user",
                    "content": (
                        "Final implementation turn: investigation is over. "
                        "Use one of the available scoped write tools NOW to "
                        "apply your best targeted source edit. Do not request "
                        "another read or test run; the workflow will verify "
                        "the resulting diff after this turn."
                    ),
                })
            # Per-completion transport retry — IN-PLACE so the conversation
            # context is never reset. For OpenAI the conversation IS the
            # client-side ``messages`` list (system + user + every prior
            # turn's assistant/tool messages); a transport blip on round N's
            # create() must NOT unwind to invoke() and restart the whole
            # loop with a fresh ``messages`` (which would discard rounds
            # 0..N-1 of exploration + tool results). Instead we re-issue the
            # SAME create() with the SAME messages, so the model continues
            # from full context. Only a non-retriable error, or exhausting
            # the budget, returns — carrying accumulated usage so cost
            # rollups stay accurate. Mirrors chat_with_tools' inner retry.
            response = None
            request_kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "tools": turn_tools,
                "max_tokens": response_token_limit,
                "timeout": control.request_timeout(),
                **self._reasoning_kwargs(),
            }
            if require_tool_call:
                # These turns expose only scoped source mutators. Requiring a
                # tool call prevents a write-only completion from ending in
                # planning prose without changing the workspace.
                request_kwargs["tool_choice"] = "required"
            # A wait on an HTTP 429 refusal uses the request's own allowance:
            # it neither spends an attempt nor marks the usage incomplete,
            # because the provider refused the request before serving it.
            rate_limits = _RateLimitWaits(
                policy.retry_budget, control.rate_limit_replies,
            )
            request_key = control.new_request_key()
            attempt = 1
            request_number = 0
            while attempt <= max(1, policy.retry_budget):
                # The wall, or the spent bound of this request's attempts.
                stopped = control.stopped() or control.request_bound_stopped()
                if stopped is not None:
                    return stopped_result(stopped)
                request_kwargs["timeout"] = control.request_timeout()
                request_number += 1
                request_name = (
                    f"{request_phase}_round_{turn + 1}_attempt_"
                    f"{request_number}"
                )
                control.record("request", name=request_name)
                control.arm_server_error_bound(
                    self.model, request_kwargs, request_kwargs["max_tokens"],
                )
                try:
                    response = client.chat.completions.create(**request_kwargs)
                    control.request_served()
                    control.pending_server_error_bound = None
                    break
                except BaseException as exc:  # noqa: BLE001
                    stopped = control.stopped()
                    # The client giving up at the request bound of a call
                    # that runs to its role's wall ends the call as the wall
                    # would: an unanswered request is not retried.
                    if stopped is None and control.request_bound_expired(exc):
                        stopped = "deadline"
                    if stopped is not None:
                        # The only exit with a request in flight.
                        return stopped_result(
                            stopped,
                            call_wall_refusal=in_flight_at_wall_refusal(exc),
                            request_in_flight=True,
                        )
                    err = self._classify(exc)
                    control.provider_error = _provider_error_fields(exc)
                    if err is None:
                        raise
                    pending = control.take_server_error_bound()
                    server_error_status = _server_error_status(exc, err)
                    reported_usage = (
                        None
                        if server_error_status is None
                        else _reported_error_usage(exc)
                    )
                    if reported_usage is not None:
                        book_reported_usage(reported_usage)
                    refused = _is_rate_limit_refusal(exc, err)
                    delay = rate_limits.next_wait(exc) if refused else None
                    if delay is not None:
                        stopped = rate_limits.wait(
                            control,
                            delay,
                            where=f"turn {turn} request {request_number}",
                        )
                        if stopped is not None:
                            return stopped_result(stopped)
                        continue
                    if (
                        not refused
                        and getattr(err, "retriable", False)
                        and attempt < policy.retry_budget
                    ):
                        # A transport fault can occur after the provider has
                        # accepted/billed the request but before usage reaches
                        # us. The successful retry cannot make that discarded
                        # attempt's token/cost evidence complete.
                        all_usage_complete = False
                        backoff = min(2 ** (attempt - 1), 16) + (time.monotonic() % 1.0)
                        logger.info(
                            "OpenAIBackend transient error on turn %d attempt "
                            "%d (%s); retrying in %.1fs — conversation "
                            "preserved (%d messages, no restart)",
                            turn, attempt,
                            getattr(err, "kind", type(exc).__name__),
                            backoff, len(messages),
                        )
                        if (
                            server_error_status is not None
                            and reported_usage is None
                            and pending is not None
                        ):
                            control.record_server_error(
                                server_error_status,
                                pending,
                                request_key=request_key,
                                served_segments_before=len(pricing_segments),
                            )
                        elif _transport_loss_eligible(exc, err, pending, control):
                            control.record_transport_loss(
                                pending,
                                request_key=request_key,
                                served_segments_before=len(pricing_segments),
                            )
                        else:
                            served_usage_complete = False
                        _record_retried_transport_error(control, exc, err)
                        control.record(
                            "retry",
                            name=getattr(err, "kind", type(exc).__name__),
                        )
                        stopped = control.wait(backoff)
                        if stopped is not None:
                            return stopped_result(stopped)
                        attempt += 1
                        continue
                    # A spent 429 allowance books the refused request as a
                    # typed zero when nothing else of the call is unknown.
                    unserved = refused and _nothing_unknown_in_call(
                        all_usage_complete=all_usage_complete,
                        served_usage_complete=served_usage_complete,
                        control=control,
                    )
                    if unserved:
                        control.book_unserved_refusal(rate_limits.refusals)
                    return self._result_with_evidence(
                        pricing_segments=tuple(pricing_segments),
                        final_message=final_text,
                        transcript=tuple(transcript),
                        usage=self._usage(
                            total_in,
                            total_out,
                            cost_usd=total_cost_usd,
                        ),
                        stop_reason="error",
                        error=err,
                        usage_complete=unserved,
                        served_model=served_model,
                        provider_request_id=provider_request_id,
                        events=control.events,
                        tool_authority_digest=tool_authority_digest,
                    )
            saw_response = True
            control.check_served(request_key, response)
            all_usage_complete = (
                all_usage_complete and _usage_is_complete(response)
            )
            served_usage_complete = (
                served_usage_complete and _usage_is_complete(response)
            )
            observed_served_model, model_identity_error = (
                self._served_model_identity(response)
            )
            if (
                self._expected_served_model is not None
                or observed_served_model is not None
            ):
                served_model = observed_served_model
            observed_request_id = _provider_request_id(response)
            if (
                self._expected_served_model is not None
                or observed_request_id is not None
            ):
                provider_request_id = observed_request_id
            in_tok, out_tok = _usage_tokens(response)
            response_cost_usd = compute_cost(
                self.model,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )
            total_in += in_tok
            total_out += out_tok
            total_cost_usd += response_cost_usd
            pricing_segments.extend(
                _pricing_segments(
                    _usage_is_complete(response),
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=response_cost_usd,
                )
            )
            control.record(
                "usage",
                name=(
                    "complete"
                    if _usage_is_complete(response)
                    else "incomplete"
                ),
            )
            control.finish_reasons.append(_response_finish_reason(response))
            control.reply_reasoning_tokens.append(
                _reply_reasoning_tokens(response)
            )
            stopped = control.stopped()
            if stopped is not None:
                return stopped_result(stopped)
            if model_identity_error is not None:
                # Account for the billed response, but admit neither its
                # content nor its tool calls when the configured route's
                # exact physical model identity is unproved.
                control.record("limit", name="served_model_identity")
                return self._result_with_evidence(
                    pricing_segments=tuple(pricing_segments),
                    final_message=final_text,
                    transcript=tuple(transcript),
                    usage=self._usage(
                        total_in,
                        total_out,
                        cost_usd=total_cost_usd,
                    ),
                    stop_reason=(
                        "missing_model_identity"
                        if served_model is None
                        else "model_mismatch"
                    ),
                    error=model_identity_error,
                    usage_complete=False,
                    served_model=served_model,
                    provider_request_id=provider_request_id,
                    events=control.events,
                    tool_authority_digest=tool_authority_digest,
                )

            choice = response.choices[0]
            msg = choice.message
            finish_reason = choice.finish_reason or "stop"
            text = msg.content or ""
            if text:
                final_text = text
                transcript.append(Message(role="assistant", content=text))

            tool_calls = getattr(msg, "tool_calls", None) or []
            consecutive_cut_replies = (
                consecutive_cut_replies + 1
                if finish_reason == "length" and not tool_calls
                else 0
            )
            if not tool_calls:
                if read_limit_turn:
                    assert read_limit_denial is not None
                    if first_call_turn is not None and finish_reason == "length":
                        first_call_turn.reply_cut = True
                    if (
                        finish_reason == "length"
                        and not source_edit_failure_recovery_used
                        and not length_write_continuation_used
                        and turn < max_turns - 1
                        and (
                            invocation.budget_usd is None
                            or total_cost_usd < invocation.budget_usd
                        )
                    ):
                        # The write-only turn's reply was cut at the output
                        # limit: the one write-only request that follows a
                        # cut, with reads still refused. It spends both
                        # one-use recovery allowances, so it is the call's
                        # only one; its own no-write endings end the call
                        # below.
                        messages.append(_assistant_text_message(msg, text))
                        messages.append({
                            "role": "user",
                            "content": _LENGTH_WRITE_COMPLETION_NUDGE,
                        })
                        source_edit_failure_recovery_used = True
                        length_write_continuation_used = True
                        write_only_continuation_pending = True
                        read_limit_turn_pending = True
                        next_request_phase = "read_limit_length_recovery"
                        if first_call_turn is not None:
                            first_call_turn.cut_recovery_used = True
                        stop_reason = "max_turns"
                        continue
                    # The write-only turn at the read limit made no write: the
                    # call ends as it would have at the denial.
                    if first_call_turn is not None:
                        first_call_turn.went_on = "ended_at_read_limit"
                    return read_limit_result(read_limit_denial, turn + 1)
                if require_tool_call:
                    # Some compatible gateways ignore ``tool_choice=required``.
                    # Preserve their prose for causal context, but do not
                    # report a successful end turn while a write obligation is
                    # unresolved. Normal implementation-phase turns may try
                    # again within the existing budget; the last/special turn
                    # receives at most one bounded write-only recovery.
                    messages.append(_assistant_text_message(msg, text))
                    running = total_cost_usd
                    if (
                        invocation.budget_usd is not None
                        and running >= invocation.budget_usd
                    ):
                        stop_reason = "budget_exhausted"
                        control.record("limit", name="budget_usd")
                        logger.info(
                            "OpenAIBackend required-write retry skipped at "
                            "budget cap $%.4f >= $%.4f on turn %d",
                            running,
                            invocation.budget_usd,
                            turn,
                        )
                        break
                    if (
                        not write_only_continuation_turn
                        and turn < max_turns - 1
                    ):
                        messages.append({
                            "role": "user",
                            "content": (
                                "A scoped source edit is still required. The "
                                "previous response did not call an available "
                                "write tool. Use one of the currently exposed "
                                "source-edit tools now; do not return prose or "
                                "request another read."
                            ),
                        })
                        next_request_phase = "required_write_nudge"
                        stop_reason = "max_turns"
                        continue
                    if not source_edit_failure_recovery_used:
                        messages.append({
                            "role": "user",
                            "content": (
                                "Bounded source-edit recovery: the required "
                                "write tool was not called. Use one available "
                                "scoped write tool NOW. Do not read, test, or "
                                "return planning prose."
                            ),
                        })
                        source_edit_failure_recovery_used = True
                        write_only_continuation_pending = True
                        next_request_phase = "write_recovery"
                        stop_reason = "max_turns"
                        continue
                    stop_reason = "max_turns"
                    break
                if (
                    finish_reason == "length"
                    and write_tools
                    and source_edit_unresolved
                    and not length_write_continuation_used
                    and turn < max_turns - 1
                ):
                    running = total_cost_usd
                    if (
                        invocation.budget_usd is not None
                        and running >= invocation.budget_usd
                    ):
                        stop_reason = "budget_exhausted"
                        control.record("limit", name="budget_usd")
                        logger.info(
                            "OpenAIBackend early-length write continuation "
                            "skipped at budget cap $%.4f >= $%.4f on turn %d",
                            running,
                            invocation.budget_usd,
                            turn,
                        )
                        break
                    # Continue the exact client-side conversation. The partial
                    # assistant text is retained before the workflow-owned
                    # nudge, and every prior assistant tool_call/tool result
                    # remains in ``messages`` with its original tool_call_id.
                    messages.append(_assistant_text_message(msg, text))
                    messages.append({
                        "role": "user",
                        "content": _LENGTH_WRITE_COMPLETION_NUDGE,
                    })
                    length_write_continuation_used = True
                    write_only_continuation_pending = True
                    next_request_phase = "length_write_recovery"
                    stop_reason = "max_turns"
                    continue
                if (
                    continue_after_cut
                    and finish_reason == "length"
                    and consecutive_cut_replies < OUTPUT_LIMIT_CUT_BOUND
                    and turn < max_turns - 1
                ):
                    if (
                        invocation.budget_usd is not None
                        and total_cost_usd >= invocation.budget_usd
                    ):
                        stop_reason = "budget_exhausted"
                        control.record("limit", name="budget_usd")
                        logger.info(
                            "OpenAIBackend output-limit continuation skipped "
                            "at budget cap $%.4f >= $%.4f on turn %d",
                            total_cost_usd,
                            invocation.budget_usd,
                            turn,
                        )
                        break
                    # Opted in: the cut reply costs this turn and the call
                    # goes on in the same conversation with all its tools.
                    control.output_limit_continuation_requests += 1
                    messages.append(_assistant_text_message(msg, text))
                    messages.append({
                        "role": "user",
                        "content": _OUTPUT_LIMIT_CONTINUATION_NUDGE,
                    })
                    next_request_phase = "output_limit_continuation"
                    stop_reason = "max_turns"
                    continue
                if write_only_continuation_turn:
                    # The sole same-context completion did not write. Keep the
                    # causal max-turn signal so a workflow may use its own
                    # bounded, journaled fallback rather than treating model
                    # prose as a completed implementation.
                    stop_reason = "max_turns"
                    break
                stop_reason = (
                    "max_turns" if finish_reason == "length" else "end_turn"
                )
                # Some OpenAI-compatible gateways (notably NVIDIA GLM-5.2)
                # suppress tool calls when ``tools`` and a strict
                # ``response_format`` are sent together.  Tool-enabled turns
                # therefore run without the response schema.  Once exploration
                # ends naturally, make one no-tools completion that turns the
                # draft into the schema-constrained final response (an
                # opted-in planner draft whose check hands back a text to
                # keep, the text as written or the body of its one whole json
                # fence, skips it).
                if invocation.response_schema is not None:
                    draft_opt_in = _PLANNER_DRAFT_FINALIZATION.get()
                    kept = (
                        _draft_accepts(draft_opt_in, text)
                        if draft_opt_in is not None
                        and stop_reason == "end_turn"
                        and text
                        else None
                    )
                    if kept is not None:
                        # An opted-in planner draft ended with text its own
                        # decoder accepts; the answer is the text it keeps.
                        final_text = kept
                        break
                    final_messages = messages + [
                        _assistant_text_message(msg, text),
                    ]
                    forced, final_error = self._force_final_answer(
                        client,
                        final_messages,
                        policy,
                        total_cost_usd,
                        budget_usd=invocation.budget_usd,
                        response_schema=invocation.response_schema,
                        max_response_tokens=response_token_limit,
                        served_segments_before=len(pricing_segments),
                        nudge=_FORCED_AFTER_LOOP_NUDGE,
                        control=control,
                    )
                    # A spent 429 allowance of the finalization, with nothing
                    # else of the call unknown: its request is a typed zero.
                    unserved_refusals = spent_allowance_refusals(
                        forced, final_error,
                    )
                    retain_forced_evidence(forced, final_error)
                    if draft_opt_in is not None:
                        _record_forced_draft(
                            draft_opt_in,
                            text,
                            forced.text if forced is not None else None,
                        )
                    if final_error is not None:
                        stopped = control.stopped()
                        if stopped is not None:
                            return stopped_result(stopped)
                        if unserved_refusals:
                            control.book_unserved_refusal(unserved_refusals)
                        return self._result_with_evidence(
                            pricing_segments=tuple(pricing_segments),
                            final_message=final_text,
                            transcript=tuple(transcript),
                            usage=self._usage(
                                total_in,
                                total_out,
                                cost_usd=total_cost_usd,
                            ),
                            stop_reason="error",
                            error=final_error,
                            usage_complete=bool(unserved_refusals),
                            served_model=served_model,
                            provider_request_id=provider_request_id,
                            events=control.events,
                            tool_authority_digest=tool_authority_digest,
                        )
                    if forced is not None:
                        if forced.model_identity_error is not None:
                            control.record(
                                "limit", name="served_model_identity"
                            )
                            return self._result_with_evidence(
                                pricing_segments=tuple(pricing_segments),
                                final_message="",
                                transcript=tuple(transcript),
                                usage=self._usage(
                                    total_in,
                                    total_out,
                                    cost_usd=total_cost_usd,
                                ),
                                stop_reason=(
                                    "missing_model_identity"
                                    if forced.served_model is None
                                    else "model_mismatch"
                                ),
                                error=forced.model_identity_error,
                                usage_complete=False,
                                served_model=forced.served_model,
                                provider_request_id=provider_request_id,
                                events=control.events,
                                tool_authority_digest=tool_authority_digest,
                            )
                        if forced.text:
                            final_text = forced.text
                            transcript.append(Message(
                                role="assistant", content=forced.text,
                            ))
                    if finish_reason == "length" and draft_opt_in is not None:
                        # An opted-in planner draft whose reply was cut and
                        # whose forced reply finished keeps that reply, if its
                        # check accepts it, as its answer; a refusal its check
                        # names is asked once more, below.
                        offered = (
                            invocation.budget_usd is None
                            or total_cost_usd <= invocation.budget_usd
                        ) and _offered_after_cut(draft_opt_in, forced)
                        _record_cut_draft(draft_opt_in, forced, offered)
                        verdict = (
                            _draft_verdict_after_cut(draft_opt_in, forced)
                            if offered and forced is not None
                            else False
                        )
                        if verdict is True:
                            stop_reason = "end_turn"
                        elif (
                            isinstance(verdict, PlannerDraftRefusal)
                            and forced is not None
                        ):
                            reask_nudge = _reask_nudge(verdict)
                            stopped = control.stopped()
                            reask_input = (
                                forced.input_tokens + forced.output_tokens
                                + len(reask_nudge) + _REASK_INPUT_OVERHEAD_TOKENS
                            )
                            if stopped is not None:
                                # Nothing is sent; the draft ends as before.
                                _draft_keeps_after_reask(
                                    draft_opt_in, f"not_sent_{stopped}", None, None,
                                )
                            elif invocation.budget_usd is not None and compute_cost(
                                self.model,
                                input_tokens=reask_input,
                                output_tokens=response_token_limit,
                            ) > invocation.budget_usd - total_cost_usd:
                                # A full-size reply would not fit what is
                                # left: nothing is sent.
                                _draft_keeps_after_reask(
                                    draft_opt_in, "not_sent_budget", None, None,
                                )
                            else:
                                try:
                                    reask, reask_error = self._force_final_answer(
                                        client,
                                        final_messages + [
                                            {
                                                "role": "user",
                                                "content": _FORCED_AFTER_LOOP_NUDGE,
                                            },
                                            # The forced reply, with any
                                            # reasoning it carried.
                                            _assistant_text_message(
                                                forced, forced.text
                                            ),
                                        ],
                                        policy,
                                        total_cost_usd,
                                        budget_usd=invocation.budget_usd,
                                        response_schema=invocation.response_schema,
                                        max_response_tokens=response_token_limit,
                                        served_segments_before=len(pricing_segments),
                                        nudge=reask_nudge,
                                        control=control,
                                        request_label="planner_draft_reask",
                                    )
                                except BaseException:
                                    _draft_keeps_after_reask(
                                        draft_opt_in, "raised", None, None,
                                    )
                                    raise
                                reask_unserved = spent_allowance_refusals(
                                    reask, reask_error,
                                )
                                retain_forced_evidence(reask, reask_error)
                                # As the forced call's: a fault, a stop or a
                                # substituted model ends the call, and a spent
                                # 429 allowance with nothing else unknown is
                                # booked complete, the re-ask a typed zero.
                                identity = (
                                    reask.model_identity_error
                                    if reask is not None and reask_error is None
                                    else None
                                )
                                if reask_error is not None or identity is not None:
                                    stopped = (
                                        control.stopped() if identity is None
                                        else None
                                    )
                                    _draft_keeps_after_reask(
                                        draft_opt_in,
                                        "identity_rejected" if identity is not None
                                        else "stopped" if stopped is not None
                                        else "http_429_unserved" if reask_unserved
                                        else "transport_error",
                                        None,
                                        None,
                                    )
                                    if stopped is not None:
                                        return stopped_result(stopped)
                                    if identity is not None:
                                        control.record(
                                            "limit", name="served_model_identity"
                                        )
                                    if reask_unserved:
                                        control.book_unserved_refusal(reask_unserved)
                                    reask_model = (
                                        reask.served_model
                                        if identity is not None and reask is not None
                                        else served_model
                                    )
                                    return self._result_with_evidence(
                                        pricing_segments=tuple(pricing_segments),
                                        final_message=(
                                            final_text if identity is None else ""
                                        ),
                                        transcript=tuple(transcript),
                                        usage=self._usage(
                                            total_in,
                                            total_out,
                                            cost_usd=total_cost_usd,
                                        ),
                                        stop_reason=(
                                            "error" if identity is None
                                            else "missing_model_identity"
                                            if reask_model is None
                                            else "model_mismatch"
                                        ),
                                        error=reask_error or identity,
                                        usage_complete=bool(reask_unserved),
                                        served_model=reask_model,
                                        provider_request_id=provider_request_id,
                                        events=control.events,
                                        tool_authority_digest=tool_authority_digest,
                                    )
                                if reask is None:
                                    _draft_keeps_after_reask(
                                        draft_opt_in, "not_sent_budget", None, None,
                                    )
                                else:
                                    if reask.text:
                                        # The re-ask's text as written: never
                                        # joined to an earlier text.
                                        final_text = reask.text
                                        transcript.append(Message(
                                            role="assistant", content=reask.text,
                                        ))
                                    if (
                                        _draft_keeps_after_reask(
                                            draft_opt_in,
                                            "replied",
                                            reask.text,
                                            reask.finish_reason,
                                        )
                                        and _offered_after_cut(draft_opt_in, reask)
                                        and (
                                            invocation.budget_usd is None
                                            or total_cost_usd
                                            <= invocation.budget_usd
                                        )
                                    ):
                                        stop_reason = "end_turn"
                break

            # Parse each call's arguments once, before the echo: the echo
            # and the dispatch below read this one parse, and each tool is
            # handed exactly what the lenient parse gave before.
            parsed_arguments = [
                _parse_tool_arguments(tc.function.arguments)
                for tc in tool_calls
            ]
            declared_parameters = _declared_parameters(turn_tools)
            echoed_arguments: list[str] = []
            for tc, parsed in zip(tool_calls, parsed_arguments, strict=True):
                echo, facts = _tool_call_echo(
                    tc.function.name, parsed, declared_parameters,
                )
                echoed_arguments.append(echo)
                control.tool_call_arguments.append(facts)
            # Echo the assistant's tool-call turn so the follow-up tool
            # messages reference valid tool_call_ids; each call's arguments
            # go back as their canonical echo, computed once.
            messages.append(
                _assistant_tool_call_message(msg, tool_calls, echoed_arguments)
            )
            allowed_tool_names = {
                descriptor.get("function", {}).get("name")
                for descriptor in turn_tools
            }

            for tc, parsed in zip(tool_calls, parsed_arguments, strict=True):
                stopped = control.stopped()
                if stopped is not None:
                    return stopped_result(stopped)
                name = tc.function.name
                control.record(
                    "tool_call",
                    name=name,
                    parent_id=request_name,
                    child_id=tc.id,
                )
                if parsed.raised is not None:
                    # Where the lenient parse has always raised.
                    raise parsed.raised
                args = parsed.value
                if source_limit_denial is not None:
                    # Opted in, after the denial at the source tool-call
                    # limit: no later call of the reply is dispatched.
                    result_str = _SOURCE_LIMIT_DENIED_CALL
                elif name not in allowed_tool_names:
                    # Descriptor filtering is not an authorization boundary:
                    # compatible gateways can emit a stale or hallucinated
                    # function name. Enforce the per-turn catalog before
                    # dispatch so read tools cannot cross into write phase.
                    result_str = (
                        f"ERROR tool {name!r} is unavailable in the current "
                        "workflow phase; use one of the exposed tools"
                    )
                elif read_limit_denied_in_reply and name not in write_names:
                    # After the granted denial the rest of the reply runs:
                    # its reads are refused, its writes are dispatched.
                    result_str = _READ_LIMIT_DENIED_READ
                else:
                    try:
                        result_str = toolset.dispatch(name, args)
                    except ToolDispatchBudgetExceeded as exc:
                        control.record(
                            "limit",
                            name="tool_dispatch_budget",
                        )
                        if (
                            closing_opt_in is not None
                            and getattr(exc, "at_source_call_limit", False)
                            is True
                        ):
                            # Opted in: the denied call is not dispatched and
                            # the reply's closing request follows its results.
                            source_limit_denial = exc
                            result_str = _SOURCE_LIMIT_DENIED_CALL
                        elif not (
                            write_turn_at_read_limit
                            and read_limit_denial is None
                            and (
                                first_call_turn is None
                                or not (
                                    first_call_turn.call_wrote
                                    or first_call_turn.given
                                )
                            )
                            and write_tools
                            and not write_only_continuation_turn
                            and turn < max_turns - 1
                            and (
                                invocation.budget_usd is None
                                or total_cost_usd < invocation.budget_usd
                            )
                        ):
                            return read_limit_result(exc, turn + 1)
                        else:
                            read_limit_denial = exc
                            read_limit_denied_in_reply = True
                            if first_call_turn is not None:
                                first_call_turn.given = True
                                first_call_turn.denied_at_turn = turn + 1
                            result_str = _READ_LIMIT_DENIED_READ
                    except TerminalToolDispatchError as exc:
                        mutation_indeterminate = isinstance(
                            exc,
                            ToolMutationIndeterminate,
                        )
                        budget_exhausted = isinstance(
                            exc,
                            ToolDispatchBudgetExceeded,
                        )
                        if budget_exhausted:
                            control.record(
                                "limit",
                                name="tool_dispatch_budget",
                            )
                        return self._result_with_evidence(
                            pricing_segments=tuple(pricing_segments),
                            final_message=final_text,
                            transcript=tuple(transcript),
                            usage=self._usage(
                                total_in,
                                total_out,
                                cost_usd=total_cost_usd,
                            ),
                            stop_reason=(
                                "tool_mutation_indeterminate"
                                if mutation_indeterminate
                                else (
                                    "tool_budget_exhausted"
                                    if budget_exhausted
                                    else "tool_dispatch_terminal"
                                )
                            ),
                            error=(
                                MaxTurnsExceeded(
                                    turns_used=turn + 1,
                                    turns_limit=max_turns,
                                    message=(
                                        "OpenAI tool loop stopped at a "
                                        f"terminal dispatch boundary: {exc}"
                                    ),
                                )
                                if budget_exhausted
                                else TransportError(
                                    http_status=None,
                                    message=(
                                        "OpenAI tool loop terminated at a "
                                        "workflow-owned dispatch boundary: "
                                        f"{exc}"
                                    ),
                                    retriable=False,
                                )
                            ),
                            usage_complete=usage_complete_now(),
                            served_model=served_model,
                            provider_request_id=provider_request_id,
                            events=control.events,
                            tool_authority_digest=tool_authority_digest,
                        )
                    except Exception as exc:  # noqa: BLE001 — feed back
                        result_str = f"ERROR dispatching {name}: {exc}"
                result_bytes = len(str(result_str).encode("utf-8"))
                if (
                    self._context_budget is not None
                    and context_result_bytes + result_bytes
                    > self._context_budget
                ):
                    control.record("limit", name="context_bytes")
                    return self._result_with_evidence(
                        pricing_segments=tuple(pricing_segments),
                        final_message=final_text,
                        transcript=tuple(transcript),
                        usage=self._usage(
                            total_in,
                            total_out,
                            cost_usd=total_cost_usd,
                        ),
                        stop_reason="context_limit",
                        error=TransportError(
                            http_status=None,
                            message=(
                                "tool-result context budget exceeded: "
                                f"{context_result_bytes + result_bytes} > "
                                f"{self._context_budget} UTF-8 bytes"
                            ),
                            retriable=False,
                        ),
                        usage_complete=usage_complete_now(),
                        served_model=served_model,
                        provider_request_id=provider_request_id,
                        events=control.events,
                        tool_authority_digest=tool_authority_digest,
                    )
                context_result_bytes += result_bytes
                if (
                    first_call_turn is not None
                    and name in write_names
                    and name in allowed_tool_names
                ):
                    first_call_turn.note_write(
                        args.get("file_path") if isinstance(args, dict) else None,
                        accepted=not str(result_str).lstrip().lower().startswith(
                            "error"
                        ),
                        in_turn=read_limit_denied_in_reply or read_limit_turn,
                    )
                if name in source_edit_names and name in allowed_tool_names:
                    edit_failed = str(result_str).lstrip().lower().startswith(
                        "error"
                    )
                    source_edit_unresolved = edit_failed
                    turn_source_edit_calls += 1
                    if read_limit_denied_in_reply and not edit_failed:
                        read_limit_reply_wrote = True
                transcript.append(
                    Message(role="assistant", content=f"[tool_call] {name}({args})")
                )
                transcript.append(
                    Message(role="tool", content=str(result_str))
                )
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(result_str),
                })
                control.record(
                    "tool_result",
                    name=name,
                    parent_id=request_name,
                    child_id=tc.id,
                )
                stopped = control.stopped()
                if stopped is not None:
                    return stopped_result(stopped)

            if source_limit_denial is not None:
                assert closing_opt_in is not None
                # Opted in: one request without tools for the closing reply,
                # after the reply's last result; never a re-ask, never a turn.
                closing, closing_error = self._force_final_answer(
                    client,
                    messages,
                    policy,
                    total_cost_usd,
                    budget_usd=invocation.budget_usd,
                    response_schema=invocation.response_schema,
                    max_response_tokens=response_token_limit,
                    served_segments_before=len(pricing_segments),
                    nudge=_FORCED_AFTER_LOOP_NUDGE,
                    control=control,
                    request_label=_SOURCE_LIMIT_CLOSING_LABEL,
                )
                unserved_refusals = spent_allowance_refusals(
                    closing, closing_error,
                )
                retain_forced_evidence(closing, closing_error)
                _record_forced_draft(
                    closing_opt_in,
                    text,
                    closing.text if closing is not None else None,
                )
                if closing_error is not None:
                    stopped = control.stopped()
                    _draft_closes_after_source_limit(
                        closing_opt_in,
                        "request_failed" if stopped is None else "stopped",
                        None,
                        None,
                    )
                    if stopped is not None:
                        return stopped_result(stopped)
                    if unserved_refusals:
                        control.book_unserved_refusal(unserved_refusals)
                    return read_limit_result(
                        source_limit_denial,
                        turn + 1,
                        usage_complete=bool(unserved_refusals),
                    )
                if closing is None:
                    # The budget was spent: no request was sent.
                    _draft_closes_after_source_limit(
                        closing_opt_in, "not_sent_budget", None, None,
                    )
                    return read_limit_result(source_limit_denial, turn + 1)
                if closing.model_identity_error is not None:
                    _draft_closes_after_source_limit(
                        closing_opt_in,
                        "identity_rejected",
                        None,
                        closing.finish_reason,
                    )
                    control.record("limit", name="served_model_identity")
                    return self._result_with_evidence(
                        pricing_segments=tuple(pricing_segments),
                        final_message="",
                        transcript=tuple(transcript),
                        usage=self._usage(
                            total_in,
                            total_out,
                            cost_usd=total_cost_usd,
                        ),
                        stop_reason=(
                            "missing_model_identity"
                            if closing.served_model is None
                            else "model_mismatch"
                        ),
                        error=closing.model_identity_error,
                        usage_complete=False,
                        served_model=closing.served_model,
                        provider_request_id=provider_request_id,
                        events=control.events,
                        tool_authority_digest=tool_authority_digest,
                    )
                if closing.text:
                    final_text = closing.text
                    transcript.append(
                        Message(role="assistant", content=closing.text)
                    )
                closing_outcome = (
                    "no_text"
                    if not closing.text
                    else "no_finish_reason"
                    if closing.finish_reason is None
                    else "cut"
                    if closing.finish_reason == "length"
                    else "past_budget"
                    if invocation.budget_usd is not None
                    and total_cost_usd > invocation.budget_usd
                    else "offered"
                )
                if _draft_closes_after_source_limit(
                    closing_opt_in,
                    closing_outcome,
                    closing.text,
                    closing.finish_reason,
                ):
                    stop_reason = "end_turn"
                    break
                return read_limit_result(source_limit_denial, turn + 1)

            if read_limit_turn:
                assert read_limit_denial is not None
                if not turn_source_edit_calls:
                    # No write was called in the write-only turn.
                    if first_call_turn is not None:
                        first_call_turn.went_on = "ended_at_read_limit"
                    return read_limit_result(read_limit_denial, turn + 1)
                if source_edit_unresolved:
                    # The write was refused: the single rejected-write
                    # recovery, inside max_turns and the budget, if unused.
                    if (
                        source_edit_failure_recovery_used
                        or turn >= max_turns - 1
                        or (
                            invocation.budget_usd is not None
                            and total_cost_usd >= invocation.budget_usd
                        )
                    ):
                        if first_call_turn is not None:
                            first_call_turn.went_on = "ended_at_read_limit"
                        return read_limit_result(read_limit_denial, turn + 1)
                    messages.append({
                        "role": "user",
                        "content": (
                            "Bounded source-edit recovery: the scoped write "
                            "was rejected by the tool's safety contract. "
                            "Follow the exact tool error and use one "
                            "available write tool NOW. Do not read, test, or "
                            "return planning prose."
                        ),
                    })
                    source_edit_failure_recovery_used = True
                    write_only_continuation_pending = True
                    read_limit_turn_pending = True
                    next_request_phase = "rejected_write_recovery"
                    if first_call_turn is not None:
                        first_call_turn.rejected_write_recovery_used = True
            elif read_limit_denied_in_reply and not read_limit_reply_wrote:
                # The granted denial: the next turn is the one write-only turn.
                messages.append({
                    "role": "user",
                    "content": _READ_LIMIT_WRITE_TURN_NUDGE,
                })
                write_only_continuation_pending = True
                read_limit_turn_pending = True
                next_request_phase = "read_limit_write_turn"
                if first_call_turn is not None:
                    first_call_turn.write_only_request_sent = True
            elif read_limit_denied_in_reply and first_call_turn is not None:
                # A write of the denied reply stood: the call goes on.
                first_call_turn.went_on = "returned_to_loop"

            if (
                not write_only_continuation_turn
                and turn == max_turns - 1
                and source_edit_unresolved
                and not source_edit_failure_recovery_used
            ):
                messages.append({
                    "role": "user",
                    "content": (
                        "Bounded source-edit recovery: your final scoped write "
                        "was rejected by the tool's safety contract. Preserve "
                        "all prior context and use one available write tool "
                        "NOW to make the targeted edit. Follow the exact tool "
                        "error: prefer apply_patch for an existing file, or "
                        "supply the required complete-read hash. Do not read, "
                        "test, or return planning prose."
                    ),
                })
                source_edit_failure_recovery_used = True
                write_only_continuation_pending = True
                next_request_phase = "rejected_write_recovery"

            if (
                write_only_continuation_turn
                and source_edit_unresolved
                and not source_edit_failure_recovery_used
            ):
                # A rejected early-length continuation still has the same
                # single bounded safety-recovery allowance as a rejected final
                # turn.  Do not abandon unused invocation turns merely because
                # the first forced edit failed validation.
                messages.append({
                    "role": "user",
                    "content": (
                        "Bounded source-edit recovery: the scoped write was "
                        "rejected by the tool's safety contract. Follow the "
                        "exact tool error and use one available write tool NOW. "
                        "Do not read, test, or return planning prose."
                    ),
                })
                source_edit_failure_recovery_used = True
                write_only_continuation_pending = True
                next_request_phase = "rejected_write_recovery"

            # Soft cost cap between rounds.
            if invocation.budget_usd is not None:
                running = total_cost_usd
                if running >= invocation.budget_usd:
                    stop_reason = "budget_exhausted"
                    control.record("limit", name="budget_usd")
                    logger.info(
                        "OpenAIBackend tool loop hit budget cap $%.4f >= $%.4f "
                        "at turn %d", running, invocation.budget_usd, turn,
                    )
                    break
            if (
                write_only_continuation_turn
                and not write_only_continuation_pending
                and continue_after_cut
                and length_write_continuation_used
                and not source_edit_unresolved
                and turn < max_turns - 1
            ):
                # Opted in: the write after an output-limit cut succeeded, so
                # the call returns to its normal loop with the turns it has
                # left instead of ending.
                if first_call_turn is not None and read_limit_turn:
                    first_call_turn.went_on = "returned_to_loop"
                if _closes_cut_recovery_turn(request_phase, read_limit_turn):
                    control.forced_write_continue_returns += 1
                continue
            if (
                read_limit_turn
                and not write_only_continuation_pending
                and not source_edit_unresolved
                and turn < max_turns - 1
            ):
                # The write-only turn at the read limit wrote: the call goes
                # on in its normal loop with the turns it has left. Its read
                # counter was reset by the write; a later denial ends it.
                if first_call_turn is not None:
                    first_call_turn.went_on = "returned_to_loop"
                if _closes_cut_recovery_turn(request_phase, read_limit_turn):
                    control.forced_write_continue_returns += 1
                continue
            if (
                write_only_continuation_turn
                and not write_only_continuation_pending
            ):
                # Exactly one same-conversation write-only completion is
                # permitted. Its tool calls have been dispatched and retained
                # in the transcript; deterministic build/verify now owns the
                # result, whether the write succeeded or failed.
                stop_reason = "max_turns"
                break
        else:
            loop_exhausted = True

        if loop_exhausted:
            # Loop exhausted ``max_turns`` while the model was STILL
            # calling tools (the for-else fires only if we never hit a
            # `break`, i.e. every turn ended in tool_calls). Some models
            # — observed: deepseek-v4-pro in the planner role — never
            # stop investigating and so never emit their structured
            # answer; the loop ends mid-tool-call and `final_text` is
            # whatever scrap of visible text trailed the last call
            # (often empty), which fails every downstream JSON parser.
            # Force ONE final completion with tools removed: the model
            # physically cannot call a tool, so it must convert its
            # accumulated investigation into a final answer. Budget
            # permitting; on any fault we fall back to the partial.
            stop_reason = "max_turns"
            control.record("limit", name="max_turns")
            forced, final_error = self._force_final_answer(
                client, messages, policy, total_cost_usd,
                budget_usd=invocation.budget_usd,
                response_schema=invocation.response_schema,
                max_response_tokens=response_token_limit,
                served_segments_before=len(pricing_segments),
                control=control,
            )
            # As after a schema finalization: a spent 429 allowance with
            # nothing else of the call unknown ends the call on that error.
            unserved_refusals = spent_allowance_refusals(forced, final_error)
            retain_forced_evidence(forced, final_error)
            draft_opt_in = _PLANNER_DRAFT_FINALIZATION.get()
            if draft_opt_in is not None:
                _record_forced_draft(
                    draft_opt_in,
                    final_text,
                    forced.text if forced is not None else None,
                )
            if final_error is not None:
                stopped = control.stopped()
                if stopped is not None:
                    return stopped_result(stopped)
                if unserved_refusals:
                    control.book_unserved_refusal(unserved_refusals)
                    return self._result_with_evidence(
                        pricing_segments=tuple(pricing_segments),
                        final_message=final_text,
                        transcript=tuple(transcript),
                        usage=self._usage(
                            total_in,
                            total_out,
                            cost_usd=total_cost_usd,
                        ),
                        stop_reason="error",
                        error=final_error,
                        usage_complete=True,
                        served_model=served_model,
                        provider_request_id=provider_request_id,
                        events=control.events,
                        tool_authority_digest=tool_authority_digest,
                    )
            if forced is not None:
                if forced.model_identity_error is not None:
                    control.record("limit", name="served_model_identity")
                    return self._result_with_evidence(
                        pricing_segments=tuple(pricing_segments),
                        final_message="",
                        transcript=tuple(transcript),
                        usage=self._usage(
                            total_in,
                            total_out,
                            cost_usd=total_cost_usd,
                        ),
                        stop_reason=(
                            "missing_model_identity"
                            if forced.served_model is None
                            else "model_mismatch"
                        ),
                        error=forced.model_identity_error,
                        usage_complete=False,
                        served_model=forced.served_model,
                        provider_request_id=provider_request_id,
                        events=control.events,
                        tool_authority_digest=tool_authority_digest,
                    )
                if forced.text:
                    final_text = forced.text
                    transcript.append(
                        Message(role="assistant", content=forced.text)
                    )
                    logger.info(
                        "OpenAIBackend: forced no-tools finalization turn "
                        "after max_turns produced %d chars", len(forced.text),
                    )

        final_usage = self._usage(
            total_in,
            total_out,
            cost_usd=total_cost_usd,
        )
        result_error: Any = None
        if invocation.budget_usd is not None and (
            stop_reason == "budget_exhausted"
            or final_usage.cost_usd > invocation.budget_usd
        ):
            stop_reason = "budget_exhausted"
            if not any(
                event.kind == "limit" and event.name == "budget_usd"
                for event in control.events
            ):
                control.record("limit", name="budget_usd")
            result_error = BudgetExhausted(
                spent_usd=final_usage.cost_usd,
                limit_usd=invocation.budget_usd,
                message=(
                    f"Invocation spent ${final_usage.cost_usd:.4f} exceeding "
                    f"budget ${invocation.budget_usd:.4f}"
                ),
            )
        elif stop_reason == "max_turns" and policy.on_max_turns == "raise":
            if not any(
                event.kind == "limit" and event.name == "max_turns"
                for event in control.events
            ):
                control.record("limit", name="max_turns")
            result_error = MaxTurnsExceeded(
                # An opted-in call reports the turns it really used.
                turns_used=turns_taken if continue_after_cut else max_turns,
                turns_limit=max_turns,
                message=(
                    "OpenAI-compatible tool loop exhausted its turn budget"
                ),
            )

        return self._result_with_evidence(
            pricing_segments=tuple(pricing_segments),
            final_message=final_text,
            transcript=tuple(transcript),
            usage=final_usage,
            stop_reason=stop_reason,
            error=result_error,
            usage_complete=usage_complete_now(),
            trace_complete=True,
            served_model=served_model,
            provider_request_id=provider_request_id,
            tool_authority_digest=tool_authority_digest,
            events=control.events,
        )

    def _force_final_answer(
        self,
        client: Any,
        messages: list[dict[str, Any]],
        policy: BackendPolicy,
        spent_usd: float,
        *,
        budget_usd: float | None,
        response_schema: Any = None,
        nudge: str | None = None,
        max_response_tokens: int | None = None,
        served_segments_before: int = 0,
        control: _InvocationControl,
        request_label: str = "forced_finalization",
    ) -> tuple[_ForcedFinalOutcome | None, ClassifiedError | None]:
        """One final completion with NO tools after the loop maxes out.

        Returns one response/evidence snapshot and no transport error on
        success. The caller must reject ``model_identity_error`` before
        admitting the returned text.
        A budget skip returns ``(None, None)``; a classified transport
        failure returns ``(None, error)`` after Crucible's retry budget, or
        for an HTTP 429 refusal its allowance of waits, is exhausted.
        Appends an explicit user nudge so the model knows the investigation
        phase is over and it must answer now.
        """
        if budget_usd is not None:
            if spent_usd >= budget_usd:
                return None, None
        final_messages = messages + [{
            "role": "user",
            "content": nudge or (
                "Turn budget exhausted — no more tool calls are "
                "available. Based on everything you have already "
                "investigated, produce your final answer NOW in the "
                "exact format the system prompt requires. Do not ask "
                "for more information; commit to your best answer."
            ),
        }]
        response = None
        retried = False
        structured_kwargs, omitted_keywords = self._structured_output_request(
            response_schema
        )
        # As in the tool loop, an HTTP 429 refusal is waited on from its own
        # allowance and does not make the finalization's accounting partial.
        rate_limits = _RateLimitWaits(
            policy.retry_budget, control.rate_limit_replies,
        )
        control.finalization_unserved_refusals = 0
        max_tokens = (
            self._max_tokens
            if max_response_tokens is None
            else min(self._max_tokens, max_response_tokens)
        )
        request_key = control.new_request_key()
        attempt = 1
        request_number = 0
        while attempt <= max(1, policy.retry_budget):
            # As in the tool loop: the wall, or this request's spent bound.
            stopped = control.stopped() or control.request_bound_stopped()
            if stopped is not None:
                error, _stop_reason = self._control_error(stopped, policy)
                return None, error
            request_number += 1
            self._record_schema_omissions(control, omitted_keywords)
            control.record(
                "request",
                name=f"{request_label}_attempt_{request_number}",
            )
            # One keyword set, bound and sent.
            final_kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": final_messages,
                "max_tokens": max_tokens,
                "timeout": control.request_timeout(),
                **self._reasoning_kwargs(),
                **deepcopy(structured_kwargs),
            }
            control.arm_server_error_bound(self.model, final_kwargs, max_tokens)
            try:
                response = client.chat.completions.create(**final_kwargs)
                control.request_served()
                control.pending_server_error_bound = None
                break
            except BaseException as exc:  # noqa: BLE001
                stopped = control.stopped()
                # As in the tool loop: the request bound ends the call.
                if stopped is None and control.request_bound_expired(exc):
                    stopped = "deadline"
                if stopped is not None:
                    error, _stop_reason = self._control_error(stopped, policy)
                    return None, error
                err = self._classify(exc)
                control.provider_error = _provider_error_fields(exc)
                if err is None:
                    # A programming or unknown SDK-contract fault must not be
                    # made indistinguishable from the no-request budget skip.
                    # Propagate it through invoke()'s normal unclassified-error
                    # boundary instead of returning a plausibly complete
                    # lower-bound accounting result.
                    raise
                pending = control.take_server_error_bound()
                server_error_status = _server_error_status(exc, err)
                reported_usage = (
                    None
                    if server_error_status is None
                    else _reported_error_usage(exc)
                )
                if reported_usage is not None:
                    # Booked by the caller with the finalization's evidence.
                    control.reported_error_usage.append(reported_usage)
                refused = _is_rate_limit_refusal(exc, err)
                delay = rate_limits.next_wait(exc) if refused else None
                if delay is not None:
                    stopped = rate_limits.wait(
                        control,
                        delay,
                        where=f"no-tools finalization request {request_number}",
                    )
                    if stopped is not None:
                        error, _stop_reason = self._control_error(stopped, policy)
                        return None, error
                    continue
                if not refused and err.retriable and attempt < policy.retry_budget:
                    backoff = min(2 ** (attempt - 1), 16) + (
                        time.monotonic() % 1.0
                    )
                    logger.info(
                        "OpenAIBackend transient error on no-tools "
                        "finalization attempt %d (%s); retrying in %.1fs",
                        attempt,
                        type(exc).__name__,
                        backoff,
                    )
                    if (
                        server_error_status is not None
                        and reported_usage is None
                        and pending is not None
                    ):
                        control.record_server_error(
                            server_error_status,
                            pending,
                            request_key=request_key,
                            served_segments_before=served_segments_before,
                        )
                    elif _transport_loss_eligible(exc, err, pending, control):
                        control.record_transport_loss(
                            pending,
                            request_key=request_key,
                            served_segments_before=served_segments_before,
                        )
                    else:
                        control.unbounded_unknowns += 1
                    _record_retried_transport_error(control, exc, err)
                    control.record(
                        "retry",
                        name=getattr(err, "kind", type(exc).__name__),
                    )
                    # As in the tool loop: the provider may have billed the
                    # discarded attempt, and its usage never arrived.
                    retried = True
                    stopped = control.wait(backoff)
                    if stopped is not None:
                        error, _stop_reason = self._control_error(stopped, policy)
                        return None, error
                    attempt += 1
                    continue
                logger.warning(
                    "OpenAIBackend: forced finalization turn faulted: %s", exc,
                )
                if refused and not retried and control.nothing_unknown():
                    # Spent allowance: the caller may book it as a zero.
                    control.finalization_unserved_refusals = rate_limits.refusals
                return None, err
        assert response is not None
        control.check_served(request_key, response)
        fin_tok, fout_tok = _usage_tokens(response)
        served_model, model_identity_error = self._served_model_identity(
            response
        )
        provider_request_id = _provider_request_id(response)
        usage_complete = _usage_is_complete(response)
        control.record(
            "usage",
            name="complete" if usage_complete else "incomplete",
        )
        finish_reason = _response_finish_reason(response)
        control.finish_reasons.append(finish_reason)
        control.reply_reasoning_tokens.append(_reply_reasoning_tokens(response))
        evidence = _ForcedFinalOutcome(
            text="",
            input_tokens=fin_tok,
            output_tokens=fout_tok,
            served_model=served_model,
            provider_request_id=provider_request_id,
            model_identity_error=model_identity_error,
            usage_complete=usage_complete,
            retried=retried,
            finish_reason=finish_reason,
        )
        stopped = control.stopped()
        if stopped is not None:
            # Retain the completed physical response's accounting and route
            # identity, but do not extract or admit content after the absolute
            # invocation deadline/cancellation boundary.
            error, _stop_reason = self._control_error(stopped, policy)
            return evidence, error
        if model_identity_error is not None:
            # Exact-model routes must reject before even extracting a response
            # body that could otherwise flow into a transcript or final answer.
            return evidence, None
        choice = response.choices[0]
        return _ForcedFinalOutcome(
            text=_message_text(choice.message),
            input_tokens=fin_tok,
            output_tokens=fout_tok,
            served_model=served_model,
            provider_request_id=provider_request_id,
            model_identity_error=model_identity_error,
            usage_complete=usage_complete,
            retried=retried,
            finish_reason=finish_reason,
            reasoning_content=_message_reasoning_content(choice.message),
        ), None

    def _usage(
        self,
        in_tokens: int,
        out_tokens: int,
        *,
        cost_usd: float | None = None,
    ) -> Usage:
        """Build a Usage with cost from the pricing table.

        Every model has an explicit positive or zero-rate pricing entry.
        Missing entries fail before transport, so a typo cannot disable the
        workflow's budget gate. Multi-response callers pass the sum of costs
        computed independently for each provider response so nonlinear price
        tiers are not selected from aggregate invocation tokens.
        """
        return Usage(
            input_tokens=in_tokens,
            output_tokens=out_tokens,
            cost_usd=(
                compute_cost(
                    self.model,
                    input_tokens=in_tokens,
                    output_tokens=out_tokens,
                )
                if cost_usd is None
                else cost_usd
            ),
        )

    def _result_with_evidence(
        self,
        *,
        final_message: str,
        transcript: tuple[Message, ...],
        usage: Usage,
        stop_reason: str,
        error: Any = None,
        response: Any = None,
        usage_complete: bool | None = None,
        trace_complete: bool = True,
        pricing_segments: tuple[UsagePricingSegment, ...] = (),
        served_model: str | None = None,
        provider_request_id: str | None = None,
        tool_authority_digest: str | None = None,
        events: list[BackendExecutionEvent] | None = None,
    ) -> InvocationResult:
        """Build one normalized terminal result without raw reasoning."""

        if usage_complete is None:
            usage_complete = _usage_is_complete(response)
        if served_model is None and response is not None:
            observed_model = getattr(response, "model", None)
            if isinstance(observed_model, str) and observed_model.strip():
                served_model = observed_model.strip()
        if provider_request_id is None and response is not None:
            observed_id = getattr(response, "id", None)
            if isinstance(observed_id, str) and observed_id.strip():
                provider_request_id = observed_id.strip()

        trace_events = (
            list(events)
            if events is not None
            else [BackendExecutionEvent(sequence=0, kind="request")]
        )
        if events is None and usage_complete:
            trace_events.append(
                BackendExecutionEvent(sequence=len(trace_events), kind="usage")
            )
        trace_events.append(
            BackendExecutionEvent(
                sequence=len(trace_events),
                kind="terminal",
                name=stop_reason,
            )
        )
        endpoint_identity = _endpoint_identity(self._base_url)
        from .features import feature_profile_digest

        return InvocationResult(
            final_message=final_message,
            transcript=transcript,
            usage=usage,
            stop_reason=stop_reason,
            error=error,
            completeness=ExecutionCompleteness(
                token_usage_complete=usage_complete,
                cost_complete=usage_complete,
                terminal_complete=True,
                trace_complete=trace_complete,
            ),
            execution_trace=BackendExecutionTrace(
                backend=self.name,
                requested_model=self.model,
                served_model=served_model,
                requested_effort=self._reasoning_effort,
                # OpenAI-compatible responses do not standardize an applied
                # reasoning-effort field. Do not infer it from the request.
                served_effort=None,
                endpoint=endpoint_identity,
                provider_request_id=provider_request_id,
                feature_profile_digest=feature_profile_digest(
                    self.features
                ),
                tool_authority_digest=tool_authority_digest,
                events=tuple(trace_events),
            ),
            # Complete exactly where the accounting flags are: every response
            # of the call reported its usage and has its segment.
            pricing_evidence=UsagePricingEvidence(
                segments=tuple(pricing_segments),
                complete=usage_complete,
            ),
        )

    def _classify(
        self, exc: BaseException,
    ) -> TransportError | ContentRejected | ExternalCancellation | None:
        cls_name = type(exc).__name__
        msg = str(exc)
        # Match the SDK base behavior as well as concrete class names.  The
        # OpenAI SDK raises subclasses such as ``InternalServerError`` rather
        # than an object whose exact class is ``APIStatusError``.
        mro_names = {base.__name__ for base in type(exc).__mro__}
        if (
            isinstance(exc, (ConnectionError, TimeoutError, OSError))
            or mro_names.intersection({"APIConnectionError", "APITimeoutError"})
        ):
            return TransportError(
                http_status=None,
                message=f"{cls_name}: {msg}",
                retriable=True,
            )
        status = _exception_http_status(exc)
        if status is not None or mro_names.intersection({
            "APIStatusError", "BadRequestError", "AuthenticationError",
        }):
            status = status or 0
            return TransportError(
                http_status=status,
                message=f"{cls_name}: {msg}",
                retriable=status in RETRIABLE_HTTP_STATUSES,
            )
        if "refusal" in msg.lower():
            return ContentRejected(message=msg, retriable=False)
        return None


def _exception_http_status(exc: BaseException) -> int | None:
    """Extract a real HTTP status from SDK or response-shaped exceptions."""

    candidates = [getattr(exc, "status_code", None)]
    response = getattr(exc, "response", None)
    if response is not None:
        candidates.append(getattr(response, "status_code", None))
    for candidate in candidates:
        if isinstance(candidate, bool):
            continue
        try:
            status = int(candidate)
        except (TypeError, ValueError):
            continue
        if 100 <= status <= 599:
            return status
    return None


def _usage_tokens(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    if isinstance(usage, Mapping):
        raw_in = usage.get("prompt_tokens")
        raw_out = usage.get("completion_tokens")
    else:
        raw_in = getattr(usage, "prompt_tokens", None)
        raw_out = getattr(usage, "completion_tokens", None)
    return (
        raw_in if type(raw_in) is int and raw_in >= 0 else 0,
        raw_out if type(raw_out) is int and raw_out >= 0 else 0,
    )


def _usage_is_complete(response: Any) -> bool:
    """Return whether both provider token counters were actually present."""

    if response is None:
        return False
    usage = getattr(response, "usage", None)
    if usage is None:
        return False
    if isinstance(usage, Mapping):
        raw_in = usage.get("prompt_tokens")
        raw_out = usage.get("completion_tokens")
    else:
        raw_in = getattr(usage, "prompt_tokens", None)
        raw_out = getattr(usage, "completion_tokens", None)
    return (
        type(raw_in) is int
        and raw_in >= 0
        and type(raw_out) is int
        and raw_out >= 0
    )


def _reasoning_tokens_field(response: Any) -> int | None:
    """Read a reply's reasoning-token count; see ``_reply_reasoning_tokens``."""

    usage = getattr(response, "usage", None)
    if isinstance(usage, Mapping):
        details = usage.get("completion_tokens_details")
    else:
        details = getattr(usage, "completion_tokens_details", None)
    if isinstance(details, Mapping):
        raw = details.get("reasoning_tokens")
    else:
        raw = getattr(details, "reasoning_tokens", None)
    return raw if type(raw) is int and raw >= 0 else None


def _reply_reasoning_tokens(response: Any) -> int | None:
    """Return the reasoning-token count a served reply reports, else ``None``.

    Read from ``usage.completion_tokens_details.reasoning_tokens`` in mapping
    or attribute form. ``None`` means absent: the reply has no such detail,
    or it is malformed (a detail that is neither a mapping nor an object
    with the field, or a count that is not a non-negative integer, a boolean
    included). A reported zero stays zero; an absent count is never written
    as zero. Record only: it is written to the call's SDK debug record and
    nothing books, bounds, retries or decides on it. A fault while reading
    gives ``None`` and never reaches the call.
    """

    try:
        return _reasoning_tokens_field(response)
    except Exception:  # noqa: BLE001 - a record fault changes no outcome
        return None


def _pricing_segments(
    usage_complete: bool,
    *,
    input_tokens: int,
    output_tokens: int,
    cost_usd: float,
) -> tuple[UsagePricingSegment, ...]:
    """Return the pricing segment of one provider response, if it has one.

    Only a response that reported both token counters is pricing evidence.
    Its cost is what the price row of the route gives for those counters; a
    zero-rate row prices it at zero. This adapter reads the two token
    counters of a reply and no cache counter, so a segment records none:
    input that a provider reports as read from its cache is priced, here as
    in the usage of the result, at the input rate of the row and not at its
    cache rate.
    """

    if not usage_complete:
        return ()
    return (
        UsagePricingSegment(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_creation_tokens=0,
            cache_read_tokens=0,
            cost_usd=cost_usd,
        ),
    )


def _message_text(message: Any) -> str:
    """Return a completion's visible text; reasoning is never an answer."""

    content = getattr(message, "content", None)
    return content if isinstance(content, str) else ""


def _visible_length_readable(message: Any) -> bool:
    """Return whether a reply's visible text is exactly its ``content``.

    ``None`` content is the provider's "no text"; a string is counted as it
    is. Any other content, a non-empty refusal text or any tool call means
    the visible length cannot be read from the content alone, and so does a
    missing message or one that is not a message object (no ``content``).
    """

    if not hasattr(message, "content"):
        return False
    content = getattr(message, "content", None)
    refusal = getattr(message, "refusal", None)
    return bool(
        (content is None or isinstance(content, str))
        and not (isinstance(refusal, str) and refusal)
        and not getattr(message, "tool_calls", None)
    )


_ECHO_EMPTY = "{}"
_IDENTIFIER_KEY = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


@dataclass(frozen=True)
class _ParsedToolArguments:
    """One tool call's arguments, parsed once by the tool loop.

    ``text`` is what the loop has always parsed (the received arguments, or
    ``"{}"`` when they are absent or empty); ``value`` is what the tool is
    handed. ``raised`` holds an exception of the parse other than a decode
    error, raised where the loop reaches the call, as it always was.
    """

    received: Any
    text: Any
    value: Any
    decoded: bool
    raised: Exception | None = None


def _parse_tool_arguments(received: Any) -> _ParsedToolArguments:
    """Parse one call's arguments exactly as the tool loop always has.

    Invalid JSON, trailing text included, gives ``{}``; any value
    ``json.loads`` returns is kept as it is, a non-object or a NaN too.
    """

    text = received or "{}"
    try:
        return _ParsedToolArguments(received, text, json.loads(text), True)
    except json.JSONDecodeError:
        return _ParsedToolArguments(received, text, {}, False)
    except Exception as exc:  # noqa: BLE001 - raised at the call, as before
        return _ParsedToolArguments(received, text, None, False, exc)


# Keywords that let a schema accept parameters its ``properties`` do not name.
_SCHEMA_WIDENING_KEYWORDS = frozenset({
    "allOf", "anyOf", "oneOf", "$ref", "$dynamicRef", "if", "then", "else",
    "dependentSchemas", "dependencies", "unevaluatedProperties",
    "patternProperties",
})


def _declared_parameters(
    turn_tools: Any,
) -> dict[str, frozenset[str] | None]:
    """The declared top-level parameters of each tool of a turn's tool list.

    ``None`` where a call's whole object is echoed: a tool whose
    ``parameters`` hold no ``properties`` object, allow other properties
    (an ``additionalProperties`` other than ``False``), declare parameters
    through a combinator, a reference, a condition or ``patternProperties``,
    or whose name the list holds more than once. Names under ``required``
    count as declared. An absent ``additionalProperties`` reads as closed:
    the tools drop arguments they do not declare.
    """

    declared: dict[str, frozenset[str] | None] = {}
    for descriptor in turn_tools or ():
        function = (
            descriptor.get("function")
            if isinstance(descriptor, Mapping)
            else None
        )
        if not isinstance(function, Mapping):
            continue
        name = function.get("name")
        if not isinstance(name, str):
            continue
        parameters = function.get("parameters")
        properties = (
            parameters.get("properties")
            if isinstance(parameters, Mapping)
            else None
        )
        closed = (
            isinstance(parameters, Mapping)
            and isinstance(properties, Mapping)
            and parameters.get("additionalProperties", False) is False
            and not _SCHEMA_WIDENING_KEYWORDS.intersection(parameters)
        )
        required = (
            parameters.get("required")
            if isinstance(parameters, Mapping)
            else None
        )
        declared[name] = (
            frozenset(key for key in properties if isinstance(key, str))
            | frozenset(
                key for key in (required if isinstance(required, list) else ())
                if isinstance(key, str)
            )
            if closed and name not in declared
            and isinstance(properties, Mapping)
            else None
        )
    return declared


def _canonical_arguments(value: Any) -> str:
    """The canonical JSON text of a parsed arguments object.

    Compact, keys in their order, no NaN or infinity (``ValueError``), and
    every lone surrogate written as its escape, so the request that carries
    it can always be encoded as UTF-8.
    """

    text = json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
        allow_nan=False,
    )
    return _LONE_SURROGATE.sub(
        lambda match: f"\\u{ord(match.group()):04x}", text,
    )


def _json_type(value: Any) -> str:
    if isinstance(value, dict):
        return "object"
    if isinstance(value, list):
        return "array"
    if isinstance(value, str):
        return "string"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, (int, float)):
        return "number"
    return "null" if value is None else "invalid"


def _strict_reading(text: Any) -> tuple[bool, int | None]:
    """Whether ``text`` is one JSON text without a NaN or infinity constant,
    and how many keys repeat inside one object, at any depth (``None`` when
    it does not parse)."""

    duplicates = 0
    non_finite = False

    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        nonlocal duplicates
        duplicates += len(items) - len({key for key, _ in items})
        return dict(items)

    def constant(_name: str) -> None:
        nonlocal non_finite
        non_finite = True

    try:
        json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except Exception:  # noqa: BLE001 - a fact, never an error
        return False, None
    return not non_finite, duplicates


def _holds_lone_surrogate(value: Any) -> bool:
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str):
            if _LONE_SURROGATE.search(item):
                return True
        elif isinstance(item, dict):
            pending.extend(item.keys())
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    return False


def _tool_call_echo(
    name: Any,
    parsed: _ParsedToolArguments,
    declared: Mapping[str, frozenset[str] | None],
) -> tuple[str, dict[str, Any]]:
    """The arguments text one tool call is echoed with, and its record entry.

    An object is echoed as the canonical text of its top-level keys that the
    tool declares (values whole at every depth), or of the whole object for
    a name outside the turn's tools or a tool whose properties are open or
    absent. A decode error, a value that is not an object and a value that
    has no canonical text (a NaN or an infinity, nesting too deep) are echoed
    as an empty object. The tool is handed ``parsed.value`` either way. The
    entry holds counts, flags and closed words, never a key or a value.
    """

    keys = declared.get(name) if isinstance(name, str) else None
    value = parsed.value
    is_object = parsed.decoded and isinstance(value, dict)
    if parsed.raised is not None:
        echo, how = _ECHO_EMPTY, "parse_raised"
    elif not parsed.decoded:
        echo, how = _ECHO_EMPTY, "empty_decode_error"
    elif not isinstance(value, dict):
        echo, how = _ECHO_EMPTY, "empty_not_object"
    else:
        try:
            echo = _canonical_arguments(
                value if keys is None
                else {key: item for key, item in value.items() if key in keys}
            )
            how = "whole" if keys is None else "restricted"
        except Exception:  # noqa: BLE001 - ValueError, RecursionError
            echo, how = _ECHO_EMPTY, "empty_dumps_error"
    try:
        strict, duplicates = _strict_reading(parsed.text)
        received = parsed.received
        facts: dict[str, Any] = {
            "raw_length": (
                len(received) if isinstance(received, str)
                else 0 if received is None
                else None
            ),
            "strict_parse": strict,
            "top_type": _json_type(value) if parsed.decoded else "invalid",
            "undeclared_keys": (
                sum(key not in keys for key in value)
                if is_object and keys is not None
                else None
            ),
            "non_identifier_keys": (
                sum(_IDENTIFIER_KEY.fullmatch(key) is None for key in value)
                if is_object
                else None
            ),
            "duplicate_keys": duplicates,
            "lone_surrogate": bool(
                parsed.decoded and _holds_lone_surrogate(value)
            ),
            "echo": how,
            "echo_changed": echo != parsed.text,
        }
    except Exception:  # noqa: BLE001 - a fact, never an error
        facts = dict.fromkeys(_TOOL_CALL_FACTS)
        facts["echo"] = how
    return echo, facts


_TOOL_CALL_FACTS = (
    "raw_length",
    "strict_parse",
    "top_type",
    "undeclared_keys",
    "non_identifier_keys",
    "duplicate_keys",
    "lone_surrogate",
    "echo",
    "echo_changed",
)
_ERROR_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")
_FIELD_PATH = re.compile(
    r"(?i)(?<![A-Za-z0-9_])(?:messages|tools)(?:\.[A-Za-z0-9_]+|\[[0-9]+\])+"
)
_FIELD_WORDS = frozenset({
    "messages", "tools", "content", "tool_calls", "toolcalls", "function",
    "arguments", "tooluse", "tool_use", "toolresult", "tool_result", "input",
    "text", "name", "id", "type", "role", "reasoning_content",
    "reasoningcontent", "parameters", "tool_call_id", "tooluseid",
})
# Past these words a path names keys of a call's own arguments.
_FIELD_INSIDE_ARGUMENTS = frozenset({"input", "arguments", "parameters"})
_FIELD_SEGMENTS = 12


def _error_token(value: Any) -> str | None:
    """A provider error's type or code as a short token, else ``"unfit"``."""

    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        value = str(value)
    if isinstance(value, str) and _ERROR_TOKEN.fullmatch(value):
        return value
    return "unfit"


def _field_path(path: str) -> str:
    """A request path rebuilt from numbers and words of a closed list."""

    kept: list[str] = []
    segments = re.findall(r"[A-Za-z0-9_]+", path)
    for index, segment in enumerate(segments):
        word = segment.lower()
        if len(kept) >= _FIELD_SEGMENTS or not (
            (word.isascii() and word.isdigit() and len(word) <= 6)
            or word in _FIELD_WORDS
        ):
            return ".".join([*kept, "other"])
        kept.append(word)
        if word in _FIELD_INSIDE_ARGUMENTS:
            more = index + 1 < len(segments)
            return ".".join([*kept, "other"] if more else kept)
    return ".".join(kept)


def _provider_error_fields(exc: BaseException) -> dict[str, Any] | None:
    """The fixed fields of a provider's error reply; record only.

    The error's type and code as short tokens, and the request field it
    names as a path of numbers and closed words: from the error's typed
    ``param``, else from one fixed pattern of its message. Never the message,
    a key or a value of a call's arguments. ``None`` without an HTTP status.
    """

    status = _exception_http_status(exc)
    if status is None:
        return None
    fields: dict[str, Any] = {"http_status": status}
    try:
        param = getattr(exc, "param", None)
        if param is None:
            message = getattr(exc, "message", None)
            found = (
                _FIELD_PATH.search(message)
                if isinstance(message, str)
                else None
            )
            field = None if found is None else _field_path(found.group())
        elif isinstance(param, str) and _FIELD_PATH.fullmatch(param):
            field = _field_path(param)
        else:
            field = "unfit"
        fields.update(
            provider_error_type=_error_token(getattr(exc, "type", None)),
            provider_error_code=_error_token(getattr(exc, "code", None)),
            provider_error_field=field,
        )
    except Exception:  # noqa: BLE001 - a fact, never an error
        fields.update(
            provider_error_type="unfit",
            provider_error_code="unfit",
            provider_error_field="unfit",
        )
    return fields


def _echo_record_evidence(
    control: _InvocationControl, result: Any,
) -> dict[str, Any]:
    """The echo's record part for one SDK debug dump.

    The provider error's fields go into the error block only when the call
    ended on an error with the status of the last provider error classified.
    """

    fields = control.provider_error
    error = getattr(result, "error", None)
    matches = (
        fields is not None
        and error is not None
        and getattr(error, "http_status", None) == fields["http_status"]
    )
    return {
        "tool_call_arguments": control.tool_call_arguments,
        "provider_error": (
            {key: value for key, value in fields.items() if key != "http_status"}
            if matches and fields is not None
            else None
        ),
    }


def _assistant_tool_call_message(
    msg: Any, tool_calls: Any, arguments: list[str],
) -> dict[str, Any]:
    """Render the assistant's tool-call turn as an OpenAI message dict.

    ``arguments`` holds each call's echoed arguments text, in order (see
    ``_tool_call_echo``); ids, names, content and reasoning are copied.
    The follow-up ``role=tool`` messages must reference the
    ``tool_call_id``s from this turn, so we echo the assistant message
    (content + tool_calls) back into the running list. Reasoning-capable
    providers also require their opaque ``reasoning_content`` to be replayed
    on the assistant turn before tool results (observed with Kimi K2.6 on
    the NVIDIA hub; Moonshot documents the same rule for the K3 series).
    Keep it in the provider conversation without exposing it in Crucible's
    user-visible transcript. Assistant turns without tool calls go back
    through ``_assistant_text_message``, which carries it the same way.
    """
    message = {
        "role": "assistant",
        "content": msg.content or "",
        "tool_calls": [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": echoed,
                },
            }
            for tc, echoed in zip(tool_calls, arguments, strict=True)
        ],
    }
    reasoning_content = _message_reasoning_content(msg)
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    return message


def _assistant_text_message(msg: Any, text: str) -> dict[str, Any]:
    """Render an assistant turn without tool calls for provider replay.

    Moonshot (K3 series) and DeepSeek document that the complete assistant
    message, including ``reasoning_content``, is sent back on the next
    request for turns without a tool call too.  The key is omitted when the
    provider sent no reasoning.  The reasoning stays in the provider
    conversation and never enters Crucible's transcript.
    """
    message: dict[str, Any] = {"role": "assistant", "content": text}
    reasoning_content = _message_reasoning_content(msg)
    if reasoning_content is not None:
        message["reasoning_content"] = reasoning_content
    return message


def _message_reasoning_content(message: Any) -> str | None:
    """Read opaque reasoning needed only for provider conversation replay."""

    reasoning_content = getattr(message, "reasoning_content", None)
    if isinstance(reasoning_content, str):
        return reasoning_content

    provider_fields = getattr(message, "provider_specific_fields", None)
    if isinstance(provider_fields, Mapping):
        reasoning_content = provider_fields.get("reasoning_content")
    elif provider_fields is not None:
        reasoning_content = getattr(provider_fields, "reasoning_content", None)
    return reasoning_content if isinstance(reasoning_content, str) else None
