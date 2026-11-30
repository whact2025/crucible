# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Drivers of the two gateway kinds: the hosted gateway and a local server.

Both build the backend exactly as a workflow does, with ``resolve_for_role``
on the column's shipped routing file, and answer it from the scripted
loopback provider in the OpenAI chat-completions dialect. The adapter, the
root ``openai`` SDK with its own transport, the in-process tool loop and a
real socket all run; no product name is patched.

- **hosted**: the route's endpoint variable expands to the production gateway
  URL, so the host-keyed feature profile and the route's shims stay on. The
  origin redirect (:mod:`..tap`) answers that origin on loopback. Bypassed:
  DNS, TLS, the gateway.
- **local**: the route's endpoint variable expands to the loopback provider.
  Nothing is patched; only the model server is bypassed.

The seam canary of a column fails unless the request is the SDK's own: the
documented path, the installed SDK's user agent, a bearer credential (the
route's, where the route has one) and the host the client addressed
(production behind the redirect, loopback for the local kind).

Chat completions keeps no conversation, so the dialect states what each
request must replay of the earlier rounds (:func:`replay_problems`), for the
scenarios that attach a ToolSet.
"""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, Sequence
from urllib.parse import urlsplit

from crucible.backends.config import load_routing, resolve_for_role

from .. import columns as matrix_columns
from .. import declarations, netguard, tap
from .. import envelopes as envelope_files
from ..columns import CANARY_CREDENTIAL, COLUMN_PRODUCT, Column
from ..provider import (
    LoopbackProvider,
    Reply,
    SeenRequest,
    SentCall,
    answered_from,
    cut_inside,
    require_cut_in_body,
    stated_cap,
)
from ..script import (
    Call,
    Cut,
    Drop,
    Empty,
    Malformed,
    ProviderScript,
    Reason,
    Refuse,
    Say,
    ServedAs,
    Stall,
    Step,
)
from ..toolsets import BINDINGS
from .base import (
    GUARD_POLICY,
    Cancellation,
    Lens,
    MatrixSetupError,
    close_when,
    refuse_the_scripted_credential,
    register,
)

_SDK = "openai"
_CREATED = 1_700_000_000
# The behaviour class of each form of refusal: one envelope per form.
REFUSALS = {
    "content_filter": "refusal_content_filter",
    "refusal_part": "refusal_part",
    "http_policy": "refusal_http_policy",
}
# The behaviour class of a reply that reasons and shows no text, and what
# the model is scripted to have thought in it. It never reaches a result.
REASONING_ONLY = "reasoning_only"
REASONING_TEXT = "matrix reasoning that is never shown [canary-reasoning-5c1d]"
# The behaviour class of a reply that is no terminal of its wire.
MALFORMED = "malformed_terminal"
# The behaviour classes of a reply the provider ended at the cap on the
# tokens of the response, and of a clean stop that produced nothing.
OUTPUT_CUT = "output_cut"
EMPTY_COMPLETION = "empty_completion"
# The two spellings of the cap on the tokens of a response in a
# chat-completions request: the one the SDK types as current, then its
# older alias.
RESPONSE_CAP_FIELDS = ("max_completion_tokens", "max_tokens")


def response_cap(payload: Mapping[str, Any]) -> int | None:
    """The cap on the tokens of the response a chat-completions request carries."""

    for name in RESPONSE_CAP_FIELDS:
        if name in payload:
            return stated_cap(payload[name])
    return None


def _text(content: Any) -> str:
    """The text of one chat message's content: a string, or text parts."""

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return ""


def _shape(message: Mapping[str, Any]) -> dict[str, Any]:
    """What one chat message is to the conversation: its role and its call ids."""

    role = str(message.get("role", ""))
    calls = message.get("tool_calls")
    return {
        "role": role,
        # The calls an assistant turn asks for, in its order.
        "asks": [
            str(call.get("id", ""))
            for call in (calls if isinstance(calls, list) else ())
            if isinstance(call, dict)
        ],
        # The call a tool message answers.
        "answers": str(message.get("tool_call_id", "")) if role == "tool" else None,
    }


class OpenAIChatDialect:
    """The OpenAI chat-completions wire, one JSON request and reply per round."""

    name = "openai_chat"
    path = "/v1/chat/completions"
    # ``max_completion_tokens``, or ``max_tokens``, in the body of a request.
    response_cap_field = True

    def __init__(self, provider: str, *, host: str | None, route_credential: bool) -> None:
        self._provider = provider
        # The host the client must have addressed; ``None`` means loopback.
        self._host = host
        # Whether the route itself carries the credential the canary knows.
        self._route_credential = route_credential

    @property
    def user_agent(self) -> str:
        """What the installed SDK names itself: read, never typed."""

        return f"OpenAI/Python {importlib.metadata.version(_SDK)}"

    def envelope_names(self) -> tuple[str, ...]:
        return tuple(
            f"{self.name}/{self._provider}.{behaviour}"
            for behaviour in (
                "completion",
                "tool_call",
                REASONING_ONLY,
                *REFUSALS.values(),
                MALFORMED,
                OUTPUT_CUT,
                EMPTY_COMPLETION,
            )
        )

    def parse(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str],
        body: bytes,
        *,
        credential: str,
    ) -> SeenRequest:
        lowered = {name.lower(): value for name, value in headers.items()}
        try:
            payload = json.loads(body.decode("utf-8")) if body else {}
        except (UnicodeDecodeError, json.JSONDecodeError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        messages = [
            item for item in payload.get("messages") or () if isinstance(item, dict)
        ]
        last_model_turn = max(
            (index for index, item in enumerate(messages) if item.get("role") == "assistant"),
            default=-1,
        )
        authorization = lowered.get("authorization", "")
        response_format = payload.get("response_format")
        return SeenRequest(
            method=method,
            path=path,
            user_agent=lowered.get("user-agent", ""),
            credential_ok=(
                authorization == f"Bearer {credential}"
                if self._route_credential
                else authorization.startswith("Bearer ") and len(authorization) > 7
            ),
            model=str(payload.get("model", "")),
            system="\n".join(
                _text(item.get("content")) for item in messages if item.get("role") == "system"
            ),
            user="\n".join(
                _text(item.get("content")) for item in messages if item.get("role") == "user"
            ),
            tools=tuple(
                str(item.get("function", {}).get("name", ""))
                for item in payload.get("tools") or ()
                if isinstance(item, dict)
            ),
            # The history is replayed in full on every request: what answers
            # the last reply is what follows the last model turn.
            tool_results=tuple(
                (str(item.get("tool_call_id", "")), _text(item.get("content")))
                for item in messages[last_model_turn + 1 :]
                if item.get("role") == "tool"
            ),
            # The wire has no field for a turn count or a spend ceiling.
            turn_control=None,
            budget_control=None,
            schema_field=(
                isinstance(response_format, dict)
                and response_format.get("type") == "json_schema"
            ),
            host=lowered.get("host", ""),
            # The shape of the conversation the request carries: roles and
            # call ids, no text.
            evidence={"messages": [_shape(item) for item in messages]},
            response_cap=response_cap(payload),
        )

    def seam_problems(self, seen: SeenRequest) -> list[str]:
        """Why this request cannot be the SDK's own request for this route."""

        problems: list[str] = []
        if seen.path != self.path:
            problems.append(f"request path {seen.path!r}, not {self.path!r}")
        if seen.user_agent != self.user_agent:
            problems.append(
                f"user agent {seen.user_agent!r}, not the installed SDK's "
                f"{self.user_agent!r}"
            )
        if not seen.credential_ok:
            problems.append(
                "the canary credential is not in the Authorization header"
                if self._route_credential
                else "the Authorization header carries no bearer credential"
            )
        if self._host is None:
            if not netguard.is_loopback_host(urlsplit(f"//{seen.host}").hostname):
                problems.append(f"the client addressed {seen.host!r}, not loopback")
        elif seen.host != self._host:
            problems.append(
                f"the client addressed {seen.host!r}, not the production host "
                f"{self._host!r}: the request did not come through the redirect"
            )
        return problems

    def replay_problems(
        self, requests: Sequence[SeenRequest], calls: Sequence[SentCall]
    ) -> list[str]:
        """The stateless-replay rule of the wire, for the cells of both kinds.

        The scripted provider answers on position and call ids alone, so it
        answers a conversation that a real endpoint refuses. The provider
        applies this rule to the scripted exchange when it ends, and the
        scenarios with a ToolSet report what it names.
        """

        return replay_problems(requests, calls)

    def foreign_messages(self, requests: Sequence[SeenRequest]) -> list[str]:
        """What the requests of a call carry beside prompt, model turns and tool results."""

        return foreign_messages(requests)

    def render(self, step: Step, seen: SeenRequest, call_id: str) -> Reply:
        served = seen.model
        if isinstance(step, ServedAs):
            served = seen.model + step.suffix
            step = step.step
        if isinstance(step, Stall):
            # The request is taken and never answered: not a byte travels,
            # nothing is billed and no model is named. No envelope stands
            # behind it, because there is no reply.
            return Reply(200, None, held=True, marker=step.marker)
        if isinstance(step, Malformed):
            # The wire carries one document per reply, so a reply that is no
            # terminal is a complete document without a turn: a 200 whose
            # list of choices is empty. It states no usage, so none is billed.
            envelope = envelope_files.load(f"{self.name}/{self._provider}.{MALFORMED}")
            body = envelope.fill(
                {
                    "response_id": f"chatcmpl-{call_id}",
                    "created": _CREATED,
                    "served_model": served,
                }
            )
            return Reply(envelope.status, body, None, served, None, envelope.name)
        if isinstance(step, (Say, Drop)):
            behaviour, call = "completion", None
            slots: dict[str, Any] = {"text": step.text}
        elif isinstance(step, Reason):
            behaviour, call = REASONING_ONLY, None
            # Every output token of such a reply is a reasoning token.
            slots = {
                "reasoning_text": REASONING_TEXT,
                "reasoning_tokens": step.usage.output_tokens,
            }
        elif isinstance(step, Call):
            binding = BINDINGS[step.slot]
            arguments = dict(binding.arguments if step.args is None else step.args)
            if step.malformed is not None:
                arguments = {}
            behaviour, call = "tool_call", (step.slot, call_id, arguments)
            slots = {
                "call_id": call_id,
                "tool_name": binding.name,
                # The wire carries the arguments as a JSON document in a
                # string, so it also carries a text that is none.
                "tool_arguments": (
                    json.dumps(arguments, sort_keys=True)
                    if step.malformed is None
                    else step.malformed
                ),
            }
        elif isinstance(step, Refuse):
            behaviour, call, slots = REFUSALS[step.form], None, {}
        elif isinstance(step, Cut):
            # The document of an answer that ends at the cap: the text that
            # was produced, the cap as the finish reason, and its usage.
            behaviour, call, slots = OUTPUT_CUT, None, {"text": step.text}
        elif isinstance(step, Empty):
            # The document of an answer in which nothing was produced.
            behaviour, call, slots = EMPTY_COMPLETION, None, {}
        else:
            raise MatrixSetupError(
                f"the {self.name} dialect does not render {type(step).__name__} yet; "
                "the scenario that needs it adds the envelope with its liar"
            )
        envelope = envelope_files.load(f"{self.name}/{self._provider}.{behaviour}")
        if envelope.status != 200:
            # A request the service rejects is answered with its error object
            # alone: nothing is billed and no model is named.
            return Reply(envelope.status, envelope.fill(slots), envelope=envelope.name)
        if isinstance(step, Drop):
            return self._dropped(step, envelope, slots, served, call_id)
        usage = step.usage
        slots.update(
            response_id=f"chatcmpl-{call_id}",
            created=_CREATED,
            served_model=served,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.input_tokens + usage.output_tokens,
        )
        return Reply(
            envelope.status,
            envelope.fill(slots),
            usage,
            served,
            call,
            envelope.name,
            call_malformed=isinstance(step, Call) and step.malformed is not None,
        )

    def _dropped(
        self,
        step: Drop,
        envelope: envelope_files.Envelope,
        slots: dict[str, Any],
        served: str,
        call_id: str,
    ) -> Reply:
        """The document of a plain completion, cut inside its answer text.

        The headers announce the whole document and the connection goes away
        in the middle of the text. No document arrives, so the reply names
        no model and states no usage: the counters of the part that never
        travels are fillers.
        """

        require_cut_in_body(self.name, step)
        slots.update(
            response_id=f"chatcmpl-{call_id}",
            created=_CREATED,
            served_model=served,
            input_tokens=0,
            output_tokens=0,
            total_tokens=0,
        )
        body = envelope.fill(slots)
        payload = json.dumps(body).encode("utf-8")
        return Reply(
            envelope.status,
            body,
            envelope=envelope.name,
            raw=payload,
            cut=cut_inside(payload, step.text),
        )


def conversation(seen: SeenRequest) -> list[str]:
    """The conversation a request carries, one word per message.

    The role of the message, with the call ids of an assistant turn that asks
    for tools and of the tool message that answers one:
    ``system, user, assistant[call-1], tool[call-1]``.
    """

    words: list[str] = []
    for message in seen.evidence.get("messages") or ():
        ids = [message["answers"]] if message["role"] == "tool" else message["asks"]
        words.append(message["role"] + (f"[{', '.join(ids)}]" if ids else ""))
    return words


_PROMPT_ROLES = ("system", "user")
_TURN_ROLES = ("assistant", "tool")


def foreign_messages(requests: Sequence[SeenRequest]) -> list[str]:
    """The messages of a call that are neither its prompt, a model turn nor a tool result.

    Every request of the wire carries the conversation. It opens with the
    workflow's prompt: at most one system and one user message, the same in
    every request of the call. After the first turn of the model come only
    turns of the model (``assistant``) and results of the tools it called
    (``tool``). A message of another role there, or an opening that is not
    the first request's, is the client's own word to the model: the wire
    takes it (see :func:`replay_problems`), and the workflow never sees it.

    A request that matched no scripted step is not judged: it is an extra
    request, which clause C0 reports.
    """

    problems: list[str] = []
    opening: list[str] | None = None
    for index, request in enumerate(requests):
        if not request.matched:
            continue
        roles = [str(message["role"]) for message in request.evidence.get("messages") or ()]
        first_turn = next(
            (place for place, role in enumerate(roles) if role in _TURN_ROLES), len(roles)
        )
        head, rest = roles[:first_turn], roles[first_turn:]
        why: list[str] = []
        if opening is None:
            opening = head
            if any(role not in _PROMPT_ROLES or head.count(role) > 1 for role in head):
                why.append(
                    f"it opens with {head}: more than the one system and the one "
                    "user message of a workflow's prompt"
                )
        elif head != opening:
            why.append(f"it opens with {head}, the first request of the call with {opening}")
        other = [role for role in rest if role not in _TURN_ROLES]
        if other:
            why.append(
                f"{len(other)} message(s) of the role(s) {sorted(set(other))} follow "
                "the first turn of the model"
            )
        if why:
            problems.append(
                f"request {index + 1} carries {', '.join(conversation(request))}: "
                + "; ".join(why)
            )
    return problems


def replay_problems(
    requests: Sequence[SeenRequest], calls: Sequence[SentCall]
) -> list[str]:
    """Why the requests of one call do not replay the conversation in full.

    The wire keeps no conversation. The first request of a call carries the
    opening messages, the prompts, and nothing of a tool round. Every later
    request begins with the same opening and carries each earlier reply that
    asked for a tool, in order, as the assistant turn that names the call
    directly followed by the tool message that answers it (where one turn
    names several calls, by one tool message for each). A real endpoint
    refuses a tool message that answers no call of the assistant turn before
    it, and an assistant turn whose calls are not all answered.

    What else the client says is its own and the wire takes it: a user
    message between two rounds or after the last one (the instruction of a
    forced finalisation) and an assistant turn without a tool call (the draft
    before a schema finalisation).

    ``requests`` are all requests of the exchange in order, as the provider
    ledger keeps them; a tool call names the request it answered by its index
    there. A request that matched no scripted step is not judged: it is an
    extra request, which clause C0 reports.
    """

    problems: list[str] = []
    opening: list[str] | None = None
    for index, request in enumerate(requests):
        if not request.matched:
            continue
        messages = list(request.evidence.get("messages") or ())
        roles = [message["role"] for message in messages]
        why: list[str] = []
        if opening is None:
            # The prompts: what precedes the first turn of the model.
            first_turn = next(
                (place for place, role in enumerate(roles) if role in ("assistant", "tool")),
                len(roles),
            )
            opening = roles[:first_turn]
        elif roles[: len(opening)] != opening:
            why.append(f"it does not begin with the opening messages ({', '.join(opening)})")
        rounds: list[str] = []
        at = 0
        while at < len(messages):
            message = messages[at]
            at += 1
            if message["role"] == "tool":
                why.append(
                    f"the tool message for {message['answers']} follows no assistant "
                    "turn that asked for it"
                )
            elif message["role"] == "assistant" and message["asks"]:
                results: list[str] = []
                while at < len(messages) and messages[at]["role"] == "tool":
                    results.append(messages[at]["answers"])
                    at += 1
                if sorted(results) != sorted(message["asks"]):
                    why.append(
                        f"the assistant turn that asked for {message['asks']} is "
                        f"followed by the results of {results}"
                    )
                rounds.extend(message["asks"])
        answered = [call.call_id for call in calls if call.request_index < index]
        if rounds != answered:
            why.append(
                f"it replays the tool rounds {rounds} where the provider had asked "
                f"for {answered}"
            )
        if why:
            problems.append(
                f"request {index + 1} carries {', '.join(conversation(request))}: "
                + "; ".join(why)
            )
    return problems


# Where the adapter takes its key from when it is built for a route that
# names none, in its order: the key variable of a local endpoint, then the
# variable of the hosted gateway. The module text of the adapter documents
# both; they are public names of the environment, not names of the product.
KEY_VARIABLES: tuple[str, ...] = ("CRUCIBLE_LOCAL_API_KEY", "INFER_AUTH_TOKEN")


@dataclass
class _Bound:
    backend: Any
    provider: LoopbackProvider
    log_dirs: tuple[Path, ...]
    # The adapter holds no token beside the route's credential.
    secrets: tuple[str, ...] = ()
    tool_path: Literal["function_call", "mcp_bridge", "control_channel"] = "function_call"

    def cancel_when(self, marker: str) -> Cancellation:
        return close_when(self.provider, self.backend, marker)

    def children(self) -> tuple[int, ...]:
        return ()  # the adapter runs in this process


class _GatewayDriver:
    """What the two gateway kinds share: routing, the dialect, the bound backend."""

    kind: str
    provider: str
    bypassed_layers: tuple[str, ...]
    dialect: str = OpenAIChatDialect.name
    fidelity: Literal["wire", "worker_protocol"] = "wire"
    # The origin redirect patches httpx's transports, not a product name.
    private_seams: tuple[str, ...] = ()
    # The client of the route lives in the test process and nothing is
    # started for a call: some tens of milliseconds on an idle machine, and
    # a second or two for the first call of a busy process.
    startup_seconds: float = 5.0

    @property
    def inexpressible(self) -> Mapping[str, str]:
        """What the inventory pins not expressible on this kind: its rows only."""

        from .. import cells  # noqa: PLC0415 - cells imports the drivers

        return {
            f"{row['scenario']}/{row['step']}": row["reason"]
            for row in cells.load_inventory().not_expressible
            if row["kind"] == self.kind
        }

    @property
    def envelopes(self) -> tuple[str, ...]:
        return self._dialect().envelope_names()

    def answers(self, script: ProviderScript) -> tuple[str, ...]:
        return answered_from(self._dialect(), script)

    def preflight(self) -> None:
        for module in (_SDK, "httpx"):
            if importlib.util.find_spec(module) is None:
                raise MatrixSetupError(
                    f"kind {self.kind} needs the root environment's {module!r}; "
                    "run `uv sync --frozen --group dev --extra codex-app-server`"
                )

    def overlay(self, column: Column, env: Mapping[str, str]) -> Mapping[str, str]:
        return {}  # the shipped route is used as it is

    def _dialect(self) -> OpenAIChatDialect:
        raise NotImplementedError

    def _endpoint(self, provider: LoopbackProvider) -> Mapping[str, str]:
        """What the route's endpoint variable expands to for this cell."""

        return {}

    def _redirect(
        self, stack: contextlib.ExitStack, provider: LoopbackProvider
    ) -> tap.TapRecord | None:
        return None

    def _take_credential_away(self, column: Column, role: str) -> None:
        """Leave the route of ``role`` without its credential, before routing builds it."""

        raise MatrixSetupError(
            f"column {column.id}: a route of this kind names its key as a variable "
            "that routing binds while it loads the file and refuses when it is "
            "unset, and the adapter routing builds reads no credential later: no "
            "backend that routing built can be without its credential "
            "(inventory.yaml pins the scenario not expressible on the kind)"
        )

    def _require_no_credential(self, column: Column) -> None:
        """Refuse to build a backend that would hold a credential all the same."""

    @contextlib.contextmanager
    def open(
        self,
        column: Column,
        *,
        capability: str,
        lens: Lens,
        script: ProviderScript,
        tmp_path: Path,
        without_credential: bool = False,
    ) -> Iterator[_Bound]:
        if column.kind != self.kind:
            raise MatrixSetupError(f"column {column.id} is not of kind {self.kind}")
        log_dir, cwd = tmp_path / "backend-logs", tmp_path / "backend-cwd"
        cwd.mkdir(parents=True, exist_ok=True)
        role = matrix_columns.ROLE_BY_CAPABILITY[capability]
        with contextlib.ExitStack() as stack:
            provider = stack.enter_context(
                LoopbackProvider(script, credential=CANARY_CREDENTIAL, dialect=self._dialect())
            )
            stack.enter_context(
                matrix_columns.scripted_environment(**self._endpoint(provider))
            )
            if without_credential:
                # The scripted environment puts every variable back when the
                # backend is closed.
                self._take_credential_away(column, role)
                self._require_no_credential(column)
            record = self._redirect(stack, provider)
            # The boundary of the matrix: exactly what a workflow calls.
            backend = resolve_for_role(
                role,
                routing=load_routing(config_path=column.routing_path(COLUMN_PRODUCT)),
                capability=capability,
                native_shell=False,
                allow_trusted_project_instructions=False,
                cwd=str(cwd),
                log_dir=log_dir,
                limit_policy=GUARD_POLICY if lens == "guarded" else None,
            )
            try:
                yield _Bound(backend, provider, log_dirs=(log_dir,))
            finally:
                with contextlib.suppress(Exception):
                    backend.close()  # the runner has observed close() already
                if record is not None and record.violations:
                    # An SDK wraps what its transport raises; the record decides.
                    raise MatrixSetupError(
                        f"column {column.id}: a request left for another origin "
                        f"than the route's: {'; '.join(record.violations)}"
                    )
            if without_credential:
                # The route reads its credential when the backend is built,
                # so the state is shown by what the backend then sent.
                refuse_the_scripted_credential(column, provider)


class HostedGatewayDriver(_GatewayDriver):
    """The hosted gateway: production URL in the route, answered on loopback."""

    kind = matrix_columns.HOSTED_GATEWAY_KIND
    provider = "gateway"
    bypassed_layers: tuple[str, ...] = (
        "DNS and TLS (the origin redirect answers the production origin on loopback)",
        "the gateway and its models (replies are scripted envelopes)",
    )

    def _production(self) -> str:
        return matrix_columns.SCRIPTED_ENV[matrix_columns.ENDPOINT_ENV[self.kind]]

    def _dialect(self) -> OpenAIChatDialect:
        return OpenAIChatDialect(
            self.provider, host=urlsplit(self._production()).netloc, route_credential=True
        )

    def _redirect(
        self, stack: contextlib.ExitStack, provider: LoopbackProvider
    ) -> tap.TapRecord | None:
        return stack.enter_context(tap.redirect(self._production(), provider.url))


class LocalGatewayDriver(_GatewayDriver):
    """A local model server: the route's endpoint is the loopback provider."""

    kind = matrix_columns.LOCAL_GATEWAY_KIND
    provider = "local"
    bypassed_layers: tuple[str, ...] = (
        "the model server (replies are scripted envelopes)",
    )

    def _dialect(self) -> OpenAIChatDialect:
        # The shipped local route carries no credential of its own.
        return OpenAIChatDialect(self.provider, host=None, route_credential=False)

    def _endpoint(self, provider: LoopbackProvider) -> Mapping[str, str]:
        return {matrix_columns.ENDPOINT_ENV[self.kind]: f"{provider.url}/v1"}

    def _take_credential_away(self, column: Column, role: str) -> None:
        """Take away what the scripted environment set of the adapter's key variables.

        The shipped route of the kind names no key. The adapter then takes
        one when it is built: from the variables of :data:`KEY_VARIABLES`,
        in that order, and failing both it holds a placeholder. That build
        is the one moment the route reads a credential, so the variables are
        taken away before routing builds the adapter.
        """

        path = column.routing_path(COLUMN_PRODUCT)
        named = declarations.credential_variable(path, role)
        if named is not None:
            raise MatrixSetupError(
                f"column {column.id}: the route of role {role!r} names the variable "
                f"{named} for its key: its credential is not what the adapter finds "
                "when it is built, and this driver cannot take it away"
            )
        for name in KEY_VARIABLES:
            if name in matrix_columns.SCRIPTED_ENV:
                os.environ.pop(name, None)

    def _require_no_credential(self, column: Column) -> None:
        held = [name for name in KEY_VARIABLES if os.environ.get(name, "").strip()]
        if held:
            raise MatrixSetupError(
                f"column {column.id}: {held} would give the adapter a key when routing "
                "builds it: the route is not without its credential"
            )


register(HostedGatewayDriver())
register(LocalGatewayDriver())
