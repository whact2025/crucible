# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Private, run-local receipts for serial Codex adapter dispatches.

A START reserves one _invoke_once boundary. It says nothing about whether
the provider accepted a turn. Only the owning adapter supplies a terminal.
The workflow keeps the recorder open past backend cleanup for a final check
under its publication lock. The digest chain identifies evidence, never
authorization to advance or permission to resume an interrupted dispatch.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator

from assay import BackendPolicy, Invocation, InvocationResult, Usage, UsagePricingEvidence
from assay.canonical import hash_record, serialize
from crucible.common.authority_io import (
    _open_exact_directory,
    descriptor_mount_id,
    read_exact_regular_at,
)

from ._physical_telemetry import PhysicalUsageAttempt, capture_physical_usage
from ._sdk_debug import _DebugReceipt, _write_private_atomic_at
from .capabilities import validate_toolset_capability
from .features import feature_profile_digest
from .pricing import pricing_for_model

if TYPE_CHECKING:
    from .codex import CodexBackend


_SCHEMA = "crucible.attempt-receipts.v1"
_DIGEST = re.compile(r"sha256:[0-9a-f]{64}")
_TAG = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_RECEIPTS = "attempt_receipts"
_ARTIFACTS = "sdk_artifacts"
_MAX_DISPATCHES = 256
_MAX_RECEIPT = 1024 * 1024
_ACTIVE: ContextVar[_Call | None] = ContextVar("codex_attempt_call", default=None)


class AttemptReceiptError(RuntimeError):
    """A dispatch or its evidence cannot be admitted."""


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise AttemptReceiptError(reason)


def _digest(data: bytes) -> str:
    return "sha256:" + hashlib.sha256(data).hexdigest()


def _directory_identity(fd: int) -> tuple[int, ...]:
    meta = os.fstat(fd)
    _require(meta.st_uid == os.getuid(), "directory_owner")
    return meta.st_dev, meta.st_ino, meta.st_mode, descriptor_mount_id(fd)


class AttemptRecorder:
    """One exclusive, non-resumable run. File names are generated here."""

    def __init__(
        self, run_dir: Path, *, run_id: str, spec_digest: str, routing_digest: str
    ) -> None:
        self._root = Path(run_dir).absolute()
        _require(
            run_id == self._root.name and bool(_TAG.fullmatch(run_id))
            and all(_DIGEST.fullmatch(d) for d in (spec_digest, routing_digest)),
            "invalid_run_identity",
        )
        self._tags = dict(
            schema_version=_SCHEMA, run_id=run_id, spec_digest=spec_digest,
            routing_digest=routing_digest,
        )
        self._stack = ExitStack()
        self._dirs: dict[str, int] = {}
        self._routes: dict[str, tuple[CodexBackend, str]] = {}
        self._files: dict[str, dict[str, str]] = {
            "": {}, _RECEIPTS: {}, _ARTIFACTS: {},
        }
        self._failure: str | None = None
        self._head: str | None = None
        self._calls = self._dispatches = self._terminals = self._ended = 0
        self._open = False

    def _latch(self, kind: str) -> None:
        self._failure = self._failure or kind

    @contextmanager
    def _checked(self) -> Iterator[None]:
        try:
            yield
        except AttemptReceiptError as exc:
            self._latch(str(exc))
            raise
        except Exception:
            self._latch("receipt_io")
            raise AttemptReceiptError("receipt_io") from None

    def __enter__(self) -> AttemptRecorder:
        try:
            with self._checked():
                _require(not self._dirs, "reused_recorder")
                for name in self._files:
                    if name:
                        os.mkdir(name, mode=0o700, dir_fd=self._dirs[""])
                    fd = _open_exact_directory(self._root / name)
                    self._stack.callback(os.close, fd)
                    self._dirs[name] = fd
                    if name:
                        _require(stat.S_IMODE(os.fstat(fd).st_mode) == 0o700, "directory_mode")
                    os.fsync(fd)
                os.fsync(self._dirs[""])
                self._open = True
                self._check_files()
        except BaseException:
            self._open = False
            self._stack.close()
            raise
        return self

    def __exit__(self, *_exc: object) -> None:
        self._open = False
        self._stack.close()

    def _check_files(self) -> None:
        """Compare with trusted emitted hashes, including exact file inventory."""
        _require(self._open, "recorder_closed")
        for name, fd in self._dirs.items():
            if name:
                _require(stat.S_IMODE(os.fstat(fd).st_mode) == 0o700, "directory_mode")
            expected = self._files[name]
            seen = 0
            with os.scandir(fd) as entries:
                for entry in entries:
                    if not name and not (
                        entry.name.startswith("sdk_") and entry.name.endswith("_codex.json")
                    ):
                        continue
                    _require(entry.name in expected, "unexpected_evidence")
                    seen += 1
            _require(seen == len(expected), "missing_evidence")
            for leaf, digest in expected.items():
                payload, meta = read_exact_regular_at(
                    fd, leaf, expected_mode=0o600, allow_empty=False,
                    maximum=_MAX_RECEIPT if name == _RECEIPTS else 16 * 1024 * 1024,
                )
                _require(meta.st_uid == os.getuid() and _digest(payload) == digest, "changed_evidence")
            rebound = _open_exact_directory(self._root / name)
            try:
                _require(_directory_identity(rebound) == _directory_identity(fd), "directory_replaced")
            finally:
                os.close(rebound)

    def _publish(self, record: dict[str, Any]) -> str:
        files = self._files[_RECEIPTS]
        seq = len(files)
        name = f"{seq:06d}_{record['kind']}.json"
        payload = serialize({**self._tags, "sequence": seq, "previous": self._head, **record})
        _require(len(payload) <= _MAX_RECEIPT, "receipt_size")
        fd = self._dirs[_RECEIPTS]
        _write_private_atomic_at(fd, name, payload)
        os.fsync(fd)
        self._head = files[name] = _digest(payload)
        return self._head

    def _append(self, record: dict[str, Any]) -> str:
        files = self._files[_RECEIPTS]
        name = f"{len(files):06d}_{record['kind']}.json"
        digest = self._publish(record)
        _require(bool(digest) and digest == files.get(name) == self._head, "unpublished_receipt")
        self._check_files()
        return digest

    def _ready(self) -> None:
        _require(self._failure is None, self._failure or "receipt_failure")
        self._check_files()

    def verify(self) -> None:
        """Recheck the entire run before another call and before publication."""
        with self._checked():
            self._ready()
            _require(
                0 < self._calls == self._ended
                and self._calls <= self._dispatches == self._terminals,
                "incomplete_inventory",
            )

    def summary(self) -> dict[str, Any]:
        return {
            **self._tags,
            "logical_calls": self._calls,
            "dispatches": self._dispatches,
            "terminals": self._terminals,
            "complete": (
                self._failure is None and 0 < self._calls == self._ended
                and self._calls <= self._dispatches == self._terminals
            ),
            "receipt_root": self._head,
            "failure_kind": self._failure,
        }

    def call(
        self, *, role: str, backend: CodexBackend,
        check_bindings: Callable[[], None] | None = None,
    ) -> _Call:
        return _Call(self, role, backend, check_bindings)

    def check_route(self, *, role: str, backend: CodexBackend) -> None:
        """Bind each role before transport, then require that same adapter."""
        from .codex import CodexBackend

        with self._checked():
            _require(
                type(backend) is CodexBackend and backend.transport == "legacy_app_server"
                and backend.capability in {"text", "read_only"} and not backend._native_shell
                and backend._sdk_sink.backend_name == backend.name == "codex"
                and backend._sdk_sink.log_dir is not None
                and backend._sdk_sink.log_dir.absolute() == self._root
                and bool(_TAG.fullmatch(role)) and bool(_TAG.fullmatch(backend.model)),
                "unsupported_recorder_route",
            )
            validate_toolset_capability(backend.capability, backend._mcp_toolset)
            identity = hash_record((
                backend.name, backend.model, backend._effort, backend.capability,
                feature_profile_digest(backend.features), backend._attached_tool_authority_digest(),
                pricing_for_model(backend.model),
            ))
            _require(
                all(role == key or bound is not backend for key, (bound, _) in self._routes.items())
                and self._routes.setdefault(role, (backend, identity)) == (backend, identity),
                "changed_role",
            )


def current_call(backend: CodexBackend) -> _Call | None:
    call = _ACTIVE.get()
    if call is not None:
        _require(call.backend is backend, "crossed_backend")
    return call


# Codex constructs all of these labels itself. A new or unbounded free-text
# field must never be silently copied into a receipt.
_ERRORS = {
    "transport", "budget_exhausted", "max_turns", "content_rejected",
    "cancellation", "incomplete_evidence", "stale_conversation",
}
_LABELS = {
    "usage": {"complete", "partial", "cost_upper_bound", "unbilled_thread_start"},
    "cancellation": {"external"},
    "retry": _ERRORS,
    "limit": {"budget_usd", "max_turns", "deadline", "tool_dispatch_budget", "delegation_authority"},
    "terminal": {
        "end_turn", "cancelled", "error", "max_turns", "budget_exhausted",
        "tool_budget_exhausted", "tool_dispatch_terminal", "tool_mutation_indeterminate",
        "timeout", "stale_conversation", "delegation_forbidden",
    },
}


def _projection(result: InvocationResult | None) -> dict[str, Any] | None:
    if result is None:
        return None
    trace = result.execution_trace
    events = None if trace is None else trace.events
    _require(result.stop_reason in _LABELS["terminal"], "unknown_stop_reason")
    for event in events or ():
        _require(
            event.parent_id is None and event.child_id is None and (
                bool(re.fullmatch(r"codex_app_server(?:_attempt_\d{1,3})?", event.name or ""))
                if event.kind == "request" else event.name in _LABELS.get(event.kind, set())
            ),
            "unknown_event",
        )
    error = result.error
    if error is not None:
        _require(error.kind in _ERRORS and type(error.retriable) is bool, "unknown_error")
    return {
        "events": events,
        "reply_digest": hash_record(result.final_message),
        "stop_reason": result.stop_reason,
        "error_kind": error.kind if error else None,
        "retriable": error.retriable if error else None,
        "completeness": result.completeness,
        "usage": asdict(result.usage),
        "pricing_evidence": result.pricing_evidence,
        "feature_profile_digest": trace.feature_profile_digest if trace else None,
        "tool_authority_digest": trace.tool_authority_digest if trace else None,
    }


class _Call:
    """One logical call, also retaining a debit if the caller sees a raise."""

    def __init__(
        self, owner: AttemptRecorder, role: str, backend: CodexBackend,
        check_bindings: Callable[[], None] | None,
    ) -> None:
        self.owner = owner
        self._check_bindings = check_bindings
        self.backend = backend
        self.role = role
        self.tags: dict[str, Any] = {}
        self._attempts: list[str] = []
        self._last: InvocationResult | None = None
        self._prefix: list[tuple[str, str | None]] = []
        self._retry_debt = False
        self._pending: _Dispatch | None = None
        self.failure_usage: tuple[Usage, UsagePricingEvidence] | None = None

    def _remember(self, result: InvocationResult | None) -> None:
        """Use one original or joined partial, never a cumulative diagnostic."""
        from .codex import _pricing_evidence_sum, _usage_observed, _usage_sum

        if result is None or not _usage_observed(result):
            return
        usage, pricing = self.failure_usage or (Usage(), None)
        self.failure_usage = (
            _usage_sum(usage, result.usage),
            _pricing_evidence_sum(pricing, result.pricing_evidence, force_incomplete=True),
        )

    def invoke(self, invocation: Invocation) -> InvocationResult:
        from .codex import _is_external_cancellation

        owner, backend = self.owner, self.backend
        with owner._checked():
            _require(
                not self.tags and _ACTIVE.get() is None and owner._calls == owner._ended,
                "nested_or_reused_call",
            )
            owner._ready()
            owner.check_route(role=self.role, backend=backend)
            # Never nest the qualification API or silently steal its usage.
            with capture_physical_usage("codex"):
                pass
            self.tags = {
                "logical_call": owner._calls, "role": self.role, "backend": backend.name,
                "transport": backend.transport, "model": backend.model,
                "role_digest": owner._routes[self.role][1],
                "request_digest": hash_record(invocation),
                "feature_profile_digest": feature_profile_digest(backend.features),
                "tool_authority_digest": backend._attached_tool_authority_digest(),
            }
            owner._calls += 1
        token = _ACTIVE.set(self)
        try:
            result = backend.invoke(invocation)
        except BaseException as exc:
            # Preserve the original exception (especially cancellation) even
            # when storage fails during unwind. Any open START remains blocking.
            kind = (
                "cancellation" if _is_external_cancellation(exc) else
                "receipt_failure" if isinstance(exc, AttemptReceiptError) else
                "interrupted" if not isinstance(exc, Exception) else "backend_raised"
            )
            try:
                if self._pending is not None:
                    self._pending.finish(None, None, raised=True)
            except Exception:
                owner._latch("unsettled_dispatch")
            owner._latch(kind)
            try:
                self._end(None, raised_kind=kind)
            except Exception:
                owner._latch("unsettled_call")
            raise
        finally:
            _ACTIVE.reset(token)
        self._end(result, budget=invocation.budget_usd)
        return result

    def start(
        self, attempt: int, invocation: Invocation, interrupted: list[InvocationResult],
        *, policy: BackendPolicy, remaining_budget: float | None,
    ) -> _Dispatch:
        owner = self.owner
        with owner._checked():
            owner._ready()
            if self._check_bindings is not None:
                self._check_bindings()
            owner.check_route(role=self.role, backend=self.backend)
            _require(
                self._pending is None and attempt == len(self._attempts)
                and owner._dispatches < _MAX_DISPATCHES
                and hash_record(invocation) == self.tags["request_digest"],
                "dispatch_identity",
            )
            if attempt:
                from .codex import _attempt_proven_unbilled

                previous = self._last
                _require(
                    previous is not None and previous.execution_trace is not None
                    and previous.error is not None and previous.error.retriable
                    and previous.error.kind != "cancellation",
                    "unjustified_retry",
                )
                self._prefix.extend(
                    (e.kind, e.name) for e in previous.execution_trace.events[:-1]
                )
                self._prefix.append(("retry", previous.error.kind))
                self._retry_debt |= not _attempt_proven_unbilled(previous)
                self._last = None
            dispatch = _Dispatch(self, attempt, interrupted)
            dispatch.start_digest = owner._append({
                **self.tags, "kind": "start", "attempt": attempt,
                "policy": policy, "remaining_budget_usd": remaining_budget,
                "pricing_digest": hash_record(dispatch.pricing),
            })
            owner._dispatches += 1
            self._pending = dispatch
            return dispatch

    def _matches_trace(self, result: InvocationResult, requests: int) -> bool:
        trace = result.execution_trace
        return (
            trace is not None and result.completeness.trace_complete
            and trace.backend == self.tags["backend"]
            and trace.requested_model == self.tags["model"]
            and trace.requested_effort == self.backend._effort
            and trace.feature_profile_digest == self.tags["feature_profile_digest"]
            and trace.tool_authority_digest == self.tags["tool_authority_digest"]
            and sum(event.kind == "request" for event in trace.events) == requests
            and sum(event.kind == "retry" for event in trace.events) == requests - 1
            and trace.events[-1].kind == "terminal" and trace.events[-1].name == result.stop_reason
        )

    def _matches_terminal(self, result: InvocationResult, budget: float | None) -> bool:
        """Verify the logical reply against the last original and ordered retries."""
        last = self._last
        if (
            self._retry_debt or last is None or last.execution_trace is None
            or result.execution_trace is None or result.final_message != last.final_message
            or result.transcript != last.transcript or result.conversation != last.conversation
        ):
            return False
        events = self._prefix + [
            (e.kind, e.name) for e in last.execution_trace.events[:-1] if e.kind != "cancellation"
        ]
        kind = getattr(result.error, "kind", None)
        if budget is not None and result.usage.cost_usd > budget:
            if kind != "budget_exhausted" or result.stop_reason != "budget_exhausted":
                return False
        elif result.stop_reason != last.stop_reason or result.error != last.error:
            return False
        if kind is None and result.stop_reason != "end_turn":
            return False
        # The adapter normalizes these boundaries when joining attempts.
        if kind == "budget_exhausted" and ("limit", "budget_usd") not in events:
            events.append(("limit", "budget_usd"))
        if kind == "max_turns" and result.stop_reason != "tool_budget_exhausted":
            if ("limit", "max_turns") not in events:
                events.append(("limit", "max_turns"))
        if kind == "cancellation":
            events.append(("cancellation", "external"))
        events.append(("terminal", result.stop_reason))
        return [(e.kind, e.name) for e in result.execution_trace.events] == events

    def _end(
        self, result: InvocationResult | None, *, raised_kind: str | None = None,
        budget: float | None = None,
    ) -> None:
        owner = self.owner
        with owner._checked():
            if self.failure_usage is None:
                self._remember(result)
            reconciled = (
                result is not None and self.failure_usage is not None
                and result.usage == self.failure_usage[0]
                and result.pricing_evidence is not None
                and result.pricing_evidence.segments == self.failure_usage[1].segments
            )
            matched = (
                reconciled and result is not None and bool(self._attempts) and self._pending is None
                and self._matches_trace(result, len(self._attempts))
                and self._matches_terminal(result, budget)
            )
            complete = (
                matched and result is not None and result.completeness.complete
                and result.pricing_evidence is not None and result.pricing_evidence.complete
                and owner._failure is None
            )
            owner._append({
                **self.tags, "kind": "logical", "terminals": self._attempts,
                "raised": result is None, "raised_kind": raised_kind,
                "result": _projection(result), "complete": complete,
            })
            owner._ended += 1
            if result is not None:
                _require(bool(self._attempts) and self._pending is None, "uncovered_call")
                # Never hand an untrusted aggregate to the workflow ledger. Its
                # exception path retains the known physical debit exactly once.
                if self.failure_usage is not None:
                    _require(reconciled, "logical_usage_mismatch")
                if result.completeness.complete and owner._failure is None:
                    _require(matched, "logical_mismatch")
                if not complete:
                    owner._latch("incomplete_logical" if matched else "logical_mismatch")


class _Dispatch:
    """One physical boundary. The monitor joins before dump reads either sink."""

    def __init__(self, call: _Call, attempt: int, interrupted: list[InvocationResult]) -> None:
        self.call = call
        self.attempt = attempt
        self.interrupted = interrupted
        self.original: InvocationResult | None = None
        self.start_digest: str | None = None
        self.pricing = pricing_for_model(call.backend.model)
        self.usage: Any = None
        dirs = call.owner._dirs
        self.debug = _DebugReceipt(dirs[""], dirs[_ARTIFACTS])

    async def receive(self, awaitable: Any) -> InvocationResult:
        # This code runs in the existing child task. The parent observes the
        # original even if the child suppresses cancellation during teardown.
        with capture_physical_usage("codex") as collector:
            self.usage = collector
            self.original = await awaitable
            return self.original

    def _qualified(
        self, result: InvocationResult | None, emissions: tuple[PhysicalUsageAttempt, ...]
    ) -> bool:
        from .codex import _attempt_proven_unbilled

        if result is None or not self.call._matches_trace(result, 1):
            return False
        pricing = result.pricing_evidence
        if pricing is None or not pricing.complete:
            return False
        assert result.execution_trace is not None
        usage_labels = [e.name for e in result.execution_trace.events if e.kind == "usage"]
        if _attempt_proven_unbilled(result):
            return (
                not emissions and len(pricing.segments) == 1
                and usage_labels == ["unbilled_thread_start"]
                and result.stop_reason == "error" and getattr(result.error, "kind", None) == "transport"
            )
        if (
            not result.completeness.complete or usage_labels != ["complete"] or len(emissions) != 1
            or not emissions[0].complete or not emissions[0].responses
            or len(emissions[0].responses) != len(pricing.segments)
        ):
            return False
        total = 0.0
        for row, segment in zip(emissions[0].responses, pricing.segments, strict=True):
            counts = dict(
                input_tokens=row.input_tokens, output_tokens=row.output_tokens,
                cache_read_tokens=row.cache_read_tokens,
                cache_creation_tokens=row.reported_cache_write_tokens or 0,
            )
            if asdict(segment) != {**counts, "cost_usd": self.pricing.compute_cost(**counts)}:
                return False
            total += segment.cost_usd
        return total == result.usage.cost_usd

    def dump(
        self, *, result: InvocationResult | None, re_raised: bool = False, **kwargs: Any
    ) -> None:
        """Bind bytes the diagnostic sink emitted, never infer by sequence."""
        owner = self.call.owner
        try:
            with owner._checked():
                _require(
                    type(kwargs.get("attempt")) is int and kwargs["attempt"] == self.attempt
                    and hash_record(kwargs.get("invocation")) == self.call.tags["request_digest"],
                    "diagnostic_identity",
                )
                self.debug.bind(
                    invocation=kwargs["invocation"], result=result, re_raised=re_raised,
                    traceback_str=kwargs.get("traceback_str"), attempt=self.attempt,
                    backend=self.call.backend.name,
                )
                path = self.call.backend._sdk_sink.dump(
                    result=result, re_raised=re_raised, _receipt=self.debug, **kwargs,
                )
                self.finish(path, result, raised=re_raised)
        except Exception:
            if not re_raised:
                raise

    def finish(
        self, path: Path | None, diagnostic: InvocationResult | None, *, raised: bool
    ) -> None:
        call = self.call
        owner = call.owner
        _require(call._pending is self, "crossed_dispatch")
        call._pending = None
        result = self.original or (self.interrupted[0] if self.interrupted else None)
        call._remember(result)
        call._last = self.original
        emissions = () if self.usage is None else self.usage.freeze().attempts
        debug = self.debug
        link = None
        if (
            path is not None and debug.name is not None and debug.digest is not None
            and path.absolute() == owner._root / debug.name and debug.name not in owner._files[""]
            and (diagnostic is None) == (debug.sidecar_digest is None)
        ):
            owner._files[""][debug.name] = debug.digest
            if debug.sidecar_digest is not None:
                owner._files[_ARTIFACTS][debug.sidecar_digest[7:] + ".json"] = debug.sidecar_digest
            link = {
                "name": debug.name, "digest": debug.digest, "sidecar_digest": debug.sidecar_digest,
                "scope": (
                    "absent" if diagnostic is None else
                    "logical_prefix" if raised or diagnostic.stop_reason == "timeout" else
                    "attempt" if diagnostic is self.original else "replacement"
                ),
            }
        complete = (
            link is not None and self.original is not None and diagnostic is self.original
            and self._qualified(result, emissions)
        )
        terminal = owner._append({
            **call.tags, "kind": "terminal", "start": self.start_digest, "attempt": self.attempt,
            "source": "returned" if self.original else "partial" if result else "absent",
            "result": _projection(result), "usage_emissions": emissions, "diagnostic": link,
            "complete": complete,
        })
        call._attempts.append(terminal)
        owner._terminals += 1
        _require(link is not None, "missing_diagnostic")
        if not complete:
            owner._latch("incomplete_dispatch")
