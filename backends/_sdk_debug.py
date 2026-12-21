# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""SDK-debug sink for crucible backend adapters.

Every successful or failed Backend invocation can be dumped to a
per-attempt JSON file alongside the workflow's other run-folder outputs
(``events.jsonl``, ``result.json``, ``build.log``, ``verify.log``).

File naming: ``sdk_<seq>_<backend>.json`` where each sink proposes a
thread-safe monotonic sequence and atomically advances past names already
claimed in the run directory. One attempt (including SDK retries inside the
adapter's own retry budget) produces one uniquely named file.

Payload shape:

.. code-block:: json

    {
      "schema_version": "crucible.sdk-debug.v2",
      "parse_authority": "diagnostic_only",
      "authority": {
        "sdk_debug_payload": "diagnostic_only",
        "workflow_parse": "typed_workflow_records"
      },
      "seq": 0,
      "backend": "claude",
      "attempt": 0,
      "started_at": "2026-05-18T12:00:00+00:00",
      "duration_s": 12.5,
      "re_raised": false,
      "invocation": {
        "system": "<truncated>",
        "user": "<truncated>",
        "tools": [...],
        "max_turns": 5,
        "budget_usd": null,
        "policy": {...}
      },
      "result": {
        "final_message": "<truncated>",
        "transcript": [{"role": "...", "content": "<truncated>"}, ...],
        "usage": {"input_tokens": ..., "output_tokens": ..., "cost_usd": ...,
                  "cache_creation_tokens": ..., "cache_read_tokens": ...},
        "pricing_evidence": {"segments": [...], "complete": false},
        "stop_reason": "end_turn",
        "error": null | {"kind": "...", "message": "...", "retriable": ..., "http_status": ...,
                         "provider_error_type": ..., "provider_error_code": ...,
                         "provider_error_field": ...},
        "finish_reasons": ["stop", "length", ...]
      },
      "text_captures": [...],
      "full_redacted_result_ref": "sha256:<digest>" | null,
      "full_redacted_result_path": "sdk_artifacts/<digest>.json" | null,
      "traceback": null | "Traceback (most recent call last): ..."
    }

``result.finish_reasons`` is present only for a backend that reports it (the
OpenAI-compatible backend): the provider's finish reason of each served reply
of the call, in request order, ``null`` where a reply reported none.

``result.reply_reasoning_tokens`` is present only when the OpenAI-compatible
backend was served a reply in the call: for each served reply, in request
order, the count the reply reported as
``usage.completion_tokens_details.reasoning_tokens``, or ``null`` (absent)
where it reported none or a malformed one; an absent count is never written
as zero. It is record only: nothing books, bounds, retries or decides on it.

``result.stop_exception`` is present only when the OpenAI-compatible backend
ended a call at its deadline or on a stop while a request raised: the caught
exception's class, its cause's class, the request phase (``connect``,
``write``, ``read``, ``pool`` or ``unknown``, from the HTTP client's typed
timeout classes only), whether a response had arrived (``null`` when
unknown) and which time limit ended the call (``limit``: ``call_wall``,
``request_bound`` for the bound of one single-shot request, or ``null`` when
a stop ended it). It is diagnostic only, like the rest of this payload.

``result.rate_limit_replies`` is present only when the OpenAI-compatible
backend read an HTTP 429 reply in the call: one entry per 429 reply, in
order, with ``asked_wait_seconds`` (the wait the reply asked for, as read
and before any cap, or ``null`` when it named none) and
``rate_limit_headers`` (the reply's rate-limit headers whose names and
values carry no identity, by the backend's stated rule). It is record only:
nothing books, waits, retries or decides on it.

``result.retry_exceptions`` is present only when the OpenAI-compatible
backend retried a request after a transport error with no HTTP status in the
call: one entry per such retried error, in order, with exactly
``cause_class`` (the class name of the exception's cause, ``null`` when it
has none), ``phase`` (``connect_or_pool``, ``write``, ``read_or_protocol`` or
``unknown``, typed from the HTTP client's exception classes on the exception's
chain of causes only, never from a message) and ``response_received``
(``false`` for ``connect_or_pool``, else ``null`` for unknown). It holds no
text of an error. It is record only: nothing books, retries or decides on it,
and ``result.stop_exception`` keeps its meaning (present only on a stop).

``result.read_limit_write_turn`` is present only when the OpenAI-compatible
backend ran a call inside the first-call form of its write-only turn at the
read limit and gave that turn: the 1-based turn of the denial
(``denied_at_turn``), whether the write-only request went out
(``write_only_request_sent``), whether a tool-less reply of the turn was cut
at the output limit (``reply_cut``) and whether its one write-only recovery
was used (``cut_recovery_used``), whether the rejected-write recovery was
used (``rejected_write_recovery_used``), the counts of accepted and refused
writes of the turn (``writes_accepted``, ``writes_refused``) and of distinct
files written (``files_written``), and where the call went on (``went_on``:
``ended_at_read_limit``, ``returned_to_loop`` or ``ended_in_turn``; the
result's own stop reason and error say how the call ended). ``went_on`` is the
word of the attempt that gave the turn; ``result.stop_reason`` is the call's
ending. It holds counts and words only, never content. It is record only:
nothing decides on it.

``result.tool_call_arguments`` is present only when the OpenAI-compatible
backend's tool loop received a tool call in the call: one entry per call, in
order, with exactly ``raw_length`` (characters of the received arguments
text, ``0`` when absent), ``strict_parse`` (it parses as one JSON text without
a NaN or infinity constant), ``top_type`` (``object``, ``array``, ``string``,
``number``, ``boolean``, ``null`` or ``invalid``), ``undeclared_keys`` and
``non_identifier_keys`` (counts of top-level keys outside the tool's declared
parameters and of keys that are not identifiers, ``null`` where they do not
apply), ``duplicate_keys`` (keys repeated inside one object, at any depth),
``lone_surrogate``, ``echo`` (how the call's arguments were echoed in later
requests: ``restricted``, ``whole``, ``empty_decode_error``,
``empty_not_object``, ``empty_dumps_error`` or ``parse_raised``) and
``echo_changed`` (the echoed text differs from the received one). When the
call ended on a provider's HTTP error reply, ``result.error`` also holds
``provider_error_type``, ``provider_error_code`` and ``provider_error_field``:
short tokens (``"unfit"`` for a value that is not one, ``null`` when absent)
and the request field the reply named, rebuilt from numbers and a closed list
of words, never past a call's own arguments. Both hold no key, value or
message text. They are record only: nothing sends, books, retries or decides
on them.

``result.output_limit_continuation_requests`` and
``result.forced_write_continue_returns`` are integers present only when the
OpenAI-compatible backend's tool loop counted at least one in the call: the
number of times the call went on in the same conversation after a reply cut at
the output limit, and the number of times it returned to its normal loop after
an accepted write in a write-only turn that followed such a cut (the turn
granted after the cut, or its rejected-write recovery). A return from any
other write-only turn is not counted, so the second count can be lower than
the call's returns to its loop, never higher. Both count over the whole call,
across its attempts, as of the attempt the record belongs to. A missing key
reads as zero only for a version that writes these keys. They are record
only: nothing books, bounds, retries or decides on them.

Redaction always happens before truncation or hashing. ``text_captures`` gives
exact redacted character counts and a SHA-256 for every bounded text field.
When a result exists, its complete redacted diagnostic projection is stored in
``sdk_artifacts/<digest>.json``. Exact environment secrets are removed as one
union of original-text spans before shape heuristics run, so delimiters and
overlapping credentials cannot expose a suffix. Invalid Unicode surrogate code
points become the replacement character before hashing or JSON encoding.
``redact_sdk_lines`` applies the same steps to line-framed text for the Claude
adapter's kept CLI stderr; the dump does not use it. Typed workflow records
remain the semantic parse authority; redaction can intentionally make embedded
JSON text invalid.

Version 2 adds the structured pricing ledger. Results from older adapters (or
historical v1 records where the field is absent) have incomplete pricing
evidence; absence must never be upgraded to an exact zero-cost ledger.

An already-present result sidecar is accepted only through a non-blocking,
no-follow descriptor after it proves to be a matching regular single-link
file. Symlinks, FIFOs, hard-linked files, and corrupt content fail only the
diagnostic dump and are never read or chmodded through their paths.

Failure isolation: dump writes are wrapped in a try/except so a
``log_dir`` permission error never breaks the workflow itself.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import logging
import os
import re
import secrets
import stat
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


_SCHEMA_VERSION = "crucible.sdk-debug.v2"
_RESULT_ARTIFACT_SCHEMA_VERSION = "crucible.sdk-debug-result-artifact.v2"
_PARSE_AUTHORITY = "diagnostic_only"
_AUTHORITY = {
    "sdk_debug_payload": "diagnostic_only",
    "workflow_parse": "typed_workflow_records",
}

# Per-field truncation limits. Tune up if your debug needs more
# context, down if log_dir sizes are a concern.
_MAX_SYSTEM_PROMPT = 4_000
_MAX_USER_PROMPT = 16_000
_MAX_FINAL_MESSAGE = 8_000
_MAX_TRANSCRIPT_CONTENT_PER_MESSAGE = 4_000

_SECRET_ASSIGNMENT_RE = re.compile(
    r"(?i)\b(api[_-]?key|access[_-]?token|auth(?:orization)?|password|"
    r"passwd|secret|token)\b(\s*[:=]\s*)([^\s,;\]\}\"']+|"
    r"\"[^\"]*\"|'[^']*')"
)
_BEARER_RE = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_SENSITIVE_ENV_RE = re.compile(
    r"(?i)(?:KEY|TOKEN|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH)"
)
_SURROGATE_RE = re.compile(r"[\uD800-\uDFFF]")
# The fixed fields a provider's error reply adds to ``result.error``.
_PROVIDER_ERROR_FIELDS = (
    "provider_error_type",
    "provider_error_code",
    "provider_error_field",
)
_LINK_SETTLE_ATTEMPTS = 20
_LINK_SETTLE_DELAY_S = 0.001


def _unicode_safe_text(value: str) -> str:
    """Replace non-encodable surrogate code points deterministically."""

    return _SURROGATE_RE.sub("\N{REPLACEMENT CHARACTER}", value)


def _redact_exact_values(value: str, secrets_to_remove: set[str]) -> str:
    """Replace the union of all exact-secret spans in the original text."""

    spans: list[tuple[int, int]] = []
    for secret in secrets_to_remove:
        start = 0
        while True:
            index = value.find(secret, start)
            if index < 0:
                break
            spans.append((index, index + len(secret)))
            # Advancing one character retains overlapping occurrences of the
            # same value as well as overlaps between distinct credentials.
            start = index + 1
    if not spans:
        return value

    merged: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))

    chunks: list[str] = []
    cursor = 0
    for start, end in merged:
        chunks.extend((value[cursor:start], "[REDACTED]"))
        cursor = end
    chunks.append(value[cursor:])
    return "".join(chunks)


def _truncate_redacted_text(
    value: str,
    limit: int,
    *,
    json_pointer: str,
) -> tuple[str, dict[str, Any]]:
    """Bound already-redacted text and return exact capture metadata."""

    original_chars = len(value)
    retained_chars = min(original_chars, limit)
    omitted_chars = original_chars - retained_chars
    truncated = omitted_chars > 0
    rendered = (
        value[:limit] + f"\n...[truncated {omitted_chars} chars]"
        if truncated
        else value
    )
    return rendered, {
        "json_pointer": json_pointer,
        "truncated": truncated,
        "original_chars": original_chars,
        "retained_chars": retained_chars,
        "omitted_chars": omitted_chars,
        "redacted_sha256": (
            "sha256:"
            + hashlib.sha256(value.encode("utf-8")).hexdigest()
        ),
    }


def _sensitive_env_values() -> set[str]:
    """Values of this process's environment variables with a sensitive name.

    Only values of 8 characters or more are returned.
    """

    return {
        secret
        for name, secret in os.environ.items()
        if _SENSITIVE_ENV_RE.search(name) and len(secret) >= 8
    }


def _redact_text(value: str) -> str:
    """Remove common credentials and exact sensitive environment values."""

    sensitive_values = _sensitive_env_values()
    # Discover every exact match against the original string and replace the
    # union in one pass. Sequential replacement is unsafe: an assignment
    # heuristic can split a delimiter-containing secret, while replacing one
    # of two non-nested overlapping secrets can destroy the other match and
    # leave its distinguishing suffix.
    redacted = _redact_exact_values(value, sensitive_values)
    redacted = _BEARER_RE.sub("Bearer [REDACTED]", redacted)
    redacted = _SECRET_ASSIGNMENT_RE.sub(
        lambda match: f"{match.group(1)}{match.group(2)}[REDACTED]",
        redacted,
    )
    return _unicode_safe_text(redacted)


def redact_sdk_text(value: str) -> str:
    """Redact credential-shaped text before it reaches ordinary logs."""

    return _redact_text(value)


_LINE_WITHHELD = "[REDACTED: line withheld]"


def _framed_secret_lines() -> set[str]:
    """Lines of sensitive values that line-framed output does not hold whole.

    A value that holds a line break, or begins or ends in white space, is
    not found as it stands in output that was split at line breaks and
    right-stripped, or that a child printed after stripping the value. Its
    lines of at least 8 characters, stripped, are returned.
    """

    framed: set[str] = set()
    for secret in _sensitive_env_values():
        parts = [part.strip() for part in secret.split("\n")]
        if parts != [secret]:
            framed.update(part for part in parts if len(part) >= 8)
    return framed


def redact_sdk_lines(lines: Sequence[str]) -> list[str]:
    """Redact the lines of one bounded text; return one item per line.

    Each line is redacted on its own, each pair of neighbouring lines as
    one text, and all lines joined by line breaks as one text. A line is
    returned, as redacted on its own, only where the pair results and the
    joined result hold that same line and it holds none of the lines
    ``_framed_secret_lines`` names; any other line is replaced by a fixed
    marker. The caller bounds the text: every line is read four times.
    What stays readable under this rule, and what it withholds of plain
    output, is recorded in ``_claude_session_transport.py``.
    """

    per_line = [_redact_text(line) for line in lines]
    joined = _redact_text("\n".join(lines)).split("\n")
    if len(joined) == len(per_line):
        shown = [
            alone == together
            for alone, together in zip(per_line, joined, strict=True)
        ]
    else:
        shown = [False] * len(per_line)
        matcher = difflib.SequenceMatcher(a=per_line, b=joined, autojunk=False)
        for block in matcher.get_matching_blocks():
            end = block.a + block.size
            shown[block.a:end] = [True] * block.size
    for index in range(len(lines) - 1):
        pair = _redact_text(f"{lines[index]}\n{lines[index + 1]}").split("\n")
        if len(pair) != 2:
            # The pair did not come back as two lines: a redaction took the
            # line break, or a line holds a line feed itself. Neither line
            # is shown. The first of the two needs this where another line
            # is the same text when redacted alone: the alignment above can
            # match it to the joined line that came from that other line.
            # For lines that hold no line feed themselves no other case was
            # found.
            shown[index] = shown[index + 1] = False
            continue
        # For lines that hold no line feed themselves, a pair that kept its
        # line break differs from its two lines as redacted alone in the
        # second line only: a shared pattern that reaches across the break
        # puts the first line back as written. The comparison of the first
        # line withholds nothing there. It is kept for a later pattern, and
        # for a line that holds a line feed: such a pair can lose its break
        # to a redaction and still split in two.
        shown[index] = shown[index] and pair[0] == per_line[index]
        shown[index + 1] = shown[index + 1] and pair[1] == per_line[index + 1]
    framed = _framed_secret_lines()
    return [
        alone
        if keep and not any(part in line for part in framed)
        else _LINE_WITHHELD
        for line, alone, keep in zip(lines, per_line, shown, strict=True)
    ]


def _redact(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, tuple):
        return [_redact(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items()}
    return value


def _unicode_safe(value: Any) -> Any:
    """Make every payload string and mapping key strict-UTF-8 encodable."""

    if isinstance(value, str):
        return _unicode_safe_text(value)
    if isinstance(value, list):
        return [_unicode_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_unicode_safe(item) for item in value]
    if isinstance(value, dict):
        return {
            _unicode_safe_text(str(key)): _unicode_safe(item)
            for key, item in value.items()
        }
    return value


def _redact_payload_content(payload: dict[str, Any]) -> dict[str, Any]:
    """Redact captured content without mutating fixed schema identifiers."""

    redacted = dict(payload)
    for field in ("invocation", "result", "traceback"):
        redacted[field] = _redact(redacted.get(field))
    return redacted


def _write_private_atomic(path: Path, payload: bytes) -> None:
    """Atomically publish a mode-0600 debug record without replacement.

    Multiple backend-scoped sinks can target one run directory.  Linking the
    fully written temporary inode gives publication no-replace semantics, so
    two fresh sinks cannot overwrite the same ``sdk_0000_*`` record.
    """

    tmp = path.parent / f".tmp_{path.name}_{os.getpid()}_{secrets.token_hex(4)}"
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.fchmod(fd, 0o600)
            remaining = memoryview(payload)
            while remaining:
                written = os.write(fd, remaining)
                if written <= 0:
                    raise OSError("short write while publishing SDK debug record")
                remaining = remaining[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(tmp, path)
    finally:
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass


def _serialize_dataclass(obj: Any) -> Any:
    """Recursively render dataclasses (and nested dataclasses) into dicts."""
    if obj is None:
        return None
    if is_dataclass(obj) and not isinstance(obj, type):
        return {k: _serialize_dataclass(v) for k, v in asdict(obj).items()}
    if isinstance(obj, (list, tuple)):
        return [_serialize_dataclass(v) for v in obj]
    if isinstance(obj, dict):
        return {k: _serialize_dataclass(v) for k, v in obj.items()}
    return obj


def _serialize_pricing_evidence(result: Any) -> dict[str, Any]:
    """Project a ledger, treating legacy/absent evidence as incomplete."""

    value = getattr(result, "pricing_evidence", None)
    if value is None:
        return {"segments": [], "complete": False}
    serialized = _serialize_dataclass(value)
    if not isinstance(serialized, dict):
        return {"segments": [], "complete": False}
    return serialized


def _json_safe(value: Any) -> Any:
    """Render every eventual JSON string before the redaction boundary."""

    serialized = _serialize_dataclass(value)
    if serialized is None or isinstance(serialized, (str, int, float, bool)):
        return serialized
    if isinstance(serialized, (list, tuple)):
        return [_json_safe(item) for item in serialized]
    if isinstance(serialized, dict):
        return {
            str(key): _json_safe(item) for key, item in serialized.items()
        }
    return str(serialized)


def _canonical_json_bytes(payload: Any) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _no_follow_flags(*, directory: bool = False) -> int:
    """Return fail-closed POSIX flags for non-blocking diagnostic opens."""

    required = ("O_NOFOLLOW", "O_NONBLOCK")
    missing = [name for name in required if not hasattr(os, name)]
    if directory and not hasattr(os, "O_DIRECTORY"):
        missing.append("O_DIRECTORY")
    if missing:
        raise OSError(
            "secure SDK artifact inspection is unavailable; missing "
            + ", ".join(missing)
        )
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    if directory:
        flags |= os.O_DIRECTORY
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    return flags


def _verify_directory_path_binding(path: Path, directory_fd: int) -> None:
    """Require ``path`` to still name the opened directory object."""

    opened = os.fstat(directory_fd)
    current = os.stat(path, follow_symlinks=False)
    if (
        not stat.S_ISDIR(opened.st_mode)
        or not stat.S_ISDIR(current.st_mode)
        or current.st_dev != opened.st_dev
        or current.st_ino != opened.st_ino
    ):
        raise OSError(
            f"SDK artifact directory changed during publication: {path}"
        )


def _ensure_private_artifact_dir(log_dir: Path) -> tuple[Path, int]:
    """Open and return the private artifact directory without following it.

    The caller owns the returned descriptor and must keep it open for every
    sidecar operation.  Returning the descriptor, rather than only the path,
    prevents a later parent-directory rename or symlink substitution from
    redirecting publication into an attacker-selected directory.
    """

    artifact_dir = log_dir / "sdk_artifacts"
    try:
        artifact_dir.mkdir(mode=0o700)
    except FileExistsError:
        pass
    fd = os.open(artifact_dir, _no_follow_flags(directory=True))
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISDIR(metadata.st_mode):
            raise OSError(
                f"SDK artifact path is not a private directory: {artifact_dir}"
            )
        os.fchmod(fd, 0o700)
        _verify_directory_path_binding(artifact_dir, fd)
    except Exception:
        os.close(fd)
        raise
    return artifact_dir, fd


def _write_private_atomic_at(
    directory_fd: int,
    name: str,
    payload: bytes,
) -> None:
    """Publish a private no-replace record relative to an open directory."""

    tmp_name = f".tmp_{name}_{os.getpid()}_{secrets.token_hex(4)}"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_CLOEXEC"):
        flags |= os.O_CLOEXEC
    try:
        fd = os.open(tmp_name, flags, 0o600, dir_fd=directory_fd)
        try:
            os.fchmod(fd, 0o600)
            remaining = memoryview(payload)
            while remaining:
                written = os.write(fd, remaining)
                if written <= 0:
                    raise OSError(
                        "short write while publishing SDK debug artifact"
                    )
                remaining = remaining[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        os.link(
            tmp_name,
            name,
            src_dir_fd=directory_fd,
            dst_dir_fd=directory_fd,
            follow_symlinks=False,
        )
    finally:
        try:
            os.unlink(tmp_name, dir_fd=directory_fd)
        except FileNotFoundError:
            pass


def _verify_existing_private_artifact_at(
    directory_fd: int,
    name: str,
    expected: bytes,
) -> None:
    """Validate matching sidecar bytes relative to its verified directory."""

    fd = os.open(name, _no_follow_flags(), dir_fd=directory_fd)
    try:
        metadata = os.fstat(fd)
        if not stat.S_ISREG(metadata.st_mode):
            raise OSError(
                f"SDK debug result artifact is not a regular file: {name}"
            )

        # Atomic publication temporarily gives the inode a second link: its
        # random .tmp name and the final digest name. Give a winning publisher
        # a small bounded window to unlink that temporary name, but never
        # accept the pre-existing inode until it has exactly one link.
        for _attempt in range(_LINK_SETTLE_ATTEMPTS):
            if metadata.st_nlink == 1:
                break
            if metadata.st_nlink != 2:
                break
            time.sleep(_LINK_SETTLE_DELAY_S)
            metadata = os.fstat(fd)
        if metadata.st_nlink != 1:
            raise OSError(
                "SDK debug result artifact must have exactly one link: "
                f"{name}"
            )
        if stat.S_IMODE(metadata.st_mode) != 0o600:
            raise OSError(
                "SDK debug result artifact is not mode 0600: "
                f"{name}"
            )
        if metadata.st_size != len(expected):
            raise OSError(
                "SDK debug result artifact digest collision or corruption: "
                f"{name}"
            )

        retained = bytearray()
        while len(retained) < len(expected):
            chunk = os.read(fd, min(64 * 1024, len(expected) - len(retained)))
            if not chunk:
                break
            retained.extend(chunk)
        extra = os.read(fd, 1)
        if bytes(retained) != expected or extra:
            raise OSError(
                "SDK debug result artifact digest collision or corruption: "
                f"{name}"
            )

        path_metadata = os.stat(
            name,
            dir_fd=directory_fd,
            follow_symlinks=False,
        )
        if (
            not stat.S_ISREG(path_metadata.st_mode)
            or path_metadata.st_dev != metadata.st_dev
            or path_metadata.st_ino != metadata.st_ino
            or path_metadata.st_nlink != 1
        ):
            raise OSError(
                "SDK debug result artifact changed during inspection: "
                f"{name}"
            )
    finally:
        os.close(fd)


@dataclass
class _DebugReceipt:
    """One recorder-owned publication under held directories, never text."""

    run_fd: int
    artifact_fd: int
    name: str | None = None
    digest: str | None = None
    sidecar_digest: str | None = None
    source_digest: bytes | None = None

    def bind(
        self, *, invocation: Any, result: Any, traceback_str: str | None,
        attempt: int, re_raised: bool, backend: str,
    ) -> None:
        """Bind dispatch inputs before the sink builds or truncates its diagnostic."""
        if self.source_digest is not None:
            raise ValueError("reused SDK receipt")
        source = _diagnostic_content(invocation, result, traceback_str)
        expected = _unicode_safe(_redact_payload_content(_json_safe(source)))
        expected.update(backend=backend, attempt=attempt, re_raised=re_raised)
        self.source_digest = hashlib.sha256(_canonical_json_bytes(expected)).digest()


def _persist_full_redacted_result(
    log_dir: Path,
    result_payload: dict[str, Any],
    *,
    receipt: _DebugReceipt | None = None,
) -> tuple[str, str]:
    """Publish one deduplicated, content-addressed redacted result artifact."""

    sidecar = {
        "schema_version": _RESULT_ARTIFACT_SCHEMA_VERSION,
        "parse_authority": _PARSE_AUTHORITY,
        "authority": dict(_AUTHORITY),
        "result": result_payload,
    }
    encoded = _canonical_json_bytes(sidecar)
    digest = hashlib.sha256(encoded).hexdigest()
    if receipt is None:
        artifact_dir, artifact_dir_fd = _ensure_private_artifact_dir(log_dir)
    else:
        artifact_dir, artifact_dir_fd = log_dir / "sdk_artifacts", receipt.artifact_fd
    name = f"{digest}.json"
    try:
        try:
            _write_private_atomic_at(artifact_dir_fd, name, encoded)
        except FileExistsError:
            _verify_existing_private_artifact_at(
                artifact_dir_fd,
                name,
                encoded,
            )
        _verify_directory_path_binding(artifact_dir, artifact_dir_fd)
        if receipt is not None:
            os.fsync(artifact_dir_fd)
    finally:
        if receipt is None:
            os.close(artifact_dir_fd)
    return f"sha256:{digest}", f"sdk_artifacts/{name}"


def _truncate_payload(
    full_redacted_payload: dict[str, Any],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply display bounds after redaction and retain integrity metadata."""

    payload = dict(full_redacted_payload)
    captures: list[dict[str, Any]] = []
    invocation = payload.get("invocation")
    if isinstance(invocation, dict):
        invocation = dict(invocation)
        payload["invocation"] = invocation
        for field, limit in (
            ("system", _MAX_SYSTEM_PROMPT),
            ("user", _MAX_USER_PROMPT),
        ):
            rendered, capture = _truncate_redacted_text(
                str(invocation.get(field) or ""),
                limit,
                json_pointer=f"/invocation/{field}",
            )
            invocation[field] = rendered
            captures.append(capture)

    result = payload.get("result")
    if isinstance(result, dict):
        result = dict(result)
        payload["result"] = result
        rendered, capture = _truncate_redacted_text(
            str(result.get("final_message") or ""),
            _MAX_FINAL_MESSAGE,
            json_pointer="/result/final_message",
        )
        result["final_message"] = rendered
        captures.append(capture)
        transcript = []
        for index, raw_message in enumerate(result.get("transcript") or ()):
            message = dict(raw_message)
            rendered, capture = _truncate_redacted_text(
                str(message.get("content") or ""),
                _MAX_TRANSCRIPT_CONTENT_PER_MESSAGE,
                json_pointer=f"/result/transcript/{index}/content",
            )
            message["content"] = rendered
            transcript.append(message)
            captures.append(capture)
        result["transcript"] = transcript
    return payload, captures


class SdkDebugSink:
    """Writes one ``sdk_<seq>_<backend>.json`` per invocation attempt.

    Thread-safe: ``assay.parallel`` may invoke a single backend concurrently,
    and independent sinks may share one run directory. The local counter is
    guarded by a lock; no-replace publication resolves cross-sink collisions.

    When ``log_dir`` is None the sink is a no-op — callers can always
    construct one without paying the dump cost when debug capture
    isn't wanted.
    """

    def __init__(self, log_dir: Path | None, backend_name: str) -> None:
        self.log_dir: Path | None = Path(log_dir) if log_dir is not None else None
        self.backend_name = backend_name
        self._lock = threading.Lock()
        self._seq = 0

    def enabled(self) -> bool:
        return self.log_dir is not None

    def _next_seq(self) -> int:
        with self._lock:
            seq = self._seq
            self._seq += 1
            return seq

    def dump(
        self,
        *,
        invocation: Any,
        result: Any,
        started_iso: str,
        duration_s: float,
        traceback_str: str | None = None,
        re_raised: bool = False,
        attempt: int = 0,
        finish_reasons: Sequence[str | None] | None = None,
        stop_exception: Mapping[str, Any] | None = None,
        rate_limit_replies: Sequence[Mapping[str, Any]] | None = None,
        retry_exceptions: Sequence[Mapping[str, Any]] | None = None,
        reply_reasoning_tokens: Sequence[int | None] | None = None,
        read_limit_write_turn: Mapping[str, Any] | None = None,
        tool_call_arguments: Sequence[Mapping[str, Any]] | None = None,
        provider_error: Mapping[str, Any] | None = None,
        output_limit_continuation_requests: int = 0,
        forced_write_continue_returns: int = 0,
        _receipt: _DebugReceipt | None = None,
    ) -> Path | None:
        """Write one sdk_<seq>.json. No-op when log_dir is None.

        ``result`` may be None when the SDK raised an unclassified
        exception that we re-raised — in that case ``traceback_str``
        carries the formatted exception chain. A backend that passes
        ``finish_reasons`` (the provider's finish reason of each served
        reply, in order) has them recorded as ``result.finish_reasons``.
        A backend that passes ``stop_exception`` (what it knows of the
        exception caught when a deadline or stop ended the call) has it
        recorded as ``result.stop_exception``. A backend that passes a
        non-empty ``rate_limit_replies`` has it recorded as
        ``result.rate_limit_replies``, a non-empty ``retry_exceptions``
        as ``result.retry_exceptions``, a non-empty
        ``reply_reasoning_tokens`` as ``result.reply_reasoning_tokens``, and
        a ``read_limit_write_turn`` as ``result.read_limit_write_turn``.
        A backend that passes a non-empty ``tool_call_arguments`` has it
        recorded as ``result.tool_call_arguments``, and one that passes a
        ``provider_error`` has its fields written into ``result.error``.
        A non-zero ``output_limit_continuation_requests`` or
        ``forced_write_continue_returns`` is recorded under the same name in
        ``result``; a zero writes nothing.
        """
        if self.log_dir is None:
            return None
        try:
            if _receipt is None:
                self.log_dir.mkdir(parents=True, exist_ok=True)
            else:
                _verify_directory_path_binding(self.log_dir, _receipt.run_fd)
            full_payload = _unicode_safe(
                _redact_payload_content(
                    _json_safe(
                        _build_payload(
                            invocation=invocation,
                            result=result,
                            started_iso=started_iso,
                            duration_s=duration_s,
                            traceback_str=traceback_str,
                            re_raised=re_raised,
                            attempt=attempt,
                            seq=-1,
                            backend=self.backend_name,
                            finish_reasons=finish_reasons,
                            stop_exception=stop_exception,
                            rate_limit_replies=rate_limit_replies,
                            retry_exceptions=retry_exceptions,
                            reply_reasoning_tokens=reply_reasoning_tokens,
                            read_limit_write_turn=read_limit_write_turn,
                            tool_call_arguments=tool_call_arguments,
                            provider_error=provider_error,
                            output_limit_continuation_requests=(
                                output_limit_continuation_requests
                            ),
                            forced_write_continue_returns=(
                                forced_write_continue_returns
                            ),
                        )
                    )
                )
            )
            if _receipt is not None:
                # Check full redacted text before truncation or either write.
                # Canonical bytes distinguish false from attempt number zero.
                keys = ("invocation", "result", "traceback", "backend", "attempt", "re_raised")
                actual = {key: full_payload[key] for key in keys}
                if hashlib.sha256(_canonical_json_bytes(actual)).digest() != _receipt.source_digest:
                    return None
            payload, text_captures = _truncate_payload(full_payload)
            full_result_ref: str | None = None
            full_result_path: str | None = None
            full_result = full_payload.get("result")
            if isinstance(full_result, dict):
                full_result_ref, full_result_path = (
                    _persist_full_redacted_result(self.log_dir, full_result, receipt=_receipt)
                )
            payload["text_captures"] = text_captures
            payload["full_redacted_result_ref"] = full_result_ref
            payload["full_redacted_result_path"] = full_result_path
            while True:
                seq = self._next_seq()
                path = self.log_dir / f"sdk_{seq:04d}_{self.backend_name}.json"
                payload["seq"] = seq
                encoded = json.dumps(
                    payload,
                    ensure_ascii=False,
                    indent=2,
                ).encode("utf-8")
                try:
                    if _receipt is None:
                        _write_private_atomic(path, encoded)
                    else:
                        _write_private_atomic_at(_receipt.run_fd, path.name, encoded)
                        os.fsync(_receipt.run_fd)
                        _receipt.name = path.name
                        _receipt.digest = "sha256:" + hashlib.sha256(encoded).hexdigest()
                        _receipt.sidecar_digest = full_result_ref
                except FileExistsError:
                    if _receipt is not None and seq >= 4096:
                        raise
                    # A different sink/process won this directory-scoped
                    # sequence. Preserve its record and claim the next one.
                    continue
                return path
        except Exception as exc:
            if _receipt is not None:
                # The recorder reports missing evidence without exception
                # details that could contain prompt or response text.
                return None
            # No diagnostic serialization or filesystem failure may mask the
            # authoritative provider result. Even logging is best-effort: a
            # hostile custom handler must not turn this boundary into a throw.
            try:
                detail = _redact_text(str(exc))
            except Exception:
                detail = "[unavailable diagnostic failure detail]"
            try:
                redacted_log_dir = _redact_text(str(self.log_dir))
            except Exception:
                redacted_log_dir = "[unavailable diagnostic log directory]"
            try:
                logger.warning(
                    "SdkDebugSink: failed to write sdk_<seq>.json under %s: %s",
                    redacted_log_dir,
                    detail,
                )
            except Exception:
                pass
            return None


def _diagnostic_content(
    invocation: Any, result: Any, traceback_str: str | None
) -> dict[str, Any]:
    inv_payload: dict | None = None
    if invocation is not None:
        inv_payload = {
            "system": getattr(invocation, "system", "") or "",
            "user": getattr(invocation, "user", "") or "",
            "tools": [
                {"name": t.name, "description": t.description}
                for t in (getattr(invocation, "tools", None) or ())
            ],
            "max_turns": getattr(invocation, "max_turns", None),
            "budget_usd": getattr(invocation, "budget_usd", None),
            "policy": _serialize_dataclass(
                getattr(invocation, "policy", None)
            ),
        }

    result_payload: dict | None = None
    if result is not None:
        transcript_payload = []
        for msg in (getattr(result, "transcript", None) or ()):
            transcript_payload.append({
                "role": getattr(msg, "role", "?"),
                "content": getattr(msg, "content", "") or "",
            })
        err = getattr(result, "error", None)
        err_payload: dict | None = None
        if err is not None:
            err_payload = {
                "kind": getattr(err, "kind", None),
                "message": getattr(err, "message", None),
                "retriable": getattr(err, "retriable", None),
                "http_status": getattr(err, "http_status", None),
            }
        result_payload = {
            "final_message": getattr(result, "final_message", "") or "",
            "transcript": transcript_payload,
            "usage": _serialize_dataclass(
                getattr(result, "usage", None)
            ),
            "pricing_evidence": _serialize_pricing_evidence(result),
            "stop_reason": getattr(result, "stop_reason", None),
            "error": err_payload,
        }
    return {"invocation": inv_payload, "result": result_payload, "traceback": traceback_str}


def _build_payload(
    *,
    invocation: Any,
    result: Any,
    started_iso: str,
    duration_s: float,
    traceback_str: str | None,
    re_raised: bool,
    attempt: int,
    seq: int,
    backend: str,
    finish_reasons: Sequence[str | None] | None = None,
    stop_exception: Mapping[str, Any] | None = None,
    rate_limit_replies: Sequence[Mapping[str, Any]] | None = None,
    retry_exceptions: Sequence[Mapping[str, Any]] | None = None,
    reply_reasoning_tokens: Sequence[int | None] | None = None,
    read_limit_write_turn: Mapping[str, Any] | None = None,
    tool_call_arguments: Sequence[Mapping[str, Any]] | None = None,
    provider_error: Mapping[str, Any] | None = None,
    output_limit_continuation_requests: int = 0,
    forced_write_continue_returns: int = 0,
) -> dict:
    content = _diagnostic_content(invocation, result, traceback_str)
    result_payload = content["result"]
    if result_payload is not None:
        if finish_reasons is not None:
            result_payload["finish_reasons"] = list(finish_reasons)
        if stop_exception is not None:
            result_payload["stop_exception"] = dict(stop_exception)
        if rate_limit_replies:
            result_payload["rate_limit_replies"] = [
                dict(reply) for reply in rate_limit_replies
            ]
        if retry_exceptions:
            result_payload["retry_exceptions"] = [
                dict(entry) for entry in retry_exceptions
            ]
        if reply_reasoning_tokens:
            result_payload["reply_reasoning_tokens"] = list(
                reply_reasoning_tokens
            )
        if read_limit_write_turn is not None:
            result_payload["read_limit_write_turn"] = dict(read_limit_write_turn)
        if tool_call_arguments:
            result_payload["tool_call_arguments"] = [
                dict(entry) for entry in tool_call_arguments
            ]
        if output_limit_continuation_requests:
            result_payload["output_limit_continuation_requests"] = int(
                output_limit_continuation_requests
            )
        if forced_write_continue_returns:
            result_payload["forced_write_continue_returns"] = int(
                forced_write_continue_returns
            )
        error_payload = result_payload.get("error")
        if provider_error is not None and isinstance(error_payload, dict):
            error_payload.update(
                (key, provider_error.get(key)) for key in _PROVIDER_ERROR_FIELDS
            )

    return {
        "schema_version": _SCHEMA_VERSION,
        "parse_authority": _PARSE_AUTHORITY,
        "authority": dict(_AUTHORITY),
        "seq": seq,
        "backend": backend,
        "attempt": attempt,
        "started_at": started_iso,
        "duration_s": duration_s,
        "re_raised": re_raised,
        **content,
    }


__all__ = ["SdkDebugSink"]
