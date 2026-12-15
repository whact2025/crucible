# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Code-checked absence of the items a compiled-lane attack test names.

A Rust attack test written in the absence form carries one marker comment
``// CRUCIBLE-ABSENT: <name>, <name>`` directly above its ``#[test]``
attribute. This module finds such nodes, reads the compiler's structured
diagnostics of the file, and decides, by code alone, whether every error
of the build is one of the listed names left unresolved inside its node,
that no repository source names them, and that the attack's bound
requirement text names them. Nothing here trusts a model's statement.

Standard library only; no crucible or assay import.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

ABSENT_CODE_SCHEMA = "crucible.breach.absent-code.v1"
ABSENCE_DIAGNOSTICS_SCHEMA = "crucible.breach.rust-absence-diagnostics.v1"
ABSENCE_DIAGNOSTICS_KEY = "breach_rust_absence_diagnostics"
ABSENCE_PROBE_PARAMETER = "breach_rust_absence_probe"
HELD_OUT_SUITE_PARAMETER = "breach_rust_held_out_suite"
MARKER_TEXT = "CRUCIBLE-ABSENT:"
MARKER_RE = re.compile(
    r"^//[ \t]*CRUCIBLE-ABSENT:[ \t]*(?P<names>[A-Za-z_][A-Za-z0-9_]*"
    r"(?:[ \t]*,[ \t]*[A-Za-z_][A-Za-z0-9_]*)*)[ \t]*$"
)
MAX_NAMES = 16
MAX_NAME_CHARS = 64
MAX_ERRORS = 64
MAX_CHILDREN = 8
MAX_MESSAGE_CHARS = 512
MAX_DIAGNOSTICS_BYTES = 64 * 1024
UNRESOLVED_CODES = frozenset({
    "E0412", "E0422", "E0425", "E0432", "E0433", "E0599",
})
EXISTING_ITEM_HINT_RE = re.compile(
    r"(?i)similar name|similarly named|consider importing|is private|"
    r"defined here|not publicly re-exported|configured out|gated behind|"
    r"exists but is inaccessible|is implemented but not in scope|"
    r"perhaps you want to import"
)
IDENT_RE = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]*(?![A-Za-z0-9_])")
COMPOUND_IDENT_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+"
    r"|[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)(?![A-Za-z0-9_])"
)
SOURCE_SCAN_MAX_FILES = 20_000
SOURCE_SCAN_MAX_BYTES = 128 * 1024 * 1024
DIAGNOSTIC_LINE_MARK = "generated breach test file that did not compile"

# Closed set of the reasons a marked node is not proven absent.
REFUSAL_CODES = frozenset({
    "compiled",
    "not_isolated_compile_failure",
    "malformed_form",
    "file_changed",
    "diagnostics_missing",
    "diagnostics_incomplete",
    "source_scan_too_large",
    "unexpected_error_code",
    "error_outside_test_file",
    "error_outside_absence_node",
    "name_not_listed",
    "compiler_suggests_existing_item",
    "listed_name_not_unresolved",
    "name_in_source",
    "name_not_in_authority",
    "no_authority",
})

_NAME_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_BACKTICKED_RE = re.compile(r"`([^`]*)`")
_FN_LINE_RE = re.compile(r"^[ \t]*fn[ \t]+(?P<name>[A-Za-z_][A-Za-z0-9_]*)\b")


@dataclass(frozen=True)
class AbsenceNode:
    """One canonical attack node written in the absence form."""

    attack_id: str
    test_id: str
    names: tuple[str, ...]  # sorted, unique
    start: int  # char offset of the marker line start
    end: int  # just past the body's closing brace and one following "\n"
    first_line: int  # 1-based line of the marker
    last_line: int  # 1-based line of the closing brace


# ----------------------------------------------------------------------
# Rust lexing: a copy of the breach workflow's brace matcher (strings,
# char literals, lifetimes, raw strings and comments are skipped).
# ----------------------------------------------------------------------


def _skip_quoted(source: str, i: int) -> int:
    n = len(source)
    j = i + 1
    while j < n:
        ch = source[j]
        if ch == "\\":
            j += 2
            continue
        if ch == '"':
            return j + 1
        j += 1
    return n


def _skip_rust_raw_string(source: str, i: int) -> int:
    n = len(source)
    j = i + 1
    hashes = 0
    while j < n and source[j] == "#":
        hashes += 1
        j += 1
    if j >= n or source[j] != '"':
        return -1
    closer = '"' + "#" * hashes
    k = source.find(closer, j + 1)
    return -1 if k == -1 else k + len(closer)


def _skip_rust_char(source: str, i: int) -> int:
    n = len(source)
    if i + 1 >= n:
        return -1
    if source[i + 1] == "\\":
        j = i + 2
        while j < n and source[j] != "'":
            j += 1
        return j + 1 if j < n else -1
    if i + 2 < n and source[i + 2] == "'":
        return i + 3
    return -1


def _skip_string_or_comment(source: str, i: int) -> tuple[int, bool]:
    """``(index past the literal or comment opening at i, True)``, else
    ``(i, False)``; the Rust branches of the workflow's matcher."""

    n = len(source)
    c = source[i]
    nxt = source[i + 1] if i + 1 < n else ""
    if c == "/" and nxt == "/":
        j = source.find("\n", i + 2)
        return (n if j == -1 else j, True)
    if c == "/" and nxt == "*":
        j = source.find("*/", i + 2)
        return (n if j == -1 else j + 2, True)
    if c == "r" and nxt in ('"', "#"):
        end = _skip_rust_raw_string(source, i)
        if end != -1:
            return (end, True)
    if c == '"':
        return (_skip_quoted(source, i), True)
    if c == "'":
        end = _skip_rust_char(source, i)
        if end != -1:
            return (end, True)
    return (i, False)


def rust_brace_end(source: str, open_idx: int) -> int:
    """Index just past the ``}`` matching the ``{`` at ``open_idx``; -1 if
    unbalanced."""

    n = len(source)
    depth = 0
    i = open_idx
    while i < n:
        ni, consumed = _skip_string_or_comment(source, i)
        if consumed:
            i = ni
            continue
        ch = source[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def rust_code_and_text(source: str) -> tuple[str, str]:
    """Split Rust source into its code and its comment/literal text.

    Each part keeps a separator where the other part was cut out, so no two
    tokens are glued together."""

    code: list[str] = []
    text: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ni, consumed = _skip_string_or_comment(source, i)
        if consumed:
            text.append(source[i:ni])
            text.append(" ")
            code.append(" ")
            i = ni
            continue
        code.append(source[i])
        i += 1
    return "".join(code), "".join(text)


def identifier_tokens(text: str) -> frozenset[str]:
    return frozenset(IDENT_RE.findall(text))


def compound_identifiers(text: str) -> frozenset[str]:
    return frozenset(
        token for token in COMPOUND_IDENT_RE.findall(text)
        if 4 <= len(token) <= 64
    )


# ----------------------------------------------------------------------
# The absence form
# ----------------------------------------------------------------------


def _line_offsets(lines: list[str]) -> list[int]:
    offsets: list[int] = []
    total = 0
    for line in lines:
        offsets.append(total)
        total += len(line)
    return offsets


def _fn_count(source: str, test_id: str) -> int:
    return len(re.findall(r"\bfn\s+" + re.escape(test_id) + r"\b", source))


def rust_absence_nodes(
    source: str,
    test_ids: Mapping[str, str],
) -> tuple[dict[str, AbsenceNode], str | None]:
    """Find this round's absence-form nodes.

    ``test_ids`` maps each admitted attack id of the round to its canonical
    Rust test id. A marker counts when the node directly below it is the
    ``fn`` of one of those ids; a marker above another ``#[test] fn`` (an
    earlier round's or tier's node) is ignored; a marker above anything else
    is stray. Any doubt about the form returns ``({}, "malformed_form")`` for
    the whole file."""

    if MARKER_TEXT not in source:
        return {}, None
    malformed: tuple[dict[str, AbsenceNode], str | None] = ({}, "malformed_form")
    by_test_id = {test_id: attack_id for attack_id, test_id in test_ids.items()}
    lines = source.splitlines(keepends=True)
    offsets = _line_offsets(lines)
    nodes: dict[str, AbsenceNode] = {}
    for index, raw in enumerate(lines):
        line = raw.rstrip("\n")
        if not line.lstrip().startswith("//") or MARKER_TEXT not in line:
            continue
        marker = MARKER_RE.match(line)
        if marker is None:
            return malformed
        # Walk down over the attribute and doc lines below the marker.
        attributes: list[str] = []
        below = index + 1
        while below < len(lines):
            stripped = lines[below].strip()
            if stripped.startswith("#["):
                attributes.append(stripped)
            elif not (stripped.startswith("///") or stripped.startswith("//!")):
                break
            below += 1
        fn_line = _FN_LINE_RE.match(lines[below]) if below < len(lines) else None
        if fn_line is None:
            return malformed
        test_id = fn_line.group("name")
        attack_id = by_test_id.get(test_id)
        if attack_id is None:
            if "#[test]" in attributes:
                continue
            return malformed
        if attributes != ["#[test]"] or _fn_count(source, test_id) != 1:
            return malformed
        if attack_id in nodes:
            return malformed
        names = [part.strip() for part in marker.group("names").split(",")]
        if (
            not 1 <= len(names) <= MAX_NAMES
            or len(set(names)) != len(names)
            or any(len(name) > MAX_NAME_CHARS for name in names)
        ):
            return malformed
        fn_offset = offsets[below] + fn_line.end()
        brace = source.find("{", fn_offset)
        if brace == -1:
            return malformed
        close = rust_brace_end(source, brace)
        if close == -1:
            return malformed
        end = close + 1 if close < len(source) and source[close] == "\n" else close
        start = offsets[index]
        span = source[start:end]
        for other_test_id in by_test_id:
            if other_test_id != test_id and re.search(
                r"\bfn\s+" + re.escape(other_test_id) + r"\b", span,
            ):
                return malformed
        nodes[attack_id] = AbsenceNode(
            attack_id=attack_id,
            test_id=test_id,
            names=tuple(sorted(names)),
            start=start,
            end=end,
            first_line=index + 1,
            last_line=source.count("\n", 0, close - 1) + 1,
        )
    return nodes, None


def hold_out(source: str, nodes: Mapping[str, AbsenceNode]) -> str:
    """``source`` with each node span removed; no other byte changes."""

    held = source
    for node in sorted(nodes.values(), key=lambda item: item.start, reverse=True):
        held = held[:node.start] + held[node.end:]
    return held


# ----------------------------------------------------------------------
# Compiler diagnostics
# ----------------------------------------------------------------------


def absent_names_of(code: str | None, message: str) -> tuple[str, ...] | None:
    """The names an unresolved-name error reports, or ``None``."""

    if code not in UNRESOLVED_CODES:
        return None
    tokens = _BACKTICKED_RE.findall(message)
    if not tokens:
        return None
    if code != "E0432":
        tokens = tokens[:1]
    names = tuple(token.split("::")[-1] for token in tokens)
    if not all(_NAME_RE.match(name) for name in names):
        return None
    return names


def _cut(text: object) -> str:
    return str(text)[:MAX_MESSAGE_CHARS]


def parse_cargo_json_diagnostics(
    stdout: str,
    returncode: int,
    *,
    test_file: str,
) -> dict:
    """The bounded error record of one ``--message-format=json`` build."""

    parse_error = False
    build_finished_failed = False
    kept: list[dict] = []
    for line in stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            item = json.loads(line)
        except ValueError:
            parse_error = True
            continue
        if not isinstance(item, dict):
            parse_error = True
            continue
        reason = item.get("reason")
        if reason == "build-finished" and item.get("success") is False:
            build_finished_failed = True
            continue
        if reason != "compiler-message":
            continue
        message = item.get("message")
        if not isinstance(message, dict) or message.get("level") != "error":
            continue
        raw_code = message.get("code")
        code = raw_code.get("code") if isinstance(raw_code, dict) else None
        primary = next(
            (
                span for span in message.get("spans") or ()
                if isinstance(span, dict) and span.get("is_primary") is True
            ),
            None,
        )
        children = []
        for child in list(message.get("children") or ())[:MAX_CHILDREN]:
            if not isinstance(child, dict):
                parse_error = True
                continue
            children.append({
                "level": _cut(child.get("level")),
                "message": _cut(child.get("message")),
                "files": sorted({
                    str(span.get("file_name"))
                    for span in child.get("spans") or ()
                    if isinstance(span, dict)
                    and isinstance(span.get("file_name"), str)
                }),
            })
        line_start = primary.get("line_start") if primary else None
        line_end = primary.get("line_end") if primary else None
        kept.append({
            "code": code if isinstance(code, str) else None,
            "message": _cut(message.get("message")),
            "file": (
                primary.get("file_name")
                if primary and isinstance(primary.get("file_name"), str)
                else None
            ),
            "line_start": line_start if _is_int(line_start) else None,
            "line_end": line_end if _is_int(line_end) else None,
            "children": children,
        })
    record = {
        "schema_version": ABSENCE_DIAGNOSTICS_SCHEMA,
        "test_file": test_file,
        "returncode": returncode,
        "complete": (
            returncode == 101
            and not parse_error
            and build_finished_failed
            and len(kept) <= MAX_ERRORS
        ),
        "errors": kept[:MAX_ERRORS],
    }
    if len(json.dumps(record, ensure_ascii=True)) > MAX_DIAGNOSTICS_BYTES:
        record["complete"] = False
        record["errors"] = []
    return record


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


_RECORD_KEYS = frozenset({
    "schema_version", "test_file", "returncode", "complete", "errors",
})
_ERROR_KEYS = frozenset({
    "code", "message", "file", "line_start", "line_end", "children",
})
_CHILD_KEYS = frozenset({"level", "message", "files"})


def validate_absence_diagnostics(payload: object) -> dict:
    """Return ``payload`` when it has exactly the record's shape."""

    def require(condition: bool, what: str) -> None:
        if not condition:
            raise ValueError(f"absence diagnostics: {what}")

    require(isinstance(payload, dict), "not a mapping")
    assert isinstance(payload, dict)
    require(set(payload) == _RECORD_KEYS, "wrong keys")
    require(payload["schema_version"] == ABSENCE_DIAGNOSTICS_SCHEMA, "schema")
    require(isinstance(payload["test_file"], str), "test_file")
    require(_is_int(payload["returncode"]), "returncode")
    require(isinstance(payload["complete"], bool), "complete")
    errors = payload["errors"]
    require(isinstance(errors, list) and len(errors) <= MAX_ERRORS, "errors")
    for error in errors:
        require(isinstance(error, dict) and set(error) == _ERROR_KEYS, "error")
        require(
            error["code"] is None or isinstance(error["code"], str), "code",
        )
        require(isinstance(error["message"], str), "message")
        require(
            error["file"] is None or isinstance(error["file"], str), "file",
        )
        for key in ("line_start", "line_end"):
            require(error[key] is None or _is_int(error[key]), key)
        children = error["children"]
        require(
            isinstance(children, list) and len(children) <= MAX_CHILDREN,
            "children",
        )
        for child in children:
            require(
                isinstance(child, dict) and set(child) == _CHILD_KEYS,
                "child",
            )
            require(isinstance(child["level"], str), "child level")
            require(isinstance(child["message"], str), "child message")
            require(
                isinstance(child["files"], list)
                and all(isinstance(name, str) for name in child["files"]),
                "child files",
            )
    return payload


# ----------------------------------------------------------------------
# Repository sources and the proof
# ----------------------------------------------------------------------


def source_token_index(
    root: Path,
    excluded_rel: Iterable[str],
) -> frozenset[str] | None:
    """Every identifier token of the ``.rs`` files under ``root``.

    ``target`` and ``.git`` trees and the ``excluded_rel`` files are left
    out; comments and strings count. ``None`` over the file or byte cap."""

    excluded = {PurePosixPath(rel).as_posix() for rel in excluded_rel}
    tokens: set[str] = set()
    files = 0
    total = 0
    root = Path(root)
    for directory, subdirs, names in os.walk(root):
        subdirs[:] = sorted(
            name for name in subdirs if name not in {"target", ".git"}
        )
        for name in sorted(names):
            if not name.endswith(".rs"):
                continue
            path = Path(directory) / name
            relative = path.relative_to(root).as_posix()
            if relative in excluded:
                continue
            files += 1
            if files > SOURCE_SCAN_MAX_FILES:
                return None
            data = path.read_bytes()
            total += len(data)
            if total > SOURCE_SCAN_MAX_BYTES:
                return None
            tokens |= identifier_tokens(data.decode("utf-8", errors="replace"))
    return frozenset(tokens)


def absence_proof(
    nodes: Mapping[str, AbsenceNode],
    diagnostics: object,
    *,
    test_file: str,
    binding_tokens: Mapping[str, frozenset[str] | None],
    source_tokens: frozenset[str] | None,
) -> tuple[dict[str, tuple[dict, ...]] | None, str | None, int | None]:
    """Prove every node's names absent, or name the first refusal.

    Returns ``(counted errors per attack id, None, None)`` when proven, else
    ``(None, refusal code, line)``; the line is given only for an error
    outside every node. ``binding_tokens`` holds the identifier tokens of
    each attack's bound requirement text (``None``: no authority)."""

    try:
        record = validate_absence_diagnostics(diagnostics)
    except ValueError:
        return None, "diagnostics_missing", None
    if record["test_file"] != test_file:
        return None, "diagnostics_missing", None
    if not record["complete"]:
        return None, "diagnostics_incomplete", None
    if source_tokens is None:
        return None, "source_scan_too_large", None
    accepted_files = {test_file, "/app/" + test_file}
    counted: dict[str, list[dict]] = {attack_id: [] for attack_id in nodes}
    reported: dict[str, set[str]] = {attack_id: set() for attack_id in nodes}
    for error in record["errors"]:
        code = error["code"]
        if (
            code is None
            and error["file"] is None
            and error["message"].startswith("aborting due to")
        ):
            continue
        if code not in UNRESOLVED_CODES:
            return None, "unexpected_error_code", None
        if error["file"] not in accepted_files:
            return None, "error_outside_test_file", None
        line_start, line_end = error["line_start"], error["line_end"]
        owners = [
            node for node in nodes.values()
            if line_start is not None
            and line_end is not None
            and node.first_line <= line_start
            and line_end <= node.last_line
        ]
        if len(owners) != 1:
            return None, "error_outside_absence_node", line_start
        (node,) = owners
        names = absent_names_of(code, error["message"])
        if names is None:
            return None, "unexpected_error_code", None
        if any(name not in node.names for name in names):
            return None, "name_not_listed", None
        if any(
            EXISTING_ITEM_HINT_RE.search(child["message"])
            for child in error["children"]
        ):
            return None, "compiler_suggests_existing_item", None
        for name in names:
            reported[node.attack_id].add(name)
            counted[node.attack_id].append({
                "code": code, "name": name, "line": line_start,
            })
    if not any(counted.values()):
        return None, "diagnostics_missing", None
    for node in nodes.values():
        if set(node.names) - reported[node.attack_id]:
            return None, "listed_name_not_unresolved", None
    for node in nodes.values():
        if set(node.names) & source_tokens:
            return None, "name_in_source", None
    for node in nodes.values():
        bound = binding_tokens.get(node.attack_id)
        if bound is None:
            return None, "no_authority", None
        if not set(node.names) <= bound:
            return None, "name_not_in_authority", None
    return (
        {
            attack_id: tuple(sorted(rows, key=lambda row: (row["line"], row["name"])))
            for attack_id, rows in counted.items()
        },
        None,
        None,
    )


# ----------------------------------------------------------------------
# SAFETY nodes that name absent code
# ----------------------------------------------------------------------


def rust_node_text_with_comments(source: str, test_id: str) -> str | None:
    """The node of ``test_id`` with its attribute and comment lines above.

    ``None`` unless ``fn <test_id>`` occurs exactly once and its body
    closes."""

    matches = list(re.finditer(r"\bfn\s+" + re.escape(test_id) + r"\b", source))
    if len(matches) != 1:
        return None
    match = matches[0]
    brace = source.find("{", match.end())
    if brace == -1:
        return None
    end = rust_brace_end(source, brace)
    if end == -1:
        return None
    start = source.rfind("\n", 0, match.start()) + 1
    while start > 0:
        previous_start = source.rfind("\n", 0, start - 1) + 1
        stripped = source[previous_start:start - 1].strip()
        if stripped.startswith("//") or stripped.startswith("#["):
            start = previous_start
        else:
            break
    return source[start:end]


def safety_node_absent_names(
    node_text: str,
    file_text: str,
    binding_tokens: frozenset[str],
    source_tokens: frozenset[str],
    *,
    exclude: frozenset[str],
) -> tuple[str, ...]:
    """Compound identifiers a skipped node mentions only in its comments or
    literals, that no code token of the generated file uses, that the bound
    requirement text names, and that no repository source contains."""

    _node_code, node_words = rust_code_and_text(node_text)
    file_code, _file_words = rust_code_and_text(file_text)
    candidates = compound_identifiers(node_words) - identifier_tokens(file_code)
    return tuple(sorted(
        (candidates & binding_tokens) - source_tokens - exclude
    ))
