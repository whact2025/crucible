# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Deferral of a failed admitted attack to the later tier that owns its files.

A Breach Defender that ends with the terminal ``BLOCKED`` report, changes
nothing, and faces exactly one admitted attack that failed before the fix may
be unable to fix it because the fix needs files that only a later tier of the
plan may write. In a tier that has a strict dependency descendant whose plan
paths hold a path named by the Defender's report or by the attack test (the
breach's own generated test files excluded), the attack is recorded as owed
to the first such tier. It stays required there under the unchanged
observation gate; the Architect refuses ``complete`` while it is owed.

This module is pure and uses the standard library only, so read-only tools
can load it by file path. Every input is duck-typed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

ATTACK_DEFERRAL_SCHEMA = "crucible.attack-deferral.v1"
LEDGER_SCHEMA = "crucible.attack-deferral-ledger.v1"
REASON_KIND = "defender_blocked"
NAME_SOURCES = ("attack_test", "defender_report")
MAX_TEXT_BYTES = 262_144
MAX_OWED_PER_TIER = 8
LEDGER_RELATIVE = ("attack_deferrals", "ledger.v1.json")
RECORD_STATUSES = frozenset({"proposed", "pending", "observed", "unobserved"})
STATUS_REASONS = frozenset({
    "destination_landed_without_observation",
    "destination_not_landed",
    "owed_attack_id_collision",
    "tier_dag_changed",
})
BLOCK_REASON_KINDS = frozenset({"cannot_fix", "disputes_attack"})
BLOCK_REASON_SOURCES = frozenset({"typed", "defaulted"})
# The admitted-candidate classes of an attack authority record; equal to
# the Breach constant of the same meaning (a test pins the equality).
CANDIDATE_CLASSIFICATIONS = frozenset({
    "compatible",
    "semantic_uncertainty_routed",
    "exact_root_recheck_routed",
})
# The bounded terminal report, as the Defender block-reason call reads it.
TERMINAL_REPORT_MAX_BYTES = 16 * 1024

_TOKEN = re.compile(r"[A-Za-z0-9_./\\-]+")
_SHA256 = re.compile(r"[0-9a-f]{64}")

_RECORD_KEYS = frozenset({
    "schema_version",
    "attack_id",
    "source_tier_id",
    "source_round",
    "destination_tier_id",
    "named_paths",
    "name_sources",
    "reason_kind",
    "block_reason_kind",
    "block_reason_source",
    "tier_dag_digest",
    "finding",
    "admission_record",
    "report_sha256",
    "attack_test_sha256",
    "status",
    "status_reason",
    "observed_by_run",
})
_FINDING_KEYS = frozenset({
    "id",
    "severity",
    "category",
    "criterion_id",
    "suggested_action",
    "evidence",
    "attack_spec",
})
_EVIDENCE_KEYS = frozenset({"kind", "location", "excerpt", "source_id"})
_ATTACK_SPEC_KEYS = frozenset({"setup", "stimulus", "oracle"})
_SEVERITIES = frozenset({"Critical", "High", "Medium", "Low"})


@dataclass(frozen=True)
class TierPaths:
    """One tier's identity, dependencies and sorted unique plan paths."""

    tier_id: str
    depends_on: tuple[str, ...]
    plan_paths: tuple[str, ...]


@dataclass(frozen=True)
class Destination:
    """The first later tier owning a named path, and what named it."""

    tier_id: str
    named_paths: tuple[str, ...]
    name_sources: tuple[str, ...]


def _scope_contains(scope_path: str, candidate: str) -> bool:
    # Same semantics as the Breach scope check.
    return candidate == scope_path or candidate.startswith(
        scope_path.rstrip("/") + "/"
    )


def _slice_plan_paths(slices: Iterable[object]) -> tuple[str, ...]:
    paths: set[str] = set()
    for slice_ in slices:
        directive = slice_.directive
        paths.update(str(p) for p in directive.files_in_scope)
        paths.update(str(p) for p in directive.creates_paths)
    return tuple(sorted(paths))


def tier_paths_from_dag(ordered_tiers: Iterable[object]) -> tuple[TierPaths, ...]:
    """Project an ordered sequence of plan tiers (``TierDAG.topo_order()``)."""

    return tuple(
        TierPaths(
            tier_id=str(tier.tier_id),
            depends_on=tuple(str(d) for d in tier.depends_on),
            plan_paths=_slice_plan_paths(tier.slices),
        )
        for tier in ordered_tiers
    )


def tier_paths_from_payload(tiers: Sequence[Mapping[str, object]]) -> tuple[TierPaths, ...]:
    """Project a plan's JSON tier list in the TierDAG's own topological order.

    The order is the FIFO Kahn walk of ``TierDAG.topo_order``: the queue is
    seeded with the zero-dependency tiers in list order and a dependent is
    appended when its last dependency is emitted, dependents visited in list
    order.
    """

    by_id: dict[str, Mapping[str, object]] = {}
    for tier in tiers:
        by_id[str(tier["tier_id"])] = tier
    in_deg = {
        str(t["tier_id"]): len(t.get("depends_on") or ()) for t in tiers
    }
    adj: dict[str, list[str]] = {tid: [] for tid in by_id}
    for tier in tiers:
        for dep in tier.get("depends_on") or ():
            if str(dep) not in by_id:
                raise ValueError("unknown tier dependency")
            adj[str(dep)].append(str(tier["tier_id"]))
    queue: deque[str] = deque(tid for tid, deg in in_deg.items() if deg == 0)
    ordered: list[TierPaths] = []
    while queue:
        tid = queue.popleft()
        tier = by_id[tid]
        paths: set[str] = set()
        for slice_ in tier.get("slices") or ():
            directive = slice_.get("directive") or {}
            paths.update(str(p) for p in directive.get("files_in_scope") or ())
            paths.update(str(p) for p in directive.get("creates_paths") or ())
        ordered.append(TierPaths(
            tier_id=tid,
            depends_on=tuple(str(d) for d in tier.get("depends_on") or ()),
            plan_paths=tuple(sorted(paths)),
        ))
        for dependent in adj[tid]:
            in_deg[dependent] -= 1
            if in_deg[dependent] == 0:
                queue.append(dependent)
    if len(ordered) != len(by_id):
        raise ValueError("cycle detected")
    return tuple(ordered)


def strict_descendants(tiers: Sequence[TierPaths], tier_id: str) -> frozenset[str]:
    """Every tier that depends, directly or transitively, on ``tier_id``."""

    known = {tier.tier_id for tier in tiers}
    if tier_id not in known:
        raise ValueError("tier is absent from the plan")
    children: dict[str, list[str]] = {tier.tier_id: [] for tier in tiers}
    for tier in tiers:
        for dependency in tier.depends_on:
            if dependency not in children:
                raise ValueError("plan contains an unknown dependency")
            children[dependency].append(tier.tier_id)
    discovered: set[str] = set()
    pending = list(children[tier_id])
    while pending:
        candidate = pending.pop()
        if candidate in discovered:
            continue
        discovered.add(candidate)
        pending.extend(children[candidate])
    return frozenset(discovered)


def path_tokens(text: str) -> tuple[str, ...]:
    """Path-like tokens of a bounded text prefix, normalized."""

    tokens: list[str] = []
    for raw in _TOKEN.findall(text[:MAX_TEXT_BYTES]):
        token = raw.replace("\\", "/").rstrip(".,:;")
        while token.startswith("./"):
            token = token[2:]
        if 3 <= len(token) <= 512 and ("/" in token or "." in token):
            tokens.append(token)
    return tuple(tokens)


def _basename(path: str) -> str:
    return path.rstrip("/").rsplit("/", 1)[-1]


def _forms(token: str) -> tuple[str, ...]:
    """The token and each suffix after a ``/`` that still holds a ``/``,
    longest first."""

    forms = [token]
    rest = token
    while "/" in rest:
        rest = rest.split("/", 1)[1]
        if "/" in rest and rest:
            forms.append(rest)
    return tuple(forms)


def named_plan_paths(
    text: str,
    all_plan_paths: Iterable[str],
    excluded_paths: Iterable[str],
) -> frozenset[str]:
    """The plan paths a text names; the excluded paths never name anything."""

    plan = tuple(sorted(set(all_plan_paths)))
    excluded = tuple(excluded_paths)
    excluded_bases = {_basename(path) for path in excluded}
    named: set[str] = set()
    for token in path_tokens(text):
        if "/" not in token:
            if token in excluded_bases:
                continue
            matches = [p for p in plan if _basename(p) == token]
            if len(matches) == 1:
                named.add(matches[0])
            continue
        forms = _forms(token)
        if any(
            _scope_contains(g, f) for f in forms for g in excluded
        ):
            continue
        for form in forms:
            hits = [p for p in plan if _scope_contains(p, form)]
            if hits:
                named.update(hits)
                break
    return frozenset(named)


def _later_tiers(tiers: Sequence[TierPaths], source_tier_id: str) -> list[TierPaths]:
    if source_tier_id not in {tier.tier_id for tier in tiers}:
        return []
    descendants = strict_descendants(tiers, source_tier_id)
    return [tier for tier in tiers if tier.tier_id in descendants]


def deferral_destination(
    tiers: Sequence[TierPaths],
    source_tier_id: str,
    texts: Mapping[str, str],
    excluded_paths: Iterable[str],
) -> Destination | None:
    """The first strict descendant whose plan paths hold a named path."""

    later = _later_tiers(tiers, source_tier_id)
    if not later:
        return None
    all_paths = {path for tier in tiers for path in tier.plan_paths}
    excluded = tuple(excluded_paths)
    named = {
        source: named_plan_paths(texts.get(source, ""), all_paths, excluded)
        for source in NAME_SOURCES
    }
    for tier in later:
        own = set(tier.plan_paths)
        hit = (named["attack_test"] | named["defender_report"]) & own
        if hit:
            return Destination(
                tier_id=tier.tier_id,
                named_paths=tuple(sorted(hit)),
                name_sources=tuple(sorted(
                    source for source in NAME_SOURCES if named[source] & own
                )),
            )
    return None


def destination_from_named(
    tiers: Sequence[TierPaths],
    source_tier_id: str,
    named_paths: Iterable[str],
) -> str | None:
    """Recompute the destination from stored named paths."""

    named = set(named_paths)
    for tier in _later_tiers(tiers, source_tier_id):
        if named & set(tier.plan_paths):
            return tier.tier_id
    return None


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def terminal_report_from_transcript(transcript: bytes) -> str | None:
    """The bounded final assistant message of a retained transcript."""

    try:
        payload = json.loads(transcript)
    except (TypeError, UnicodeDecodeError, ValueError):
        return None
    if not isinstance(payload, list) or not payload:
        return None
    terminal = payload[-1]
    if not isinstance(terminal, dict) or terminal.get("role") != "assistant":
        return None
    content = terminal.get("content")
    if not isinstance(content, str):
        return None
    return content.encode("utf-8")[:TERMINAL_REPORT_MAX_BYTES].decode(
        "utf-8", errors="ignore",
    )


def generated_test_text(blobs: Iterable[bytes]) -> str:
    """Concatenate generated test files, each bounded, decoded leniently."""

    return "\n".join(
        blob[:MAX_TEXT_BYTES].decode("utf-8", errors="replace")
        for blob in blobs
    )


def added_file_bytes_from_diff(diff: str, relative_path: str) -> bytes | None:
    """The ``+`` lines of one file's hunk in a unified diff (a new file's
    diff carries all of its lines); ``None`` when the file is absent."""

    lines: list[str] = []
    inside = False
    found = False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            inside = False
            continue
        if line.startswith("+++ "):
            target = line[4:].strip()
            if target.startswith("b/"):
                target = target[2:]
            inside = target == relative_path
            found = found or inside
            continue
        if inside and line.startswith("+"):
            lines.append(line[1:])
    if not found:
        return None
    return ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_str(value: object, *, empty: bool = False) -> bool:
    return isinstance(value, str) and (empty or bool(value))


def _validate_finding(payload: object) -> None:
    _require(isinstance(payload, dict), "finding must be an object")
    assert isinstance(payload, dict)
    _require(set(payload) == _FINDING_KEYS, "finding has the wrong keys")
    for key in ("id", "category", "criterion_id"):
        _require(_is_str(payload[key]), f"finding {key} must be a string")
    _require(payload["severity"] in _SEVERITIES, "finding severity is unknown")
    _require(
        payload["suggested_action"] is None
        or isinstance(payload["suggested_action"], str),
        "finding suggested_action must be a string or null",
    )
    evidence = payload["evidence"]
    _require(isinstance(evidence, list), "finding evidence must be a list")
    for item in evidence:
        _require(
            isinstance(item, dict) and set(item) == _EVIDENCE_KEYS,
            "finding evidence has the wrong keys",
        )
        _require(
            all(isinstance(item[key], str) for key in _EVIDENCE_KEYS),
            "finding evidence fields must be strings",
        )
    spec = payload["attack_spec"]
    _require(
        isinstance(spec, dict) and set(spec) == _ATTACK_SPEC_KEYS,
        "finding attack_spec has the wrong keys",
    )
    _require(
        all(isinstance(spec[key], str) for key in _ATTACK_SPEC_KEYS),
        "finding attack_spec fields must be strings",
    )


def _validate_admission(payload: object, attack_id: str) -> None:
    _require(isinstance(payload, dict), "admission_record must be an object")
    assert isinstance(payload, dict)
    _require(
        payload.get("attack_id") == attack_id,
        "admission_record names another attack",
    )
    _require(
        payload.get("classification") in CANDIDATE_CLASSIFICATIONS,
        "admission_record is not an admitted candidate",
    )
    bindings = payload.get("requirement_bindings")
    _require(
        isinstance(bindings, list) and bool(bindings),
        "admission_record has no requirement binding",
    )
    for binding in bindings:
        _require(isinstance(binding, dict), "binding must be an object")
        index = binding.get("requirement_index")
        _require(
            _is_str(binding.get("slice_id"))
            and isinstance(index, int)
            and not isinstance(index, bool)
            and index >= 0
            and isinstance(binding.get("requirement_ref"), str),
            "binding is malformed",
        )


def validate_record(payload: object) -> dict:
    """Return a copy of a valid deferral record or raise ``ValueError``."""

    _require(isinstance(payload, dict), "deferral record must be an object")
    assert isinstance(payload, dict)
    _require(set(payload) == _RECORD_KEYS, "deferral record has the wrong keys")
    _require(
        payload["schema_version"] == ATTACK_DEFERRAL_SCHEMA,
        "deferral record has the wrong schema",
    )
    for key in ("attack_id", "source_tier_id", "destination_tier_id",
                "tier_dag_digest"):
        _require(_is_str(payload[key]), f"{key} must be a non-empty string")
    _require(
        payload["source_tier_id"] != payload["destination_tier_id"],
        "a deferral cannot stay in its source tier",
    )
    round_number = payload["source_round"]
    _require(
        isinstance(round_number, int)
        and not isinstance(round_number, bool)
        and round_number >= 0,
        "source_round must be a non-negative integer",
    )
    named = payload["named_paths"]
    _require(
        isinstance(named, list) and bool(named)
        and all(_is_str(p) for p in named)
        and named == sorted(set(named)),
        "named_paths must be a sorted unique non-empty list",
    )
    sources = payload["name_sources"]
    _require(
        isinstance(sources, list) and bool(sources)
        and all(s in NAME_SOURCES for s in sources)
        and sources == sorted(set(sources)),
        "name_sources must be a sorted unique non-empty list",
    )
    _require(payload["reason_kind"] == REASON_KIND, "reason_kind is unknown")
    _require(
        payload["block_reason_kind"] in BLOCK_REASON_KINDS,
        "block_reason_kind is unknown",
    )
    _require(
        payload["block_reason_source"] in BLOCK_REASON_SOURCES,
        "block_reason_source is unknown",
    )
    _validate_finding(payload["finding"])
    _require(
        payload["finding"]["id"] == payload["attack_id"],
        "finding names another attack",
    )
    _validate_admission(payload["admission_record"], payload["attack_id"])
    for key in ("report_sha256", "attack_test_sha256"):
        value = payload[key]
        _require(
            value is None or (isinstance(value, str) and _SHA256.fullmatch(value)),
            f"{key} must be a sha256 hex digest or null",
        )
    _require(payload["status"] in RECORD_STATUSES, "status is unknown")
    reason = payload["status_reason"]
    _require(
        reason is None or reason in STATUS_REASONS,
        "status_reason is unknown",
    )
    _require(
        payload["observed_by_run"] is None or _is_str(payload["observed_by_run"]),
        "observed_by_run must be a string or null",
    )
    _require(
        (payload["status"] == "observed") == (payload["observed_by_run"] is not None),
        "observed_by_run is set exactly for an observed record",
    )
    return json.loads(json.dumps(payload))


def round_summaries_allow_deferral(
    rounds: Sequence[Mapping[str, object]],
    record: Mapping[str, object],
) -> str | None:
    """Return ``None`` when a breach's round summaries carry exactly the one
    admitted attack the proposal names, else the refusal reason.

    The admission record set of a round holds every classified attack,
    admitted or not; an attack is admitted when it has a candidate
    classification and the isolated entailment gate entailed it.
    """

    if not rounds:
        return "no_rounds"
    attack_id = record.get("attack_id")
    proposal_admission = record.get("admission_record")
    matched = False
    for summary in rounds:
        admitted = summary.get("admitted_findings")
        if not isinstance(admitted, int) or isinstance(admitted, bool):
            return "malformed_round"
        if admitted not in (0, 1):
            return "multiple_admitted_attacks"
        admissions = summary.get("authority_admissions")
        if not isinstance(admissions, list):
            return "malformed_round"
        entailed = [
            item for item in admissions
            if isinstance(item, dict)
            and item.get("classification") in CANDIDATE_CLASSIFICATIONS
            and item.get("entailment") == "entailed"
        ]
        if any(item.get("attack_id") != attack_id for item in entailed):
            return "other_admitted_attack"
        if admitted == 1 and len(entailed) != 1:
            return "admission_count_mismatch"
        if any(item == proposal_admission for item in entailed):
            matched = True
    if not matched:
        return "admission_record_mismatch"
    return None


def ledger_path(spec_dir: Path) -> Path:
    return Path(spec_dir).joinpath(*LEDGER_RELATIVE)


def _ledger_key(record: Mapping[str, object]) -> tuple[str, str]:
    return (str(record["source_tier_id"]), str(record["attack_id"]))


def load_ledger(path: Path) -> tuple[dict, ...]:
    """Read a ledger; a missing file is empty, anything invalid raises."""

    try:
        raw = Path(path).read_bytes()
    except FileNotFoundError:
        return ()
    except OSError as exc:
        raise ValueError("attack deferral ledger is unreadable") from exc
    try:
        payload = json.loads(raw)
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError("attack deferral ledger is not JSON") from exc
    _require(
        isinstance(payload, dict)
        and set(payload) == {"schema_version", "records"}
        and payload["schema_version"] == LEDGER_SCHEMA
        and isinstance(payload["records"], list),
        "attack deferral ledger has the wrong shape",
    )
    records = tuple(validate_record(item) for item in payload["records"])
    keys = [_ledger_key(record) for record in records]
    _require(len(keys) == len(set(keys)), "attack deferral ledger repeats a key")
    _require(
        all(record["status"] != "proposed" for record in records),
        "attack deferral ledger holds a proposal",
    )
    return records


def write_ledger(path: Path, records: Iterable[Mapping[str, object]]) -> None:
    """Atomically replace the ledger with the given records."""

    validated = [validate_record(record) for record in records]
    keys = [_ledger_key(record) for record in validated]
    _require(len(keys) == len(set(keys)), "attack deferral ledger repeats a key")
    validated.sort(key=_ledger_key)
    blob = json.dumps(
        {"schema_version": LEDGER_SCHEMA, "records": validated},
        sort_keys=True,
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("ascii")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(
        prefix=".ledger.", suffix=".tmp", dir=str(target.parent),
    )
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(blob)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, target)
    except BaseException:
        try:
            os.unlink(temp)
        except OSError:
            pass
        raise
    try:
        dir_fd = os.open(str(target.parent), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)
