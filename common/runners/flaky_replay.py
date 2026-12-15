# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Protocol of the development runner's base evidence mode.

A gate that fails on tests which passed at an earlier gate on the same
candidate may, by a later workflow step, ask the trusted development runner
whether those tests also fail now and then on the unchanged code.  The runner
answers by playing the gate's own suite command on the clean-base container
exactly once per call (``FLAKY_BASE_PLAYS_PER_CALL``): every requested id has
a budget of exactly one play, so a workflow that wants more base plays makes
more calls, each paired with a play of its own on the candidate.  A workflow
step plays at most ``FLAKY_BASE_PLAYS_PER_ID`` such calls per test id and
evidence record.  This module holds the request the workflow sends and the
record the runner returns, with strict parsers for both; it performs no I/O.

The request key is a workflow-owned runner control: no canonical Spec value,
slice or language overlay, runtime metadata or ordinary gate can carry it.
Only the tier's shipping-gate replay sends the request.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

from crucible.common.runners.repair_progress import (
    FAILING_TEST_ID_MAX_CHARS,
    FAILING_TEST_IDS_MAX_COUNT,
)

# The runner parameter that carries a request.
FLAKY_BASE_EVIDENCE_REQUEST_KEY = "dev_verify_flaky_base_evidence_request"
# The runner payload key that carries the record.
FLAKY_BASE_EVIDENCE_OUTPUT_KEY = "flaky_base_evidence"
# The value key (1.0) that marks a payload of this mode.
FLAKY_BASE_EVIDENCE_VALUE = "dev_verify_flaky_base_evidence"
REQUEST_SCHEMA = "crucible.runner-flaky-base-evidence-request.v2"
RECORD_SCHEMA = "crucible.runner-flaky-base-evidence.v2"

# At most this many test ids per request.
FLAKY_REPLAY_CAP = 3
# At most this many clean-base plays per test id and evidence record (one
# tier call of the replay), one per call.
FLAKY_BASE_PLAYS_PER_ID = 20
# Every requested id's budget in one call, and the most plays a record holds:
# a call never plays the base more than once.
FLAKY_BASE_PLAYS_PER_CALL = 1
# A play records at most this many of its failing ids, as observations only.
FLAKY_OBSERVED_IDS_PER_PLAY = FAILING_TEST_IDS_MAX_COUNT
FLAKY_ID_MAX_CHARS = FAILING_TEST_ID_MAX_CHARS

RECORD_STATUSES = frozenset({
    "complete",
    "time_exhausted",
    "base_unavailable",
    "deadline",
    "refused",
})
ID_STATUSES = frozenset({
    "found",
    "not_found",
    "not_requested",
    "time_exhausted",
    "base_unavailable",
    "deadline",
})
PLAY_REASONS = frozenset({
    "counted",
    "process_status",
    "invalid_parse",
    "incomplete_failure_set",
    "parser_differs",
    "gate_residue",
})

_REQUEST_KEYS = frozenset({"schema_version", "ids", "budgets"})
_RECORD_KEYS = frozenset({
    "schema_version",
    "status",
    "clean_after",
    "base_identity",
    "max_plays_per_id",
    "plays",
    "ids",
})
_IDENTITY_KEYS = (
    "image_digest",
    "base_commit",
    "command_sha256",
    "language",
    "parser",
)
_PLAY_KEYS = frozenset({
    "index",
    "process_returncode",
    "counted",
    "reason",
    "parser_kind",
    "tests_run",
    "tests_failed",
    "output_sha256",
    "wall_seconds",
    "failing_ids",
    "failing_ids_truncated",
})
_ID_KEYS = frozenset({"id", "budget", "plays", "status", "evidence"})
_EVIDENCE_KEYS = frozenset({
    "play",
    "fingerprint",
    "output_sha256",
    "parser_kind",
    "tests_run",
    "wall_seconds",
})
_SHA256_HEX_RE = re.compile(r"[0-9a-f]{64}\Z")


@dataclass(frozen=True)
class BaseIdentity:
    """The clean base the plays ran on, as the baseline cache keys it."""

    image_digest: str
    base_commit: str
    command_sha256: str
    language: str
    parser: str


@dataclass(frozen=True)
class BaseEvidencePlay:
    """One play of the suite command on the clean-base container."""

    index: int
    process_returncode: int
    counted: bool
    reason: str
    parser_kind: str
    tests_run: int | None
    tests_failed: int
    output_sha256: str
    wall_seconds: float
    # Observations only: never evidence for any id.
    failing_ids: tuple[str, ...]
    failing_ids_truncated: bool


@dataclass(frozen=True)
class IdEvidence:
    """The counted play in which a requested id failed."""

    play: int
    fingerprint: str
    output_sha256: str
    parser_kind: str
    tests_run: int
    wall_seconds: float


@dataclass(frozen=True)
class BaseEvidenceId:
    """What one call found for one requested id."""

    id: str
    budget: int
    plays: int
    status: str
    evidence: IdEvidence | None


@dataclass(frozen=True)
class BaseEvidenceRecord:
    """The runner's answer to one request."""

    status: str
    clean_after: bool
    base_identity: BaseIdentity | None
    plays: tuple[BaseEvidencePlay, ...]
    ids: tuple[BaseEvidenceId, ...]
    max_plays_per_id: int = FLAKY_BASE_PLAYS_PER_CALL


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def valid_test_id(value: object) -> bool:
    """Whether ``value`` is a test id a request may carry."""

    return (
        isinstance(value, str)
        and 1 <= len(value) <= FLAKY_ID_MAX_CHARS
        and all(ord(ch) >= 0x20 and ord(ch) != 0x7F for ch in value)
    )


def _validated(
    ids: object,
    budgets: object,
) -> tuple[tuple[str, ...], tuple[int, ...]]:
    if not isinstance(ids, (list, tuple)) or not isinstance(
        budgets, (list, tuple),
    ):
        raise ValueError("flaky base evidence ids and budgets must be lists")
    if not 1 <= len(ids) <= FLAKY_REPLAY_CAP:
        raise ValueError(
            "flaky base evidence request needs 1 to "
            f"{FLAKY_REPLAY_CAP} test ids"
        )
    if len(budgets) != len(ids):
        raise ValueError("flaky base evidence budgets must match the ids")
    if not all(valid_test_id(test_id) for test_id in ids):
        raise ValueError("flaky base evidence test id is invalid")
    if len(set(ids)) != len(ids):
        raise ValueError("flaky base evidence test ids must be unique")
    if not all(
        _is_int(budget) and budget == FLAKY_BASE_PLAYS_PER_CALL
        for budget in budgets
    ):
        raise ValueError(
            "flaky base evidence budget must be exactly "
            f"{FLAKY_BASE_PLAYS_PER_CALL}"
        )
    return tuple(ids), tuple(budgets)


def build_request(
    ids: tuple[str, ...],
    budgets: tuple[int, ...],
) -> dict[str, object]:
    """Return the runner parameter value of one request."""

    checked_ids, checked_budgets = _validated(ids, budgets)
    return {
        "schema_version": REQUEST_SCHEMA,
        "ids": list(checked_ids),
        "budgets": list(checked_budgets),
    }


def parse_request(raw: object) -> tuple[tuple[str, ...], tuple[int, ...]]:
    """Return ``(ids, budgets)`` of a request; raise ``ValueError`` otherwise."""

    if not isinstance(raw, dict) or set(raw) != _REQUEST_KEYS:
        raise ValueError("flaky base evidence request has the wrong keys")
    if raw["schema_version"] != REQUEST_SCHEMA:
        raise ValueError("flaky base evidence request schema is unsupported")
    return _validated(raw["ids"], raw["budgets"])


def base_identity_key(
    identity: BaseIdentity,
) -> tuple[str, str, str, str, str]:
    """Return the key under which evidence about one clean base is kept."""

    return (
        identity.image_digest,
        identity.base_commit,
        identity.command_sha256,
        identity.language,
        identity.parser,
    )


def record_payload(record: BaseEvidenceRecord) -> dict[str, object]:
    """Return the JSON form of a record (what ``parse_record`` reads)."""

    identity = record.base_identity
    return {
        "schema_version": RECORD_SCHEMA,
        "status": record.status,
        "clean_after": record.clean_after,
        "base_identity": (
            None if identity is None
            else {key: getattr(identity, key) for key in _IDENTITY_KEYS}
        ),
        "max_plays_per_id": record.max_plays_per_id,
        "plays": [
            {
                "index": play.index,
                "process_returncode": play.process_returncode,
                "counted": play.counted,
                "reason": play.reason,
                "parser_kind": play.parser_kind,
                "tests_run": play.tests_run,
                "tests_failed": play.tests_failed,
                "output_sha256": play.output_sha256,
                "wall_seconds": play.wall_seconds,
                "failing_ids": list(play.failing_ids),
                "failing_ids_truncated": play.failing_ids_truncated,
            }
            for play in record.plays
        ],
        "ids": [
            {
                "id": entry.id,
                "budget": entry.budget,
                "plays": entry.plays,
                "status": entry.status,
                "evidence": (
                    None if entry.evidence is None
                    else {
                        "play": entry.evidence.play,
                        "fingerprint": entry.evidence.fingerprint,
                        "output_sha256": entry.evidence.output_sha256,
                        "parser_kind": entry.evidence.parser_kind,
                        "tests_run": entry.evidence.tests_run,
                        "wall_seconds": entry.evidence.wall_seconds,
                    }
                ),
            }
            for entry in record.ids
        ],
    }


def _seconds(value: object) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or float(value) < 0.0
    ):
        raise ValueError("flaky base evidence wall time is invalid")
    return float(value)


def _parse_identity(raw: object) -> BaseIdentity | None:
    if raw is None:
        return None
    if not isinstance(raw, dict) or set(raw) != set(_IDENTITY_KEYS):
        raise ValueError("flaky base evidence identity has the wrong keys")
    if not all(isinstance(raw[key], str) for key in _IDENTITY_KEYS):
        raise ValueError("flaky base evidence identity field is not a string")
    if _SHA256_HEX_RE.fullmatch(raw["command_sha256"]) is None:
        raise ValueError("flaky base evidence command digest is invalid")
    return BaseIdentity(**{key: raw[key] for key in _IDENTITY_KEYS})


def _parse_play(raw: object, expected_index: int) -> BaseEvidencePlay:
    if not isinstance(raw, dict) or set(raw) != _PLAY_KEYS:
        raise ValueError("flaky base evidence play has the wrong keys")
    tests_run = raw["tests_run"]
    failing_ids = raw["failing_ids"]
    if (
        not _is_int(raw["index"])
        or raw["index"] != expected_index
        or not _is_int(raw["process_returncode"])
        or not isinstance(raw["counted"], bool)
        or raw["reason"] not in PLAY_REASONS
        or raw["counted"] != (raw["reason"] == "counted")
        or not isinstance(raw["parser_kind"], str)
        or (tests_run is not None and (not _is_int(tests_run) or tests_run < 0))
        or not _is_int(raw["tests_failed"])
        or raw["tests_failed"] < 0
        or not isinstance(raw["output_sha256"], str)
        or _SHA256_HEX_RE.fullmatch(raw["output_sha256"]) is None
        or not isinstance(failing_ids, list)
        or len(failing_ids) > FLAKY_OBSERVED_IDS_PER_PLAY
        or not all(
            isinstance(item, str) and len(item) <= FLAKY_ID_MAX_CHARS
            for item in failing_ids
        )
        or not isinstance(raw["failing_ids_truncated"], bool)
    ):
        raise ValueError("flaky base evidence play is invalid")
    if raw["counted"] and (
        raw["process_returncode"] not in {0, 1}
        or tests_run is None
        or tests_run <= 0
    ):
        raise ValueError("flaky base evidence counted play is invalid")
    return BaseEvidencePlay(
        index=raw["index"],
        process_returncode=raw["process_returncode"],
        counted=raw["counted"],
        reason=raw["reason"],
        parser_kind=raw["parser_kind"],
        tests_run=tests_run,
        tests_failed=raw["tests_failed"],
        output_sha256=raw["output_sha256"],
        wall_seconds=_seconds(raw["wall_seconds"]),
        failing_ids=tuple(failing_ids),
        failing_ids_truncated=raw["failing_ids_truncated"],
    )


def _parse_evidence(
    raw: object,
    *,
    test_id: str,
    plays: tuple[BaseEvidencePlay, ...],
) -> IdEvidence:
    if not isinstance(raw, dict) or set(raw) != _EVIDENCE_KEYS:
        raise ValueError("flaky base evidence entry has the wrong keys")
    play_index = raw["play"]
    if not _is_int(play_index) or not 1 <= play_index <= len(plays):
        raise ValueError("flaky base evidence names no play of this call")
    play = plays[play_index - 1]
    if (
        not play.counted
        or play.tests_failed < 1
        or (test_id not in play.failing_ids and not play.failing_ids_truncated)
    ):
        raise ValueError(
            "flaky base evidence names a play that did not fail the id"
        )
    fingerprint = raw["fingerprint"]
    if (
        not isinstance(fingerprint, str)
        or not fingerprint
        or raw["output_sha256"] != play.output_sha256
        or raw["parser_kind"] != play.parser_kind
        or not _is_int(raw["tests_run"])
        or raw["tests_run"] != play.tests_run
        or _seconds(raw["wall_seconds"]) != play.wall_seconds
    ):
        raise ValueError("flaky base evidence does not match its play")
    return IdEvidence(
        play=play_index,
        fingerprint=fingerprint,
        output_sha256=play.output_sha256,
        parser_kind=play.parser_kind,
        tests_run=play.tests_run,
        wall_seconds=play.wall_seconds,
    )


def _parse_id(
    raw: object,
    *,
    record_status: str,
    clean_after: bool,
    plays: tuple[BaseEvidencePlay, ...],
) -> BaseEvidenceId:
    if not isinstance(raw, dict) or set(raw) != _ID_KEYS:
        raise ValueError("flaky base evidence id entry has the wrong keys")
    test_id = raw["id"]
    budget = raw["budget"]
    played = raw["plays"]
    status = raw["status"]
    if (
        not valid_test_id(test_id)
        or not _is_int(budget)
        or budget != FLAKY_BASE_PLAYS_PER_CALL
        or not _is_int(played)
        or not 0 <= played <= budget
        or status not in ID_STATUSES
    ):
        raise ValueError("flaky base evidence id entry is invalid")
    if (status == "not_requested") != (budget == 0):
        raise ValueError(
            "flaky base evidence id is not_requested exactly at budget 0"
        )
    if record_status in {"complete", "time_exhausted"}:
        allowed = {"found", "not_found", "not_requested"}
        if record_status == "time_exhausted":
            allowed.add("time_exhausted")
    else:
        allowed = {record_status, "not_requested"}
    if status not in allowed:
        raise ValueError(
            "flaky base evidence id status does not match the call's status"
        )
    if status == "not_found" and played != budget:
        raise ValueError("flaky base evidence id was not played its budget")
    if status == "time_exhausted" and played >= budget:
        raise ValueError("flaky base evidence id had no budget left")
    evidence: IdEvidence | None = None
    if status == "found":
        if not clean_after:
            raise ValueError(
                "flaky base evidence found on a base not shown clean after"
            )
        evidence = _parse_evidence(raw["evidence"], test_id=test_id, plays=plays)
        if evidence.play != played:
            raise ValueError("flaky base evidence id was played past its find")
    elif raw["evidence"] is not None:
        raise ValueError("flaky base evidence on an id that was not found")
    return BaseEvidenceId(
        id=test_id,
        budget=budget,
        plays=played,
        status=status,
        evidence=evidence,
    )


def parse_record(raw: object) -> BaseEvidenceRecord:
    """Return the record of one call; raise ``ValueError`` on any deviation."""

    if not isinstance(raw, dict) or set(raw) != _RECORD_KEYS:
        raise ValueError("flaky base evidence record has the wrong keys")
    status = raw["status"]
    clean_after = raw["clean_after"]
    if (
        raw["schema_version"] != RECORD_SCHEMA
        or status not in RECORD_STATUSES
        or not isinstance(clean_after, bool)
        or not _is_int(raw["max_plays_per_id"])
        or raw["max_plays_per_id"] != FLAKY_BASE_PLAYS_PER_CALL
        or not isinstance(raw["plays"], list)
        or not isinstance(raw["ids"], list)
    ):
        raise ValueError("flaky base evidence record is invalid")
    if status in {"complete", "time_exhausted"} and not clean_after:
        raise ValueError("flaky base evidence record is not clean after")
    if status in {"deadline", "refused"} and clean_after:
        raise ValueError("flaky base evidence record cannot be clean after")
    identity = _parse_identity(raw["base_identity"])
    if len(raw["plays"]) > FLAKY_BASE_PLAYS_PER_CALL:
        raise ValueError("flaky base evidence record has too many plays")
    plays = tuple(
        _parse_play(item, index)
        for index, item in enumerate(raw["plays"], start=1)
    )
    if identity is None and (
        status not in {"refused", "base_unavailable"} or plays
    ):
        raise ValueError("flaky base evidence record lacks its base identity")
    if status == "refused":
        if identity is not None or plays or raw["ids"]:
            raise ValueError("a refused flaky base evidence record is not empty")
        return BaseEvidenceRecord(
            status=status,
            clean_after=False,
            base_identity=None,
            plays=(),
            ids=(),
        )
    if not 1 <= len(raw["ids"]) <= FLAKY_REPLAY_CAP:
        raise ValueError("flaky base evidence record has 1 to 3 ids")
    ids = tuple(
        _parse_id(
            item,
            record_status=status,
            clean_after=clean_after,
            plays=plays,
        )
        for item in raw["ids"]
    )
    if len({entry.id for entry in ids}) != len(ids):
        raise ValueError("flaky base evidence record repeats an id")
    # An id's ``plays`` counts the plays charged to it; on a call that
    # stopped, the last charged play may have ended in an exception before
    # it was recorded.
    charged = max(entry.plays for entry in ids)
    if not (
        charged == len(plays)
        or (
            status in {"base_unavailable", "deadline"}
            and charged == len(plays) + 1
        )
    ):
        raise ValueError("flaky base evidence plays do not match the ids")
    return BaseEvidenceRecord(
        status=status,
        clean_after=clean_after,
        base_identity=identity,
        plays=plays,
        ids=ids,
    )


__all__ = [
    "BaseEvidenceId",
    "BaseEvidencePlay",
    "BaseEvidenceRecord",
    "BaseIdentity",
    "FLAKY_BASE_EVIDENCE_OUTPUT_KEY",
    "FLAKY_BASE_EVIDENCE_REQUEST_KEY",
    "FLAKY_BASE_EVIDENCE_VALUE",
    "FLAKY_BASE_PLAYS_PER_CALL",
    "FLAKY_BASE_PLAYS_PER_ID",
    "FLAKY_ID_MAX_CHARS",
    "FLAKY_OBSERVED_IDS_PER_PLAY",
    "FLAKY_REPLAY_CAP",
    "IdEvidence",
    "RECORD_SCHEMA",
    "REQUEST_SCHEMA",
    "base_identity_key",
    "build_request",
    "parse_record",
    "parse_request",
    "record_payload",
    "valid_test_id",
]
