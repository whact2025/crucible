# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Recorded-only notes on a planner draft.

Nothing here is a gate. Each note is a Medium deterministic ``Finding`` that
is recorded with the draft and handed to its Critic and Judge through the
``planner_draft_notes`` review-context field (see ``_plan_validation``). A
note never blocks a draft, never enters the candidate validator and never
grants a correction of any field, slice or tier.

* ``planner_draft_lost_slice``: a slice the planner's natural-end draft held
  and its forced schema-bound reply does not.
* ``intent_names_absent_slice``: an intent word that is not a slice of the
  plan and is either a slice id of an earlier draft or only shaped like the
  plan's own ids (a shape match may be an ordinary word, such as ``s3``).
* ``intent_names_undeclared_reference``: an intent names a reference id that
  is not declared on its own slice (declared on another slice, or known from
  an earlier draft).
"""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

from assay.types.findings import Evidence, Finding


# A slice id of the plan's own shape: letters, digits, then optionally a
# separator and more. The letters are the prefix the plan's ids share.
_SLICE_SHAPE = re.compile(r"([A-Za-z]+)\d+(?:[_-][A-Za-z0-9_-]*)?\Z")
# A token as a reference or slice id may be written (stable-id characters).
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _plan_object(text: str) -> dict[str, Any] | None:
    """The JSON object of a draft: the whole text, its one fence, or its braces."""

    body = text.strip()
    if body.startswith("```"):
        lines = body.splitlines()
        body = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    candidates = [body]
    start, end = body.find("{"), body.rfind("}")
    if 0 <= start < end:
        candidates.append(body[start : end + 1])
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (ValueError, RecursionError):
            # Recorded only: a text nested too deep to read has no ids.
            continue
        if isinstance(value, dict):
            return value
    return None


def _draft_slices(text: str | None) -> list[dict[str, Any]] | None:
    """The slice objects of a draft text, or ``None`` when no plan is readable."""

    if not text:
        return None
    payload = _plan_object(text)
    tiers = payload.get("tiers") if payload is not None else None
    if not isinstance(tiers, list):
        return None
    found: list[dict[str, Any]] = []
    for tier in tiers:
        slices = tier.get("slices") if isinstance(tier, dict) else None
        for item in slices if isinstance(slices, list) else ():
            if isinstance(item, dict):
                found.append(item)
    return found


def draft_slice_ids(text: str | None) -> tuple[str, ...] | None:
    """Slice ids of a draft text in order, or ``None`` when no plan is readable.

    A slice's ``id`` is read, else its ``slice_id``, else its directive's
    ``slice_id``. Only ids are read; nothing else of the text is kept.
    """

    slices = _draft_slices(text)
    if slices is None:
        return None
    ids: list[str] = []
    for item in slices:
        directive = item.get("directive")
        value = item.get("id")
        if not isinstance(value, str):
            value = item.get("slice_id")
        if not isinstance(value, str) and isinstance(directive, dict):
            value = directive.get("slice_id")
        if isinstance(value, str) and value not in ids:
            ids.append(value)
    return tuple(ids)


def draft_reference_ids(text: str | None) -> tuple[str, ...] | None:
    """Read-only reference ids a draft text declares, in order, once each.

    ``None`` when no plan is readable. Only ids are read.
    """

    slices = _draft_slices(text)
    if slices is None:
        return None
    ids: list[str] = []
    for item in slices:
        directive = item.get("directive")
        references = (
            directive.get("read_only_references") if isinstance(directive, dict) else None
        )
        for reference in references if isinstance(references, list) else ():
            value = reference.get("reference_id") if isinstance(reference, dict) else None
            if isinstance(value, str) and value not in ids:
                ids.append(value)
    return tuple(ids)


def _note(note_id: str, category: str, location: str, named: str) -> Finding:
    return Finding(
        id=note_id,
        severity="Medium",
        category=category,
        evidence=(
            Evidence(kind="recorded_draft_note", location=location, excerpt=named),
        ),
        suggested_action=None,
        source="deterministic",
    )


def lost_slice_notes(
    natural: Iterable[str] | None, forced: Iterable[str] | None,
) -> tuple[Finding, ...]:
    """One note per slice id of the natural draft the forced reply lacks."""

    if natural is None or forced is None:
        return ()
    kept = set(forced)
    return tuple(
        _note(
            f"planner_draft_lost_slice__{slice_id}",
            "planner_draft_lost_slice",
            "tier_dag",
            slice_id,
        )
        for slice_id in dict.fromkeys(natural)
        if slice_id not in kept
    )


def intent_id_notes(
    dag: Any,
    *,
    known_slice_ids: Iterable[str] = (),
    known_reference_ids: Iterable[str] = (),
) -> tuple[Finding, ...]:
    """Notes for intent words shaped like absent slice ids, or undeclared references.

    An absent-slice note is confirmed only for a known slice id; a word that
    merely has the plan's slice-id shape may be an ordinary word.
    ``known_slice_ids`` and ``known_reference_ids`` are ids of an earlier draft
    of the same plan (for example the natural-end draft of a forced reply).
    A reference id is recognised only when some slice declares it or it is
    known; a word an intent uses that no draft ever declared is not noted.
    """

    slice_ids = {
        name
        for tier in dag.tiers
        for slice_ in tier.slices
        for name in (slice_.id, slice_.directive.slice_id)
    }
    tier_ids = {tier.tier_id for tier in dag.tiers}
    prefixes = {
        match.group(1)
        for name in slice_ids
        if (match := _SLICE_SHAPE.match(name)) is not None
    }
    known_slices = set(known_slice_ids)
    references = {
        reference.reference_id
        for tier in dag.tiers
        for slice_ in tier.slices
        for reference in slice_.directive.read_only_references
    } | set(known_reference_ids)
    found: list[Finding] = []
    for tier in dag.tiers:
        for slice_ in tier.slices:
            own = {
                reference.reference_id
                for reference in slice_.directive.read_only_references
            }
            location = f"{tier.tier_id}.{slice_.id}.intent"
            seen: set[str] = set()
            for written in _TOKEN.findall(slice_.directive.intent or ""):
                token = written.rstrip(".")
                if not token or token in seen:
                    continue
                seen.add(token)
                if token in references and token not in own:
                    found.append(
                        _note(
                            f"intent_names_undeclared_reference__{slice_.id}__{token}",
                            "intent_names_undeclared_reference",
                            location,
                            token,
                        )
                    )
                    continue
                if token in slice_ids or token in tier_ids or token in own:
                    continue
                shape = _SLICE_SHAPE.match(token)
                if token in known_slices or (
                    shape is not None and shape.group(1) in prefixes
                ):
                    found.append(
                        _note(
                            f"intent_names_absent_slice__{slice_.id}__{token}",
                            "intent_names_absent_slice",
                            location,
                            token,
                        )
                    )
    return tuple(found)


__all__ = [
    "draft_reference_ids",
    "draft_slice_ids",
    "intent_id_notes",
    "lost_slice_notes",
]
