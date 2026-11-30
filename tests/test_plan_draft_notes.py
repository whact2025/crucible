# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Recorded-only notes on a planner draft never gate it."""

from __future__ import annotations

import json

from crucible.rubrics import load
from crucible.workflows import _plan_draft_notes as notes
from crucible.workflows._plan_validation import (
    PLANNER_DRAFT_NOTES_FIELD,
    planner_draft_notes_context,
    planner_draft_notes_rubric,
    with_planner_draft_notes,
)
from crucible.workflows.plan import _decode_review_candidate


_SHA = "sha256:" + "1" * 64


def _slice(slice_id, intent, references=()):
    return {
        "id": slice_id,
        "directive": {
            "slice_id": slice_id,
            "intent": intent,
            "requirement_refs": [],
            "files_in_scope": [f"pkg/{slice_id}.py"],
            "creates_paths": [],
            "verify_mode": "tests",
            "blast_radius": {"max_files": 1, "languages": ["python"]},
            "read_only_references": [
                {
                    "reference_id": reference,
                    "path": "pkg/shared.py",
                    "sha256": _SHA,
                    "start_line": 1,
                    "end_line": 2,
                }
                for reference in references
            ],
        },
    }


def _plan(*tiers):
    return {
        "tiers": [
            {
                "tier_id": f"t{index}",
                "depends_on": [f"t{index - 1}"] if index else [],
                "slices": list(slices),
            }
            for index, slices in enumerate(tiers)
        ]
    }


def _dag(payload):
    return _decode_review_candidate(json.dumps(payload).encode())


def test_slice_ids_are_read_from_plain_fenced_and_prose_wrapped_drafts():
    payload = _plan(
        [_slice("s1_parse", "Parse the flags.")],
        [_slice("s2_store", "Store the result.")],
    )
    plain = json.dumps(payload)

    assert notes.draft_slice_ids(plain) == ("s1_parse", "s2_store")
    assert notes.draft_slice_ids(f"```json\n{plain}\n```") == ("s1_parse", "s2_store")
    assert notes.draft_slice_ids(f"The plan:\n{plain}\nDone.") == (
        "s1_parse",
        "s2_store",
    )
    # A slice written with ``slice_id`` in place of ``id`` still counts.
    renamed = json.loads(plain)
    renamed["tiers"][1]["slices"][0]["slice_id"] = renamed["tiers"][1]["slices"][
        0
    ].pop("id")
    assert notes.draft_slice_ids(json.dumps(renamed)) == ("s1_parse", "s2_store")


def test_unreadable_drafts_have_no_slice_ids():
    for text in (None, "", "no plan here", '{"tiers": "none"}', '{"tiers": [', "[1]"):
        assert notes.draft_slice_ids(text) is None


def test_a_draft_nested_too_deep_to_read_has_no_ids():
    deep = "[" * 30000 + "]" * 30000
    wrapped = '{"tiers": ' + deep + "}"

    for text in (deep, wrapped):
        assert notes.draft_slice_ids(text) is None
        assert notes.draft_reference_ids(text) is None


def test_reference_ids_are_read_in_order_once_each():
    payload = _plan(
        [_slice("s1_parse", "Parse.", references=("ref-a", "ref-b"))],
        [_slice("s2_store", "Store.", references=("ref-a",)), _slice("s3", "Go.")],
    )

    assert notes.draft_reference_ids(json.dumps(payload)) == ("ref-a", "ref-b")
    assert notes.draft_reference_ids("no plan here") is None


def test_a_slice_lost_by_the_forced_reply_is_one_medium_note_per_id():
    lost = notes.lost_slice_notes(("s1_parse", "s2_store", "s3_report"), ("s1_parse",))

    assert [(note.id, note.severity, note.category) for note in lost] == [
        ("planner_draft_lost_slice__s2_store", "Medium", "planner_draft_lost_slice"),
        ("planner_draft_lost_slice__s3_report", "Medium", "planner_draft_lost_slice"),
    ]
    assert all(note.source == "deterministic" for note in lost)
    assert [note.evidence[0].excerpt for note in lost] == ["s2_store", "s3_report"]
    assert notes.lost_slice_notes(None, ("s1_parse",)) == ()
    assert notes.lost_slice_notes(("s1_parse",), None) == ()
    assert notes.lost_slice_notes(("s1_parse",), ("s1_parse", "s9_extra")) == ()


def test_intent_naming_an_absent_slice_or_another_slices_reference_is_noted():
    dag = _dag(
        _plan(
            [
                _slice(
                    "s1_parse",
                    "Parse the flags; s3_cache owns the cache and helper-ref "
                    "shows the helper. See own-ref.",
                    references=("own-ref",),
                ),
                _slice("s2_store", "Store what s1_parse produced, in tier t0."),
            ],
            [_slice("s4_report", "Report it.", references=("helper-ref",))],
        )
    )

    found = notes.intent_id_notes(dag)

    assert [(note.id, note.category, note.evidence[0].location) for note in found] == [
        (
            "intent_names_absent_slice__s1_parse__s3_cache",
            "intent_names_absent_slice",
            "t0.s1_parse.intent",
        ),
        (
            "intent_names_undeclared_reference__s1_parse__helper-ref",
            "intent_names_undeclared_reference",
            "t0.s1_parse.intent",
        ),
    ]
    assert {note.severity for note in found} == {"Medium"}


def test_known_ids_of_an_earlier_draft_are_checked_as_well():
    dag = _dag(
        _plan([_slice("first", "Build on core-work and dropped-ref, then finish.")])
    )

    assert notes.intent_id_notes(dag) == ()
    found = notes.intent_id_notes(
        dag, known_slice_ids=("first", "core-work"), known_reference_ids=("dropped-ref",)
    )
    assert [note.id for note in found] == [
        "intent_names_absent_slice__first__core-work",
        "intent_names_undeclared_reference__first__dropped-ref",
    ]


def test_notes_reach_review_through_one_declared_field_and_only_when_present():
    dag = _dag(_plan([_slice("s1_parse", "Parse.")]))
    base = lambda _dag: {"read_only_sources": "captured"}  # noqa: E731
    lost = notes.lost_slice_notes(("s1_parse", "s2_store"), ("s1_parse",))

    assert planner_draft_notes_context(()) == {}
    assert with_planner_draft_notes(base, lambda _dag: ())(dag) == {
        "read_only_sources": "captured"
    }
    context = with_planner_draft_notes(base, lambda _dag: lost)(dag)
    assert set(context) == {"read_only_sources", PLANNER_DRAFT_NOTES_FIELD}
    field = json.loads(context[PLANNER_DRAFT_NOTES_FIELD])
    assert field["blocking"] is False
    assert field["notes"] == [
        {
            "id": "planner_draft_lost_slice__s2_store",
            "severity": "Medium",
            "category": "planner_draft_lost_slice",
            "location": "tier_dag",
            "ids": ["s2_store"],
        }
    ]


def test_reviewers_are_told_an_absent_slice_note_may_be_a_shape_match_only():
    # A plan with slice "s1" whose intent says "s3" (an ordinary word here).
    dag = _dag(_plan([_slice("s1", "Write the blobs to s3.")]))
    found = notes.intent_id_notes(dag)
    assert [note.id for note in found] == ["intent_names_absent_slice__s1__s3"]

    about = json.loads(planner_draft_notes_context(found)[PLANNER_DRAFT_NOTES_FIELD])[
        "about"
    ]
    assert "an intent names a slice id the plan does not hold" not in about
    assert "shaped like this plan's slice ids" in about
    assert "may be an ordinary word" in about


def test_a_review_without_notes_keeps_its_rubric():
    rubric = load("plan_critic")
    field = planner_draft_notes_context(
        notes.lost_slice_notes(("s1_parse", "s2_store"), ("s1_parse",))
    )

    assert planner_draft_notes_rubric(rubric, None) is rubric
    assert planner_draft_notes_rubric(rubric, {"read_only_sources": "x"}) is rubric
    shown = planner_draft_notes_rubric(rubric, field)
    assert shown.system_prompt == rubric.system_prompt
    assert shown.user_template.startswith(rubric.user_template)
    assert "{" + PLANNER_DRAFT_NOTES_FIELD + "}" in shown.user_template
