# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for the task selection rule in ``crucible.products.programbench.dataset``.

Every task, repository, commit and hash below is invented.
"""

from __future__ import annotations

import hashlib

import pytest

from crucible.products.programbench.dataset import (
    EXCLUSION_REASONS,
    SCORED_TASKS,
    SELECTION_SCHEMA,
    ProgramBenchCorpus,
    ProgramBenchExclusion,
    ProgramBenchTask,
    ProgramBenchTaskError,
    select_tasks,
    selection_order,
    task_identifiers_in_text,
)

_HASH = "c" * 64


def _task(
    index: int,
    *,
    difficulty: str | None = "easy",
    hashes: tuple[str, ...] = (_HASH,),
    language: str = "rs",
) -> ProgramBenchTask:
    commit = f"{index:07x}" + "b" * 33
    return ProgramBenchTask(
        task_id=f"org{index}__tool{index}.{commit[:7]}",
        repository=f"Org{index}/Tool{index}",
        commit=commit,
        language=language,
        difficulty=difficulty,
        reference_hashes=hashes,
        task_yaml_sha256=hashlib.sha256(f"task {index}".encode()).hexdigest(),
    )


def _corpus(tasks: list[ProgramBenchTask]) -> ProgramBenchCorpus:
    ordered = tuple(sorted(tasks, key=lambda task: task.task_id.encode()))
    digest = hashlib.sha256()
    for task in ordered:
        digest.update(task.task_id.encode() + b"\0" + task.task_yaml_sha256.encode())
    return ProgramBenchCorpus(
        tasks=ordered,
        skipped_fixtures=(),
        identity_sha256=digest.hexdigest(),
    )


def _by_hash(tasks: list[ProgramBenchTask]) -> list[ProgramBenchTask]:
    return sorted(
        tasks,
        key=lambda task: hashlib.sha256(task.task_id.encode()).digest(),
    )


# ---------- order ----------


def test_order_is_the_hash_of_the_task_id_over_labelled_tasks_with_a_reference_hash():
    easy = [_task(index) for index in range(8)]
    others = [
        _task(20, difficulty="medium"),
        _task(21, difficulty=None),
        _task(22, hashes=()),
    ]
    order = selection_order(easy + others, "easy")
    assert list(order) == _by_hash(easy)
    assert selection_order(easy + others, "medium") == (others[0],)


def test_order_ignores_the_order_of_its_input():
    tasks = [_task(index) for index in range(12)]
    assert selection_order(tasks, "easy") == selection_order(reversed(tasks), "easy")


def test_order_refuses_an_unknown_difficulty():
    with pytest.raises(ProgramBenchTaskError, match="selection difficulty"):
        selection_order([_task(0)], "trivial")


# ---------- selection ----------


def test_first_candidate_is_development_and_the_next_five_are_scored():
    tasks = [_task(index) for index in range(10)]
    selection = select_tasks(_corpus(tasks), exclusions={})
    expected = _by_hash(tasks)
    assert selection.development == expected[0]
    assert list(selection.scored) == expected[1 : 1 + SCORED_TASKS]
    assert SCORED_TASKS == 5
    assert selection.excluded == ()
    assert selection.tiers == ("easy",)


def test_language_plays_no_part():
    plain = [_task(index) for index in range(10)]
    mixed = [
        _task(index, language=("c", "go", "rs")[index % 3]) for index in range(10)
    ]
    first = select_tasks(_corpus(plain), exclusions={})
    second = select_tasks(_corpus(mixed), exclusions={})
    assert [task.task_id for task in (first.development, *first.scored)] == [
        task.task_id for task in (second.development, *second.scored)
    ]


def test_an_excluded_candidate_is_recorded_and_the_walk_moves_on():
    tasks = [_task(index) for index in range(10)]
    expected = _by_hash(tasks)
    exclusions = {
        expected[0].task_id: "terminal_ui",
        expected[3].task_id: "network_use",
    }
    selection = select_tasks(_corpus(tasks), exclusions=exclusions)
    assert selection.development == expected[1]
    assert list(selection.scored) == [
        expected[2],
        expected[4],
        expected[5],
        expected[6],
        expected[7],
    ]
    assert selection.excluded == (
        ProgramBenchExclusion(expected[0].task_id, "terminal_ui"),
        ProgramBenchExclusion(expected[3].task_id, "network_use"),
    )


def test_every_documented_reason_is_accepted():
    tasks = [_task(index) for index in range(12)]
    expected = _by_hash(tasks)
    exclusions = {
        expected[position].task_id: reason
        for position, reason in enumerate(sorted(EXCLUSION_REASONS))
    }
    selection = select_tasks(_corpus(tasks), exclusions=exclusions)
    assert len(selection.excluded) == len(EXCLUSION_REASONS) == 4
    assert selection.development == expected[4]


@pytest.mark.parametrize(
    ("exclusions", "message"),
    [
        ({"org0__tool0.0000000": "too_hard"}, "outside the supported set"),
        ({"org0__tool0.0000000": ""}, "outside the supported set"),
        ({"nobody__nothing.0000000": "terminal_ui"}, "not a selection candidate"),
        ({7: "terminal_ui"}, "must map task ids to reasons"),
        ({"org0__tool0.0000000": None}, "must map task ids to reasons"),
    ],
)
def test_exclusions_are_validated(exclusions: dict, message: str):
    tasks = [_task(index) for index in range(10)]
    with pytest.raises(ProgramBenchTaskError, match=message):
        select_tasks(_corpus(tasks), exclusions=exclusions)


def test_an_exclusion_for_a_task_that_is_not_labelled_easy_is_refused():
    tasks = [_task(index) for index in range(10)] + [_task(30, difficulty="medium")]
    with pytest.raises(ProgramBenchTaskError, match="not a selection candidate"):
        select_tasks(
            _corpus(tasks),
            exclusions={"org30__tool30.000001e": "terminal_ui"},
        )


def test_an_exclusion_the_walk_never_reaches_is_refused():
    tasks = [_task(index) for index in range(10)]
    last = _by_hash(tasks)[-1]
    with pytest.raises(ProgramBenchTaskError, match="never reaches"):
        select_tasks(_corpus(tasks), exclusions={last.task_id: "terminal_ui"})


def test_too_few_candidates_is_an_error_not_a_shorter_selection():
    tasks = [_task(index) for index in range(5)]
    with pytest.raises(ProgramBenchTaskError, match="needs 6 tasks and found 5"):
        select_tasks(_corpus(tasks), exclusions={})


def test_exclusions_can_exhaust_the_candidates():
    tasks = [_task(index) for index in range(6)]
    first = _by_hash(tasks)[0]
    with pytest.raises(ProgramBenchTaskError, match="needs 6 tasks and found 5"):
        select_tasks(_corpus(tasks), exclusions={first.task_id: "daemon_or_server"})


def test_the_walk_continues_through_medium_only_when_asked():
    easy = [_task(index) for index in range(4)]
    medium = [_task(index, difficulty="medium") for index in range(10, 16)]
    corpus = _corpus(easy + medium)
    with pytest.raises(ProgramBenchTaskError, match="found 4 among the easy"):
        select_tasks(corpus, exclusions={})
    selection = select_tasks(corpus, exclusions={}, extend_to_medium=True)
    assert selection.tiers == ("easy", "medium")
    picked = [selection.development, *selection.scored]
    assert picked == _by_hash(easy) + _by_hash(medium)[:2]


def test_asking_for_medium_changes_nothing_when_easy_suffices():
    tasks = [_task(index) for index in range(9)] + [
        _task(index, difficulty="medium") for index in range(10, 14)
    ]
    corpus = _corpus(tasks)
    plain = select_tasks(corpus, exclusions={})
    extended = select_tasks(corpus, exclusions={}, extend_to_medium=True)
    assert extended == plain
    assert extended.tiers == ("easy",)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"exclusions": None},
        {"exclusions": []},
        {"exclusions": {}, "extend_to_medium": 1},
    ],
)
def test_argument_types_are_exact(kwargs: dict):
    tasks = [_task(index) for index in range(10)]
    with pytest.raises(ProgramBenchTaskError):
        select_tasks(_corpus(tasks), **kwargs)


def test_selection_needs_a_corpus():
    with pytest.raises(ProgramBenchTaskError, match="loaded corpus"):
        select_tasks([_task(0)], exclusions={})  # type: ignore[arg-type]


# ---------- identity and record ----------


def test_identity_binds_the_task_files_the_exclusions_and_the_outcome():
    tasks = [_task(index) for index in range(10)]
    expected = _by_hash(tasks)
    corpus = _corpus(tasks)
    plain = select_tasks(corpus, exclusions={})
    again = select_tasks(corpus, exclusions={})
    excluded = select_tasks(corpus, exclusions={expected[0].task_id: "terminal_ui"})
    other_reason = select_tasks(
        corpus,
        exclusions={expected[0].task_id: "network_use"},
    )
    other_corpus = select_tasks(_corpus(tasks + [_task(40)]), exclusions={})
    identities = {
        plain.identity_sha256,
        excluded.identity_sha256,
        other_reason.identity_sha256,
        other_corpus.identity_sha256,
    }
    assert plain.identity_sha256 == again.identity_sha256
    assert len(identities) == 4
    assert all(len(value) == 64 for value in identities)


def test_payload_is_a_closed_operator_record():
    tasks = [_task(index) for index in range(10)]
    expected = _by_hash(tasks)
    selection = select_tasks(
        _corpus(tasks),
        exclusions={expected[1].task_id: "interpreter_or_plugin_loader"},
    )
    payload = selection.to_payload()
    assert set(payload) == {
        "schema",
        "corpus_identity_sha256",
        "tiers",
        "development",
        "scored",
        "excluded",
        "identity_sha256",
    }
    assert payload["schema"] == SELECTION_SCHEMA
    assert payload["development"] == expected[0].task_id
    assert payload["scored"] == [task.task_id for task in expected[2:7]]
    assert payload["excluded"] == [
        {"task_id": expected[1].task_id, "reason": "interpreter_or_plugin_loader"}
    ]
    assert payload["tiers"] == ["easy"]


# ---------- task identifiers in model-facing text ----------


def test_clean_text_names_no_task_field():
    task = _task(3)
    text = "Reimplement the program in the workspace. Write ./compile.sh."
    assert task_identifiers_in_text(text, task) == ()


@pytest.mark.parametrize(
    ("fragment", "field"),
    [
        ("org3__tool3.0000003", "task_id"),
        ("programbench/org3_1776_tool3.0000003", "image"),
        ("Org3/Tool3", "repository"),
        ("ORG3/TOOL3", "repository"),
        ("org3__tool3", "repository"),
        ("0000003" + "b" * 33, "commit"),
        ("at 0000003 upstream", "commit"),
    ],
)
def test_task_fields_in_text_are_named(fragment: str, field: str):
    task = _task(3)
    found = task_identifiers_in_text(f"Look at {fragment} for hints.", task)
    assert field in found


def test_each_field_is_named_once():
    task = _task(3)
    text = f"{task.task_id} {task.task_id} {task.repository} {task.commit}"
    assert task_identifiers_in_text(text, task) == ("task_id", "repository", "commit")


def test_text_must_be_a_string():
    with pytest.raises(ProgramBenchTaskError, match="must be a string"):
        task_identifiers_in_text(b"bytes", _task(3))  # type: ignore[arg-type]
