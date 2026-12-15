# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The request and record of the development runner's base evidence mode.

Both parsers are strict: exact key sets, types and bounds, and a record whose
evidence does not name a counted play that failed that id is refused.  All
names are made up.
"""

from __future__ import annotations

import ast
import copy
from pathlib import Path

import pytest

from crucible.common.runners import flaky_replay as fr
from crucible.common.runners.repair_progress import (
    FAILING_TEST_ID_MAX_CHARS,
    FAILING_TEST_IDS_MAX_COUNT,
)

_ID_A = "tests/test_widget.py::test_first"
_ID_B = "tests/test_widget.py::test_second"
_DIGEST = "c" * 64
_OTHER_DIGEST = "d" * 64


def test_constants_match_the_decided_bounds():
    assert fr.FLAKY_REPLAY_CAP == 3
    assert fr.FLAKY_BASE_PLAYS_PER_ID == 20
    assert fr.FLAKY_BASE_PLAYS_PER_CALL == 1
    assert fr.REQUEST_SCHEMA == "crucible.runner-flaky-base-evidence-request.v2"
    assert fr.RECORD_SCHEMA == "crucible.runner-flaky-base-evidence.v2"
    assert fr.FLAKY_OBSERVED_IDS_PER_PLAY == FAILING_TEST_IDS_MAX_COUNT == 20
    assert fr.FLAKY_ID_MAX_CHARS == FAILING_TEST_ID_MAX_CHARS == 300


def test_the_protocol_does_not_import_the_parameter_module():
    tree = ast.parse(Path(fr.__file__).read_text(encoding="utf-8"))
    modules = {
        node.module for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
    } | {
        alias.name
        for node in ast.walk(tree) if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "crucible.common.runners.parameters" not in modules


def test_request_round_trip():
    request = fr.build_request((_ID_A, _ID_B), (1, 1))
    assert request == {
        "schema_version": fr.REQUEST_SCHEMA,
        "ids": [_ID_A, _ID_B],
        "budgets": [1, 1],
    }
    assert fr.parse_request(request) == ((_ID_A, _ID_B), (1, 1))


@pytest.mark.parametrize("budget", [0, 2, 10, 20])
def test_a_budget_other_than_one_play_is_refused(budget):
    """No call plays the base more or less than once for an id: a base-side
    play exists only as the first half of a pair with a candidate play."""

    with pytest.raises(ValueError, match="exactly 1"):
        fr.build_request((_ID_A,), (budget,))
    with pytest.raises(ValueError, match="exactly 1"):
        fr.parse_request({
            "schema_version": fr.REQUEST_SCHEMA,
            "ids": [_ID_A, _ID_B],
            "budgets": [1, budget],
        })


@pytest.mark.parametrize(
    ("ids", "budgets"),
    [
        pytest.param([], [], id="no-ids"),
        pytest.param(["a", "b", "c", "d"], [1, 1, 1, 1], id="four-ids"),
        pytest.param([_ID_A, _ID_A], [1, 1], id="duplicate"),
        pytest.param(["a\nb"], [1], id="control-character"),
        pytest.param(["a\x7fb"], [1], id="delete-character"),
        pytest.param([""], [1], id="empty-id"),
        pytest.param(["x" * 301], [1], id="long-id"),
        pytest.param([7], [1], id="id-not-a-string"),
        pytest.param([_ID_A], [11], id="budget-eleven"),
        pytest.param([_ID_A], [0], id="budget-zero"),
        pytest.param([_ID_A], [2], id="budget-two"),
        pytest.param([_ID_A], [-1], id="budget-negative"),
        pytest.param([_ID_A], [True], id="budget-bool"),
        pytest.param([_ID_A], [1.0], id="budget-float"),
        pytest.param([_ID_A, _ID_B], [1], id="length-mismatch"),
        pytest.param(_ID_A, [1], id="ids-not-a-list"),
    ],
)
def test_invalid_requests_raise(ids, budgets):
    raw = {"schema_version": fr.REQUEST_SCHEMA, "ids": ids, "budgets": budgets}
    with pytest.raises(ValueError):
        fr.parse_request(raw)


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param(None, id="none"),
        pytest.param([], id="list"),
        pytest.param({"ids": [_ID_A], "budgets": [1]}, id="missing-schema"),
        pytest.param(
            {"schema_version": "other.v1", "ids": [_ID_A], "budgets": [1]},
            id="other-schema",
        ),
        pytest.param(
            {"schema_version": fr.REQUEST_SCHEMA, "ids": [_ID_A],
             "budgets": [1], "evidence": "forged"},
            id="extra-key",
        ),
    ],
)
def test_requests_with_wrong_shape_raise(raw):
    with pytest.raises(ValueError):
        fr.parse_request(raw)


def test_build_request_validates_like_the_parser():
    with pytest.raises(ValueError):
        fr.build_request((_ID_A,) * 2, (1, 1))


def _play(index: int, *, failing=(), counted=True, digest=_DIGEST, **extra):
    play = {
        "index": index,
        "process_returncode": 1 if failing else 0,
        "counted": counted,
        "reason": "counted" if counted else "process_status",
        "parser_kind": "pytest",
        "tests_run": 5,
        "tests_failed": len(failing),
        "output_sha256": digest,
        "wall_seconds": 1.5,
        "failing_ids": list(failing),
        "failing_ids_truncated": False,
    }
    play.update(extra)
    return play


def _record() -> dict:
    """A complete one-play call: ``_ID_A`` found, ``_ID_B`` not found."""

    return {
        "schema_version": fr.RECORD_SCHEMA,
        "status": "complete",
        "clean_after": True,
        "base_identity": {
            "image_digest": "registry.test/image@sha256:" + "a" * 64,
            "base_commit": "b" * 40,
            "command_sha256": "e" * 64,
            "language": "python",
            "parser": "",
        },
        "max_plays_per_id": 1,
        "plays": [
            _play(1, failing=(_ID_A,)),
        ],
        "ids": [
            {
                "id": _ID_A,
                "budget": 1,
                "plays": 1,
                "status": "found",
                "evidence": {
                    "play": 1,
                    "fingerprint": "sha256:" + "f" * 64,
                    "output_sha256": _DIGEST,
                    "parser_kind": "pytest",
                    "tests_run": 5,
                    "wall_seconds": 1.5,
                },
            },
            {
                "id": _ID_B,
                "budget": 1,
                "plays": 1,
                "status": "not_found",
                "evidence": None,
            },
        ],
    }


def test_record_round_trip():
    record = fr.parse_record(_record())
    assert record.status == "complete"
    assert record.clean_after is True
    assert record.ids[0].evidence is not None
    assert record.ids[0].evidence.play == 1
    assert [entry.budget for entry in record.ids] == [1, 1]
    assert record.max_plays_per_id == 1
    assert fr.record_payload(record) == _record()
    assert fr.base_identity_key(record.base_identity) == (
        "registry.test/image@sha256:" + "a" * 64,
        "b" * 40,
        "e" * 64,
        "python",
        "",
    )


def test_refused_record_round_trip():
    raw = {
        "schema_version": fr.RECORD_SCHEMA,
        "status": "refused",
        "clean_after": False,
        "base_identity": None,
        "max_plays_per_id": 1,
        "plays": [],
        "ids": [],
    }
    assert fr.record_payload(fr.parse_record(raw)) == raw


def _mutate(path: tuple, value):
    raw = _record()
    target = raw
    for key in path[:-1]:
        target = target[key]
    if value is _DELETE:
        del target[path[-1]]
    else:
        target[path[-1]] = value
    return raw


_DELETE = object()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        pytest.param(("extra",), 1, id="extra-key"),
        pytest.param(("plays",), _DELETE, id="missing-key"),
        pytest.param(("schema_version",), "other.v1", id="schema"),
        pytest.param(("status",), "passed", id="unknown-status"),
        pytest.param(("clean_after",), 1, id="clean-after-not-bool"),
        pytest.param(("clean_after",), False, id="complete-not-clean"),
        pytest.param(("max_plays_per_id",), 2, id="other-cap"),
        pytest.param(("max_plays_per_id",), 20, id="per-id-cap-as-call-cap"),
        pytest.param(("base_identity",), None, id="identity-missing"),
        pytest.param(("base_identity", "command_sha256"), "x", id="bad-digest"),
        pytest.param(("plays", 0, "index"), 2, id="play-index-order"),
        pytest.param(("plays", 0, "counted"), False, id="counted-not-reason"),
        pytest.param(("plays", 0, "reason"), "flaky", id="unknown-reason"),
        pytest.param(("plays", 0, "output_sha256"), "z", id="play-digest"),
        pytest.param(("plays", 0, "wall_seconds"), -1.0, id="negative-wall"),
        pytest.param(("plays", 0, "failing_ids"), ["x"] * 21, id="21-ids"),
        pytest.param(("plays", 0, "failing_ids"), ["x" * 301], id="long-id"),
        pytest.param(("plays", 0, "tests_run"), None, id="counted-no-tests"),
        pytest.param(("plays", 0, "failing_ids"), [_ID_B],
                     id="evidence-names-a-play-without-the-id"),
        pytest.param(("ids", 0, "evidence", "play"), 2,
                     id="evidence-names-no-play"),
        pytest.param(("ids", 0, "evidence", "output_sha256"), _OTHER_DIGEST,
                     id="evidence-digest-differs"),
        pytest.param(("ids", 0, "evidence", "tests_run"), 4,
                     id="evidence-count-differs"),
        pytest.param(("ids", 0, "evidence"), None, id="found-without-evidence"),
        pytest.param(("ids", 0, "status"), "not_found", id="not-found-with-evidence"),
        pytest.param(("ids", 0, "status"), "deadline", id="id-status-not-call's"),
        pytest.param(("ids", 0, "budget"), 0, id="found-at-budget-zero"),
        pytest.param(("ids", 0, "budget"), 2, id="found-at-budget-two"),
        pytest.param(("ids", 0, "plays"), 2, id="played-past-its-find"),
        pytest.param(("ids", 1, "budget"), 4, id="budget-four"),
        pytest.param(("ids", 1, "budget"), 0, id="budget-zero-not-found"),
        pytest.param(("ids", 1, "status"), "not_requested",
                     id="not-requested-at-budget-one"),
        pytest.param(("ids", 1, "plays"), 0, id="not-found-without-its-play"),
        pytest.param(("ids", 1, "id"), _ID_A, id="repeated-id"),
        pytest.param(("ids", 1, "id"), "a\tb", id="control-character-id"),
        pytest.param(("ids",), [], id="no-ids"),
    ],
)
def test_record_deviations_raise(path, value):
    with pytest.raises(ValueError):
        fr.parse_record(_mutate(path, value))


def test_evidence_on_an_uncounted_play_raises():
    raw = _record()
    raw["plays"][0]["counted"] = False
    raw["plays"][0]["reason"] = "process_status"
    with pytest.raises(ValueError):
        fr.parse_record(raw)


def test_found_on_a_base_not_shown_clean_after_raises():
    raw = _record()
    raw["status"] = "base_unavailable"
    raw["clean_after"] = False
    with pytest.raises(ValueError):
        fr.parse_record(raw)
    raw["ids"][0]["status"] = "base_unavailable"
    raw["ids"][0]["evidence"] = None
    raw["ids"][1]["status"] = "base_unavailable"
    record = fr.parse_record(raw)
    assert record.ids[0].evidence is None


def test_a_truncated_play_may_carry_an_id_it_does_not_list():
    raw = _record()
    raw["plays"][0]["failing_ids"] = ["tests/test_other.py::test_x"]
    with pytest.raises(ValueError):
        fr.parse_record(copy.deepcopy(raw))
    raw["plays"][0]["failing_ids_truncated"] = True
    assert fr.parse_record(raw).ids[0].status == "found"


def test_not_found_requires_the_calls_one_play():
    raw = _record()
    raw["ids"][0] = {
        "id": _ID_A, "budget": 1, "plays": 1, "status": "not_found",
        "evidence": None,
    }
    raw["plays"][0] = _play(1)
    assert fr.parse_record(copy.deepcopy(raw)).ids[0].status == "not_found"
    raw["ids"][0]["plays"] = 0
    with pytest.raises(ValueError):
        fr.parse_record(raw)


def test_a_stopped_call_may_charge_the_one_play_it_did_not_record():
    raw = _record()
    raw["status"] = "deadline"
    raw["clean_after"] = False
    raw["plays"] = []
    raw["ids"] = [{
        "id": _ID_A, "budget": 1, "plays": 1, "status": "deadline",
        "evidence": None,
    }]
    assert fr.parse_record(copy.deepcopy(raw)).ids[0].plays == 1
    raw["ids"][0]["plays"] = 2
    with pytest.raises(ValueError):
        fr.parse_record(copy.deepcopy(raw))
    raw["status"] = "time_exhausted"
    raw["clean_after"] = True
    raw["ids"][0]["status"] = "time_exhausted"
    raw["ids"][0]["plays"] = 1
    with pytest.raises(ValueError):
        fr.parse_record(raw)


def test_a_record_of_two_plays_raises():
    """A record holds at most one play: no base-only series of plays."""

    raw = _record()
    raw["plays"] = [_play(1), _play(2, failing=(_ID_A,))]
    raw["ids"][0]["evidence"]["play"] = 2
    raw["ids"][0]["plays"] = 2
    with pytest.raises(ValueError):
        fr.parse_record(copy.deepcopy(raw))
    raw["max_plays_per_id"] = 2
    with pytest.raises(ValueError):
        fr.parse_record(raw)


def test_a_record_built_with_the_dataclass_default_is_a_one_play_record():
    """Every real record takes the dataclass default of its cap."""

    record = fr.parse_record(_record())
    rebuilt = fr.BaseEvidenceRecord(
        status=record.status,
        clean_after=record.clean_after,
        base_identity=record.base_identity,
        plays=record.plays,
        ids=record.ids,
    )
    assert rebuilt.max_plays_per_id == fr.FLAKY_BASE_PLAYS_PER_CALL == 1
    assert fr.parse_record(fr.record_payload(rebuilt)) == rebuilt


@pytest.mark.parametrize("status", ["deadline", "refused"])
def test_deadline_and_refused_records_are_never_clean_after(status):
    raw = _record()
    raw["status"] = status
    with pytest.raises(ValueError):
        fr.parse_record(raw)
