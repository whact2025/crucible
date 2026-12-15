# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The base-leftover rule on the accepted-predecessor path.

A declared file that exists at the clean base and was judged under the
base-leftover rule enters the tier's reference with a mark.  A later tier
that plays the same file on the accepted-predecessor path, with the same
focused command, and gets the supervisor's leftover verdict again judges
that play under the rule's own conditions, with two fresh clean-base plays
in its own gate, and then also compares the re-parsed play with the judged
predecessor.  Every refusal leaves today's status and return code.  The
extension has its own switch, off by default and active only together with
the rule's; these tests switch it on explicitly.  Hermetic: every contained
command is answered by a scripted container and every census by a scripted
supervisor.  All names are made up.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from types import SimpleNamespace
from typing import NamedTuple

import pytest

from crucible.common.runners import declared_verification as decl
from crucible.common.runners.observations import (
    PYTEST_OBSERVER_FAILED,
    PYTEST_OBSERVER_PASSED,
)
from crucible.products.deepswe.runners import deepswe_dev_verify as runner
from crucible.workflows import _build_verify as build_verify
from crucible.workflows import breach
from tests.test_deepswe_dev_verify_base_leftovers import (
    Spec,
    Supervisor,
    _census,
    _clocked,
    _leftover_keys,
    _run_supervised,
    _run_with_timeout,
)
from tests.test_deepswe_dev_verify_clean_base import (  # noqa: F401
    _PY_FILE,
    _PYTEST_PASS,
    Answer,
    Box,
    _ava_todo,
    _is_play,
    _lane_box,
    _parameters,
    _plays,
    _py,
    _python_box,
    _retriable,
    _surface,
    _unavailable,
    clean_base,
)

_SWITCH = "_BASE_LEFTOVER_ACCEPTED_PATH_ENABLED"
_MARK_KEY = "judged_under"
_MARK = "clean_base_leftover_floor_match"
_ACCEPTED_KEY = "accepted_declared_verification_reference"
_ACCEPTED_PLAYS = "dev_verify_declared_test_base_leftover_accepted_plays"
_TODAY_REASON = "candidate or baseline outcome was structurally invalid"
_OTHER = "tests/test_other.py"
_RUN_DOCKER_EXEC = runner._run_docker_exec


def _failing_output(path: str, *, passed: int = 2) -> str:
    """A complete pytest failure summary for one made-up test of ``path``."""

    tail = f", {passed} passed" if passed else ""
    return (
        "================ short test summary info ================\n"
        f"FAILED {path}::test_made_up - AssertionError: made up\n"
        f"================ 1 failed{tail} in 0.10s ================\n"
    )


@pytest.fixture
def accepted_on(monkeypatch):
    """Both switches on: the rule and its accepted-path extension."""

    monkeypatch.setattr(runner, "_BASE_LEFTOVER_RULE_ENABLED", True)
    monkeypatch.setattr(runner, _SWITCH, True, raising=False)


def _switch(monkeypatch, *, rule: bool, accepted: bool) -> None:
    monkeypatch.setattr(runner, "_BASE_LEFTOVER_RULE_ENABLED", rule)
    monkeypatch.setattr(runner, _SWITCH, accepted, raising=False)


def _judged_reference(
    monkeypatch, *, candidate: Answer | None = None,
) -> dict:
    """Tier 1: the file is judged under the rule; its reference."""

    box = _python_box([candidate or _py(3, rc=125)], [_py(2, rc=125)])
    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )
    assert rc == 0, payload["raw_output"]
    return payload["declared_verification_reference"]


def _stripped(reference: dict) -> dict:
    """The same reference with every mark removed (today's bytes)."""

    result = copy.deepcopy(reference)
    for entry in result["outcomes"]:
        entry["outcome"].pop(_MARK_KEY, None)
    return result


def _later(reference: dict, *paths: str) -> dict:
    parameters = _parameters("python", *(paths or (_PY_FILE,)))
    parameters[_ACCEPTED_KEY] = copy.deepcopy(reference)
    return parameters


def _status_line(raw: str, path: str = _PY_FILE) -> str:
    lines = [
        line for line in raw.splitlines()
        if line.startswith(f"path={path} status=")
    ]
    assert len(lines) == 1, raw
    return lines[0]


def _records(raw: str, path: str = _PY_FILE) -> list[str]:
    return [
        line for line in raw.splitlines()
        if line.startswith(f"path={path} base_leftovers=")
    ]


def _entry(payload: dict, path: str = _PY_FILE) -> dict | None:
    found = [
        item for item in payload["declared_verification_reference"]["outcomes"]
        if item["path"] == path
    ]
    return found[0]["outcome"] if found else None


def _census_plays(supervisor: Supervisor, box: Box, path: str) -> list[str]:
    return [
        container for container, command in supervisor.blocks
        if _is_play(box, command, path)
    ]


# --- judged on the accepted path ---------------------------------------------


def test_a_judged_file_is_judged_again_on_the_accepted_path(
    monkeypatch, clean_base, accepted_on,
):
    reference = _judged_reference(monkeypatch)
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, supervisor = _run_supervised(
        monkeypatch, box, _later(reference),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 0, payload["raw_output"]
    raw = payload["raw_output"]
    values = payload["values"]
    assert values["dev_verify_declared_test_files_passed"] == 1.0
    assert values["dev_verify_declared_test_accepted_files_compared"] == 1.0
    assert _leftover_keys(values) == {
        "dev_verify_declared_test_base_leftover_plays": 1.0,
        "dev_verify_declared_test_base_leftover_judged": 1.0,
        "dev_verify_declared_test_base_leftover_base_plays": 2.0,
        _ACCEPTED_PLAYS: 1.0,
    }
    assert not _unavailable(values)
    line = _status_line(raw)
    assert "status=accepted_base_leftover_match" in line
    assert "baseline=accepted_base_leftovers" in line
    assert "comparison=accepted_base_leftover_match" in line
    (record,) = _records(raw)
    assert "base_leftovers=judged refusal=none census=recorded" in record
    assert record.endswith(" path_kind=accepted")
    assert _plays(box, "baseline", _PY_FILE) == 2
    assert _census_plays(supervisor, box, _PY_FILE) == [
        "candidate", "baseline", "baseline",
    ]
    entry = _entry(payload)
    assert entry is not None
    assert entry[_MARK_KEY] == _MARK
    assert entry["returncode"] == 0 and entry["tests_run"] == 3


def test_a_valid_later_play_of_a_judged_file_differs_only_in_the_census_argument(
    monkeypatch, clean_base, accepted_on,
):
    reference = _judged_reference(monkeypatch)

    def play(marked: bool, accepted: bool):
        _switch(monkeypatch, rule=True, accepted=accepted)
        box = _python_box([_py(3)], [_py(2, rc=125)])
        result = _run_supervised(
            monkeypatch, box,
            _later(reference if marked else _stripped(reference)),
            {"candidate": [_census(4)], "baseline": [_census(4)]},
        )
        return result, box

    (rc, payload, supervisor), box = play(marked=True, accepted=True)
    (off_rc, off_payload, off_supervisor), off_box = play(
        marked=False, accepted=False,
    )

    assert rc == off_rc == 0
    assert json.dumps(payload, sort_keys=True) == json.dumps(
        off_payload, sort_keys=True,
    )
    line = _status_line(payload["raw_output"])
    assert "status=baseline_match" in line
    assert "baseline=accepted_predecessor" in line
    assert not _records(payload["raw_output"])
    assert _MARK_KEY not in (_entry(payload) or {})
    assert _plays(box, "baseline", _PY_FILE) == 0
    # The supervisor argument (the census) is the only difference.
    assert box.calls == off_box.calls
    assert _census_plays(supervisor, box, _PY_FILE) == ["candidate"]
    assert off_supervisor.blocks == []


def test_an_unmarked_leaking_file_still_fails_on_the_accepted_path(
    monkeypatch, clean_base, accepted_on,
):
    reference = _stripped(_judged_reference(monkeypatch))
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, supervisor = _run_supervised(
        monkeypatch, box, _later(reference),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    line = _status_line(payload["raw_output"])
    assert "status=structurally_invalid" in line
    assert "baseline=accepted_predecessor" in line
    assert not _records(payload["raw_output"])
    assert not _leftover_keys(payload["values"])
    assert _plays(box, "baseline", _PY_FILE) == 0
    assert supervisor.blocks == []


# --- the switch; with the extension off: today's bytes ----------------------


def test_the_extension_is_switched_on(monkeypatch, clean_base):
    assert getattr(runner, _SWITCH, None) is True
    # Nothing is switched here: the defaults judge the first tier's play
    # (the rule is on) and write the mark (the extension is on).
    reference = _judged_reference(monkeypatch)
    assert _MARK_KEY in json.dumps(reference)


def test_with_the_extension_off_a_judgment_writes_no_mark(
    monkeypatch, clean_base,
):
    _switch(monkeypatch, rule=True, accepted=True)
    marked = _judged_reference(monkeypatch)
    for entry in clean_base.iterdir():
        entry.unlink()
    _switch(monkeypatch, rule=True, accepted=False)
    unmarked = _judged_reference(monkeypatch)

    assert _MARK_KEY not in json.dumps(unmarked)
    assert marked != unmarked
    assert _stripped(marked) == unmarked


def test_with_the_rule_off_the_extension_does_nothing(monkeypatch, clean_base):
    _switch(monkeypatch, rule=True, accepted=True)
    reference = _judged_reference(monkeypatch)
    _switch(monkeypatch, rule=False, accepted=True)
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, supervisor = _run_supervised(
        monkeypatch, box, _later(_stripped(reference)),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    assert not _records(payload["raw_output"])
    assert supervisor.blocks == []
    assert _plays(box, "baseline", _PY_FILE) == 0


def test_with_the_extension_off_a_marked_reference_is_refused_as_before(
    monkeypatch, clean_base,
):
    # A mark is written only with the extension on.  Read with it off, the
    # entry meets the strict outcome decoder unchanged, which refuses any key
    # it does not know: the same bytes as an entry with another unknown key.
    _switch(monkeypatch, rule=True, accepted=True)
    reference = _judged_reference(monkeypatch)
    _switch(monkeypatch, rule=True, accepted=False)
    other = copy.deepcopy(_stripped(reference))
    other["outcomes"][0]["outcome"]["made_up_key"] = _MARK

    results = []
    for candidate_reference in (reference, other):
        box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])
        results.append(_run_supervised(
            monkeypatch, box, _later(candidate_reference),
            {"candidate": [_census(4)], "baseline": [_census(4)]},
        ))

    (rc, payload, supervisor), (other_rc, other_payload, _s) = results
    assert rc == other_rc == 2
    assert json.dumps(payload, sort_keys=True) == json.dumps(
        other_payload, sort_keys=True,
    )
    assert payload["values"]["dev_verify_declared_probe_unavailable"] == 1.0
    assert "invalid DeepSWE dev-verify outcome fields" in payload["raw_output"]
    assert supervisor.blocks == []


# --- every refusal of the rule, on the accepted path ------------------------


class Case(NamedTuple):
    box: Box
    censuses: dict[str, list[Spec]]
    timeout: float | None = None
    advance: Callable[[str, str], float] | None = None


def _base(answer: Answer, **kwargs) -> Case:
    return Case(
        _python_box([_py(3, rc=125)], [answer], **kwargs),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )


def _candidate(spec: Spec, answer: Answer | None = None) -> Case:
    return Case(
        _python_box([answer or _py(3, rc=125)], [_py(2, rc=125)]),
        {"candidate": [spec], "baseline": [_census(4)]},
    )


def _with_base_censuses(*specs: Spec) -> Case:
    return Case(
        _python_box([_py(3, rc=125)], [_py(2, rc=125)]),
        {"candidate": [_census(4)], "baseline": list(specs)},
    )


def _report_cached(monkeypatch) -> Case:
    real = runner.cached_baseline_outcome

    def reported_as_cached(identity, producer):
        found, _hit, key, error = real(identity, producer)
        return found, True, key, error

    monkeypatch.setattr(runner, "cached_baseline_outcome", reported_as_cached)
    return _base(_py(2, rc=125))


def _cache_unavailable(monkeypatch) -> Case:
    real = runner.cached_baseline_outcome

    def unavailable(identity, producer):
        if _PY_FILE in identity["command"]:
            return None, False, "0" * 64, "unavailable"
        return real(identity, producer)

    monkeypatch.setattr(runner, "cached_baseline_outcome", unavailable)
    return _base(_py(2, rc=125))


def _base_command_differs(monkeypatch) -> Case:
    real = runner._declared_test_probe_command

    def shaped(container_id, test_file, **kwargs):
        command = real(container_id, test_file, **kwargs)
        return command + " -q" if container_id == "baseline" else command

    monkeypatch.setattr(runner, "_declared_test_probe_command", shaped)
    return _base(_py(2, rc=125))


def _clock(answer: Answer, timeout: float, slow: str) -> Case:
    case = _base(answer)

    def advance(container: str, command: str) -> float:
        return 300.0 if (
            container == slow and _is_play(case.box, command, _PY_FILE)
        ) else 0.0

    return case._replace(timeout=timeout, advance=advance)


# Each refusal of the rule, and the extension's own, played on the accepted
# path with a marked reference from a judged first tier.
_REFUSAL_CASES: dict[str, Callable[..., Case]] = {
    "base_path_state_error": lambda _m: _base(
        _py(2, rc=125), state=OSError("made-up transport error"),
    ),
    "census_missing": lambda _m: _candidate("missing"),
    "census_malformed": lambda _m: _candidate("malformed"),
    "verdict_not_attested": lambda _m: _candidate("not_leftover_verdict"),
    "foreground_late": lambda _m: _candidate(_census(4, foreground="late")),
    "foreground_signal": lambda _m: _candidate(
        _census(4, foreground="signal", code=9),
    ),
    "foreground_exit_nonzero": lambda _m: _candidate(_census(4, code=1)),
    "live_leftover": lambda _m: _candidate(_census(4, live=True)),
    "parse_incomplete": lambda _m: _candidate(_census(4), (125, "", "")),
    "deadline_insufficient": lambda _m: _clock(
        _py(2, rc=125), 600.0, "candidate",
    ),
    "base_cache_unavailable": _cache_unavailable,
    "base_valid": lambda _m: _base(_py(2)),
    "base_not_produced": _report_cached,
    "base_verdict_other": lambda _m: _base(_py(2, rc=120)),
    "base_no_count": lambda _m: _base((125, "", "")),
    "base_cut_off": lambda _m: _clock((124, "", ""), 600.0, "none"),
    "base_census_missing": lambda _m: _with_base_censuses("missing"),
    "base_live_leftover": lambda _m: _with_base_censuses(
        _census(4, live=True),
    ),
    "base_second_play_skipped_deadline": lambda _m: _clock(
        _py(2, rc=125), 800.0, "baseline",
    ),
    "base_command_differs": _base_command_differs,
    "leftovers_above_base": lambda _m: _candidate(_census(5)),
    "floor_not_met": lambda _m: _candidate(_census(4), _py(1, rc=125)),
    # The extension's own: the play meets the clean base's bounds but runs
    # fewer tests than the version accepted in the earlier tier.
    "accepted_not_met": lambda _m: _candidate(_census(4), _py(2, rc=125)),
}


def test_the_accepted_path_refusal_cases_are_the_rules_refusals():
    refusals = getattr(runner, "_BASE_LEFTOVER_REFUSALS", ())
    assert "accepted_not_met" in refusals
    assert set(_REFUSAL_CASES) == set(refusals)
    assert len(refusals) == len(set(refusals))


def _play(monkeypatch, case: Case, parameters: dict) -> tuple[int, dict, Supervisor]:
    supervisor = Supervisor(case.box, case.censuses)
    if case.timeout is None:
        rc, payload = _run_supervised(
            monkeypatch, case.box, parameters, case.censuses,
        )[:2]
        return rc, payload, supervisor
    # The clocked gate answers through the contained exec: undo the first
    # tier's scripted container.
    monkeypatch.setattr(runner, "_run_docker_exec", _RUN_DOCKER_EXEC)
    _clocked(monkeypatch, supervisor, case.advance or (lambda _c, _m: 0.0))
    rc, payload = _run_with_timeout(parameters, case.timeout)
    return rc, payload, supervisor


@pytest.mark.parametrize("refusal", sorted(_REFUSAL_CASES))
def test_every_refusal_on_the_accepted_path_keeps_todays_status(
    monkeypatch, clean_base, accepted_on, refusal,
):
    # The first tier ran four tests where a refusal needs the predecessor
    # to hold more than the later play.
    reference = _judged_reference(
        monkeypatch,
        candidate=_py(4, rc=125) if refusal == "accepted_not_met" else None,
    )
    setup = _REFUSAL_CASES[refusal]
    today_rc, today, _today_supervisor = _play(
        monkeypatch, setup(monkeypatch), _later(_stripped(reference)),
    )
    rc, payload, _supervisor = _play(
        monkeypatch, setup(monkeypatch), _later(reference),
    )

    assert rc == today_rc == 2, payload["raw_output"]
    raw = payload["raw_output"]
    assert _status_line(raw) == _status_line(today["raw_output"])
    assert "baseline=accepted_predecessor" in _status_line(raw)
    assert f"reason={_TODAY_REASON}" in _status_line(raw)
    (record,) = _records(raw)
    assert f"base_leftovers=refused refusal={refusal} " in record
    assert record.endswith(" path_kind=accepted")
    values = payload["values"]
    leftover = _leftover_keys(values)
    assert leftover[
        f"dev_verify_declared_test_base_leftover_refused_{refusal}"
    ] == 1.0
    assert leftover["dev_verify_declared_test_base_leftover_refused"] == 1.0
    assert leftover["dev_verify_declared_test_base_leftover_plays"] == 1.0
    assert leftover[_ACCEPTED_PLAYS] == 1.0
    # Every other value is today's: no infrastructure flag, the same counts.
    assert {
        key: value for key, value in values.items() if key not in leftover
    } == today["values"]
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0
    assert _retriable(values)
    assert _entry(payload) is None
    assert payload["declared_verification_reference"] == (
        today["declared_verification_reference"]
    )


def test_more_non_passing_tests_than_the_judged_predecessor_are_refused(
    monkeypatch, clean_base, accepted_on,
):
    reference = _judged_reference(monkeypatch)
    # The clean base skips one test too, so the floor is met; the judged
    # predecessor skipped none.
    box = _python_box(
        [_py(3, rc=125, extra=", 1 skipped")],
        [_py(3, rc=125, extra=", 1 skipped")],
    )

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _later(reference),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    (record,) = _records(payload["raw_output"])
    assert "refusal=accepted_not_met " in record
    assert "comparison=regressed " in record
    assert _leftover_keys(payload["values"])[
        "dev_verify_declared_test_base_leftover_refused_accepted_not_met"
    ] == 1.0
    assert "than the version accepted in an earlier tier" in (
        payload["raw_output"]
    )


def test_a_changed_command_on_a_marked_entry_is_unavailable_as_today(
    monkeypatch, clean_base, accepted_on,
):
    reference = _judged_reference(monkeypatch)
    reference["outcomes"][0]["command_sha256"] = "c" * 64
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _later(reference),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    assert (
        f"path={_PY_FILE} status=clean_base_unavailable "
        "kind=accepted_command_changed"
    ) in payload["raw_output"]
    assert not _records(payload["raw_output"])
    assert _plays(box, "baseline", _PY_FILE) == 0


def test_a_changed_command_on_a_marked_entry_asks_for_no_census(
    monkeypatch, clean_base, accepted_on,
):
    # The census is asked for only after the accepted command check has
    # passed: a changed command plays the file as today, with no census.
    reference = _judged_reference(monkeypatch)
    reference["outcomes"][0]["command_sha256"] = "c" * 64
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])
    requested: list[int] = []
    real_census = runner.supervisor_census

    def counted_census():
        requested.append(1)
        return real_census()

    monkeypatch.setattr(runner, "supervisor_census", counted_census)

    rc, payload, supervisor = _run_supervised(
        monkeypatch, box, _later(reference),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    raw = payload["raw_output"]
    assert (
        f"path={_PY_FILE} status=clean_base_unavailable "
        "kind=accepted_command_changed"
    ) in raw
    assert _plays(box, "candidate", _PY_FILE) == 1
    # No supervisor call carries the census argument ...
    assert requested == []
    # ... no census block is read ...
    assert supervisor.blocks == []
    # ... and no census record is written.
    assert not _records(raw)
    assert "base_leftovers=" not in raw
    assert not _leftover_keys(payload["values"])
    assert _plays(box, "baseline", _PY_FILE) == 0


# --- chains of tiers ---------------------------------------------------------


def test_a_three_tier_chain_judges_each_tier_with_fresh_base_plays(
    monkeypatch, clean_base, accepted_on,
):
    reference = _judged_reference(monkeypatch)
    for _tier in (2, 3):
        box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])
        rc, payload, _supervisor = _run_supervised(
            monkeypatch, box, _later(reference),
            {"candidate": [_census(4)], "baseline": [_census(4)]},
        )
        assert rc == 0, payload["raw_output"]
        assert _plays(box, "baseline", _PY_FILE) == 2
        reference = payload["declared_verification_reference"]
        assert (_entry(payload) or {}).get(_MARK_KEY) == _MARK


def test_a_judged_then_valid_then_leaking_file_fails_closed(
    monkeypatch, clean_base, accepted_on,
):
    # The remaining limit: the valid middle tier writes an unmarked entry,
    # so the third tier's leaking play takes today's accepted path.
    reference = _judged_reference(monkeypatch)
    middle = _python_box([_py(3)], [_py(2, rc=125)])
    rc, payload, _supervisor = _run_supervised(
        monkeypatch, middle, _later(reference),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )
    assert rc == 0
    assert _MARK_KEY not in (_entry(payload) or {})

    last = _python_box([_py(3, rc=125)], [_py(2, rc=125)])
    rc, payload, supervisor = _run_supervised(
        monkeypatch, last, _later(payload["declared_verification_reference"]),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    line = _status_line(payload["raw_output"])
    assert "status=structurally_invalid" in line
    assert "baseline=accepted_predecessor" in line
    assert not _records(payload["raw_output"])
    assert supervisor.blocks == []
    assert _plays(last, "baseline", _PY_FILE) == 0


def _two_file_box(candidate: Answer, other: Answer) -> Box:
    return Box(
        paths=(_PY_FILE, _OTHER),
        suites={"candidate": (0, _PYTEST_PASS, ""),
                "baseline": (0, _PYTEST_PASS, "")},
        focused={
            ("candidate", _PY_FILE): [candidate],
            ("baseline", _PY_FILE): [_py(2, rc=125)],
            ("candidate", _OTHER): [other],
            ("baseline", _OTHER): [_py(2, rc=125)],
        },
    )


def test_the_judged_reference_entry_is_marked_and_no_other(
    monkeypatch, clean_base, accepted_on,
):
    box = _two_file_box(_py(3, rc=125), _py(3))

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE, _OTHER),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 0, payload["raw_output"]
    judged, valid = _entry(payload, _PY_FILE), _entry(payload, _OTHER)
    assert judged is not None and valid is not None
    assert len(judged) == 10 and judged[_MARK_KEY] == _MARK
    assert len(valid) == 9 and _MARK_KEY not in valid


def test_a_marked_file_and_an_unmarked_leaking_file_count_each(
    monkeypatch, clean_base, accepted_on,
):
    first = _two_file_box(_py(3, rc=125), _py(3))
    rc, payload, _supervisor = _run_supervised(
        monkeypatch, first, _parameters("python", _PY_FILE, _OTHER),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )
    assert rc == 0, payload["raw_output"]
    later = _two_file_box(_py(3, rc=125), _py(3, rc=125))

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, later,
        _later(payload["declared_verification_reference"], _PY_FILE, _OTHER),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    raw = payload["raw_output"]
    assert "status=accepted_base_leftover_match" in _status_line(raw, _PY_FILE)
    assert "status=structurally_invalid" in _status_line(raw, _OTHER)
    assert len(_records(raw, _PY_FILE)) == 1
    assert not _records(raw, _OTHER)
    assert _leftover_keys(payload["values"]) == {
        "dev_verify_declared_test_base_leftover_plays": 1.0,
        "dev_verify_declared_test_base_leftover_judged": 1.0,
        "dev_verify_declared_test_base_leftover_base_plays": 2.0,
        _ACCEPTED_PLAYS: 1.0,
    }
    assert _plays(later, "baseline", _OTHER) == 0


def test_a_marked_file_absent_at_the_clean_base_takes_todays_comparison(
    monkeypatch, clean_base, accepted_on,
):
    reference = _judged_reference(monkeypatch)
    box = _python_box([_py(3, rc=125)], None, state="absent")

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _later(reference),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    line = _status_line(payload["raw_output"])
    assert "status=structurally_invalid" in line
    assert "baseline=accepted_predecessor comparison=incomparable" in line
    assert not _records(payload["raw_output"])
    assert not _leftover_keys(payload["values"])


def test_residue_after_an_accepted_path_base_play_ends_the_probes_unavailable(
    monkeypatch, clean_base, accepted_on,
):
    reference = _judged_reference(monkeypatch)
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    def residue(_baseline, _paths, **_kwargs):
        if _plays(box, "baseline", _PY_FILE) == 2:
            return "clean-base checkout was not restored: made-up path"
        return ""

    monkeypatch.setattr(runner, "_baseline_gate_residue_error", residue)

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _later(reference),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    assert payload["values"]["dev_verify_infrastructure_unavailable"] == 1.0
    assert "clean-base checkout was not restored" in payload["raw_output"]


# --- the mark itself ---------------------------------------------------------


@pytest.mark.parametrize(
    "mark",
    ["made_up_mode", 1, None, ["clean_base_leftover_floor_match"]],
    ids=["other-value", "number", "null", "list"],
)
def test_a_malformed_mark_ends_the_probes_unavailable(
    monkeypatch, clean_base, accepted_on, mark,
):
    reference = _judged_reference(monkeypatch)
    reference["outcomes"][0]["outcome"][_MARK_KEY] = mark
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _later(reference),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_probe_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert _plays(box, "baseline", _PY_FILE) == 0


def test_a_marked_entry_must_be_a_passing_play(
    monkeypatch, clean_base, accepted_on,
):
    reference = _judged_reference(monkeypatch)
    failing = runner._parse_declared_probe_outcome(
        "made-up command", language="python", parser_kind="pytest",
        actual_returncode=1,
        stdout=_failing_output(_PY_FILE),
        stderr="",
    )
    assert failing.structurally_valid and failing.returncode == 1
    reference["outcomes"][0]["outcome"] = {
        **failing.to_payload(), _MARK_KEY: _MARK,
    }
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _later(reference),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    assert payload["values"]["dev_verify_declared_probe_unavailable"] == 1.0
    assert "a judged accepted verification outcome must be a passing play" in (
        payload["raw_output"]
    )


def test_the_mark_helper_strips_only_the_exact_mark():
    helper = getattr(runner, "_reference_outcome_and_mark", None)
    assert helper is not None
    raw = {"schema": "made-up", "tests_run": 3}
    same, marked = helper(raw)
    assert same is raw and marked is False
    stripped, marked = helper({**raw, _MARK_KEY: _MARK})
    assert stripped == raw and marked is True
    for value in ("made_up_mode", 1, None):
        with pytest.raises(ValueError, match="mark is invalid"):
            helper({**raw, _MARK_KEY: value})


def test_the_repair_failure_set_reads_a_marked_entry_as_its_stripped_bytes(
    monkeypatch, clean_base,
):
    # A judged file beside a failing declared file: the gate's own output
    # reference carries the mark, and the progress evidence is the same.
    failing = (1, _failing_output(_OTHER), "")

    def gate(accepted: bool) -> dict:
        _switch(monkeypatch, rule=True, accepted=accepted)
        for entry in clean_base.iterdir():
            entry.unlink()
        box = _two_file_box(_py(3, rc=125), failing)
        _rc, payload, _supervisor = _run_supervised(
            monkeypatch, box, _parameters("python", _PY_FILE, _OTHER),
            {"candidate": [_census(4)], "baseline": [_census(4)]},
        )
        return payload

    on, off = gate(True), gate(False)

    assert off.get("repair_failure_set") is not None
    assert on.get("repair_failure_set") == off["repair_failure_set"]
    assert _MARK_KEY in json.dumps(on["declared_verification_reference"])


# --- the attack phase's gates (pre-fix and post-fix) ------------------------


_ATTACK_FILE = "tests/test_made_up_attack.py"


def _attack_gate(monkeypatch, reference: dict, *, attack_passes: bool) -> dict:
    observer = PYTEST_OBSERVER_PASSED if attack_passes else PYTEST_OBSERVER_FAILED

    def route(_container_id: str, command: str) -> Answer | None:
        if "_crucible_exact_pytest_observer" in command:
            return observer, "", ""
        return None

    attack = (
        (0, "1 passed in 0.10s", "") if attack_passes
        else (1, _failing_output(_ATTACK_FILE, passed=0), "")
    )
    box = Box(
        paths=(_PY_FILE, _ATTACK_FILE),
        suites={"candidate": (0, "2 passed in 0.10s", ""),
                "baseline": (0, _PYTEST_PASS, "")},
        focused={
            ("candidate", _PY_FILE): [_py(3, rc=125)],
            ("baseline", _PY_FILE): [_py(2, rc=125)],
            ("candidate", _ATTACK_FILE): [attack],
        },
        # The attack file is the gate's own: absent at the clean base.
        states={("baseline", _ATTACK_FILE): "absent"},
        route=route,
    )
    parameters = _later(reference, _PY_FILE, _ATTACK_FILE)
    parameters.update({
        "breach_observations": True,
        "breach_attack_ids": ["made-up-attack"],
        "breach_test_file": _ATTACK_FILE,
    })
    _rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, parameters,
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )
    return payload


def _without_marked_file(raw: str) -> list[str]:
    kept: list[str] = []
    skipping = False
    for line in raw.splitlines():
        if line.startswith(f"path={_PY_FILE} "):
            skipping = line.endswith("output_tail:")
            continue
        if skipping and not line.startswith(("path=", "[")):
            continue
        skipping = False
        kept.append(line)
    return kept


@pytest.mark.parametrize("attack_passes", [False, True], ids=["pre-fix", "post-fix"])
def test_an_attack_gate_differs_only_in_the_marked_files_line(
    monkeypatch, clean_base, accepted_on, attack_passes,
):
    reference = _judged_reference(monkeypatch)
    stripped = _attack_gate(
        monkeypatch, _stripped(reference), attack_passes=attack_passes,
    )
    marked = _attack_gate(monkeypatch, reference, attack_passes=attack_passes)

    assert "status=accepted_base_leftover_match" in _status_line(
        marked["raw_output"],
    )
    assert "status=structurally_invalid" in _status_line(stripped["raw_output"])
    # The attack's observations and the attack file's line are the same.
    assert marked["test_observations"] == stripped["test_observations"]
    assert marked["test_observations"][0]["status"] == (
        "passed" if attack_passes else "failed"
    )
    assert marked.get("breach_observation_failure") == stripped.get(
        "breach_observation_failure",
    )
    assert _status_line(marked["raw_output"], _ATTACK_FILE) == _status_line(
        stripped["raw_output"], _ATTACK_FILE,
    )
    assert _without_marked_file(marked["raw_output"]) == _without_marked_file(
        stripped["raw_output"],
    )
    # Only the marked file's counts, the gate's status and its reference
    # entry may differ.
    allowed = {
        "returncode",
        "dev_verify_declared_test_files_passed",
        "dev_verify_declared_test_files_failed",
        "dev_verify_declared_test_files_structural_failures",
        *_leftover_keys(marked["values"]),
    }
    differing = {
        key for key in set(marked["values"]) | set(stripped["values"])
        if marked["values"].get(key) != stripped["values"].get(key)
    }
    assert differing <= allowed
    # With the marked file passing, a gate whose only failure is the attack
    # (pre-fix) gives the repair loop its failure set; the attack phase
    # never reads it, and it names the attack file alone.
    per_gate = {"values", "raw_output", "declared_verification_reference",
                "repair_failure_set"}
    assert {
        key: value for key, value in marked.items() if key not in per_gate
    } == {
        key: value for key, value in stripped.items() if key not in per_gate
    }
    assert "repair_failure_set" not in stripped
    if attack_passes:
        assert "repair_failure_set" not in marked
    else:
        assert all(
            json.loads(item["id"])[0] == _ATTACK_FILE
            for item in marked["repair_failure_set"]["failures"]
        )
    assert [
        item for item in marked["declared_verification_reference"]["outcomes"]
        if item["path"] != _PY_FILE
    ] == [
        item for item in stripped["declared_verification_reference"]["outcomes"]
        if item["path"] != _PY_FILE
    ]


# --- the mark crosses the workflow and the attack phase unread --------------


def _directive() -> SimpleNamespace:
    return SimpleNamespace(
        slice_id="declared-tests", files_in_scope=[], creates_paths=[_PY_FILE],
    )


def test_the_shared_reference_parser_passes_the_mark_through(
    monkeypatch, clean_base, accepted_on,
):
    reference = _judged_reference(monkeypatch)
    parsed = decl.parse_accepted_verification_reference(reference)
    (item,) = parsed.outcomes
    assert item.outcome[_MARK_KEY] == _MARK
    assert decl.accepted_verification_reference_payload(
        predecessor_surface=parsed.predecessor_surface,
        language=parsed.language,
        parser_kind=parsed.parser_kind,
        outcomes=((i.path, i.command_sha256, i.outcome) for i in parsed.outcomes),
    ) == reference


def test_the_checkpoint_keeps_the_mark_byte_for_byte(
    monkeypatch, clean_base, accepted_on,
):
    reference = _judged_reference(monkeypatch)
    values = {
        "dev_verify_declared_test_files_required": 1.0,
        "dev_verify_declared_test_files_executed": 1.0,
        "dev_verify_declared_test_files_passed": 1.0,
        "dev_verify_declared_test_files_failed": 0.0,
    }

    def checkpoint(raw_reference: dict) -> bytes:
        result = build_verify.RunnerResult(
            role="dev_verify",
            runner="crucible.products.deepswe.runners.deepswe_dev_verify",
            returncode=0,
            values=values,
            raw_output=json.dumps({
                "values": values,
                "declared_verification_reference": raw_reference,
            }).encode(),
            stderr=b"",
            duration_s=0.0,
        )
        accepted = build_verify.declared_verification_reference_from_outcome(
            build_verify.BuildVerifyOutcome(
                classification="success", build=None, verify=None,
                dev_verify=result,
            ),
            verification_directives=(_directive(),),
        )
        return build_verify.encode_accepted_verification_checkpoint(
            accepted, tier_id="tier-made-up",
            spec_execution_authority_hash="sha256:" + "d" * 64,
        )

    encoded = checkpoint(reference)
    plain = checkpoint(_stripped(reference))
    resumed = build_verify.parse_accepted_verification_checkpoint(
        encoded,
        expected_tier_id="tier-made-up",
        expected_spec_execution_authority_hash="sha256:" + "d" * 64,
        expected_verification_directives=(_directive(),),
    )

    assert resumed == reference
    mark = json.dumps({_MARK_KEY: _MARK}, separators=(",", ":"))[1:-1]
    assert encoded != plain
    assert encoded.replace(("," + mark).encode(), b"") == plain or (
        encoded.replace((mark + ",").encode(), b"") == plain
    )


def test_build_and_verify_passes_the_mark_to_the_runner(
    monkeypatch, clean_base, accepted_on, tmp_path,
):
    from assay import ImplementationDirective

    from crucible.common.runners.declared_verification import (
        ACCEPTED_VERIFICATION_REFERENCE_KEY,
    )
    from tests.test_build_verify import _DEEPSWE_DEV_VERIFY_RUNNER, _spec

    reference = _judged_reference(monkeypatch)
    captured: dict = {}

    def fake_runner(role, runner_name, payload, **_kwargs):
        captured.update(payload["parameters"])
        return build_verify.RunnerResult(
            role=role, runner=runner_name, returncode=0,
            values={"returncode": 0.0}, raw_output=b"{}", stderr=b"",
            duration_s=0.0,
        )

    monkeypatch.setattr(build_verify, "_run_runner", fake_runner)
    directive = ImplementationDirective(
        slice_id="declared-tests",
        intent="exercise the declared test file",
        files_in_scope=(),
        creates_paths=(_PY_FILE,),
        verify_mode="tests",
        blast_radius={"max_files": 1},
    )

    build_verify.build_and_verify(
        _spec({"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER}),
        slice_id=directive.slice_id,
        cwd=str(tmp_path),
        verification_directives=(directive,),
        accepted_verification_reference=reference,
        gate="dev_verify",
    )

    assert captured[ACCEPTED_VERIFICATION_REFERENCE_KEY] == reference


@pytest.mark.parametrize(
    ("accepted", "candidate_census", "classification", "record"),
    [
        (True, _census(4), "success", "base_leftovers=judged"),
        (True, _census(4, live=True), "dev_verify_failed",
         "base_leftovers=refused"),
        (False, _census(4), "dev_verify_failed", None),
    ],
    ids=["extension-on-judged", "extension-on-refused-live",
         "extension-off"],
)
def test_a_later_tier_retry_gate_passes_a_judged_play_and_binds_the_rest(
    monkeypatch, clean_base, tmp_path, accepted, candidate_census,
    classification, record,
):
    """A later tier's review-retry gate sees this path only as a class.

    A judged accepted-path play lets the retry pass its gate; a refused one,
    and the same play with the extension off, fail it with evidence the
    review-conflict authority can bind, as before the extension.
    """

    from crucible.workflows import tier

    _switch(monkeypatch, rule=True, accepted=accepted)
    reference = _judged_reference(monkeypatch)
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])
    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _later(reference),
        {"candidate": [candidate_census], "baseline": [_census(4)]},
    )
    result = build_verify.RunnerResult(
        role="dev_verify",
        runner="deepswe_dev_verify",
        returncode=rc,
        values={
            key: float(value) for key, value in payload["values"].items()
            if isinstance(value, (int, float))
        },
        raw_output=json.dumps(payload).encode("utf-8"),
        stderr=b"",
        duration_s=0.0,
    )
    monkeypatch.setattr(build_verify, "dev_verify", lambda *_a, **_k: result)

    gate = build_verify.build_and_verify(
        None, slice_id="s1", cwd=str(tmp_path), gate="dev_verify",
    )

    assert gate.classification == classification
    bound = tier._review_conflict_gate_diagnostic(gate)
    if classification == "success":
        assert bound is None
    else:
        assert bound is not None and bound["returncode"] == 2
        assert "baseline=accepted_predecessor" in bound["stdout"]
    records = _records(payload["raw_output"])
    if record is None:
        assert records == []
    else:
        (line,) = records
        assert record in line and line.endswith(" path_kind=accepted")


def test_the_attack_phase_places_by_the_same_paths_with_a_mark(
    monkeypatch, clean_base, accepted_on,
):
    reference = _judged_reference(monkeypatch)

    def placed(raw_reference: dict) -> tuple[str, ...]:
        return breach.executed_declared_test_paths(SimpleNamespace(
            dev_verify=SimpleNamespace(raw_output=json.dumps({
                "declared_verification_reference": raw_reference,
            }).encode()),
        ))

    assert placed(reference) == placed(_stripped(reference)) == (_PY_FILE,)


# --- runs outside a judgment hold no mark -----------------------------------


@pytest.mark.parametrize(
    ("candidate", "base"),
    [
        (_py(3), _py(3)),
        (_py(3), _py(2, rc=125)),
        (_py(3, rc=125), _py(2)),
        ((1, "1 failed, 2 passed in 0.1s", ""), _py(3)),
        (_py(3, rc=120), _py(3)),
    ],
    ids=["all-valid", "floor-path", "base-valid", "candidate-failing",
         "candidate-signal"],
)
def test_no_reference_outside_a_judgment_holds_the_mark(
    monkeypatch, clean_base, accepted_on, candidate, base,
):
    box = _python_box([candidate], [base])

    _rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert _MARK_KEY not in json.dumps(payload)


# --- an ava-tap declared file holding a to-do ---------------------------------


def _ava_judged(
    monkeypatch, predecessor: Answer, base: Answer,
) -> tuple[dict, dict, str]:
    """Tier 1 of an ava-tap file judged under the rule: its reference."""

    box, parameters, path = _lane_box("ava-tap", [predecessor], [base])
    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, parameters,
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )
    assert rc == 0, payload["raw_output"]
    return payload["declared_verification_reference"], parameters, path


@pytest.mark.parametrize(
    ("predecessor", "expected"),
    [
        (_ava_todo(2, 1, rc=125), "accepted"),
        (_ava_todo(3, 0, rc=125), "accepted_not_met"),
    ],
    ids=["equal-counts", "one-fewer-todo"],
)
def test_an_ava_file_with_a_todo_is_judged_on_the_accepted_path(
    monkeypatch, clean_base, accepted_on, predecessor, expected,
):
    base = _ava_todo(2, 1, rc=125)
    reference, parameters, path = _ava_judged(monkeypatch, predecessor, base)
    later = copy.deepcopy(parameters)
    later[_ACCEPTED_KEY] = copy.deepcopy(reference)
    box, _parameters_, _path = _lane_box(
        "ava-tap", [_ava_todo(2, 1, rc=125)], [base],
    )

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, later,
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    raw = payload["raw_output"]
    (record,) = _records(raw, path)
    if expected == "accepted":
        assert rc == 0, raw
        assert "status=accepted_base_leftover_match" in _status_line(raw, path)
        assert "base_leftovers=judged refusal=none" in record
        assert record.endswith(" path_kind=accepted")
    else:
        assert rc == 2
        assert "refusal=accepted_not_met " in record
        assert _leftover_keys(payload["values"])[
            "dev_verify_declared_test_base_leftover_refused_accepted_not_met"
        ] == 1.0
