# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A candidate's leftover-verdict play judged against the clean base's own.

A declared test file that exists at the clean base can leave processes
behind there too.  When the candidate's play of it ends under the exec
supervisor's own leftover verdict, the base-leftover rule judges the play on
its results against the clean base's floor only if the supervisor's plain
census shows a normal exit at status 0 and no live leftover, both clean-base
plays of this gate end under the same verdict with no live leftover, and the
candidate left no more already-exited processes than the larger base count.
Every other case fails as before and stays the model's to fix.  The rule is
on by default; the tests of it say so explicitly and the tests of the
behaviour with it off switch it off.  Hermetic: every
contained command is answered by a scripted container and every census by a
scripted supervisor.  All names are made up.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from crucible.common.runners import container_exec
from crucible.common.runners.container_exec import SupervisorCensus
from crucible.products.deepswe.runners import deepswe_dev_verify as runner
from crucible.products.deepswe.runners import dev_verify_outcome as outcome
from tests.test_deepswe_dev_verify_clean_base import (  # noqa: F401
    _LANES,
    _MOCHA_SUITE,
    _NEW_KEYS,
    _PY_FILE,
    _PYTEST_PASS,
    Answer,
    Box,
    _ava_todo,
    _is_play,
    _lane_box,
    _parameters,
    _passing,
    _plays,
    _py,
    _python_box,
    _python_reference,
    _retriable,
    _run,
    _unavailable,
    clean_base,
)

_KEY_PREFIX = "dev_verify_declared_test_base_leftover_"
# Recorded from the runner before the base-leftover rule existed.
BEFORE_THE_RULE = (
    Path(__file__).parent / "fixtures"
    / "deepswe_declared_leftover_verdict_before_rule.json"
)
_GUARANTEE = (
    "guarantee=no_live_leftover_and_no_more_leftovers_than_the_clean_base "
    "residual=an_exited_leftover_of_the_candidates_own_within_that_count"
)

# A census spec: a census (recorded) or a sink status that carries none.
Spec = SupervisorCensus | str


def _census(
    leftovers: int = 4,
    *,
    live: bool = False,
    foreground: str = "exit",
    code: int | None = 0,
) -> SupervisorCensus:
    return SupervisorCensus(
        outcome=125,
        foreground=foreground,
        foreground_code=None if foreground == "late" else code,
        leftovers=leftovers,
        live=live,
    )


class Supervisor:
    """Fill the active census block as the real supervisor's host side does.

    ``censuses`` maps a container to the censuses of its leftover-verdict
    plays, in order (the last one repeats).  An attested outcome other than
    125 gives ``not_leftover_verdict``; ``force_status`` overrides it (a
    cleanup error that turns a pass into the leftover verdict).
    """

    def __init__(
        self,
        answer: Callable[..., Answer],
        censuses: dict[str, list[Spec]],
    ) -> None:
        self.answer = answer
        self.censuses = {key: list(value) for key, value in censuses.items()}
        self.blocks: list[tuple[str, str]] = []

    def __call__(self, container_id, command, **kwargs):
        sink = container_exec._ACTIVE_CENSUS.get()
        result = self.answer(container_id, command, **kwargs)
        if sink is None:
            return result
        self.blocks.append((container_id, command))
        if result[0] != 125:
            sink.status = "not_leftover_verdict"
            return result
        specs = self.censuses.get(container_id) or ["missing"]
        spec = specs.pop(0) if len(specs) > 1 else specs[0]
        if isinstance(spec, SupervisorCensus):
            sink.status, sink.census = "recorded", spec
        else:
            sink.status, sink.census = spec, None
        return result


@pytest.fixture
def rule_on(monkeypatch):
    monkeypatch.setattr(runner, "_BASE_LEFTOVER_RULE_ENABLED", True)


def _run_supervised(
    monkeypatch, box: Box, parameters: dict, censuses: dict[str, list[Spec]],
) -> tuple[int, dict, Supervisor]:
    supervisor = Supervisor(box, censuses)
    rc, payload = _run(monkeypatch, supervisor, parameters)
    return rc, payload, supervisor


def _record(raw: str, path: str) -> str:
    lines = [
        line for line in raw.splitlines()
        if line.startswith(f"path={path} base_leftovers=")
    ]
    assert len(lines) == 1, raw
    return lines[0]


def _leftover_keys(values: dict) -> dict:
    return {
        key: value for key, value in values.items()
        if key.startswith(_KEY_PREFIX)
    }


def _base(count: int = 4, *, live: bool = False) -> list[Spec]:
    return [_census(count, live=live)]


# --- judged ------------------------------------------------------------------


@pytest.mark.parametrize("lane", sorted(_LANES))
def test_a_leftover_play_within_the_base_count_is_judged_on_the_floor(
    monkeypatch, clean_base, rule_on, lane,
):
    box, parameters, path = _lane_box(
        lane, [_passing(lane, 3, rc=125)], [_passing(lane, 2, rc=125)],
    )

    rc, payload, supervisor = _run_supervised(
        monkeypatch, box, parameters,
        {"candidate": [_census(4)], "baseline": [_census(4), _census(3)]},
    )

    assert rc == 0, payload["raw_output"]
    values = payload["values"]
    assert values["dev_verify_declared_test_files_passed"] == 1.0
    assert _leftover_keys(values) == {
        "dev_verify_declared_test_base_leftover_plays": 1.0,
        "dev_verify_declared_test_base_leftover_judged": 1.0,
        "dev_verify_declared_test_base_leftover_base_plays": 2.0,
    }
    assert not set(_NEW_KEYS) & set(values)
    assert not _unavailable(values)
    raw = payload["raw_output"]
    assert (
        f"path={path} status=clean_base_leftover_floor_match" in raw
    )
    assert "baseline=base_leftovers comparison=clean_base_leftover_floor_match" in raw
    record = _record(raw, path)
    assert "base_leftovers=judged refusal=none census=recorded" in record
    assert "foreground=exit:0 leftovers=4 live=0" in record
    assert "base_first=supervisor_descendants:125:2" in record
    assert "base_first_leftovers=4 base_first_live=0" in record
    assert "base_second_leftovers=3 base_second_live=0" in record
    assert "floor_tests_run=2 " in record
    assert _GUARANTEE in record
    assert "none still running and no more than the clean base's own" in raw
    assert _plays(box, "baseline", path) == 2
    # The census is asked for on the candidate's play and on the rule's
    # two clean-base plays only.
    assert len([
        block for block in supervisor.blocks if _is_play(box, block[1], path)
    ]) == 3
    # The reference holds the play re-parsed under the attested status 0.
    (entry,) = payload["declared_verification_reference"]["outcomes"]
    assert entry["path"] == path
    assert entry["outcome"]["returncode"] == 0
    assert entry["outcome"]["tests_run"] == 3


def test_with_the_rule_off_the_same_play_fails_as_before(
    monkeypatch, clean_base,
):
    monkeypatch.setattr(runner, "_BASE_LEFTOVER_RULE_ENABLED", False)
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    values = payload["values"]
    assert not _leftover_keys(values)
    assert _retriable(values)
    raw = payload["raw_output"]
    assert f"path={_PY_FILE} status=structurally_invalid" in raw
    assert "base_leftovers=" not in raw
    assert _plays(box, "baseline", _PY_FILE) == 0
    assert supervisor.blocks == []


# --- refused before any clean-base play ------------------------------------


@pytest.mark.parametrize(
    ("spec", "refusal"),
    [
        (_census(4, live=True), "live_leftover"),
        (_census(4, code=1), "foreground_exit_nonzero"),
        (_census(4, foreground="signal", code=9), "foreground_signal"),
        (_census(4, foreground="late"), "foreground_late"),
        ("missing", "census_missing"),
        ("malformed", "census_malformed"),
        ("multiple_executions", "census_missing"),
        # A cleanup error turned an attested pass into the leftover verdict.
        ("not_leftover_verdict", "verdict_not_attested"),
    ],
)
def test_a_candidate_census_that_fails_is_refused_before_any_base_play(
    monkeypatch, clean_base, rule_on, spec, refusal,
):
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [spec], "baseline": [_census(4)]},
    )

    assert rc == 2
    values = payload["values"]
    assert _leftover_keys(values) == {
        "dev_verify_declared_test_base_leftover_plays": 1.0,
        "dev_verify_declared_test_base_leftover_refused": 1.0,
        f"dev_verify_declared_test_base_leftover_refused_{refusal}": 1.0,
    }
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0
    assert _retriable(values)
    raw = payload["raw_output"]
    assert (
        f"path={_PY_FILE} status=structurally_invalid parser=pytest "
        "tests_run=3 baseline=unavailable comparison=none"
    ) in raw
    record = _record(raw, _PY_FILE)
    assert f"base_leftovers=refused refusal={refusal} " in record
    assert "base_first=none" in record
    assert _GUARANTEE in record
    assert _plays(box, "baseline", _PY_FILE) == 0
    assert not payload["declared_verification_reference"]["outcomes"]


@pytest.mark.parametrize(
    "candidate",
    [
        (125, "", ""),
        (125, "collected 0 items\n", ""),
        (125, "2 passed, 1 failed in 0.10s", ""),
    ],
    ids=["no-summary", "nothing-run", "failure-without-ids"],
)
def test_an_incomplete_parse_is_refused_before_any_base_play(
    monkeypatch, clean_base, rule_on, candidate,
):
    box = _python_box([candidate], [_py(2, rc=125)])

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    assert _leftover_keys(payload["values"])[
        "dev_verify_declared_test_base_leftover_refused_parse_incomplete"
    ] == 1.0
    assert _plays(box, "baseline", _PY_FILE) == 0


def test_a_deadline_that_cannot_cover_the_base_plays_is_refused(
    monkeypatch, clean_base, rule_on,
):
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])
    supervisor = Supervisor(box, {"candidate": [_census(4)],
                                  "baseline": [_census(4)]})
    _clocked(monkeypatch, supervisor, lambda container, command: (
        300.0 if container == "candidate" and _PY_FILE in command
        and "readlink" not in command else 0.0
    ))

    rc, payload = _run_with_timeout(_parameters("python", _PY_FILE), 600.0)

    assert rc == 2, payload["raw_output"]
    values = payload["values"]
    assert _leftover_keys(values)[
        "dev_verify_declared_test_base_leftover_refused_deadline_insufficient"
    ] == 1.0
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0
    assert _plays(box, "baseline", _PY_FILE) == 0


# --- refused on the clean base's plays ---------------------------------------


@pytest.mark.parametrize(
    ("censuses", "refusal", "base_plays"),
    [
        ({"candidate": [_census(5)], "baseline": [_census(4), _census(3)]},
         "leftovers_above_base", 2),
        ({"candidate": [_census(4)], "baseline": [_census(4, live=True)]},
         "base_live_leftover", 1),
        ({"candidate": [_census(4)],
          "baseline": [_census(4), _census(4, live=True)]},
         "base_live_leftover", 2),
        ({"candidate": [_census(4)], "baseline": ["missing"]},
         "base_census_missing", 1),
        ({"candidate": [_census(4)], "baseline": [_census(4), "malformed"]},
         "base_census_missing", 2),
    ],
    ids=["one-above", "base-first-live", "base-second-live",
         "base-census-missing", "base-census-malformed"],
)
def test_a_base_census_that_does_not_bound_the_candidate_is_refused(
    monkeypatch, clean_base, rule_on, censuses, refusal, base_plays,
):
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE), censuses,
    )

    assert rc == 2
    values = payload["values"]
    assert _leftover_keys(values) == {
        "dev_verify_declared_test_base_leftover_plays": 1.0,
        "dev_verify_declared_test_base_leftover_refused": 1.0,
        "dev_verify_declared_test_base_leftover_base_plays": float(base_plays),
        f"dev_verify_declared_test_base_leftover_refused_{refusal}": 1.0,
    }
    assert _retriable(values)
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0
    raw = payload["raw_output"]
    assert f"path={_PY_FILE} status=structurally_invalid" in raw
    assert f"refusal={refusal} " in _record(raw, _PY_FILE)
    assert _plays(box, "baseline", _PY_FILE) == base_plays


def test_a_candidate_with_its_own_live_leftover_gets_the_own_note(
    monkeypatch, clean_base, rule_on,
):
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    _rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(1, live=True)], "baseline": [_census(4)]},
    )

    assert "end the processes your tests or code start" in payload["raw_output"]


@pytest.mark.parametrize(
    ("base", "refusal", "base_plays"),
    [
        ([_py(2)], "base_valid", 1),
        ([_py(2, rc=125), _py(2)], "base_valid", 2),
        ([_py(2, rc=120)], "base_verdict_other", 1),
        ([(125, "", "")], "base_no_count", 1),
    ],
    ids=["first-valid", "second-valid", "other-verdict", "no-count"],
)
def test_a_base_play_that_does_not_explain_the_verdict_is_refused(
    monkeypatch, clean_base, rule_on, base, refusal, base_plays,
):
    box = _python_box([_py(3, rc=125)], base)

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    values = payload["values"]
    assert _leftover_keys(values)[
        f"dev_verify_declared_test_base_leftover_refused_{refusal}"
    ] == 1.0
    assert _retriable(values)
    assert _plays(box, "baseline", _PY_FILE) == base_plays
    if refusal == "base_valid":
        assert "left nothing behind" in payload["raw_output"]


def test_a_base_play_from_the_cache_is_refused(monkeypatch, clean_base, rule_on):
    real = runner.cached_baseline_outcome

    def reported_as_cached(identity, producer):
        found, _hit, key, error = real(identity, producer)
        return found, True, key, error

    monkeypatch.setattr(runner, "cached_baseline_outcome", reported_as_cached)
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    assert _leftover_keys(payload["values"])[
        "dev_verify_declared_test_base_leftover_refused_base_not_produced"
    ] == 1.0


def test_a_valid_base_outcome_in_the_cache_is_refused_without_a_play(
    monkeypatch, clean_base, rule_on,
):
    # An earlier gate cached a valid clean-base play of the file.
    warm = _python_box([_py(2)], [_py(2)])
    _run(monkeypatch, warm, _parameters("python", _PY_FILE))
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    assert _leftover_keys(payload["values"])[
        "dev_verify_declared_test_base_leftover_refused_base_valid"
    ] == 1.0
    assert _plays(box, "baseline", _PY_FILE) == 0


def test_an_unavailable_cache_is_refused_without_a_play(
    monkeypatch, clean_base, rule_on,
):
    real = runner.cached_baseline_outcome

    def unavailable(identity, producer):
        if _PY_FILE in identity["command"]:
            return None, False, outcome.identity_key(identity), "unavailable"
        return real(identity, producer)

    monkeypatch.setattr(runner, "cached_baseline_outcome", unavailable)
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    values = payload["values"]
    assert _leftover_keys(values)[
        "dev_verify_declared_test_base_leftover_refused_base_cache_unavailable"
    ] == 1.0
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0


def test_a_base_play_the_deadline_cut_off_is_refused(
    monkeypatch, clean_base, rule_on,
):
    box = _python_box([_py(3, rc=125)], [_py(2, rc=124)])
    supervisor = Supervisor(box, {"candidate": [_census(4)],
                                  "baseline": [_census(4)]})
    _clocked(monkeypatch, supervisor, lambda _container, _command: 0.0)

    rc, payload = _run_with_timeout(_parameters("python", _PY_FILE), 600.0)

    assert rc == 2, payload["raw_output"]
    values = payload["values"]
    assert _leftover_keys(values)[
        "dev_verify_declared_test_base_leftover_refused_base_cut_off"
    ] == 1.0
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0
    assert "base_first=supervisor_timeout:124" in _record(
        payload["raw_output"], _PY_FILE,
    )


def test_a_second_base_play_the_deadline_cannot_cover_is_refused(
    monkeypatch, clean_base, rule_on,
):
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])
    supervisor = Supervisor(box, {"candidate": [_census(4)],
                                  "baseline": [_census(4)]})
    _clocked(monkeypatch, supervisor, lambda container, command: (
        300.0 if container == "baseline" and _PY_FILE in command
        and "readlink" not in command else 0.0
    ))

    rc, payload = _run_with_timeout(_parameters("python", _PY_FILE), 800.0)

    assert rc == 2, payload["raw_output"]
    assert _leftover_keys(payload["values"])[
        "dev_verify_declared_test_base_leftover_refused_"
        "base_second_play_skipped_deadline"
    ] == 1.0
    assert _plays(box, "baseline", _PY_FILE) == 1


def test_a_command_the_candidate_shaped_is_refused(
    monkeypatch, clean_base, rule_on,
):
    path = "packages/core/test/widget_tests.js"

    def route(container_id: str, command: str) -> Answer | None:
        if "readlink -f" in command:
            return None
        if "package.json" in command:
            return 0, (
                "/app/packages/core\n" if container_id == "candidate"
                else "/app\n"
            ), ""
        if "widget_tests.js" in command:
            return 125, "  3 passing (1s)\n", ""
        return None

    suite = (0, "  3 passing (1s)\n", "")
    box = Box(paths=(path,), suites={"candidate": suite, "baseline": suite},
              route=route)

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box,
        _parameters("javascript", path, task_id="generic-unprofiled-task",
                    dev_verify_command=_MOCHA_SUITE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2, payload["raw_output"]
    values = payload["values"]
    assert _leftover_keys(values)[
        "dev_verify_declared_test_base_leftover_refused_base_command_differs"
    ] == 1.0
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0


@pytest.mark.parametrize(
    ("candidate", "base"),
    [
        (_py(1, rc=125), _py(2, rc=125)),
        (_py(2, rc=125, extra=", 1 skipped"), _py(2, rc=125)),
    ],
    ids=["fewer-tests", "more-skipped"],
)
def test_a_judged_play_below_the_floor_is_refused(
    monkeypatch, clean_base, rule_on, candidate, base,
):
    box = _python_box([candidate], [base])

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    values = payload["values"]
    assert _leftover_keys(values)[
        "dev_verify_declared_test_base_leftover_refused_floor_not_met"
    ] == 1.0
    assert _retriable(values)
    record = _record(payload["raw_output"], _PY_FILE)
    assert "refusal=floor_not_met" in record
    assert "comparison=" in record and "comparison=none" not in record


def test_residue_after_a_rule_base_play_ends_the_probes_unavailable(
    monkeypatch, clean_base, rule_on,
):
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    def residue(_baseline, _paths, **_kwargs):
        if _plays(box, "baseline", _PY_FILE) == 2:
            return "clean-base checkout was not restored: made-up path"
        return ""

    monkeypatch.setattr(runner, "_baseline_gate_residue_error", residue)

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    assert payload["values"]["dev_verify_infrastructure_unavailable"] == 1.0
    assert "clean-base checkout was not restored" in payload["raw_output"]


# --- today's paths keep their bytes ----------------------------------------


def _observe(
    monkeypatch, cache, box_factory, parameters, censuses, on: bool,
    *, accepted: bool = False,
):
    # Each observation starts from an empty clean-base cache.
    for entry in cache.iterdir():
        entry.unlink()
    monkeypatch.setattr(runner, "_BASE_LEFTOVER_RULE_ENABLED", on)
    # The rule's accepted-path extension is switched on its own: off, and
    # on (only together with the rule), where an unmarked reference keeps
    # today's path.
    monkeypatch.setattr(
        runner, "_BASE_LEFTOVER_ACCEPTED_PATH_ENABLED", on and accepted,
    )
    box = box_factory()
    rc, payload, supervisor = _run_supervised(
        monkeypatch, box, json.loads(json.dumps(parameters)), censuses,
    )
    return rc, payload, box.calls, supervisor


def _accepted_parameters() -> dict:
    parameters = _parameters("python", _PY_FILE)
    parameters["accepted_declared_verification_reference"] = (
        _python_reference(_PYTEST_PASS)
    )
    return parameters


@pytest.mark.parametrize(
    ("factory", "parameters", "same_calls"),
    [
        # A file absent at the clean base: one more path-state read, the
        # same payload.
        (lambda: _python_box([_py(3, rc=125)], None, state="absent"),
         _parameters("python", _PY_FILE), False),
        (lambda: _python_box([_py(3, rc=125)], [_py(2, rc=125)]),
         _accepted_parameters(), True),
        (lambda: _python_box([_py(3)], [_py(3)]),
         _parameters("python", _PY_FILE), True),
        (lambda: _python_box([_py(3)], [_py(2, rc=125)]),
         _parameters("python", _PY_FILE), True),
        (lambda: _python_box([(1, "1 failed, 2 passed in 0.1s", "")],
                             [_py(3)]),
         _parameters("python", _PY_FILE), True),
        (lambda: _python_box([_py(3, rc=120)], [_py(3)]),
         _parameters("python", _PY_FILE), True),
        (lambda: _python_box([_py(3, rc=123)], [_py(3)]),
         _parameters("python", _PY_FILE), True),
    ],
    ids=["base-absent", "accepted-predecessor", "all-valid", "floor-path",
         "candidate-failing", "candidate-signal", "candidate-large-status"],
)
@pytest.mark.parametrize(
    "accepted", [False, True], ids=["extension-off", "extension-on"],
)
def test_runs_outside_the_rule_keep_their_bytes(
    monkeypatch, clean_base, factory, parameters, same_calls, accepted,
):
    censuses: dict[str, list[Spec]] = {
        "candidate": [_census(4)], "baseline": [_census(4)],
    }
    off = _observe(monkeypatch, clean_base, factory, parameters, censuses, False)
    on = _observe(
        monkeypatch, clean_base, factory, parameters, censuses, True,
        accepted=accepted,
    )

    assert on[0] == off[0]
    assert json.dumps(on[1], sort_keys=True) == json.dumps(off[1], sort_keys=True)
    assert not _leftover_keys(on[1]["values"])
    assert "base_leftovers=" not in on[1]["raw_output"]
    # No reference outside a judgment holds the accepted-path mark.
    assert "judged_under" not in json.dumps(on[1])
    if same_calls:
        assert on[2] == off[2]
    else:
        extra = [call for call in on[2] if call not in off[2]]
        assert len(on[2]) == len(off[2]) + 1
        assert all("readlink -f" in command for _c, command in extra)
    # No clean-base play outside the rule ever runs under a census.
    assert all(container == "candidate" for container, _c in on[3].blocks)


def test_the_existing_floor_rule_plays_its_base_without_a_census(
    monkeypatch, clean_base, rule_on,
):
    box = _python_box([_py(3)], [_py(2, rc=125)])

    rc, payload, supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 0
    assert "status=clean_base_floor_match" in payload["raw_output"]
    assert [container for container, _c in supervisor.blocks] == ["candidate"]


# --- limit L1: the judged file binds the next tier --------------------------


def test_with_the_extension_off_a_judged_file_binds_the_next_tier(
    monkeypatch, clean_base, rule_on,
):
    # The rule's accepted-path extension is switched off here.
    monkeypatch.setattr(runner, "_BASE_LEFTOVER_ACCEPTED_PATH_ENABLED", False)
    first = _python_box([_py(3, rc=125)], [_py(2, rc=125)])
    rc, payload, _supervisor = _run_supervised(
        monkeypatch, first, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )
    assert rc == 0, payload["raw_output"]
    reference = payload["declared_verification_reference"]

    for answer, expected_rc, status in (
        (_py(3), 0, "status=baseline_match"),
        # The same file still leaving its leftovers in a later tier fails
        # on the accepted path, as before the rule.
        (_py(3, rc=125), 2, "status=structurally_invalid"),
    ):
        parameters = _parameters("python", _PY_FILE)
        parameters["accepted_declared_verification_reference"] = reference
        later = _python_box([answer], [_py(2, rc=125)])

        rc, payload, supervisor = _run_supervised(
            monkeypatch, later, parameters,
            {"candidate": [_census(4)], "baseline": [_census(4)]},
        )

        assert rc == expected_rc
        raw = payload["raw_output"]
        assert f"path={_PY_FILE} {status}" in raw
        assert "baseline=accepted_predecessor" in raw
        assert "base_leftovers=" not in raw
        assert _plays(later, "baseline", _PY_FILE) == 0
        assert supervisor.blocks == []


@pytest.mark.parametrize(
    ("censuses", "classification", "binds_a_rejection"),
    [
        ({"candidate": [_census(4)], "baseline": [_census(4), _census(3)]},
         "success", False),
        ({"candidate": [_census(5)], "baseline": [_census(4), _census(3)]},
         "dev_verify_failed", True),
        ({"candidate": [_census(4, live=True)], "baseline": [_census(4)]},
         "dev_verify_failed", True),
    ],
    ids=["judged", "refused-above-base", "refused-live"],
)
def test_a_tier_retry_gate_passes_a_judged_play_and_binds_a_refused_one(
    monkeypatch, clean_base, tmp_path, rule_on, censuses, classification,
    binds_a_rejection,
):
    """The tier sees the runner only through the gate's classification.

    A judged play lets a review-feedback retry's repair pass its slice gate.
    A refused play fails that gate with exact evidence the review-conflict
    authority can bind, as a failing play did before the rule.
    """

    from crucible.workflows import _build_verify as build_verify
    from crucible.workflows import tier

    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])
    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE), censuses,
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
    assert (bound is not None) is binds_a_rejection
    if binds_a_rejection:
        assert bound["returncode"] == 2
        assert "base_leftovers=refused" in bound["stdout"]


def test_two_files_one_judged_one_refused_count_each(
    monkeypatch, clean_base, rule_on,
):
    other = "tests/test_other.py"
    box = Box(
        paths=(_PY_FILE, other),
        suites={"candidate": (0, _PYTEST_PASS, ""),
                "baseline": (0, _PYTEST_PASS, "")},
        focused={
            ("candidate", _PY_FILE): [_py(3, rc=125)],
            ("baseline", _PY_FILE): [_py(2, rc=125)],
            ("candidate", other): [_py(3, rc=125)],
            ("baseline", other): [_py(2, rc=125)],
        },
    )

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE, other),
        {"candidate": [_census(4), _census(4, live=True)],
         "baseline": [_census(4)]},
    )

    assert rc == 2
    assert _leftover_keys(payload["values"]) == {
        "dev_verify_declared_test_base_leftover_plays": 2.0,
        "dev_verify_declared_test_base_leftover_judged": 1.0,
        "dev_verify_declared_test_base_leftover_refused": 1.0,
        "dev_verify_declared_test_base_leftover_base_plays": 2.0,
        "dev_verify_declared_test_base_leftover_refused_live_leftover": 1.0,
    }
    assert set(_leftover_keys(payload["values"])) <= set(
        runner._BASE_LEFTOVER_COUNT_KEYS
    )


# --- the pure bound ----------------------------------------------------------


@pytest.mark.parametrize(
    ("candidate", "live", "bases", "expected"),
    [
        (4, False, [(4, False), (3, False)], "none"),
        (3, False, [(4, False), (3, False)], "none"),
        (5, False, [(4, False), (3, False)], "leftovers_above_base"),
        (1, True, [(4, False), (4, False)], "live_leftover"),
        (1, False, [(4, False), (4, True)], "base_live_leftover"),
    ],
)
def test_the_bound_is_no_live_leftover_and_the_larger_base_count(
    candidate, live, bases, expected,
):
    assert outcome.check_leftovers_against_base(candidate, live, bases) == expected


def test_the_bound_needs_a_base_play():
    with pytest.raises(ValueError):
        outcome.check_leftovers_against_base(1, False, [])


def test_the_rule_is_switched_on_by_default(monkeypatch, clean_base):
    assert runner._BASE_LEFTOVER_RULE_ENABLED is True
    # Nothing switches it on here: the gate's own default judges the play.
    box = _python_box([_py(3, rc=125)], [_py(2, rc=125)])

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, _parameters("python", _PY_FILE),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 0, payload["raw_output"]
    assert f"path={_PY_FILE} status=clean_base_leftover_floor_match" in (
        payload["raw_output"]
    )
    assert _leftover_keys(payload["values"])[
        "dev_verify_declared_test_base_leftover_judged"
    ] == 1.0


# --- with the rule off: the bytes from before the rule ----------------------


def _two_files_box() -> Box:
    other = "tests/test_other.py"
    return Box(
        paths=(_PY_FILE, other),
        suites={"candidate": (0, _PYTEST_PASS, ""),
                "baseline": (0, _PYTEST_PASS, "")},
        focused={
            ("candidate", _PY_FILE): [_py(3, rc=125)],
            ("baseline", _PY_FILE): [_py(2, rc=125)],
            ("candidate", other): [_py(3, rc=125)],
            ("baseline", other): [_py(2, rc=125)],
        },
    )


def _leftover_scenarios() -> dict[str, tuple[Callable[[], Box], dict]]:
    """Return ``name -> (box factory, parameters)``: leftover-verdict plays.

    Each is a run the rule would act on (or look at) when it is on.
    """

    scenarios: dict[str, tuple[Callable[[], Box], dict]] = {}
    for lane in sorted(_LANES):
        scenarios[f"lane_{lane}"] = (
            lambda lane=lane: _lane_box(
                lane, [_passing(lane, 3, rc=125)], [_passing(lane, 2, rc=125)],
            )[0],
            _lane_box(lane, [], [])[1],
        )
    scenarios["pytest_base_valid"] = (
        lambda: _python_box([_py(3, rc=125)], [_py(2)]),
        _parameters("python", _PY_FILE),
    )
    scenarios["pytest_base_absent"] = (
        lambda: _python_box([_py(3, rc=125)], None, state="absent"),
        _parameters("python", _PY_FILE),
    )
    scenarios["pytest_accepted_predecessor"] = (
        lambda: _python_box([_py(3, rc=125)], [_py(2, rc=125)]),
        _accepted_parameters(),
    )
    scenarios["pytest_two_files"] = (
        _two_files_box,
        _parameters("python", _PY_FILE, "tests/test_other.py"),
    )
    return scenarios


@pytest.mark.parametrize(
    "name", sorted(json.loads(BEFORE_THE_RULE.read_text())),
)
def test_with_the_rule_off_leftover_plays_keep_their_bytes_from_before_the_rule(
    monkeypatch, clean_base, name,
):
    """Payload, records, counts and calls as recorded before the rule."""

    monkeypatch.setattr(runner, "_BASE_LEFTOVER_RULE_ENABLED", False)
    expected = json.loads(BEFORE_THE_RULE.read_text())[name]
    factory, parameters = _leftover_scenarios()[name]
    box = factory()

    rc, payload, supervisor = _run_supervised(
        monkeypatch, box, json.loads(json.dumps(parameters)),
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == expected["rc"]
    assert [list(call) for call in box.calls] == expected["calls"]
    assert json.dumps(payload, sort_keys=True) == json.dumps(
        expected["payload"], sort_keys=True,
    )
    assert supervisor.blocks == []


def test_the_before_the_rule_fixture_covers_every_scenario():
    assert sorted(json.loads(BEFORE_THE_RULE.read_text())) == sorted(
        _leftover_scenarios()
    )


# --- a gate deadline that ends during one of the rule's base plays ----------


def _deadline_ends_during_base_play(
    monkeypatch, ending_play: int, parameters: dict, route=None,
) -> tuple[int, dict, Box]:
    # The supervisor ends the clean-base play at the gate's deadline (124).
    base = [_py(2, rc=125)] * (ending_play - 1) + [(124, "", "")]
    box = _python_box([_py(3, rc=125)], base)
    box.route = route
    supervisor = Supervisor(box, {"candidate": [_census(4)],
                                  "baseline": [_census(4)]})
    _clocked(monkeypatch, supervisor, lambda container, command: (
        1000.0 if container == "baseline" and _is_play(box, command, _PY_FILE)
        and _plays(box, "baseline", _PY_FILE) == ending_play else 0.0
    ))
    rc, payload = _run_with_timeout(parameters, 600.0)
    return rc, payload, box


@pytest.mark.parametrize("ending_play", [1, 2])
def test_a_deadline_that_ends_during_a_rule_base_play_ends_the_gate_as_a_timeout(
    monkeypatch, clean_base, rule_on, ending_play,
):
    # Nothing after the play needs the deadline inside the file's probe, so
    # the rule refuses the cut-off play and the file stays the candidate's
    # failure; the gate's own last deadline check then ends it as a timeout.
    rc, payload, box = _deadline_ends_during_base_play(
        monkeypatch, ending_play, _parameters("python", _PY_FILE),
    )

    assert rc == 124, payload["raw_output"]
    values = payload["values"]
    assert values["returncode"] == 124.0
    assert values["dev_verify_declared_test_files_failed"] == 1.0
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0
    assert "dev_verify_declared_probe_unavailable" not in values
    # Not flagged unavailable: booked as a development-verifier failure the
    # model is asked to retry, with the gate's status the timeout's.
    assert not _unavailable(values)
    assert _retriable(values)
    assert _leftover_keys(values) == {
        "dev_verify_declared_test_base_leftover_plays": 1.0,
        "dev_verify_declared_test_base_leftover_refused": 1.0,
        "dev_verify_declared_test_base_leftover_base_plays": float(ending_play),
        "dev_verify_declared_test_base_leftover_refused_base_cut_off": 1.0,
    }
    raw = payload["raw_output"]
    assert f"path={_PY_FILE} status=structurally_invalid" in raw
    assert "refusal=base_cut_off " in _record(raw, _PY_FILE)
    assert "[crucible runner deadline]" in raw
    assert _plays(box, "baseline", _PY_FILE) == ending_play


def test_a_deadline_that_ends_during_a_rule_base_play_propagates_from_the_residue_step(
    monkeypatch, clean_base, rule_on,
):
    # With paths the gate creates on the clean base, their removal after the
    # play needs the deadline: the deadline exception propagates through the
    # file's handler and the probes end as a timeout, as for any clean-base
    # play the deadline ends.
    created = ("coverage",)

    def route(_container_id: str, command: str) -> Answer | None:
        if command in (
            runner._gate_created_probe_script(created),
            runner._gate_created_removal_script(created),
        ):
            return 0, "absent\n", ""
        return None

    parameters = _parameters("python", _PY_FILE)
    parameters["deepswe_metadata"][runner.GATE_CREATED_PATHS_KEY] = (
        runner.gate_created_paths_evidence(created)
    )

    rc, payload, box = _deadline_ends_during_base_play(
        monkeypatch, 1, parameters, route=route,
    )

    assert rc == 124, payload["raw_output"]
    values = payload["values"]
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert values["dev_verify_declared_probe_unavailable"] == 1.0
    assert _unavailable(values)
    assert not _retriable(values)
    assert not _leftover_keys(values)
    raw = payload["raw_output"]
    assert "status=timeout" in raw
    assert "base_leftovers=" not in raw
    assert _plays(box, "baseline", _PY_FILE) == 1


def test_a_deadline_that_ends_during_a_rule_base_play_propagates_from_a_later_file(
    monkeypatch, clean_base, rule_on,
):
    # The rule's plays are bounded against the time left, not against the
    # steps after them: when another declared file follows the cut-off play,
    # its own play needs the deadline, the deadline exception propagates
    # through the file's handler and the probes end as a timeout.
    other = "tests/test_other.py"
    box = _two_files_box()
    box.focused[("baseline", _PY_FILE)] = [(124, "", "")]
    supervisor = Supervisor(box, {"candidate": [_census(4)],
                                  "baseline": [_census(4)]})
    _clocked(monkeypatch, supervisor, lambda container, command: (
        1000.0 if container == "baseline" and _is_play(box, command, _PY_FILE)
        else 0.0
    ))

    rc, payload = _run_with_timeout(
        _parameters("python", _PY_FILE, other), 600.0,
    )

    assert rc == 124, payload["raw_output"]
    values = payload["values"]
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert values["dev_verify_declared_probe_unavailable"] == 1.0
    assert _unavailable(values)
    assert not _retriable(values)
    assert not _leftover_keys(values)
    raw = payload["raw_output"]
    assert "status=timeout" in raw
    assert "base_leftovers=" not in raw
    assert _plays(box, "baseline", _PY_FILE) == 1
    assert _plays(box, "candidate", other) == 0


# --- helpers for a clocked gate ----------------------------------------------


def _clocked(monkeypatch, answer: Callable[..., Answer], advance):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock.now)

    def contained(container_id, command, *, timeout, cleanup_timeout):
        assert timeout > 0 and cleanup_timeout > 0
        result = answer(container_id, command)
        clock.now += advance(container_id, command)
        return result

    monkeypatch.setattr(runner, "run_contained_docker_exec", contained)


def _run_with_timeout(parameters: dict, seconds: float) -> tuple[int, dict]:
    parameters["runner_timeout_s"] = seconds
    stdout = io.StringIO()
    rc = runner.main(
        stdin=io.StringIO(json.dumps({"parameters": parameters})),
        stdout=stdout,
    )
    return rc, json.loads(stdout.getvalue())


# --- an ava-tap declared file holding a to-do ---------------------------------


def test_an_ava_leftover_play_with_a_todo_is_judged_on_the_counted_base(
    monkeypatch, clean_base, rule_on,
):
    box, parameters, path = _lane_box(
        "ava-tap", [_ava_todo(2, 1, rc=125)], [_ava_todo(2, 1, rc=125)],
    )

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, parameters,
        {"candidate": [_census(4)], "baseline": [_census(4), _census(3)]},
    )

    assert rc == 0, payload["raw_output"]
    values = payload["values"]
    assert values["dev_verify_declared_test_base_leftover_judged"] == 1.0
    raw = payload["raw_output"]
    assert f"path={path} status=clean_base_leftover_floor_match" in raw
    record = _record(raw, path)
    assert "base_leftovers=judged refusal=none" in record
    assert "floor_tests_run=3 " in record
    (entry,) = payload["declared_verification_reference"]["outcomes"]
    assert entry["outcome"]["returncode"] == 0
    assert entry["outcome"]["tests_run"] == 3


def test_an_ava_leftover_play_with_a_passing_test_turned_todo_is_refused(
    monkeypatch, clean_base, rule_on,
):
    box, parameters, path = _lane_box(
        "ava-tap", [_ava_todo(1, 2, rc=125)], [_ava_todo(2, 1, rc=125)],
    )

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, parameters,
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    assert _leftover_keys(payload["values"])[
        "dev_verify_declared_test_base_leftover_refused_floor_not_met"
    ] == 1.0
    assert "refusal=floor_not_met" in _record(payload["raw_output"], path)


def test_the_same_base_plays_under_the_node_kind_have_no_count(
    monkeypatch, clean_base, rule_on,
):
    box, parameters, path = _lane_box(
        "node-tap",
        [_passing("node-tap", 2, rc=125)],
        [_ava_todo(2, 1, rc=125)],
    )

    rc, payload, _supervisor = _run_supervised(
        monkeypatch, box, parameters,
        {"candidate": [_census(4)], "baseline": [_census(4)]},
    )

    assert rc == 2
    assert _leftover_keys(payload["values"])[
        "dev_verify_declared_test_base_leftover_refused_base_no_count"
    ] == 1.0
    assert "refusal=base_no_count" in _record(payload["raw_output"], path)
