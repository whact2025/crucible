# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A declared existing test file whose clean base gives no usable play.

The declared-file probe plays each declared existing test file on the clean
base and compares the candidate's play with it.  A clean-base fact that
leaves the file without a usable comparison is never booked against the
candidate: the file is booked unavailable, the gate reports it with a
status line that names the clean base, and the gate carries the runner's
unavailable flags, so no model retry is spent on it.  A clean-base play the
parse finds invalid is played once more; a valid second play is compared as
usual, and otherwise the candidate's valid play is judged against the floor
of the invalid plays' parsed counts, with a typed record of both plays.  A
candidate-side invalid play stays the candidate's.  Runs in which every clean-base play is
valid are byte-identical to the runner before this rule (the golden fixture
was recorded from it).  Hermetic: every contained command is answered by a
scripted container.  All names are made up.
"""

from __future__ import annotations

import hashlib
import io
import json
import shlex
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest

from crucible.common.runners.declared_verification import (
    accepted_verification_reference_payload,
)
from crucible.common.runners.flaky_replay import (
    FLAKY_BASE_EVIDENCE_OUTPUT_KEY,
    FLAKY_BASE_EVIDENCE_REQUEST_KEY,
    build_request,
    parse_record,
)
from crucible.products.deepswe.runners import deepswe_dev_verify as runner
from crucible.products.deepswe.runners import dev_verify_outcome as outcome
from crucible.workflows import _build_verify as build_verify
from crucible.workflows import tier

FIXTURE = (
    Path(__file__).parent / "fixtures"
    / "deepswe_declared_clean_base_valid_unchanged.json"
)

_IMAGE = "registry.test/image@sha256:" + "a" * 64
_BASE_COMMIT = "b" * 40
_PY_FILE = "tests/test_declared.py"
_PY_OTHER = "tests/test_other.py"
_MOCHA_FILE = "tests/runner_tests.js"
_JEST_FILE = "src/widget.test.js"
_RUST_FILE = "crates/engine/tests/contract.rs"
_LIB0_FILE = "tests/y-widget.tests.js"
_GO_FILE = "widget.go"

_PYTEST_PASS = "1 passed in 0.10s"
_PYTEST_FAILURE = (
    "================ short test summary info ================\n"
    "FAILED tests/test_api.py::test_contract - AssertionError: expected value\n"
    "================ 1 failed in 0.10s ================\n"
)
_MOCHA_SUITE = "cd /app && npx mocha tests/core_tests.js"
_JEST_SUITE = "cd /app && npx jest"
_JS_SUITE = "cd /app && npm run build --if-present && npm test --silent"
_LIBTEST_PASS = (
    "running 1 test\n"
    "test visible ... ok\n"
    "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured\n"
)
_GO_PASS = "".join(
    json.dumps({"Action": action, "Package": "example.test/widget",
                **({"Test": "TestOld"} if test else {})}) + "\n"
    for action, test in (("run", True), ("pass", True), ("pass", False))
)
_CLEAN_BASE_NOTE = "the clean base (the unchanged checkout, not your change)"
_NEW_KEYS = (
    "dev_verify_declared_test_baseline_files_unusable",
    "dev_verify_declared_test_baseline_second_plays",
    "dev_verify_declared_test_baseline_second_plays_valid",
    "dev_verify_declared_test_baseline_second_plays_skipped_deadline",
    "dev_verify_declared_test_baseline_floor_judged",
    "dev_verify_declared_test_baseline_files_unavailable",
)


def _lib0_frame(module: str) -> str:
    return (
        f"[1/1] {module}: iterators\n"
        "Success: iterators in 1.2ms\n"
        'repeat: npm run test -- --filter "\\[1/" \n'
        "\nAll tests successful! in 9ms\n"
    )


# --- the scripted container -------------------------------------------------


Answer = tuple[int, str, str]


class Box:
    """Answer the commands of one gate run on two containers.

    ``focused`` maps ``(container, declared path)`` to the answers of that
    file's focused plays, in order (the last one repeats).  ``states`` maps
    ``(container, path)`` to the path-state answer (``safe`` by default, an
    int for a refusal status, or an exception to raise).  ``suites`` maps a
    container to the answer of every other test command.  ``route`` answers
    a command first when it returns an answer.
    """

    def __init__(
        self,
        *,
        paths: tuple[str, ...],
        suites: dict[str, Answer],
        focused: dict[tuple[str, str], list[Answer]] | None = None,
        states: dict[tuple[str, str], object] | None = None,
        workdir: str = "/app",
        route: Callable[[str, str], Answer | None] | None = None,
    ) -> None:
        self.paths = paths
        self.suites = suites
        self.focused = {key: list(value) for key, value in (focused or {}).items()}
        self.states = states or {}
        self.workdir = workdir
        self.route = route
        self.calls: list[tuple[str, str]] = []

    def focused_calls(self, container_id: str, path: str) -> int:
        return sum(
            1 for container, kind in self.kinds()
            if container == container_id and kind == f"focused:{path}"
        )

    def kinds(self) -> list[tuple[str, str]]:
        return [(container, self.kind(command)) for container, command in self.calls]

    def kind(self, command: str) -> str:
        if "readlink -f" in command:
            return "state"
        if "Cargo.toml" in command or "package.json" in command:
            return "lookup"
        for path in self.paths:
            target = PurePosixPath(path)
            if path in command or (
                target.suffix == ".rs"
                and f"--test {target.stem} " in command
            ):
                return f"focused:{path}"
        return "suite"

    def __call__(self, container_id, command, **_kwargs):
        self.calls.append((container_id, command))
        if self.route is not None:
            answer = self.route(container_id, command)
            if answer is not None:
                return answer
        kind = self.kind(command)
        if kind == "state":
            absolute = shlex.split(command.split(";", 1)[0].partition("=")[2])[0]
            path = PurePosixPath(absolute).relative_to("/app").as_posix()
            state = self.states.get((container_id, path), "safe")
            if isinstance(state, BaseException):
                raise state
            if isinstance(state, int):
                return state, "", "refused"
            return 0, f"{state}\n", ""
        if kind == "lookup":
            return 0, f"{self.workdir}\n", ""
        if kind.startswith("focused:"):
            answers = self.focused[(container_id, kind.partition(":")[2])]
            return answers.pop(0) if len(answers) > 1 else answers[0]
        return self.suites[container_id]


def _metadata(language: str, **extra) -> dict:
    return {
        "container_id": "candidate",
        "baseline_container_id": "baseline",
        "language": language,
        "image_digest": _IMAGE,
        "base_commit": _BASE_COMMIT,
        **extra,
    }


def _surface(*paths: str) -> dict:
    return {
        "schema_version": "crucible.declared-verification-surface.v1",
        "slices": [{
            "slice_id": "declared-tests",
            "files_in_scope": [],
            "creates_paths": list(paths),
        }],
    }


def _parameters(language: str, *paths: str, **metadata) -> dict:
    return {
        "role": "dev_verify",
        "deepswe_metadata": _metadata(language, **metadata),
        "declared_verification_surface": _surface(*paths),
    }


def _python_box(
    candidate: list[Answer], base: list[Answer] | None, *, state: object = "safe",
) -> Box:
    focused = {("candidate", _PY_FILE): candidate}
    if base is not None:
        focused[("baseline", _PY_FILE)] = base
    return Box(
        paths=(_PY_FILE,),
        suites={"candidate": (0, _PYTEST_PASS, ""), "baseline": (0, _PYTEST_PASS, "")},
        focused=focused,
        states={("baseline", _PY_FILE): state},
    )


def _python_command(test_file: str = _PY_FILE) -> str:
    return runner._declared_test_probe_command(
        "candidate", test_file, language="python", parser_kind="pytest",
        metadata={}, parameters={},
    )


def _python_reference(output: str, *, command: str | None = None) -> dict:
    command = command if command is not None else _python_command()
    parsed = outcome.parse_test_outcome(
        language="python", command=command, actual_returncode=0,
        stdout=output, stderr="", parser_hint="pytest",
    )
    return accepted_verification_reference_payload(
        predecessor_surface=_surface(_PY_FILE),
        language="python",
        parser_kind="pytest",
        outcomes=((
            _PY_FILE,
            hashlib.sha256(command.encode("utf-8")).hexdigest(),
            parsed.to_payload(),
        ),),
    )


@pytest.fixture
def clean_base(monkeypatch, tmp_path):
    cache = tmp_path / "cache"
    cache.mkdir(mode=0o700)
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(cache))
    monkeypatch.setattr(
        runner, "_probe_clean_baseline_container", lambda _b, **_k: "",
    )
    # A fixed clock: no duration in the payload depends on the host.
    monkeypatch.setattr(runner.time, "monotonic", lambda: 1000.0)
    return cache


def _run(monkeypatch, box: Box, parameters: dict) -> tuple[int, dict]:
    monkeypatch.setattr(runner, "_run_docker_exec", box)
    stdout = io.StringIO()
    rc = runner.main(
        stdin=io.StringIO(json.dumps({"parameters": parameters})),
        stdout=stdout,
    )
    return rc, json.loads(stdout.getvalue())


def _unavailable(values: dict) -> bool:
    return build_verify._dev_verify_evidence_unavailable(
        SimpleNamespace(values=values)
    )


def _retriable(values: dict) -> bool:
    return tier._is_model_retriable_build_failure(SimpleNamespace(
        classification="dev_verify_failed",
        dev_verify=SimpleNamespace(values=values),
    ))


# --- the golden runs: every clean-base play valid ---------------------------


def _scenarios() -> dict[str, tuple[Box, dict, int]]:
    """Return ``name -> (box, parameters, runs)``; the last run is kept."""

    python_suites = {
        "candidate": (0, _PYTEST_PASS, ""), "baseline": (0, _PYTEST_PASS, ""),
    }
    scenarios: dict[str, tuple[Box, dict, int]] = {}
    for name, candidate, base in (
        ("python_pass", (0, _PYTEST_PASS, ""), (0, _PYTEST_PASS, "")),
        ("python_preexisting_only",
         (1, _PYTEST_FAILURE, ""), (1, _PYTEST_FAILURE, "")),
        ("python_regressed", (1, _PYTEST_FAILURE, ""), (0, _PYTEST_PASS, "")),
    ):
        scenarios[name] = (
            Box(paths=(_PY_FILE,), suites=python_suites, focused={
                ("candidate", _PY_FILE): [candidate],
                ("baseline", _PY_FILE): [base],
            }),
            _parameters("python", _PY_FILE),
            1,
        )
    scenarios["python_base_absent"] = (
        Box(paths=(_PY_FILE,), suites=python_suites,
            focused={("candidate", _PY_FILE): [(0, _PYTEST_PASS, "")]},
            states={("baseline", _PY_FILE): "absent"}),
        _parameters("python", _PY_FILE),
        1,
    )
    accepted = _parameters("python", _PY_FILE)
    accepted["accepted_declared_verification_reference"] = (
        _python_reference(_PYTEST_PASS)
    )
    scenarios["python_accepted_predecessor"] = (
        Box(paths=(_PY_FILE,), suites=python_suites,
            focused={("candidate", _PY_FILE): [(0, _PYTEST_PASS, "")]}),
        accepted,
        1,
    )
    mocha_suite = (0, "  5 passing (2s)\n", "")
    scenarios["mocha_cache_hit"] = (
        Box(paths=(_MOCHA_FILE,),
            suites={"candidate": mocha_suite, "baseline": mocha_suite},
            focused={
                ("candidate", _MOCHA_FILE): [(0, "  3 passing (20ms)\n", "")],
                ("baseline", _MOCHA_FILE): [(0, "  3 passing (20ms)\n", "")],
            }),
        _parameters("javascript", _MOCHA_FILE,
                    task_id="generic-unprofiled-task",
                    dev_verify_command=_MOCHA_SUITE),
        2,
    )
    jest_out = (0, "", "Tests:       2 passed, 2 total\n")
    scenarios["jest_pass"] = (
        Box(paths=(_JEST_FILE,),
            suites={"candidate": jest_out, "baseline": jest_out},
            focused={("candidate", _JEST_FILE): [jest_out],
                     ("baseline", _JEST_FILE): [jest_out]}),
        _parameters("javascript", _JEST_FILE,
                    task_id="generic-unprofiled-task",
                    dev_verify_command=_JEST_SUITE),
        1,
    )
    rust_out = (0, _LIBTEST_PASS, "")
    scenarios["rust_target"] = (
        Box(paths=(_RUST_FILE,),
            suites={"candidate": rust_out, "baseline": rust_out},
            focused={("candidate", _RUST_FILE): [rust_out],
                     ("baseline", _RUST_FILE): [rust_out]},
            workdir="/app/crates/engine"),
        _parameters("rust", _RUST_FILE),
        1,
    )

    def lib0_route(_container_id: str, command: str) -> Answer | None:
        if "--input-type=module" in command:
            return 0, _lib0_frame(_LIB0_FILE), ""
        return None

    lib0_suite = (0, _lib0_frame("map"), "")
    scenarios["lib0_harness"] = (
        Box(paths=(_LIB0_FILE,),
            suites={"candidate": lib0_suite, "baseline": lib0_suite},
            route=lib0_route),
        _parameters("javascript", _LIB0_FILE,
                    task_id="generic-unprofiled-task",
                    dev_verify_command=_JS_SUITE),
        1,
    )
    go_out = (0, _GO_PASS, "")
    scenarios["go_declared_surface"] = (
        Box(paths=(_GO_FILE,),
            suites={"candidate": go_out, "baseline": go_out}),
        _parameters("go", _GO_FILE),
        1,
    )
    return scenarios


def _observe(monkeypatch, name: str) -> dict:
    box, parameters, runs = _scenarios()[name]
    for _ in range(runs):
        box.calls.clear()
        rc, payload = _run(monkeypatch, box, parameters)
    return {
        "rc": rc,
        "calls": [list(call) for call in box.calls],
        "payload": payload,
    }


@pytest.mark.parametrize("name", sorted(json.loads(FIXTURE.read_text())))
def test_runs_with_every_clean_base_play_valid_are_byte_identical(
    monkeypatch, clean_base, name,
):
    """Recorded from the runner before the clean-base rule existed."""

    expected = json.loads(FIXTURE.read_text())[name]
    observed = _observe(monkeypatch, name)

    assert observed["rc"] == expected["rc"]
    assert observed["calls"] == expected["calls"]
    assert json.dumps(observed["payload"], sort_keys=True) == json.dumps(
        expected["payload"], sort_keys=True,
    )
    assert not set(_NEW_KEYS) & set(observed["payload"]["values"])
    assert "clean_base" not in observed["payload"]["raw_output"]


def test_the_golden_fixture_covers_every_scenario():
    assert sorted(json.loads(FIXTURE.read_text())) == sorted(_scenarios())


# --- an invalid clean-base play of a declared existing file -----------------


def _tap_node(count: int) -> str:
    body = "".join(
        f"# Subtest: case {index}\n"
        f"ok {index} - case {index}\n"
        "  ---\n"
        "  duration_ms: 1.0\n"
        "  type: 'test'\n"
        "  ...\n"
        for index in range(1, count + 1)
    )
    return (
        f"TAP version 13\n{body}1..{count}\n# tests {count}\n# suites 0\n"
        f"# pass {count}\n# fail 0\n# cancelled 0\n# skipped 0\n# todo 0\n"
        "# duration_ms 5.0\n"
    )


def _tap_ava(count: int) -> str:
    body = "".join(
        f"ok {index} - case {index}\n" for index in range(1, count + 1)
    )
    return (
        f"TAP version 13\n{body}\n1..{count}\n# tests {count}\n"
        f"# pass {count}\n# fail 0\n"
    )


def _lib0_count(count: int) -> str:
    body = "".join(
        f"[{index}/{count}] {_LIB0_FILE}: case{index}\n"
        f"Success: case{index} in 1.2ms\n"
        f'repeat: npm run test -- --filter "\\[{index}/" \n'
        for index in range(1, count + 1)
    )
    return body + "\nAll tests successful! in 9ms\n"


def _jest_count(count: int) -> tuple[str, str]:
    return "", f"Tests:       {count} passed, {count} total\n"


# lane -> (language, path, metadata, work directory, passing output of n
# tests as (stdout, stderr)).
_JS = {"task_id": "generic-unprofiled-task"}
_LANES: dict[str, tuple[str, str, dict, str, Callable[[int], tuple[str, str]]]] = {
    "pytest": ("python", _PY_FILE, {}, "/app",
               lambda n: (f"{n} passed in 0.10s", "")),
    "mocha": ("javascript", _MOCHA_FILE,
              {**_JS, "dev_verify_command": _MOCHA_SUITE}, "/app",
              lambda n: (f"  {n} passing (1s)\n", "")),
    "jest": ("javascript", _JEST_FILE,
             {**_JS, "dev_verify_command": _JEST_SUITE}, "/app", _jest_count),
    "vitest": ("javascript", "src/widget.spec.js",
               {**_JS, "dev_verify_command": "cd /app && npx vitest run"},
               "/app", lambda n: (f" Tests  {n} passed ({n})\n", "")),
    "node-tap": ("javascript", "test/widget.test.js",
                 {**_JS,
                  "dev_verify_command": "cd /app && node --test --test-reporter=tap"},
                 "/app", lambda n: (_tap_node(n), "")),
    "ava-tap": ("javascript", "test/widget.test.js",
                {**_JS, "dev_verify_command": "cd /app && npx ava --tap"},
                "/app", lambda n: (_tap_ava(n), "")),
    "typescript-jest": ("typescript", "src/widget.test.ts",
                        {**_JS, "dev_verify_command": _JEST_SUITE}, "/app",
                        _jest_count),
    "lib0": ("javascript", _LIB0_FILE,
             {**_JS, "dev_verify_command": _JS_SUITE}, "/app",
             lambda n: (_lib0_count(n), "")),
    "rust-libtest": ("rust", _RUST_FILE, {}, "/app/crates/engine",
                     lambda n: (
                         f"running {n} tests\n"
                         + "".join(f"test case{i} ... ok\n" for i in range(n))
                         + f"test result: ok. {n} passed; 0 failed; 0 ignored; "
                         "0 measured\n",
                         "",
                     )),
}
_KILLED: Answer = (125, "", "killed")


def _lane_box(
    lane: str, candidate: list[Answer], base: list[Answer],
) -> tuple[Box, dict, str]:
    """Return the scripted gate of one lane, its parameters and its path."""

    language, path, metadata, workdir, output = _LANES[lane]
    suite_out = output(5)
    suite = (0, *suite_out)
    focused = {("candidate", path): candidate, ("baseline", path): base}
    route = None
    if lane == "lib0":
        harness = shlex.quote(runner._LIB0_FILE_HARNESS)

        def route(container_id: str, command: str) -> Answer | None:
            if "--input-type=module" not in command:
                return None
            if harness not in command:
                return 0, "", ""  # the export check: a test module
            answers = focused[(container_id, path)]
            return answers.pop(0) if len(answers) > 1 else answers[0]

    box = Box(
        paths=(path,),
        suites={"candidate": suite, "baseline": suite},
        focused=focused,
        workdir=workdir,
        route=route,
    )
    return box, _parameters(language, path, **metadata), path


def _is_play(box: Box, command: str, path: str) -> bool:
    """A focused play of the file, not the lib0 route's export check."""

    if shlex.quote(runner._LIB0_FILE_HARNESS) in command:
        return True
    return (
        box.kind(command) == f"focused:{path}"
        and shlex.quote(runner._LIB0_EXPORT_CHECK) not in command
    )


def _plays(box: Box, container_id: str, path: str) -> int:
    return sum(
        1 for container, command in box.calls
        if container == container_id and _is_play(box, command, path)
    )


def _passing(lane: str, count: int, rc: int = 0) -> Answer:
    return (rc, *_LANES[lane][4](count))


def _record(raw: str, path: str) -> str:
    lines = [
        line for line in raw.splitlines()
        if line.startswith(f"path={path} clean_base=unusable ")
    ]
    assert len(lines) == 1, raw
    return lines[0]


def _cache_entries(cache: Path, box: Box, path: str) -> list[Path]:
    return [
        entry for entry in cache.glob("*.json")
        if _is_play(box, json.loads(entry.read_text())["identity"]["command"], path)
    ]


@pytest.mark.parametrize("lane", sorted(_LANES))
def test_a_valid_second_clean_base_play_gives_the_normal_comparison(
    monkeypatch, clean_base, lane,
):
    box, parameters, path = _lane_box(
        lane,
        [_passing(lane, 2)],
        [_passing(lane, 2, rc=125), _passing(lane, 2)],
    )

    rc, payload = _run(monkeypatch, box, parameters)

    assert rc == 0, payload["raw_output"]
    values = payload["values"]
    assert values["dev_verify_declared_test_files_passed"] == 1.0
    assert values["dev_verify_declared_test_baseline_files_unusable"] == 1.0
    assert values["dev_verify_declared_test_baseline_second_plays"] == 1.0
    assert values["dev_verify_declared_test_baseline_second_plays_valid"] == 1.0
    assert "dev_verify_declared_test_baseline_floor_judged" not in values
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0
    raw = payload["raw_output"]
    assert f"path={path} status=baseline_match" in raw
    assert "baseline=unusable comparison=baseline_match" in raw
    record = _record(raw, path)
    assert "first_play=supervisor_descendants first_rc=125" in record
    assert "second_play=valid second_rc=0" in record
    assert "judged=second_play_comparison unavailable_kind=none" in record
    assert (
        f"path={path} note=the clean base's first play of this file (the "
        "unchanged checkout, not your change) was invalid; its second play "
        "was valid"
    ) in raw
    assert _plays(box, "baseline", path) == 2
    # The valid second play is cached under the file's identity, so a later
    # gate never enters this path.
    assert len(_cache_entries(clean_base, box, path)) == 1


@pytest.mark.parametrize("lane", sorted(_LANES))
def test_two_invalid_clean_base_plays_judge_the_candidate_on_the_floor(
    monkeypatch, clean_base, lane,
):
    box, parameters, path = _lane_box(
        lane,
        [_passing(lane, 3)],
        [_passing(lane, 2, rc=125)],
    )

    rc, payload = _run(monkeypatch, box, parameters)

    assert rc == 0, payload["raw_output"]
    values = payload["values"]
    assert values["dev_verify_declared_test_files_passed"] == 1.0
    assert values["dev_verify_declared_test_baseline_files_unusable"] == 1.0
    assert values["dev_verify_declared_test_baseline_second_plays"] == 1.0
    assert values["dev_verify_declared_test_baseline_floor_judged"] == 1.0
    assert "dev_verify_declared_test_baseline_second_plays_valid" not in values
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0
    assert not _unavailable(values)
    raw = payload["raw_output"]
    assert f"path={path} status=clean_base_floor_match" in raw
    record = _record(raw, path)
    assert "second_play=supervisor_descendants second_rc=125" in record
    assert "floor_tests_run=2 " in record
    assert "judged=candidate_against_floor" in record
    assert "it ran 3 tests with no failure, at least the 2" in raw
    assert _plays(box, "baseline", path) == 2
    assert not _cache_entries(clean_base, box, path)


@pytest.mark.parametrize("lane", sorted(_LANES))
def test_a_candidate_below_the_floor_count_stays_the_candidates(
    monkeypatch, clean_base, lane,
):
    box, parameters, path = _lane_box(
        lane,
        [_passing(lane, 1)],
        [_passing(lane, 2, rc=125)],
    )

    rc, payload = _run(monkeypatch, box, parameters)

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_files_structural_failures"] == 1.0
    assert values["dev_verify_declared_test_baseline_floor_judged"] == 1.0
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0
    assert not _unavailable(values)
    assert _retriable(values)
    raw = payload["raw_output"]
    assert f"path={path} status=structurally_invalid" in raw
    assert (
        "your play ran 1 tests, fewer than the 2 the clean base's plays ran"
    ) in raw
    assert _CLEAN_BASE_NOTE in raw


@pytest.mark.parametrize("lane", sorted(_LANES))
def test_clean_base_plays_without_a_count_leave_the_file_unavailable(
    monkeypatch, clean_base, lane,
):
    box, parameters, path = _lane_box(lane, [_passing(lane, 2)], [_KILLED])

    rc, payload = _run(monkeypatch, box, parameters)

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_files_unusable"] == 1.0
    assert values["dev_verify_declared_test_baseline_second_plays"] == 1.0
    assert values["dev_verify_declared_test_baseline_files_unavailable"] == 1.0
    assert "dev_verify_declared_test_baseline_floor_judged" not in values
    assert values["dev_verify_declared_probe_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert _unavailable(values)
    assert not _retriable(values)
    raw = payload["raw_output"]
    record = _record(raw, path)
    assert "first_play=supervisor_descendants first_rc=125 first_tests_run=none" in record
    assert "second_play=supervisor_descendants second_rc=125 second_tests_run=none" in record
    assert "floor_tests_run=none floor_non_passing=none" in record
    assert "judged=unavailable unavailable_kind=no_base_count" in record
    status = f"path={path} status=clean_base_unavailable kind=no_base_count"
    assert status in raw
    assert raw.index(record) < raw.index(status)
    assert _CLEAN_BASE_NOTE in raw
    assert "status=runner_error" not in raw
    assert _plays(box, "baseline", path) == 2


@pytest.mark.parametrize("rule_on", [False, True])
@pytest.mark.parametrize("lane", sorted(_LANES))
def test_a_candidate_side_invalid_play_without_an_attested_census_is_not_judged(
    monkeypatch, clean_base, lane, rule_on,
):
    # Without the supervisor's census (the rule off, or no census recorded)
    # the candidate's leftover-verdict play is never judged on the base.
    monkeypatch.setattr(runner, "_BASE_LEFTOVER_RULE_ENABLED", rule_on)
    box, parameters, path = _lane_box(
        lane, [_passing(lane, 2, rc=125)], [_passing(lane, 2)],
    )

    rc, payload = _run(monkeypatch, box, parameters)

    assert rc == 2
    values = payload["values"]
    assert not _unavailable(values)
    assert _retriable(values)
    assert f"path={path} status=structurally_invalid" in payload["raw_output"]
    assert "baseline=unavailable" in payload["raw_output"]
    assert _plays(box, "baseline", path) == 0
    assert not set(_NEW_KEYS) & set(values)


@pytest.mark.parametrize("lane", sorted(_LANES))
def test_a_deadline_that_ends_during_the_second_play_is_a_timeout(
    monkeypatch, clean_base, lane,
):
    # The second play of the last declared file is cut off as the gate's
    # deadline runs out: never the candidate's failure, never a floor.
    box, parameters, path = _lane_box(
        lane, [_passing(lane, 2)], [_passing(lane, 2, rc=125)],
    )
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock.now)

    def contained(container_id, command, *, timeout, cleanup_timeout):
        assert timeout > 0 and cleanup_timeout > 0
        answer = box(container_id, command)
        if _is_play(box, command, path) and container_id == "baseline" and (
            _plays(box, "baseline", path) == 2
        ):
            clock.now += 1000.0
            return 124, answer[1], answer[2]
        return answer

    monkeypatch.setattr(runner, "run_contained_docker_exec", contained)
    parameters["runner_timeout_s"] = 600.0
    stdout = io.StringIO()
    rc = runner.main(
        stdin=io.StringIO(json.dumps({"parameters": parameters})),
        stdout=stdout,
    )
    payload = json.loads(stdout.getvalue())

    assert rc == 124, payload["raw_output"]
    values = payload["values"]
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert values["dev_verify_declared_probe_unavailable"] == 1.0
    assert _unavailable(values)
    assert not _retriable(values)
    assert "status=runner_error" not in payload["raw_output"]
    assert "clean_base_floor_match" not in payload["raw_output"]


def _py(count: int, rc: int = 0, extra: str = "") -> Answer:
    return rc, f"{count} passed{extra} in 0.10s", ""


def _mocha_params(**extra) -> dict:
    return _parameters(
        "javascript", _MOCHA_FILE, task_id="generic-unprofiled-task",
        dev_verify_command=_MOCHA_SUITE, **extra,
    )


def test_a_candidate_with_more_skipped_tests_than_the_floor_fails(
    monkeypatch, clean_base,
):
    box = Box(
        paths=(_MOCHA_FILE,),
        suites={"candidate": (0, "  5 passing (2s)\n", ""),
                "baseline": (0, "  5 passing (2s)\n", "")},
        focused={
            ("candidate", _MOCHA_FILE): [
                (0, "  2 passing (1s)\n  3 pending\n", ""),
            ],
            ("baseline", _MOCHA_FILE): [(125, "  2 passing (1s)\n", "")],
        },
    )

    rc, payload = _run(monkeypatch, box, _mocha_params())

    assert rc == 1
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_floor_judged"] == 1.0
    assert _retriable(values)
    raw = payload["raw_output"]
    assert f"path={_MOCHA_FILE} status=failed" in raw
    assert "your play has 3 tests_skipped, more than the 0" in raw


@pytest.mark.parametrize(
    ("word", "key"),
    [
        ("skipped", "tests_skipped"),
        ("xfailed", "tests_expected_failed"),
        ("xpassed", "tests_unexpected_successes"),
        ("deselected", "tests_deselected"),
        ("rerun", "tests_rerun"),
    ],
)
def test_every_non_passing_count_is_bounded_by_the_floor(
    monkeypatch, clean_base, word, key,
):
    box = _python_box([_py(2, extra=f", 1 {word}")], [_py(2, rc=125)])

    rc, payload = _run(monkeypatch, box, _parameters("python", _PY_FILE))

    assert rc == 1
    assert f"path={_PY_FILE} status=failed" in payload["raw_output"]
    assert f"your play has 1 {key}, more than the 0" in payload["raw_output"]
    assert _retriable(payload["values"])


def test_no_candidate_failure_is_forgiven_against_the_floor(
    monkeypatch, clean_base,
):
    # The base parsed the same failure, but its play was inconsistent with
    # its status, so nothing tells a clean-base failure from a new one.
    box = _python_box([(1, _PYTEST_FAILURE, "")], [(0, _PYTEST_FAILURE, "")])

    rc, payload = _run(monkeypatch, box, _parameters("python", _PY_FILE))

    assert rc == 1
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_floor_judged"] == 1.0
    assert values["dev_verify_declared_test_preexisting_failures"] == 0.0
    assert _retriable(values)
    raw = payload["raw_output"]
    assert f"path={_PY_FILE} status=failed" in raw
    assert "first_play=inconsistent_status first_rc=0" in raw
    assert "no failure is forgiven without a valid clean-base play" in raw


def _second_call_cache(monkeypatch, second) -> None:
    """Answer the declared file's second cache call with ``second``."""

    real = runner.cached_baseline_outcome
    calls = {"declared": 0}

    def wrapper(identity, producer):
        if _PY_FILE in identity["command"]:
            calls["declared"] += 1
            if calls["declared"] == 2:
                return second(identity, producer, real)
        return real(identity, producer)

    monkeypatch.setattr(runner, "cached_baseline_outcome", wrapper)


def test_a_cache_failure_on_the_second_play_is_unavailable_with_its_record(
    monkeypatch, clean_base,
):
    _second_call_cache(
        monkeypatch,
        lambda identity, _producer, _real: (
            None, False, outcome.identity_key(identity),
            "baseline cache operation failed: OSError",
        ),
    )
    box = _python_box([_py(2)], [_py(2, rc=125)])

    rc, payload = _run(monkeypatch, box, _parameters("python", _PY_FILE))

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_files_unusable"] == 1.0
    assert values["dev_verify_declared_test_baseline_second_plays"] == 1.0
    assert values["dev_verify_declared_test_baseline_files_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    raw = payload["raw_output"]
    assert "second_play=cache_unavailable second_rc=none" in raw
    assert "judged=unavailable unavailable_kind=cache" in raw
    assert (
        f"path={_PY_FILE} status=clean_base_unavailable kind=cache "
        "reason=baseline cache operation failed: OSError"
    ) in raw
    assert _plays(box, "baseline", _PY_FILE) == 1


def test_a_valid_second_play_whose_cache_write_fails_is_never_a_floor(
    monkeypatch, clean_base,
):
    identity = outcome.baseline_identity(
        image_digest=_IMAGE, base_commit=_BASE_COMMIT,
        command=_python_command(), language="python", parser_hint="pytest",
    )
    key = outcome.identity_key(identity)
    real_mkstemp = outcome.tempfile.mkstemp

    def mkstemp(*args, **kwargs):
        if kwargs.get("prefix") == f".{key}.":
            raise OSError("disk full")
        return real_mkstemp(*args, **kwargs)

    monkeypatch.setattr(outcome.tempfile, "mkstemp", mkstemp)
    box = _python_box([_py(2)], [_py(2, rc=125), _py(2)])

    rc, payload = _run(monkeypatch, box, _parameters("python", _PY_FILE))

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_files_unavailable"] == 1.0
    assert "dev_verify_declared_test_baseline_floor_judged" not in values
    assert "dev_verify_declared_test_baseline_second_plays_valid" not in values
    raw = payload["raw_output"]
    assert (
        "kind=cache reason=baseline cache operation failed: OSError"
    ) in raw
    assert "clean_base_floor_match" not in raw
    assert _plays(box, "baseline", _PY_FILE) == 2


def test_a_second_play_served_from_the_cache_is_compared_as_usual(
    monkeypatch, clean_base,
):
    def concurrent_gate_cached(identity, producer, real):
        valid = outcome.parse_test_outcome(
            language="python", command=identity["command"],
            actual_returncode=0, stdout="2 passed in 0.10s", stderr="",
            parser_hint="pytest",
        )
        entry = clean_base / f"{outcome.identity_key(identity)}.json"
        entry.write_text(json.dumps(
            {"identity": identity, "outcome": valid.to_payload()},
        ))
        return real(identity, producer)

    _second_call_cache(monkeypatch, concurrent_gate_cached)
    box = _python_box([_py(2)], [_py(2, rc=125)])

    rc, payload = _run(monkeypatch, box, _parameters("python", _PY_FILE))

    assert rc == 0, payload["raw_output"]
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_cache_hits"] == 1.0
    assert values["dev_verify_declared_test_baseline_second_plays_valid"] == 1.0
    raw = payload["raw_output"]
    assert "comparison=baseline_match" in raw
    assert "second_play=valid second_rc=none second_tests_run=2" in raw
    assert _plays(box, "baseline", _PY_FILE) == 1


def test_residue_after_the_second_play_ends_the_probes_unavailable(
    monkeypatch, clean_base,
):
    box = _python_box([_py(2)], [_py(2, rc=125)])

    def residue(_baseline, _paths, **_kwargs):
        if _plays(box, "baseline", _PY_FILE) == 2:
            return "clean-base checkout was not restored: made-up path"
        return ""

    monkeypatch.setattr(runner, "_baseline_gate_residue_error", residue)

    rc, payload = _run(monkeypatch, box, _parameters("python", _PY_FILE))

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_probe_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert "clean-base checkout was not restored" in payload["raw_output"]
    assert "clean_base_floor_match" not in payload["raw_output"]
    assert _plays(box, "baseline", _PY_FILE) == 2


def _clocked(monkeypatch, box: Box, advance: Callable[[str, str], float]):
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock.now)

    def contained(container_id, command, *, timeout, cleanup_timeout):
        assert timeout > 0 and cleanup_timeout > 0
        answer = box(container_id, command)
        clock.now += advance(container_id, command)
        return answer

    monkeypatch.setattr(runner, "run_contained_docker_exec", contained)


def _run_with_timeout(parameters: dict, seconds: float) -> tuple[int, dict]:
    parameters["runner_timeout_s"] = seconds
    stdout = io.StringIO()
    rc = runner.main(
        stdin=io.StringIO(json.dumps({"parameters": parameters})),
        stdout=stdout,
    )
    return rc, json.loads(stdout.getvalue())


def test_no_second_play_when_the_deadline_cannot_cover_it(
    monkeypatch, clean_base,
):
    box = _python_box([_py(3)], [_py(2, rc=125)])
    _clocked(monkeypatch, box, lambda container, command: (
        400.0 if container == "baseline" and _PY_FILE in command
        and "readlink" not in command else 0.0
    ))

    rc, payload = _run_with_timeout(_parameters("python", _PY_FILE), 600.0)

    assert rc == 0, payload["raw_output"]
    values = payload["values"]
    assert values[
        "dev_verify_declared_test_baseline_second_plays_skipped_deadline"
    ] == 1.0
    assert "dev_verify_declared_test_baseline_second_plays" not in values
    assert values["dev_verify_declared_test_baseline_floor_judged"] == 1.0
    raw = payload["raw_output"]
    assert "second_play=skipped_deadline second_rc=none" in raw
    assert f"path={_PY_FILE} status=clean_base_floor_match" in raw
    assert "the gate's deadline left no time for a second play" in raw
    assert _plays(box, "baseline", _PY_FILE) == 1


@pytest.mark.parametrize(
    ("timeout", "second_plays"),
    [
        # 550 s of execution window: 350 s left after a 200 s first play,
        # which covers the first play's wall time once but not twice.
        (555.0, False),
        # 600 s of execution window: exactly twice the first play is left.
        (605.0, True),
    ],
    ids=["between-once-and-twice", "exactly-twice"],
)
def test_a_second_play_needs_twice_the_first_plays_time_left(
    monkeypatch, clean_base, timeout, second_plays,
):
    box = _python_box([_py(3)], [_py(2, rc=125)])
    _clocked(monkeypatch, box, lambda container, command: (
        200.0 if container == "baseline" and _PY_FILE in command
        and "readlink" not in command else 0.0
    ))

    rc, payload = _run_with_timeout(_parameters("python", _PY_FILE), timeout)

    assert rc == 0, payload["raw_output"]
    values = payload["values"]
    raw = payload["raw_output"]
    assert values["dev_verify_declared_test_baseline_floor_judged"] == 1.0
    assert f"path={_PY_FILE} status=clean_base_floor_match" in raw
    if second_plays:
        assert values["dev_verify_declared_test_baseline_second_plays"] == 1.0
        assert (
            "dev_verify_declared_test_baseline_second_plays_skipped_deadline"
            not in values
        )
        assert "second_play=supervisor_descendants second_rc=125" in raw
        assert _plays(box, "baseline", _PY_FILE) == 2
    else:
        assert values[
            "dev_verify_declared_test_baseline_second_plays_skipped_deadline"
        ] == 1.0
        assert "dev_verify_declared_test_baseline_second_plays" not in values
        assert "second_play=skipped_deadline second_rc=none" in raw
        assert _plays(box, "baseline", _PY_FILE) == 1


def test_a_clean_base_play_the_deadline_cut_off_is_never_a_floor(
    monkeypatch, clean_base,
):
    box = _python_box([_py(2)], [_py(2, rc=124)])
    _clocked(monkeypatch, box, lambda container, command: (
        100.0 if container == "baseline" and _PY_FILE in command
        and "readlink" not in command else 0.0
    ))

    rc, payload = _run_with_timeout(_parameters("python", _PY_FILE), 600.0)

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_files_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert "dev_verify_declared_test_baseline_floor_judged" not in values
    raw = payload["raw_output"]
    assert "second_play=supervisor_timeout second_rc=124" in raw
    assert "judged=unavailable unavailable_kind=deadline" in raw
    assert f"path={_PY_FILE} status=clean_base_unavailable kind=deadline" in raw


_NESTED_JS = "packages/core/test/widget_tests.js"
_NESTED_RS = "crates/engine/tests/contract.rs"


@pytest.mark.parametrize(
    ("language", "path", "metadata", "candidate_dir", "output"),
    [
        ("javascript", _NESTED_JS,
         {"task_id": "generic-unprofiled-task",
          "dev_verify_command": _MOCHA_SUITE},
         "/app/packages/core", "  2 passing (1s)\n"),
        ("rust", _NESTED_RS, {}, "/app/crates/engine",
         "running 2 tests\ntest a ... ok\ntest b ... ok\n"
         "test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured\n"),
    ],
    ids=["javascript-package-dir", "rust-cargo-dir"],
)
def test_a_command_the_candidate_shaped_is_never_judged_on_the_floor(
    monkeypatch, clean_base, language, path, metadata, candidate_dir, output,
):
    # The candidate's checkout adds a nested package, so its focused
    # command runs from a directory the clean base does not choose.
    name = PurePosixPath(path)

    def route(container_id: str, command: str) -> Answer | None:
        if "readlink -f" in command:
            return None
        if "Cargo.toml" in command or "package.json" in command:
            return 0, (
                f"{candidate_dir}\n" if container_id == "candidate"
                else "/app\n"
            ), ""
        if name.name in command or f"--test {name.stem} " in command:
            return (125 if container_id == "baseline" else 0), output, ""
        return None

    suite = (0, output, "")
    box = Box(
        paths=(path,),
        suites={"candidate": suite, "baseline": suite},
        route=route,
    )

    rc, payload = _run(monkeypatch, box, _parameters(language, path, **metadata))

    assert rc == 2, payload["raw_output"]
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_files_unavailable"] == 1.0
    assert values["dev_verify_declared_test_baseline_second_plays"] == 1.0
    assert "dev_verify_declared_test_baseline_floor_judged" not in values
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    raw = payload["raw_output"]
    assert "floor_tests_run=2 " in raw
    assert "judged=unavailable unavailable_kind=base_command_differs" in raw
    assert (
        f"path={path} status=clean_base_unavailable kind=base_command_differs"
    ) in raw
    assert "clean_base_floor_match" not in raw


def test_a_file_accepted_on_the_floor_binds_the_next_tier(
    monkeypatch, clean_base,
):
    first = _python_box([_py(3)], [_py(2, rc=125)])
    rc, payload = _run(monkeypatch, first, _parameters("python", _PY_FILE))
    assert rc == 0
    assert "status=clean_base_floor_match" in payload["raw_output"]
    reference = payload["declared_verification_reference"]

    for count, expected_rc, status in (
        (3, 0, "status=baseline_match"),
        (2, 2, "status=structurally_invalid"),
    ):
        parameters = _parameters("python", _PY_FILE)
        parameters["accepted_declared_verification_reference"] = reference
        later = _python_box([_py(count)], [_py(2, rc=125)])

        rc, payload = _run(monkeypatch, later, parameters)

        assert rc == expected_rc
        raw = payload["raw_output"]
        assert f"path={_PY_FILE} {status}" in raw
        assert "baseline=accepted_predecessor" in raw
        assert payload["values"][
            "dev_verify_declared_test_accepted_files_compared"
        ] == 1.0
        assert _plays(later, "baseline", _PY_FILE) == 0
        assert "clean_base" not in raw


def test_a_clean_base_play_with_parsed_failures_takes_the_normal_comparison(
    monkeypatch, clean_base,
):
    # Validity comes from the parse: a supervisor verdict with failing tests
    # parsed is a valid outcome, and its failures are compared as usual.
    box = _python_box([(1, _PYTEST_FAILURE, "")], [(125, _PYTEST_FAILURE, "")])

    rc, payload = _run(monkeypatch, box, _parameters("python", _PY_FILE))

    assert rc == 0
    assert "comparison=preexisting_only" in payload["raw_output"]
    assert "clean_base" not in payload["raw_output"]
    assert not set(_NEW_KEYS) & set(payload["values"])
    assert box.focused_calls("baseline", _PY_FILE) == 1


def test_a_failed_cache_operation_is_unavailable_without_a_play(
    monkeypatch, clean_base,
):
    real = runner.cached_baseline_outcome

    def failing(identity, producer):
        if _PY_FILE in identity["command"]:
            return None, False, outcome.identity_key(identity), (
                "baseline cache operation failed: OSError"
            )
        return real(identity, producer)

    monkeypatch.setattr(runner, "cached_baseline_outcome", failing)
    box = _python_box([(0, _PYTEST_PASS, "")], [(0, _PYTEST_PASS, "")])

    rc, payload = _run(monkeypatch, box, _parameters("python", _PY_FILE))

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_files_unavailable"] == 1.0
    assert "dev_verify_declared_test_baseline_files_unusable" not in values
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert not _retriable(values)
    assert (
        f"path={_PY_FILE} status=clean_base_unavailable kind=cache "
        "reason=baseline cache operation failed: OSError"
    ) in payload["raw_output"]
    assert box.focused_calls("baseline", _PY_FILE) == 0


def test_an_unsafe_cache_root_leaves_the_gate_unavailable(
    monkeypatch, clean_base, tmp_path,
):
    link = tmp_path / "linked-cache"
    link.symlink_to(clean_base, target_is_directory=True)
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(link))
    box = _python_box([(0, _PYTEST_PASS, "")], [(0, _PYTEST_PASS, "")])

    rc, payload = _run(monkeypatch, box, _parameters("python", _PY_FILE))

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_baseline_unavailable"] == 1.0
    assert _unavailable(values)
    assert box.focused_calls("baseline", _PY_FILE) == 0


def test_an_invalid_outcome_loaded_from_the_cache_is_unavailable(
    monkeypatch, clean_base,
):
    command = _python_command()
    identity = outcome.baseline_identity(
        image_digest=_IMAGE, base_commit=_BASE_COMMIT, command=command,
        language="python", parser_hint="pytest",
    )
    invalid = outcome.parse_test_outcome(
        language="python", command=command, actual_returncode=125,
        stdout=_PYTEST_PASS, stderr="", parser_hint="pytest",
    )
    assert not invalid.structurally_valid
    entry = clean_base / f"{outcome.identity_key(identity)}.json"
    entry.write_text(json.dumps(
        {"identity": identity, "outcome": invalid.to_payload()},
    ))
    box = _python_box([(0, _PYTEST_PASS, "")], [(0, _PYTEST_PASS, "")])

    rc, payload = _run(monkeypatch, box, _parameters("python", _PY_FILE))

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_cache_hits"] == 1.0
    assert values["dev_verify_declared_test_baseline_files_unavailable"] == 1.0
    assert "dev_verify_declared_test_baseline_files_unusable" not in values
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert (
        "kind=cache reason=invalid clean-base outcome was not produced by "
        "this play"
    ) in payload["raw_output"]
    assert box.focused_calls("baseline", _PY_FILE) == 0


def test_a_changed_accepted_command_is_unavailable(monkeypatch, clean_base):
    parameters = _parameters("python", _PY_FILE)
    parameters["accepted_declared_verification_reference"] = _python_reference(
        _PYTEST_PASS, command=_python_command() + " --strict-markers",
    )
    box = _python_box([(0, _PYTEST_PASS, "")], [(0, _PYTEST_PASS, "")])

    rc, payload = _run(monkeypatch, box, parameters)

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_files_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert not _retriable(values)
    assert (
        f"path={_PY_FILE} status=clean_base_unavailable "
        "kind=accepted_command_changed reason=accepted verification focused "
        "command changed"
    ) in payload["raw_output"]
    assert box.focused_calls("baseline", _PY_FILE) == 0


@pytest.mark.parametrize(
    "state",
    [41, OSError("exec transport closed")],
    ids=["aliased", "os-error"],
)
def test_a_clean_base_path_state_error_is_unavailable(
    monkeypatch, clean_base, state,
):
    box = _python_box([(0, _PYTEST_PASS, "")], None, state=state)

    rc, payload = _run(monkeypatch, box, _parameters("python", _PY_FILE))

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_files_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert not _retriable(values)
    assert (
        f"path={_PY_FILE} status=clean_base_unavailable kind=base_path_state"
    ) in payload["raw_output"]
    assert "status=runner_error" not in payload["raw_output"]


@pytest.mark.parametrize("rule_on", [False, True])
def test_a_candidate_side_invalid_play_without_an_attested_census_stays_the_candidates(
    monkeypatch, clean_base, rule_on,
):
    # The candidate's play left processes behind: the supervisor's verdict
    # makes its outcome invalid and, with no census of that play, the clean
    # base is not played for it.
    monkeypatch.setattr(runner, "_BASE_LEFTOVER_RULE_ENABLED", rule_on)
    box = Box(
        paths=(_MOCHA_FILE,),
        suites={"candidate": (0, "  5 passing (2s)\n", ""),
                "baseline": (0, "  5 passing (2s)\n", "")},
        focused={("candidate", _MOCHA_FILE): [(125, "  33 passing (1s)\n", "")],
                 ("baseline", _MOCHA_FILE): [(0, "  33 passing (1s)\n", "")]},
    )

    rc, payload = _run(monkeypatch, box, _parameters(
        "javascript", _MOCHA_FILE, task_id="generic-unprofiled-task",
        dev_verify_command=_MOCHA_SUITE,
    ))

    assert rc == 2
    values = payload["values"]
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0
    assert not _unavailable(values)
    assert _retriable(values)
    assert (
        f"path={_MOCHA_FILE} status=structurally_invalid"
    ) in payload["raw_output"]
    assert "baseline=unavailable" in payload["raw_output"]
    assert box.focused_calls("baseline", _MOCHA_FILE) == 0
    assert not set(_NEW_KEYS) & set(values)


def test_a_deadline_that_ends_during_the_clean_base_play_is_a_timeout(
    monkeypatch, clean_base,
):
    # The last declared file's clean-base play is cut off when the gate's
    # deadline runs out; that is never booked as the candidate's failure.
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock.now)

    def contained(container_id, command, *, timeout, cleanup_timeout):
        assert timeout > 0 and cleanup_timeout > 0
        if "readlink -f" in command:
            return 0, "safe\n", ""
        if _PY_FILE in command and container_id == "baseline":
            clock.now += 1000.0
            return 124, _PYTEST_PASS, ""
        return 0, _PYTEST_PASS, ""

    monkeypatch.setattr(runner, "run_contained_docker_exec", contained)
    parameters = _parameters("python", _PY_FILE)
    parameters["runner_timeout_s"] = 600.0

    stdout = io.StringIO()
    rc = runner.main(
        stdin=io.StringIO(json.dumps({"parameters": parameters})),
        stdout=stdout,
    )
    payload = json.loads(stdout.getvalue())

    assert rc == 124
    values = payload["values"]
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert values["dev_verify_declared_probe_unavailable"] == 1.0
    assert not _retriable(values)
    assert "status=runner_error" not in payload["raw_output"]


def test_an_unavailable_file_keeps_the_gate_unavailable_beside_a_failure(
    monkeypatch, clean_base,
):
    box = Box(
        paths=(_PY_FILE, _PY_OTHER),
        suites={"candidate": (0, _PYTEST_PASS, ""),
                "baseline": (0, _PYTEST_PASS, "")},
        focused={
            ("candidate", _PY_FILE): [(0, _PYTEST_PASS, "")],
            ("baseline", _PY_FILE): [_KILLED],
            ("candidate", _PY_OTHER): [(1, _PYTEST_FAILURE, "")],
            ("baseline", _PY_OTHER): [(0, _PYTEST_PASS, "")],
        },
    )

    rc, payload = _run(
        monkeypatch, box, _parameters("python", _PY_FILE, _PY_OTHER),
    )

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_files_failed"] == 2.0
    assert values["dev_verify_declared_test_baseline_files_unavailable"] == 1.0
    assert _unavailable(values)
    raw = payload["raw_output"]
    assert f"path={_PY_FILE} status=clean_base_unavailable" in raw
    assert f"path={_PY_OTHER} status=failed" in raw


def test_the_unavailable_booking_writes_the_record_and_counts_it_carries(
    monkeypatch, clean_base,
):
    # The carrier of a later play's record: whatever an unavailable booking
    # observed before it was raised is written and counted, never lost.
    class Record:
        def line(self) -> str:
            return f"path={_PY_FILE} clean_base=unusable judged=unavailable"

    def raising(container_id, test_file, **_kwargs):
        if container_id == "baseline":
            raise runner._DeclaredBaseUnavailable(
                "no_base_count",
                "the clean base's plays of this file parsed no test count",
                record=Record(),
                counts={
                    "dev_verify_declared_test_baseline_files_unusable": 1,
                    "dev_verify_declared_test_baseline_second_plays": 1,
                },
            )
        return "safe"

    monkeypatch.setattr(runner, "_declared_container_path_state", raising)
    box = _python_box([(0, _PYTEST_PASS, "")], None)

    rc, payload = _run(monkeypatch, box, _parameters("python", _PY_FILE))

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_baseline_files_unusable"] == 1.0
    assert values["dev_verify_declared_test_baseline_second_plays"] == 1.0
    assert values["dev_verify_declared_test_baseline_files_unavailable"] == 1.0
    assert "dev_verify_declared_test_baseline_floor_judged" not in values
    raw = payload["raw_output"]
    record = f"path={_PY_FILE} clean_base=unusable judged=unavailable"
    status = f"path={_PY_FILE} status=clean_base_unavailable kind=no_base_count"
    assert record in raw and status in raw
    assert raw.index(record) < raw.index(status)


def test_the_unavailable_exception_is_not_a_candidate_runner_error():
    assert not issubclass(
        runner._DeclaredBaseUnavailable, (OSError, TypeError, ValueError),
    )


# --- the base evidence mode beside the clean-base producer ------------------

_EVIDENCE_ID = "tests/test_api.py::test_contract"


def _evidence_parameters() -> dict:
    return {
        "role": "dev_verify",
        "deepswe_metadata": _metadata("python"),
        FLAKY_BASE_EVIDENCE_REQUEST_KEY: build_request((_EVIDENCE_ID,), (10,)),
    }


@pytest.mark.parametrize("name", sorted(json.loads(FIXTURE.read_text())))
def test_runs_without_a_base_evidence_request_are_byte_identical(
    monkeypatch, clean_base, name,
):
    """The golden runs, recorded before the mode existed, never enter it."""

    def _never(*_args, **_kwargs):
        raise AssertionError("the base evidence mode was entered")

    monkeypatch.setattr(runner, "_run_flaky_base_evidence", _never)
    expected = json.loads(FIXTURE.read_text())[name]
    observed = _observe(monkeypatch, name)

    assert observed["rc"] == expected["rc"]
    assert observed["calls"] == expected["calls"]
    assert json.dumps(observed["payload"], sort_keys=True) == json.dumps(
        expected["payload"], sort_keys=True,
    )
    assert FLAKY_BASE_EVIDENCE_OUTPUT_KEY not in observed["payload"]


def test_base_evidence_plays_never_touch_the_baseline_cache(
    monkeypatch, clean_base,
):
    (clean_base / "kept-entry.json").write_text("{}")

    def _listing() -> list[tuple[str, bytes]]:
        return sorted(
            (
                str(path.relative_to(clean_base)),
                path.read_bytes() if path.is_file() else b"",
            )
            for path in clean_base.rglob("*")
        )

    before = _listing()
    box = Box(paths=(), suites={
        "candidate": (0, _PYTEST_PASS, ""),
        "baseline": (1, _PYTEST_FAILURE, ""),
    })
    rc, payload = _run(monkeypatch, box, _evidence_parameters())
    record = parse_record(payload[FLAKY_BASE_EVIDENCE_OUTPUT_KEY])

    assert rc == 0
    assert record.ids[0].status == "found"
    assert [container for container, _command in box.calls] == ["baseline"]
    assert _listing() == before


def test_a_gate_after_evidence_that_left_the_base_dirty_reports_it_unavailable(
    monkeypatch, clean_base,
):
    """The record says the base was left dirty; the next gate that probes the
    same clean base (here on a cache miss) ends unavailable, not red."""

    state = {"dirty": False}

    def _route(container_id: str, _command: str) -> Answer | None:
        if container_id == "baseline":
            state["dirty"] = True
        return None

    monkeypatch.setattr(
        runner, "_probe_clean_baseline_container",
        lambda _b, **_k: (
            "baseline worktree cleanliness does not match clean-base "
            "authority" if state["dirty"] else ""
        ),
    )
    box = Box(
        paths=(),
        suites={
            "candidate": (1, _PYTEST_FAILURE, ""),
            "baseline": (1, _PYTEST_FAILURE, ""),
        },
        route=_route,
    )
    rc, payload = _run(monkeypatch, box, _evidence_parameters())
    record = parse_record(payload[FLAKY_BASE_EVIDENCE_OUTPUT_KEY])
    assert rc == 2
    assert record.status == "base_unavailable"
    assert record.clean_after is False
    assert record.ids[0].evidence is None

    box.calls.clear()
    rc, payload = _run(monkeypatch, box, {
        "role": "dev_verify",
        "deepswe_metadata": _metadata("python"),
    })
    values = payload["values"]
    assert rc == 2
    assert values["dev_verify_baseline_unavailable"] == 1.0
    assert _unavailable(values)
    assert not _retriable(values)
    assert [container for container, _command in box.calls] == ["candidate"]


# --- an ava-tap declared file holding a to-do --------------------------------
#
# The runner leaves a to-do out of its test total and counts it in its fail
# figure; such a play is read under the runner's own totals.  Made-up titles.


def _ava_todo(
    passing: int, todo: int, rc: int = 0, *, skip: int = 0,
) -> Answer:
    lines = [f"ok {index} - zz case {index}" for index in range(1, passing + 1)]
    lines += [
        f"ok {passing + index} - zz skipped {index} # SKIP"
        for index in range(1, skip + 1)
    ]
    lines += [
        f"not ok {passing + skip + index} - zz later {index} # TODO"
        for index in range(1, todo + 1)
    ]
    skip_line = f"# skip {skip}\n" if skip else ""
    stream = (
        "TAP version 13\n" + "".join(line + "\n" for line in lines)
        + f"\n1..{passing + skip + todo}\n# tests {passing + skip}\n"
        f"# pass {passing}\n{skip_line}# fail {todo}\n"
    )
    return rc, stream, ""


@pytest.mark.parametrize(
    ("candidate", "status"),
    [
        (_ava_todo(2, 1), "passed"),
        (_ava_todo(2, 1, skip=1), "passed"),
        (_ava_todo(0, 1), "structurally_invalid"),
    ],
    ids=["todo", "todo-and-skip", "todo-only"],
)
def test_a_new_ava_file_with_a_todo_is_judged_without_a_base(
    monkeypatch, clean_base, candidate, status,
):
    language, path, metadata, workdir, output = _LANES["ava-tap"]
    suite = (0, *output(5))
    box = Box(
        paths=(path,),
        suites={"candidate": suite, "baseline": suite},
        focused={("candidate", path): [candidate]},
        states={("baseline", path): "absent"},
        workdir=workdir,
    )
    parameters = _parameters(language, path, **metadata)

    _rc, payload = _run(monkeypatch, box, parameters)

    raw = payload["raw_output"]
    assert f"path={path} status={status} parser=ava-tap" in raw, raw
    if status == "passed":
        assert "baseline=absent comparison=none" in raw
        values = payload["values"]
        assert values["dev_verify_declared_test_baseline_files_absent"] == 1.0
    assert _plays(box, "baseline", path) == 0


def test_counted_ava_base_plays_with_a_todo_give_the_floor(
    monkeypatch, clean_base,
):
    box, parameters, path = _lane_box(
        "ava-tap", [_ava_todo(2, 1)], [_ava_todo(2, 1, rc=125)],
    )

    rc, payload = _run(monkeypatch, box, parameters)

    assert rc == 0, payload["raw_output"]
    raw = payload["raw_output"]
    assert f"path={path} status=clean_base_floor_match" in raw
    record = _record(raw, path)
    assert "floor_tests_run=3 " in record
    assert "judged=candidate_against_floor" in record
    assert _plays(box, "baseline", path) == 2


def test_the_same_base_plays_under_the_node_kind_give_no_floor(
    monkeypatch, clean_base,
):
    box, parameters, path = _lane_box(
        "node-tap", [_passing("node-tap", 2)], [_ava_todo(2, 1, rc=125)],
    )

    rc, payload = _run(monkeypatch, box, parameters)

    assert rc == 2
    record = _record(payload["raw_output"], path)
    assert "judged=unavailable unavailable_kind=no_base_count" in record


def test_a_passing_test_turned_todo_is_refused_by_the_floor(
    monkeypatch, clean_base,
):
    box, parameters, path = _lane_box(
        "ava-tap", [_ava_todo(1, 2)], [_ava_todo(2, 1, rc=125)],
    )

    rc, payload = _run(monkeypatch, box, parameters)

    assert rc == 1
    raw = payload["raw_output"]
    assert f"path={path} status=failed" in raw
    assert "your play has 2 tests_expected_failed, more than the 1" in raw
    assert _retriable(payload["values"])
