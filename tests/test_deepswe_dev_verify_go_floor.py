# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The Go added-test floor and plan-recorded build settings of a gate.

Every top-level test function that a slice adds in its declared ``_test.go``
files must have run (passed or failed, never only skipped) in its own
package, in a build the gate ran that compiled that file.  When the accepted
plan records build settings, the gate runs its own command and then the
runner-owned form once more per setting, each compared with the clean base
and with attacks observed under every build.  Hermetic: the contained
commands are answered by a scripted container.
"""

from __future__ import annotations

import base64
import io
import json
import re
import shlex
from typing import Any

import pytest

from crucible.products.deepswe.runners import deepswe_dev_verify as dv
from crucible.products.deepswe.runners.dev_verify_outcome import (
    go_json_top_level_test_ids,
    go_top_level_test_names,
)

GO_GATE = "cd /app && go build ./... && go test -json ./..."
MODULE = "example.test/widget"
_IMAGE = "registry.test/image@sha256:" + "c" * 64


# --- the scanner and the run ids -------------------------------------------


def test_scanner_finds_a_plain_top_level_test():
    source = "package p\n\nimport \"testing\"\n\nfunc TestA(t *testing.T) {}\n"
    assert go_top_level_test_names(source) == ("TestA",)


def test_scanner_skips_methods_lowercase_names_and_test_main():
    source = (
        "package p\n"
        "func (s S) TestB(t *testing.T) {}\n"
        "func Testlower(t *testing.T) {}\n"
        "func TestMain(m *testing.M) {}\n"
        "func helper() {}\n"
    )
    assert go_top_level_test_names(source) == ()


@pytest.mark.parametrize(
    "hidden",
    [
        "// func TestC(t *testing.T) {}\n",
        "/* func TestC(t *testing.T) {}\n */\n",
        "var s = `\nfunc TestC(t *testing.T) {}\n`\n",
        'var s = "func TestC(t *testing.T) {}"\n',
        "var r = '\"'\nvar s = \"\\\" func TestC(t *testing.T) {}\"\n",
    ],
)
def test_scanner_ignores_declarations_in_comments_and_strings(hidden):
    assert go_top_level_test_names("package p\n" + hidden) == ()


def test_scanner_finds_every_form_go_test_runs():
    source = (
        "package p\n"
        "func TestMulti(\n\tt *testing.T,\n) {}\n"
        "var x = 1; func TestJoined(t *testing.T) {}\n"
        "func Test(t *testing.T) {}\n"
        "func Test_x(t *testing.T) {}\n"
        "func TestÉcole(t *testing.T) {}\n"
        "func TestA(t *testing.T) {}\n"
    )
    assert go_top_level_test_names(source) == (
        "TestMulti", "TestJoined", "Test", "Test_x", "TestÉcole", "TestA",
    )


def test_scanner_uses_go_lowercase_rule_not_pythons():
    # U+00AA is lowercase for Python's str.islower but not a lowercase letter
    # (category Ll) for Go, which therefore runs this test.
    source = "package p\nfunc TestªName(t *testing.T) {}\n"
    assert go_top_level_test_names(source) == ("TestªName",)


def test_run_ids_keep_only_top_level_pass_and_fail_records():
    stdout = "\n".join([
        json.dumps({"Action": "run", "Package": "p", "Test": "TestRun"}),
        json.dumps({"Action": "pass", "Package": "p", "Test": "TestA"}),
        json.dumps({"Action": "fail", "Package": "p", "Test": "TestB"}),
        json.dumps({"Action": "skip", "Package": "p", "Test": "TestSkip"}),
        json.dumps({"Action": "pass", "Package": "p", "Test": "TestA/sub"}),
        json.dumps({"Action": "pass", "Package": "p"}),
        json.dumps({"Action": "output", "Package": "p", "Test": "TestC"}),
        "not json",
    ])
    assert go_json_top_level_test_ids(stdout) == frozenset({
        ("p", "TestA"), ("p", "TestB"),
    })


# --- the scripted container -------------------------------------------------


def _record(action: str, test: str, package: str = MODULE) -> str:
    return json.dumps({"Action": action, "Package": package, "Test": test})


def _suite(*records: tuple[str, str] | tuple[str, str, str]) -> str:
    return "\n".join(_record(*record) for record in records) + "\n"


class GoContainer:
    """Answer the gate, file reads and ``go list`` of one Go gate run.

    ``files`` maps ``(container, path)`` to the file's bytes, ``None`` for an
    absent file, or an int for the read script's refusal status.  ``suites``
    maps ``(container, tags)`` to ``(rc, stdout)``.  ``lists`` maps
    ``(tags, package argument)`` to the ``go list`` line(s).
    """

    def __init__(
        self,
        *,
        files: dict[tuple[str, str], Any],
        suites: dict[tuple[str, str], tuple[int, str]],
        lists: dict[tuple[str, str], str] | None = None,
        observations: dict[str, tuple[int, str, str]] | None = None,
    ) -> None:
        self.files = files
        self.suites = suites
        self.lists = lists or {}
        self.observations = observations or {}
        self.calls: list[tuple[str, str]] = []

    @staticmethod
    def tags(command: str) -> str:
        match = re.search(r" -tags (\S+)", command)
        return shlex.split(match.group(1))[0] if match else ""

    def kind(self, command: str) -> str:
        if "status --porcelain=v1" in command:
            return "status"
        if "base64" in command:
            return "read"
        if "TestGoFiles" in command:
            return "list"
        if " -run " in command:
            return "observe"
        if "{{.ImportPath}}" in command:
            return "package"
        return "suite"

    def __call__(self, container_id, command, **_kwargs):
        self.calls.append((container_id, command))
        kind = self.kind(command)
        if kind == "status":
            # The candidate's listing of new files: none are untracked here.
            return 0, "", ""
        if kind == "read":
            quoted = re.search(r"^candidate=(.+?); ", command).group(1)
            path = shlex.split(quoted)[0].removeprefix("/app/")
            content = self.files.get((container_id, path))
            if content is None:
                return 0, "absent\n", ""
            if isinstance(content, int):
                return content, "", ""
            if len(content) > dv._MAX_GO_TEST_FILE_BYTES:
                return 0, "oversize\n", ""
            return 0, "file\n" + base64.b64encode(content).decode() + "\n", ""
        if kind == "list":
            argument = shlex.split(command)[-1]
            line = self.lists[(self.tags(command), argument)]
            return 0, line + "\n", ""
        if kind == "package":
            return 0, MODULE + "\n", ""
        if kind == "observe":
            return self.observations[self.tags(command)]
        rc, stdout = self.suites[(container_id, self.tags(command))]
        return rc, stdout, ""

    def kinds(self) -> list[str]:
        return [self.kind(command) for _container, command in self.calls]


def _list_line(tests: str, xtests: str = "", package: str = MODULE) -> str:
    return f"{package}\t{tests}\t{xtests}"


def _params(
    paths: tuple[str, ...] = ("widget_test.go",),
    *,
    baseline: bool = True,
    extra_slices: tuple[tuple[str, ...], ...] = (),
) -> dict:
    metadata: dict[str, Any] = {"container_id": "candidate", "language": "go"}
    if baseline:
        metadata.update({
            "baseline_container_id": "baseline",
            "image_digest": _IMAGE,
            "base_commit": "d" * 40,
        })
    slices = [{
        "slice_id": "s1",
        "files_in_scope": ["widget.go"],
        "creates_paths": list(paths),
    }]
    for index, extra in enumerate(extra_slices, start=2):
        slices.append({
            "slice_id": f"s{index}",
            "files_in_scope": [],
            "creates_paths": list(extra),
        })
    return {
        "role": "dev_verify",
        "deepswe_metadata": metadata,
        dv.DECLARED_VERIFICATION_SURFACE_KEY: {
            "schema_version": "crucible.declared-verification-surface.v1",
            "slices": slices,
        },
    }


@pytest.fixture
def clean_base(monkeypatch, tmp_path):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    monkeypatch.setattr(
        dv, "_probe_clean_baseline_container", lambda _b, **_k: "",
    )


def _run(monkeypatch, container: GoContainer, parameters: dict):
    monkeypatch.setattr(dv, "_run_docker_exec", container)
    out = io.StringIO()
    rc = dv.main(stdin=io.StringIO(json.dumps({"parameters": parameters})),
                 stdout=out)
    return rc, json.loads(out.getvalue())


def _evidence_unavailable(rc: int, values: dict) -> bool:
    from crucible.workflows import _build_verify as bv

    return bv._dev_verify_evidence_unavailable(
        bv.RunnerResult(
            role="dev_verify",
            runner="crucible.products.deepswe.runners.deepswe_dev_verify",
            returncode=rc,
            values=values,
            raw_output=b"",
            stderr=b"",
            duration_s=0.0,
        )
    )


NEW_FILE = b"package widget\n\nfunc TestWidgetNew(t *testing.T) {}\n"
OLD_SUITE = _suite(("pass", "TestOld"))


# --- the floor in a gate run ------------------------------------------------


def test_added_test_that_ran_meets_the_floor(monkeypatch, clean_base):
    container = GoContainer(
        files={("candidate", "widget_test.go"): NEW_FILE},
        suites={
            ("candidate", ""): (0, _suite(("pass", "TestOld"),
                                          ("pass", "TestWidgetNew"))),
            ("baseline", ""): (0, OLD_SUITE),
        },
        lists={("", "."): _list_line("old_test.go/widget_test.go")},
    )

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 0
    values = payload["values"]
    assert values["dev_verify_go_added_tests_required"] == 1.0
    assert values["dev_verify_go_added_tests_run"] == 1.0
    assert values["dev_verify_go_added_tests_missing"] == 0.0
    record = payload[dv.GO_ADDED_TEST_FLOOR_KEY]
    assert record["schema_version"] == dv.GO_ADDED_TEST_FLOOR_SCHEMA
    assert record["required"] == [{
        "path": "widget_test.go", "package": MODULE, "test": "TestWidgetNew",
    }]
    assert record["missing"] == []
    assert record["builds"] == [""]
    assert record["plan_build_settings"] == []
    assert "[crucible added-test floor]" not in payload["raw_output"]
    # The gate's own command is unchanged and runs first.
    assert container.calls[0] == ("candidate", GO_GATE)


def test_added_test_that_never_ran_stops_the_gate_although_the_count_rose(
    monkeypatch, clean_base,
):
    source = NEW_FILE + b"func TestAlsoNew(t *testing.T) {}\n"
    container = GoContainer(
        files={("candidate", "widget_test.go"): source},
        suites={
            # One added test ran, so the count is above the clean base's.
            ("candidate", ""): (0, _suite(("pass", "TestOld"),
                                          ("pass", "TestAlsoNew"))),
            ("baseline", ""): (0, OLD_SUITE),
        },
        lists={("", "."): _list_line("old_test.go/widget_test.go")},
    )

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 1
    values = payload["values"]
    assert values["dev_verify_baseline_attempted"] == 1.0
    assert values["dev_verify_go_added_tests_required"] == 2.0
    assert values["dev_verify_go_added_tests_missing"] == 1.0
    assert payload[dv.GO_ADDED_TEST_FLOOR_KEY]["missing"] == [{
        "path": "widget_test.go", "package": MODULE, "test": "TestWidgetNew",
    }]
    assert not _evidence_unavailable(rc, values)
    assert f"widget_test.go: {MODULE}.TestWidgetNew" in payload["raw_output"]


def test_added_test_skipped_in_every_build_does_not_meet_the_floor(
    monkeypatch, clean_base,
):
    container = GoContainer(
        files={("candidate", "widget_test.go"): NEW_FILE},
        suites={
            # One pre-existing skip became a pass and the added test skips:
            # the skip count does not rise, but the added test never ran.
            ("candidate", ""): (0, _suite(("pass", "TestOld"),
                                          ("pass", "TestWasSkipped"),
                                          ("skip", "TestWidgetNew"))),
            ("baseline", ""): (0, _suite(("pass", "TestOld"),
                                         ("skip", "TestWasSkipped"))),
        },
        lists={("", "."): _list_line("old_test.go/widget_test.go")},
    )

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 1
    assert payload["values"]["dev_verify_go_added_tests_missing"] == 1.0
    assert "a skipped test did not run" in payload["raw_output"]


def test_same_name_from_a_sibling_file_of_the_build_is_a_decoy(
    monkeypatch, clean_base,
):
    container = GoContainer(
        files={("candidate", "widget_test.go"): NEW_FILE},
        suites={
            ("candidate", ""): (0, _suite(("pass", "TestOld"),
                                          ("pass", "TestWidgetNew"))),
            ("baseline", ""): (0, OLD_SUITE),
        },
        # The declared file is not compiled by the build that ran the name.
        lists={("", "."): _list_line("old_test.go/decoy_test.go")},
    )

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 1
    assert payload["values"]["dev_verify_go_added_tests_missing"] == 1.0


def test_renamed_test_requires_only_the_new_name(monkeypatch, clean_base):
    container = GoContainer(
        files={
            ("candidate", "widget_test.go"): NEW_FILE,
            ("baseline", "widget_test.go"): (
                b"package widget\nfunc TestRetired(t *testing.T) {}\n"
            ),
        },
        suites={
            ("candidate", ""): (0, _suite(("pass", "TestOld"),
                                          ("pass", "TestWidgetNew"))),
            ("baseline", ""): (0, _suite(("pass", "TestOld"),
                                         ("pass", "TestRetired"))),
        },
        lists={("", "."): _list_line("widget_test.go")},
    )

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 0
    assert [entry["test"] for entry in
            payload[dv.GO_ADDED_TEST_FLOOR_KEY]["required"]] == [
        "TestWidgetNew"
    ]


def test_preexisting_test_the_form_skips_is_not_required(
    monkeypatch, clean_base,
):
    existing = b"package widget\nfunc TestNeedsNetwork(t *testing.T) {}\n"
    container = GoContainer(
        files={
            ("candidate", "widget_test.go"): existing + b"func TestWidgetNew(t *testing.T) {}\n",
            ("baseline", "widget_test.go"): existing,
        },
        suites={
            ("candidate", ""): (0, _suite(("pass", "TestOld"),
                                          ("pass", "TestWidgetNew"))),
            ("baseline", ""): (0, OLD_SUITE),
        },
        lists={("", "."): _list_line("widget_test.go")},
    )

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 0
    assert payload["values"]["dev_verify_go_added_tests_required"] == 1.0


def test_absent_declared_test_file_stops_the_gate(monkeypatch, clean_base):
    container = GoContainer(
        files={},
        suites={
            ("candidate", ""): (0, OLD_SUITE),
            ("baseline", ""): (0, OLD_SUITE),
        },
    )

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 1
    values = payload["values"]
    assert values["dev_verify_go_declared_test_files_absent"] == 1.0
    assert payload[dv.GO_ADDED_TEST_FLOOR_KEY]["absent_files"] == [
        "widget_test.go"
    ]
    assert "widget_test.go: declared test file is absent" in payload["raw_output"]
    assert not _evidence_unavailable(rc, values)


def test_without_a_clean_base_every_test_in_the_file_is_required(monkeypatch):
    source = NEW_FILE + b"func TestOldOne(t *testing.T) {}\n"
    container = GoContainer(
        files={("candidate", "widget_test.go"): source},
        suites={("candidate", ""): (0, _suite(("pass", "TestWidgetNew")))},
        lists={("", "."): _list_line("widget_test.go")},
    )

    rc, payload = _run(monkeypatch, container, _params(baseline=False))

    assert rc == 1
    record = payload[dv.GO_ADDED_TEST_FLOOR_KEY]
    assert [entry["test"] for entry in record["required"]] == [
        "TestWidgetNew", "TestOldOne",
    ]
    assert [entry["test"] for entry in record["missing"]] == ["TestOldOne"]


@pytest.mark.parametrize(
    ("content", "reason"),
    [
        pytest.param(41, "not an ordinary file", id="symlink"),
        pytest.param(44, "not an ordinary file", id="aliased"),
        pytest.param(b"x" * (dv._MAX_GO_TEST_FILE_BYTES + 1), "larger than",
                     id="oversize"),
        pytest.param(b"package widget\n\xff\xfe\n", "not UTF-8", id="not-utf8"),
    ],
)
def test_unreadable_declared_test_file_is_a_candidate_failure(
    monkeypatch, clean_base, content, reason,
):
    container = GoContainer(
        files={("candidate", "widget_test.go"): content},
        suites={
            ("candidate", ""): (0, OLD_SUITE),
            ("baseline", ""): (0, OLD_SUITE),
        },
    )

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 1
    values = payload["values"]
    assert values["dev_verify_go_declared_test_files_refused"] == 1.0
    assert values["dev_verify_go_added_test_floor_structural_failures"] == 0.0
    assert not _evidence_unavailable(rc, values)
    assert "widget_test.go: declared test file cannot be read" in (
        payload["raw_output"]
    )
    assert reason in payload["raw_output"]


@pytest.mark.parametrize(
    "lines",
    [
        pytest.param(_list_line("widget_test.go") + "\n" + _list_line(""),
                     id="two-lines"),
        pytest.param("no tabs here", id="malformed"),
    ],
)
def test_toolchain_anomaly_is_infrastructure_unavailable(
    monkeypatch, clean_base, lines,
):
    container = GoContainer(
        files={("candidate", "widget_test.go"): NEW_FILE},
        suites={
            ("candidate", ""): (0, _suite(("pass", "TestOld"),
                                          ("pass", "TestWidgetNew"))),
            ("baseline", ""): (0, OLD_SUITE),
        },
        lists={("", "."): lines},
    )

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_go_added_test_floor_structural_failures"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert _evidence_unavailable(rc, values)
    assert "status=runner_error" in payload["raw_output"]


def test_clean_base_file_that_cannot_be_read_is_infrastructure(
    monkeypatch, clean_base,
):
    container = GoContainer(
        files={
            ("candidate", "widget_test.go"): NEW_FILE,
            ("baseline", "widget_test.go"): 41,
        },
        suites={
            ("candidate", ""): (0, _suite(("pass", "TestOld"),
                                          ("pass", "TestWidgetNew"))),
            ("baseline", ""): (0, OLD_SUITE),
        },
        lists={("", "."): _list_line("widget_test.go")},
    )

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 2
    assert _evidence_unavailable(rc, payload["values"])


STOP_MESSAGE = (
    "[crucible added-test floor]\n"
    "1 test function(s) added in this slice's declared test files did not "
    "run in any build this gate ran; a skipped test did not run:\n"
    f"  pkg/widget_test.go: {MODULE}.TestWidgetNew\n"
    "Builds this gate ran: default build. Build settings recorded in the "
    "accepted plan: none.\n"
    "A test runs only when a build the gate runs compiles its file: the file "
    "must be in a package directory the gate tests (not testdata, not a "
    "directory whose name starts with _ or ., not a package the gate leaves "
    "out), and the function must be a top-level func TestXxx(t *testing.T).\n"
    "If the task statement requires code to be built under a build setting, "
    "the gate runs that build only when the setting is recorded in the "
    "plan's build_settings; a slice cannot add it to the gate. A build "
    "constraint the task statement requires is part of the task and must be "
    "kept."
)


def test_stop_message_points_to_the_plan_and_keeps_the_constraint(
    monkeypatch, clean_base,
):
    container = GoContainer(
        files={("candidate", "pkg/widget_test.go"): NEW_FILE},
        suites={
            ("candidate", ""): (0, OLD_SUITE),
            ("baseline", ""): (0, OLD_SUITE),
        },
        lists={("", "./pkg"): _list_line("")},
    )

    rc, payload = _run(monkeypatch, container,
                       _params(("pkg/widget_test.go",)))

    assert rc == 1
    assert STOP_MESSAGE in payload["raw_output"]
    floor_text = payload["raw_output"][
        payload["raw_output"].index("[crucible added-test floor]"):
    ]
    assert "remove" not in floor_text.lower()
    assert "delete" not in floor_text.lower()


def test_final_gate_requires_the_union_of_every_slice_added_tests(
    monkeypatch, clean_base,
):
    container = GoContainer(
        files={
            ("candidate", "widget_test.go"): NEW_FILE,
            ("candidate", "gadget/gadget_test.go"): (
                b"package gadget\nfunc TestGadgetNew(t *testing.T) {}\n"
            ),
        },
        suites={
            ("candidate", ""): (0, _suite(
                ("pass", "TestOld"), ("pass", "TestWidgetNew"),
                ("pass", "TestGadgetNew", MODULE + "/gadget"),
            )),
            ("baseline", ""): (0, OLD_SUITE),
        },
        lists={
            ("", "."): _list_line("widget_test.go"),
            ("", "./gadget"): _list_line("", "gadget_test.go",
                                         package=MODULE + "/gadget"),
        },
    )

    rc, payload = _run(
        monkeypatch, container,
        _params(extra_slices=(("gadget/gadget_test.go",),)),
    )

    assert rc == 0
    assert payload[dv.GO_ADDED_TEST_FLOOR_KEY]["required"] == [
        {"path": "widget_test.go", "package": MODULE,
         "test": "TestWidgetNew"},
        {"path": "gadget/gadget_test.go", "package": MODULE + "/gadget",
         "test": "TestGadgetNew"},
    ]


def test_model_derived_paths_are_shell_quoted(monkeypatch, clean_base):
    hostile = "a b/$(touch pwned)_test.go"
    container = GoContainer(
        files={("candidate", hostile): NEW_FILE},
        suites={
            ("candidate", ""): (0, _suite(("pass", "TestOld"),
                                          ("pass", "TestWidgetNew"))),
            ("baseline", ""): (0, OLD_SUITE),
        },
        lists={("", "./a b"): _list_line("$(touch pwned)_test.go")},
    )

    rc, _payload = _run(monkeypatch, container, _params((hostile,)))

    assert rc == 0
    floor_commands = [
        command for _container, command in container.calls
        if container.kind(command) in {"read", "list"}
    ]
    assert {container.kind(command) for command in floor_commands} == {
        "read", "list",
    }
    for command in floor_commands:
        # Every model-derived word reaches the shell single-quoted.
        assert "touch pwned" not in _unquoted(command)
        assert "a b" not in _unquoted(command)


def _unquoted(command: str) -> str:
    """The parts of a shell command outside single quotes."""

    return "".join(command.split("'")[0::2])


@pytest.mark.parametrize(
    "surface_paths",
    [
        pytest.param(None, id="no-surface"),
        pytest.param(("widget.go", "docs/notes.md"), id="no-test-files"),
    ],
)
def test_go_gate_without_declared_test_files_runs_as_before(
    monkeypatch, surface_paths,
):
    container = GoContainer(
        files={},
        suites={("candidate", ""): (0, OLD_SUITE)},
    )
    parameters = _params(baseline=False)
    if surface_paths is None:
        del parameters[dv.DECLARED_VERIFICATION_SURFACE_KEY]
    else:
        parameters[dv.DECLARED_VERIFICATION_SURFACE_KEY]["slices"][0][
            "creates_paths"
        ] = list(surface_paths)

    rc, payload = _run(monkeypatch, container, parameters)

    assert rc == 0
    assert container.calls == [("candidate", GO_GATE)]
    assert dv.GO_ADDED_TEST_FLOOR_KEY not in payload
    assert not any(key.startswith("dev_verify_go_") for key in payload["values"])


def test_python_gate_never_runs_the_go_floor(monkeypatch):
    calls: list[str] = []

    def container(_container_id, command, **_kwargs):
        calls.append(command)
        if "readlink -f" in command:
            return 0, "safe\n", ""
        return 0, "1 passed in 0.10s", ""

    monkeypatch.setattr(dv, "_run_docker_exec", container)
    parameters = {
        "role": "dev_verify",
        "deepswe_metadata": {"container_id": "candidate", "language": "python"},
        dv.DECLARED_VERIFICATION_SURFACE_KEY: {
            "schema_version": "crucible.declared-verification-surface.v1",
            "slices": [{
                "slice_id": "s1",
                "files_in_scope": [],
                "creates_paths": ["tests/test_widget.py", "widget_test.go"],
            }],
        },
    }
    out = io.StringIO()
    rc = dv.main(stdin=io.StringIO(json.dumps({"parameters": parameters})),
                 stdout=out)
    payload = json.loads(out.getvalue())

    assert rc == 0
    assert not any("base64" in command or "TestGoFiles" in command
                   for command in calls)
    assert dv.GO_ADDED_TEST_FLOOR_KEY not in payload


# --- plan-recorded build settings ---------------------------------------------

TAGGED_GATE = (
    "cd /app && go build -tags widgets ./... && go test -tags widgets -json ./..."
)


def _settings(*settings: str) -> dict:
    from crucible.common.runners.parameters import (
        PLAN_BUILD_SETTINGS_KEY,
        PLAN_BUILD_SETTINGS_SCHEMA,
    )

    return {PLAN_BUILD_SETTINGS_KEY: {
        "schema_version": PLAN_BUILD_SETTINGS_SCHEMA,
        "settings": list(settings),
    }}


def _plain_params(*, baseline: bool = True) -> dict:
    parameters = _params(baseline=baseline)
    del parameters[dv.DECLARED_VERIFICATION_SURFACE_KEY]
    return parameters


def test_recorded_setting_runs_the_default_gate_then_the_tagged_form(
    monkeypatch, clean_base, tmp_path,
):
    container = GoContainer(
        files={},
        suites={
            ("candidate", ""): (0, OLD_SUITE),
            ("candidate", "widgets"): (0, OLD_SUITE),
            ("baseline", ""): (0, OLD_SUITE),
            ("baseline", "widgets"): (0, OLD_SUITE),
        },
    )

    rc, payload = _run(monkeypatch, container,
                       {**_plain_params(), **_settings("widgets")})

    assert rc == 0
    assert container.calls == [
        ("candidate", GO_GATE),
        ("baseline", GO_GATE),
        ("candidate", TAGGED_GATE),
        ("baseline", TAGGED_GATE),
    ]
    assert payload["values"]["dev_verify_build_setting_runs"] == 1.0
    assert payload["values"]["dev_verify_build_setting_runs_failed"] == 0.0
    # Each build's clean-base outcome is cached under its own command.
    assert len(list(tmp_path.glob("*.json"))) == 2
    assert "[crucible build setting run tags=widgets]" in payload["raw_output"]


def test_variant_of_a_form_keeps_its_environment_skips_and_exclusions(
    monkeypatch,
):
    from crucible.products.deepswe import dev_verify_overrides as overrides

    form = overrides.GoTestForm(
        env=(("USER", "crucible"),),
        build_tags=("base",),
        skip_tests=("TestNeedsNetwork",),
        exclude_packages=("tools",),
    )
    variant = form.with_build_setting("widgets")
    assert variant == overrides.GoTestForm(
        env=form.env,
        build_tags=("base", "widgets"),
        skip_tests=form.skip_tests,
        exclude_packages=form.exclude_packages,
    )
    assert form.with_build_setting("base") == form
    with pytest.raises(ValueError):
        form.with_build_setting("a b")

    monkeypatch.setitem(overrides._GO_TEST_FORMS, "example/widget", form)
    container = GoContainer(
        files={},
        suites={
            ("candidate", "base"): (0, OLD_SUITE),
            ("candidate", "base,widgets"): (0, OLD_SUITE),
        },
    )
    parameters = {**_plain_params(baseline=False), **_settings("widgets")}
    parameters["deepswe_metadata"]["dev_verify_command"] = form.gate_command()

    rc, _payload = _run(monkeypatch, container, parameters)

    assert rc == 0
    assert [command for _container, command in container.calls] == [
        form.gate_command(), variant.gate_command(),
    ]


def test_variant_that_regresses_fails_the_gate(monkeypatch, clean_base):
    container = GoContainer(
        files={},
        suites={
            ("candidate", ""): (0, OLD_SUITE),
            ("candidate", "widgets"): (1, _suite(("fail", "TestOld"))),
            ("baseline", ""): (0, OLD_SUITE),
            ("baseline", "widgets"): (0, OLD_SUITE),
        },
    )

    rc, payload = _run(monkeypatch, container,
                       {**_plain_params(), **_settings("widgets")})

    assert rc == 1
    values = payload["values"]
    assert values["dev_verify_build_setting_runs_failed"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 0.0
    assert payload["failing_test_ids"] == [f"{MODULE}::TestOld"]
    assert "[crucible build setting run tags=widgets]" in payload["raw_output"]
    assert not _evidence_unavailable(rc, values)


def test_variant_that_does_not_build_on_the_candidate_is_not_a_pass(
    monkeypatch, clean_base,
):
    container = GoContainer(
        files={},
        suites={
            ("candidate", ""): (0, OLD_SUITE),
            ("candidate", "widgets"): (1, ""),
            ("baseline", ""): (0, OLD_SUITE),
            ("baseline", "widgets"): (0, OLD_SUITE),
        },
    )

    rc, payload = _run(monkeypatch, container,
                       {**_plain_params(), **_settings("widgets")})

    assert rc >= 1
    assert payload["values"]["dev_verify_build_setting_runs_failed"] == 1.0
    assert not _evidence_unavailable(rc, payload["values"])


def test_clean_base_that_fails_under_a_setting_is_inconclusive(
    monkeypatch, clean_base,
):
    container = GoContainer(
        files={},
        suites={
            ("candidate", ""): (0, OLD_SUITE),
            ("candidate", "widgets"): (0, OLD_SUITE),
            ("baseline", ""): (0, OLD_SUITE),
            # The clean base does not build under the recorded setting.
            ("baseline", "widgets"): (1, ""),
        },
    )

    rc, payload = _run(monkeypatch, container,
                       {**_plain_params(), **_settings("widgets")})

    # No evidence about the candidate: the gate is unavailable, never a
    # pass and never a candidate failure to repair.
    assert rc == 2
    assert payload["values"]["dev_verify_infrastructure_unavailable"] == 1.0
    assert _evidence_unavailable(rc, payload["values"])
    assert "mode=unavailable" in payload["raw_output"]


def test_added_test_that_runs_only_under_the_recorded_setting_meets_the_floor(
    monkeypatch, clean_base,
):
    container = GoContainer(
        files={("candidate", "widget_test.go"): NEW_FILE},
        suites={
            ("candidate", ""): (0, OLD_SUITE),
            ("candidate", "widgets"): (0, _suite(("pass", "TestOld"),
                                                 ("pass", "TestWidgetNew"))),
            ("baseline", ""): (0, OLD_SUITE),
            ("baseline", "widgets"): (0, OLD_SUITE),
        },
        lists={
            ("", "."): _list_line("old_test.go"),
            ("widgets", "."): _list_line("old_test.go/widget_test.go"),
        },
    )

    rc, payload = _run(monkeypatch, container,
                       {**_params(), **_settings("widgets")})

    assert rc == 0
    record = payload[dv.GO_ADDED_TEST_FLOOR_KEY]
    assert record["builds"] == ["", "widgets"]
    assert record["plan_build_settings"] == ["widgets"]
    assert record["missing"] == []


def test_added_test_run_by_no_build_stops_the_gate_with_settings(
    monkeypatch, clean_base,
):
    source = NEW_FILE + b"func TestAlsoNew(t *testing.T) {}\n"
    container = GoContainer(
        files={("candidate", "widget_test.go"): source},
        suites={
            ("candidate", ""): (0, _suite(("pass", "TestOld"),
                                          ("pass", "TestAlsoNew"))),
            ("candidate", "widgets"): (0, _suite(("pass", "TestOld"),
                                                 ("pass", "TestAlsoNew"))),
            ("baseline", ""): (0, OLD_SUITE),
            ("baseline", "widgets"): (0, OLD_SUITE),
        },
        lists={
            ("", "."): _list_line("old_test.go/widget_test.go"),
            ("widgets", "."): _list_line("old_test.go/widget_test.go"),
        },
    )

    rc, payload = _run(monkeypatch, container,
                       {**_params(), **_settings("widgets")})

    assert rc == 1
    assert "build with -tags widgets" in payload["raw_output"]
    assert "Build settings recorded in the accepted plan: widgets." in (
        payload["raw_output"]
    )


@pytest.mark.parametrize(
    ("language", "command"),
    [
        pytest.param("python", None, id="not-go"),
        pytest.param("go", "cd /app && FREE=1 go test -json ./...",
                     id="free-go-command"),
    ],
)
def test_settings_outside_a_go_form_gate_are_unavailable(
    monkeypatch, language, command,
):
    container = GoContainer(files={}, suites={})
    parameters = {**_plain_params(baseline=False), **_settings("widgets")}
    parameters["deepswe_metadata"]["language"] = language
    if command is not None:
        parameters["deepswe_metadata"]["dev_verify_command"] = command

    rc, payload = _run(monkeypatch, container, parameters)

    assert rc == 2
    assert payload["values"]["dev_verify_build_settings_unavailable"] == 1.0
    assert container.calls == []


_SCHEMA = "crucible.plan-build-settings.v1"


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"schema_version": _SCHEMA, "settings": ["widgets"],
                      "extra": 1}, id="extra-key"),
        pytest.param({"schema_version": "other", "settings": ["widgets"]},
                     id="schema"),
        pytest.param({"schema_version": _SCHEMA, "settings": ["linux"]},
                     id="reserved-word"),
        pytest.param({"schema_version": _SCHEMA,
                      "settings": [f"t{i}" for i in range(9)]}, id="nine"),
        pytest.param({"schema_version": _SCHEMA, "settings": ["a", "a"]},
                     id="duplicate"),
        pytest.param({"schema_version": _SCHEMA, "settings": []},
                     id="empty"),
        pytest.param(["widgets"], id="not-an-object"),
    ],
)
def test_malformed_settings_payload_is_unavailable(monkeypatch, payload):
    from crucible.common.runners.parameters import PLAN_BUILD_SETTINGS_KEY

    container = GoContainer(files={}, suites={})
    parameters = {**_plain_params(baseline=False),
                  PLAN_BUILD_SETTINGS_KEY: payload}

    rc, out = _run(monkeypatch, container, parameters)

    assert rc == 2
    assert out["values"]["dev_verify_build_settings_unavailable"] == 1.0
    assert container.calls == []


# --- attacks under every build ------------------------------------------------

_ATTACK = "TestBreachWidgetRace"


def _breach(parameters: dict) -> dict:
    return {
        **parameters,
        "breach_observations": True,
        "breach_attack_ids": ["widget_race"],
        "breach_test_file": "breach_test.go",
    }


def _attack(action: str) -> tuple[int, str, str]:
    return (0 if action != "fail" else 1), _record(action, _ATTACK) + "\n", ""


BREACH_SUITE = _suite(("pass", "TestOld"), ("pass", _ATTACK))


def test_untagged_attack_is_observed_under_both_builds_worst_first(
    monkeypatch, clean_base,
):
    container = GoContainer(
        files={},
        suites={
            ("candidate", ""): (0, BREACH_SUITE),
            ("candidate", "widgets"): (1, _suite(("pass", "TestOld"),
                                                 ("fail", _ATTACK))),
            ("baseline", ""): (0, OLD_SUITE),
            ("baseline", "widgets"): (0, OLD_SUITE),
        },
        lists={
            ("", "."): _list_line("old_test.go/breach_test.go"),
            ("widgets", "."): _list_line("old_test.go/breach_test.go"),
        },
        observations={"": _attack("pass"), "widgets": _attack("fail")},
    )

    rc, payload = _run(monkeypatch, container,
                       _breach({**_plain_params(), **_settings("widgets")}))

    assert rc == 1
    [observation] = payload["test_observations"]
    assert observation["status"] == "failed"
    assert "[default build]" in observation["line"]
    assert "[build with -tags widgets]" in observation["line"]


def test_attack_compiled_only_under_the_setting_is_observed_there(
    monkeypatch, clean_base,
):
    container = GoContainer(
        files={},
        suites={
            # The default build does not compile the attack file: no extra
            # test is expected from it.
            ("candidate", ""): (0, OLD_SUITE),
            ("candidate", "widgets"): (0, BREACH_SUITE),
            ("baseline", ""): (0, OLD_SUITE),
            ("baseline", "widgets"): (0, OLD_SUITE),
        },
        lists={
            ("", "."): _list_line("old_test.go"),
            ("widgets", "."): _list_line("old_test.go/breach_test.go"),
        },
        observations={"widgets": _attack("pass")},
    )

    rc, payload = _run(monkeypatch, container,
                       _breach({**_plain_params(), **_settings("widgets")}))

    assert rc == 0
    [observation] = payload["test_observations"]
    assert observation["status"] == "passed"
    assert "[default build] excluded" in observation["line"]
    assert not any(
        container.kind(command) == "observe" and container.tags(command) == ""
        for _container, command in container.calls
    )


@pytest.mark.parametrize(
    ("default_files", "tagged_files", "message"),
    [
        pytest.param("old_test.go", "old_test.go", "compiled by no build",
                     id="no-build"),
        # An attack file the default build compiles but the setting's build
        # does not (a negated constraint) is not observed where the feature
        # lives: refused.
        pytest.param("old_test.go/breach_test.go", "old_test.go",
                     "but not by build with -tags widgets", id="negated"),
    ],
)
def test_attack_file_not_observable_under_every_build_is_a_channel_failure(
    monkeypatch, clean_base, default_files, tagged_files, message,
):
    container = GoContainer(
        files={},
        suites={
            ("candidate", ""): (0, BREACH_SUITE),
            ("candidate", "widgets"): (0, OLD_SUITE),
            ("baseline", ""): (0, OLD_SUITE),
            ("baseline", "widgets"): (0, OLD_SUITE),
        },
        lists={
            ("", "."): _list_line(default_files),
            ("widgets", "."): _list_line(tagged_files),
        },
        observations={"": _attack("pass"), "widgets": _attack("pass")},
    )

    rc, payload = _run(monkeypatch, container,
                       _breach({**_plain_params(), **_settings("widgets")}))

    assert rc == 2
    assert payload["breach_observation_failure"]["kind"] == "channel"
    assert message in payload["breach_observation_failure"]["detail"]
    assert not any(
        container.kind(command) == "observe"
        for _container, command in container.calls
    )


def test_breach_round_without_settings_sends_the_same_commands(
    monkeypatch, clean_base,
):
    container = GoContainer(
        files={},
        suites={("candidate", ""): (0, BREACH_SUITE),
                ("baseline", ""): (0, OLD_SUITE)},
        observations={"": _attack("pass")},
    )

    rc, payload = _run(monkeypatch, container, _breach(_plain_params()))

    assert rc == 0
    assert container.calls == [
        ("candidate", GO_GATE),
        ("baseline", GO_GATE),
        ("candidate", "cd /app && go list -f '{{.ImportPath}}' ."),
        ("candidate",
         f"cd /app && go test -json . -run '^{_ATTACK}$' -count=1"),
    ]
    assert payload["test_observations"][0]["line"] == _record("pass", _ATTACK)
