# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A declared test-support module that Jest did not take is not selected.

A slice may declare a weak-named module under the test tree (no ``.test`` or
``.spec`` in its name) that holds no tests of its own and that a declared test
file imports and calls.  Jest does not take such a file even when it is named
on the command line: it prints its no-tests message and exits 1.  The gate
names the file ``status=not_selected`` only when every condition holds: the
file is present and weak-named, Jest printed exactly its no-tests message for
it, and a declared test file of the same slice passed with tests in the same
gate and imports the module by a static relative import whose binding it
calls.  Every other case fails as before.  Each negative test below is the
positive fixture with exactly one condition broken.
"""

from __future__ import annotations

import base64
import re
import shlex

import pytest

from crucible.products.deepswe.runners import deepswe_dev_verify as runner
from crucible.products.deepswe.runners import dev_verify_outcome as outcome


_STRONG = "test/widget.test.ts"
_WEAK = "test/shapes/widgetCases.ts"
_WEAK_JS = "test/shapes/widgetCases.js"
_STEM = "test/shapes/widgetCases"
# Every file of the module's stem a resolver may load instead of it.
_SAME_STEM_EXTENSIONS = (
    "", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts",
    ".json", ".node",
)
_OTHER_WEAK = "test/shapes/otherCases.ts"
_NOT_SELECTED = "status=not_selected"
_IMPORTER = (
    "import { describe, expect, it } from '@jest/globals';\n"
    "import { runCases } from './shapes/widgetCases.js';\n"
    "\n"
    "describe('widget', () => {\n"
    "  runCases();\n"
    "  it('renders', () => {\n"
    "    expect(1).toBe(1);\n"
    "  });\n"
    "});\n"
)
_MODULE = (
    "import { expect, it } from '@jest/globals';\n"
    "\n"
    "export function runCases() {\n"
    "  it('formats a case', () => {\n"
    "    expect(2).toBe(2);\n"
    "  });\n"
    "}\n"
)
_JEST_PASS = (
    f"PASS {_STRONG}\n"
    "  widget\n"
    "    ✓ formats a case (1 ms)\n"
    "    ✓ renders (1 ms)\n"
    "\n"
    "Test Suites: 1 passed, 1 total\n"
    "Tests:       3 passed, 3 total\n"
)
_JEST_FAIL = (
    f"FAIL {_STRONG}\n"
    "  ● widget › renders\n"
    "\n"
    "    expect(received).toBe(expected)\n"
    "\n"
    "Test Suites: 1 failed, 1 total\n"
    "Tests:       1 failed, 2 passed, 3 total\n"
)
_JEST_ZERO_TESTS = (
    f"FAIL {_WEAK}\n"
    "  ● Test suite failed to run\n"
    "\n"
    "    Your test suite must contain at least one test.\n"
    "\n"
    "Test Suites: 1 failed, 1 total\n"
    "Tests:       0 total\n"
)
_JEST_CONFIG_ERROR = (
    "● Validation Error:\n"
    "\n"
    "  Module ts-jest in the transform option was not found.\n"
    "\n"
    "  Configuration Documentation:\n"
    "  https://jestjs.io/docs/configuration\n"
)


def _no_tests(path: str) -> str:
    """Jest's whole output for a named file outside its test pattern."""

    return (
        "No tests found, exiting with code 1\n"
        "Run with `--passWithNoTests` to exit with code 0\n"
        "No files found in /app.\n"
        "Make sure Jest's configuration does not exclude this directory.\n"
        "To set up Jest, make sure a package.json file exists.\n"
        "Jest Documentation: https://jestjs.io/docs/configuration\n"
        f'Files: "{path}"\n'
    )


def _surface(*slices: tuple[str, tuple[str, ...]]) -> dict:
    return {
        "schema_version": "crucible.declared-verification-surface.v1",
        "slices": [
            {
                "slice_id": slice_id,
                "files_in_scope": list(paths),
                "creates_paths": [],
            }
            for slice_id, paths in slices
        ],
    }


def _parameters(surface: dict, **extra: object) -> dict:
    return {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "candidate",
            "language": "typescript",
            "dev_verify_command": "cd /app && npx --no-install jest",
        },
        "declared_verification_surface": surface,
        **extra,
    }


def _one_slice(*paths: str) -> dict:
    return _surface(("feature", paths))


def _fake_container(
    monkeypatch,
    *,
    sources: dict[str, str] | None = None,
    plays: dict[str, tuple[int, str, str]] | None = None,
    states: dict[str, object] | None = None,
    refused: frozenset[str] = frozenset(),
) -> list[str]:
    """Fake one candidate container; return every command the gate runs.

    ``sources`` are the files the bounded reader returns, ``plays`` each
    played path's ``(rc, stdout, stderr)``, and ``states`` each path's
    ``_declared_container_path_state`` answer (``safe`` by default; the
    module's other same-stem paths are ``absent``; an exception is raised).
    """

    calls: list[str] = []
    file_sources = {_STRONG: _IMPORTER, _WEAK: _MODULE}
    file_sources.update(sources or {})
    file_plays = {
        _STRONG: (0, _JEST_PASS, ""),
        _WEAK: (1, "", _no_tests(_WEAK)),
    }
    file_plays.update(plays or {})
    path_states: dict[str, object] = {
        _STEM + extension: "absent"
        for extension in _SAME_STEM_EXTENSIONS
        if _STEM + extension != _WEAK
    }
    path_states.update(states or {})

    def fake_exec(_container_id, command, **_kwargs):
        calls.append(command)
        if "base64 <" in command:
            match = re.match(r"candidate=(\S+);", command)
            assert match is not None
            path = shlex.split(match.group(1))[0].removeprefix("/app/")
            if path in refused:
                return 41, "", ""
            if path not in file_sources:
                return 0, "absent\n", ""
            encoded = base64.b64encode(
                file_sources[path].encode("utf-8")
            ).decode("ascii")
            return 0, f"file\n{encoded}\n", ""
        words = shlex.split(command)
        (played,) = [path for path in file_plays if path in words]
        return file_plays[played]

    def fake_state(_container, path, **_kwargs):
        state = path_states.get(path, "safe")
        if isinstance(state, BaseException):
            raise state
        return state

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "run_contained_docker_exec",
        lambda container_id, command, **kwargs: fake_exec(
            container_id, command,
        ),
    )
    monkeypatch.setattr(runner, "_declared_container_path_state", fake_state)
    monkeypatch.setattr(
        runner,
        "_javascript_probe_context",
        lambda _container, path, **_kwargs: (
            "/app",
            ("npx", "--no-install", "jest"),
            "",
            path,
        ),
    )
    return calls


def _probe(surface: dict, *, parser_kind: str = "jest", **extra: object):
    return runner._run_declared_test_probes(
        "candidate",
        _parameters(surface, **extra),
        language="typescript",
        parser_kind=parser_kind,
    )


def _assert_fails_as_today(rc, values, diagnostic, path=_WEAK, status=None):
    assert rc == 2
    assert values["dev_verify_declared_test_files_structural_failures"] >= 1.0
    assert _NOT_SELECTED not in diagnostic
    assert f"path={path} status={status or 'structurally_invalid'}" in (
        diagnostic
    )


# The positive case.


def test_support_module_imported_and_called_by_a_passing_test_is_not_selected(
    monkeypatch,
):
    calls = _fake_container(monkeypatch)

    rc, values, diagnostic, _wall, reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    assert rc == 0
    assert values["dev_verify_declared_test_files_required"] == 1.0
    assert values["dev_verify_declared_test_files_executed"] == 1.0
    assert values["dev_verify_declared_test_files_passed"] == 1.0
    assert values["dev_verify_declared_test_files_failed"] == 0.0
    assert values["dev_verify_declared_test_files_structural_failures"] == 0.0
    assert not any("not_selected" in key for key in values)
    assert [item["path"] for item in reference["outcomes"]] == [_STRONG]
    lines = diagnostic.splitlines()
    # The header block, before every per-file line, as for a type-test file.
    assert lines[0] == "[crucible declared-test verification]"
    assert lines[1].startswith(f"path={_WEAK} {_NOT_SELECTED} reason=")
    assert f"declared test file {_STRONG} of slice feature" in lines[1]
    assert "passed with 3 tests in this gate" in lines[1]
    assert lines[2].startswith(f"path={_STRONG} status=passed")
    assert diagnostic.count(_NOT_SELECTED) == 1
    assert f"path={_WEAK} status=structurally_invalid" not in diagnostic
    assert f"path={_WEAK} output_tail" not in diagnostic
    # The module was played (Jest refused it) and read nowhere; the importer
    # was read, never executed beyond its own play.
    assert any(command.endswith(f"--runTestsByPath {_WEAK}") for command in calls)


def test_support_module_order_after_another_not_selected_line(monkeypatch):
    _fake_container(monkeypatch)
    type_test = "test/types/index.test-d.ts"

    rc, _values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK, type_test)
    )

    assert rc == 0
    lines = diagnostic.splitlines()
    assert lines[1].startswith(f"path={type_test} {_NOT_SELECTED}")
    assert lines[2].startswith(f"path={_WEAK} {_NOT_SELECTED}")


# The required negatives: each still fails the slice.


def test_uncollected_weak_file_with_test_blocks_no_selected_file_imports_still_fails(
    monkeypatch,
):
    module = "it('runs at module scope', () => {\n  expect(1).toBe(1);\n});\n"
    importer = _IMPORTER.replace("widgetCases", "otherCases").replace(
        "runCases", "otherRun",
    )
    _fake_container(
        monkeypatch,
        sources={_WEAK: module, _STRONG: importer},
        states={"test/shapes/otherCases.js": "absent"},
    )

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)
    assert values["dev_verify_declared_test_files_passed"] == 1.0
    assert "Jest emitted no Tests summary" in diagnostic
    assert f"path={_WEAK} output_tail:" in diagnostic


def test_slice_whose_only_declared_test_is_an_uncollected_weak_file_fails(
    monkeypatch,
):
    _fake_container(monkeypatch)

    rc, values, diagnostic, _wall, reference = _probe(_one_slice(_WEAK))

    _assert_fails_as_today(rc, values, diagnostic)
    assert values["dev_verify_declared_test_files_required"] == 1.0
    assert reference["outcomes"] == []


def test_strong_named_empty_file_still_fails(monkeypatch):
    strong_module = "test/shapes/widgetCases.test.ts"
    importer = _IMPORTER.replace(
        "./shapes/widgetCases.js", "./shapes/widgetCases.test.js",
    )
    _fake_container(
        monkeypatch,
        sources={_STRONG: importer, strong_module: _MODULE},
        plays={strong_module: (1, "", _no_tests(strong_module))},
        states={"test/shapes/widgetCases.test.js": "absent"},
    )

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, strong_module)
    )

    _assert_fails_as_today(rc, values, diagnostic, path=strong_module)


def test_absent_weak_file_still_fails(monkeypatch):
    calls = _fake_container(monkeypatch, states={_WEAK: "absent"})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic, status="runner_error")
    assert "declared candidate test file is absent" in diagnostic
    assert not any(
        command.endswith(f"--runTestsByPath {_WEAK}") for command in calls
    )


def test_file_the_runner_took_with_zero_tests_still_fails(monkeypatch):
    _fake_container(monkeypatch, plays={_WEAK: (1, _JEST_ZERO_TESTS, "")})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)


def test_crash_printing_the_marker_and_a_stack_still_fails(monkeypatch):
    crash = _no_tests(_WEAK) + (
        "TypeError: Cannot read properties of undefined (reading 'x')\n"
        "    at Object.<anonymous> (/app/node_modules/jest-cli/build/run.js:1:1)\n"
        "    at process.processTicksAndRejections (node:internal/process:1:1)\n"
    )
    _fake_container(monkeypatch, plays={_WEAK: (1, "", crash)})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)


def test_crash_with_no_summary_still_fails(monkeypatch):
    crash = (
        "node:internal/modules/cjs/loader:1 throw err;\n"
        "Error: Cannot find module 'jest-cli'\n"
    )
    _fake_container(monkeypatch, plays={_WEAK: (1, "", crash)})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)


def test_configuration_error_still_fails(monkeypatch):
    _fake_container(monkeypatch, plays={_WEAK: (1, "", _JEST_CONFIG_ERROR)})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)


# Further negatives, one condition each.


@pytest.mark.parametrize(
    ("returncode", "stdout"),
    [
        (0, _no_tests(_WEAK)),
        (2, _no_tests(_WEAK)),
        (124, _no_tests(_WEAK)),
        (1, _no_tests(_WEAK).replace(_WEAK, "test/shapes/other.ts")),
        (1, _no_tests(_WEAK) + "Test Suites: 0 total\n"),
        (1, _no_tests(_WEAK).replace("No tests found, exiting with code 1\n", "")),
        (1, _no_tests(_WEAK) + _no_tests(_WEAK)),
    ],
)
def test_output_that_is_not_exactly_the_no_tests_message_still_fails(
    monkeypatch, returncode, stdout,
):
    _fake_container(monkeypatch, plays={_WEAK: (returncode, stdout, "")})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    assert rc != 0
    assert _NOT_SELECTED not in diagnostic
    assert values["dev_verify_declared_test_files_passed"] == 1.0


def test_partner_in_another_slice_still_fails(monkeypatch):
    _fake_container(monkeypatch)

    rc, values, diagnostic, _wall, _reference = _probe(
        _surface(("first", (_STRONG,)), ("second", (_WEAK,)))
    )

    _assert_fails_as_today(rc, values, diagnostic)


def test_partner_that_failed_still_fails(monkeypatch):
    _fake_container(monkeypatch, plays={_STRONG: (1, _JEST_FAIL, "")})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    assert rc == 2
    assert _NOT_SELECTED not in diagnostic
    assert f"path={_WEAK} status=structurally_invalid" in diagnostic
    assert f"path={_STRONG} status=failed" in diagnostic


@pytest.mark.parametrize(
    "importer",
    [
        # Imported, never called.
        _IMPORTER.replace("  runCases();\n", ""),
        # Mentioned, not called.
        _IMPORTER.replace("  runCases();\n", "  void runCases.name;\n"),
        # A type-only import.
        _IMPORTER.replace("import { runCases }", "import type { runCases }"),
        # An inline type entry binds nothing.
        _IMPORTER.replace("import { runCases }", "import { type runCases }"),
        # A namespace import, called through the namespace.
        _IMPORTER.replace(
            "import { runCases }", "import * as cases",
        ).replace("  runCases();", "  cases.runCases();"),
        # A side-effect import.
        _IMPORTER.replace(
            "import { runCases } from './shapes/widgetCases.js';",
            "import './shapes/widgetCases.js';",
        ),
        # A re-export.
        _IMPORTER.replace(
            "import { runCases } from", "export { runCases } from",
        ),
        # A require call.
        _IMPORTER.replace(
            "import { runCases } from './shapes/widgetCases.js';",
            "const { runCases } = require('./shapes/widgetCases');",
        ),
        # A dynamic import.
        _IMPORTER.replace(
            "import { runCases } from './shapes/widgetCases.js';",
            "const loaded = import('./shapes/widgetCases.js');",
        ),
        # The import form inside a template literal, a string and a comment,
        # with a local function of the same name called elsewhere.
        _IMPORTER.replace(
            "import { runCases } from './shapes/widgetCases.js';",
            "const text = `\nimport { runCases } from './shapes/widgetCases.js';\n`;\n"
            "function runCases() {}",
        ),
        _IMPORTER.replace(
            "import { runCases } from './shapes/widgetCases.js';",
            "const text = \"import { runCases } from './shapes/widgetCases.js'\";\n"
            "function runCases() {}",
        ),
        _IMPORTER.replace(
            "import { runCases } from './shapes/widgetCases.js';",
            "/*\nimport { runCases } from './shapes/widgetCases.js';\n*/\n"
            "function runCases() {}",
        ),
        # A path alias and a bare package name.
        _IMPORTER.replace("'./shapes/widgetCases.js'", "'@/shapes/widgetCases.js'"),
        _IMPORTER.replace("'./shapes/widgetCases.js'", "'widget-cases'"),
        # Specifiers that do not resolve to the module exactly.
        _IMPORTER.replace("'./shapes/widgetCases.js'", "'./shapes/widgetCases'"),
        _IMPORTER.replace("'./shapes/widgetCases.js'", "'./shapes'"),
        _IMPORTER.replace("'./shapes/widgetCases.js'", "'../shapes/widgetCases.js'"),
        # Scanner fail-closed cases.
        _IMPORTER + "const open = `unterminated\n",
        _IMPORTER + "if (x) { y(); } / 2;\n",
        _IMPORTER + "const pattern = /it's\n/;\n",
    ],
)
def test_importer_without_a_called_static_relative_import_still_fails(
    monkeypatch, importer,
):
    _fake_container(monkeypatch, sources={_STRONG: importer})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)
    assert values["dev_verify_declared_test_files_passed"] == 1.0


def test_present_unsubstituted_js_file_still_fails(monkeypatch):
    _fake_container(monkeypatch, states={_WEAK_JS: "safe"})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)


def test_unsubstituted_path_state_error_still_fails(monkeypatch):
    _fake_container(
        monkeypatch, states={_WEAK_JS: ValueError("aliased path")},
    )

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)


@pytest.mark.parametrize(
    "sibling", ["", ".js", ".mjs", ".cjs", ".jsx", ".tsx", ".json", ".node"],
)
def test_present_same_stem_sibling_still_fails(monkeypatch, sibling):
    # A resolver that strips ``.js`` from the specifier may load the sibling
    # instead of the declared module, so the module's tests may never run.
    _fake_container(monkeypatch, states={_STEM + sibling: "safe"})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)


def test_tsx_module_beside_a_present_ts_file_still_fails(monkeypatch):
    weak_tsx = _STEM + ".tsx"
    _fake_container(
        monkeypatch,
        sources={weak_tsx: _MODULE},
        plays={weak_tsx: (1, "", _no_tests(weak_tsx))},
        states={weak_tsx: "safe", _WEAK: "safe"},
    )

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, weak_tsx)
    )

    _assert_fails_as_today(rc, values, diagnostic, path=weak_tsx)


def test_tsx_module_with_every_sibling_absent_is_not_selected(monkeypatch):
    weak_tsx = _STEM + ".tsx"
    _fake_container(
        monkeypatch,
        sources={weak_tsx: _MODULE},
        plays={weak_tsx: (1, "", _no_tests(weak_tsx))},
        states={weak_tsx: "safe", _WEAK: "absent"},
    )

    rc, _values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, weak_tsx)
    )

    assert rc == 0
    assert f"path={weak_tsx} {_NOT_SELECTED}" in diagnostic


def test_same_stem_directory_still_fails(monkeypatch):
    _fake_container(
        monkeypatch, states={_STEM: ValueError("not an ordinary file")},
    )

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)


# Importers in which a division and a regular expression look alike, or that
# may hold JSX text: the import form sits in a template or in JSX text, and the
# called name is a local function.  Each would read as an import to a scanner
# that guesses; each must fail closed.
_IMPORT_LINE = "import { runCases } from './shapes/widgetCases.js'\n"
_LOOKALIKE_IMPORTERS = [
    # A regular expression after ``if (...)`` that holds a backtick.
    "import { describe, it } from '@jest/globals';\n"
    "function runCases() {}\n"
    "if (true) /`/.test('a');\n"
    "const doc = `\n" + _IMPORT_LINE + "`;\n"
    "if (true) /`/.test('a');\n"
    "describe('w', () => { runCases(); it('a', () => {}); });\n",
    # A regular expression right after a division operator.
    "import { describe, it } from '@jest/globals';\n"
    "function runCases() {}\n"
    "const k = 1 / /`/.source.length;\n"
    "const doc = `\n" + _IMPORT_LINE + "`;\n"
    "const m = 1 / /`/.source.length;\n"
    "describe('w', () => { runCases(); it('a', () => {}); });\n",
    # A division after a non-null mark.
    "import { describe, it } from '@jest/globals';\n"
    "function runCases() {}\n"
    "const n = 2;\n"
    "const k = n! / 1; const doc = `/\n" + _IMPORT_LINE
    + "`; const m = n! / 1; const e = `/\n"
    "// `;\n"
    "describe('w', () => { runCases(); it('a', () => {}); });\n",
    # The import form as JSX text.
    "import { describe, it } from '@jest/globals';\n"
    "function runCases() {}\n"
    "const view = (\n"
    "  <p>\n"
    "import runCases from './shapes/widgetCases.js'\n"
    "  </p>); const half = 1 / 2;\n"
    "describe('w', () => { runCases(); it('a', () => {}); });\n",
]


@pytest.mark.parametrize("importer", _LOOKALIKE_IMPORTERS)
def test_import_lookalike_outside_code_still_fails(monkeypatch, importer):
    _fake_container(monkeypatch, sources={_STRONG: importer})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)
    assert values["dev_verify_declared_test_files_passed"] == 1.0


@pytest.mark.parametrize("importer", _LOOKALIKE_IMPORTERS)
def test_import_lookalike_gives_no_specifier(importer):
    assert outcome.js_called_relative_import_specifiers(importer) == ()


def test_type_arguments_and_comparisons_still_read():
    source = _IMPORTER + (
        "const names: Array<string> = [];\n"
        "for (let i = 0; i < names.length; i++) {}\n"
        "const flag = names[0] < 'b';\n"
    )

    assert outcome.js_called_relative_import_specifiers(source) == (
        "./shapes/widgetCases.js",
    )


def test_unreadable_partner_still_fails(monkeypatch):
    _fake_container(monkeypatch, refused=frozenset({_STRONG}))

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)


def test_exact_specifier_with_the_module_extension_is_not_selected(
    monkeypatch,
):
    importer = _IMPORTER.replace(
        "'./shapes/widgetCases.js'", "'./shapes/widgetCases.ts'",
    )
    _fake_container(monkeypatch, sources={_STRONG: importer})

    rc, _values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    assert rc == 0
    assert f"path={_WEAK} {_NOT_SELECTED}" in diagnostic


@pytest.mark.parametrize("parser_kind", ["vitest", "mocha", "node-tap"])
def test_other_runners_are_unchanged(monkeypatch, parser_kind):
    passing = {
        "vitest": " Test Files  1 passed (1)\n      Tests  3 passed (3)\n",
        "mocha": "  3 passing (1ms)\n",
        "node-tap": (
            "TAP version 13\n1..1\nok 1 - widget\n# tests 1\n# pass 1\n"
            "# fail 0\n"
        ),
    }[parser_kind]
    _fake_container(monkeypatch, plays={_STRONG: (0, passing, "")})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK), parser_kind=parser_kind,
    )

    assert rc == 2
    assert _NOT_SELECTED not in diagnostic
    assert f"path={_WEAK} status=structurally_invalid" in diagnostic
    assert values["dev_verify_declared_test_files_structural_failures"] == 1.0


# The next cumulative gate.


def test_next_gate_plays_an_unbound_exempted_module_afresh(monkeypatch):
    surface = _one_slice(_STRONG, _WEAK)
    calls = _fake_container(monkeypatch)
    _rc, _values, _diagnostic, _wall, reference = _probe(surface)
    calls.clear()

    rc, values, diagnostic, _wall, next_reference = _probe(
        surface, accepted_declared_verification_reference=reference,
    )

    assert rc == 0
    assert values["dev_verify_declared_test_accepted_files_compared"] == 1.0
    assert f"path={_WEAK} {_NOT_SELECTED}" in diagnostic
    assert [item["path"] for item in next_reference["outcomes"]] == [_STRONG]
    assert any(command.endswith(f"--runTestsByPath {_WEAK}") for command in calls)


def test_unbound_strong_named_predecessor_still_fails(monkeypatch):
    surface = _one_slice(_STRONG, _WEAK)
    _fake_container(monkeypatch)
    _rc, _values, _diagnostic, _wall, reference = _probe(surface)
    other = "test/other.test.ts"
    stale = runner.accepted_verification_reference_payload(
        predecessor_surface=_one_slice(_STRONG, other),
        language="typescript",
        parser_kind="jest",
        outcomes=(
            (item["path"], item["command_sha256"], item["outcome"])
            for item in reference["outcomes"]
        ),
    )

    with pytest.raises(ValueError, match="does not bind every predecessor"):
        _probe(
            _one_slice(_STRONG, other),
            accepted_declared_verification_reference=stale,
        )


# The marker.


@pytest.mark.parametrize("stream", ["stdout", "stderr"])
def test_marker_is_exactly_the_no_tests_message(stream):
    text = "\x1b[1m" + _no_tests(_WEAK).replace("\n", "\x1b[22m\n", 1)
    stdout, stderr = (text, "") if stream == "stdout" else ("", text)

    assert outcome.jest_reported_no_tests(stdout, stderr, 1, _WEAK) is True


@pytest.mark.parametrize("missing", range(7))
def test_marker_needs_every_line(missing):
    lines = _no_tests(_WEAK).splitlines()
    del lines[missing]

    assert outcome.jest_reported_no_tests(
        "\n".join(lines) + "\n", "", 1, _WEAK,
    ) is False


@pytest.mark.parametrize("returncode", [0, 2, 124, 125, 137])
def test_marker_needs_return_code_one(returncode):
    assert outcome.jest_reported_no_tests(
        _no_tests(_WEAK), "", returncode, _WEAK,
    ) is False


def test_marker_refuses_an_extra_line_and_another_path():
    assert outcome.jest_reported_no_tests(
        _no_tests(_WEAK) + "Tests: 0 total\n", "", 1, _WEAK,
    ) is False
    assert outcome.jest_reported_no_tests(
        _no_tests(_WEAK), "", 1, "test/shapes/other.ts",
    ) is False
    assert outcome.jest_reported_no_tests("", "", 1, _WEAK) is False


# The scanner.


def test_called_import_specifiers_of_the_positive_importer():
    assert outcome.js_called_relative_import_specifiers(_IMPORTER) == (
        "./shapes/widgetCases.js",
    )


def test_default_and_aliased_bindings_count_when_called():
    source = (
        "import cases, { run as go } from '../cases.js'\n"
        "import { other } from './other.js'\n"
        "go()\n"
    )

    assert outcome.js_called_relative_import_specifiers(source) == (
        "../cases.js",
    )


def test_mask_keeps_length_and_newlines():
    source = "const a = 'x\\'y'; // note\n/* a\nb */ const r = /[/]x/g;\n`t ${a} u`;\n"
    masked = outcome.js_mask_source(source)

    assert masked is not None
    assert len(masked) == len(source)
    assert [i for i, c in enumerate(masked) if c == "\n"] == [
        i for i, c in enumerate(source) if c == "\n"
    ]
    lines = masked.splitlines()
    assert lines[0] == "const a = '    '; //     "
    assert lines[1] == "/*  "
    assert lines[2] == "  */ const r = /    /g;"
    assert lines[3] == "`  ${a}  `;"


@pytest.mark.parametrize(
    "source",
    [
        "/* open",
        "const s = 'open\n';",
        "const t = `open",
        "const t = `${open",
        "if (a) {} / 2",
        "const r = /open\n/;",
        "x++ / 2",
        "f(a) / 2",
        "if (a) /x/.test(b)",
        "n! / 2",
    ],
)
def test_mask_fails_closed(source):
    assert outcome.js_mask_source(source) is None
    assert outcome.js_called_relative_import_specifiers(source) == ()


# The import header.  An import counts only when it stands in the importer's
# leading lines, read by an exact grammar; anything the grammar does not know
# ends the header, and a few inputs refuse the whole file.  Each negative below
# has a control that differs only in the refused element and does read the
# import, so each test fails when its refusal is missing.


_SPECIFIER = ("./shapes/widgetCases.js",)
_HEADER_IMPORT = "import { runCases } from './shapes/widgetCases.js';\n"
_LOCAL_RUN = "function runCases() {}\n"
_CALL_LINE = "describe('w', () => { runCases(); it('a', () => {}); });\n"


def _read(text: str) -> tuple[str, ...]:
    return outcome.js_called_relative_import_specifiers(text)


def _assert_refused_with_control(refused: str, control: str) -> None:
    assert _read(control) == _SPECIFIER
    assert _read(refused) == ()


def test_header_refuses_a_directive_with_code_after_the_string():
    _assert_refused_with_control(
        "'use strict'; const doc = `\n" + _HEADER_IMPORT + "`;\n"
        + _LOCAL_RUN + _CALL_LINE,
        "'use strict';\n" + _HEADER_IMPORT + _CALL_LINE,
    )


def test_header_refuses_a_directive_with_a_backslash():
    # The backslash continues the string over the next line end.
    _assert_refused_with_control(
        "'use strict\\\n" + _HEADER_IMPORT + "';\n" + _LOCAL_RUN + _CALL_LINE,
        "'use strict'\n" + _HEADER_IMPORT + _CALL_LINE,
    )


def test_header_refuses_code_after_a_line_start_block_comment():
    _assert_refused_with_control(
        "/* note */ const doc = `\n" + _HEADER_IMPORT + "`;\n"
        + _LOCAL_RUN + _CALL_LINE,
        "/* note */\n" + _HEADER_IMPORT + _CALL_LINE,
    )


def test_header_refuses_an_unclosed_block_comment():
    refused = _HEADER_IMPORT + "/* open\n" + _CALL_LINE

    assert outcome.js_import_header(refused) is None
    assert outcome.js_import_header(_HEADER_IMPORT + "/* shut */\n") is not None
    assert _read(refused) == ()


def test_header_refuses_code_after_an_accepted_import():
    _assert_refused_with_control(
        "import { runCases } from './shapes/widgetCases.js'; runCases();\n",
        _HEADER_IMPORT + "runCases();\n",
    )
    _assert_refused_with_control(
        "import { runCases } from './shapes/widgetCases.js' /* c */\n"
        + _CALL_LINE,
        "import { runCases } from './shapes/widgetCases.js' // c\n"
        + _CALL_LINE,
    )


def test_header_refuses_a_backslash_in_a_specifier():
    _assert_refused_with_control(
        "import { runCases } from './shapes\\u002fwidgetCases.js';\n"
        + _CALL_LINE,
        _HEADER_IMPORT + _CALL_LINE,
    )


_MULTI_LINE_CLAUSE = (
    "import {\n"
    "  other,\n"
    "  runCases,\n"
    "} from './shapes/widgetCases.js';\n"
)


def test_header_refuses_a_comment_inside_a_multi_line_clause():
    control = _MULTI_LINE_CLAUSE + _CALL_LINE
    _assert_refused_with_control(
        control.replace("  other,\n", "  other, // note\n"), control,
    )
    _assert_refused_with_control(
        control.replace("  other,\n", "  /* note */ other,\n"), control,
    )


def test_header_refuses_a_quoted_name_inside_a_multi_line_clause():
    control = _MULTI_LINE_CLAUSE + _CALL_LINE
    _assert_refused_with_control(
        control.replace("  runCases,\n", "  'runCases' as runCases,\n"),
        control,
    )


def test_header_refuses_a_dynamic_import():
    _assert_refused_with_control(
        "import('./other.js');\n" + _HEADER_IMPORT + _CALL_LINE,
        _HEADER_IMPORT + _CALL_LINE,
    )


def test_header_refuses_import_meta():
    _assert_refused_with_control(
        "import.meta.url;\n" + _HEADER_IMPORT + _CALL_LINE,
        _HEADER_IMPORT + _CALL_LINE,
    )


def test_header_refuses_import_equals_require():
    _assert_refused_with_control(
        "import runCases = require('./shapes/widgetCases.js');\n" + _CALL_LINE,
        "import runCases from './shapes/widgetCases.js';\n" + _CALL_LINE,
    )


def test_header_type_import_binds_nothing():
    _assert_refused_with_control(
        "import type { runCases } from './shapes/widgetCases.js';\n"
        + _CALL_LINE,
        _HEADER_IMPORT + _CALL_LINE,
    )


def test_header_all_type_clause_binds_nothing():
    _assert_refused_with_control(
        "import { type runCases } from './shapes/widgetCases.js';\n"
        + _CALL_LINE,
        _HEADER_IMPORT + _CALL_LINE,
    )


def test_header_type_entry_of_a_mixed_clause_binds_nothing():
    _assert_refused_with_control(
        "import { type runCases, other } from './shapes/widgetCases.js';\n"
        + _CALL_LINE,
        "import { runCases, other } from './shapes/widgetCases.js';\n"
        + _CALL_LINE,
    )


def test_header_side_effect_import_binds_nothing():
    # No name is bound, so the call of a global of the same name is not one.
    _assert_refused_with_control(
        "import './shapes/widgetCases.js';\n" + _CALL_LINE,
        _HEADER_IMPORT + _CALL_LINE,
    )


def test_header_namespace_import_binds_nothing():
    _assert_refused_with_control(
        "import * as runCases from './shapes/widgetCases.js';\n" + _CALL_LINE,
        "import runCases from './shapes/widgetCases.js';\n" + _CALL_LINE,
    )


def test_header_refuses_import_defer():
    _assert_refused_with_control(
        "import defer, { runCases } from './shapes/widgetCases.js';\n"
        + _CALL_LINE,
        "import cases, { runCases } from './shapes/widgetCases.js';\n"
        + _CALL_LINE,
    )
    assert _read(
        "import defer * as runCases from './shapes/widgetCases.js';\n"
        + _CALL_LINE
    ) == ()


def test_header_refuses_import_source():
    _assert_refused_with_control(
        "import source runCases from './shapes/widgetCases.js';\n"
        + _CALL_LINE,
        "import runCases from './shapes/widgetCases.js';\n" + _CALL_LINE,
    )
    _assert_refused_with_control(
        "import source, { runCases } from './shapes/widgetCases.js';\n"
        + _CALL_LINE,
        "import cases, { runCases } from './shapes/widgetCases.js';\n"
        + _CALL_LINE,
    )


def test_header_refuses_an_import_followed_by_a_with_clause():
    refused = (
        "import { runCases } from './shapes/widgetCases.js'\n"
        "with { type: 'json' };\n" + _CALL_LINE
    )

    assert outcome.js_import_header(refused) is None
    _assert_refused_with_control(refused, _HEADER_IMPORT + _CALL_LINE)


def test_header_refuses_a_byte_order_mark():
    refused = "\ufeff" + _HEADER_IMPORT + _CALL_LINE

    assert outcome.js_import_header(refused) is None
    _assert_refused_with_control(refused, _HEADER_IMPORT + _CALL_LINE)


def test_header_refuses_a_hashbang_after_offset_zero():
    refused = _HEADER_IMPORT + "#!/usr/bin/env node\n" + _CALL_LINE

    assert outcome.js_import_header(refused) is None
    _assert_refused_with_control(refused, _HEADER_IMPORT + _CALL_LINE)


@pytest.mark.parametrize("comment", ["<!-- note\n", "--> note\n"])
def test_header_refuses_html_like_comments(comment):
    refused = _HEADER_IMPORT + comment + _CALL_LINE

    assert outcome.js_import_header(refused) is None
    _assert_refused_with_control(refused, _HEADER_IMPORT + _CALL_LINE)


@pytest.mark.parametrize(
    "separator", ["\f", "\v", "\x1c", "\x1d", "\x1e", "\x85"],
)
def test_header_reads_a_line_comment_to_its_line_feed(separator):
    # None of these ends a line in the language; a split that took them as
    # line ends would read the rest of the comment as an import.
    _assert_refused_with_control(
        "// note" + separator + _HEADER_IMPORT + _LOCAL_RUN + _CALL_LINE,
        "// note\n" + _HEADER_IMPORT + _CALL_LINE,
    )


@pytest.mark.parametrize("terminator", ["\r", "\u2028", "\u2029"])
def test_header_refuses_a_line_terminator_other_than_a_line_feed(terminator):
    refused = _HEADER_IMPORT + "// note" + terminator + "x\n" + _CALL_LINE

    assert outcome.js_import_header(refused) is None
    _assert_refused_with_control(refused, _HEADER_IMPORT + _CALL_LINE)


def test_header_accepts_crlf_line_ends():
    text = (_HEADER_IMPORT + "\n" + _CALL_LINE).replace("\n", "\r\n")

    assert _read(text) == _SPECIFIER


# A module-mock call of the runner replaces the module; the real one is then
# never loaded, whatever the header imports.


@pytest.mark.parametrize(
    "mock",
    [
        "jest.mock('./shapes/widgetCases.js', () => ({ runCases() {} }));\n",
        "jest.mock(\"./shapes/widgetCases.js\");\n",
        "jest.mock(`./shapes/widgetCases.js`);\n",
        "jest.mock('./shapes/widgetCases');\n",
        "jest.doMock('./shapes/widgetCases.js');\n",
        "jest.unstable_mockModule('./shapes/widgetCases.js', () => ({}));\n",
        "jest.setMock('./shapes/widgetCases.js', {});\n",
        "jest.mock(\n  './shapes/widgetCases.js',\n);\n",
    ],
)
def test_module_mock_of_the_same_specifier_gives_no_specifier(mock):
    _assert_refused_with_control(
        _HEADER_IMPORT + mock + _CALL_LINE,
        _HEADER_IMPORT + "jest.mock('./other.js');\n" + _CALL_LINE,
    )


def test_module_mock_of_the_same_specifier_still_fails(monkeypatch):
    importer = _IMPORTER.replace(
        "\ndescribe(", "\njest.mock('./shapes/widgetCases.js');\ndescribe(",
    )
    _fake_container(monkeypatch, sources={_STRONG: importer})

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)
    assert values["dev_verify_declared_test_files_passed"] == 1.0


# Inputs in which an import line inside a real template literal was read as an
# import by a whole-file scanner.  Each now gives no specifier because the
# line does not stand in the header.
_TEMPLATE_IMPORT_TRACES = {
    "regex_after_a_paren": (
        "import { describe, it } from '@jest/globals';\n"
        "function runCases() {}\n"
        "if (true) /`/.test('a');\n"
        "const doc = `\n" + _IMPORT_LINE + "`;\n"
        "if (true) /`/.test('a');\n"
        "describe('w', () => { runCases(); it('a', () => {}); });\n"
    ),
    "line_comment_ended_by_a_lone_cr": (
        "import { describe, it } from '@jest/globals';\n"
        "function runCases() {}\n"
        "// note\rconst doc = `\n" + _IMPORT_LINE + "`;\n"
        "// `\n"
        "describe('w', () => { runCases(); it('a', () => {}); });\n"
    ),
    "line_comment_ended_by_u2028": (
        "import { describe, it } from '@jest/globals';\n"
        "function runCases() {}\n"
        "// note\u2028const doc = `\n" + _IMPORT_LINE + "`;\n"
        "// `\n"
        "describe('w', () => { runCases(); it('a', () => {}); });\n"
    ),
    "line_comment_ended_by_u2029": (
        "import { describe, it } from '@jest/globals';\n"
        "function runCases() {}\n"
        "// note\u2029const doc = `\n" + _IMPORT_LINE + "`;\n"
        "// `\n"
        "describe('w', () => { runCases(); it('a', () => {}); });\n"
    ),
    "regex_after_export_default": (
        "import { describe, it } from '@jest/globals';\n"
        "function runCases() {}\n"
        "export default /`/;\n"
        "const doc = `\n" + _IMPORT_LINE + "`;\n"
        "// `\n"
        "describe('w', () => { runCases(); it('a', () => {}); });\n"
    ),
    "division_after_a_keyword_named_property": (
        "import { describe, it } from '@jest/globals';\n"
        "function runCases() {}\n"
        "const o = { return: 2 };\n"
        "const k = o.return / 1 + `/\n" + _IMPORT_LINE + "`;\n"
        "// `\n"
        "describe('w', () => { runCases(); it('a', () => {}); });\n"
    ),
}


@pytest.mark.parametrize("name", sorted(_TEMPLATE_IMPORT_TRACES))
def test_import_line_inside_a_template_gives_no_specifier(name):
    assert _read(_TEMPLATE_IMPORT_TRACES[name]) == ()


@pytest.mark.parametrize("name", sorted(_TEMPLATE_IMPORT_TRACES))
def test_import_line_inside_a_template_still_fails(monkeypatch, name):
    _fake_container(
        monkeypatch, sources={_STRONG: _TEMPLATE_IMPORT_TRACES[name]},
    )

    rc, values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    _assert_fails_as_today(rc, values, diagnostic)


# Positives: the shapes the header grammar must read.


def _long_importer() -> str:
    header = []
    for index in range(12):
        header.append(f"import part{index} from '../lib/part{index}.js';\n")
        if index % 4 == 3:
            header.append("\n")
    header.append("import runCases from './shapes/widgetCases.js';\n")
    for index in range(10):
        header.append(
            f"import {{ named{index}, other{index} as alias{index} }} "
            f"from './helpers/named{index}.js';\n"
        )
    header.append("\n")
    body = []
    for index in range(60):
        body.append(
            f"const text{index} = `row ${{part0}} ${{'x' + {index}}} done`;\n"
            f"const block{index} = `\n"
            f"  line one {index}\n"
            f"  line ${{named0}} two\n"
            f"`;\n"
            f"// a note about row {index}\n"
            f"const value{index} = [{index}, '{index}', \"q\"];\n"
            f"\n"
        )
    return (
        "".join(header)
        + "".join(body)
        + "describe('widget', () => {\n"
        "  runCases();\n"
        "  it('renders', () => {\n"
        "    expect(`${text0}`).toBeTruthy();\n"
        "  });\n"
        "});\n"
    )


def test_long_importer_with_a_leading_import_run_is_read():
    importer = _long_importer()

    assert importer.count("\n") > 500
    assert importer.count("`") > 170
    header = outcome.js_import_header(importer)
    assert header is not None
    imports, end = header
    assert len(imports) == 23
    assert importer[end:].startswith("const text0 = `")
    assert _read(importer) == _SPECIFIER


def test_long_importer_with_a_leading_import_run_is_not_selected(monkeypatch):
    _fake_container(monkeypatch, sources={_STRONG: _long_importer()})

    rc, _values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    assert rc == 0
    assert f"path={_WEAK} {_NOT_SELECTED}" in diagnostic


def test_line_start_block_comment_inside_the_leading_run_is_read():
    text = (
        "/*\n * A banner.\n */\n"
        "import { describe, it } from '@jest/globals';\n"
        "  /* between */  \n"
        + _HEADER_IMPORT + _CALL_LINE
    )

    assert _read(text) == _SPECIFIER


def test_line_comment_line_inside_the_leading_run_is_read():
    text = (
        "// first\n"
        "import { describe, it } from '@jest/globals';\n"
        "\n"
        "  // between: import { x } from './x.js'\n"
        + _HEADER_IMPORT + _CALL_LINE
    )

    assert _read(text) == _SPECIFIER


def test_import_below_the_header_gives_no_specifier():
    _assert_refused_with_control(
        "import { describe, it } from '@jest/globals';\n"
        "const ready = true;\n" + _HEADER_IMPORT + _CALL_LINE,
        "import { describe, it } from '@jest/globals';\n"
        + _HEADER_IMPORT + "const ready = true;\n" + _CALL_LINE,
    )


# Accepted residual: the name of the import also used in the same file as an
# object or class member, a type member, or a member call split from its dot,
# while the import itself is never called.  The call check is a plain rule
# (the bound name, not after a word character, ``$`` or ``.``, then ``(``), so
# each of these shapes counts as the call.  TypeScript removes an import whose
# bindings are never referenced as values, so in these shapes the module would
# not be loaded.  The tests below document that accepted residual: they assert
# that the rule accepts each shape, so a change of the rule shows up here.
_NO_CALL_BODY = "describe('w', () => { it('a', () => {}); });\n"
_MEMBER_RESIDUAL = {
    "object_method": (
        "const harness = { runCases() {} };\nharness.runCases();\n"
    ),
    "object_method_with_parameters": (
        "const harness = {\n  runCases(a, b = (1)) {\n    return a;\n  },\n};\n"
    ),
    "object_getter": "const harness = { get runCases() { return 1; } };\n",
    "class_method": "class Harness {\n  static runCases() {}\n}\n",
    "class_overload_without_a_type": (
        "class Harness {\n  runCases();\n  runCases(a?: number) {}\n}\n"
    ),
    "class_modifier_overload": (
        "class Harness {\n  public runCases();\n  public runCases(a?: number) {}\n}\n"
    ),
    "abstract_member": (
        "abstract class Harness {\n  abstract runCases(): void;\n}\n"
    ),
    "private_member": (
        "class Harness {\n  #runCases() {}\n  go() { this.#runCases(); }\n}\n"
    ),
    "interface_member": "interface Shape {\n  runCases(): void;\n}\n",
    "interface_member_without_a_type": (
        "interface Shape {\n  size: number\n  runCases()\n}\n"
    ),
    "type_alias_member": "type Shape = { runCases(); };\n",
    "annotation_member": "let shape: { runCases(): void };\n",
    "dot_at_a_line_end": "const harness = { go() {} };\nharness.\n  runCases();\n",
    "optional_chain_with_spaces": "const harness = { go() {} };\nharness ?. runCases();\n",
    "type_literal_after_an_arrow": "type Factory = () => { runCases() };\n",
    "type_literal_after_a_type_predicate": (
        "function isShape(x: unknown): x is { runCases() } {\n  return true;\n}\n"
    ),
    "interface_whose_head_holds_a_brace": (
        "interface Base<T> { item: T }\n"
        "interface Shape extends Base<{ id: string }> {\n  runCases()\n}\n"
    ),
    "line_comment_between_the_dot_and_the_name": (
        "const harness = { go() {} };\nharness. // the shared runner\n  runCases();\n"
    ),
    "block_comment_between_the_dot_and_the_name": (
        "const harness = { go() {} };\nharness./* c */runCases();\n"
    ),
}


@pytest.mark.parametrize("name", sorted(_MEMBER_RESIDUAL))
def test_accepted_residual_member_of_the_imported_name_counts_as_the_call(name):
    """Documents an accepted residual: a same-named member counts as the call.

    The import is never called; only a member, type member or split member
    call of the same name is followed by ``(``.  The plain rule accepts it.
    """

    assert _read(_HEADER_IMPORT + _MEMBER_RESIDUAL[name] + _NO_CALL_BODY) == (
        _SPECIFIER
    )


@pytest.mark.parametrize("name", sorted(_MEMBER_RESIDUAL))
def test_accepted_residual_member_of_the_imported_name_is_not_selected(
    monkeypatch, name,
):
    """Documents an accepted residual through the gate: the module is exempted.

    The same shapes as the unit test above; the gate gives the module the
    ``not_selected`` line although the import is never called.
    """

    importer = (
        "import { describe, expect, it } from '@jest/globals';\n"
        + _HEADER_IMPORT + "\n" + _MEMBER_RESIDUAL[name] + _NO_CALL_BODY
    )
    _fake_container(monkeypatch, sources={_STRONG: importer})

    rc, _values, diagnostic, _wall, _reference = _probe(
        _one_slice(_STRONG, _WEAK)
    )

    assert rc == 0
    assert f"path={_WEAK} {_NOT_SELECTED}" in diagnostic


@pytest.mark.parametrize(
    "call",
    [
        "const result = { value: runCases() };\n",
        "const result = { go: () => runCases() };\n",
        "class Harness {\n  value = runCases();\n}\n",
        "function setup(): void {\n  runCases();\n}\n",
        "const text = `${runCases()}`;\n",
        "const harness = { go() { runCases(); } };\n",
        "if (ready) {\n  runCases();\n} else {\n  runCases();\n}\n",
        # A call followed by a colon: in a conditional expression, and as a
        # case label.
        "const value = ready ? runCases() : 0;\n",
        "switch (kind) {\n  case runCases():\n    break;\n}\n",
        # A call directly in a case block.
        "switch (kind) {\n  case 1: {\n    runCases();\n    break;\n  }\n}\n",
        # A call inside JSX attribute braces.
        "const view = <Widget value={runCases()} hidden />;\n",
    ],
)
def test_real_calls_in_ordinary_positions_are_read(call):
    assert _read(_HEADER_IMPORT + call + _NO_CALL_BODY) == _SPECIFIER
