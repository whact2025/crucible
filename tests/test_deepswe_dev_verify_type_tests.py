# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A declared type-test file (``*.test-d.ts``) is reported, never probed.

Such a file is checked by a type checker, not run by the JavaScript or
TypeScript test runner, so a per-file runner probe of it has no summary to
give whatever the code is.  The gate names it as declared and not probed; the
full suite, every other declared file and an absent declared file keep their
handling.
"""

from __future__ import annotations

import io
import json
from types import SimpleNamespace

import pytest

from crucible.products.deepswe.runners import deepswe_dev_verify as runner
from crucible.workflows import tier


_ORDINARY = "test/unit/widget.test.ts"
_TYPE_TEST = "test/types/index.test-d.ts"
_MOCHA_PASS = "  1 passing (1ms)\n"
_MOCHA_FAIL = (
    "  0 passing (1ms)\n"
    "  1 failing\n\n"
    "  1) widget suite\n"
    "       renders a label:\n"
    "     AssertionError: expected a label\n"
)
_NOT_PROBED = "status=not_selected"


def _surface(*paths: str) -> dict:
    return {
        "schema_version": "crucible.declared-verification-surface.v1",
        "slices": [{
            "slice_id": "declared-tests",
            "files_in_scope": list(paths),
            "creates_paths": [],
        }],
    }


def _parameters(surface: dict) -> dict:
    return {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "candidate",
            "language": "typescript",
            "dev_verify_command": "cd /app && npx mocha test/unit",
        },
        "declared_verification_surface": surface,
    }


def _fake_container(
    monkeypatch,
    *,
    ordinary_output: str = _MOCHA_PASS,
    absent: frozenset[str] = frozenset(),
) -> list[str]:
    """Fake one candidate container; return every command the gate runs."""

    calls: list[str] = []

    def fake_exec(_container_id, command, **_kwargs):
        calls.append(command)
        if _ORDINARY in command:
            failed = ordinary_output != _MOCHA_PASS
            return int(failed), ordinary_output, ""
        if _TYPE_TEST in command or "test-d" in command:
            # What a runner gives for a file it does not run: no summary.
            return 1, "", "no tests found\n"
        return 0, _MOCHA_PASS, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "run_contained_docker_exec",
        lambda container_id, command, **kwargs: fake_exec(
            container_id, command,
        ),
    )
    monkeypatch.setattr(
        runner,
        "_declared_container_path_state",
        lambda _container, path, **_kwargs: (
            "absent" if path in absent else "safe"
        ),
    )
    monkeypatch.setattr(
        runner,
        "_javascript_probe_context",
        lambda _container, path, **_kwargs: (
            "/app",
            ("npx", "--no-install", "mocha"),
            "",
            path,
        ),
    )
    return calls


def _run_runner(parameters: dict) -> tuple[int, dict]:
    stdout = io.StringIO()
    rc = runner.main(
        stdin=io.StringIO(json.dumps({"parameters": parameters})),
        stdout=stdout,
    )
    return rc, json.loads(stdout.getvalue())


def _probe(surface: dict):
    return runner._run_declared_test_probes(
        "candidate",
        _parameters(surface),
        language="typescript",
        parser_kind="mocha",
    )


def test_type_test_file_is_reported_and_ordinary_file_is_probed(monkeypatch):
    calls = _fake_container(monkeypatch)

    rc, values, diagnostic, _wall, reference = _probe(
        _surface(_ORDINARY, _TYPE_TEST)
    )

    assert rc == 0
    assert values["dev_verify_declared_test_files_required"] == 1.0
    assert values["dev_verify_declared_test_files_executed"] == 1.0
    assert values["dev_verify_declared_test_files_passed"] == 1.0
    assert values["dev_verify_declared_test_files_failed"] == 0.0
    assert values["dev_verify_declared_test_files_structural_failures"] == 0.0
    assert [item["path"] for item in reference["outcomes"]] == [_ORDINARY]
    assert f"path={_ORDINARY} status=passed" in diagnostic
    assert diagnostic.count(_NOT_PROBED) == 1
    assert f"path={_TYPE_TEST} {_NOT_PROBED} reason=" in diagnostic
    assert all(_TYPE_TEST not in command for command in calls)


def test_passing_suite_and_ordinary_probe_pass_the_gate(monkeypatch):
    calls = _fake_container(monkeypatch)

    rc, payload = _run_runner(
        _parameters(_surface(_ORDINARY, _TYPE_TEST))
    )

    assert rc == 0
    assert payload["values"]["dev_verify_declared_test_files_passed"] == 1.0
    assert payload["values"][
        "dev_verify_declared_test_files_structural_failures"
    ] == 0.0
    assert f"path={_TYPE_TEST} {_NOT_PROBED}" in payload["raw_output"]
    assert any(_ORDINARY in command for command in calls)
    assert all(_TYPE_TEST not in command for command in calls)


def test_failing_ordinary_probe_still_fails_the_gate(monkeypatch):
    _fake_container(monkeypatch, ordinary_output=_MOCHA_FAIL)

    rc, payload = _run_runner(
        _parameters(_surface(_ORDINARY, _TYPE_TEST))
    )

    assert rc != 0
    assert payload["values"]["dev_verify_declared_test_files_failed"] == 1.0
    assert payload["values"]["dev_verify_declared_test_files_passed"] == 0.0
    assert f"path={_ORDINARY} status=failed" in payload["raw_output"]
    assert f"path={_TYPE_TEST} {_NOT_PROBED}" in payload["raw_output"]


def test_surface_of_only_a_type_test_file_passes_with_the_report(
    monkeypatch,
):
    calls = _fake_container(monkeypatch)

    rc, payload = _run_runner(_parameters(_surface(_TYPE_TEST)))

    assert rc == 0
    assert payload["values"]["dev_verify_declared_test_files_required"] == 0.0
    assert payload["values"]["dev_verify_declared_test_files_failed"] == 0.0
    assert payload["raw_output"].count(_NOT_PROBED) == 1
    assert f"path={_TYPE_TEST} {_NOT_PROBED}" in payload["raw_output"]
    assert all(_TYPE_TEST not in command for command in calls)


def test_absent_type_test_file_still_fails_as_an_absent_declared_file(
    monkeypatch,
):
    calls = _fake_container(monkeypatch, absent=frozenset({_TYPE_TEST}))

    rc, values, diagnostic, _wall, reference = _probe(
        _surface(_ORDINARY, _TYPE_TEST)
    )

    # As before the change: required, failed and structural, never probed.
    assert rc == 2
    assert values["dev_verify_declared_test_files_required"] == 2.0
    assert values["dev_verify_declared_test_files_passed"] == 1.0
    assert values["dev_verify_declared_test_files_failed"] == 1.0
    assert values["dev_verify_declared_test_files_structural_failures"] == 1.0
    assert f"path={_TYPE_TEST} status=runner_error" in diagnostic
    assert "declared candidate test file is absent" in diagnostic
    assert _NOT_PROBED not in diagnostic
    assert [item["path"] for item in reference["outcomes"]] == [_ORDINARY]
    assert all(_TYPE_TEST not in command for command in calls)


@pytest.mark.parametrize(
    ("path", "language"),
    [
        ("test/types/index.test-d.ts", "typescript"),
        ("tests/index.test-d.ts", "typescript"),
        ("index.test-d.ts", "typescript"),
        ("test/types/index.test-d.tsx", "typescript"),
        ("test/types/INDEX.TEST-D.TS", "typescript"),
        ("test/types/index.test-d.ts", "javascript"),
    ],
)
def test_type_test_file_names_are_never_selected(path, language):
    assert runner._is_declared_native_test_path(path, language) is False


@pytest.mark.parametrize(
    ("path", "language", "expected"),
    [
        ("test/types/x.test.ts", "typescript", True),
        ("x.test.ts", "typescript", True),
        ("test/types/x.spec.tsx", "typescript", True),
        ("test/types/x.d.ts", "typescript", False),
        ("test/types/x.test-d.js", "javascript", True),
        ("test/test-d.ts/widget.ts", "typescript", True),
        ("test/unit/widget.test.js", "javascript", True),
    ],
)
def test_other_names_keep_their_selection(path, language, expected):
    assert runner._is_declared_native_test_path(path, language) is expected


@pytest.mark.parametrize(
    ("path", "reported"),
    [
        ("test/types/index.test-d.ts", True),
        ("test/types/index.test-d.tsx", True),
        ("tests/index.test-d.ts", True),
        # Not selected before the change either: nothing to report.
        ("index.test-d.ts", False),
        ("src/index.test-d.ts", False),
        ("test/fixtures/index.test-d.ts", False),
        ("test/types/x.test.ts", False),
        ("test/types/x.test-d.js", False),
        ("test/test-d.ts/widget.ts", False),
    ],
)
def test_reported_type_test_files_are_those_once_selected(path, reported):
    assert runner._type_test_files_not_selected(
        _surface(path), "typescript",
    ) == ((path,) if reported else ())
    assert runner._type_test_files_not_selected(
        _surface(path), "javascript",
    ) == ()


def test_tier_selectors_still_treat_a_type_test_file_as_a_test(tmp_path):
    directive = SimpleNamespace(
        files_in_scope=(_TYPE_TEST, "src/widget.ts"),
        creates_paths=(),
    )

    assert _TYPE_TEST in tier._declared_test_paths(
        cwd=str(tmp_path), directive=directive,
    )
    assert _TYPE_TEST in tier._declared_progress_test_paths(
        cwd=str(tmp_path), directive=directive,
    )
