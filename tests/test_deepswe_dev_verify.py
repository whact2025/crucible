# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.deepswe.runners.deepswe_dev_verify``.

Hermetic — fakes ``subprocess.run`` (docker exec) and feeds a
BenchConfig on a StringIO stdin. No real docker / container / tests.

Coverage:
- per-language command shape (python / rust / go / ts / js)
- pytest count parsing → tests_passed / tests_failed
- cargo count parsing (summed across crate result lines)
- success requires rc==0 AND tests_failed==0
- failing tests (rc!=0) → non-zero exit
- pytest rc==0 but failed>0 → still non-zero (defensive)
- unknown language → exit 2
- missing container_id metadata → exit 2
- role refusal (build)
- timeout surfaces as returncode 124
- malformed stdin → exit 2
"""

from __future__ import annotations

import ast
import hashlib
import importlib
import io
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from crucible.common.runners.flaky_replay import (
    FLAKY_BASE_EVIDENCE_OUTPUT_KEY,
    FLAKY_BASE_EVIDENCE_REQUEST_KEY,
    FLAKY_BASE_EVIDENCE_VALUE,
    build_request,
    parse_record,
)
from crucible.common.runners.observations import PYTEST_OBSERVER_PASSED
from crucible.common.runners.pytest_policy import PYTEST_DEV_VERIFY_MAXFAIL_ARG
from crucible.products.deepswe.runners import deepswe_dev_verify as dv


@pytest.fixture(autouse=True)
def _logical_contained_exec_adapter(monkeypatch):
    """Keep runner-outcome tests hermetic at the containment seam.

    Process-tree staging and teardown have dedicated tests.  This adapter
    retains the historical one-call argv shape so this module can continue to
    assert the language command rendered by the runner without emulating a
    Docker daemon and its inspect/staging lifecycle.
    """

    def _run(container_id, command, *, timeout, cleanup_timeout):
        bounded_command = (
            "exec timeout --signal=TERM "
            f"--kill-after={cleanup_timeout:.6f}s "
            f"{timeout:.6f}s bash -c {shlex.quote(command)}"
        )
        full = ["docker", "exec", container_id, "bash", "-c", bounded_command]
        try:
            result = subprocess.run(
                full,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout + cleanup_timeout,
            )
        except subprocess.TimeoutExpired:
            return 124, "", f"dev_verify timed out after {timeout:.6f}s"
        except FileNotFoundError as exc:
            return 127, "", f"docker not on PATH: {exc}"
        return result.returncode, result.stdout, result.stderr

    monkeypatch.setattr(dv, "run_contained_docker_exec", _run)


def _make_stdin(parameters: dict) -> io.StringIO:
    return io.StringIO(json.dumps({"parameters": parameters}))


def _fake_exec(rc: int = 0, stdout: str = "", stderr: str = ""):
    calls: list[list[str]] = []

    def _fake(args, **kwargs):
        calls.append(list(args))
        return subprocess.CompletedProcess(
            args=args, returncode=rc, stdout=stdout, stderr=stderr,
        )

    _fake.calls = calls  # type: ignore[attr-defined]
    return _fake


def _params(language: str = "python", container_id: str = "auth123") -> dict:
    return {
        "language": language,
        "role": "dev_verify",
        "deepswe_metadata": {"container_id": container_id},
    }


def _run(parameters: dict) -> tuple[int, dict]:
    out = io.StringIO()
    rc = dv.main(stdin=_make_stdin(parameters), stdout=out)
    payload = json.loads(out.getvalue()) if out.getvalue().strip() else {}
    return rc, payload


def _passing_output(language: str) -> str:
    if language == "python":
        return "1 passed in 0.10s"
    if language == "rust":
        return "test result: ok. 1 passed; 0 failed; 0 ignored"
    if language == "go":
        return json.dumps({
            "Action": "pass",
            "Package": "example.test/pkg",
            "Test": "TestVisible",
        })
    if language in {"typescript", "javascript"}:
        return "Tests:       1 passed, 1 total"
    raise AssertionError(f"no passing fixture for {language}")


@pytest.mark.parametrize(
    ("language", "returncode", "output", "expected_key"),
    [
        pytest.param(
            "typescript",
            125,
            (
                "Error: write EPIPE\n"
                "crucible supervisor: command left background descendants; "
                "all descendants were terminated"
            ),
            "dev_verify_supervisor_unavailable",
            id="typescript-supervisor-epipe",
        ),
        pytest.param(
            "go",
            1,
            (
                "github.com/prometheus/compliance/remotewrite/@v/v1.mod: "
                "Get https://proxy.golang.org/module: dial tcp: lookup "
                "proxy.golang.org: network is unreachable"
            ),
            "dev_verify_dependency_unavailable",
            id="go-sealed-dependency",
        ),
    ],
)
def test_candidate_infrastructure_values_detect_runner_owned_failures(
    language,
    returncode,
    output,
    expected_key,
):
    values = dv._candidate_infrastructure_values(
        language=language,
        process_returncode=returncode,
        output=output,
        parser_kind="go-json" if language == "go" else "unsupported",
        clean_probe=True,
    )

    assert values[expected_key] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0


@pytest.mark.parametrize(
    ("language", "returncode", "output", "signature_key"),
    [
        pytest.param(
            "typescript",
            125,
            (
                "Error: write EPIPE\n"
                "crucible supervisor: command left background descendants; "
                "all descendants were terminated"
            ),
            "dev_verify_supervisor_signature",
            id="candidate-typescript-epipe",
        ),
        pytest.param(
            "go",
            1,
            (
                "go: downloading github.com/acme/module v1.0.0\n"
                "Get https://proxy.golang.org/acme: dial tcp: lookup "
                "proxy.golang.org: network is unreachable"
            ),
            "dev_verify_dependency_signature",
            id="candidate-go-dependency",
        ),
    ],
)
def test_candidate_only_infrastructure_signatures_remain_actionable(
    language,
    returncode,
    output,
    signature_key,
):
    values = dv._candidate_infrastructure_values(
        language=language,
        process_returncode=returncode,
        output=output,
        parser_kind="go-json" if language == "go" else "unsupported",
    )

    assert values[signature_key] == 1.0
    assert values["dev_verify_supervisor_unavailable"] == 0.0
    assert values["dev_verify_dependency_unavailable"] == 0.0
    assert values["dev_verify_infrastructure_unavailable"] == 0.0


def test_exact_clean_provenance_admits_matching_candidate_signature():
    command = dv._LANG_TO_COMMAND["go"]
    clean_values = {
        "dev_verify_supervisor_unavailable": 0.0,
        "dev_verify_dependency_unavailable": 1.0,
    }
    provenance = dv._clean_infrastructure_provenance(
        language="go",
        command=command,
        values=clean_values,
    )
    metadata = {dv.CLEAN_INFRASTRUCTURE_PROVENANCE_KEY: provenance}

    flags = dv._validated_clean_infrastructure_flags(
        metadata,
        language="go",
        command=command,
    )
    values = dv._candidate_infrastructure_values(
        language="go",
        process_returncode=1,
        output=(
            "go: downloading github.com/acme/module v1.0.0\n"
            "proxy.golang.org: network is unreachable"
        ),
        parser_kind="go-json",
        proven_clean_flags=flags,
    )

    assert flags == frozenset({"dev_verify_dependency_unavailable"})
    assert values["dev_verify_dependency_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert not dv._validated_clean_infrastructure_flags(
        metadata,
        language="go",
        command=command + " --candidate-modified",
    )


_GO_FETCH_FAILURE = (
    "go: downloading github.com/acme/module v1.0.0; "
    "Get https://proxy.golang.org/acme: dial tcp: lookup "
    "proxy.golang.org: no such host"
)


def _go_json(**record) -> str:
    return json.dumps(record)


def _go_test_output_lines(text: str) -> list[str]:
    return [
        _go_json(
            Action="output",
            Package="example.invalid/project",
            Test="TestRemoteClient",
            Output=text + "\n",
        ),
        _go_json(
            Action="fail",
            Package="example.invalid/project",
            Test="TestRemoteClient",
        ),
    ]


def test_go_dependency_phrases_inside_test_output_do_not_count():
    output = "\n".join((
        _go_json(Action="run", Package="example.invalid/project", Test="TestRemoteClient"),
        *_go_test_output_lines(_GO_FETCH_FAILURE),
        _go_json(Action="output", Package="example.invalid/project", Output="FAIL\n"),
        _go_json(Action="fail", Package="example.invalid/project"),
    ))

    values = dv._candidate_infrastructure_values(
        language="go",
        process_returncode=1,
        output=output,
        parser_kind="go-json",
        clean_probe=True,
    )

    assert values["dev_verify_dependency_signature"] == 0.0
    assert values["dev_verify_dependency_unavailable"] == 0.0
    assert values["dev_verify_infrastructure_unavailable"] == 0.0


@pytest.mark.parametrize(
    "tool_evidence",
    [
        pytest.param(
            [_GO_FETCH_FAILURE],
            id="tool-line-outside-structured-stream",
        ),
        pytest.param(
            [
                _go_json(
                    ImportPath="example.invalid/project [example.invalid/project.test]",
                    Action="build-output",
                    Output=_GO_FETCH_FAILURE + "\n",
                ),
                _go_json(
                    ImportPath="example.invalid/project [example.invalid/project.test]",
                    Action="build-fail",
                ),
            ],
            id="build-output-record",
        ),
        pytest.param(
            [
                _go_json(
                    ImportPath="example.invalid/project",
                    Action="build-fail",
                    Output=_GO_FETCH_FAILURE + "\n",
                ),
            ],
            id="build-fail-record",
        ),
        pytest.param(
            [
                _go_json(
                    Action="output",
                    Package="example.invalid/other",
                    Output=_GO_FETCH_FAILURE + "\n",
                ),
                _go_json(
                    Action="output",
                    Package="example.invalid/other",
                    Output="FAIL\texample.invalid/other [setup failed]\n",
                ),
                _go_json(Action="fail", Package="example.invalid/other"),
            ],
            id="package-level-fail-without-test",
        ),
        pytest.param(
            [
                "example.invalid/project imports",
                "\tgithub.com/acme/module: " + _GO_FETCH_FAILURE,
            ],
            id="failed-build-step",
        ),
        pytest.param(
            [
                '{"Action": "output", "Package": "example.invalid/project", '
                '"Test": "TestRemoteClient", "Output": "' + _GO_FETCH_FAILURE,
            ],
            id="incomplete-record-is-not-test-output",
        ),
    ],
)
def test_go_tool_dependency_evidence_still_stops_clean_probe(tool_evidence):
    output = "\n".join((
        *_go_test_output_lines("assertion failed"),
        *tool_evidence,
    ))

    values = dv._candidate_infrastructure_values(
        language="go",
        process_returncode=1,
        output=output,
        parser_kind="go-json",
        clean_probe=True,
    )

    assert values["dev_verify_dependency_signature"] == 1.0
    assert values["dev_verify_dependency_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0


def test_later_gate_honours_proven_clean_dependency_flag():
    flags = frozenset({"dev_verify_dependency_unavailable"})
    tool_output = "\n".join((
        *_go_test_output_lines("assertion failed"),
        _go_json(
            ImportPath="example.invalid/project",
            Action="build-output",
            Output=_GO_FETCH_FAILURE + "\n",
        ),
    ))
    test_only_output = "\n".join(_go_test_output_lines(_GO_FETCH_FAILURE))

    tool_values = dv._candidate_infrastructure_values(
        language="go",
        process_returncode=1,
        output=tool_output,
        parser_kind="go-json",
        proven_clean_flags=flags,
    )
    test_only_values = dv._candidate_infrastructure_values(
        language="go",
        process_returncode=1,
        output=test_only_output,
        parser_kind="go-json",
        proven_clean_flags=flags,
    )

    assert tool_values["dev_verify_dependency_unavailable"] == 1.0
    assert tool_values["dev_verify_infrastructure_unavailable"] == 1.0
    assert test_only_values["dev_verify_dependency_signature"] == 0.0
    assert test_only_values["dev_verify_dependency_unavailable"] == 0.0
    assert test_only_values["dev_verify_infrastructure_unavailable"] == 0.0


def test_candidate_infrastructure_values_leave_model_compile_error_actionable():
    values = dv._candidate_infrastructure_values(
        language="typescript",
        process_returncode=1,
        output="src/index.ts(4,1): error TS1005: '}' expected.",
        parser_kind="jest",
    )

    assert values["dev_verify_infrastructure_unavailable"] == 0.0


def test_candidate_supervisor_descendants_from_model_remain_actionable():
    values = dv._candidate_infrastructure_values(
        language="typescript",
        process_returncode=125,
        output=(
            "model test server stayed alive\n"
            "crucible supervisor: command left background descendants; "
            "all descendants were terminated"
        ),
        parser_kind="jest",
    )

    assert values["dev_verify_supervisor_unavailable"] == 0.0
    assert values["dev_verify_infrastructure_unavailable"] == 0.0


def test_candidate_command_not_found_remains_actionable():
    values = dv._candidate_infrastructure_values(
        language="typescript",
        process_returncode=127,
        output="/bin/bash: npm: command not found",
        parser_kind="jest",
    )

    assert values["dev_verify_executable_unavailable"] == 0.0
    assert values["dev_verify_infrastructure_unavailable"] == 0.0


def test_unsupported_runner_parser_is_infrastructure_unavailable():
    values = dv._candidate_infrastructure_values(
        language="typescript",
        process_returncode=1,
        output="suite exited before emitting a supported structured summary",
        parser_kind="unsupported",
        clean_probe=True,
    )

    assert values["dev_verify_parser_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0


def test_candidate_only_unsupported_parser_remains_actionable():
    values = dv._candidate_infrastructure_values(
        language="typescript",
        process_returncode=1,
        output="candidate changed its reporter and emitted no supported frame",
        parser_kind="unsupported",
    )

    assert values["dev_verify_parser_signature"] == 1.0
    assert values["dev_verify_parser_unavailable"] == 0.0
    assert values["dev_verify_infrastructure_unavailable"] == 0.0


# ---------- clean-baseline containment ----------


def test_clean_baseline_exec_probes_use_contained_path(monkeypatch):
    image = "example.invalid/repo@sha256:" + "a" * 64
    deadline = dv._RunnerDeadline.from_parameters({"runner_timeout_s": 10})
    host_calls: list[list[str]] = []
    contained_calls: list[tuple[str, str, float, object]] = []

    def fake_host(args, **_kwargs):
        host_calls.append(list(args))
        return subprocess.CompletedProcess(args, 0, stdout=image, stderr="")

    def fake_contained(container_id, command, *, timeout, deadline):
        contained_calls.append((container_id, command, timeout, deadline))
        output = "b" * 40 if "rev-parse" in command else ""
        return 0, output, ""

    monkeypatch.setattr(dv.subprocess, "run", fake_host)
    monkeypatch.setattr(dv, "_run_docker_exec", fake_contained)

    assert dv._probe_clean_baseline_container(
        {
            "baseline_container_id": "baseline-id",
            "image_digest": image,
            "base_commit": "b" * 40,
        },
        deadline=deadline,
    ) == ""
    assert len(host_calls) == 1
    assert host_calls[0][:2] == ["docker", "inspect"]
    assert all("exec" not in call for call in host_calls)
    assert [call[1] for call in contained_calls] == [
        "cd /app && git rev-parse --verify 'HEAD^{commit}'",
        "cd /app && git status --porcelain=v1 -z --untracked-files=all",
    ]
    assert all(call[2] == 30.0 and call[3] is deadline for call in contained_calls)


# ---------- command shape per language ----------


@pytest.mark.parametrize("language,fragment", [
    ("python", f"pytest {PYTEST_DEV_VERIFY_MAXFAIL_ARG}"),
    ("rust", "cargo test"),
    ("go", "go test -json ./..."),
    ("typescript", "npm test"),
    ("javascript", "npm test"),
])
def test_command_shape_per_language(language, fragment, monkeypatch):
    fake = _fake_exec(rc=0, stdout=_passing_output(language))
    monkeypatch.setattr(subprocess, "run", fake)
    _run(_params(language=language))
    # docker exec <id> bash -c "<command>"
    cmd = fake.calls[0]
    assert cmd[:3] == ["docker", "exec", "auth123"]
    assert cmd[3:5] == ["bash", "-c"]
    assert "cd /app &&" in cmd[5]
    assert fragment in cmd[5]


def test_rust_gate_commands_run_every_test_binary():
    """Without --no-fail-fast cargo stops at the first failing test binary,
    and the tests of the later binaries are never seen, at the base and in
    the candidate alike."""
    assert dv._LANG_TO_COMMAND["rust"] == (
        "cd /app && cargo build --quiet && cargo test --quiet --no-fail-fast"
    )
    assert dv._rust_breach_command({}) == (
        "cd /app && cargo build --quiet && cargo test --no-fail-fast"
    )
    assert dv._rust_breach_command(
        {
            "crate": "fabric-render-ovrtx",
            "cargo_features": ["ovrtx"],
            "cargo_test_args": ["--", "--test-threads=1"],
        }
    ) == (
        "cd /app && cargo build --quiet -p fabric-render-ovrtx --features ovrtx"
        " && cargo test -p fabric-render-ovrtx --features ovrtx --no-fail-fast"
        " -- --test-threads=1"
    )


@pytest.mark.parametrize("count", [2, 3, 4])
def test_rust_gate_command_for_several_packages(count):
    packages = ["alpha-pkg", "beta-pkg", "gamma-pkg", "delta-pkg"][:count]
    scope = "".join(f" -p {package}" for package in packages)

    assert dv._rust_breach_command({
        "breach_rust_packages": packages,
        "breach_observations": True,
        "cargo_test_args": ["--", "--test-threads=1"],
    }) == (
        f"cd /app && cargo build --quiet{scope} && "
        f"cargo test{scope} --no-fail-fast -- --test-threads=1"
    )


def test_rust_gate_command_for_one_package_is_unchanged():
    selection = {
        "crate": "alpha-pkg",
        "breach_observations": True,
        "cargo_test_args": ["--", "--test-threads=1"],
    }

    assert dv._rust_breach_command(selection) == (
        "cd /app && cargo build --quiet -p alpha-pkg && "
        "cargo test -p alpha-pkg --no-fail-fast -- --test-threads=1"
    )


@pytest.mark.parametrize(
    "selection",
    [
        {"breach_rust_packages": ["alpha-pkg", "beta-pkg"], "crate": "alpha-pkg"},
        {
            "breach_rust_packages": ["alpha-pkg", "beta-pkg"],
            "cargo_features": ["extra"],
        },
        {"breach_rust_packages": ["alpha-pkg"]},
        {"breach_rust_packages": ["alpha-pkg", "alpha-pkg"]},
        {"breach_rust_packages": [f"p{index}" for index in range(5)]},
        {"breach_rust_packages": ["alpha-pkg", 7]},
        {"breach_rust_packages": ["alpha-pkg", ""]},
        {"breach_rust_packages": "alpha-pkg beta-pkg"},
    ],
    ids=[
        "with_crate", "with_features", "one", "duplicate", "five",
        "non_string", "empty_name", "not_a_list",
    ],
)
def test_rust_gate_refuses_malformed_breach_rust_packages(monkeypatch, selection):
    monkeypatch.setattr(
        dv,
        "_run_docker_exec",
        lambda *_args, **_kwargs: pytest.fail(
            "a malformed selection must not reach the container"
        ),
    )
    params = _params(language="rust")
    params.update(selection)

    rc, payload = _run(params)

    assert rc == 2
    assert payload["values"]["dev_verify_runner_configuration_unavailable"] == 1.0
    assert "breach_rust_packages" in payload["raw_output"]


def test_direct_deepswe_rust_runner_honors_nested_spec_parameters(monkeypatch):
    fake = _fake_exec(rc=0, stdout="test result: ok. 1 passed; 0 failed; 0 ignored")
    monkeypatch.setattr(subprocess, "run", fake)
    parameters = _params(language="rust")
    parameters["per_language"] = {
        "rust": {
            "crate": "fabric-render-ovrtx",
            "cargo_features": ["ovrtx"],
            "cargo_test_args": ["--", "--test-threads=1"],
        },
    }

    rc, _payload = _run(parameters)

    assert rc == 0
    command = fake.calls[0][5]
    assert "cargo build --quiet -p fabric-render-ovrtx --features ovrtx" in command
    assert "cargo test -p fabric-render-ovrtx --features ovrtx" in command
    assert "-- --test-threads=1" in command


@pytest.mark.parametrize(
    "selection",
    [
        {"crate": 7},
        {"crate": ""},
        {"cargo_features": "ovrtx"},
        {"cargo_features": ["ovrtx", 7]},
        {"cargo_test_args": "-- --test-threads=1"},
    ],
)
def test_deepswe_rust_runner_rejects_malformed_selection(selection):
    parameters = _params(language="rust")
    parameters.update(selection)

    rc, payload = _run(parameters)

    assert rc == 2
    assert payload["values"]["returncode"] == 2.0
    assert "Rust runner parameter" in payload["raw_output"]


# ---------- compile-then-test (build is part of every language flow) ----------


@pytest.mark.parametrize("language,build_fragment", [
    ("rust", "cargo build"),
    ("go", "go build ./..."),
    ("typescript", "npm run build --if-present"),
    ("javascript", "npm run build --if-present"),
])
def test_build_gate_precedes_tests_per_language(language, build_fragment, monkeypatch):
    """The in-container gate compiles BEFORE testing (single `&&` command),
    so go/ts/js get the build gate they previously lacked. The build
    fragment must precede the test fragment in the one docker-exec command."""
    fake = _fake_exec(rc=0, stdout=_passing_output(language))
    monkeypatch.setattr(subprocess, "run", fake)
    _run(_params(language=language))
    cmd = fake.calls[0][5]
    assert build_fragment in cmd, cmd
    # compile runs before the test phase
    test_tok = {"rust": "cargo test", "go": "go test",
                "typescript": "npm test", "javascript": "npm test"}[language]
    assert cmd.index(build_fragment) < cmd.index(test_tok), cmd
    assert "&&" in cmd


def test_python_has_no_separate_build_step(monkeypatch):
    """python is interpreted — pytest collection is its import/compile gate,
    so no build prefix is injected (the command stays pytest-only)."""
    fake = _fake_exec(rc=0, stdout="==== 1 passed in 0.1s ====")
    monkeypatch.setattr(subprocess, "run", fake)
    _run(_params(language="python"))
    cmd = fake.calls[0][5]
    assert "pytest" in cmd
    assert "build" not in cmd


def test_build_failure_fails_the_gate(monkeypatch):
    """A compile failure (the `&&` short-circuits before tests) returns the
    build's non-zero rc — failing the dev_verify gate, so a signature/symbol
    deviation surfaces as a build error (the whole point of the gate)."""
    # tsc-style compile error: combined command returns non-zero, no test
    # summary in the output.
    fake = _fake_exec(
        rc=2, stdout="", stderr="src/index.ts(42,5): error TS2554: Expected 0 arguments.",
    )
    monkeypatch.setattr(subprocess, "run", fake)
    rc, payload = _run(_params(language="typescript"))
    assert rc != 0
    assert payload["values"]["returncode"] == 2.0
    # the build error rides in raw_output so the Defender sees it as feedback
    assert "TS2554" in payload["raw_output"]


# ---------- count parsing ----------


def test_pytest_counts_parsed(monkeypatch):
    out = "==== 5 passed, 2 skipped in 0.4s ===="
    monkeypatch.setattr(subprocess, "run", _fake_exec(rc=0, stdout=out))
    rc, payload = _run(_params(language="python"))
    assert rc == 0
    assert payload["values"]["tests_passed"] == 5.0
    assert payload["values"]["tests_skipped"] == 2.0


def test_pytest_failed_nonzero_exit(monkeypatch):
    out = (
        "================ short test summary info ================\n"
        "FAILED tests/test_x.py::test_x - AssertionError\n"
        "==== 3 passed, 1 failed in 0.5s ===="
    )
    monkeypatch.setattr(subprocess, "run", _fake_exec(rc=1, stdout=out))
    rc, payload = _run(_params(language="python"))
    assert rc != 0
    assert payload["values"]["tests_failed"] == 1.0


def test_pytest_rc_zero_but_failed_counts_still_fails(monkeypatch):
    """Defensive: if rc==0 but the summary shows a failure, treat as
    failure rather than reporting success."""
    out = (
        "================ short test summary info ================\n"
        "FAILED tests/test_x.py::test_x - AssertionError\n"
        "==== 3 passed, 1 failed in 0.5s ===="
    )
    monkeypatch.setattr(subprocess, "run", _fake_exec(rc=0, stdout=out))
    rc, payload = _run(_params(language="python"))
    assert rc != 0
    assert payload["values"]["tests_failed"] == 1.0


def test_python_exact_observation_propagates_bounded_failure_hint(monkeypatch):
    from crucible.common.runners import observations as observation_protocol

    failure = {
        "schema": "crucible.pytest.failure.v1",
        "phase": "call",
        "test": {
            "path": "tests/test_breach.py",
            "function": "test_alias_style",
        },
        "frame": {
            "path": "tests/test_breach.py",
            "function": "test_alias_style",
            "line": 47,
        },
        "exception": {
            "type": "AttributeError",
            "subject_kind": "type",
            "subject_module": "adaptix",
            "subject_name": "NameStyle",
            "attribute": "SNAKE",
            "direct_source_reference": True,
        },
    }

    def parse_failure(output, *, expected_node_id):
        assert output == "bounded-supervisor-envelope"
        assert expected_node_id == "tests/test_breach.py::test_alias_style"
        return failure

    monkeypatch.setattr(
        observation_protocol,
        "pytest_observer_failure",
        parse_failure,
    )
    monkeypatch.setattr(
        dv,
        "_run_docker_exec",
        lambda *_args, **_kwargs: (
            observation_protocol.PYTEST_OBSERVER_FAILED,
            "bounded-supervisor-envelope",
            "",
        ),
    )

    observed = dv._python_exact_observations("authoring", {
        "breach_attack_ids": ["alias_style"],
        "breach_test_file": "tests/test_breach.py",
    })

    assert observed == [{
        "language": "python",
        "id": "tests/test_breach.py::test_alias_style",
        "status": "failed",
        "line": "tests/test_breach.py::test_alias_style",
        "failure": failure,
    }]


def test_python_exact_observation_oserror_is_typed_infrastructure(
    monkeypatch,
) -> None:
    from crucible.common.runners.breach_observation import (
        BREACH_OBSERVATION_FAILURE_KEY,
    )

    def fake_exec(_container_id, command, **_kwargs):
        if "_crucible_exact_pytest_observer" in command:
            raise OSError("docker exec channel disappeared")
        return 0, "1 passed in 0.10s", ""

    monkeypatch.setattr(dv, "_run_docker_exec", fake_exec)
    parameters = _params(language="python")
    parameters.update({
        "breach_observations": True,
        "breach_attack_ids": ["transport"],
        "breach_test_file": "tests/test_breach.py",
    })

    rc, payload = _run(parameters)

    assert rc == 2
    assert payload[BREACH_OBSERVATION_FAILURE_KEY]["kind"] == (
        "infrastructure"
    )
    assert payload["test_observations"] == []


def test_cargo_counts_summed_across_crates(monkeypatch):
    out = (
        "test result: ok. 4 passed; 0 failed; 1 ignored; 0 measured\n"
        "test result: ok. 6 passed; 0 failed; 0 ignored; 0 measured\n"
    )
    monkeypatch.setattr(subprocess, "run", _fake_exec(rc=0, stdout=out))
    rc, payload = _run(_params(language="rust"))
    assert rc == 0
    assert payload["values"]["tests_passed"] == 10.0
    assert payload["values"]["tests_failed"] == 0.0
    assert payload["values"]["tests_skipped"] == 1.0


def test_language_read_from_metadata(monkeypatch):
    """Production threads language through deepswe_metadata (the starter
    spec carries no LanguagesConstraint, so _inject_languages never sets
    a top-level ``language``). Metadata must be honored even with no
    top-level key."""
    fake = _fake_exec(rc=0, stdout=_passing_output("rust"))
    monkeypatch.setattr(subprocess, "run", fake)
    params = {
        "role": "dev_verify",
        "deepswe_metadata": {"container_id": "auth123", "language": "rust"},
    }
    rc, _ = _run(params)
    assert rc == 0
    assert "cargo test" in fake.calls[0][5]


def test_metadata_language_takes_precedence_over_top_level(monkeypatch):
    """When both are set, metadata wins (it's the production-authoritative
    source); the top-level read is only a direct/unit-invocation fallback."""
    fake = _fake_exec(rc=0, stdout=_passing_output("go"))
    monkeypatch.setattr(subprocess, "run", fake)
    params = {
        "language": "python",
        "role": "dev_verify",
        "deepswe_metadata": {"container_id": "auth123", "language": "go"},
    }
    rc, _ = _run(params)
    assert rc == 0
    assert "go test -json ./..." in fake.calls[0][5]


def test_raw_output_emitted(monkeypatch):
    """The KPI payload carries a top-level ``raw_output`` (combined
    stdout+stderr, capped) — breach.py::_extract_pytest_output reads it
    to give the Defender round-over-round test feedback."""
    out = "==== 1 failed in 0.2s ====\nE   assert 1 == 2\n"
    monkeypatch.setattr(
        subprocess, "run", _fake_exec(rc=1, stdout=out, stderr="trace\n"),
    )
    _, payload = _run(_params(language="python"))
    assert "raw_output" in payload
    assert "1 failed" in payload["raw_output"]
    assert "trace" in payload["raw_output"]


def test_raw_output_capped_to_tier_repair_budget(monkeypatch):
    big = "x" * 20_000
    monkeypatch.setattr(subprocess, "run", _fake_exec(rc=0, stdout=big))
    _, payload = _run(_params(language="go"))
    assert len(payload["raw_output"]) == 8_000


def test_python_failure_batch_retains_three_short_failure_details(monkeypatch):
    output = (
        "." * 4_200
        + "\n=================================== FAILURES "
        "===================================\n"
        "______________________________ test_first "
        "______________________________\n"
        "tests/test_generated.py:10: in test_first\n"
        "    assert actual == 'foo_bar'\n"
        "E   AssertionError: expected snake_case alias, got foobar\n"
        "______________________________ test_second "
        "_____________________________\n"
        "tests/test_generated.py:20: in test_second\n"
        "    make_shape(required_after_optional=True)\n"
        "E   ValueError: required field ordering fixture is invalid\n"
        "______________________________ test_third "
        "______________________________\n"
        "tests/test_generated.py:30: in test_third\n"
        "    assert actual == 'FOO_BAR'\n"
        "E   AssertionError: expected upper snake alias, got FOOBAR\n"
        "=========================== short test summary info "
        "============================\n"
        "FAILED tests/test_generated.py::test_first - AssertionError: "
        "expected snake_case alias\n"
        "FAILED tests/test_generated.py::test_second - ValueError: required "
        "field ordering fixture\n"
        "FAILED tests/test_generated.py::test_third - AssertionError: "
        "expected upper snake alias\n"
        "========================= 3 failed, 7 passed in 0.42s "
        "=========================\n"
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_exec(rc=1, stdout=output),
    )

    rc, payload = _run(_params(language="python"))

    assert rc == 1
    assert payload["values"]["tests_failed"] == 3.0
    assert payload["values"]["tests_passed"] == 7.0
    feedback = payload["raw_output"]
    assert "expected snake_case alias, got foobar" in feedback
    assert "required field ordering fixture is invalid" in feedback
    assert "expected upper snake alias, got FOOBAR" in feedback
    assert "tests/test_generated.py::test_first" in feedback
    assert "tests/test_generated.py::test_second" in feedback
    assert "tests/test_generated.py::test_third" in feedback


def test_go_json_requires_observed_tests(monkeypatch):
    """Go uses machine-readable terminal events and rejects vacuous success."""
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_exec(rc=0, stdout=_passing_output("go")),
    )
    rc, payload = _run(_params(language="go"))
    assert rc == 0
    assert payload["values"]["returncode"] == 0.0
    assert payload["values"]["tests_passed"] == 1.0


def test_go_failure_returncode(monkeypatch):
    monkeypatch.setattr(subprocess, "run", _fake_exec(rc=2, stderr="FAIL\n"))
    rc, _ = _run(_params(language="go"))
    assert rc == 2


# ---------- error surfaces ----------


def test_unknown_language_exit_2(monkeypatch):
    monkeypatch.setattr(subprocess, "run", _fake_exec(rc=0))
    rc, payload = _run(_params(language="cobol"))
    assert rc == 2
    assert payload["values"]["dev_verify_infrastructure_unavailable"] == 1.0
    assert payload["values"]["dev_verify_language_unavailable"] == 1.0


def test_missing_container_id_exit_2(monkeypatch):
    monkeypatch.setattr(subprocess, "run", _fake_exec(rc=0))
    params = {"language": "python", "deepswe_metadata": {}}
    rc, payload = _run(params)
    assert rc == 2
    assert payload["values"]["dev_verify_infrastructure_unavailable"] == 1.0
    assert payload["values"]["dev_verify_container_unavailable"] == 1.0


def test_metadata_not_dict_exit_2(monkeypatch):
    monkeypatch.setattr(subprocess, "run", _fake_exec(rc=0))
    params = {"language": "python", "deepswe_metadata": "nope"}
    rc, payload = _run(params)
    assert rc == 2
    assert payload["values"]["dev_verify_infrastructure_unavailable"] == 1.0
    assert payload["values"]["dev_verify_metadata_unavailable"] == 1.0


def test_role_build_refused(monkeypatch):
    monkeypatch.setattr(subprocess, "run", _fake_exec(rc=0))
    params = _params()
    params["role"] = "build"
    rc, _ = _run(params)
    assert rc == 2


def test_role_verify_tolerated(monkeypatch):
    """_build_verify injects the role it dispatched under; dev_verify
    is dispatched under the dev_verify role, but verify is tolerated
    so a role-injection mismatch doesn't hard-fail."""
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_exec(rc=0, stdout=_passing_output("python")),
    )
    params = _params()
    params["role"] = "verify"
    rc, _ = _run(params)
    assert rc == 0


def test_timeout_returncode_124(monkeypatch):
    def _timeout(args, **kwargs):
        raise subprocess.TimeoutExpired(cmd=args, timeout=kwargs.get("timeout"))
    monkeypatch.setattr(subprocess, "run", _timeout)
    rc, payload = _run(_params())
    assert rc == 124
    assert payload["values"]["returncode"] == 124.0


def test_unusable_containment_source_is_terminal_before_parsing(monkeypatch):
    monkeypatch.setattr(
        dv,
        "_run_docker_exec",
        lambda *_args, **_kwargs: (
            dv.CONTAINMENT_UNUSABLE_RC,
            "",
            "durably unusable; quarantine_FAILED",
        ),
    )
    monkeypatch.setattr(
        dv,
        "parse_test_outcome",
        lambda *_args, **_kwargs: pytest.fail(
            "unusable source must not enter ordinary outcome parsing"
        ),
    )

    rc, payload = _run(_params())

    assert rc == dv.CONTAINMENT_UNUSABLE_RC
    assert payload["values"] == {
        "returncode": float(dv.CONTAINMENT_UNUSABLE_RC),
        "dev_verify_candidate_process_returncode": float(
            dv.CONTAINMENT_UNUSABLE_RC
        ),
        "dev_verify_source_unusable": 1.0,
        "dev_verify_infrastructure_unavailable": 1.0,
    }
    assert "quarantine_FAILED" in payload["raw_output"]


_PYTEST_FAILING_OUTPUT = (
    "================ short test summary info ================\n"
    "FAILED tests/test_api.py::test_contract - AssertionError: expected\n"
    "================ 1 failed in 0.10s ================\n"
)
_NOT_STARTED_VALUES = {
    "returncode": float(dv.CONTAINMENT_NOT_STARTED_RC),
    "dev_verify_candidate_process_returncode": float(
        dv.CONTAINMENT_NOT_STARTED_RC
    ),
    "dev_verify_command_not_started": 1.0,
    "dev_verify_infrastructure_unavailable": 1.0,
}


def test_command_that_never_started_is_terminal_before_parsing(monkeypatch):
    monkeypatch.setattr(
        dv,
        "_run_docker_exec",
        lambda *_args, **_kwargs: (
            dv.CONTAINMENT_NOT_STARTED_RC,
            "",
            "docker inspect -- failed rc=1: Error: No such object: auth123",
        ),
    )
    monkeypatch.setattr(
        dv,
        "parse_test_outcome",
        lambda *_args, **_kwargs: pytest.fail(
            "a command that never started has no outcome to parse"
        ),
    )

    rc, payload = _run(_params())

    assert rc == dv.CONTAINMENT_NOT_STARTED_RC
    assert payload["values"] == _NOT_STARTED_VALUES
    assert "No such object: auth123" in payload["raw_output"]
    assert payload["test_observations"] == []


def test_host_error_at_the_gate_command_is_infrastructure_unavailable(
    monkeypatch,
):
    def _host_error(*_args, **_kwargs):
        raise PermissionError(13, "helper cache is not writable")

    monkeypatch.setattr(dv, "run_contained_docker_exec", _host_error)
    monkeypatch.setattr(
        dv,
        "parse_test_outcome",
        lambda *_args, **_kwargs: pytest.fail(
            "a host error leaves no outcome to parse"
        ),
    )

    rc, payload = _run(_params())

    # The error may arise before or after the command started (the helper
    # cache, or spawning the Docker client for the attestation), so it is
    # reported as unavailable containment, not as a command that never ran.
    assert rc == 2
    assert payload["values"] == {
        "returncode": 2.0,
        "dev_verify_infrastructure_unavailable": 1.0,
        "dev_verify_containment_unavailable": 1.0,
    }
    assert "PermissionError" in payload["raw_output"]
    assert "helper cache is not writable" in payload["raw_output"]


@pytest.mark.parametrize(
    "breach_round",
    [
        pytest.param(False, id="tier-gate"),
        pytest.param(True, id="breach-gate"),
    ],
)
def test_command_that_never_started_is_not_fed_back_to_the_model(
    monkeypatch,
    tmp_path,
    breach_round,
):
    """Across the real runner subprocess: Docker fails before the command."""
    from crucible.workflows import _build_verify as bv
    from crucible.workflows import breach, tier
    from tests.test_build_verify import _DEEPSWE_DEV_VERIFY_RUNNER, _spec

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker_log = tmp_path / "docker-calls.log"
    fake_docker = bin_dir / "docker"
    fake_docker.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$*\" >> {shlex.quote(str(docker_log))}\n"
        "printf 'Error: No such object: gone-container\\n' >&2\n"
        "exit 1\n",
        encoding="utf-8",
    )
    fake_docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv(
        "CRUCIBLE_DEEPSWE_HELPER_DIR", str(tmp_path / "helper-cache"),
    )

    extra_parameters: dict = {
        "deepswe_metadata": {
            "container_id": "gone-container",
            "language": "python",
        },
    }
    if breach_round:
        # The per-round request of the breach workflow, passed as it does.
        extra_parameters = bv.trusted_runner_overrides(
            {**extra_parameters, **_BREACH_GATE_PARAMETERS}
        )

    outcome = bv.build_and_verify(
        _spec({"dev_verify": _DEEPSWE_DEV_VERIFY_RUNNER}),
        slice_id="s1",
        cwd=str(tmp_path),
        log_dir=tmp_path / "logs",
        extra_parameters=extra_parameters,
        gate="dev_verify",
    )

    assert outcome.classification == "dev_verify_unavailable"
    assert outcome.dev_verify is not None
    assert outcome.dev_verify.returncode == dv.CONTAINMENT_NOT_STARTED_RC
    assert outcome.dev_verify.values == _NOT_STARTED_VALUES
    assert not tier._is_model_retriable_build_failure(outcome)
    assert docker_log.read_text(encoding="utf-8").splitlines() == [
        "inspect -- gone-container",
    ]
    # A tier reads the classification.  A breach round reads the typed
    # failure, which ends the round before any model role sees the gate.
    failure = breach._gate_observation_failure(outcome)
    if breach_round:
        assert failure is not None
        assert failure["kind"] == "infrastructure"
        assert "contained command never started" in failure["detail"]
        assert "No such object: gone-container" in failure["detail"]
    else:
        assert failure is None


@pytest.mark.parametrize(
    ("process_rc", "stdout", "stderr", "expected_rc"),
    [
        pytest.param(
            125,
            "1 passed in 0.10s",
            (
                "crucible supervisor: command left background descendants; "
                "all descendants were terminated"
            ),
            2,
            id="descendants",
        ),
        pytest.param(124, "", "dev_verify timed out", 124, id="timeout"),
        pytest.param(1, _PYTEST_FAILING_OUTPUT, "", 1, id="failing"),
        pytest.param(
            127, "", "/bin/bash: pytest: command not found", 127,
            id="command-not-found",
        ),
    ],
)
def test_started_command_statuses_are_not_reported_as_not_started(
    monkeypatch,
    process_rc,
    stdout,
    stderr,
    expected_rc,
):
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_exec(rc=process_rc, stdout=stdout, stderr=stderr),
    )

    rc, payload = _run(_params())

    values = payload["values"]
    assert "dev_verify_command_not_started" not in values
    assert values["dev_verify_infrastructure_unavailable"] == 0.0
    assert values["dev_verify_candidate_process_returncode"] == float(process_rc)
    assert rc == expected_rc
    assert values["returncode"] == float(expected_rc)


# A gate run sends more contained commands after the gate's own: per declared
# test file a path-state probe and a focused command in the candidate (and in
# the clean-base container), and per attack an exact observation.

_DECLARED_TESTS = ("tests/test_declared.py", "tests/test_second.py")
_DOCKER_FAILED_FIRST = (
    dv.CONTAINMENT_NOT_STARTED_RC,
    "",
    "docker inspect -- failed rc=1: Cannot connect to the Docker daemon",
)


def _evidence_unavailable(rc: int, values: dict) -> bool:
    """Ask the build/verify layer whether a gate result lacks model evidence."""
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


def _declared_parameters(*, baseline: bool) -> dict:
    metadata = {"container_id": "candidate", "language": "python"}
    if baseline:
        metadata.update({
            "baseline_container_id": "baseline",
            "image_digest": "registry.test/image@sha256:" + "a" * 64,
            "base_commit": "b" * 40,
        })
    return {
        "role": "dev_verify",
        "deepswe_metadata": metadata,
        dv.DECLARED_VERIFICATION_SURFACE_KEY: {
            "schema_version": "crucible.declared-verification-surface.v1",
            "slices": [{
                "slice_id": "declared-tests",
                "files_in_scope": [],
                "creates_paths": list(_DECLARED_TESTS),
            }],
        },
    }


def _declared_gate_exec(
    calls: list[tuple[str, str]],
    *,
    never_started: tuple[str, str],
    gate: tuple[int, str, str] = (0, "1 passed in 0.10s", ""),
):
    """Answer one gate run with declared files; one later command never starts."""

    def _exec(container_id, command, **_kwargs):
        if "readlink -f" in command:
            command_kind = "path-state"
        elif any(test_file in command for test_file in _DECLARED_TESTS):
            command_kind = "focused"
        else:
            command_kind = "suite"
        calls.append((container_id, command_kind))
        if (container_id, command_kind) == never_started:
            return _DOCKER_FAILED_FIRST
        if command_kind == "path-state":
            return 0, "safe\n", ""
        if (container_id, command_kind) == ("candidate", "suite"):
            return gate
        return 0, "1 passed in 0.10s", ""

    return _exec


_LATER_COMMANDS = [
    pytest.param("candidate", "path-state", id="candidate-path-state"),
    pytest.param("candidate", "focused", id="candidate-focused"),
    pytest.param("baseline", "path-state", id="baseline-path-state"),
    pytest.param("baseline", "focused", id="baseline-focused"),
]


@pytest.mark.parametrize(("container", "kind"), _LATER_COMMANDS)
def test_later_command_that_never_started_ends_the_declared_probes_unavailable(
    monkeypatch,
    tmp_path,
    container,
    kind,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    monkeypatch.setattr(
        dv,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        dv,
        "_run_docker_exec",
        _declared_gate_exec(calls, never_started=(container, kind)),
    )

    rc, payload = _run(_declared_parameters(baseline=container == "baseline"))

    # The gate's own command ran and passed.  Docker failed before a later
    # command existed, which is no evidence about the candidate: the gate is
    # unavailable, and the Docker text is not a test failure to repair.
    assert rc == 2
    values = payload["values"]
    assert values["returncode"] == 2.0
    assert values["tests_passed"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert values["dev_verify_declared_probe_unavailable"] == 1.0
    assert _evidence_unavailable(rc, values)
    assert "status=runner_error" in payload["raw_output"]
    assert "contained command never started" in payload["raw_output"]
    assert "Cannot connect to the Docker daemon" in payload["raw_output"]
    # Nothing follows the command that never started: not the first file's
    # remaining commands and not the second declared file.
    assert calls[-1] == (container, kind)
    assert calls.count((container, kind)) == 1
    # Only the suite's clean-base outcome is cached, never one for a focused
    # command that did not run.
    assert len(list(tmp_path.glob("*.json"))) == int(container == "baseline")


@pytest.mark.parametrize(("container", "kind"), _LATER_COMMANDS)
def test_gate_command_timeout_stays_a_timeout_when_a_later_command_never_started(
    monkeypatch,
    tmp_path,
    container,
    kind,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    monkeypatch.setattr(
        dv,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )
    calls: list[tuple[str, str]] = []
    monkeypatch.setattr(
        dv,
        "_run_docker_exec",
        _declared_gate_exec(
            calls,
            never_started=(container, kind),
            gate=(124, "", "dev_verify timed out"),
        ),
    )

    rc, payload = _run(_declared_parameters(baseline=container == "baseline"))

    # The gate's own command started and timed out, which the candidate is
    # charged with.  A later command that never started is reported and does
    # not turn that timeout into an unavailable gate.
    assert rc == 124
    values = payload["values"]
    assert values["returncode"] == 124.0
    assert values["dev_verify_candidate_process_returncode"] == 124.0
    assert values["dev_verify_infrastructure_unavailable"] == 0.0
    assert not _evidence_unavailable(rc, values)
    assert values["dev_verify_declared_probe_unavailable"] == 1.0
    assert "status=runner_error" in payload["raw_output"]
    assert "contained command never started" in payload["raw_output"]
    assert "Cannot connect to the Docker daemon" in payload["raw_output"]
    # The probes still end at the command that never started; a suite that
    # timed out has no clean-base run, so nothing is cached.
    assert calls[0] == ("candidate", "suite")
    assert ("baseline", "suite") not in calls
    assert calls[-1] == (container, kind)
    assert calls.count((container, kind)) == 1
    assert not list(tmp_path.glob("*.json"))


def test_observation_command_that_never_started_is_typed_infrastructure(
    monkeypatch,
) -> None:
    from crucible.common.runners.breach_observation import (
        BREACH_OBSERVATION_FAILURE_KEY,
    )

    def fake_exec(_container_id, command, **_kwargs):
        if "_crucible_exact_pytest_observer" in command:
            return _DOCKER_FAILED_FIRST
        return 0, "1 passed in 0.10s", ""

    monkeypatch.setattr(dv, "_run_docker_exec", fake_exec)
    parameters = _params(language="python")
    parameters.update({
        "breach_observations": True,
        "breach_attack_ids": ["transport"],
        "breach_test_file": "tests/test_breach.py",
    })

    rc, payload = _run(parameters)

    # Not a failure of the attack channel: the observer never ran.
    assert rc == 2
    failure = payload[BREACH_OBSERVATION_FAILURE_KEY]
    assert failure["kind"] == "infrastructure"
    assert "contained command never started" in failure["detail"]
    assert "Cannot connect to the Docker daemon" in failure["detail"]
    assert payload["test_observations"] == []


@pytest.mark.parametrize(
    ("observe", "never_started", "answers"),
    [
        pytest.param(
            lambda: dv._python_exact_observations("candidate", {
                "breach_attack_ids": ["transport"],
                "breach_test_file": "tests/test_breach.py",
            }),
            "_crucible_exact_pytest_observer",
            {},
            id="python-exact",
        ),
        pytest.param(
            lambda: dv._rust_exact_observations("candidate", {
                "breach_attack_ids": ["attack_race_contract"],
            }),
            "-- --list",
            {},
            id="rust-discovery",
        ),
        pytest.param(
            lambda: dv._rust_exact_observations("candidate", {
                "breach_attack_ids": ["attack_race_contract"],
            }),
            "--exact",
            {"-- --list": "tests::test_attack_race_contract: test\n"},
            id="rust-exact",
        ),
        pytest.param(
            lambda: dv._go_exact_observations("candidate", {
                "breach_test_file": "pkg/breach_test.go",
                "breach_attack_ids": ["race_a"],
            }),
            "go list",
            {},
            id="go-package",
        ),
        pytest.param(
            lambda: dv._go_exact_observations("candidate", {
                "breach_test_file": "pkg/breach_test.go",
                "breach_attack_ids": ["race_a"],
            }),
            "go test -json",
            {"go list": "example/pkg\n"},
            id="go-exact",
        ),
        pytest.param(
            lambda: dv._javascript_exact_observations(
                "candidate",
                {
                    "deepswe_metadata": {"language": "javascript"},
                    "breach_test_file": "tests/breach_tests.js",
                    "breach_attack_ids": ["race_a"],
                },
                parser_kind="jest",
            ),
            "package.json",
            {},
            id="javascript-package",
        ),
        pytest.param(
            lambda: dv._javascript_exact_observations(
                "candidate",
                {
                    "deepswe_metadata": {"language": "javascript"},
                    "breach_test_file": "tests/breach_tests.js",
                    "breach_attack_ids": ["race_a"],
                },
                parser_kind="jest",
            ),
            "--testNamePattern",
            {"package.json": "/app\n"},
            id="javascript-exact",
        ),
        pytest.param(
            lambda: dv._declared_test_probe_command(
                "candidate",
                "crates/core/tests/contract.rs",
                language="rust",
                parser_kind="libtest",
                metadata={},
                parameters={},
            ),
            "Cargo.toml",
            {},
            id="rust-declared-package",
        ),
    ],
)
def test_every_later_candidate_command_reports_that_it_never_started(
    monkeypatch,
    observe,
    never_started,
    answers,
):
    calls: list[str] = []

    def fake_exec(_container_id, command, **_kwargs):
        calls.append(command)
        if never_started in command:
            return _DOCKER_FAILED_FIRST
        for marker, stdout in answers.items():
            if marker in command:
                return 0, stdout, ""
        raise AssertionError(f"unexpected contained command: {command}")

    monkeypatch.setattr(dv, "_run_docker_exec", fake_exec)

    # Neither a runner_error observation nor a channel failure: each of
    # these would file a Docker failure under the candidate's test code.
    with pytest.raises(dv._ContainedCommandNotStarted) as caught:
        observe()

    assert never_started in calls[-1]
    assert "Cannot connect to the Docker daemon" in str(caught.value)


def test_started_later_command_keeps_its_status(monkeypatch):
    monkeypatch.setattr(
        dv,
        "_run_docker_exec",
        lambda *_args, **_kwargs: (124, "partial output", "timed out"),
    )

    # Only the not-started code is taken out of the statuses a caller reads.
    assert dv._run_started_docker_exec("candidate", "true") == (
        124,
        "partial output",
        "timed out",
    )


def test_malformed_stdin_exit_2():
    out = io.StringIO()
    rc = dv.main(stdin=io.StringIO("not json"), stdout=out)
    assert rc == 2
    payload = json.loads(out.getvalue())
    assert payload["values"]["dev_verify_infrastructure_unavailable"] == 1.0
    assert payload["values"]["dev_verify_runner_protocol_unavailable"] == 1.0


@pytest.mark.parametrize(
    ("gate", "expected_rc"),
    [
        pytest.param((0, _passing_output("python"), ""), 2, id="gate-passes"),
        pytest.param(
            (124, "", "dev_verify timed out"), 124, id="gate-times-out",
        ),
    ],
)
def test_declared_probe_runner_error_is_explicitly_unavailable(
    monkeypatch,
    gate,
    expected_rc,
):
    gate_rc, gate_stdout, gate_stderr = gate
    monkeypatch.setattr(
        subprocess,
        "run",
        _fake_exec(rc=gate_rc, stdout=gate_stdout, stderr=gate_stderr),
    )
    monkeypatch.setattr(
        dv,
        "_run_declared_test_probes",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            ValueError("declared probe setup is invalid")
        ),
    )
    params = _params()
    params[dv.DECLARED_VERIFICATION_SURFACE_KEY] = ["tests/test_added.py"]

    rc, payload = _run(params)

    # After a gate command that timed out only a later command that never
    # started is exempt; any other probe error still sets the flag.
    assert rc == expected_rc
    values = payload["values"]
    assert values["dev_verify_candidate_process_returncode"] == float(gate_rc)
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert values["dev_verify_declared_probe_unavailable"] == 1.0


@pytest.mark.parametrize(
    "stdin",
    [
        pytest.param(
            lambda: io.StringIO("[" * 50_000 + "0" + "]" * 50_000),
            id="recursive-json",
        ),
        pytest.param(lambda: io.BytesIO(b"\xff"), id="invalid-utf8"),
    ],
)
def test_bench_config_decode_failures_exit_2(stdin):
    rc = dv.main(stdin=stdin(), stdout=io.StringIO())

    assert rc == 2


# ---------- seam: build_and_verify(gate="dev_verify") end-to-end ----------


def _make_instance(language: str):
    """Construct a DeepSWEInstance directly (no fixture tree). Only the
    fields synthesize_starter_spec + the worker read need to be real."""
    from crucible.products.deepswe.dataset import DeepSWEInstance

    return DeepSWEInstance(
        task_id="seam-task-1",
        ext_id="seam-ext-1",
        repo="ex/seam",
        repository_url="https://github.com/ex/seam",
        language=language,
        category="feature_request",
        display_title="T",
        display_description="D",
        base_commit_hash="0" * 40,
        docker_image="public.ecr.aws/x/seam:e",
        cpus=2,
        memory_mb=8192,
        storage_mb=20480,
        build_timeout_sec=1800.0,
        allow_internet=False,
        verifier_timeout_sec=1800.0,
        agent_timeout_sec=5400.0,
        instruction="Do the thing.",
    )


def test_dev_verify_seam_threads_language_without_top_level(monkeypatch):
    """The PRODUCTION seam: synthesize_starter_spec → build_and_verify(
    gate="dev_verify") → deepswe_dev_verify, driven by the SAME payload
    shape the worker emits (language only in deepswe_metadata, no
    top-level ``language``). This is the seam the P0 bug lived in:
    earlier unit tests hand-fed {"language": "python"} at the top level
    and so masked the broken language threading. Here the dev_verify
    runner must dispatch on the metadata language alone.

    ``build_and_verify`` invokes the runner as a real subprocess
    (``python -m <runner>``); we fake its bounded subprocess helper at that
    layer to invoke the runner's ``main`` in-process against the piped stdin,
    so the whole payload contract is exercised without docker."""
    from crucible.products.deepswe.spec_synthesis import synthesize_starter_spec
    from crucible.workflows import _build_verify as bv

    inst = _make_instance("rust")
    spec = synthesize_starter_spec(inst)
    assert spec.project_context.runners["dev_verify"] == (
        "crucible.products.deepswe.runners.deepswe_dev_verify"
    )

    # The worker's deepswe_metadata: container_id + language, NO
    # top-level language key (mirrors _build_run_architect_kwargs).
    extra_parameters = {
        "deepswe_metadata": {
            "container_id": "authcid",
            "language": inst.language,
        }
    }
    process_settlement_digest = "sha256:" + "a" * 64

    seen: dict = {}

    def _fake_runner_subprocess(
        argv,
        *,
        config_json,
        cwd=None,
        timeout=None,
        env=None,
        settlement_callback=None,
        writer_epoch_members=None,
    ):
        assert settlement_callback is not None
        assert writer_epoch_members is None
        # argv == [python, "-m", "<runner module>"]; run the runner's
        # main() in-process against the piped BenchConfig stdin.
        module = importlib.import_module(argv[-1])
        cfg = json.loads(config_json.decode("utf-8"))
        seen["parameters"] = cfg["parameters"]

        # The runner's docker exec is itself a subprocess.run — but
        # we've patched the symbol it imported, so stub by language.
        def _docker_exec(args, **kw):
            seen["docker_argv"] = list(args)
            return subprocess.CompletedProcess(
                args=args, returncode=0,
                stdout="test result: ok. 3 passed; 0 failed; 0 ignored\n",
                stderr="",
            )

        monkeypatch.setattr(dv.subprocess, "run", _docker_exec)
        out = io.StringIO()
        rc = module.main(stdin=io.StringIO(json.dumps(cfg)), stdout=out)
        settlement_callback(process_settlement_digest)
        return subprocess.CompletedProcess(
            args=argv, returncode=rc,
            stdout=out.getvalue().encode("utf-8"), stderr=b"",
        )

    monkeypatch.setattr(
        bv,
        "_run_runner_subprocess",
        _fake_runner_subprocess,
    )

    outcome = bv.build_and_verify(
        spec, slice_id="s1", cwd="/tmp",
        extra_parameters=extra_parameters, gate="dev_verify",
    )

    # The runner dispatched on the rust command, proving language
    # threaded through metadata (no top-level key was set).
    assert "cargo test" in seen["docker_argv"][5]
    assert seen["docker_argv"][:3] == ["docker", "exec", "authcid"]
    # No top-level language was injected by the seam.
    assert "language" not in seen["parameters"]
    # Gate passed → success classification, dev_verify field populated.
    assert outcome.classification == "success"
    assert outcome.dev_verify is not None
    assert outcome.dev_verify.values["tests_passed"] == 3.0
    assert (
        outcome.dev_verify.process_settlement_digest
        == process_settlement_digest
    )


# ---------- per-project dev_verify_command override ----------


def test_override_honored_over_language_default(monkeypatch):
    """A ``dev_verify_command`` in deepswe_metadata wins over the
    per-language default — the pilot-calibrated escape hatch for
    projects whose native orchestrator the default bypasses."""
    fake = _fake_exec(rc=0, stdout=_passing_output("python"))
    monkeypatch.setattr(subprocess, "run", fake)
    params = {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "auth123",
            "language": "python",
            "dev_verify_command": "cd /app && nox -s test",
        },
    }
    rc, _ = _run(params)
    assert rc == 0
    # The override ran verbatim; the python default (pytest) did not.
    assert "cd /app && nox -s test" in fake.calls[0][5]
    assert "timeout --signal=TERM" in fake.calls[0][5]
    assert "pytest" not in fake.calls[0][5]


def test_rust_override_honored_for_ordinary_dev_verify(monkeypatch):
    """Rust's project-native suite remains active outside sealed breach."""
    fake = _fake_exec(rc=0, stdout=_passing_output("rust"))
    monkeypatch.setattr(subprocess, "run", fake)
    params = {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "auth123",
            "language": "rust",
            "dev_verify_command": "cd /app && cargo test --test project_suite",
        },
    }

    rc, _ = _run(params)

    assert rc == 0
    assert "cd /app && cargo test --test project_suite" in fake.calls[0][5]
    assert "cargo build --quiet" not in fake.calls[0][5]


def test_override_rescues_unknown_language(monkeypatch):
    """With an override present, an unsupported / unset language no
    longer hard-fails — the override is a complete command on its own."""
    fake = _fake_exec(rc=0, stdout="  1 passing (1ms)\n")
    monkeypatch.setattr(subprocess, "run", fake)
    params = {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "auth123",
            "language": "cobol",
            "dev_verify_command": "cd /app && make check",
            "dev_verify_parser": "mocha",
        },
    }
    rc, _ = _run(params)
    assert rc == 0
    assert "cd /app && make check" in fake.calls[0][5]
    assert "timeout --signal=TERM" in fake.calls[0][5]


def test_empty_override_falls_back_to_language_default(monkeypatch):
    """A blank / whitespace override is ignored — the per-language
    default still applies (no accidental empty-command exec)."""
    fake = _fake_exec(rc=0, stdout=_passing_output("python"))
    monkeypatch.setattr(subprocess, "run", fake)
    params = {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "auth123",
            "language": "python",
            "dev_verify_command": "   ",
        },
    }
    rc, _ = _run(params)
    assert rc == 0
    assert f"pytest {PYTEST_DEV_VERIFY_MAXFAIL_ARG}" in fake.calls[0][5]


# ---------- override resolution table ----------


def test_resolve_override_task_wins_over_repo(monkeypatch):
    """task_id entry takes precedence over a repo-level entry."""
    from crucible.products.deepswe import dev_verify_overrides as ov

    monkeypatch.setattr(ov, "_TASK_OVERRIDES", {"t1": "cd /app && nox"})
    monkeypatch.setattr(ov, "_REPO_OVERRIDES", {"org/r": "cd /app && tox"})
    assert ov.resolve_dev_verify_command(task_id="t1", repo="org/r") == (
        "cd /app && nox"
    )


def test_resolve_override_repo_fallback(monkeypatch):
    """No task entry → repo-level entry applies."""
    from crucible.products.deepswe import dev_verify_overrides as ov

    monkeypatch.setattr(ov, "_TASK_OVERRIDES", {})
    monkeypatch.setattr(ov, "_REPO_OVERRIDES", {"org/r": "cd /app && tox"})
    assert ov.resolve_dev_verify_command(task_id="t1", repo="org/r") == (
        "cd /app && tox"
    )


def test_resolve_override_none_when_unregistered(monkeypatch):
    """No entry at either level → None (caller uses language default)."""
    from crucible.products.deepswe import dev_verify_overrides as ov

    monkeypatch.setattr(ov, "_TASK_OVERRIDES", {})
    monkeypatch.setattr(ov, "_REPO_OVERRIDES", {})
    assert ov.resolve_dev_verify_command(task_id="t1", repo="org/r") is None


def test_calibrated_go_overrides_present():
    """Regression guard for the 2026-06-16 Go calibration: `go test ./...`
    fails at baseline on these repos, so the production table must carry a
    scoped, baseline-green override (not fall back to the broken default)."""
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_dev_verify_command,
    )
    abs_cmd = resolve_dev_verify_command(task_id="x", repo="abs-lang/abs")
    assert abs_cmd is not None
    assert "CONTEXT=abs" in abs_cmd            # env fix for TestEnv/TestCommand
    assert "go test -tags osusergo -json" in abs_cmd
    assert "/app/(js)(/|$)" in abs_cmd

    al_cmd = resolve_dev_verify_command(task_id="x", repo="rhysd/actionlint")
    assert al_cmd is not None
    assert "go test -json" in al_cmd and "/app/(scripts)(/|$)" in al_cmd


_ABS_GATE = (
    "cd /app && set -o pipefail && "
    "pkgs=$(CONTEXT=abs USER=crucible go list -tags osusergo "
    "-e -f '{{.Dir}}' ./... | grep -v -E '^/app/(js)(/|$)') && "
    "built=$(CONTEXT=abs USER=crucible go list -tags osusergo "
    "-e -f '{{if or .GoFiles .CgoFiles}}{{.Dir}}{{end}}' ./... | "
    "grep -v -E '^/app/(js)(/|$)') && "
    "CONTEXT=abs USER=crucible go build -tags osusergo $built && "
    "CONTEXT=abs USER=crucible go test -tags osusergo -json $pkgs "
    "-skip '^(TestUpdateAvailable|TestCommand)$'"
)


def test_go_overrides_keep_user_lookup_and_name_the_offline_skip():
    """The runtime uid has no passwd entry: abs's TestMisc passes with Go's
    pure os/user, which falls back to $USER and $HOME.  Its TestCommand
    leaves a background process, which the exec supervisor does not allow.
    participle's image lacks a module only its nested _examples module
    requires.  Both gates are rendered from runner-owned Go forms, with the
    skipped tests as one anchored expression."""
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_dev_verify_command,
    )

    abs_cmd = resolve_dev_verify_command(task_id="x", repo="abs-lang/abs")
    assert abs_cmd == _ABS_GATE
    assert "CGO_ENABLED" not in abs_cmd and "TestMisc" not in abs_cmd
    participle = resolve_dev_verify_command(
        task_id="participle-grammar-conflict-analysis",
        repo="alecthomas/participle",
    )
    assert participle == (
        dv._LANG_TO_COMMAND["go"] + " -skip '^(TestLexerConformanceGenerated)$'"
    )
    actionlint = resolve_dev_verify_command(
        task_id="x", repo="rhysd/actionlint",
    )
    assert actionlint == (
        "cd /app && set -o pipefail && "
        "pkgs=$(go list -e -f '{{.Dir}}' ./... | "
        "grep -v -E '^/app/(scripts)(/|$)') && "
        "built=$(go list -e -f '{{if or .GoFiles .CgoFiles}}{{.Dir}}{{end}}' "
        "./... | grep -v -E '^/app/(scripts)(/|$)') && "
        "go build $built && go test -json $pkgs"
    )
    # A kept package of test files only is tested and not built: go build
    # refuses an explicit directory without non-test files, as ./... does not.
    for gate in (abs_cmd, actionlint):
        assert "go build $pkgs" not in gate and " $pkgs" in gate


def test_go_task_without_entry_keeps_the_default_gate_byte_for_byte(
    monkeypatch: pytest.MonkeyPatch,
):
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_dev_verify_command,
        resolve_go_test_form,
    )

    assert resolve_dev_verify_command(
        task_id="task-task-graph-export", repo="go-task/task",
    ) is None
    assert dv._LANG_TO_COMMAND["go"] == (
        "cd /app && go build ./... && go test -json ./..."
    )
    assert resolve_go_test_form(dv._LANG_TO_COMMAND["go"]) is None
    assert resolve_go_test_form("cd /app && go test -json ./... -skip X") is None

    commands: list[str] = []

    def _docker_exec(_container_id: str, command: str, **_kwargs):
        commands.append(command)
        if " list " in command:
            return 0, "example.com/m/pkg\n", ""
        event = json.dumps({
            "Action": "pass", "Package": "example.com/m/pkg",
            "Test": "TestBreachRaceA",
        })
        return 0, event + "\n", ""

    monkeypatch.setattr(dv, "_run_docker_exec", _docker_exec)
    dv._go_exact_observations("candidate", {
        "breach_test_file": "pkg/breach_test.go",
        "breach_attack_ids": ["race_a"],
        "deepswe_metadata": {"language": "go"},
    })
    assert commands == [
        "cd /app && go list -f '{{.ImportPath}}' ./pkg",
        "cd /app && go test -json ./pkg -run '^TestBreachRaceA$' -count=1",
    ]


def test_go_forms_render_distinct_gates():
    """A form is found by its rendered gate, so no two forms render one."""
    from crucible.products.deepswe import dev_verify_overrides

    forms = tuple(dev_verify_overrides._GO_TEST_FORMS.values())
    gates = [form.gate_command() for form in forms]
    assert len(set(gates)) == len(gates)
    for form, gate in zip(forms, gates):
        assert dev_verify_overrides.resolve_go_test_form(gate) is form


def test_go_form_renders_gate_and_observation_with_one_env_and_tags(
    monkeypatch: pytest.MonkeyPatch,
):
    """The exact observation of one attack runs `go list` and `go test`
    with the environment and build tags the form's gate runs with."""
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_dev_verify_command,
        resolve_go_test_form,
    )

    gate = resolve_dev_verify_command(task_id="x", repo="abs-lang/abs")
    assert gate is not None
    form = resolve_go_test_form(gate)
    assert form is not None
    assert form.gate_command() == gate
    prefix = "CONTEXT=abs USER=crucible go "
    for verb in ("list", "build", "test"):
        assert f"{prefix}{verb} -tags osusergo " in gate

    commands: list[str] = []

    def _docker_exec(_container_id: str, command: str, **_kwargs):
        commands.append(command)
        if " list " in command:
            return 0, "github.com/abs-lang/abs/evaluator\n", ""
        event = json.dumps({
            "Action": "pass",
            "Package": "github.com/abs-lang/abs/evaluator",
            "Test": "TestBreachUserLookup",
        })
        return 0, event + "\n", ""

    monkeypatch.setattr(dv, "_run_docker_exec", _docker_exec)
    observations = dv._go_exact_observations("candidate", {
        "breach_test_file": "evaluator/breach_test.go",
        "breach_attack_ids": ["user_lookup"],
        "deepswe_metadata": {"language": "go", "dev_verify_command": gate},
    })
    assert observations[0]["status"] == "passed"
    assert commands == [
        "cd /app && CONTEXT=abs USER=crucible go list -tags osusergo "
        "-f '{{.ImportPath}}' ./evaluator",
        "cd /app && CONTEXT=abs USER=crucible go test -tags osusergo -json "
        "./evaluator -run '^TestBreachUserLookup$' -count=1",
    ]


def test_go_observation_refuses_a_free_go_gate_command(
    monkeypatch: pytest.MonkeyPatch,
):
    def _docker_exec(*_args, **_kwargs):
        raise AssertionError("no command may run")

    monkeypatch.setattr(dv, "_run_docker_exec", _docker_exec)
    with pytest.raises(ValueError, match="runner-owned Go form"):
        dv._go_exact_observations("candidate", {
            "breach_test_file": "pkg/breach_test.go",
            "breach_attack_ids": ["race_a"],
            "deepswe_metadata": {
                "language": "go",
                "dev_verify_command": "cd /app && FOO=1 go test -json ./...",
            },
        })


@pytest.mark.parametrize(
    "fields",
    (
        {"env": (("PATH", "/tmp"),)},
        {"env": (("GOFLAGS", "-mod=mod"),)},
        {"env": (("GOPROXY", "direct"),)},
        {"env": (("GONOSUMDB", "*"),)},
        {"env": (("GOMODCACHE", "/tmp/m"),)},
        {"env": (("GOTOOLCHAIN", "local"),)},
        {"env": (("CONTEXT", "other"),)},
        {"env": (("USER", "root"),)},
        {"env": (("CONTEXT", "abs"), ("CONTEXT", "abs"))},
        {"build_tags": ("osusergo,netgo",)},
        {"build_tags": ("",)},
        {"skip_tests": ("Test.*",)},
        {"skip_tests": ("TestA|TestB",)},
        # Every Go attack is TestBreach<Name>: a form cannot skip one, so an
        # attack is never left out of the suite while observed alone.
        {"skip_tests": ("TestBreachRaceA",)},
        {"skip_tests": ("TestBreach",)},
        {"exclude_packages": ("../x",)},
        {"exclude_packages": ("/app/js",)},
        {"exclude_packages": ("a/./b",)},
        {"exclude_packages": ("js/",)},
        {"exclude_packages": ("",)},
        {"exclude_packages": ("a b",)},
        # Each field is a tuple of str (env: of str pairs); a string is not
        # read one character at a time, a list is not taken for a tuple.
        {"build_tags": "osusergo"},
        {"skip_tests": "TestA"},
        {"exclude_packages": "scripts"},
        {"env": "USER=crucible"},
        {"build_tags": ["osusergo"]},
        {"skip_tests": ["TestA"]},
        {"exclude_packages": ["scripts"]},
        {"env": [("USER", "crucible")]},
        {"env": (["USER", "crucible"],)},
        {"build_tags": (1,)},
        {"skip_tests": (None,)},
        {"exclude_packages": (b"scripts",)},
        {"env": (("USER", 1),)},
        {"env": ((1, "crucible"),)},
        {"env": (("USER", "crucible", "x"),)},
        {"env": (("USER",),)},
        {"env": ("USER",)},
    ),
)
def test_go_form_admits_only_its_closed_lists(fields: dict):
    from crucible.products.deepswe.dev_verify_overrides import GoTestForm

    with pytest.raises(ValueError, match="Go form"):
        GoTestForm(**fields)


def test_go_form_owns_its_package_exclusions_by_clean_prefix():
    from crucible.products.deepswe.dev_verify_overrides import GoTestForm

    form = GoTestForm(exclude_packages=("scripts",))
    assert form.excludes_directory("scripts")
    assert form.excludes_directory("scripts/check-x")
    assert not form.excludes_directory("scriptsx")
    assert not form.excludes_directory("")
    assert not form.excludes_directory("rule/scripts")


def test_calibrated_typescript_overrides_present():
    """Regression guard for the 2026-06-16 TS calibration: the `npm test`
    default mis-fires per-project (typecheck/bundle tests fail at
    baseline), so each repo carries its real unit-test runner."""
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_dev_verify_command,
    )
    aw = resolve_dev_verify_command(task_id="x", repo="jeffijoe/awilix")
    assert aw is not None and "jest" in aw and "rollup" in aw  # skip bundle suite
    ark = resolve_dev_verify_command(task_id="x", repo="arktypeio/arktype")
    assert ark is not None and "pnpm test" in ark
    cl = resolve_dev_verify_command(task_id="x", repo="bombshell-dev/clack")
    assert cl is not None and "pnpm test" in cl
    optique = resolve_dev_verify_command(task_id="x", repo="dahlia/optique")
    assert optique is not None and "/packages/core" in optique
    ink = resolve_dev_verify_command(task_id="x", repo="vadimdemedes/ink")
    assert ink is not None and "ava --tap" in ink


def test_obsidian_linter_gate_runs_jest_without_the_esbuild_bundle():
    """The image's pnpm layout leaves two phantom imports unresolvable for
    esbuild, and the failed build leaves esbuild's service process behind;
    the project's own jest needs no build.  One repository entry covers the
    repository's tasks."""
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_dev_verify_command,
    )

    for task_id in (
        "obsidian-linter-scoped-ignore-markers",
        "obsidian-linter-link-format-conversion",
        "obsidian-linter-auto-table-of-contents",
    ):
        command = resolve_dev_verify_command(
            task_id=task_id, repo="platers/obsidian-linter",
        )
        assert command == (
            "cd /app && npx --no-install jest --silent --reporters=summary"
        )
        assert "build" not in command


def test_kea_gate_and_probe_run_jest_outside_the_image_production_env():
    """kea's image sets NODE_ENV=production, so React refuses act(); the
    package script's BABEL_ENV=test is needed for jest's transform.  The
    gate keeps every step of the project's `npm test`, and the exact probe
    runs jest with the same two variables."""
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_dev_verify_command,
        resolve_javascript_probe_profile,
    )

    command = resolve_dev_verify_command(
        task_id="kea-atomic-signal-selectors", repo="keajs/kea",
    )
    assert command == (
        "cd /app && npm run build --if-present && "
        "NODE_ENV=test BABEL_ENV=test pnpm exec jest --silent && "
        "pnpm run test:tsd && pnpm run test:types"
    )
    assert "--testNamePattern" not in command
    profile = resolve_javascript_probe_profile(
        task_id="kea-atomic-signal-selectors"
    )
    assert profile is not None
    assert profile.parser_kind == "jest"
    assert profile.workdir == "/app"
    assert profile.executable == (
        "env", "NODE_ENV=test", "BABEL_ENV=test", "pnpm", "exec", "jest",
    )
    assert profile.setup_command == ""


def test_rust_gates_of_pest_and_boa_follow_their_calibration():
    """pest's default features fail one pest_vm test at base; the project's
    CI tests with features.  boa's whole workspace outgrows the storage
    quota, so its gate is scoped to the task's crate.  fd's default gate is
    green and has no entry."""
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_dev_verify_command,
    )

    pest = resolve_dev_verify_command(
        task_id="pest-character-class-coalescing", repo="pest-parser/pest",
    )
    assert pest == (
        "cd /app && cargo build --quiet && FORCE_COLOR=1 cargo test "
        "--workspace --no-fail-fast --features "
        "pretty-print,const_prec_climber,memchr,grammar-extras,miette-error"
    )
    boa = resolve_dev_verify_command(
        task_id="boa-hierarchical-evaluation-cancellation", repo="boa-dev/boa",
    )
    assert boa == (
        "cd /app && cargo build --quiet -p boa_engine && "
        "cargo test -p boa_engine --no-fail-fast"
    )
    assert "NO_HUSKY_HOOKS" not in boa
    assert resolve_dev_verify_command(task_id="x", repo="boa-dev/boa") is None
    assert resolve_dev_verify_command(
        task_id="fd-deterministic-multi-key-sorting", repo="sharkdp/fd",
    ) is None


def test_calibrated_javascript_exact_probe_profiles_are_sealed():
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_javascript_probe_profile,
    )

    optique = resolve_javascript_probe_profile(
        task_id="optique-conditional-option-dependencies"
    )
    assert optique is not None
    assert optique.parser_kind == "node-tap"
    assert optique.workdir == "/app/packages/core"
    assert optique.setup_command == "pnpm exec tsdown"

    clack = resolve_javascript_probe_profile(
        task_id="clack-async-autocomplete-options"
    )
    assert clack is not None
    assert clack.parser_kind == "vitest"
    assert clack.workdir == "/app/packages/prompts"

    ink = resolve_javascript_probe_profile(task_id="ink-grid-box-layout")
    assert ink is not None
    assert ink.parser_kind == "ava-tap"
    assert ink.executable[-1] == "ava"


def test_calibrated_per_project_default_misfire_overrides():
    """Regression guard for the 2026-06-16 6-default verification: even
    python/rust/js defaults mis-fire/no-op per-project (dev_verify is
    per-project, not per-language). These carry baseline-green overrides."""
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_dev_verify_command,
    )
    # bandit: no override (the adversarial phase refuses one on a Python
    # task); the default command compares its one base error by id.
    assert resolve_dev_verify_command(
        task_id="bandit-interprocedural-taint-checks", repo="PyCQA/bandit",
    ) is None
    # oxvg: workspace — root cargo test collects 0 tests.
    o = resolve_dev_verify_command(task_id="x", repo="noahbald/oxvg")
    assert o is not None and "--workspace" in o
    # katex: jest only (skip yarn lint/ts + yarn-version pin).
    k = resolve_dev_verify_command(task_id="x", repo="KaTeX/KaTeX")
    assert k is not None and "jest" in k
    # testem: no task entry; the task resolves like a task of its repository
    # without one, to the language default.
    t = resolve_dev_verify_command(
        task_id="testem-bail-on-test-failure", repo="testem/testem",
    )
    assert t == resolve_dev_verify_command(
        task_id="example-task-without-entry", repo="testem/testem",
    )
    assert t is None


def test_python_gate_commands_report_failed_and_errored_ids():
    """A project's ``addopts`` can drop pytest's FAILED/ERROR short-summary
    lines (httpx sets ``-rxXs``); the strict parser then sees failures
    without ids, and a red clean base cannot be compared.  The ``-r`` given
    on the command line replaces the one from ``addopts``."""
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_dev_verify_command,
    )

    assert dv._LANG_TO_COMMAND["python"].split()[-1] == "-rfE"
    assert resolve_dev_verify_command(task_id="x", repo="PyCQA/bandit") is None


def test_python_gate_command_restores_failed_ids_hidden_by_addopts(tmp_path):
    from crucible.common.runners.pytest_policy import (
        PYTEST_DEV_VERIFY_REPORT_ARG,
    )
    from crucible.products.deepswe.runners.dev_verify_outcome import (
        parse_test_outcome,
    )

    (tmp_path / "pytest.ini").write_text(
        "[pytest]\naddopts = -rxXs\n", encoding="utf-8",
    )
    (tmp_path / "test_project.py").write_text(
        "def test_passes():\n    assert True\n\n"
        "def test_fails():\n    assert False\n",
        encoding="utf-8",
    )
    command = dv._LANG_TO_COMMAND["python"]
    gate_args = shlex.split(command.split(" && ", 1)[1])
    assert gate_args[0] == "pytest"
    env = {
        key: value for key, value in os.environ.items()
        if not key.startswith("PYTEST_")
    }

    def _outcome(args: list[str]):
        completed = subprocess.run(
            [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        return parse_test_outcome(
            language="python",
            command=command,
            actual_returncode=completed.returncode,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )

    reported = _outcome(gate_args[1:])
    hidden = _outcome([
        arg for arg in gate_args[1:] if arg != PYTEST_DEV_VERIFY_REPORT_ARG
    ])

    assert reported.structurally_valid, reported.structural_error
    assert [failure[0] for failure in reported.failures] == [
        "test_project.py::test_fails"
    ]
    assert not hidden.structurally_valid


# ---------- paths the gate command itself creates in the checkout ----------


_GATE_CREATED = ("Cargo.lock", "coverage")


class _ScriptedContainer:
    """Answer the runner's contained commands and keep them in order.

    The presence probe and the removal are recognized by the exact script
    the runner renders for the recorded paths, and an exact pytest
    observation, which passes, by its observer module; anything else is the
    gate.  An exception given as an answer is raised, as a host error would
    be.
    """

    def __init__(
        self,
        *,
        gate=(0, "1 passed in 0.10s", ""),
        present: tuple[str, ...] = (),
        probe=None,
        removal=None,
    ) -> None:
        self.gate = gate
        self.present = present
        self.probe = probe
        self.removal = removal
        self.calls: list[tuple[str, str, str]] = []
        self._removals = {
            dv._gate_created_removal_script(paths): len(paths)
            for paths in (_GATE_CREATED, _GATE_CREATED[:1], _GATE_CREATED[1:])
        }

    def kinds(self) -> list[str]:
        return [kind for kind, _container, _command in self.calls]

    def __call__(self, container_id, command, *, timeout=None, deadline=None):
        del timeout, deadline
        if command == dv._gate_created_probe_script(_GATE_CREATED):
            self.calls.append(("probe", container_id, command))
            if isinstance(self.probe, BaseException):
                raise self.probe
            if self.probe is not None:
                return self.probe
            return 0, "".join(
                "present\n" if path in self.present else "absent\n"
                for path in _GATE_CREATED
            ), ""
        if command in self._removals:
            self.calls.append(("removal", container_id, command))
            if isinstance(self.removal, BaseException):
                raise self.removal
            if self.removal is not None:
                return self.removal
            return 0, "removed\n" * self._removals[command], ""
        if "_crucible_exact_pytest_observer" in command:
            self.calls.append(("observation", container_id, command))
            return PYTEST_OBSERVER_PASSED, "", ""
        self.calls.append(("gate", container_id, command))
        if isinstance(self.gate, BaseException):
            raise self.gate
        return self.gate


def _gate_created_params(paths: tuple[str, ...] = _GATE_CREATED) -> dict:
    params = _params()
    params["deepswe_metadata"][dv.GATE_CREATED_PATHS_KEY] = (
        dv.gate_created_paths_evidence(paths)
    )
    return params


def test_gate_created_paths_evidence_is_exact_and_bounded():
    assert dv.gate_created_paths_evidence(
        ("coverage", "Cargo.lock", "coverage")
    ) == {
        "schema_version": dv.GATE_CREATED_PATHS_SCHEMA,
        "paths": ["Cargo.lock", "coverage"],
    }
    assert dv._validated_gate_created_paths(
        _gate_created_params()["deepswe_metadata"]
    ) == _GATE_CREATED
    assert dv._validated_gate_created_paths({}) == ()

    at_most = tuple(
        f"p{index:03d}" for index in range(dv.MAX_GATE_CREATED_PATHS)
    )
    assert dv.gate_created_paths_evidence(at_most) is not None
    largest = tuple(f"{index:02d}" + "x" * 254 for index in range(64))
    assert sum(map(len, largest)) == dv.MAX_GATE_CREATED_PATH_BYTES
    assert dv.gate_created_paths_evidence(largest) is not None

    for unbindable in (
        (),
        (*at_most, "one-more"),
        (*largest, "y"),
        ("/app/absolute",),
        (".",),
        ("..",),
        ("a/../b",),
        ("a//b",),
        ("a/",),
        ("./a",),
        (".git/hooks/pre-commit",),
        ("pkg/.GIT",),
        ("line\nbreak",),
        ("tab\tname",),
        (os.fsdecode(b"caf\xe9"),),
        ("coverage", "coverage/html"),
        ("",),
        (7,),
        ("coverage", 7),
        "coverage",
        b"coverage",
        None,
        7,
    ):
        # Never an exception: the caller reads ``None`` as nothing it can bind.
        assert dv.gate_created_paths_evidence(unbindable) is None, unbindable


@pytest.mark.parametrize(
    ("breach_round", "kinds"),
    [
        pytest.param(False, ["probe", "gate", "removal"], id="tier-gate"),
        # The observer commands of a breach round are candidate commands too:
        # the removal is issued after them.
        pytest.param(
            True,
            ["probe", "gate", "observation", "removal"],
            id="breach-gate",
        ),
    ],
)
def test_recorded_gate_created_paths_are_removed_after_the_gate_run(
    monkeypatch,
    breach_round,
    kinds,
):
    container = _ScriptedContainer()
    monkeypatch.setattr(dv, "_run_docker_exec", container)
    parameters = _gate_created_params()
    if breach_round:
        parameters.update(_BREACH_GATE_PARAMETERS)

    rc, payload = _run(parameters)

    assert rc == 0
    assert container.kinds() == kinds
    assert {candidate for _kind, candidate, _command in container.calls} == {
        "auth123"
    }
    assert container.calls[1][2] == dv._LANG_TO_COMMAND["python"]
    assert container.calls[-1][2] == dv._gate_created_removal_script(
        _GATE_CREATED
    )
    values = payload["values"]
    assert values["dev_verify_gate_created_paths_removed"] == 2.0
    assert values["dev_verify_infrastructure_unavailable"] == 0.0
    assert "dev_verify_gate_residue_unavailable" not in values
    assert values["returncode"] == 0.0


@pytest.mark.parametrize(
    ("present", "removed"),
    [
        pytest.param(("Cargo.lock",), ("coverage",), id="one-present"),
        pytest.param(_GATE_CREATED, (), id="all-present"),
    ],
)
def test_recorded_path_present_before_the_gate_run_is_left_in_place(
    monkeypatch,
    present,
    removed,
):
    container = _ScriptedContainer(present=present)
    monkeypatch.setattr(dv, "_run_docker_exec", container)

    rc, payload = _run(_gate_created_params())

    assert rc == 0
    if removed:
        # Only what was absent before this run can be this run's residue.
        assert container.kinds() == ["probe", "gate", "removal"]
        assert container.calls[2][2] == dv._gate_created_removal_script(
            removed
        )
        assert payload["values"]["dev_verify_gate_created_paths_removed"] == 1.0
    else:
        assert container.kinds() == ["probe", "gate"]
        assert "dev_verify_gate_created_paths_removed" not in payload["values"]


def test_gate_created_paths_are_removed_after_a_failing_gate_run(monkeypatch):
    container = _ScriptedContainer(gate=(1, _PYTEST_FAILING_OUTPUT, ""))
    monkeypatch.setattr(dv, "_run_docker_exec", container)

    rc, payload = _run(_gate_created_params())

    assert rc == 1
    assert container.kinds() == ["probe", "gate", "removal"]
    assert payload["values"]["dev_verify_gate_created_paths_removed"] == 2.0
    assert payload["values"]["dev_verify_infrastructure_unavailable"] == 0.0


@pytest.mark.parametrize(
    ("failure", "kinds"),
    [
        pytest.param(
            {"probe": (1, "", "no such container")}, ["probe"], id="probe",
        ),
        pytest.param(
            {"probe": (0, "absent\n", "")}, ["probe"], id="probe-short-output",
        ),
        pytest.param(
            {"removal": (44, "", "")},
            ["probe", "gate", "removal"],
            id="removal-refused",
        ),
        # Current behaviour; whether a gate whose tests failed should keep
        # its own status after a failed removal is an open decision
        # (deepswe-gate/OI-9/corr-3).
        pytest.param(
            {"gate": (1, _PYTEST_FAILING_OUTPUT, ""), "removal": (44, "", "")},
            ["probe", "gate", "removal"],
            id="failing-gate-removal-refused",
        ),
        pytest.param(
            {"removal": (0, "removed\nkept\n", "")},
            ["probe", "gate", "removal"],
            id="removal-unknown-line",
        ),
        pytest.param(
            {"removal": PermissionError(13, "helper cache is not writable")},
            ["probe", "gate", "removal"],
            id="removal-host-error",
        ),
    ],
)
def test_gate_created_path_handling_failure_is_infrastructure_unavailable(
    monkeypatch,
    failure,
    kinds,
):
    container = _ScriptedContainer(**failure)
    monkeypatch.setattr(dv, "_run_docker_exec", container)

    rc, payload = _run(_gate_created_params())

    # A gate whose own residue could not be handled is neither a pass nor
    # the slice's fault; without the probe the gate command does not run.
    assert rc == 2
    assert container.kinds() == kinds
    values = payload["values"]
    assert values["returncode"] == 2.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert values["dev_verify_gate_residue_unavailable"] == 1.0
    assert "dev_verify_gate_created_paths_removed" not in values
    assert "gate-created path" in payload["raw_output"]


def test_gate_created_paths_are_not_removed_after_the_runner_deadline(
    monkeypatch,
):
    container = _ScriptedContainer(
        removal=dv._RunnerDeadlineExceeded(
            "workflow-owned development-verifier deadline expired"
        ),
    )
    monkeypatch.setattr(dv, "_run_docker_exec", container)

    rc, payload = _run(_gate_created_params())

    # No mutation after the workflow-owned window, and a timeout stays one.
    assert rc == 124
    assert container.kinds() == ["probe", "gate", "removal"]
    values = payload["values"]
    assert values["returncode"] == 124.0
    assert values["dev_verify_infrastructure_unavailable"] == 0.0
    assert "dev_verify_gate_residue_unavailable" not in values
    assert "dev_verify_gate_created_paths_removed" not in values


@pytest.mark.parametrize(
    ("removal", "removed"),
    [
        pytest.param(None, 2.0, id="removal-succeeds"),
        pytest.param((44, "", ""), None, id="removal-refused"),
        pytest.param(
            (124, "", "dev_verify timed out"), None, id="removal-times-out",
        ),
        pytest.param(
            PermissionError(13, "helper cache is not writable"),
            None,
            id="removal-host-error",
        ),
    ],
)
def test_gate_command_timeout_stays_a_timeout_with_recorded_paths(
    monkeypatch,
    removal,
    removed,
):
    container = _ScriptedContainer(
        gate=(124, "", "dev_verify timed out"),
        removal=removal,
    )
    monkeypatch.setattr(dv, "_run_docker_exec", container)

    rc, payload = _run(_gate_created_params())

    # The removal still runs after a gate command that timed out.  Whatever
    # becomes of it, the timeout stays attributed to the candidate: a failed
    # removal is reported and does not make the gate "unavailable".
    assert rc == 124
    assert container.kinds() == ["probe", "gate", "removal"]
    values = payload["values"]
    assert values["returncode"] == 124.0
    assert values["dev_verify_candidate_process_returncode"] == 124.0
    assert values["dev_verify_infrastructure_unavailable"] == 0.0
    assert not _evidence_unavailable(rc, values)
    if removed is None:
        assert values["dev_verify_gate_residue_unavailable"] == 1.0
        assert "dev_verify_gate_created_paths_removed" not in values
        assert "[crucible gate-created paths]" in payload["raw_output"]
        assert "status=unavailable" in payload["raw_output"]
    else:
        assert values["dev_verify_gate_created_paths_removed"] == removed
        assert "dev_verify_gate_residue_unavailable" not in values


@pytest.mark.parametrize(
    "returncode",
    [dv.CONTAINMENT_NOT_STARTED_RC, dv.CONTAINMENT_UNUSABLE_RC],
)
def test_gate_created_paths_are_not_removed_without_a_usable_gate_run(
    monkeypatch,
    returncode,
):
    container = _ScriptedContainer(gate=(returncode, "", "docker failed"))
    monkeypatch.setattr(dv, "_run_docker_exec", container)

    rc, payload = _run(_gate_created_params())

    # Nothing ran, or the container is gone: there is nothing to remove.
    assert rc == returncode
    assert container.kinds() == ["probe", "gate"]
    assert "dev_verify_gate_created_paths_removed" not in payload["values"]


# A breach round runs this runner for its pre-fix and its post-fix gate.  It
# reads the typed observation failure of the result and never the
# infrastructure flag, so a gate that ends before its observations has to
# carry one.

_BREACH_GATE_PARAMETERS = {
    "breach_observations": True,
    "breach_attack_ids": ["transport"],
    "breach_test_file": "tests/test_breach.py",
}
_HOST_ERROR = PermissionError(13, "helper cache is not writable")
_RESIDUE_UNAVAILABLE_VALUES = {
    "returncode": 2.0,
    "dev_verify_infrastructure_unavailable": 1.0,
    "dev_verify_gate_residue_unavailable": 1.0,
}


def _breach_reads(rc: int, payload: dict) -> dict[str, str] | None:
    """Ask the breach workflow what it reads from one gate result."""
    from crucible.workflows import _build_verify as bv
    from crucible.workflows import breach

    return breach._gate_observation_failure(
        bv.BuildVerifyOutcome(
            classification="dev_verify_unavailable",
            build=None,
            verify=None,
            dev_verify=bv.RunnerResult(
                role="dev_verify",
                runner="crucible.products.deepswe.runners.deepswe_dev_verify",
                returncode=rc,
                values=payload["values"],
                raw_output=json.dumps(payload).encode("utf-8"),
                stderr=b"",
                duration_s=0.0,
            ),
        )
    )


@pytest.mark.parametrize(
    "breach_round",
    [
        pytest.param(True, id="breach-gate"),
        pytest.param(False, id="tier-gate"),
    ],
)
@pytest.mark.parametrize(
    ("record", "answers", "kinds", "expected_rc", "expected_values", "detail"),
    [
        pytest.param(
            False,
            {"gate": _DOCKER_FAILED_FIRST},
            ["gate"],
            dv.CONTAINMENT_NOT_STARTED_RC,
            _NOT_STARTED_VALUES,
            (
                "contained command never started: ",
                "Cannot connect to the Docker daemon",
            ),
            id="gate-never-started",
        ),
        pytest.param(
            False,
            {"gate": (dv.CONTAINMENT_NOT_STARTED_RC, "", "")},
            ["gate"],
            dv.CONTAINMENT_NOT_STARTED_RC,
            _NOT_STARTED_VALUES,
            ("contained command never started: no diagnostic",),
            id="gate-never-started-without-diagnostic",
        ),
        pytest.param(
            True,
            {"gate": _DOCKER_FAILED_FIRST},
            ["probe", "gate"],
            dv.CONTAINMENT_NOT_STARTED_RC,
            _NOT_STARTED_VALUES,
            (
                "contained command never started: ",
                "Cannot connect to the Docker daemon",
            ),
            id="gate-never-started-after-the-probe",
        ),
        pytest.param(
            False,
            {"gate": _HOST_ERROR},
            ["gate"],
            2,
            {
                "returncode": 2.0,
                "dev_verify_infrastructure_unavailable": 1.0,
                "dev_verify_containment_unavailable": 1.0,
            },
            (
                "contained execution failed on the host",
                "PermissionError",
                "helper cache is not writable",
            ),
            id="gate-host-error",
        ),
        pytest.param(
            True,
            {"probe": _DOCKER_FAILED_FIRST},
            ["probe"],
            2,
            _RESIDUE_UNAVAILABLE_VALUES,
            (
                "gate-created path probe failed",
                f"rc={dv.CONTAINMENT_NOT_STARTED_RC}",
                "Cannot connect to the Docker daemon",
            ),
            id="probe-never-started",
        ),
        pytest.param(
            True,
            {"probe": (0, "absent\n", "")},
            ["probe"],
            2,
            _RESIDUE_UNAVAILABLE_VALUES,
            ("gate-created path probe failed", "lines=1/2"),
            id="probe-short-output",
        ),
        pytest.param(
            True,
            {"probe": _HOST_ERROR},
            ["probe"],
            2,
            _RESIDUE_UNAVAILABLE_VALUES,
            ("helper cache is not writable",),
            id="probe-host-error",
        ),
    ],
)
def test_gate_that_ends_before_its_observations_is_typed_for_a_breach_round(
    monkeypatch,
    breach_round,
    record,
    answers,
    kinds,
    expected_rc,
    expected_values,
    detail,
):
    from crucible.common.runners.breach_observation import (
        BREACH_OBSERVATION_FAILURE_KEY,
        BREACH_OBSERVATION_FAILURE_SCHEMA,
    )

    container = _ScriptedContainer(**answers)
    monkeypatch.setattr(dv, "_run_docker_exec", container)
    parameters = _gate_created_params() if record else _params()
    if breach_round:
        parameters.update(_BREACH_GATE_PARAMETERS)

    rc, payload = _run(parameters)

    # The exit is the same for a tier gate and a breach gate, and no
    # observer command follows it.
    assert rc == expected_rc
    assert container.kinds() == kinds
    assert payload["values"] == expected_values
    assert payload["test_observations"] == []
    read = _breach_reads(rc, payload)
    if not breach_round:
        assert BREACH_OBSERVATION_FAILURE_KEY not in payload
        assert read is None
        return
    # Without the envelope the round would not end here: the missing
    # observations would become runner_error blockers, and the Docker text
    # the repair diagnostics of a paid Test Author turn.
    failure = payload[BREACH_OBSERVATION_FAILURE_KEY]
    assert set(failure) == {"schema_version", "kind", "detail"}
    assert failure["schema_version"] == BREACH_OBSERVATION_FAILURE_SCHEMA
    assert failure["kind"] == "infrastructure"
    for fragment in detail:
        assert fragment in failure["detail"]
    # The breach workflow accepts the envelope as it is; a malformed one
    # would come back as a ``channel`` failure with another detail.
    assert read == failure


def _rust_breach_gate_with_discovery_failure(monkeypatch, gate_answer):
    """Script a Rust breach gate whose ``cargo test -- --list`` fails."""

    calls: list[str] = []

    def fake_exec(_container_id, command, **_kwargs):
        calls.append(command)
        if "-- --list" in command:
            return 101, "", "error: could not compile `widget` (bin test)\n"
        return gate_answer

    monkeypatch.setattr(dv, "_run_docker_exec", fake_exec)
    parameters = _params(language="rust")
    parameters.update({
        "breach_observations": True,
        "breach_attack_ids": ["attack_ordering_contract"],
    })
    return calls, parameters


def test_observation_failure_after_an_invalid_gate_keeps_compiler_output(
    monkeypatch,
) -> None:
    """A gate that did not compile keeps its own output for a repair turn."""

    from crucible.common.runners.breach_observation import (
        BREACH_OBSERVATION_FAILURE_KEY,
    )

    first_error = "error[E0599]: no method named `rank_by` found for `Rows`"
    filler = "".join(
        f"   --> src/order.rs:{line}:9 note: unrelated context line\n"
        for line in range(60)
    )
    compiler_output = (
        "   Compiling widget v0.1.0 (/app)\n"
        + first_error + "\n"
        + filler
        + "error: could not compile `widget` (bin \"widget\") due to 1 previous"
        " error\n"
    )
    assert len(compiler_output) > 1_000
    _calls, parameters = _rust_breach_gate_with_discovery_failure(
        monkeypatch, (101, "", compiler_output),
    )

    rc, payload = _run(parameters)

    assert rc != 0
    assert payload["values"]["dev_verify_structurally_valid"] == 0.0
    failure = payload[BREACH_OBSERVATION_FAILURE_KEY]
    assert failure["kind"] == "channel"
    assert "cargo test discovery failed" in failure["detail"]
    raw_output = payload["raw_output"]
    assert first_error in raw_output
    assert "[crucible exact observer]" in raw_output
    assert raw_output.index(first_error) < raw_output.index(
        "[crucible exact observer]"
    )
    assert raw_output.endswith(failure["detail"])


def test_observation_failure_keeps_every_compiler_error_ahead_of_warnings(
    monkeypatch,
) -> None:
    """Errors survive the raw-output cap when long warnings follow them."""

    from crucible.common.runners.breach_observation import (
        BREACH_OBSERVATION_FAILURE_KEY,
    )

    errors = [
        "error[E0382]: borrow of moved value: `rows`",
        "error[E0308]: mismatched types",
        "error[E0599]: no method named `rank_by` found for `Rows`",
    ]
    blocks = "".join(
        f"{header}\n  --> src/order.rs:{index + 10}:5\n   |\n\n"
        for index, header in enumerate(errors)
    )
    warnings = "".join(
        f"warning: unused variable: `slot_{index}`\n"
        f"  --> src/order.rs:{index + 100}:9\n"
        "   = note: `#[warn(unused_variables)]` on by default\n\n"
        for index in range(120)
    )
    compiler_output = (
        "   Compiling widget v0.1.0 (/app)\n"
        + blocks
        + warnings
        + "error: could not compile `widget` due to 3 previous errors\n"
    )
    assert len(compiler_output) > dv._RAW_OUTPUT_LIMIT
    _calls, parameters = _rust_breach_gate_with_discovery_failure(
        monkeypatch, (101, "", compiler_output),
    )

    rc, payload = _run(parameters)

    assert rc != 0
    failure = payload[BREACH_OBSERVATION_FAILURE_KEY]
    assert failure["kind"] == "channel"
    raw_output = payload["raw_output"]
    assert len(raw_output) <= dv._RAW_OUTPUT_LIMIT
    for header in errors:
        assert header in raw_output
    assert raw_output.index(errors[0]) < raw_output.index(errors[2])
    assert "could not compile `widget` due to 3 previous errors" in raw_output
    assert raw_output.endswith(failure["detail"])


def test_errors_first_output_keeps_a_plain_tail_without_error_headers() -> None:
    text = "".join(f"line {index}\n" for index in range(500))

    assert dv._errors_first_output(text, 100) == text[-100:]
    assert dv._errors_first_output("short", 100) == "short"
    assert dv._errors_first_output(text, 0) == ""


def test_observation_failure_after_a_valid_gate_keeps_todays_raw_output(
    monkeypatch,
) -> None:
    from crucible.common.runners.breach_observation import (
        BREACH_OBSERVATION_FAILURE_KEY,
    )

    _calls, parameters = _rust_breach_gate_with_discovery_failure(
        monkeypatch,
        (0, "test result: ok. 1 passed; 0 failed; 0 ignored", ""),
    )

    rc, payload = _run(parameters)

    assert rc == 2
    assert payload["values"]["dev_verify_structurally_valid"] == 1.0
    failure = payload[BREACH_OBSERVATION_FAILURE_KEY]
    assert failure["kind"] == "channel"
    assert payload["raw_output"] == (
        "cargo test discovery failed: "
        "error: could not compile `widget` (bin test)\n"
    )


# One package, before the Defender: a package listing that failed only on the
# generated attack file becomes repairable records; anything else fails the
# observation as it did without the key.
_ATTACK_FILE = "crates/alpha/tests/breach_round.rs"
_LISTING = "cd /app && cargo test -p alpha-pkg -- --list"
_OWN_TRAILER = (
    'error: could not compile `alpha-pkg` (test "breach_round") due to 2 '
    "previous errors; 1 warning emitted\n"
)


def _located(header: str, path: str = _ATTACK_FILE, line: int = 4) -> str:
    return (
        f"{header}\n"
        f"  --> {path}:{line}:10\n"
        "   |\n"
        f"{line} |     rows.rank_by(1);\n"
        "   |          ^^^^^^^ method not found in `Rows`\n"
        "\n"
    )


_ATTACK_FILE_ERRORS = (
    "   Compiling alpha-pkg v0.1.0 (/app/crates/alpha)\n"
    "warning: unused import: `std::fmt`\n"
    " --> crates/alpha/src/lib.rs:1:5\n"
    "  |\n"
    "\n"
    "error[E0599]: no method named `rank_by` found for struct `Rows`\n"
    "  --> crates/alpha/tests/breach_round.rs:4:10\n"
    "   |\n"
    "4  |     rows.rank_by(1);\n"
    "   |          ^^^^^^^\n"
    "   |\n"
    "  ::: crates/alpha/src/lib.rs:3:1\n"
    "   |\n"
    "3  | pub struct Rows;\n"
    "   | --------------- method `rank_by` not found for this struct\n"
    "\n"
    + _located("error[E0425]: cannot find value `slot` in this scope", line=9)
    + "For more information about an error, try `rustc --explain E0425`.\n"
    + _OWN_TRAILER
)


def _one_package_listing(
    monkeypatch, rc: int, stderr: str,
) -> list[str]:
    calls: list[str] = []

    def fake_exec(_container_id, command, **_kwargs):
        calls.append(command)
        if command == _LISTING:
            return rc, "", stderr
        raise AssertionError(f"unexpected contained command: {command}")

    monkeypatch.setattr(dv, "_run_docker_exec", fake_exec)
    return calls


def _one_package_parameters(**changes: Any) -> dict:
    parameters: dict = {
        "crate": "alpha-pkg",
        "breach_attack_ids": ["race_a", "race_b"],
        "breach_test_file": _ATTACK_FILE,
        "breach_rust_isolate_discovery": True,
    }
    parameters.update(changes)
    return {
        key: value for key, value in parameters.items() if value is not None
    }


def test_one_package_isolate_turns_an_attack_file_compile_failure_into_records(
    monkeypatch,
) -> None:
    calls = _one_package_listing(monkeypatch, 101, _ATTACK_FILE_ERRORS)
    failures: list[str] = []

    observations = dv._rust_exact_observations(
        "candidate", _one_package_parameters(), compile_failures=failures,
    )

    # Only the listing ran: nothing is observed exactly.
    assert calls == [_LISTING]
    assert failures == [_ATTACK_FILE_ERRORS]
    assert [record["status"] for record in observations] == [
        "runner_error", "runner_error",
    ]
    first, second = (record["line"] for record in observations)
    assert first.startswith(
        "test_race_a (canonical libtest node not discovered; generated "
        f"breach test file that did not compile: {_ATTACK_FILE}: "
    )
    assert "error[E0599]: no method named `rank_by`" in first
    assert "error[E0425]: cannot find value `slot`" in first
    assert second == (
        "test_race_b (canonical libtest node not discovered; generated "
        f"breach test file that did not compile: {_ATTACK_FILE} "
        "(compiler output in the record of test_race_a))"
    )


@pytest.mark.parametrize(
    "stderr",
    [
        pytest.param(
            _located("error[E0599]: no method named `rank_by`")
            + "error: could not compile `alpha-pkg` due to 1 previous error\n",
            id="trailer_without_target",
        ),
        pytest.param(
            _located(
                "error[E0599]: no method named `rank_by`",
                path=f"/app/{_ATTACK_FILE}",
            )
            + _OWN_TRAILER,
            id="app_path",
        ),
        pytest.param(
            _located("error[E0277]: can't compare `Rows` with `u8`").replace(
                "\n\n",
                "\n   = note: this error originates in the macro `assert_eq` "
                "(in Nightly builds, run with -Z macro-backtrace for more "
                "info)\n\n",
            )
            + _OWN_TRAILER,
            id="standard_macro",
        ),
        pytest.param(
            _located("error: expected one of `.`, `;`, or `}`")
            + "error: aborting due to 1 previous error\n"
            + _OWN_TRAILER,
            id="aborting_line",
        ),
    ],
)
def test_one_package_isolate_accepts_the_attack_file_forms(
    monkeypatch, stderr: str,
) -> None:
    calls = _one_package_listing(monkeypatch, 101, stderr)

    observations = dv._rust_exact_observations(
        "candidate", _one_package_parameters(),
    )

    assert calls == [_LISTING]
    assert [record["status"] for record in observations] == [
        "runner_error", "runner_error",
    ]


def _status(name: str) -> int:
    from crucible.common.runners.container_exec import CONTAINMENT_UNUSABLE_RC

    return CONTAINMENT_UNUSABLE_RC if name == "containment" else int(name)


@pytest.mark.parametrize(
    ("rc", "stderr", "changes"),
    [
        pytest.param(
            "101",
            _located("error[E0308]: mismatched types", "crates/alpha/src/lib.rs")
            + "error: could not compile `alpha-pkg` (lib) due to 1 previous "
            "error\n",
            {},
            id="product_location",
        ),
        pytest.param(
            "101",
            _located("error[E0599]: no method named `rank_by`")
            + _located(
                "error[E0308]: mismatched types", "crates/alpha/src/lib.rs",
            )
            + _OWN_TRAILER,
            {},
            id="file_and_product",
        ),
        pytest.param(
            "101",
            _located("error[E0599]: no method named `rank_by`")
            + "error: could not compile `alpha-pkg` (lib test) due to 1 "
            "previous error\n",
            {},
            id="lib_test_trailer",
        ),
        pytest.param(
            "101",
            _located("error[E0599]: no method named `rank_by`")
            + 'error: could not compile `alpha-pkg` (test "existing") due to '
            "1 previous error\n",
            {},
            id="other_test_trailer",
        ),
        pytest.param(
            "101",
            "error: failed to load manifest for workspace member "
            "`/app/crates/alpha`\n\nCaused by:\n  failed to parse manifest\n",
            {},
            id="manifest_error",
        ),
        pytest.param(
            "101",
            _located("error[E0599]: no method named `rank_by`")
            + "error: linking with `cc` failed: exit status: 1\n"
            "  |\n  = note: collect2: error: ld returned 1 exit status\n\n"
            + _OWN_TRAILER,
            {},
            id="linker_error",
        ),
        pytest.param(
            "101",
            _located(
                "error[E0433]: failed to resolve",
                "/root/.cargo/registry/src/index-0/rowkit-1.0.0/src/lib.rs",
            )
            + "error: could not compile `rowkit` (lib) due to 1 previous "
            "error\n",
            {},
            id="registry_path",
        ),
        pytest.param(
            "101",
            "error[E0599]: no method named `rank_by`\n\n"
            f"  --> {_ATTACK_FILE}:4:10\n\n"
            + _OWN_TRAILER,
            {},
            id="blank_after_header",
        ),
        pytest.param(
            "101",
            "error[E0599]: no method named `rank_by`\n"
            "   = note: x\n"
            f"  --> {_ATTACK_FILE}:4:10\n\n"
            + _OWN_TRAILER,
            {},
            id="location_not_next_line",
        ),
        pytest.param(
            "101",
            "\x1b[0m\x1b[1m\x1b[38;5;9merror[E0599]\x1b[0m: no method named "
            "`rank_by`\n"
            f"  --> {_ATTACK_FILE}:4:10\n\n"
            + _OWN_TRAILER,
            {},
            id="ansi_header",
        ),
        pytest.param(
            "101",
            _located("error[E0308]: mismatched types").replace(
                "\n\n",
                "\n   = note: this error originates in the macro `rows_of` "
                "(in Nightly builds, run with -Z macro-backtrace for more "
                "info)\n\n",
            )
            + _OWN_TRAILER,
            {},
            id="product_macro",
        ),
        pytest.param(
            "101",
            _located("error[E0277]: the trait bound is not satisfied").replace(
                "\n\n",
                "\n   = note: this error originates in the derive macro "
                "`RowKey` (in Nightly builds, run with -Z macro-backtrace "
                "for more info)\n\n",
            )
            + _OWN_TRAILER,
            {},
            id="product_derive_macro",
        ),
        pytest.param(
            "101",
            _located("error[E0599]: no method named `rank_by`")
            + "thread 'rustc' panicked at compiler/rustc_middle/src/ty.rs\n"
            + _OWN_TRAILER,
            {},
            id="compiler_panic",
        ),
        pytest.param(
            "101",
            _located("error: internal compiler error: unexpected type")
            + _OWN_TRAILER,
            {},
            id="internal_compiler_error",
        ),
        pytest.param("1", _ATTACK_FILE_ERRORS, {}, id="status_1"),
        pytest.param("124", _ATTACK_FILE_ERRORS, {}, id="status_124"),
        pytest.param("125", _ATTACK_FILE_ERRORS, {}, id="status_125"),
        pytest.param(
            "containment", _ATTACK_FILE_ERRORS, {}, id="status_containment",
        ),
        pytest.param("101", "", {}, id="empty_output"),
        pytest.param(
            "101",
            _ATTACK_FILE_ERRORS,
            {"breach_rust_isolate_discovery": None},
            id="key_absent",
        ),
    ],
)
def test_one_package_isolate_stays_fail_closed(
    monkeypatch, rc: str, stderr: str, changes: dict,
) -> None:
    calls = _one_package_listing(monkeypatch, _status(rc), stderr)
    failures: list[str] = []

    with pytest.raises(ValueError) as refused:
        dv._rust_exact_observations(
            "candidate",
            _one_package_parameters(**changes),
            compile_failures=failures,
        )

    assert str(refused.value).startswith("cargo test discovery failed: ")
    assert calls == [_LISTING]
    assert failures == []


@pytest.mark.parametrize(
    "changes",
    [
        {"breach_rust_isolate_discovery": "yes"},
        {"breach_rust_isolate_discovery": False},
        {"breach_test_file": None},
        {"breach_test_file": f"/app/{_ATTACK_FILE}"},
        {"breach_test_file": "../alpha/tests/breach_round.rs"},
        {"breach_test_file": "crates/alpha/tests/breach_round.py"},
        {"breach_attack_ids": []},
    ],
    ids=[
        "key_not_true", "key_false", "no_test_file", "absolute_test_file",
        "escaping_test_file", "not_rust_test_file", "no_attack_identity",
    ],
)
def test_one_package_isolate_refuses_bad_parameters_before_any_exec(
    monkeypatch, changes: dict,
) -> None:
    calls = _one_package_listing(monkeypatch, 101, _ATTACK_FILE_ERRORS)

    with pytest.raises(ValueError):
        dv._rust_exact_observations(
            "candidate", _one_package_parameters(**changes),
        )
    assert calls == []


def test_one_package_isolate_through_main_gives_records_and_errors_first(
    monkeypatch,
) -> None:
    from crucible.common.runners.breach_observation import (
        BREACH_OBSERVATION_FAILURE_KEY,
    )

    errors = [
        "error[E0599]: no method named `rank_by` found for struct `Rows`",
        "error[E0425]: cannot find value `slot` in this scope",
    ]
    warnings = "".join(
        f"warning: unused variable: `slot_{index}`\n"
        f"  --> crates/alpha/src/lib.rs:{index + 100}:9\n"
        "   = note: `#[warn(unused_variables)]` on by default\n\n"
        for index in range(120)
    )
    gate_output = (
        "".join(
            _located(header, line=index + 4)
            for index, header in enumerate(errors)
        )
        + warnings
        + _OWN_TRAILER
    )
    assert len(gate_output) > dv._RAW_OUTPUT_LIMIT
    calls: list[str] = []

    def fake_exec(_container_id, command, **_kwargs):
        calls.append(command)
        if "-- --list" in command:
            return 101, "", _ATTACK_FILE_ERRORS
        return 101, "", gate_output

    monkeypatch.setattr(dv, "_run_docker_exec", fake_exec)
    parameters = _params(language="rust")
    parameters.update({
        "breach_observations": True,
        "breach_attack_ids": ["race_a", "race_b"],
        "breach_test_file": _ATTACK_FILE,
        "breach_rust_isolate_discovery": True,
    })

    rc, payload = _run(parameters)

    assert rc != 0
    assert payload["values"]["dev_verify_structurally_valid"] == 0.0
    assert BREACH_OBSERVATION_FAILURE_KEY not in payload
    assert [
        (record["id"], record["status"])
        for record in payload["test_observations"]
    ] == [("test_race_a", "runner_error"), ("test_race_b", "runner_error")]
    raw_output = payload["raw_output"]
    assert len(raw_output) <= dv._RAW_OUTPUT_LIMIT
    # The gate's own errors come first, ahead of the warnings' tail.
    assert raw_output.startswith("[crucible compiler errors]")
    for header in errors:
        assert header in raw_output
    assert "[crucible exact observer]" not in raw_output
    assert sum(command.endswith("-- --list") for command in calls) == 1


@pytest.mark.parametrize(
    "evidence",
    [
        pytest.param(
            {"schema_version": "other.v1", "paths": ["coverage"]},
            id="wrong-schema",
        ),
        pytest.param(
            {
                "schema_version": dv.GATE_CREATED_PATHS_SCHEMA,
                "paths": ["coverage"],
                "extra": True,
            },
            id="extra-key",
        ),
        pytest.param(
            {
                "schema_version": dv.GATE_CREATED_PATHS_SCHEMA,
                "paths": ["coverage", "Cargo.lock"],
            },
            id="unsorted",
        ),
        pytest.param(
            {
                "schema_version": dv.GATE_CREATED_PATHS_SCHEMA,
                "paths": ["/app/coverage"],
            },
            id="absolute",
        ),
        pytest.param(
            {"schema_version": dv.GATE_CREATED_PATHS_SCHEMA, "paths": ["."]},
            id="workspace-root",
        ),
        pytest.param(
            {"schema_version": dv.GATE_CREATED_PATHS_SCHEMA, "paths": []},
            id="empty",
        ),
        pytest.param(["coverage"], id="bare-list"),
        pytest.param(None, id="null"),
    ],
)
def test_malformed_gate_created_paths_evidence_is_refused_before_any_command(
    monkeypatch,
    evidence,
):
    monkeypatch.setattr(
        dv,
        "_run_docker_exec",
        lambda *_args, **_kwargs: pytest.fail(
            "a malformed record must not reach the container"
        ),
    )
    params = _params()
    params["deepswe_metadata"][dv.GATE_CREATED_PATHS_KEY] = evidence

    rc, payload = _run(params)

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert values["dev_verify_runner_configuration_unavailable"] == 1.0
    assert dv.GATE_CREATED_PATHS_KEY in payload["raw_output"]


def test_gate_created_paths_evidence_survives_the_build_and_verify_seam(
    monkeypatch,
):
    """The record travels as runtime metadata through the real gate seam."""
    from crucible.products.deepswe.spec_synthesis import synthesize_starter_spec
    from crucible.workflows import _build_verify as bv

    container = _ScriptedContainer()

    def _fake_runner_subprocess(
        argv,
        *,
        config_json,
        cwd=None,
        timeout=None,
        env=None,
        settlement_callback=None,
        writer_epoch_members=None,
    ):
        # Run the runner's main() in-process on the exact piped BenchConfig.
        monkeypatch.setattr(dv, "_run_docker_exec", container)
        out = io.StringIO()
        rc = importlib.import_module(argv[-1]).main(
            stdin=io.StringIO(config_json.decode("utf-8")),
            stdout=out,
        )
        settlement_callback("sha256:" + "a" * 64)
        return subprocess.CompletedProcess(
            args=argv,
            returncode=rc,
            stdout=out.getvalue().encode("utf-8"),
            stderr=b"",
        )

    monkeypatch.setattr(bv, "_run_runner_subprocess", _fake_runner_subprocess)

    outcome = bv.build_and_verify(
        synthesize_starter_spec(_make_instance("python")),
        slice_id="s1",
        cwd="/tmp",
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "auth123",
                "language": "python",
                dv.GATE_CREATED_PATHS_KEY: dv.gate_created_paths_evidence(
                    _GATE_CREATED
                ),
            },
        },
        gate="dev_verify",
    )

    assert outcome.classification == "success"
    assert container.kinds() == ["probe", "gate", "removal"]
    assert outcome.dev_verify is not None
    assert outcome.dev_verify.values[
        "dev_verify_gate_created_paths_removed"
    ] == 2.0


def test_gate_run_without_gate_created_paths_evidence_runs_one_command(
    monkeypatch,
):
    container = _ScriptedContainer()
    monkeypatch.setattr(dv, "_run_docker_exec", container)

    rc, payload = _run(_params())

    assert rc == 0
    assert container.kinds() == ["gate"]
    assert "dev_verify_gate_created_paths_removed" not in payload["values"]


# --- base evidence mode: clean-base plays of the gate's suite on request ----

_EV_IMAGE = "registry.test/image@sha256:" + "a" * 64
_EV_COMMIT = "b" * 40
_EV_A = "tests/test_widget.py::test_alpha"
_EV_B = "tests/test_widget.py::test_beta"
_EV_VALUE_KEYS = {
    "returncode",
    FLAKY_BASE_EVIDENCE_VALUE,
    f"{FLAKY_BASE_EVIDENCE_VALUE}_plays",
    f"{FLAKY_BASE_EVIDENCE_VALUE}_found",
}


def _ev_suite(*failing: str, passed: int = 4) -> tuple[int, str, str]:
    if not failing:
        return 0, f"{passed} passed in 0.50s\n", ""
    lines = [
        "================ short test summary info ================",
        *(f"FAILED {test_id} - AssertionError: boom" for test_id in failing),
        f"================ {len(failing)} failed, {passed} passed "
        "in 0.50s ================",
    ]
    return 1, "\n".join(lines) + "\n", ""


def _ev_params(
    ids: tuple[str, ...] = (_EV_A,),
    budgets: tuple[int, ...] = (10,),
    *,
    baseline: bool = True,
    **metadata: Any,
) -> dict:
    meta: dict[str, Any] = {"container_id": "cand", "language": "python"}
    if baseline:
        meta.update(
            baseline_container_id="base",
            image_digest=_EV_IMAGE,
            base_commit=_EV_COMMIT,
        )
    meta.update(metadata)
    return {
        "role": "dev_verify",
        "deepswe_metadata": meta,
        FLAKY_BASE_EVIDENCE_REQUEST_KEY: build_request(ids, budgets),
    }


class _EvidenceBase:
    """Scripted clean-base container: suite answers and probe answers."""

    def __init__(self, plays, *, probes=(), clock=None, play_seconds=0.0):
        self.plays = list(plays)
        self.probes = list(probes)
        self.clock = clock
        self.play_seconds = play_seconds
        self.exec_calls: list[tuple[str, str]] = []
        self.probe_calls = 0

    def exec(self, container_id, command, **_kwargs):
        self.exec_calls.append((container_id, command))
        answer = self.plays.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        if self.clock is not None:
            self.clock[0] += self.play_seconds
        return answer

    def probe(self, _baseline, **_kwargs):
        self.probe_calls += 1
        return self.probes.pop(0) if self.probes else ""


def _ev_run(monkeypatch, box: _EvidenceBase, parameters: dict):
    def _never(*_args, **_kwargs):
        raise AssertionError("base evidence mode touched the baseline cache")

    monkeypatch.setattr(dv, "_run_docker_exec", box.exec)
    monkeypatch.setattr(dv, "_probe_clean_baseline_container", box.probe)
    monkeypatch.setattr(dv, "cached_baseline_outcome", _never)
    monkeypatch.setattr(dv, "compare_outcomes", _never)
    rc, payload = _run(parameters)
    return rc, payload, payload.get(FLAKY_BASE_EVIDENCE_OUTPUT_KEY)


def _ev_parsed(record: dict):
    return parse_record(record)


def test_evidence_request_only_in_a_language_overlay_is_refused(monkeypatch):
    parameters = _ev_params()
    request = parameters.pop(FLAKY_BASE_EVIDENCE_REQUEST_KEY)
    parameters["per_language"] = {
        "python": {FLAKY_BASE_EVIDENCE_REQUEST_KEY: request},
    }
    box = _EvidenceBase([])
    rc, payload, record = _ev_run(monkeypatch, box, parameters)
    assert rc == 2
    assert record is None
    assert payload["values"]["dev_verify_language_unavailable"] == 1.0
    assert box.exec_calls == [] and box.probe_calls == 0


def test_evidence_found_at_the_third_play(monkeypatch):
    red = _ev_suite(_EV_A)
    box = _EvidenceBase([_ev_suite(), _ev_suite(), red])
    rc, payload, raw = _ev_run(monkeypatch, box, _ev_params())
    record = _ev_parsed(raw)
    assert rc == 0
    assert set(payload["values"]) == _EV_VALUE_KEYS
    assert payload["values"][FLAKY_BASE_EVIDENCE_VALUE] == 1.0
    assert payload["values"][f"{FLAKY_BASE_EVIDENCE_VALUE}_plays"] == 3.0
    assert payload["values"][f"{FLAKY_BASE_EVIDENCE_VALUE}_found"] == 1.0
    assert set(payload) == {
        "values", "wall_seconds", "raw_output", FLAKY_BASE_EVIDENCE_OUTPUT_KEY,
    }
    assert record.status == "complete" and record.clean_after is True
    command = dv._LANG_TO_COMMAND["python"]
    assert box.exec_calls == [("base", command)] * 3
    assert box.probe_calls == 4
    expected = dv.parse_test_outcome(
        language="python", command=command, actual_returncode=red[0],
        stdout=red[1], stderr=red[2], parser_hint=None,
    )
    (entry,) = record.ids
    assert entry.status == "found" and entry.plays == 3
    assert entry.evidence is not None
    assert entry.evidence.play == 3
    assert entry.evidence.fingerprint == expected.failures[0][2]
    assert entry.evidence.output_sha256 == expected.output_sha256
    assert record.base_identity is not None
    assert record.base_identity.command_sha256 == hashlib.sha256(
        command.encode("utf-8")
    ).hexdigest()
    assert record.base_identity.image_digest == _EV_IMAGE
    assert [play.counted for play in record.plays] == [True, True, True]


def test_evidence_not_found_in_ten_plays(monkeypatch):
    box = _EvidenceBase([_ev_suite()] * 10)
    rc, _payload, raw = _ev_run(monkeypatch, box, _ev_params())
    record = _ev_parsed(raw)
    assert rc == 1
    assert record.status == "complete"
    assert record.ids[0].status == "not_found"
    assert record.ids[0].plays == 10
    assert len(record.plays) == 10
    assert len(box.exec_calls) == 10 and box.probe_calls == 11


def test_evidence_for_two_ids_stops_at_the_later_find(monkeypatch):
    box = _EvidenceBase([
        _ev_suite(), _ev_suite(_EV_A), _ev_suite(), _ev_suite(),
        _ev_suite(_EV_B), _ev_suite(),
    ])
    rc, _payload, raw = _ev_run(
        monkeypatch, box, _ev_params((_EV_A, _EV_B), (10, 10)),
    )
    record = _ev_parsed(raw)
    assert rc == 0
    assert len(record.plays) == 5
    assert [(entry.status, entry.plays) for entry in record.ids] == [
        ("found", 2), ("found", 5),
    ]


def test_evidence_with_a_zero_budget_plays_only_for_the_other_id(monkeypatch):
    box = _EvidenceBase([_ev_suite(_EV_A)] + [_ev_suite()] * 3)
    rc, _payload, raw = _ev_run(
        monkeypatch, box, _ev_params((_EV_A, _EV_B), (0, 4)),
    )
    record = _ev_parsed(raw)
    assert rc == 1
    assert [(entry.status, entry.budget, entry.plays) for entry in record.ids] == [
        ("not_requested", 0, 0), ("not_found", 4, 4),
    ]
    assert len(box.exec_calls) == 4
    # A failure of an id sent with budget zero is an observation only.
    assert record.plays[0].failing_ids == (_EV_A,)
    assert record.ids[0].evidence is None


def test_evidence_with_every_budget_zero_probes_once_and_plays_nothing(
    monkeypatch,
):
    box = _EvidenceBase([])
    rc, _payload, raw = _ev_run(
        monkeypatch, box, _ev_params((_EV_A, _EV_B), (0, 0)),
    )
    record = _ev_parsed(raw)
    assert rc == 0
    assert record.status == "complete" and record.clean_after is True
    assert box.exec_calls == [] and box.probe_calls == 1
    assert [entry.status for entry in record.ids] == [
        "not_requested", "not_requested",
    ]
    dirty = _EvidenceBase([], probes=["baseline worktree is dirty"])
    rc, payload, raw = _ev_run(
        monkeypatch, dirty, _ev_params((_EV_A,), (0,)),
    )
    record = _ev_parsed(raw)
    assert rc == 2
    assert record.status == "base_unavailable"
    assert record.clean_after is False
    assert dirty.exec_calls == [] and dirty.probe_calls == 1
    assert payload["values"]["dev_verify_baseline_unavailable"] == 1.0


def test_evidence_failure_of_an_unrequested_id_is_an_observation_only(
    monkeypatch,
):
    box = _EvidenceBase([_ev_suite(_EV_B)])
    rc, _payload, raw = _ev_run(monkeypatch, box, _ev_params((_EV_A,), (1,)))
    record = _ev_parsed(raw)
    assert rc == 1
    assert record.ids[0].status == "not_found"
    assert record.plays[0].counted is True
    assert record.plays[0].failing_ids == (_EV_B,)


@pytest.mark.parametrize("status", [2, 3, 5, 124, 125])
def test_evidence_play_with_another_process_status_is_no_evidence(
    monkeypatch, status,
):
    _rc, output, stderr = _ev_suite(_EV_A)
    box = _EvidenceBase([(status, output, stderr), _ev_suite(_EV_A)])
    rc, _payload, raw = _ev_run(monkeypatch, box, _ev_params())
    record = _ev_parsed(raw)
    assert rc == 0
    first = record.plays[0]
    assert first.counted is False
    assert first.reason == "process_status"
    assert first.process_returncode == status
    # Its failures are recorded as observations all the same.
    assert first.failing_ids == (_EV_A,)
    assert record.ids[0].evidence is not None
    assert record.ids[0].evidence.play == 2


def test_evidence_play_that_parses_invalid_is_no_evidence(monkeypatch):
    box = _EvidenceBase([(1, "collection was interrupted\n", "")])
    rc, _payload, raw = _ev_run(monkeypatch, box, _ev_params((_EV_A,), (1,)))
    record = _ev_parsed(raw)
    assert rc == 1
    assert record.plays[0].reason == "invalid_parse"
    assert record.ids[0].status == "not_found"


def test_evidence_play_with_another_parser_is_no_evidence(monkeypatch):
    box = _EvidenceBase([_ev_suite(_EV_A)] * 2)
    rc, _payload, raw = _ev_run(
        monkeypatch, box,
        _ev_params((_EV_A,), (2,), dev_verify_clean_parser_kind="jest"),
    )
    record = _ev_parsed(raw)
    assert rc == 1
    assert [play.reason for play in record.plays] == [
        "parser_differs", "parser_differs",
    ]
    assert record.ids[0].status == "not_found"


def test_evidence_probe_error_before_a_play_ends_the_call(monkeypatch):
    box = _EvidenceBase(
        [_ev_suite(_EV_A)],
        probes=["", "baseline Git HEAD differs", "baseline Git HEAD differs"],
    )
    rc, payload, raw = _ev_run(
        monkeypatch, box, _ev_params((_EV_A, _EV_B), (10, 10)),
    )
    record = _ev_parsed(raw)
    assert rc == 2
    assert record.status == "base_unavailable"
    assert record.clean_after is False
    assert len(box.exec_calls) == 1
    # The finding of play 1 is kept as an observation; nothing counts.
    assert record.plays[0].failing_ids == (_EV_A,)
    assert [entry.status for entry in record.ids] == [
        "base_unavailable", "base_unavailable",
    ]
    assert all(entry.evidence is None for entry in record.ids)
    assert payload["values"]["dev_verify_infrastructure_unavailable"] == 1.0


def test_evidence_residue_error_ends_the_call(monkeypatch):
    monkeypatch.setattr(
        dv, "_baseline_gate_residue_error",
        lambda *_a, **_k: "clean-base checkout was not restored",
    )
    box = _EvidenceBase([_ev_suite(_EV_A), _ev_suite(_EV_A)])
    rc, _payload, raw = _ev_run(monkeypatch, box, _ev_params())
    record = _ev_parsed(raw)
    assert rc == 2
    assert record.status == "base_unavailable"
    assert len(record.plays) == 1
    assert record.plays[0].reason == "gate_residue"
    assert record.plays[0].counted is False
    assert record.ids[0].evidence is None


@pytest.mark.parametrize("status", [122, 126, 127])
def test_evidence_play_that_did_not_run_ends_the_call(monkeypatch, status):
    box = _EvidenceBase([(status, "", "no run"), _ev_suite(_EV_A)])
    rc, _payload, raw = _ev_run(monkeypatch, box, _ev_params())
    record = _ev_parsed(raw)
    assert rc == 2
    assert record.status == "base_unavailable"
    assert len(box.exec_calls) == 1
    assert record.plays[0].reason == "process_status"


def test_evidence_on_a_base_left_dirty_counts_nothing(monkeypatch):
    box = _EvidenceBase([_ev_suite(_EV_A)], probes=["", "worktree is dirty"])
    rc, _payload, raw = _ev_run(monkeypatch, box, _ev_params())
    record = _ev_parsed(raw)
    assert rc == 2
    assert record.status == "base_unavailable"
    assert record.clean_after is False
    assert record.ids[0].status == "base_unavailable"
    assert record.ids[0].evidence is None
    assert box.probe_calls == 2


def test_evidence_deadline_during_a_play(monkeypatch):
    box = _EvidenceBase([
        _ev_suite(), _ev_suite(), _ev_suite(),
        dv._RunnerDeadlineExceeded("window closed"),
    ])
    rc, payload, raw = _ev_run(monkeypatch, box, _ev_params())
    record = _ev_parsed(raw)
    assert rc == 124
    assert payload["values"]["returncode"] == 124.0
    assert record.status == "deadline"
    assert record.clean_after is False
    assert len(record.plays) == 3
    # The play that ended in the exception was charged.
    assert record.ids[0].plays == 4
    assert box.probe_calls == 4


def test_evidence_host_error_ends_the_call(monkeypatch):
    box = _EvidenceBase([OSError("docker client vanished")])
    rc, _payload, raw = _ev_run(monkeypatch, box, _ev_params())
    record = _ev_parsed(raw)
    assert rc == 2
    assert record.status == "base_unavailable"
    assert record.clean_after is False
    assert box.probe_calls == 1


def test_evidence_stops_before_a_play_the_window_cannot_hold(monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(dv.time, "monotonic", lambda: clock[0])
    box = _EvidenceBase([_ev_suite()] * 10, clock=clock, play_seconds=20.0)
    parameters = _ev_params()
    parameters["runner_timeout_s"] = 100.0
    rc, _payload, raw = _ev_run(monkeypatch, box, parameters)
    record = _ev_parsed(raw)
    assert rc == 1
    assert record.status == "time_exhausted"
    assert record.clean_after is True
    assert len(record.plays) == 2
    assert (record.ids[0].status, record.ids[0].plays) == ("time_exhausted", 2)


def test_evidence_play_with_many_failures_keeps_twenty_ids(monkeypatch):
    failing = tuple(f"tests/test_many.py::test_{n:02d}" for n in range(24))
    box = _EvidenceBase([_ev_suite(*failing, _EV_A)])
    rc, _payload, raw = _ev_run(monkeypatch, box, _ev_params())
    record = _ev_parsed(raw)
    assert rc == 0
    play = record.plays[0]
    assert len(play.failing_ids) == 20
    assert play.failing_ids_truncated is True
    assert play.tests_failed == 25
    assert record.ids[0].status == "found"


def test_evidence_request_inside_runtime_metadata_is_ignored(monkeypatch):
    parameters = _ev_params(baseline=False)
    request = parameters.pop(FLAKY_BASE_EVIDENCE_REQUEST_KEY)
    parameters["deepswe_metadata"][FLAKY_BASE_EVIDENCE_REQUEST_KEY] = request
    # No environment variable is read for the request either.
    for name in (
        FLAKY_BASE_EVIDENCE_REQUEST_KEY, FLAKY_BASE_EVIDENCE_REQUEST_KEY.upper(),
    ):
        monkeypatch.setenv(name, json.dumps(request))
    box = _EvidenceBase([_ev_suite()])
    monkeypatch.setattr(dv, "_run_docker_exec", box.exec)
    rc, payload = _run(parameters)
    assert rc == 0
    assert FLAKY_BASE_EVIDENCE_OUTPUT_KEY not in payload
    assert FLAKY_BASE_EVIDENCE_VALUE not in payload["values"]
    assert payload["values"]["tests_passed"] == 4.0
    assert [call[0] for call in box.exec_calls] == ["cand"]


@pytest.mark.parametrize(
    ("key", "value"),
    [
        pytest.param("breach_observations", True, id="breach-observations"),
        pytest.param("declared_verification_surface", {"slices": []},
                     id="declared-surface"),
        pytest.param("accepted_declared_verification_reference", {},
                     id="accepted-reference"),
        pytest.param("plan_build_settings", {"settings": ["widgets"]},
                     id="plan-settings"),
        pytest.param(FLAKY_BASE_EVIDENCE_REQUEST_KEY,
                     {"schema_version": "x", "ids": [], "budgets": []},
                     id="invalid-request"),
    ],
)
def test_evidence_request_with_gate_controls_is_refused(monkeypatch, key, value):
    parameters = _ev_params()
    parameters[key] = value
    box = _EvidenceBase([_ev_suite(_EV_A)])
    rc, payload, raw = _ev_run(monkeypatch, box, parameters)
    record = _ev_parsed(raw)
    assert rc == 2
    assert record.status == "refused"
    assert record.ids == () and record.plays == ()
    assert payload["values"]["dev_verify_runner_configuration_unavailable"] == 1.0
    assert box.exec_calls == [] and box.probe_calls == 0


def test_evidence_without_clean_base_metadata_is_base_unavailable(monkeypatch):
    box = _EvidenceBase([_ev_suite(_EV_A)])
    rc, _payload, raw = _ev_run(
        monkeypatch, box, _ev_params(baseline=False),
    )
    record = _ev_parsed(raw)
    assert rc == 2
    assert record.status == "base_unavailable"
    assert record.base_identity is None
    assert record.ids[0].status == "base_unavailable"
    assert box.exec_calls == [] and box.probe_calls == 0


def test_the_runner_reads_the_request_only_from_its_parameters():
    """The key is read in one place: membership in, or a get from, the
    runner's top-level ``parameters`` (never metadata, files or the
    environment)."""

    tree = ast.parse(Path(dv.__file__).read_text(encoding="utf-8"))
    uses: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and any(
            isinstance(side, ast.Name)
            and side.id == "FLAKY_BASE_EVIDENCE_REQUEST_KEY"
            for side in (node.left, *node.comparators)
        ):
            assert isinstance(node.ops[0], ast.In)
            (container,) = node.comparators
            assert isinstance(container, ast.Name)
            uses.append(f"in {container.id}")
        if (
            isinstance(node, ast.Call)
            and any(
                isinstance(arg, ast.Name)
                and arg.id == "FLAKY_BASE_EVIDENCE_REQUEST_KEY"
                for arg in node.args
            )
        ):
            assert isinstance(node.func, ast.Attribute)
            assert isinstance(node.func.value, ast.Name)
            uses.append(f"{node.func.value.id}.{node.func.attr}")
    assert sorted(uses) == ["in parameters", "parameters.get"]


# --- the values a breach round's new-failure reader relies on ----------------

_NF_OLD = "tests/test_widget.py::test_keeps_order"
_NF_NEW = "tests/test_widget.py::test_renders_index"
_NF_COMMAND = dv._LANG_TO_COMMAND["python"]


def _nf_run(monkeypatch, tmp_path, *, candidate, base):
    """One gate play against a clean base; every container command answered
    here, the clean-base cache in ``tmp_path``."""

    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    monkeypatch.setattr(
        dv, "_probe_clean_baseline_container", lambda _b, **_k: "",
    )
    calls: list[tuple[str, str]] = []

    def _exec(container_id, command, **_kwargs):
        calls.append((container_id, command))
        return {"cand": candidate, "base": base}[container_id]

    monkeypatch.setattr(dv, "_run_docker_exec", _exec)
    rc, payload = _run({
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "cand",
            "language": "python",
            "baseline_container_id": "base",
            "image_digest": "registry.test/image@sha256:" + "e" * 64,
            "base_commit": "f" * 40,
        },
    })
    assert calls == [("cand", _NF_COMMAND), ("base", _NF_COMMAND)]
    return rc, payload


def test_regressed_play_on_a_valid_base_exports_only_its_new_failures(
    monkeypatch, tmp_path,
):
    from crucible.common.runners.repair_progress import runner_failing_test_ids

    rc, payload = _nf_run(
        monkeypatch, tmp_path,
        candidate=_ev_suite(_NF_OLD, _NF_NEW, passed=3),
        base=_ev_suite(_NF_OLD, passed=4),
    )

    assert rc == 1
    values = payload["values"]
    assert values["dev_verify_failure_set_complete"] == 1.0
    assert values["dev_verify_baseline_attempted"] == 1.0
    assert values["dev_verify_baseline_unavailable"] == 0.0
    assert values["dev_verify_candidate_incomparable"] == 0.0
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0
    assert values["dev_verify_worsened_failures"] == 0.0
    assert values["dev_verify_new_failures"] == 1.0
    assert "dev_verify_build_setting_runs" not in values
    # The base's own failure is not exported: only the new one.
    assert payload["failing_test_ids"] == [_NF_NEW]
    assert runner_failing_test_ids(payload) == [_NF_NEW]


def test_invalid_clean_base_sets_base_unavailable_and_exports_no_ids(
    monkeypatch, tmp_path,
):
    rc, payload = _nf_run(
        monkeypatch, tmp_path,
        candidate=_ev_suite(_NF_NEW, passed=4),
        base=(1, "no test summary here\n", ""),
    )

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_baseline_attempted"] == 1.0
    assert values["dev_verify_baseline_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert "failing_test_ids" not in payload


def test_non_passing_increase_is_worsened_without_ids(monkeypatch, tmp_path):
    rc, payload = _nf_run(
        monkeypatch, tmp_path,
        candidate=(0, "5 passed, 1 skipped in 0.50s\n", ""),
        base=(0, "5 passed in 0.50s\n", ""),
    )

    assert rc == 1
    values = payload["values"]
    assert values["dev_verify_baseline_unavailable"] == 0.0
    assert values["dev_verify_worsened_failures"] == 1.0
    assert values["dev_verify_new_failures"] == 0.0
    assert "failing_test_ids" not in payload


def test_build_setting_runs_are_named_beside_their_failing_ids(
    monkeypatch, tmp_path,
):
    from .test_deepswe_dev_verify_go_floor import (
        MODULE,
        OLD_SUITE,
        GoContainer,
        _plain_params,
        _settings,
        _suite,
    )

    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    monkeypatch.setattr(
        dv, "_probe_clean_baseline_container", lambda _b, **_k: "",
    )
    container = GoContainer(
        files={},
        suites={
            ("candidate", ""): (0, OLD_SUITE),
            ("candidate", "widgets"): (1, _suite(("fail", "TestOld"))),
            ("baseline", ""): (0, OLD_SUITE),
            ("baseline", "widgets"): (0, OLD_SUITE),
        },
    )
    monkeypatch.setattr(dv, "_run_docker_exec", container)

    rc, payload = _run({**_plain_params(), **_settings("widgets")})

    # The exported id comes from the setting's build, not from the default
    # comparison (no new failure there): the runs key says so.
    assert rc == 1
    values = payload["values"]
    assert values["dev_verify_build_setting_runs"] == 1.0
    assert values["dev_verify_new_failures"] == 0.0
    assert payload["failing_test_ids"] == [f"{MODULE}::TestOld"]
