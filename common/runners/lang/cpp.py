# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""C++ language runner — ``cmake --build`` + ``ctest`` over a build dir.

Subprocess contract (per ``assay.bench``):

- Reads a JSON BenchConfig from stdin.
- The build role runs only ``cmake --build <build_dir>``.
- Verification roles build, then run ``ctest --test-dir <build_dir>``.
- Emits a JSON KPI payload on stdout.
- Exits 0 on success, non-zero on build OR test failure (the runner
  short-circuits on build failure and does not attempt ctest).

Recognized ``parameters``:

- ``build_dir``: str — defaults to ``"build"`` (relative to
  ``working_dir`` or process cwd).
- ``cmake_target``: str — when present, ``cmake --build <build_dir>
  --target <target>``.
- ``ctest_args``: ``list[str]`` — extra args to ctest
  (e.g., ``["-R", "MyTest"]``, ``["-j", "8"]``).
- ``working_dir``: str — overrides process cwd.
- ``project_subdir``: str — confined relative CMake project directory beneath
  ``working_dir``; absolute paths, traversal, and symlink escapes are rejected.
- ``skip_build``: bool — when true, verification skips the cmake step (use
  when another role already built). A build role cannot skip its build.

This adapter does not define a benchmark command. A workflow-owned
``runner_mode == "bench"`` request exits 2 before invoking CMake or CTest;
ordinary tests are never substituted for a requested benchmark.

Emitted ``values``:

- ``cpp_build_returncode``   — cmake exit code.
- ``cpp_ctest_returncode``   — ctest exit code (or -1 when skipped
  due to build failure); absent for a successful build-only invocation.
- ``cpp_tests_passed``       — executed passing cases in the CTest JUnit report.
- ``cpp_tests_failed`` / ``cpp_tests_skipped`` — failed and skipped cases.
- ``cpp_build_duration_s``   — cmake wall time.
- ``cpp_ctest_duration_s``   — ctest wall time.
- ``tests_passed`` / ``tests_failed`` / ``returncode`` — language-
  agnostic aliases for the polyglot aggregator.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from crucible.common.runners.parameters import (
    for_language,
    resolve_project_working_dir,
)


# ---------------------------------------------------------------------------
# Per-language conventions — see python.py for the contract.
# These defaults follow common CMake/CTest layouts. Projects with different
# conventions should provide explicit commands and breach-test paths.
# ---------------------------------------------------------------------------


def breach_test_path(repo_root: Path) -> Path:
    """Path the breach Defender writes attack tests to for a C++ repo.

    Default landing: ``tests/swebench_breach.cpp``. Real C++ projects
    have wildly varying test conventions (gtest vs ctest vs custom);
    operators must override via ``--breach-tests`` when this default
    doesn't fit.
    """
    return repo_root / "tests" / "swebench_breach.cpp"


def build_command(repo_root: Path) -> str:
    """Build command for a C++ project (CMake convention)."""
    return "cmake --build build"


def verify_command(repo_root: Path) -> str:
    """Verify (test) command for a C++ project."""
    return "ctest --test-dir build --output-on-failure"


def _ctest_counts(report: Path) -> dict[str, float]:
    suite = ET.parse(report).getroot()
    if suite.tag != "testsuite":
        raise ValueError("invalid CTest JUnit report")
    passed = failed = skipped = 0
    for case in suite.findall("testcase"):
        status = case.get("status")
        if case.find("failure") is not None or case.find("error") is not None or status == "fail":
            failed += 1
        elif case.find("skipped") is not None or status in {"disabled", "notrun"}:
            skipped += 1
        elif status == "run":
            passed += 1
        else:
            raise ValueError(f"unknown CTest testcase status {status!r}")
    total = passed + failed + skipped
    if suite.get("tests") != str(total):
        raise ValueError("CTest JUnit testcase count disagrees with the suite")
    return {
        "tests_passed": float(passed),
        "tests_failed": float(failed),
        "tests_skipped": float(skipped),
        "tests_total": float(total),
    }


def _publish_ctest_report(report: Path, destination: Path) -> None:
    destination = destination.resolve()
    if destination.exists() and not destination.is_file():
        raise ValueError("CTest report destination must be a regular file")
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Stage beside the destination so replacement is atomic across filesystems.
    with tempfile.TemporaryDirectory(prefix=".crucible-ctest-", dir=destination.parent) as stage:
        copy = Path(stage) / "report.xml"
        shutil.copyfile(report, copy)
        os.replace(copy, destination)


def _run(cmd: list[str], cwd: str, env: dict[str, str]) -> tuple[int, str, float]:
    start = time.monotonic()
    completed = subprocess.run(
        cmd, cwd=cwd, env=env,
        capture_output=True, text=True, check=False,
    )
    return (
        completed.returncode,
        completed.stdout + completed.stderr,
        time.monotonic() - start,
    )


def main(stdin: object = None, stdout: object = None) -> int:
    stdin_obj = stdin if stdin is not None else sys.stdin
    stdout_obj = stdout if stdout is not None else sys.stdout

    cfg = json.loads(stdin_obj.read())
    raw_parameters = (
        (cfg.get("parameters") or {}) if isinstance(cfg, dict) else {}
    )
    parameters = for_language(raw_parameters, "cpp")

    role = parameters.get("role", "verify")
    requested_mode = parameters.get("runner_mode")
    expected_mode = "build" if role == "build" else "tests"
    if role not in {"build", "verify", "dev_verify"} or requested_mode not in {
        None,
        expected_mode,
    }:
        stdout_obj.write(json.dumps({
            "values": {"returncode": 2.0},
            "raw_output": (
                "C++ runner does not support "
                f"role={role!r}, runner_mode={requested_mode!r}; "
                "benchmark verification requires a benchmark-capable adapter"
            ),
        }))
        stdout_obj.flush()
        return 2

    skip_build = bool(parameters.get("skip_build"))
    if role == "build" and skip_build:
        stdout_obj.write(json.dumps({
            "values": {"returncode": 2.0},
            "raw_output": "C++ build role cannot set skip_build",
        }))
        stdout_obj.flush()
        return 2

    try:
        working_dir = str(resolve_project_working_dir(
            parameters,
            process_cwd=os.getcwd(),
        ))
    except ValueError as exc:
        stdout_obj.write(json.dumps({
            "values": {"returncode": 2.0},
            "raw_output": str(exc),
        }))
        stdout_obj.flush()
        return 2
    build_dir = parameters.get("build_dir") or "build"
    env = {**os.environ, **(cfg.get("env") or {})}

    values: dict[str, float] = {}
    combined_output: list[str] = []

    # ---- Build ----
    if not skip_build:
        build_cmd: list[str] = ["cmake", "--build", build_dir]
        if target := parameters.get("cmake_target"):
            build_cmd.extend(["--target", str(target)])
        rc, output, dur = _run(build_cmd, working_dir, env)
        combined_output.append(output)
        values["cpp_build_returncode"] = float(rc)
        values["cpp_build_duration_s"] = float(dur)
        if rc != 0 or role == "build":
            if rc != 0:
                values["cpp_ctest_returncode"] = -1.0
            values["returncode"] = float(rc)
            values["duration_s"] = float(dur)
            stdout_obj.write(json.dumps({
                "values": values,
                "raw_output": "\n".join(combined_output)[-4_000:],
                "runner_mode": expected_mode,
            }))
            stdout_obj.flush()
            return rc

    # ---- ctest ----
    ctest_cmd: list[str] = ["ctest", "--test-dir", build_dir, "--output-on-failure"]
    extra = parameters.get("ctest_args") or []
    if isinstance(extra, list):
        ctest_cmd.extend(str(a) for a in extra)
    # A user-selected destination may be shared by concurrent runs. Each gate
    # reads its own report before publishing a copy to the requested location.
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    options.add_argument("--output-junit", type=Path)
    options.add_argument("--test-dir", type=Path)
    with tempfile.TemporaryDirectory(prefix="crucible-ctest-") as temp:
        try:
            selected, other_args = options.parse_known_args(ctest_cmd[1:])
        except argparse.ArgumentError as exc:
            stdout_obj.write(json.dumps({"values": {"returncode": 2.0}, "raw_output": str(exc)}))
            return 2
        report = Path(temp) / "report.xml"
        ctest_cmd = ["ctest", "--test-dir", str(selected.test_dir), *other_args, "--output-junit", str(report)]
        rc, output, dur = _run(ctest_cmd, working_dir, env)
        combined_output.append(output)
        values["cpp_ctest_returncode"] = float(rc)
        values["cpp_ctest_duration_s"] = float(dur)
        summary = {}
        try:
            if not report.is_file():
                raise ValueError("CTest did not write a fresh JUnit report")
            summary = _ctest_counts(report)
            if selected.output_junit is not None:
                destination = Path(working_dir) / selected.test_dir / selected.output_junit
                _publish_ctest_report(report, destination)
            if not summary["tests_passed"] and not summary["tests_failed"]:
                raise ValueError("CTest did not execute any tests")
            if summary["tests_failed"]:
                rc = rc or 1
        except (ET.ParseError, ValueError, OSError) as exc:
            combined_output.append(f"CTest verification: {exc}")
            rc = rc or 2
    for key, val in summary.items():
        values[f"cpp_{key}"] = val
        values[key] = val
    values["returncode"] = float(rc)
    values["duration_s"] = float(
        values.get("cpp_build_duration_s", 0.0) + dur
    )

    payload = {
        "values": values,
        "raw_output": "\n".join(combined_output)[-4_000:],
        "runner_mode": expected_mode,
    }
    stdout_obj.write(json.dumps(payload))
    stdout_obj.flush()
    return rc


if __name__ == "__main__":
    sys.exit(main())
