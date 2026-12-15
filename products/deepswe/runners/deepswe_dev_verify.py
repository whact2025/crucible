# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""DeepSWE per-round development verifier — project-native COMPILE + tests.

The ``dev_verify`` role's runner (distinct from ``deepswe_verifier``,
which runs the dataset's hidden test gate). This runner COMPILES then runs
the PROJECT'S OWN tests inside the per-task AUTHORING container via
``docker exec``, so the Implementer and Defender get a real,
project-native pass/fail signal at author time — and every breach
round gates on the Defender's ``test_<attack_id>`` files, which the
project's test discovery picks up.  Every command runs below a trusted
subreaper which fails the gate and terminates the complete descendant tree if
a test leaves background work behind.

Build gate: deepswe skips the host build phase entirely (``_build_verify``
sets ``b = None`` for the dev_verify gate), so the per-language command here
is compile-then-test (see ``_LANG_TO_COMMAND``) — making a build a part of
EVERY language flow, so a signature/symbol/wiring deviation fails as a build
error rather than slipping through to a runtime test error.

DeepSWE images are dependency-baked while the host workspace is not. The
in-container runner therefore provides authoring-time feedback in the same
environment used by the task.

It is deliberately NOT the dataset gate. ``/tests/`` is unmounted in
the authoring container, so this runner can only ever run the
project's own tests + the Defender's tests — leakage of the hidden
suite is structurally impossible here.

Subprocess contract (per ``assay.bench``):

- Reads BenchConfig JSON on stdin.
- Emits a JSON KPI payload on stdout.
- Exit 0 iff the project's tests passed (``tests_failed == 0`` and the
  in-container command returned 0).
- Exit non-zero on any failure (tests failed, docker exec failure,
  unknown language, missing metadata).

Recognized ``parameters``:

- ``language``: dispatch key (``python`` / ``rust`` / ``go`` /
  ``typescript`` / ``javascript``). Case-insensitive. Also drives
  output-count parsing even when a ``dev_verify_command`` override is in
  effect.
- ``deepswe_metadata``: dict with ``{"container_id": "<id>"}`` — the
  AUTHORING container's id, populated by the deepswe worker. May also
  carry ``dev_verify_command``: a crucible-owned per-project test-command
  override (see ``crucible.products.deepswe.dev_verify_overrides``) that
  is honored OVER the per-language default in ``_LANG_TO_COMMAND``. Strict
  clean-base comparison additionally consumes ``baseline_container_id``
  (a separate pristine authoring container), immutable ``image_digest``, and
  ``base_commit``. The optional ``dev_verify_parser`` selects one of
  ``pytest``, ``rust-libtest``, ``go-json``, ``jest``, ``vitest``, ``mocha``,
  ``node-tap``, ``ava-tap``, or ``lib0`` when the exact command/output cannot be
  detected safely. ``dev_verify_gate_created_paths`` is the workflow-owned
  record of the paths this gate's command creates on the untouched checkout
  (from the clean preflight): the runner removes those of them that were
  absent before its commands and exist after them, in the candidate
  checkout and after each baseline command in the clean-base checkout.
- ``role``: injected by ``_build_verify``; only ``"dev_verify"`` (or
  the unset default) is honored. Other roles are a routing bug.
- ``declared_verification_surface``: workflow-owned, normalized slice paths.
  Strong native test-path matches are executed one file at a time, each file
  must produce a strict non-vacuous result, and it is compared with the
  accepted predecessor's or the clean base's outcome for that file when one
  exists. A Rust file matches only as ``tests/<name>.rs`` with no ``src``
  directory above it; a ``tests/<name>.rs`` file below a ``src`` directory
  is left to the full suite and reported as not selected, never as passed.
  Other in-crate test files are neither selected nor reported. The primary
  suite and its clean-base cache identity remain unchanged. A Go gate is not
  probed per file: every top-level ``func TestXxx`` that a declared
  ``_test.go`` file adds over the clean base must have a ``pass`` or ``fail``
  record in its package from a build the gate ran that compiled the file (a
  skip is not a run); otherwise the gate fails with a message that points to
  the plan's build settings (the ``go_added_test_floor`` KPI record).
  The added Go test files may not depend on each other: in every directory
  that holds two or more test files the candidate added (new against the
  clean base: untracked, added to the index, or declared and absent from
  the clean base), each added file the surface declares may not use
  top-level names, unexported methods on a package type, or (from an
  external test package) exports that only other added test files declare
  (an exported method is never counted).  The check is a
  static scan of every ``.go`` file of the directory whatever its build
  constraints; a dependency fails the gate with the file and the names (the
  ``go_test_file_dependencies`` KPI record).  ``deepswe_metadata`` key
  ``dev_verify_go_test_file_deps`` (``"on"``, the default, or ``"off"``)
  is the product setting that turns the check off.
- ``plan_build_settings``: workflow-owned (injected only when the accepted
  plan records build settings; no Spec overlay may carry it). Each setting is
  one Go build tag: the runner-owned Go form runs once more per setting, each
  build compared with the clean base's run of the same command and every
  attack observed under each build that compiles the attack file. A setting
  on a gate that is not a Go form, or a malformed payload, is unavailable.
- ``crate`` / ``cargo_features`` / ``cargo_test_args``: sealed Rust breach
  selection. The bundled Rust command applies these to the in-container Cargo
  invocation so a generated integration test cannot be omitted by workspace
  defaults. Project command overrides are rejected by breach preflight.
  ``breach_rust_packages`` (top level, workflow-owned) replaces ``crate`` with
  several ``-p``; ``breach_rust_targets`` selects per-target exact
  observation; ``breach_rust_isolate_discovery`` (pre-fix only) records a
  target that does not compile as ``runner_error`` for its unplaced attacks
  instead of failing the observation. Without ``breach_rust_targets`` (one
  package) it requires ``breach_test_file`` and records every attack as
  ``runner_error`` only when the failed package listing exited with Cargo's
  build-failure status and every compiler error is located in that file.

KPI shape emitted::

    {
      "values": {
        "tests_passed": N, "tests_failed": M, "tests_skipped": K,
        "returncode": <int>,
      },
      "wall_seconds": <float>,
    }

Per-language commands are defaults. Some projects (adaptix,
mashumaro) carry custom ``nox`` / ``tox`` orchestrators that a plain
``pytest`` invocation may bypass — those get a per-project
``dev_verify_command`` override via
``crucible.products.deepswe.dev_verify_overrides``, honored here over the
per-language default.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import dataclasses
import hashlib
import json
import logging
import math
import posixpath
import re
import secrets
import shlex
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from pathlib import PurePosixPath
from typing import Any, Protocol

from crucible.common.runners.breach_observation import (
    BREACH_OBSERVATION_FAILURE_KEY,
    breach_observation_failure,
)
from crucible.common.runners.declared_verification import (
    ACCEPTED_VERIFICATION_REFERENCE_KEY,
    DECLARED_VERIFICATION_REFERENCE_OUTPUT_KEY,
    DECLARED_VERIFICATION_SURFACE_KEY,
    accepted_verification_reference_payload,
    parse_accepted_verification_reference,
    parse_declared_verification_surface,
)
from crucible.common.runners.flaky_replay import (
    FLAKY_BASE_EVIDENCE_OUTPUT_KEY,
    FLAKY_BASE_EVIDENCE_REQUEST_KEY,
    FLAKY_BASE_EVIDENCE_VALUE,
    BaseEvidenceId,
    BaseEvidencePlay,
    BaseEvidenceRecord,
    BaseIdentity,
    IdEvidence,
    parse_request,
    record_payload,
)
from crucible.common.runners.parameters import (
    PLAN_BUILD_SETTINGS_KEY,
    PLAN_BUILD_SETTINGS_SCHEMA,
    for_language,
)
from crucible.common.runners.pytest_policy import (
    PYTEST_DEV_VERIFY_MAXFAIL_ARG,
    PYTEST_DEV_VERIFY_REPORT_ARG,
)
from crucible.common.runners.repair_progress import (
    FAILING_TEST_ID_MAX_CHARS,
    FAILING_TEST_IDS_OUTPUT_KEY,
    REPAIR_FAILURE_SET_OUTPUT_KEY,
    RepairFailure,
    bounded_failing_test_ids,
    build_repair_failure_set,
)
from crucible.common.runners.container_exec import (
    CONTAINMENT_NOT_STARTED_RC,
    CONTAINMENT_UNUSABLE_RC,
    DEEPSWE_EXEC_PROFILE,
    PROGRAMBENCH_EXEC_PROFILE,
    CensusSink,
    ContainerExecProfile,
    run_contained_docker_exec,
    supervisor_census,
)
from crucible.products.deepswe.rust_toolchain import (
    validate_workspace_destination,
)
from crucible.products.deepswe.runners.dev_verify_outcome import (
    BaselineComparison,
    CleanBaseFloor,
    TestOutcome,
    baseline_identity,
    cached_baseline_outcome,
    check_leftovers_against_base,
    clean_base_floor,
    compare_lib0_breach_outcomes,
    compare_outcomes,
    compare_to_clean_base_floor,
    failure_parents,
    GoFileFacts,
    GoPackageClauseError,
    GoScanError,
    go_file_facts,
    go_internal_package_clause,
    go_json_top_level_test_ids,
    go_test_file_dependencies,
    go_top_level_test_names,
    jest_reported_no_tests,
    js_called_relative_import_specifiers,
    lib0_frame_modules,
    lib0_frame_tests,
    lib0_single_skipped,
    lib0_skipped_attack_outcome,
    merge_lib0_frames,
    parse_test_outcome,
    strict_tap_test_records,
)

logger = logging.getLogger(__name__)


# Per-call timeout for the in-container test run. Author-time test
# runs are bounded; a single focused suite clears this comfortably. A
# runaway suite that exceeds it surfaces as returncode 124.
_DEV_VERIFY_TIMEOUT_SEC = 1800
# Tier repair prompts retain at most 8,000 characters per build/verify record.
# Match that outer bound so a bounded multi-failure pytest run can carry all
# of its short tracebacks and terminal failure identities into one repair
# turn.  The subprocess timeout and pytest max-failure policy bound the work
# and memory before this final diagnostic cap is applied.
_RAW_OUTPUT_LIMIT = 8_000
_IMMUTABLE_IMAGE_RE = re.compile(r"[^\s]+@sha256:[0-9a-f]{64}")
_BASE_COMMIT_RE = re.compile(r"[0-9a-f]{40,64}")
_CONTAINER_REFERENCE_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_DECLARED_JS_TS_TEST_RE = re.compile(
    r"(?:\.test|\.spec|_test|_tests)\.(?:tsx?|jsx?|mjs|cjs)$",
    re.IGNORECASE,
)
# A type-test file of the ``tsd`` convention is checked by a type checker,
# not run by the test runner, so it has no per-file runner probe.
_DECLARED_TYPE_TEST_RE = re.compile(r"\.test-d\.tsx?$", re.IGNORECASE)
_DECLARED_TEST_DIRS = frozenset({"test", "tests", "testing"})
_DECLARED_TEST_HELPER_DIRS = frozenset({
    "data",
    "fixture",
    "fixtures",
    "helper",
    "helpers",
    "resource",
    "resources",
    "sample",
    "samples",
    "support",
    "test_data",
    "testdata",
})
_MAX_DECLARED_TEST_FILES = 64
# The Go added-test floor: the KPI record of the declared test functions a
# gate required, and the bounds on what it reads and reports.
GO_ADDED_TEST_FLOOR_KEY = "go_added_test_floor"
GO_ADDED_TEST_FLOOR_SCHEMA = "crucible.deepswe-go-added-test-floor.v1"
_MAX_GO_TEST_FILE_BYTES = 1_048_576
_MAX_FLOOR_RECORD_ENTRIES = 256
_MAX_FLOOR_MESSAGE_ENTRIES = 20
_GO_TEST_FILES_TEMPLATE = (
    '{{.ImportPath}}{{"\\t"}}{{join .TestGoFiles "/"}}'
    '{{"\\t"}}{{join .XTestGoFiles "/"}}'
)
# Added Go test files that depend on each other: the KPI record, the
# metadata key of the product setting that turns the check off, and the
# bounds on what it reads and reports.
GO_TEST_FILE_DEPS_KEY = "go_test_file_dependencies"
GO_TEST_FILE_DEPS_SCHEMA = "crucible.deepswe-go-test-file-deps.v1"
GO_TEST_FILE_DEPS_SETTING_KEY = "dev_verify_go_test_file_deps"
_MAX_GO_NEW_TEST_FILES = 512
_MAX_GO_DIRECTORY_FILES = 1024
_MAX_GO_DIRECTORY_BYTES = 16 * 1_048_576
_MAX_TESTDEPS_MESSAGE_ENTRIES = 20
_MAX_TESTDEPS_NAMES_PER_ENTRY = 10
_MAX_TESTDEPS_RECORD_ENTRIES = 256
_MAX_TESTDEPS_MESSAGE_CHARS = 2_000
# Directories the Go tool ignores besides those starting with ``_`` or ``.``.
_GO_IGNORED_DIRECTORIES = frozenset({"testdata", "vendor"})
_RUNNER_CLEANUP_RESERVE_MAX_SEC = 5.0
_RUNNER_CLEANUP_RESERVE_FRACTION = 0.10
_SEALED_NETWORK_FAILURE_RE = re.compile(
    r"(?:network is unreachable|temporary failure in name resolution|"
    r"could not resolve host|no such host|dial (?:tcp|udp): lookup)",
    re.IGNORECASE,
)
_GO_REMOTE_DEPENDENCY_RE = re.compile(
    r"(?:proxy\.golang\.org|sum\.golang\.org|"
    r"github\.com/[^\s]+/@v/|go:\s+downloading)",
    re.IGNORECASE,
)
_TS_CLEAN_SUPERVISOR_FAILURE_RE = re.compile(
    r"(?:Error:\s+write\s+EPIPE|code:\s*['\"]EPIPE['\"])",
    re.IGNORECASE,
)
_CONTAINMENT_EXECUTABLE_FAILURE_RE = re.compile(
    r"(?:docker not on PATH|cc is required to build the static exec "
    r"supervisor|cannot stage static exec supervisor)",
    re.IGNORECASE,
)
CLEAN_INFRASTRUCTURE_PROVENANCE_KEY = (
    "dev_verify_clean_infrastructure_provenance"
)
CLEAN_INFRASTRUCTURE_PROVENANCE_SCHEMA = (
    "crucible.deepswe-clean-infrastructure.v1"
)
PROVENANCE_INFRASTRUCTURE_FLAGS = (
    "dev_verify_supervisor_unavailable",
    "dev_verify_dependency_unavailable",
    "dev_verify_parser_unavailable",
)
# What one play of a workflow-owned clean probe (the entry check) parsed on
# each side, with exact failing ids: the entry check's re-play of unchanged
# code compares plays by these facts.  Emitted only on a clean probe.
CLEAN_PROBE_PLAY_KEY = "dev_verify_clean_probe_play"
CLEAN_PROBE_PLAY_SCHEMA = "crucible.deepswe-clean-probe-play.v1"
# A side lists its failing ids only when it has at most this many, each a
# printable id of at most ``FAILING_TEST_ID_MAX_CHARS`` characters; else the
# list is null and the side's ids are unknown.
CLEAN_PROBE_PLAY_MAX_IDS = 20
GATE_CREATED_PATHS_KEY = "dev_verify_gate_created_paths"
GATE_CREATED_PATHS_SCHEMA = "crucible.deepswe-gate-created-paths.v1"
# One contained command carries the complete record as a single ``bash -c``
# argument.  These bounds keep that argument below the kernel's 128 KiB limit
# for one argument even when every byte needs the longest shell quoting.
MAX_GATE_CREATED_PATHS = 256
MAX_GATE_CREATED_PATH_BYTES = 16_384
_CONTAINER_WORKSPACE = "/app"
# The breach workflow attacks at most this many Cargo packages in one round;
# the runner refuses a larger workflow-owned selection on its own.
_RUST_BREACH_MAX_PACKAGES = 4
_RUST_TEST_TARGET_RE = re.compile(r"[A-Za-z0-9_-]+\Z")


class _RunnerDeadlineExceeded(RuntimeError):
    """The workflow-owned runner execution window has closed."""


class _ContainedCommandNotStarted(RuntimeError):
    """Docker or the exec supervisor failed before a later command existed."""


class _RunnerDeadline:
    """One absolute execution deadline shared by every nested command."""

    def __init__(self, *, expires_at: float, cleanup_reserve: float) -> None:
        self.expires_at = expires_at
        self.cleanup_reserve = cleanup_reserve

    @classmethod
    def from_parameters(cls, parameters: dict[str, Any]) -> _RunnerDeadline:
        raw_timeout = parameters.get("runner_timeout_s")
        if raw_timeout is None:
            timeout = float(_DEV_VERIFY_TIMEOUT_SEC)
            cleanup_reserve = _RUNNER_CLEANUP_RESERVE_MAX_SEC
            execution_seconds = timeout
        else:
            if (
                isinstance(raw_timeout, bool)
                or not isinstance(raw_timeout, (int, float))
                or not math.isfinite(float(raw_timeout))
                or float(raw_timeout) <= 0.0
            ):
                raise ValueError("runner_timeout_s must be a positive number")
            timeout = float(raw_timeout)
            cleanup_reserve = min(
                _RUNNER_CLEANUP_RESERVE_MAX_SEC,
                max(0.001, timeout * _RUNNER_CLEANUP_RESERVE_FRACTION),
            )
            execution_seconds = max(0.0, timeout - cleanup_reserve)
        return cls(
            expires_at=time.monotonic() + execution_seconds,
            cleanup_reserve=cleanup_reserve,
        )

    def remaining(self, *, cap: float | None = None) -> float:
        remaining = self.expires_at - time.monotonic()
        if remaining <= 0.0:
            raise _RunnerDeadlineExceeded(
                "workflow-owned development-verifier deadline expired"
            )
        return min(remaining, cap) if cap is not None else remaining

# Per-language project-native test command, run as ``bash -c`` inside
# the authoring container at /app. Strawman per the goal-doc; calibrate
# against the pilot.
#
# Deliberately the FULL project suite, NOT a slice-scoped subset. The
# per-round gate must catch a slice that *regresses* the baseline, and
# scoping to the slice's own files would hide exactly that: e.g. adding
# a required field to a shared schema without seeding its default
# breaks every construction site project-wide, which a scoped run would
# miss. A correct incomplete increment (optional field + inline default)
# does not red the suite, so the full suite is already the right
# discriminator. The plan-critic's contract-atomicity rule
# (deepswe_plan_critic rule 8) is the upstream lever that keeps each
# slice non-regressing — not a looser gate here.
# Each command is COMPILE-then-TEST in a single in-container run (``&&``),
# so a signature / symbol / wiring deviation fails as a BUILD error before
# the test phase — instead of slipping through to a murky runtime failure.
# This closes the gap the smoke RCA found: deepswe SKIPS the host build phase
# entirely (``_build_verify`` sets ``b = None`` for the dev_verify gate), so
# this in-container gate command is the ONLY place a build can run. Previously
# only rust compiled (as a side-effect of ``cargo test``) while go / ts / js
# had no compile gate at all — a wrong public signature on those languages
# surfaced (if at all) only as a runtime test error.
#
# Per language:
#   - python:  interpreted — pytest's collection import IS the compile gate
#              (a syntax/import error fails collection), so no separate step.
#   - rust:    ``cargo build`` is explicit; ``cargo test`` also compiles.
#   - go:      ``go build ./...`` compiles ALL packages (``go test`` alone
#              only compiles the packages it tests — the real gap).
#   - ts / js: ``npm run build --if-present`` runs the project's build script
#              (e.g. ``tsc``) when defined, and is a no-op (rc 0) when absent.
# A per-project ``dev_verify_command`` override REPLACES the whole command, so
# an override that needs a compile gate must include its own build prefix.
_LANG_TO_COMMAND: dict[str, str] = {
    "python": (
        f"cd /app && pytest {PYTEST_DEV_VERIFY_MAXFAIL_ARG} --tb=short -q "
        f"{PYTEST_DEV_VERIFY_REPORT_ARG}"
    ),
    # --no-fail-fast: cargo otherwise stops at the first failing test binary
    # and the later binaries' tests are never seen.
    "rust": "cd /app && cargo build --quiet && cargo test --quiet --no-fail-fast",
    "go": "cd /app && go build ./... && go test -json ./...",
    "typescript": "cd /app && npm run build --if-present && npm test --silent",
    "javascript": "cd /app && npm run build --if-present && npm test --silent",
}


# lib0/testing selects no file: a project's suite is an index module that
# imports every test module.  The exact probe of one declared file imports
# that file alone and runs its ``test*``/``benchmark*`` exports (the ones
# lib0's runTests runs) with the project's own lib0 ``runTests``, the file's
# path being the module name in its output.  The package's own entry (its
# ``exports``, by self-reference) is imported first, as a consumer and the
# suite load it: a test module that imports one internal source file can
# otherwise hit a module-initialisation cycle that never occurs in the
# suite.  An entry that cannot be imported fails the probe.
#
# The configured suite command probes the file that command runs on the
# clean base (the suite entry, which a slice edits to register a new test
# module; importing it starts the whole suite beside the harness), and a
# file of the clean base that exports no test there (a helper), each only
# while the candidate's package.json scripts are the clean base's.  A file that
# exports no test makes the harness exit with ``_LIB0_NOT_A_TEST_MODULE`` and
# no frame, an invalid outcome.  Under the harness, a frame that names a
# test of any module but the declared file is invalid as well
# (``_lib0_harness_module``).
_LIB0_NOT_A_TEST_MODULE = 75
_LIB0_LOAD_FILE = (
    'import { readFileSync } from "node:fs"; '
    'import { pathToFileURL } from "node:url"; '
    'import { runTests } from "lib0/testing"; '
    "const file = process.argv[1]; "
    "let pkg = {}; "
    'try { pkg = JSON.parse(readFileSync("package.json", "utf8")); } '
    "catch { pkg = {}; } "
    "const entry = pkg.exports; "
    'if (typeof pkg.name === "string" && (typeof entry === "string" || '
    '(entry !== null && typeof entry === "object" && !Array.isArray(entry) '
    '&& ("." in entry || Object.keys(entry).some(key => !key.startsWith("."))'
    ")))) await import(pkg.name); "
    "const tests = await import(pathToFileURL(file).href); "
    "if (!Object.keys(tests).some(name => "
    'name.startsWith("test") || name.startsWith("benchmark"))) { '
    'console.error(file + " exports no test* or benchmark* name"); '
    f"process.exit({_LIB0_NOT_A_TEST_MODULE}); }} "
)
_LIB0_FILE_HARNESS = (
    _LIB0_LOAD_FILE + "process.exit((await runTests({ [file]: tests })) ? 0 : 1)"
)
# The same load and export check without running a test: run on the clean
# base, it tells a helper from a file with tests before the probe command is
# chosen.
_LIB0_EXPORT_CHECK = _LIB0_LOAD_FILE + "process.exit(0)"

# The adversarial phase's attack file of a lib0 project.  The suite runs
# only the modules its entry imports and the entry is never edited, so the
# phase's gate is the suite and ``_LIB0_ATTACK_FRAME_HARNESS`` over the
# attack file alone (two frames), and one attack is observed by
# ``_LIB0_EXPORT_HARNESS``: lib0's ``runTests`` called with that one module
# and that one export, after which the harness writes the runner's marker
# for that export to stderr.  Both load the file as ``_LIB0_FILE_HARNESS``
# does, except that the package entry imported first is the file URL the
# clean base resolves for its own package (``_lib0_base_entry``), passed as
# an argument: the candidate's package.json is not read.  An export of
# another name, or a file that exports no test, exits with its own status and
# writes no marker.
#
# What an observation proves, and what it does not: every module the attack
# file loads (the project's source, node_modules, lib0/testing itself, which
# is the candidate checkout's own copy, and the package entry) runs in the
# harness's process and can rewrite its output, its marker and its exit
# status, or read the marker (/proc) and print it.  The harness keeps
# ``writeSync`` and ``process.exit`` from before any of them loads, which does
# not close this.  An observation therefore shows only that the process the
# runner started for one export printed one lib0 frame of that one test of
# the attack file with the runner's marker and a status agreeing with it;
# it binds that output to the harness, not to an untampered runner.  The
# five package runners share this limit: their reporters run in the
# candidate's node_modules too.
#
# Weaker than the five package runners, each in one sentence:
# - After the phase no later gate runs the attack file: the suite never
#   imports it and the two-frame gate exists only while breach observations
#   are on.
# - The gate's attack frame, like the suite, is output the candidate can
#   forge (the attack file or code it imports can print a passing frame);
#   only the observation binds each attack.
# - An export that matches no attack id runs in the attack frame and is
#   counted there as an expected attack test; only the observation of each
#   attack's own export catches a misnamed one (``runner_error``).
# - An attack frame whose tests are all skipped is read by
#   ``lib0_skipped_attack_outcome``, not by the strict parser (which holds a
#   frame without a run test vacuous); its N skipped tests give rc 1, as
#   for the five runners.
_LIB0_NO_SUCH_EXPORT = 76
_LIB0_ATTACK_LOAD = (
    'const { writeSync } = await import("node:fs"); '
    "const exit = process.exit.bind(process); "
    "const [, file, entry, name, marker] = process.argv; "
    "process.argv.splice(2); "
    'const { pathToFileURL } = await import("node:url"); '
    'const { runTests } = await import("lib0/testing"); '
    "if (entry) await import(entry); "
    "const tests = await import(pathToFileURL(file).href); "
    "if (!Object.keys(tests).some(key => "
    'key.startsWith("test") || key.startsWith("benchmark"))) { '
    'writeSync(2, file + " exports no test* or benchmark* name\\n"); '
    f"exit({_LIB0_NOT_A_TEST_MODULE}); }} "
)
_LIB0_ATTACK_FRAME_HARNESS = (
    _LIB0_ATTACK_LOAD + "exit((await runTests({ [file]: tests })) ? 0 : 1)"
)
_LIB0_EXPORT_HARNESS = (
    _LIB0_ATTACK_LOAD
    + 'if (typeof tests[name] !== "function") { '
    + 'writeSync(2, file + " has no test export " + name + "\\n"); '
    + f"exit({_LIB0_NO_SUCH_EXPORT}); }} "
    + "const passed = await runTests({ [file]: { [name]: tests[name] } }); "
    + 'writeSync(2, marker + " " + name + " " '
    + '+ (passed ? "passed" : "failed") + "\\n"); '
    + "exit(passed ? 0 : 1)"
)
# Run in the clean-base container from the attack file's package directory:
# the file URL of the package's own entry (the condition of
# ``_LIB0_LOAD_FILE``), or nothing.
_LIB0_ENTRY_RESOLVE = (
    'import { readFileSync } from "node:fs"; '
    "let pkg = {}; "
    'try { pkg = JSON.parse(readFileSync("package.json", "utf8")); } '
    "catch { pkg = {}; } "
    "const entry = pkg.exports; "
    'if (typeof pkg.name === "string" && (typeof entry === "string" || '
    '(entry !== null && typeof entry === "object" && !Array.isArray(entry) '
    '&& ("." in entry || Object.keys(entry).some(key => !key.startsWith("."))'
    ")))) process.stdout.write(String(import.meta.resolve(pkg.name)));"
)
_LIB0_ENTRY_URL_RE = re.compile(r"file:///app/[^\s\\]+")
# An attack file never runs lib0 itself (its export would run outside the
# harness).  This check is lexical: the runner's name in the file's code,
# comments and string and template text left out, makes each attack a
# ``runner_error`` with that reason, which the Test Author can repair.  It is
# not what binds an attack: a call through a computed name, or from a module
# the file imports, passes it, and the observation's rule (exactly one test
# of that export, the runner's marker, a status agreeing with the frame) is
# what refuses such a run.
_LIB0_RUNNER_NAME_RE = re.compile(r"\brunTests\b")


def lib0_attack_exports(
    attack_ids: object,
) -> tuple[tuple[str, str, str], ...]:
    """Return ``(attack_id, export, lib0 name)`` for each attack, one to one.

    The export is ``testBreach`` and the ASCII words of the attack id, each
    with its first letter upper-cased; the lib0 name is the name lib0's
    ``runTests`` prints for it.  Two attack ids that give one export are
    refused.
    """

    from crucible.common.runners.observations import canonical_attack_test_ids

    owners: dict[str, str] = {}
    exports: list[tuple[str, str, str]] = []
    for attack_id, _test_id in canonical_attack_test_ids(
        attack_ids, "javascript",
    ):
        words = re.findall(r"[A-Za-z0-9]+", attack_id)
        if not words:
            raise ValueError(
                f"lib0 attack id has no ASCII identifier content: {attack_id!r}"
            )
        export = "testBreach" + "".join(
            word[:1].upper() + word[1:] for word in words
        )
        prior = owners.setdefault(export, attack_id)
        if prior != attack_id:
            raise ValueError(
                "lib0 attack ids give one test export: "
                f"{prior!r} and {attack_id!r} -> {export!r}"
            )
        # lib0's fromCamelCase over the name after its ``test`` prefix.
        name = re.sub(
            r"[A-Z]", lambda match: " " + match.group(0).lower(), export[4:],
        ).lstrip()
        exports.append((attack_id, export, name))
    return tuple(exports)


def _lib0_base_package(
    metadata: dict[str, Any],
    test_file: str,
    *,
    deadline: _RunnerDeadline | None = None,
) -> tuple[str, str]:
    """Return the clean-base container and the attack file's package dir.

    Both are read from the clean base, never from the candidate checkout.
    """

    baseline = metadata.get("baseline_container_id")
    if (
        not isinstance(baseline, str)
        or _CONTAINER_REFERENCE_RE.fullmatch(baseline) is None
        or baseline == metadata.get("container_id")
    ):
        raise ValueError(
            "a lib0 attack file is gated and observed only beside a "
            "clean-base container"
        )
    return baseline, _nearest_javascript_package_dir(
        baseline, test_file, deadline=deadline,
    )


def _lib0_base_entry(
    baseline: str,
    workdir: str,
    *,
    deadline: _RunnerDeadline | None = None,
) -> str:
    """Return the file URL of the clean base's package entry, or ``""``.

    Resolved by node in the clean-base container from the package directory,
    so the candidate's package.json never chooses what the attack harnesses
    import first.
    """

    rc, stdout, stderr = _run_started_docker_exec(
        baseline,
        f"cd {shlex.quote(workdir)} && "
        + " ".join(
            shlex.quote(arg)
            for arg in ("node", "--input-type=module", "--eval", _LIB0_ENTRY_RESOLVE)
        ),
        timeout=60,
        deadline=deadline,
    )
    entry = stdout.strip()
    if rc != 0 or (
        entry
        and (
            _LIB0_ENTRY_URL_RE.fullmatch(entry) is None
            or ".." in entry.split("/")
        )
    ):
        raise ValueError(
            "the clean base's lib0 package entry cannot be resolved: "
            f"rc={rc}, entry={entry[:200]!r}, stderr={stderr[-300:]!r}"
        )
    return entry


def _javascript_code_text(source: str) -> str:
    """Return ``source`` with comments, string, template and regex text blanked.

    Lexical only and best effort: the expressions of a template literal are
    kept, and a ``/`` after an operator, an opening bracket, a separator or
    ``return`` (or at the start) opens a regular-expression literal.  Any
    other ``/`` is a division, so a construct this reading does not know can
    shift it either way; the observation's rule binds an attack, not this.
    """

    out: list[str] = []
    index, length = 0, len(source)
    depth = 0
    templates: list[int] = []
    # The last code token's kind: "" (none yet or an operator, where a
    # ``/`` opens a regex) or "operand" (where it divides).
    last = ""
    while index < length:
        char = source[index]
        pair = source[index:index + 2]
        if char == "/" and pair not in {"//", "/*"} and last != "operand":
            index += 1
            in_class = False
            while index < length and source[index] != "\n":
                if source[index] == "\\":
                    index += 2
                    continue
                if source[index] == "[":
                    in_class = True
                elif source[index] == "]":
                    in_class = False
                elif source[index] == "/" and not in_class:
                    break
                index += 1
            index += 1
            out.append(" ")
            last = "operand"
            continue
        if pair == "//":
            end = source.find("\n", index)
            index = length if end < 0 else end
            out.append(" ")
            continue
        if pair == "/*":
            end = source.find("*/", index + 2)
            index = length if end < 0 else end + 2
            out.append(" ")
            continue
        if char in {"'", '"'}:
            index += 1
            while index < length and source[index] not in {char, "\n"}:
                index += 2 if source[index] == "\\" else 1
            index += 1
            out.append(" ")
            last = "operand"
            continue
        if char == "`" or (char == "}" and templates and templates[-1] == depth):
            if char == "}":
                templates.pop()
            index += 1
            while index < length:
                if source[index] == "\\":
                    index += 2
                elif source[index] == "`":
                    index += 1
                    break
                elif source.startswith("${", index):
                    templates.append(depth)
                    index += 2
                    break
                else:
                    index += 1
            # A closed template is an operand; ``${`` opens an expression.
            last = "operand" if source[index - 1] == "`" else ""
            out.append(" ")
            continue
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
        if char.isalnum() or char in "_$)]":
            last = "operand"
        elif not char.isspace():
            last = ""
        out.append(char)
        index += 1
        if last == "operand" and source.endswith("return", 0, index) and (
            index == 6 or not (
                source[index - 7].isalnum() or source[index - 7] in "_$"
            )
        ):
            last = ""
    return "".join(out)


def _lib0_attack_preflight(
    container_id: str,
    test_file: str,
    *,
    deadline: _RunnerDeadline | None = None,
) -> str:
    """Refuse a missing attack file; return why its code calls lib0's runner.

    The reason is ``""`` when the file's code (comments and string text left
    out) does not name ``runTests``; see ``_LIB0_RUNNER_NAME_RE``.
    """

    rc, stdout, stderr = _run_started_docker_exec(
        container_id,
        f"cat {shlex.quote(posixpath.join(_CONTAINER_WORKSPACE, test_file))}",
        timeout=30,
        deadline=deadline,
    )
    if rc != 0:
        raise ValueError(
            f"lib0 attack file cannot be read: file={test_file!r}, rc={rc}, "
            f"stderr={stderr[-500:]!r}"
        )
    if _LIB0_RUNNER_NAME_RE.search(_javascript_code_text(stdout)) is None:
        return ""
    return (
        "the attack file calls the runner (runTests) itself; the harness "
        "alone runs its exports"
    )


def lib0_breach_test_path(
    metadata: dict[str, Any],
    *,
    deadline: _RunnerDeadline | None = None,
) -> str:
    """Return the attack file of a lib0 project, relative to ``/app``.

    It lies in the directory of the clean base's suite entry and is named
    ``breach`` with the one compound suffix (``.tests.js`` for yjs) of the
    modules that entry imports from its own directory.  Everything is read
    in the clean-base container; the file must be absent there.  An exec
    that could not run raises ``RuntimeError`` (see
    ``_run_placement_docker_exec``); only what the clean base holds is
    refused with ``ValueError``.
    """

    baseline = metadata.get("baseline_container_id")
    if not isinstance(baseline, str) or not baseline:
        raise ValueError(
            "a lib0 attack file is placed only from a clean-base container"
        )
    suite = (
        str(metadata.get("dev_verify_command") or "").strip()
        or _LANG_TO_COMMAND["javascript"]
    )
    entry = _lib0_suite_entry(
        baseline, suite, deadline=deadline, run=_run_placement_docker_exec,
    )
    if entry is None or not entry.startswith(_CONTAINER_WORKSPACE + "/"):
        raise ValueError("the clean base's lib0 suite entry cannot be resolved")
    rc, text, _stderr = _run_placement_docker_exec(
        baseline, f"cat {shlex.quote(entry)}", timeout=30, deadline=deadline,
    )
    if rc != 0:
        raise ValueError(f"the clean base's lib0 suite entry is unreadable: {entry!r}")
    suffixes = {
        "." + ".".join(parts[-2:])
        for specifier in re.findall(
            r"""\b(?:import|export)\b[^'"`;]*?['"]\./([^'"/]+)['"]""", text,
        )
        if len(parts := specifier.split(".")) >= 3 and all(parts)
    }
    if len(suffixes) != 1:
        raise ValueError(
            "the clean base's lib0 suite entry imports no test modules of one "
            f"naming: suffixes={sorted(suffixes)!r}"
        )
    path = posixpath.join(
        posixpath.dirname(entry), "breach" + next(iter(suffixes)),
    )
    relative = posixpath.relpath(path, _CONTAINER_WORKSPACE)
    if _declared_container_path_state(
        baseline, relative, deadline=deadline, run=_run_placement_docker_exec,
    ) != "absent":
        raise ValueError(f"lib0 attack file exists at the clean base: {relative!r}")
    return relative


# Statuses that say a placement exec itself failed, not what the clean base
# holds: the exec supervisor's own verdicts (the command's process was
# signalled, 120; the window closed, 124; descendants were left behind, 125;
# no usable containment) and no Docker client (127).  A not-started exec
# already raises.
_PLACEMENT_INFRASTRUCTURE_RCS = frozenset(
    {120, 124, 125, 127, CONTAINMENT_UNUSABLE_RC}
)


def _run_placement_docker_exec(
    container_id: str,
    command: str,
    *,
    timeout: float = _DEV_VERIFY_TIMEOUT_SEC,
    deadline: _RunnerDeadline | None = None,
) -> tuple[int, str, str]:
    """Run one exec of the lib0 placement; raise when it could not run.

    The placement reads facts of the clean base, so a status in
    ``_PLACEMENT_INFRASTRUCTURE_RCS`` raises ``RuntimeError`` instead of
    being read as one.  The gate's own reads keep ``_run_started_docker_exec``.
    """

    rc, stdout, stderr = _run_started_docker_exec(
        container_id, command, timeout=timeout, deadline=deadline,
    )
    if rc in _PLACEMENT_INFRASTRUCTURE_RCS:
        raise RuntimeError(
            f"lib0 placement exec could not run: rc={rc}, "
            f"stderr={(stdout + stderr).strip()[-300:]!r}"
        )
    return rc, stdout, stderr


def _lib0_suite_entry(
    container_id: str,
    suite: str,
    *,
    deadline: _RunnerDeadline | None = None,
    run: Callable[..., tuple[int, str, str]] | None = None,
) -> str | None:
    """Return the absolute path of the one file the suite command runs.

    The file is the argument of a ``node`` in the command itself or, when
    the command runs ``npm test``, in the package's ``test`` script, read
    from the directory the command changes to.  Anything else resolves to
    no entry, and no file is probed as the entry.  The caller reads it from
    the clean-base container, so a candidate's change to its ``test``
    script does not decide which file the suite probes.  ``run`` is the
    exec (the gate's by default; the placement passes its own).
    """

    try:
        words = shlex.split(suite)
    except ValueError:
        return None
    base = words[1] if len(words) > 1 and words[0] == "cd" else "/app"
    if not base.startswith("/"):
        return None

    def node_entries(tokens: list[str]) -> list[str]:
        entries = []
        for index, token in enumerate(tokens):
            if posixpath.basename(token) != "node":
                continue
            for argument in tokens[index + 1:]:
                if argument in {"&&", "||", ";", "|"}:
                    break
                if not argument.startswith("-"):
                    entries.append(argument)
                    break
        return entries

    entries = node_entries(words)
    runs_npm_test = any(
        word == "npm"
        and (
            words[index + 1 : index + 2] in (["test"], ["t"])
            or words[index + 1 : index + 3] in (
                ["run", "test"], ["run-script", "test"],
            )
        )
        for index, word in enumerate(words)
    )
    if runs_npm_test:
        package_json = posixpath.join(base, "package.json")
        rc, stdout, _stderr = (run or _run_started_docker_exec)(
            container_id,
            f"cat {shlex.quote(package_json)}",
            timeout=30,
            deadline=deadline,
        )
        if rc != 0:
            return None
        try:
            script = json.loads(stdout)["scripts"]["test"]
        except (ValueError, TypeError, KeyError):
            return None
        if not isinstance(script, str):
            return None
        try:
            entries += node_entries(shlex.split(script))
        except ValueError:
            return None
    if len(entries) != 1:
        return None
    return posixpath.normpath(posixpath.join(base, entries[0]))


def _lib0_suite_scripts(
    container_id: str,
    suite: str,
    *,
    deadline: _RunnerDeadline | None = None,
) -> str | None:
    """Return the ``scripts`` of the package the suite command changes to.

    They are returned as canonical JSON, or None when the package.json
    cannot be read.  ``npm test`` runs ``pretest``, ``test`` and
    ``posttest`` from them and the default command runs ``build``.
    """

    try:
        words = shlex.split(suite)
    except ValueError:
        return None
    base = words[1] if len(words) > 1 and words[0] == "cd" else "/app"
    rc, stdout, _stderr = _run_started_docker_exec(
        container_id,
        f"cat {shlex.quote(posixpath.join(base, 'package.json'))}",
        timeout=30,
        deadline=deadline,
    )
    if rc != 0:
        return None
    try:
        package = json.loads(stdout)
    except ValueError:
        return None
    if not isinstance(package, dict):
        return None
    return json.dumps(package.get("scripts"), sort_keys=True)


def _lib0_harness_module(command: str) -> str | None:
    """Return the module the lib0 file harness runs in ``command``, if any."""

    try:
        words = shlex.split(command)
    except ValueError:
        return None
    for index, word in enumerate(words[:-2]):
        if word == "--eval" and words[index + 1] in {
            _LIB0_FILE_HARNESS, _LIB0_ATTACK_FRAME_HARNESS,
        }:
            return words[index + 2]
    return None


def _parse_declared_probe_outcome(
    command: str,
    *,
    language: str,
    parser_kind: str | None,
    actual_returncode: int,
    stdout: str,
    stderr: str,
) -> TestOutcome:
    """Parse one declared-file probe; a harness frame must be the file's own.

    The harness names every test of the declared file by the file's path.
    A test of another module in its frame was run by the file itself while
    it was imported (a file that runs other modules and ends the process),
    so the frame does not show the file's own tests.
    """

    parsed = parse_test_outcome(
        language=language,
        command=command,
        actual_returncode=actual_returncode,
        stdout=stdout,
        stderr=stderr,
        parser_hint=parser_kind,
    )
    module = _lib0_harness_module(command)
    if module is None or not parsed.structurally_valid:
        return parsed
    foreign = sorted(lib0_frame_modules(stdout) - {module})
    if not foreign:
        return parsed
    return dataclasses.replace(
        parsed,
        returncode=2,
        tests_run=None,
        summary=(),
        failures=(),
        failure_set_complete=False,
        structural_error=(
            f"lib0 harness frame of {module!r} names tests of other "
            f"modules: {', '.join(repr(name) for name in foreign[:3])}"
        )[:2_000],
    )


def _is_rust_tests_dir_file(parsed: PurePosixPath) -> bool:
    return (
        len(parsed.parts) >= 2
        and parsed.parts[-2] == "tests"
        and parsed.suffix == ".rs"
    )


def _rust_test_modules_not_selected(raw_surface: object) -> tuple[str, ...]:
    """Name the in-crate Rust test modules the selector leaves to the suite.

    They are reported, never counted, so that a declared file the gate does
    not probe is visible in its output rather than silently dropped.
    """

    if raw_surface is None:
        return ()
    paths = (
        path
        for item in parse_declared_verification_surface(raw_surface)
        for path in (*item.files_in_scope, *item.creates_paths)
    )
    return tuple(dict.fromkeys(
        path for path in paths
        if _is_rust_tests_dir_file(PurePosixPath(path))
        and not _is_declared_native_test_path(path, "rust")
    ))


def _type_test_files_not_selected(
    raw_surface: object,
    language: str,
) -> tuple[str, ...]:
    """Name the declared type-test files the selector no longer probes.

    Only those the JavaScript and TypeScript rule would select but for their
    type-test name are named, so that every other path keeps its handling.
    """

    if raw_surface is None or language not in {"javascript", "typescript"}:
        return ()
    paths = (
        path
        for item in parse_declared_verification_surface(raw_surface)
        for path in (*item.files_in_scope, *item.creates_paths)
    )
    return tuple(dict.fromkeys(
        path for path in paths
        if _DECLARED_TYPE_TEST_RE.search(PurePosixPath(path).name)
        and _is_declared_native_test_path(
            path, language, include_type_tests=True,
        )
    ))


# The source extensions an output extension of a relative import specifier
# stands for under a TypeScript build.
_JS_OUTPUT_EXTENSION_SOURCES = {
    ".js": (".ts", ".tsx"),
    ".jsx": (".tsx",),
    ".mjs": (".mts",),
    ".cjs": (".cts",),
}
# The extensions a JavaScript module resolver may try for one stem.  Under an
# output-extension substitution every file of the stem other than the module
# must be absent, so that no other file can be the one loaded.
_JS_SAME_STEM_EXTENSIONS = (
    "", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts",
    ".json", ".node",
)


def _support_module_candidate(
    test_file: str,
    *,
    language: str,
    parser_kind: str,
) -> bool:
    """Whether a declared file may be a support module Jest did not take.

    Only a weak-named JavaScript or TypeScript file under Jest qualifies; the
    play and the importing test file decide the rest.
    """

    return (
        language in {"javascript", "typescript"}
        and parser_kind == "jest"
        and _DECLARED_JS_TS_TEST_RE.search(PurePosixPath(test_file).name)
        is None
    )


def _imports_support_module(
    container_id: str,
    importer: str,
    module: str,
    *,
    deadline: _RunnerDeadline | None = None,
) -> bool:
    """Whether ``importer`` calls a static relative import of ``module``.

    The importer's text is read with the bounded file reader (nothing of the
    candidate runs).  A specifier names the module only exactly, or by an
    output extension (``.js`` for ``.ts`` or ``.tsx``, ``.jsx`` for ``.tsx``,
    ``.mjs`` for ``.mts``, ``.cjs`` for ``.cts``) while no other file of the
    same stem exists (neither the specifier's own path nor the bare stem nor
    any sibling with another JavaScript, TypeScript, JSON or native-addon
    extension).  Any read or path-state failure means no import.
    """

    try:
        state, text = _read_go_test_file(container_id, importer, deadline=deadline)
    except (OSError, ValueError):
        return False
    if state != "file":
        return False
    for specifier in js_called_relative_import_specifiers(text):
        resolved = posixpath.normpath(
            posixpath.join(posixpath.dirname(importer), specifier)
        )
        if (
            resolved in {".", ".."}
            or resolved.startswith("../")
            or posixpath.isabs(resolved)
        ):
            continue
        if resolved == module:
            return True
        stem, extension = posixpath.splitext(resolved)
        if module not in {
            stem + source
            for source in _JS_OUTPUT_EXTENSION_SOURCES.get(extension, ())
        }:
            continue
        try:
            if all(
                _declared_container_path_state(
                    container_id, stem + sibling, deadline=deadline,
                ) == "absent"
                for sibling in _JS_SAME_STEM_EXTENSIONS
                if stem + sibling != module
            ):
                return True
        except (OSError, ValueError):
            continue
    return False


def _is_declared_native_test_path(
    path: str,
    language: str,
    *,
    include_type_tests: bool = False,
) -> bool:
    """Recognize only strong, language-native test path conventions.

    DeepSWE explicitly permits production files whose names contain ``test``
    (for example ``browser_test_runner.js`` or ``base_test.py``).  Avoid the
    broad SWE-bench source-stripping predicate here: a declared path becomes a
    blocking exact-test obligation only when its language convention is
    sufficiently unambiguous.
    """

    parsed = PurePosixPath(path)
    filename = parsed.name.casefold()
    directories = tuple(part.casefold() for part in parsed.parts[:-1])
    in_test_tree = any(
        part in _DECLARED_TEST_DIRS or part.endswith("_tests")
        for part in directories
    )
    if language == "python":
        return (
            in_test_tree
            and filename.endswith(".py")
            and (
                filename.startswith(("test_", "test-", "test."))
                or filename.endswith("_test.py")
            )
        )
    if language in {"javascript", "typescript"}:
        strong_convention = _DECLARED_JS_TS_TEST_RE.search(filename) is not None
        javascript_suffix = parsed.suffix.casefold() in {
            ".js", ".jsx", ".mjs", ".cjs",
        }
        typescript_suffix = (
            language == "typescript"
            and parsed.suffix.casefold() in {".ts", ".tsx"}
            and not filename.endswith(".d.ts")
        )
        helper_subtree = any(
            part in _DECLARED_TEST_HELPER_DIRS for part in directories
        )
        if (
            not include_type_tests
            and _DECLARED_TYPE_TEST_RE.search(filename) is not None
        ):
            return False
        return strong_convention or (
            in_test_tree
            and not helper_subtree
            and (javascript_suffix or typescript_suffix)
        )
    if language == "rust":
        # Only a ``tests/<name>.rs`` file outside any ``src`` tree can be a
        # Cargo integration target, the one shape the probe runs; an in-crate
        # test module has no target of its own and is left to the full suite.
        return (
            _is_rust_tests_dir_file(parsed)
            and "src" not in parsed.parts[:-2]
        )
    # Go's package runner cannot prove that one file, rather than a sibling,
    # contributed a non-vacuous test without a separate AST authority.  The
    # unchanged full-suite command remains authoritative until that protocol
    # exists.
    return False


def _rust_breach_command(parameters: dict[str, Any]) -> str:
    """Render the Cargo-aware default command from a sealed payload."""
    crate = parameters.get("crate")
    if crate is not None and (not isinstance(crate, str) or not crate):
        raise ValueError("Rust runner parameter 'crate' must be a non-empty string")
    scope = f" -p {shlex.quote(crate)}" if crate else ""
    packages = parameters.get("breach_rust_packages")
    if packages is not None:
        # A breach diff over several packages builds and tests each touched
        # package; the one-package ``crate`` and feature selection cannot
        # be combined with that scope.
        if (
            not isinstance(packages, list)
            or not 2 <= len(packages) <= _RUST_BREACH_MAX_PACKAGES
            or not all(isinstance(name, str) and name for name in packages)
            or len(set(packages)) != len(packages)
        ):
            raise ValueError(
                "Rust runner parameter 'breach_rust_packages' must list 2 to "
                f"{_RUST_BREACH_MAX_PACKAGES} distinct non-empty package names"
            )
        if crate is not None or parameters.get("cargo_features"):
            raise ValueError(
                "Rust runner parameter 'breach_rust_packages' excludes "
                "'crate' and 'cargo_features'"
            )
        scope = "".join(f" -p {shlex.quote(name)}" for name in packages)

    def _string_list(key: str) -> list[str]:
        raw = parameters.get(key)
        if raw is None:
            return []
        if not isinstance(raw, (list, tuple)) or not all(
            isinstance(value, str) and value for value in raw
        ):
            raise ValueError(
                f"Rust runner parameter {key!r} must be a string list"
            )
        return list(raw)

    features = _string_list("cargo_features")
    feature_args = (
        " --features " + shlex.quote(",".join(features))
        if features else ""
    )
    raw_test_args = _string_list("cargo_test_args")
    # A pre-fix play of a file whose every attack was held out observes the
    # suite alone; it keeps the observed plays' single-thread command.
    held_out_suite = "breach_rust_held_out_suite" in parameters
    if held_out_suite and (
        parameters["breach_rust_held_out_suite"] is not True
        or parameters.get("breach_observations")
        or packages is not None
    ):
        raise ValueError(
            "Rust runner parameter 'breach_rust_held_out_suite' must be true "
            "and excludes breach observations and several packages"
        )
    if parameters.get("breach_observations") or held_out_suite:
        forbidden = {"--nocapture", "--show-output"}.intersection(
            str(argument) for argument in raw_test_args
        )
        if forbidden:
            raise ValueError(
                "breach observations require captured libtest output; "
                f"forbidden arguments: {sorted(forbidden)!r}"
            )
        raw_test_args = list(raw_test_args)
        if "--" not in raw_test_args:
            raw_test_args.extend(("--", "--test-threads=1"))
        elif not any(
            argument.startswith("--test-threads=")
            for argument in raw_test_args
        ):
            raw_test_args.append("--test-threads=1")
    test_args = (
        " " + " ".join(shlex.quote(str(arg)) for arg in raw_test_args)
        if raw_test_args else ""
    )
    # --no-fail-fast: every test binary runs even after one fails.
    return (
        f"cd /app && cargo build --quiet{scope}{feature_args} && "
        f"cargo test{scope}{feature_args} --no-fail-fast{test_args}"
    )

# pytest summary parsing — shared shape with
# crucible.common.runners.lang.python._parse_pytest_summary.
_PYTEST_PASSED_RE = re.compile(r"(\d+)\s+passed", re.IGNORECASE)
_PYTEST_FAILED_RE = re.compile(r"(\d+)\s+failed", re.IGNORECASE)
_PYTEST_SKIPPED_RE = re.compile(r"(\d+)\s+skipped", re.IGNORECASE)

# cargo test summary: "test result: ok. 12 passed; 0 failed; 1 ignored"
_CARGO_PASSED_RE = re.compile(r"(\d+)\s+passed", re.IGNORECASE)
_CARGO_FAILED_RE = re.compile(r"(\d+)\s+failed", re.IGNORECASE)
_CARGO_IGNORED_RE = re.compile(r"(\d+)\s+ignored", re.IGNORECASE)

# go test: "ok  pkg  0.1s" / "--- FAIL" / "FAIL pkg"; counts are not
# summarized uniformly, so we fall back to returncode-only semantics
# for go/js/ts and only parse counts where the framework summary is
# stable (pytest, cargo).


def _profile_option(profile: ContainerExecProfile | None) -> dict[str, Any]:
    """Name a non-default containment profile as a keyword argument.

    The DeepSWE profile is the default of every exec below, so it is not
    passed at all and those calls stay exactly as they were.
    """

    if profile is None or profile == DEEPSWE_EXEC_PROFILE:
        return {}
    return {"profile": profile}


def _run_docker_exec(
    container_id: str,
    command: str,
    *,
    timeout: float = _DEV_VERIFY_TIMEOUT_SEC,
    deadline: _RunnerDeadline | None = None,
    profile: ContainerExecProfile | None = None,
) -> tuple[int, str, str]:
    """Run one contained command and return ``(rc, stdout, stderr)``.

    The containment helper preserves the source container's exact workspace,
    environment, and staged toolchain while proving that no command descendant
    survives this call.  Timeout surfaces as returncode 124; missing Docker or
    the static-helper compiler as 127; a command that never started because
    Docker or the supervisor failed first as ``CONTAINMENT_NOT_STARTED_RC``.
    ``profile`` selects the source container's containment profile; None
    keeps the DeepSWE profile.
    """
    bounded_timeout = (
        deadline.remaining(cap=float(timeout))
        if deadline is not None else float(timeout)
    )
    cleanup_grace = (
        deadline.cleanup_reserve
        if deadline is not None else 5.0
    )
    return run_contained_docker_exec(
        container_id,
        command,
        timeout=bounded_timeout,
        cleanup_timeout=cleanup_grace,
        **_profile_option(profile),
    )


def _not_started_diagnostic(stdout: str, stderr: str) -> str:
    """Describe a contained command that never started, never as empty text."""

    return "contained command never started: " + (
        (stdout + stderr).strip()[-500:] or "no diagnostic"
    )


def _run_started_docker_exec(
    container_id: str,
    command: str,
    *,
    timeout: float = _DEV_VERIFY_TIMEOUT_SEC,
    deadline: _RunnerDeadline | None = None,
) -> tuple[int, str, str]:
    """Run one contained command that follows the gate's own command.

    The declared-file probes and the exact observations read a status as an
    outcome of the candidate's tests.  A command that never started has none,
    so it raises ``_ContainedCommandNotStarted`` instead of returning
    ``CONTAINMENT_NOT_STARTED_RC`` for a caller to parse; every other status
    is returned unchanged.
    """

    rc, stdout, stderr = _run_docker_exec(
        container_id,
        command,
        timeout=timeout,
        deadline=deadline,
    )
    if rc == CONTAINMENT_NOT_STARTED_RC:
        raise _ContainedCommandNotStarted(
            _not_started_diagnostic(stdout, stderr)
        )
    return rc, stdout, stderr


def _declared_container_path_state(
    container_id: str,
    test_file: str,
    *,
    deadline: _RunnerDeadline | None = None,
    run: Callable[..., tuple[int, str, str]] | None = None,
) -> str:
    """Return ``safe``/``absent`` or reject an unsafe ``/app`` path.

    ``run`` is the exec (the gate's by default; the placement passes its own).
    """

    absolute = (PurePosixPath("/app") / PurePosixPath(test_file)).as_posix()
    quoted = shlex.quote(absolute)
    command = (
        f"candidate={quoted}; "
        'if [ ! -e "$candidate" ] && [ ! -L "$candidate" ]; then '
        'printf "absent\\n"; exit 0; fi; '
        '[ -f "$candidate" ] && [ ! -L "$candidate" ] || exit 41; '
        'resolved=$(readlink -f "$candidate") || exit 42; '
        'case "$resolved" in /app/*) ;; *) exit 43 ;; esac; '
        '[ "$resolved" = "$candidate" ] || exit 44; '
        'printf "safe\\n"'
    )
    rc, stdout, stderr = (run or _run_started_docker_exec)(
        container_id,
        command,
        timeout=30,
        deadline=deadline,
    )
    observed = [line.strip() for line in stdout.splitlines() if line.strip()]
    if rc == 0 and observed in (["safe"], ["absent"]):
        return observed[0]
    raise ValueError(
        "declared verification path is missing, aliased, or outside /app: "
        f"path={test_file!r}, rc={rc}, stderr={stderr[-500:]!r}"
    )


def _validate_declared_container_path(
    container_id: str,
    test_file: str,
    *,
    deadline: _RunnerDeadline | None = None,
) -> None:
    """Prove one candidate file is an ordinary, unaliased ``/app`` file."""

    state = _declared_container_path_state(
        container_id,
        test_file,
        deadline=deadline,
    )
    if state != "safe":
        raise ValueError(
            f"declared candidate test file is absent: path={test_file!r}"
        )


def _baseline_metadata(
    metadata: dict[str, Any],
    *,
    candidate_container_id: str,
) -> tuple[dict[str, str] | None, str]:
    """Validate the workflow-owned clean-base container identity.

    Baseline comparison is opt-in until the DeepSWE workflow supplies all
    identity fields.  A partially supplied envelope fails closed instead of
    silently degrading to candidate-only verification.
    """

    keys = ("baseline_container_id", "image_digest", "base_commit")
    present = [
        key
        for key in keys
        if metadata.get(key) is not None and metadata.get(key) != ""
    ]
    if not present:
        return None, ""
    if len(present) != len(keys):
        return None, (
            "clean-base verification metadata is incomplete; required="
            + ",".join(keys)
        )
    baseline_container_id = metadata["baseline_container_id"]
    image_digest = metadata["image_digest"]
    base_commit = metadata["base_commit"]
    if (
        not isinstance(baseline_container_id, str)
        or _CONTAINER_REFERENCE_RE.fullmatch(baseline_container_id) is None
        or baseline_container_id == candidate_container_id
    ):
        return None, "baseline_container_id is invalid or aliases the candidate"
    if (
        not isinstance(image_digest, str)
        or _IMMUTABLE_IMAGE_RE.fullmatch(image_digest) is None
    ):
        return None, "image_digest must be an immutable sha256 reference"
    if (
        not isinstance(base_commit, str)
        or _BASE_COMMIT_RE.fullmatch(base_commit.lower()) is None
    ):
        return None, "base_commit must be an immutable Git object id"
    return {
        "baseline_container_id": baseline_container_id,
        "image_digest": image_digest,
        "base_commit": base_commit.lower(),
    }, ""


def _probe_clean_baseline_container(
    baseline: dict[str, str],
    *,
    deadline: _RunnerDeadline | None = None,
) -> str:
    """Return an error unless the baseline sandbox is the claimed clean base."""

    container_id = baseline["baseline_container_id"]
    try:
        probe_timeout = (
            deadline.remaining(cap=30.0)
            if deadline is not None else 30.0
        )
        inspected = subprocess.run(
            [
                "docker", "inspect", "--format",
                '{{index .Config.Labels "io.crucible.image-digest"}}',
                container_id,
            ],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=probe_timeout,
            check=False,
        )
    except _RunnerDeadlineExceeded:
        raise
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"baseline image digest probe failed: {type(exc).__name__}"
    if (
        inspected.returncode != 0
        or (inspected.stdout or "").strip().lower()
        != baseline["image_digest"].lower()
    ):
        return (
            "baseline image digest does not match clean-base authority: "
            f"returncode={inspected.returncode}"
        )

    # Every command inside either authoring container uses the trusted
    # subreaper.  Killing only a timed-out Docker CLI can otherwise leave its
    # in-container process (including a Git fsmonitor hook) running against the
    # workspace after this clean-base probe has returned.
    contained_probes = (
        (
            "cd /app && git rev-parse --verify 'HEAD^{commit}'",
            baseline["base_commit"],
            "baseline Git HEAD",
        ),
        (
            "cd /app && git status --porcelain=v1 -z --untracked-files=all",
            "",
            "baseline worktree cleanliness",
        ),
    )
    for command, expected, label in contained_probes:
        try:
            returncode, output, _stderr = _run_docker_exec(
                container_id,
                command,
                timeout=30.0,
                deadline=deadline,
            )
        except _RunnerDeadlineExceeded:
            raise
        except OSError as exc:
            return f"{label} probe failed: {type(exc).__name__}"
        observed = output.strip().lower()
        if returncode != 0 or observed != expected.lower():
            return (
                f"{label} does not match clean-base authority: "
                f"returncode={returncode}"
            )
    return ""


def _expected_breach_test_delta(parameters: dict[str, Any]) -> int:
    if not parameters.get("breach_observations"):
        return 0
    raw_ids = parameters.get("breach_attack_ids")
    if not isinstance(raw_ids, (list, tuple)):
        return 0
    return len({attack_id for attack_id in raw_ids if isinstance(attack_id, str)})


def _outcome_values(outcome: TestOutcome) -> dict[str, float]:
    values = {
        key: float(value)
        for key, value in outcome.summary
    }
    values["dev_verify_structurally_valid"] = float(
        outcome.structurally_valid
    )
    values["dev_verify_failure_set_complete"] = float(
        outcome.failure_set_complete
    )
    if outcome.tests_run is not None:
        values["dev_verify_tests_run"] = float(outcome.tests_run)
    return values


def _repair_failure_set_payload(
    *,
    effective_rc: int,
    values: dict[str, float],
    candidate: TestOutcome,
    command: str,
    declared_reference: dict[str, object] | None,
) -> dict[str, object] | None:
    """Emit progress evidence only for one complete declared-file failure set."""

    if (
        effective_rc != 1
        or declared_reference is None
        or not candidate.structurally_valid
        or candidate.returncode != 0
        or candidate.tests_run is None
        or candidate.tests_run <= 0
        or candidate.failures
        or not candidate.failure_set_complete
    ):
        return None

    def counter(name: str, *, default: int | None = None) -> int | None:
        value = values.get(name, default)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or float(value) < 0
            or not float(value).is_integer()
        ):
            return None
        return int(value)

    broad_failed = counter("tests_failed", default=0)
    broad_errored = counter("tests_errored", default=0)
    broad_passed = counter("tests_passed")
    broad_tests_run = counter("dev_verify_tests_run")
    broad_structurally_valid = counter("dev_verify_structurally_valid")
    broad_neutral = {
        name: counter(name, default=0)
        for name in (
            "tests_skipped",
            "tests_expected_failed",
            "tests_unexpected_successes",
            "tests_deselected",
            "tests_rerun",
        )
    }
    declared_required = counter("dev_verify_declared_test_files_required")
    declared_executed = counter("dev_verify_declared_test_files_executed")
    declared_passed = counter("dev_verify_declared_test_files_passed")
    declared_failed = counter("dev_verify_declared_test_files_failed")
    declared_structural = counter(
        "dev_verify_declared_test_files_structural_failures",
    )
    if (
        None in {
            broad_failed,
            broad_errored,
            broad_passed,
            broad_tests_run,
            broad_structurally_valid,
            declared_required,
            declared_executed,
            declared_passed,
            declared_failed,
            declared_structural,
            *broad_neutral.values(),
        }
        or broad_failed != 0
        or broad_errored != 0
        or broad_passed <= 0
        or broad_tests_run != candidate.tests_run
        or broad_structurally_valid != 1
        or broad_tests_run != (
            broad_passed
            + broad_neutral["tests_skipped"]
            + broad_neutral["tests_expected_failed"]
            + broad_neutral["tests_unexpected_successes"]
        )
        or declared_structural != 0
        or declared_failed == 0
        or declared_required != declared_executed
        or declared_required != declared_passed + declared_failed
    ):
        return None
    try:
        reference = parse_accepted_verification_reference(declared_reference)
    except (TypeError, ValueError):
        return None
    if len(reference.outcomes) != declared_required:
        return None

    neutral_keys = {
        "tests_passed", "tests_failed", "tests_errored",
    }
    roster: list[dict[str, object]] = []
    failures: list[RepairFailure] = []
    observed_passed = 0
    observed_failed = 0
    accepted_path_on = _base_leftover_accepted_path_on()
    for entry in reference.outcomes:
        try:
            # The gate's own reference marks a file it judged.
            outcome = TestOutcome.from_payload(
                _reference_outcome_and_mark(entry.outcome)[0]
                if accepted_path_on else entry.outcome
            )
        except ValueError:
            return None
        summary = dict(outcome.summary)
        failed_count = (
            summary.get("tests_failed", 0)
            + summary.get("tests_errored", 0)
        )
        counted_tests = sum(
            summary.get(key, 0)
            for key in (
                "tests_passed",
                "tests_failed",
                "tests_errored",
                "tests_skipped",
                "tests_expected_failed",
                "tests_unexpected_successes",
            )
        )
        if (
            not outcome.structurally_valid
            or not outcome.failure_set_complete
            or outcome.tests_run is None
            or outcome.tests_run <= 0
            or outcome.tests_run != counted_tests
            or failed_count != len(outcome.failures)
            or (outcome.returncode == 0 and outcome.failures)
            or (outcome.returncode == 1 and not outcome.failures)
        ):
            return None
        observed_passed += int(outcome.returncode == 0)
        observed_failed += int(outcome.returncode == 1)
        roster.append({
            "command_sha256": entry.command_sha256,
            "neutral_summary": [
                [key, value]
                for key, value in outcome.summary
                if key not in neutral_keys
            ],
            "parser_kind": outcome.parser_kind,
            "path": entry.path,
            "tests_run": outcome.tests_run,
        })
        failures.extend(
            RepairFailure(
                failure_id=json.dumps(
                    [entry.path, node_id],
                    ensure_ascii=True,
                    separators=(",", ":"),
                ),
                status=status,
                fingerprint=fingerprint,
            )
            for node_id, status, fingerprint in outcome.failures
        )
    if (
        not failures
        or observed_passed != declared_passed
        or observed_failed != declared_failed
    ):
        return None
    try:
        return build_repair_failure_set(
            surface={
                "schema_version": "crucible.deepswe-repair-surface.v1",
                "broad_command_sha256": hashlib.sha256(
                    command.encode("utf-8")
                ).hexdigest(),
                "broad_neutral_counters": broad_neutral,
                "broad_parser_kind": candidate.parser_kind,
                "broad_tests_run": candidate.tests_run,
                "declared_language": reference.language,
                "declared_parser_kind": reference.parser_kind,
                "declared_roster": sorted(
                    roster,
                    key=lambda item: str(item["path"]),
                ),
                "declared_surface_sha256": (
                    reference.predecessor_surface_sha256
                ),
            },
            failures=tuple(failures),
        )
    except ValueError:
        # Progress evidence is optional. A bounded but unusually large
        # product result must preserve the real verifier failure instead of
        # crashing merely because it cannot earn an extra repair attempt.
        return None


def _comparison_values(
    comparison: BaselineComparison,
    *,
    baseline_attempted: bool,
) -> dict[str, float]:
    return {
        "dev_verify_baseline_attempted": float(baseline_attempted),
        "dev_verify_baseline_cache_hit": float(comparison.cache_hit),
        "dev_verify_baseline_passed": float(
            comparison.mode in {"baseline_match", "preexisting_only"}
        ),
        "dev_verify_baseline_unavailable": float(
            comparison.mode == "unavailable"
        ),
        "dev_verify_candidate_incomparable": float(
            comparison.mode == "incomparable"
        ),
        "dev_verify_preexisting_failures": float(
            comparison.preexisting_failures
        ),
        "dev_verify_new_failures": float(comparison.new_failures),
        "dev_verify_worsened_failures": float(
            comparison.worsened_failures
        ),
    }


def _go_tool_evidence_text(output: str) -> str:
    """Return ``output`` without the lines that are a test's own go-json output.

    A ``go test -json`` record whose ``Action`` is ``output`` and whose
    ``Test`` names a test carries what that test printed, not what the Go tool
    reported. Every other line is kept: lines outside the structured stream
    (including a failed ``go build`` step), build-output and build-fail
    records, package-level records without a test, and any line that is not a
    complete JSON object.
    """

    kept: list[str] = []
    for line in output.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("{") and '"Test"' in stripped:
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                record = None
            if (
                isinstance(record, dict)
                and record.get("Action") == "output"
                and isinstance(record.get("Test"), str)
                and record["Test"]
            ):
                continue
        kept.append(line)
    return "".join(kept)


def _candidate_infrastructure_values(
    *,
    language: str,
    process_returncode: int,
    output: str,
    parser_kind: str,
    clean_probe: bool = False,
    proven_clean_flags: frozenset[str] = frozenset(),
) -> dict[str, float]:
    """Identify failures proven runner-owned outside the candidate checkout."""

    supervisor_signature = bool(
        language in {"javascript", "typescript"}
        and process_returncode == 125
        and "crucible supervisor:" in output
        and _TS_CLEAN_SUPERVISOR_FAILURE_RE.search(output)
    )
    # Only the Go tool's own evidence counts: phrases a test printed inside
    # its own go-json output record do not prove a missing module.
    go_tool_output = _go_tool_evidence_text(output) if language == "go" else ""
    dependency_signature = bool(
        language == "go"
        and _SEALED_NETWORK_FAILURE_RE.search(go_tool_output)
        and _GO_REMOTE_DEPENDENCY_RE.search(go_tool_output)
    )
    supervisor_unavailable = supervisor_signature and (
        clean_probe
        or "dev_verify_supervisor_unavailable" in proven_clean_flags
    )
    dependency_unavailable = dependency_signature and (
        clean_probe
        or "dev_verify_dependency_unavailable" in proven_clean_flags
    )
    executable_unavailable = bool(
        process_returncode == 127
        and _CONTAINMENT_EXECUTABLE_FAILURE_RE.search(output)
    )
    parser_signature = parser_kind in {"unsupported", "ava-unsupported"}
    parser_unavailable = parser_signature and (
        clean_probe
        or "dev_verify_parser_unavailable" in proven_clean_flags
    )
    return {
        "dev_verify_supervisor_signature": float(supervisor_signature),
        "dev_verify_dependency_signature": float(dependency_signature),
        "dev_verify_parser_signature": float(parser_signature),
        "dev_verify_supervisor_unavailable": float(supervisor_unavailable),
        "dev_verify_dependency_unavailable": float(dependency_unavailable),
        "dev_verify_executable_unavailable": float(executable_unavailable),
        "dev_verify_parser_unavailable": float(parser_unavailable),
        "dev_verify_infrastructure_unavailable": float(
            supervisor_unavailable
            or dependency_unavailable
            or executable_unavailable
            or parser_unavailable
        ),
    }


def _validated_clean_infrastructure_flags(
    metadata: dict[str, Any],
    *,
    language: str,
    command: str,
) -> frozenset[str]:
    """Return only exact workflow-bound clean-probe infrastructure evidence."""

    raw = metadata.get(CLEAN_INFRASTRUCTURE_PROVENANCE_KEY)
    if not isinstance(raw, dict) or set(raw) != {
        "schema_version",
        "language",
        "command_sha256",
        "flags",
    }:
        return frozenset()
    if (
        raw.get("schema_version") != CLEAN_INFRASTRUCTURE_PROVENANCE_SCHEMA
        or raw.get("language") != language
        or raw.get("command_sha256")
        != hashlib.sha256(command.encode("utf-8")).hexdigest()
    ):
        return frozenset()
    flags = raw.get("flags")
    if (
        not isinstance(flags, dict)
        or set(flags) != set(PROVENANCE_INFRASTRUCTURE_FLAGS)
        or any(type(value) is not bool for value in flags.values())
    ):
        return frozenset()
    return frozenset(name for name, value in flags.items() if value)


def _clean_infrastructure_provenance(
    *,
    language: str,
    command: str,
    values: dict[str, float],
) -> dict[str, object]:
    """Build bounded evidence from one workflow-owned pristine probe."""

    return {
        "schema_version": CLEAN_INFRASTRUCTURE_PROVENANCE_SCHEMA,
        "language": language,
        "command_sha256": hashlib.sha256(command.encode("utf-8")).hexdigest(),
        "flags": {
            name: values.get(name) == 1.0
            for name in PROVENANCE_INFRASTRUCTURE_FLAGS
        },
    }


def _clean_probe_side(outcome: TestOutcome) -> dict[str, object]:
    """One side of a clean-probe play: its parse, counts and exact ids."""

    ids = [node_id for node_id, _status, _reason in outcome.failures]
    exact = len(ids) <= CLEAN_PROBE_PLAY_MAX_IDS and all(
        isinstance(node_id, str)
        and 0 < len(node_id) <= FAILING_TEST_ID_MAX_CHARS
        and node_id == node_id.strip()
        and all(
            ord(character) >= 0x20 and ord(character) != 0x7F
            for character in node_id
        )
        for node_id in ids
    )
    summary = dict(outcome.summary)
    record: dict[str, object] = {
        "returncode": outcome.returncode,
        "parser_kind": outcome.parser_kind,
        "structurally_valid": outcome.structurally_valid,
        "failure_set_complete": outcome.failure_set_complete,
        "tests_run": outcome.tests_run,
        "summary": {key: summary[key] for key in sorted(summary)},
        "failures_total": (
            summary.get("tests_failed", 0) + summary.get("tests_errored", 0)
        ),
        "failing_ids": ids if exact else None,
    }
    # Each failing id's top-level parent, aligned with ``failing_ids``, where
    # the parser kind's own naming records one (go-json sub-tests only); the
    # key is left out otherwise.  Only the entry check's reader reads it.
    if exact:
        parents = failure_parents(outcome.parser_kind, ids)
        if parents is not None and any(parent is not None for parent in parents):
            record["failing_parents"] = parents
    return record


def _clean_probe_play_record(
    *,
    process_returncode: int,
    candidate: TestOutcome,
    baseline: TestOutcome | None,
    comparison: BaselineComparison | None,
) -> dict[str, object]:
    """The facts of one clean-probe play the entry check compares plays by.

    ``baseline`` is the clean-base outcome the candidate was compared with,
    ``None`` when the call made no comparison with a valid clean base (the
    entry check's re-plays of the candidate side carry no clean-base
    identity, so they neither play the clean base nor use its cache).
    """

    return {
        "schema": CLEAN_PROBE_PLAY_SCHEMA,
        "process_returncode": process_returncode,
        "candidate": _clean_probe_side(candidate),
        "baseline": (
            _clean_probe_side(baseline) if baseline is not None else None
        ),
        "comparison_mode": (
            comparison.mode if comparison is not None else None
        ),
    }


def _canonical_gate_created_paths(raw: object) -> tuple[str, ...]:
    """Return an exact bindable record of gate-created paths or raise.

    A record names workspace-relative roots: sorted, unique, none below
    another, each a canonical POSIX path whose name is valid UTF-8 without
    control characters and never Git metadata.  Anything else is refused as
    a whole; the runner removes recorded paths, so it binds no approximation.
    """

    if type(raw) not in (list, tuple):
        raise ValueError("gate-created paths must be a list")
    paths = tuple(raw)
    if not paths:
        raise ValueError("gate-created paths must not be empty")
    if len(paths) > MAX_GATE_CREATED_PATHS:
        raise ValueError(
            f"gate-created paths exceed {MAX_GATE_CREATED_PATHS} entries"
        )
    total_bytes = 0
    for path in paths:
        if type(path) is not str or not path:
            raise ValueError("gate-created path must be a non-empty string")
        try:
            total_bytes += len(path.encode("utf-8"))
        except UnicodeEncodeError as exc:
            raise ValueError(
                "gate-created path name is not valid UTF-8"
            ) from exc
        pure = PurePosixPath(path)
        if (
            pure.is_absolute()
            or not pure.parts
            or pure.as_posix() != path
            or any(part in {".", ".."} for part in pure.parts)
            or any(part.casefold() == ".git" for part in pure.parts)
            or any(ord(char) < 0x20 or ord(char) == 0x7F for char in path)
        ):
            raise ValueError(f"gate-created path is not canonical: {path!r}")
    if total_bytes > MAX_GATE_CREATED_PATH_BYTES:
        raise ValueError(
            f"gate-created paths exceed {MAX_GATE_CREATED_PATH_BYTES} bytes"
        )
    if paths != tuple(sorted(set(paths))):
        raise ValueError("gate-created paths must be sorted and unique")
    recorded = frozenset(paths)
    for path in paths:
        if any(
            parent.as_posix() in recorded
            for parent in PurePosixPath(path).parents
        ):
            raise ValueError(
                f"gate-created path lies below another recorded path: {path!r}"
            )
    return paths


def gate_created_paths_evidence(
    paths: Iterable[str],
) -> dict[str, object] | None:
    """Bind the paths a gate run creates on the untouched checkout.

    Returns the evidence a later gate run accepts under
    ``GATE_CREATED_PATHS_KEY``, or ``None`` when there is nothing to bind or
    the record cannot be bound exactly (too many paths, too many bytes, or a
    name that is not canonical).  It never raises.
    """

    if isinstance(paths, (str, bytes)):
        # One name is not a record; its characters are not paths.
        return None
    try:
        canonical = _canonical_gate_created_paths(sorted(set(paths)))
    except (TypeError, ValueError):
        return None
    return {
        "schema_version": GATE_CREATED_PATHS_SCHEMA,
        "paths": list(canonical),
    }


def _validated_gate_created_paths(metadata: dict[str, Any]) -> tuple[str, ...]:
    """Return the workflow-bound gate-created paths, ``()`` when unbound."""

    if GATE_CREATED_PATHS_KEY not in metadata:
        return ()
    raw = metadata[GATE_CREATED_PATHS_KEY]
    if (
        type(raw) is not dict
        or set(raw) != {"schema_version", "paths"}
        or raw["schema_version"] != GATE_CREATED_PATHS_SCHEMA
        or type(raw["paths"]) is not list
    ):
        raise ValueError(
            f"{GATE_CREATED_PATHS_KEY} must be exact "
            f"{GATE_CREATED_PATHS_SCHEMA} evidence"
        )
    try:
        return _canonical_gate_created_paths(raw["paths"])
    except ValueError as exc:
        raise ValueError(f"{GATE_CREATED_PATHS_KEY} is malformed: {exc}") from exc


def _gate_created_path_arguments(
    paths: tuple[str, ...],
    *,
    workspace_root: str,
) -> str:
    """Render each path once, as its parent directory and its name."""

    root = PurePosixPath(workspace_root)
    words: list[str] = []
    for path in paths:
        absolute = root / PurePosixPath(path)
        words.append(shlex.quote(absolute.parent.as_posix()))
        words.append(shlex.quote(absolute.name))
    return "set -- " + " ".join(words)


def _gate_created_probe_script(
    paths: tuple[str, ...],
    *,
    workspace_root: str = _CONTAINER_WORKSPACE,
) -> str:
    """Render the read-only script that reports each path's presence.

    The script prints exactly one line per path, in order: ``present`` when
    anything (a dangling symlink included) has that name, else ``absent``.
    """

    return "\n".join((
        _gate_created_path_arguments(paths, workspace_root=workspace_root),
        'while [ "$#" -gt 0 ]; do',
        '  if [ -e "$1/$2" ] || [ -L "$1/$2" ]; then printf "present\\n";',
        '  else printf "absent\\n"; fi',
        "  shift 2",
        "done",
    ))


def _gate_created_removal_script(
    paths: tuple[str, ...],
    *,
    workspace_root: str = _CONTAINER_WORKSPACE,
) -> str:
    """Render the script that removes each recorded path that exists.

    The first pass removes nothing: it exits 44 unless the parent directory
    of every existing path resolves to itself, so no operand is reached
    through a symlink.  The second pass prints exactly one line per path, in
    order: ``absent``, or ``removed`` after ``rm -rf`` on that one name (a
    symlink operand is unlinked, never followed) left nothing behind.
    """

    return "\n".join((
        _gate_created_path_arguments(paths, workspace_root=workspace_root),
        "check() {",
        '  if [ -e "$1/$2" ] || [ -L "$1/$2" ]; then',
        '    resolved=$(readlink -f "$1") || exit 42',
        '    [ "$resolved" = "$1" ] || exit 44',
        "  fi",
        "}",
        "remove() {",
        '  if [ ! -e "$1/$2" ] && [ ! -L "$1/$2" ]; then',
        '    printf "absent\\n"; return 0',
        "  fi",
        '  rm -rf -- "$1/$2" || exit 45',
        '  if [ -e "$1/$2" ] || [ -L "$1/$2" ]; then exit 46; fi',
        '  printf "removed\\n"',
        "}",
        "each() {",
        "  action=$1; shift",
        '  while [ "$#" -gt 0 ]; do "$action" "$1" "$2"; shift 2; done',
        "}",
        'each check "$@"',
        'each remove "$@"',
    ))


def _gate_created_path_states(
    container_id: str,
    script: str,
    paths: tuple[str, ...],
    *,
    states: frozenset[str],
    action: str,
    timeout: float,
    deadline: _RunnerDeadline | None,
    profile: ContainerExecProfile | None = None,
) -> tuple[str, ...]:
    """Run one gate-created-path script and read its exact line protocol."""

    rc, stdout, stderr = _run_docker_exec(
        container_id,
        script,
        timeout=timeout,
        deadline=deadline,
        **_profile_option(profile),
    )
    observed = tuple(stdout.splitlines())
    if (
        rc != 0
        or len(observed) != len(paths)
        or any(state not in states for state in observed)
    ):
        raise ValueError(
            f"gate-created path {action} failed: rc={rc}, "
            f"lines={len(observed)}/{len(paths)}, stderr={stderr[-500:]!r}"
        )
    return observed


def _absent_gate_created_paths(
    container_id: str,
    paths: tuple[str, ...],
    *,
    deadline: _RunnerDeadline | None = None,
    workspace_root: str = _CONTAINER_WORKSPACE,
    profile: ContainerExecProfile | None = None,
) -> tuple[str, ...]:
    """Return the recorded paths that do not exist in the checkout now."""

    states = _gate_created_path_states(
        container_id,
        _gate_created_probe_script(paths, workspace_root=workspace_root),
        paths,
        states=frozenset({"present", "absent"}),
        action="probe",
        timeout=30,
        deadline=deadline,
        **_profile_option(profile),
    )
    return tuple(
        path
        for path, state in zip(paths, states, strict=True)
        if state == "absent"
    )


def _remove_gate_created_paths(
    container_id: str,
    paths: tuple[str, ...],
    *,
    deadline: _RunnerDeadline | None = None,
    workspace_root: str = _CONTAINER_WORKSPACE,
    profile: ContainerExecProfile | None = None,
) -> int:
    """Remove the given recorded paths and return how many existed.

    The caller passes only paths that were absent before its own commands
    ran.  That makes each one found here the residue of those commands, on
    one condition: nothing but this runner's commands writes the checkout
    between the probe and this removal.  DeepSWE runs one task serially and
    the gate holds the build lock, so the condition holds; a concurrent
    writer on the same checkout would have a file deleted whenever it landed
    on a recorded path.
    """

    states = _gate_created_path_states(
        container_id,
        _gate_created_removal_script(paths, workspace_root=workspace_root),
        paths,
        states=frozenset({"removed", "absent"}),
        action="removal",
        timeout=120,
        deadline=deadline,
        **_profile_option(profile),
    )
    return sum(state == "removed" for state in states)


# The gate output's note on a declared file the clean base left unjudged; it
# is the retry feedback's wording too, so it names the clean base.
_CLEAN_BASE_UNAVAILABLE_NOTE = (
    "the clean base (the unchanged checkout, not your change) gave no usable "
    "play of this file; nothing about your change was judged on this file "
    "and no retry can change it"
)
# The clean-base counts of the declared-file probes, in output order.  Each
# appears in the values only when it is above zero.
_CLEAN_BASE_COUNT_KEYS = (
    "dev_verify_declared_test_baseline_files_unusable",
    "dev_verify_declared_test_baseline_second_plays",
    "dev_verify_declared_test_baseline_second_plays_valid",
    "dev_verify_declared_test_baseline_second_plays_skipped_deadline",
    "dev_verify_declared_test_baseline_floor_judged",
    "dev_verify_declared_test_baseline_files_unavailable",
)


class _CleanBaseRecord(Protocol):
    """The typed record of a declared file whose clean-base play was unusable."""

    def line(self) -> str: ...


class _DeclaredBaseUnavailable(Exception):
    """A clean-base fact about one declared file: nothing about the
    candidate was judged on it, and no model retry can change it.

    Deliberately not a ``ValueError``: the per-file handler that books a
    runner error against the candidate must never catch it.  ``record`` and
    ``counts`` (a ``_CLEAN_BASE_COUNT_KEYS`` key to its increment) carry
    what was observed before the raise, so the booking writes them on every
    raising path.
    """

    def __init__(
        self,
        kind: str,
        reason: str,
        *,
        record: _CleanBaseRecord | None = None,
        counts: dict[str, int] | None = None,
    ) -> None:
        super().__init__(reason)
        self.kind = kind
        self.reason = reason
        self.record = record
        self.counts = dict(counts or {})


# The exec supervisor's verdicts, named in the clean-base record.  A verdict
# alone never makes a play invalid: validity comes from the parse.
_CLEAN_BASE_VERDICT_BY_RC = {
    125: "supervisor_descendants",
    124: "supervisor_timeout",
    120: "child_signal",
    123: "child_large_status",
    126: "supervisor_failure",
}


def _clean_base_verdict_class(process_rc: int, outcome: TestOutcome) -> str:
    """Name what made one clean-base play of a declared file (in)valid."""

    if outcome.structurally_valid:
        return "valid"
    if process_rc in _CLEAN_BASE_VERDICT_BY_RC:
        return _CLEAN_BASE_VERDICT_BY_RC[process_rc]
    if outcome.tests_run is None:
        return "no_summary"
    return "inconsistent_status"


@dataclasses.dataclass(frozen=True)
class _CleanBasePlay:
    """One produced clean-base play of a declared file."""

    process_rc: int
    outcome: TestOutcome
    seconds: float
    # The gate's deadline, not the command's own cap, ended the play.
    cut_off: bool
    # The supervisor's census, on the base-leftover rule's plays only.
    census: CensusSink | None = None


@dataclasses.dataclass(frozen=True)
class _CleanBaseUnusable:
    """The typed record of a declared file whose first clean-base play was
    invalid: both plays, the floor used, and how the file was judged."""

    path: str
    first_play: str
    first_process_rc: int
    first_tests_run: int | None
    second_play: str
    second_process_rc: int | None
    second_tests_run: int | None
    floor: CleanBaseFloor | None
    judged: str
    unavailable_kind: str = ""

    def line(self) -> str:
        def number(value: int | None) -> str:
            return "none" if value is None else str(value)

        floor_non_passing = (
            ",".join(f"{key}:{count}" for key, count in self.floor.non_passing)
            if self.floor is not None else "none"
        )
        return (
            f"path={self.path} clean_base=unusable "
            f"first_play={self.first_play} "
            f"first_rc={self.first_process_rc} "
            f"first_tests_run={number(self.first_tests_run)} "
            f"second_play={self.second_play} "
            f"second_rc={number(self.second_process_rc)} "
            f"second_tests_run={number(self.second_tests_run)} "
            "floor_tests_run="
            f"{number(self.floor.tests_run if self.floor else None)} "
            f"floor_non_passing={floor_non_passing} "
            f"judged={self.judged} "
            f"unavailable_kind={self.unavailable_kind or 'none'}"
        )


_CLEAN_BASE_SECOND_PLAY_NOTE = (
    "the clean base's first play of this file (the unchanged checkout, not "
    "your change) was invalid; its second play was valid and your play was "
    "compared with it as usual"
)


def _clean_base_floor_note(
    record: _CleanBaseUnusable,
    candidate: TestOutcome,
) -> str:
    """Word the retry feedback of a file judged against the floor."""

    floor = record.floor
    assert floor is not None
    if record.second_play == "skipped_deadline":
        plays = (
            "the clean base's play of this file (the unchanged checkout, not "
            "your change) was invalid and the gate's deadline left no time "
            "for a second play"
        )
        parsed_by = "it"
    else:
        plays = (
            "both plays of this file on the clean base (the unchanged "
            "checkout, not your change) were invalid"
        )
        parsed_by = "they"
    judged = (
        f"{plays}, so your play was judged against the counts {parsed_by} "
        "parsed: "
    )
    tests_run = candidate.tests_run or 0
    if candidate.parser_kind != floor.parser_kind:
        return (
            judged + f"your play's output was read as {candidate.parser_kind}, "
            f"not as the clean base's {floor.parser_kind}"
        )
    if tests_run < floor.tests_run:
        return (
            judged + f"your play ran {tests_run} tests, fewer than the "
            f"{floor.tests_run} the clean base's plays ran; keep the file's "
            "existing tests"
        )
    summary = dict(candidate.summary)
    for key, bound in floor.non_passing:
        if summary.get(key, 0) > bound:
            return (
                judged + f"your play has {summary.get(key, 0)} {key}, more "
                f"than the {bound} of the clean base's plays; do not skip or "
                "deselect the file's existing tests"
            )
    if candidate.returncode != 0:
        return (
            judged + "your play of this file has failing tests, and no "
            "failure is forgiven without a valid clean-base play; fix them"
        )
    return (
        f"{plays}; your play was judged alone: it ran {tests_run} tests with "
        f"no failure, at least the {floor.tests_run} the clean base's plays "
        "ran, and no more skipped or non-passing tests than they had"
    )


def _judge_after_invalid_clean_base(
    test_file: str,
    *,
    command: str,
    candidate_outcome: TestOutcome,
    identity: dict[str, str],
    cache_key: str,
    producer: Callable[[], TestOutcome | None],
    plays: list[_CleanBasePlay],
    residue_errors: list[str],
    baseline: dict[str, str],
    language: str,
    parser_kind: str,
    metadata: dict[str, Any],
    parameters: dict[str, Any],
    deadline: _RunnerDeadline | None,
) -> tuple[BaselineComparison, _CleanBaseUnusable, dict[str, int], int]:
    """Judge a declared file whose first clean-base play was invalid.

    The clean base is played once more when the remaining deadline covers
    twice the first play's wall time.  A valid second play gives the normal
    comparison.  Otherwise the candidate's valid play is judged against the
    floor of the invalid plays' parsed counts, and only while the focused
    command derived on the clean base is the command played.  Returns the
    comparison, the record, the count increments and the second play's
    cache hits; raises ``_DeclaredBaseUnavailable`` (with the record and the
    counts) when no usable judgment exists.  The deadline is asked after
    each play and before the floor judgment, so a gate whose deadline ran
    out ends as a timeout, never as this file's evidence.
    """

    first = plays[-1]
    counts = {"dev_verify_declared_test_baseline_files_unusable": 1}
    second: _CleanBasePlay | None = None
    second_play = "skipped_deadline"
    second_tests_run: int | None = None
    floor: CleanBaseFloor | None = None

    def record(judged: str, unavailable_kind: str = "") -> _CleanBaseUnusable:
        return _CleanBaseUnusable(
            path=test_file,
            first_play=_clean_base_verdict_class(
                first.process_rc, first.outcome,
            ),
            first_process_rc=first.process_rc,
            first_tests_run=first.outcome.tests_run,
            second_play=second_play,
            second_process_rc=(
                second.process_rc if second is not None else None
            ),
            second_tests_run=second_tests_run,
            floor=floor,
            judged=judged,
            unavailable_kind=unavailable_kind,
        )

    def unavailable(kind: str, reason: str) -> _DeclaredBaseUnavailable:
        return _DeclaredBaseUnavailable(
            kind,
            reason,
            record=record("unavailable", kind),
            counts=counts,
        )

    left = deadline.remaining() if deadline is not None else None
    second_hits = 0
    if left is None or left >= 2.0 * first.seconds:
        counts["dev_verify_declared_test_baseline_second_plays"] = 1
        residue_before = len(residue_errors)
        plays_before = len(plays)
        (
            second_outcome,
            second_hit,
            _second_key,
            second_error,
        ) = cached_baseline_outcome(identity, producer)
        second_hits = int(second_hit)
        if len(residue_errors) > residue_before:
            # Residue keeps its own path: the whole probe ends unavailable.
            raise ValueError(
                second_error or "focused clean-base outcome is invalid"
            )
        if deadline is not None:
            deadline.remaining()
        if len(plays) > plays_before:
            second = plays[-1]
        if second_outcome is None:
            second_play = "cache_unavailable"
            raise unavailable(
                "cache",
                second_error or "clean-base runner did not produce an outcome",
            )
        second_tests_run = second_outcome.tests_run
        if second_outcome.structurally_valid:
            second_play = "valid"
            counts["dev_verify_declared_test_baseline_second_plays_valid"] = 1
            comparison = compare_outcomes(
                candidate_outcome,
                second_outcome,
                expected_extra_tests=0,
                cache_hit=second_hit,
                cache_key=cache_key,
            )
            return (
                comparison,
                record("second_play_comparison"),
                counts,
                second_hits,
            )
        if second_hit or second is None or second.outcome is not second_outcome:
            second_play = "cache_unavailable"
            raise unavailable(
                "cache",
                "invalid clean-base outcome was not produced by this play",
            )
        second_play = _clean_base_verdict_class(
            second.process_rc, second.outcome,
        )
    else:
        counts[
            "dev_verify_declared_test_baseline_second_plays_skipped_deadline"
        ] = 1
    used = [first] if second is None else [first, second]
    if any(play.cut_off for play in used):
        raise unavailable(
            "deadline",
            "a clean-base play of this file was cut off by the gate's "
            "deadline",
        )
    floor = clean_base_floor(play.outcome for play in used)
    if floor is None:
        raise unavailable(
            "no_base_count",
            "the clean base's plays of this file parsed no test count",
        )
    # The command the candidate's checkout shaped (a JavaScript or Rust
    # work directory) must be the command the clean base derives itself.
    try:
        base_command = _declared_test_probe_command(
            baseline["baseline_container_id"],
            test_file,
            language=language,
            parser_kind=parser_kind,
            metadata=metadata,
            parameters=parameters,
            baseline_container_id=baseline["baseline_container_id"],
            deadline=deadline,
        )
    except (OSError, ValueError) as exc:
        raise unavailable(
            "base_command_differs",
            f"the clean base could not derive the focused command: {exc}",
        ) from exc
    if base_command != command:
        raise unavailable(
            "base_command_differs",
            "the focused command derived on the clean base differs from the "
            "command played",
        )
    if deadline is not None:
        deadline.remaining()
    counts["dev_verify_declared_test_baseline_floor_judged"] = 1
    return (
        compare_to_clean_base_floor(
            candidate_outcome, floor, cache_key=cache_key,
        ),
        record("candidate_against_floor"),
        counts,
        second_hits,
    )


# The base-leftover rule: a candidate's play of a declared file that exists
# at the clean base, ended under the supervisor's own leftover verdict, is
# judged on its results against the clean base's floor when the supervisor's
# census and both clean-base plays of this gate bound what it left.  With it
# off no census is asked for and every play keeps the path it had before the
# rule.  It was switched on after a model-free replay of kept plays in the
# real container: every measured play read no live leftover in every repeat,
# also under added load, and each injected case (a live leftover, a count
# above the base's, a nonzero or signalled foreground, a missing or corrupt
# census) was refused.  The deadline verdict and its time were unchanged
# with the census on, and the real-container tests of the census pass.
_BASE_LEFTOVER_RULE_ENABLED = True
# The rule on the accepted-predecessor path: a later tier's play of a file
# whose reference entry was judged under the rule (and carries the mark
# below) is judged under the same conditions, with two fresh clean-base
# plays in its own gate, and must also meet the comparison with the judged
# predecessor.  Active only while the rule is on too.  It was switched on
# after its own model-free replay of kept plays in the real container.
# With it off no mark is written and no reference entry is read
# differently.
_BASE_LEFTOVER_ACCEPTED_PATH_ENABLED = True
# The supervisor's own leftover verdict (its EXIT_DESCENDANTS).
_SUPERVISOR_LEFTOVER_RC = 125
_BASE_LEFTOVER_MODE = "clean_base_leftover_floor_match"
_BASE_LEFTOVER_GUARANTEE = "no_live_leftover_and_no_more_leftovers_than_the_clean_base"
_BASE_LEFTOVER_RESIDUAL = "an_exited_leftover_of_the_candidates_own_within_that_count"
# Every way the rule's conditions can fail, in output order; each has its
# own count.  None is a clean-base unavailability: the play stays the
# candidate's, as before the rule.
_BASE_LEFTOVER_REFUSALS = (
    "base_path_state_error",
    "census_missing",
    "census_malformed",
    "verdict_not_attested",
    "foreground_late",
    "foreground_signal",
    "foreground_exit_nonzero",
    "live_leftover",
    "parse_incomplete",
    "deadline_insufficient",
    "base_cache_unavailable",
    "base_valid",
    "base_not_produced",
    "base_verdict_other",
    "base_no_count",
    "base_cut_off",
    "base_census_missing",
    "base_live_leftover",
    "base_second_play_skipped_deadline",
    "base_command_differs",
    "leftovers_above_base",
    "floor_not_met",
    # The accepted path only: the play met the clean base's bounds but not
    # the comparison with the judged predecessor.
    "accepted_not_met",
)
_BASE_LEFTOVER_COUNT_KEYS = (
    "dev_verify_declared_test_base_leftover_plays",
    "dev_verify_declared_test_base_leftover_judged",
    "dev_verify_declared_test_base_leftover_refused",
    "dev_verify_declared_test_base_leftover_base_plays",
    "dev_verify_declared_test_base_leftover_accepted_plays",
    *(
        f"dev_verify_declared_test_base_leftover_refused_{reason}"
        for reason in _BASE_LEFTOVER_REFUSALS
    ),
)
_BASE_LEFTOVER_JUDGED_NOTE = (
    "your play of this file left processes behind, but none still running "
    "and no more than the clean base's own plays of this file leave (the "
    "unchanged checkout, not your change); it was judged on its results "
    "against the counts the clean base's plays parsed"
)
_BASE_LEFTOVER_OWN_NOTE = (
    "your play of this file left processes the clean base's own plays of "
    "this file do not leave (one still running, or more of them); end the "
    "processes your tests or code start"
)
_BASE_LEFTOVER_BASE_VALID_NOTE = (
    "the clean base's play of this file (the unchanged checkout, not your "
    "change) left nothing behind, so the processes your play left are your "
    "change's; end them"
)
_BASE_LEFTOVER_REFUSED_NOTE = (
    "the processes your play of this file left could not be shown to be no "
    "more than the clean base's own plays of this file leave; the play counts "
    "as invalid, as before"
)
_BASE_LEFTOVER_ACCEPTED_NOT_MET_NOTE = (
    "your play of this file met the clean base's bounds but ran fewer tests, "
    "or had more non-passing tests, than the version accepted in an earlier "
    "tier; keep that version's tests"
)
# The accepted path's status for a play judged there.
_BASE_LEFTOVER_ACCEPTED_MODE = "accepted_base_leftover_match"
# The one optional key a reference entry's outcome carries when its play was
# judged under the rule with the accepted path on; its only value is the
# rule's mode.  Stripped before the strict outcome decoder.
_BASE_LEFTOVER_REFERENCE_MARK_KEY = "judged_under"


def _base_leftover_accepted_path_on() -> bool:
    """Whether the rule's accepted-path extension is active (both switches)."""

    return _BASE_LEFTOVER_RULE_ENABLED and _BASE_LEFTOVER_ACCEPTED_PATH_ENABLED


def _reference_outcome_and_mark(
    raw: dict[str, object],
) -> tuple[dict[str, object], bool]:
    """Split a reference entry's outcome payload into its bytes and its mark.

    Without the mark key the same object comes back unmarked.  With it, the
    value must be exactly the rule's mode; the copy without the key comes
    back marked.  Anything else raises ``ValueError``.
    """

    if _BASE_LEFTOVER_REFERENCE_MARK_KEY not in raw:
        return raw, False
    mark = raw[_BASE_LEFTOVER_REFERENCE_MARK_KEY]
    if type(mark) is not str or mark != _BASE_LEFTOVER_MODE:
        raise ValueError("accepted verification outcome mark is invalid")
    return {
        key: value for key, value in raw.items()
        if key != _BASE_LEFTOVER_REFERENCE_MARK_KEY
    }, True


def _base_leftover_reference_payload(outcome: TestOutcome) -> dict[str, object]:
    """The reference payload of a play judged under the rule."""

    payload = outcome.to_payload()
    if _base_leftover_accepted_path_on():
        payload[_BASE_LEFTOVER_REFERENCE_MARK_KEY] = _BASE_LEFTOVER_MODE
    return payload


@dataclasses.dataclass(frozen=True)
class _BaseLeftoverPlay:
    """One clean-base play the base-leftover rule made."""

    verdict: str
    process_rc: int
    tests_run: int | None
    leftovers: int | None
    live: bool | None


@dataclasses.dataclass(frozen=True)
class _BaseLeftoverRecord:
    """The typed record of one base-leftover judgment or refusal.

    Counts and verdict names only: no process name, command line or output.
    """

    path: str
    result: str
    refusal: str
    census: str
    foreground: str
    leftovers: int | None
    live: bool | None
    base: tuple[_BaseLeftoverPlay, ...]
    floor: CleanBaseFloor | None
    comparison: str
    # A play of a judged file in a later tier, on the accepted path.
    accepted_path: bool = False

    def line(self) -> str:
        def number(value: int | bool | None) -> str:
            return "none" if value is None else str(int(value))

        def play(index: int) -> str:
            if index >= len(self.base):
                return (
                    f"base_{('first', 'second')[index]}=none "
                    f"base_{('first', 'second')[index]}_leftovers=none "
                    f"base_{('first', 'second')[index]}_live=none"
                )
            item = self.base[index]
            name = ("first", "second")[index]
            return (
                f"base_{name}={item.verdict}:{item.process_rc}:"
                f"{number(item.tests_run)} "
                f"base_{name}_leftovers={number(item.leftovers)} "
                f"base_{name}_live={number(item.live)}"
            )

        floor_non_passing = (
            ",".join(f"{key}:{count}" for key, count in self.floor.non_passing)
            if self.floor is not None else "none"
        )
        return (
            f"path={self.path} base_leftovers={self.result} "
            f"refusal={self.refusal} census={self.census} "
            f"foreground={self.foreground} "
            f"leftovers={number(self.leftovers)} live={number(self.live)} "
            f"{play(0)} {play(1)} "
            "floor_tests_run="
            f"{number(self.floor.tests_run if self.floor else None)} "
            f"floor_non_passing={floor_non_passing} "
            f"comparison={self.comparison} "
            f"guarantee={_BASE_LEFTOVER_GUARANTEE} "
            f"residual={_BASE_LEFTOVER_RESIDUAL}"
            + (" path_kind=accepted" if self.accepted_path else "")
        )

    def note(self) -> str:
        if self.result == "judged":
            return _BASE_LEFTOVER_JUDGED_NOTE
        if self.refusal == "accepted_not_met":
            return _BASE_LEFTOVER_ACCEPTED_NOT_MET_NOTE
        if self.refusal in {"live_leftover", "leftovers_above_base"}:
            return _BASE_LEFTOVER_OWN_NOTE
        if self.refusal == "base_valid":
            return _BASE_LEFTOVER_BASE_VALID_NOTE
        return _BASE_LEFTOVER_REFUSED_NOTE

    def counts(self) -> dict[str, int]:
        counts = {
            "dev_verify_declared_test_base_leftover_plays": 1,
            "dev_verify_declared_test_base_leftover_base_plays": len(self.base),
        }
        if self.accepted_path:
            counts["dev_verify_declared_test_base_leftover_accepted_plays"] = 1
        if self.result == "judged":
            counts["dev_verify_declared_test_base_leftover_judged"] = 1
        else:
            counts["dev_verify_declared_test_base_leftover_refused"] = 1
            counts[
                f"dev_verify_declared_test_base_leftover_refused_{self.refusal}"
            ] = 1
        return counts


def _deadline_left(deadline: _RunnerDeadline | None) -> float | None:
    """The seconds left before the gate's deadline, never raising."""

    if deadline is None:
        return None
    return deadline.expires_at - time.monotonic()


def _produce_census_base_play(
    *,
    baseline: dict[str, str],
    command: str,
    language: str,
    parser_kind: str,
    gate_created_paths: tuple[str, ...],
    deadline: _RunnerDeadline | None,
    residue_errors: list[str],
    produced: list[_CleanBasePlay],
) -> TestOutcome | None:
    """Play the file once on the clean base under the supervisor's census.

    The base-leftover rule's own producer: the clean-base play, its residue
    check and its parse as the clean-base branch does them, with the census
    asked for on the play alone.
    """

    play_start = time.monotonic()
    deadline_bounded = (
        deadline is not None
        and deadline.expires_at - play_start < float(_DEV_VERIFY_TIMEOUT_SEC)
    )
    with supervisor_census() as sink:
        baseline_rc, baseline_stdout, baseline_stderr = _run_started_docker_exec(
            baseline["baseline_container_id"],
            command,
            deadline=deadline,
        )
    residue_error = _baseline_gate_residue_error(
        baseline,
        gate_created_paths,
        deadline=deadline,
    )
    if residue_error:
        residue_errors.append(residue_error)
        return _invalid_baseline_outcome(parser_kind, residue_error)
    parsed = _parse_declared_probe_outcome(
        command,
        language=language,
        parser_kind=parser_kind,
        actual_returncode=baseline_rc,
        stdout=baseline_stdout,
        stderr=baseline_stderr,
    )
    produced.append(_CleanBasePlay(
        process_rc=baseline_rc,
        outcome=parsed,
        seconds=time.monotonic() - play_start,
        cut_off=deadline_bounded and baseline_rc == 124,
        census=sink,
    ))
    return parsed


def _judge_candidate_on_base_leftovers(
    test_file: str,
    *,
    command: str,
    stdout: str,
    stderr: str,
    candidate_sink: CensusSink,
    candidate_seconds: float,
    baseline: dict[str, str],
    language: str,
    parser_kind: str,
    metadata: dict[str, Any],
    parameters: dict[str, Any],
    gate_created_paths: tuple[str, ...],
    deadline: _RunnerDeadline | None,
    residue_errors: list[str],
) -> tuple[BaselineComparison | None, _BaseLeftoverRecord | None, TestOutcome | None]:
    """Judge a candidate's leftover-verdict play of a declared file.

    Returns ``(comparison, record, judged_outcome)``.  A file absent at the
    clean base returns ``(None, None, None)``: today's path, no record.  Every
    unmet condition returns ``(None, record, None)``: the play fails as
    before, with the refusal recorded.  Only when every condition holds is
    the comparison a pass and the outcome, re-parsed under the supervisor's
    attested status 0, returned for the file's reference.  Residue raises
    ``ValueError`` as the clean-base branch does; the deadline and a command
    that never started propagate.
    """

    census = candidate_sink.census
    base: list[_BaseLeftoverPlay] = []
    floor: CleanBaseFloor | None = None

    def refuse(
        refusal: str, comparison: str = "none",
    ) -> tuple[None, _BaseLeftoverRecord, None]:
        return None, record("refused", refusal, comparison), None

    def record(
        result: str, refusal: str, comparison: str,
    ) -> _BaseLeftoverRecord:
        if census is None:
            foreground = "none"
        elif census.foreground == "late":
            foreground = "late"
        else:
            foreground = f"{census.foreground}:{census.foreground_code}"
        return _BaseLeftoverRecord(
            path=test_file,
            result=result,
            refusal=refusal,
            census=candidate_sink.status,
            foreground=foreground,
            leftovers=census.leftovers if census is not None else None,
            live=census.live if census is not None else None,
            base=tuple(base),
            floor=floor,
            comparison=comparison,
        )

    try:
        base_state = _declared_container_path_state(
            baseline["baseline_container_id"], test_file, deadline=deadline,
        )
    except (OSError, ValueError):
        return refuse("base_path_state_error")
    if base_state != "safe":
        return None, None, None
    if census is None or candidate_sink.status != "recorded":
        return refuse({
            "malformed": "census_malformed",
            "not_leftover_verdict": "verdict_not_attested",
        }.get(candidate_sink.status, "census_missing"))
    if census.foreground == "late":
        return refuse("foreground_late")
    if census.foreground == "signal":
        return refuse("foreground_signal")
    if census.foreground_code != 0:
        return refuse("foreground_exit_nonzero")
    if census.live:
        return refuse("live_leftover")
    # The supervisor attested a normal exit at status 0: parse the play's
    # output under that status, by the same validity rule as every play.
    reparsed = _parse_declared_probe_outcome(
        command,
        language=language,
        parser_kind=parser_kind,
        actual_returncode=0,
        stdout=stdout,
        stderr=stderr,
    )
    if not (
        reparsed.structurally_valid
        and reparsed.returncode == 0
        and reparsed.tests_run
    ):
        return refuse("parse_incomplete")
    left = _deadline_left(deadline)
    if left is not None and left < 2.0 * candidate_seconds:
        return refuse("deadline_insufficient")
    identity = baseline_identity(
        image_digest=baseline["image_digest"],
        base_commit=baseline["base_commit"],
        command=command,
        language=language,
        parser_hint=parser_kind,
    )
    produced: list[_CleanBasePlay] = []

    def producer() -> TestOutcome | None:
        return _produce_census_base_play(
            baseline=baseline,
            command=command,
            language=language,
            parser_kind=parser_kind,
            gate_created_paths=gate_created_paths,
            deadline=deadline,
            residue_errors=residue_errors,
            produced=produced,
        )

    plays: list[_CleanBasePlay] = []
    cache_key = ""
    for ordinal in range(2):
        if ordinal == 1:
            left = _deadline_left(deadline)
            if left is not None and left < 2.0 * plays[0].seconds:
                return refuse("base_second_play_skipped_deadline")
        residue_before = len(residue_errors)
        produced_before = len(produced)
        outcome, cache_hit, cache_key, cache_error = cached_baseline_outcome(
            identity, producer,
        )
        if len(residue_errors) > residue_before:
            # Residue keeps its own path: the whole probe ends unavailable.
            raise ValueError(cache_error or "focused clean-base outcome is invalid")
        play = produced[-1] if len(produced) > produced_before else None
        if play is not None:
            play_census = play.census.census if play.census is not None else None
            base.append(_BaseLeftoverPlay(
                verdict=_clean_base_verdict_class(play.process_rc, play.outcome),
                process_rc=play.process_rc,
                tests_run=play.outcome.tests_run,
                leftovers=(
                    play_census.leftovers if play_census is not None else None
                ),
                live=play_census.live if play_census is not None else None,
            ))
        if outcome is None:
            return refuse("base_cache_unavailable")
        if outcome.structurally_valid:
            return refuse("base_valid")
        if cache_hit or play is None or play.outcome is not outcome:
            return refuse("base_not_produced")
        if play.cut_off:
            return refuse("base_cut_off")
        if play.process_rc != _SUPERVISOR_LEFTOVER_RC:
            return refuse("base_verdict_other")
        if outcome.tests_run is None:
            return refuse("base_no_count")
        if (
            play.census is None
            or play.census.status != "recorded"
            or play.census.census is None
        ):
            return refuse("base_census_missing")
        if play.census.census.live:
            return refuse("base_live_leftover")
        plays.append(play)
    # The command the candidate's checkout shaped must be the command the
    # clean base derives itself.
    try:
        base_command = _declared_test_probe_command(
            baseline["baseline_container_id"],
            test_file,
            language=language,
            parser_kind=parser_kind,
            metadata=metadata,
            parameters=parameters,
            baseline_container_id=baseline["baseline_container_id"],
            deadline=deadline,
        )
    except (OSError, ValueError):
        return refuse("base_command_differs")
    if base_command != command:
        return refuse("base_command_differs")
    floor = clean_base_floor(play.outcome for play in plays)
    if floor is None:
        return refuse("base_no_count")
    refusal = check_leftovers_against_base(
        census.leftovers,
        census.live,
        [
            (play.census.census.leftovers, play.census.census.live)
            for play in plays
            if play.census is not None and play.census.census is not None
        ],
    )
    if refusal != "none":
        return refuse(refusal)
    comparison = compare_to_clean_base_floor(
        reparsed, floor, cache_key=cache_key,
    )
    if comparison.effective_returncode != 0:
        return refuse("floor_not_met", comparison.mode)
    judged = dataclasses.replace(
        comparison,
        mode=_BASE_LEFTOVER_MODE,
        reason=(
            "the play left no live process and no more already-exited "
            "processes than the clean base's own plays of this file leave; "
            "judged on its results against the clean base's counts"
        ),
    )
    return judged, record("judged", "none", _BASE_LEFTOVER_MODE), reparsed


def _judge_accepted_play_on_base_leftovers(
    test_file: str,
    *,
    accepted_outcome: TestOutcome,
    today: BaselineComparison,
    **judge: Any,
) -> tuple[BaselineComparison, _BaseLeftoverRecord | None, TestOutcome | None]:
    """Judge a later tier's leftover-verdict play of a judged file.

    The rule's own judgment, unchanged, with fresh clean-base plays of this
    gate; a judged play must then also meet today's comparison with the
    judged predecessor.  Returns ``(comparison, record, judged_outcome)``:
    every refusal keeps ``today`` and returns no outcome; a file absent at
    the clean base returns ``(today, None, None)``.
    """

    _judged, record, judged_outcome = _judge_candidate_on_base_leftovers(
        test_file, **judge,
    )
    if record is None:
        return today, None, None
    record = dataclasses.replace(record, accepted_path=True)
    if judged_outcome is None:
        return today, record, None
    against_predecessor = compare_outcomes(
        judged_outcome, accepted_outcome, expected_extra_tests=0,
    )
    if against_predecessor.effective_returncode != 0:
        return today, dataclasses.replace(
            record,
            result="refused",
            refusal="accepted_not_met",
            comparison=against_predecessor.mode,
        ), None
    return dataclasses.replace(
        against_predecessor,
        mode=_BASE_LEFTOVER_ACCEPTED_MODE,
        reason=(
            "the play left no live process and no more already-exited "
            "processes than the clean base's own plays of this file leave, "
            "and its results meet the version accepted in an earlier tier"
        ),
    ), record, judged_outcome


def _invalid_baseline_outcome(parser_kind: str, reason: str) -> TestOutcome:
    """Build the clean-base outcome that makes a comparison unavailable."""

    return TestOutcome(
        parser_kind=parser_kind,
        returncode=2,
        tests_run=None,
        summary=(),
        failures=(),
        failure_set_complete=False,
        output_sha256="0" * 64,
        structural_error=reason,
    )


def _baseline_gate_residue_error(
    baseline: dict[str, str],
    gate_created_paths: tuple[str, ...],
    *,
    deadline: _RunnerDeadline | None,
) -> str:
    """Remove what one baseline command created in the clean-base checkout.

    The clean-base probe shows that checkout without untracked paths before
    the baseline commands of an invocation and each test command among them
    is followed by this removal (the lib0 export check, which only imports
    one file, is not), so every recorded path found there was created by the
    command that just ran.  Without it the next clean-base probe would find
    the checkout dirty and end the gate unavailable.
    """

    if not gate_created_paths:
        return ""
    try:
        _remove_gate_created_paths(
            baseline["baseline_container_id"],
            gate_created_paths,
            deadline=deadline,
        )
    except (OSError, ValueError) as exc:
        return f"clean-base checkout was not restored after its command: {exc}"
    return ""


def _diagnostic_output(
    combined: str,
    candidate: TestOutcome,
    comparison: BaselineComparison | None,
) -> str:
    lines = [
        "[crucible dev-verify outcome]",
        f"parser={candidate.parser_kind}",
        f"structurally_valid={str(candidate.structurally_valid).lower()}",
        f"structural_error={candidate.structural_error}",
    ]
    if comparison is not None:
        lines.extend((
            "[crucible clean-base comparison]",
            f"mode={comparison.mode}",
            f"reason={comparison.reason}",
            f"cache_hit={str(comparison.cache_hit).lower()}",
            f"cache_key={comparison.cache_key[:16]}",
            f"preexisting_failures={comparison.preexisting_failures}",
            f"new_failures={comparison.new_failures}",
            f"worsened_failures={comparison.worsened_failures}",
        ))
    note = "\n".join(lines)
    available = max(0, _RAW_OUTPUT_LIMIT - len(note) - 1)
    return combined[-available:] + "\n" + note


_COMPILER_ERROR_HEADERS = ("error[", "error:")


def _errors_first_output(combined: str, limit: int) -> str:
    """Fit ``combined`` into ``limit`` characters, compiler errors first.

    A plain tail drops the earliest errors when warnings follow them. When
    the output does not fit, each diagnostic block that starts with an
    ``error[`` or ``error:`` header (up to the next blank line) is kept in
    order ahead of the output's tail. Output without such headers keeps the
    plain tail.
    """

    if limit <= 0:
        return ""
    if len(combined) <= limit:
        return combined
    blocks: list[list[str]] = []
    current: list[str] | None = None
    for line in combined.splitlines():
        if line.startswith(_COMPILER_ERROR_HEADERS):
            current = [line]
            blocks.append(current)
        elif current is not None:
            if line.strip():
                current.append(line)
            else:
                current = None
    if not blocks:
        return combined[-limit:]
    errors = (
        "[crucible compiler errors]\n"
        + "\n\n".join("\n".join(block) for block in blocks)
    )
    if len(errors) >= limit:
        return errors[:limit]
    marker = "\n[crucible output tail]\n"
    rest = limit - len(errors) - len(marker)
    if rest <= 0:
        return errors
    return errors + marker + combined[-rest:]


# Cargo's own status for a build that failed; every status the exec
# supervisor reports is another value, so no infrastructure end matches it.
_CARGO_BUILD_FAILED_RC = 101
_RUSTC_PRIMARY_LOCATION_RE = re.compile(r"^\s*--> (?P<path>.+?):\d+:\d+\s*$")
_CARGO_TRAILER_RE = re.compile(
    r"^error: could not compile `[^`]+`(?: \((?P<target>[^)]*)\))?"
)
_RUSTC_MACRO_ORIGIN_RE = re.compile(
    r"originates in the (?:derive |attribute )?macro `(?P<name>[^`]+)`"
)
# Standard macros only: a macro of the candidate or of a dependency puts its
# own broken expansion at the attack file's call site.
_RUST_STD_MACROS = frozenset({
    "assert", "assert_eq", "assert_ne", "debug_assert", "debug_assert_eq",
    "debug_assert_ne", "vec", "format", "format_args", "print", "println",
    "eprint", "eprintln", "write", "writeln", "panic", "matches", "dbg",
    "todo", "unimplemented", "unreachable",
})
_RUST_ATTACK_COMPILE_EXCERPT = 1_000


def _rust_listing_failed_only_in(output: str, test_file: str) -> bool:
    """Whether a failed Cargo listing failed only on ``test_file``.

    Every ``error[``/``error:`` line must be a Cargo trailer for no target or
    for ``test_file``'s own test target, an ``aborting due to`` line, or a
    header whose very next line is its primary location in ``test_file``;
    at least one located header must exist. A macro-origin note for a
    non-standard macro, a compiler crash, coloured or empty output refuses:
    anything unusual is not proof, and the caller fails the observation.
    """

    if not output.strip() or "\x1b" in output:
        return False
    if (
        "internal compiler error" in output
        or "thread 'rustc' panicked" in output
    ):
        return False
    accepted = {test_file, f"/app/{test_file}"}
    own_target = f'test "{PurePosixPath(test_file).stem}"'
    lines = output.splitlines()
    located = 0
    in_error_block = False
    for index, line in enumerate(lines):
        if not line.startswith(_COMPILER_ERROR_HEADERS):
            if not line.strip() or line.startswith("warning"):
                in_error_block = False
            elif in_error_block and (
                origin := _RUSTC_MACRO_ORIGIN_RE.search(line)
            ):
                if origin.group("name") not in _RUST_STD_MACROS:
                    return False
            continue
        in_error_block = False
        if trailer := _CARGO_TRAILER_RE.match(line):
            target = trailer.group("target")
            if target is not None and target != own_target:
                return False
            continue
        if line.startswith("error: aborting due to"):
            continue
        following = lines[index + 1] if index + 1 < len(lines) else ""
        location = _RUSTC_PRIMARY_LOCATION_RE.match(following)
        if location is None or location.group("path") not in accepted:
            return False
        located += 1
        in_error_block = True
    return located > 0


def _parse_counts(language: str, text: str) -> dict[str, float]:
    """Parse passed/failed/skipped counts from test output where the
    framework summary is stable (python, rust). Other languages return
    an empty dict — classification falls back to returncode."""
    out: dict[str, float] = {}
    if language == "python":
        last = ""
        for line in text.splitlines():
            if "passed" in line or "failed" in line or "skipped" in line:
                last = line
        if last:
            if m := _PYTEST_PASSED_RE.search(last):
                out["tests_passed"] = float(m.group(1))
            if m := _PYTEST_FAILED_RE.search(last):
                out["tests_failed"] = float(m.group(1))
            if m := _PYTEST_SKIPPED_RE.search(last):
                out["tests_skipped"] = float(m.group(1))
    elif language == "rust":
        # Sum across multiple "test result:" lines (cargo emits one per
        # binary/crate).
        passed = failed = skipped = 0
        seen = False
        for line in text.splitlines():
            if "test result:" not in line:
                continue
            seen = True
            if m := _CARGO_PASSED_RE.search(line):
                passed += int(m.group(1))
            if m := _CARGO_FAILED_RE.search(line):
                failed += int(m.group(1))
            if m := _CARGO_IGNORED_RE.search(line):
                skipped += int(m.group(1))
        if seen:
            out["tests_passed"] = float(passed)
            out["tests_failed"] = float(failed)
            out["tests_skipped"] = float(skipped)
    return out


def _python_exact_observations(
    container_id: str,
    parameters: dict[str, Any],
    *,
    deadline: _RunnerDeadline | None = None,
) -> list[dict[str, Any]]:
    from crucible.common.runners.observations import (
        canonical_attack_test_ids,
        exact_pytest_command,
        pytest_observer_failure,
        pytest_observer_status,
    )

    attack_ids = parameters.get("breach_attack_ids")
    test_file = parameters.get("breach_test_file")
    if not isinstance(test_file, str) or not test_file:
        raise ValueError("breach_observations requires breach_test_file")
    identities = canonical_attack_test_ids(attack_ids, "python")
    observations: list[dict[str, Any]] = []
    for _attack_id, test_id in identities:
        node_id = f"{test_file}::{test_id}"
        argv = exact_pytest_command(node_id, python_prefix=("python",))
        command = "cd /app && " + " ".join(shlex.quote(arg) for arg in argv)
        rc, probe_stdout, stderr = _run_started_docker_exec(
            container_id,
            command,
            deadline=deadline,
        )
        status = pytest_observer_status(rc)
        if status is None:
            raise ValueError(
                "exact pytest observer did not emit a reserved outcome: "
                f"node={node_id!r}, returncode={rc}, stderr={stderr[-1000:]!r}"
            )
        failure = pytest_observer_failure(
            probe_stdout,
            expected_node_id=node_id,
        )
        if failure is not None and status not in {"failed", "runner_error"}:
            raise ValueError(
                "exact pytest observer emitted failure metadata for "
                f"incompatible status: node={node_id!r}, status={status!r}"
            )
        observation: dict[str, Any] = {
            "language": "python",
            "id": node_id,
            "status": status,
            "line": node_id,
        }
        if failure is not None:
            observation["failure"] = failure
        observations.append(observation)
    return observations


def _rust_exact_observations(
    container_id: str,
    parameters: dict[str, Any],
    *,
    deadline: _RunnerDeadline | None = None,
    compile_failures: list[str] | None = None,
    absence_diagnostics: list[dict[str, object]] | None = None,
) -> list[dict[str, str]]:
    """Observe each attack exactly in one package, or per generated target.

    Before the Defender (``breach_rust_isolate_discovery``) a package
    listing that failed only on the generated file ``breach_test_file``
    becomes one ``runner_error`` record per attack, and its compiler output
    is appended to ``compile_failures``; every other failed listing fails
    the observation. With ``breach_rust_absence_probe`` that failure also
    compiles the package once more with the compiler's JSON messages and
    appends their bounded record to ``absence_diagnostics``; the records
    returned are the same.
    """

    from crucible.common.runners.absent_code import (
        ABSENCE_PROBE_PARAMETER,
        parse_cargo_json_diagnostics,
    )
    from crucible.common.runners.lang.rust import _parse_libtest_observations
    from crucible.common.runners.observations import canonical_attack_test_ids

    probe = parameters.get(ABSENCE_PROBE_PARAMETER)
    if ABSENCE_PROBE_PARAMETER in parameters and (
        probe is not True
        or parameters.get("breach_rust_isolate_discovery") is not True
        or parameters.get("breach_rust_targets") is not None
    ):
        raise ValueError(
            "breach_rust_absence_probe requires one-package "
            "breach_rust_isolate_discovery and must be true"
        )
    if parameters.get("breach_rust_targets") is not None:
        return _rust_exact_observations_by_target(
            container_id, parameters, deadline=deadline,
        )
    isolate = "breach_rust_isolate_discovery" in parameters
    attack_file = parameters.get("breach_test_file")
    if isolate:
        attack_path = PurePosixPath(
            attack_file if isinstance(attack_file, str) else ""
        )
        if (
            parameters["breach_rust_isolate_discovery"] is not True
            or not isinstance(attack_file, str)
            or not attack_file
            or attack_path.is_absolute()
            or ".." in attack_path.parts
            or attack_path.suffix != ".rs"
        ):
            raise ValueError(
                "breach_rust_isolate_discovery requires breach_rust_targets "
                "or a relative .rs breach_test_file"
            )
    attack_ids = parameters.get("breach_attack_ids")
    identities = canonical_attack_test_ids(attack_ids, "rust")
    crate = parameters.get("crate")
    scope = f" -p {shlex.quote(crate)}" if isinstance(crate, str) and crate else ""
    raw_features = parameters.get("cargo_features") or []
    features = (
        [str(feature) for feature in raw_features]
        if isinstance(raw_features, list) else []
    )
    feature_args = (
        " --features " + shlex.quote(",".join(features)) if features else ""
    )
    prefix = f"cargo test{scope}{feature_args}"
    rc, listed_stdout, listed_stderr = _run_started_docker_exec(
        container_id,
        f"cd /app && {prefix} -- --list",
        deadline=deadline,
    )
    if rc != 0:
        listed = listed_stderr or listed_stdout
        if not (
            isolate
            and identities
            and rc == _CARGO_BUILD_FAILED_RC
            and _rust_listing_failed_only_in(listed, str(attack_file))
        ):
            raise ValueError("cargo test discovery failed: " + listed[-1000:])
        # Only the Test Author's file failed to build, so its attacks are
        # repairable records, as over several packages; the compiler output
        # is carried once, by the first record.
        if compile_failures is not None:
            compile_failures.append(listed)
        if probe is True and absence_diagnostics is not None:
            probe_rc, probe_stdout, _probe_stderr = _run_started_docker_exec(
                container_id,
                f"cd /app && {prefix} --no-run --message-format=json",
                deadline=deadline,
            )
            absence_diagnostics.append(parse_cargo_json_diagnostics(
                probe_stdout, probe_rc, test_file=str(attack_file),
            ))
        excerpt = _errors_first_output(listed, _RUST_ATTACK_COMPILE_EXCERPT)
        first = identities[0][1]
        return [
            {
                "language": "rust",
                "id": canonical_id,
                "status": "runner_error",
                "line": (
                    f"{canonical_id} (canonical libtest node not discovered; "
                    "generated breach test file that did not compile: "
                    + (
                        f"{attack_file}: {excerpt})"
                        if canonical_id == first else
                        f"{attack_file} (compiler output in the record of "
                        f"{first}))"
                    )
                ),
            }
            for _attack_id, canonical_id in identities
        ]
    discovered = {
        line[:-6]
        for line in listed_stdout.splitlines()
        if line.endswith(": test")
    }
    observations: list[dict[str, str]] = []
    for attack_id, canonical_id in identities:
        matches = sorted(
            test_id for test_id in discovered
            if test_id.rsplit("::", 1)[-1] == canonical_id
        )
        if len(matches) > 1:
            raise ValueError(
                f"ambiguous libtest attack identity {attack_id!r}: {matches!r}"
            )
        if not matches:
            observations.append({
                "language": "rust",
                "id": canonical_id,
                "status": "runner_error",
                "line": (
                    f"{canonical_id} (canonical libtest node absent from "
                    "discovery)"
                ),
            })
            continue
        test_id = matches[0]
        test_rc, test_stdout, test_stderr = _run_started_docker_exec(
            container_id,
            f"cd /app && {prefix} {shlex.quote(test_id)} -- "
            "--exact --test-threads=1",
            deadline=deadline,
        )
        exact_records = [
            record
            for record in _parse_libtest_observations(test_stdout + test_stderr)
            if record["id"] == test_id
        ]
        if len(exact_records) != 1:
            status = "runner_error"
            line = (
                f"{test_id} (expected one exact libtest result, "
                f"observed={len(exact_records)}, rc={test_rc})"
            )
        else:
            record = exact_records[0]
            observed_status = record["status"]
            consistent = (
                (observed_status == "passed" and test_rc == 0)
                or (observed_status == "failed" and test_rc == 101)
                or (observed_status == "not_observed" and test_rc == 0)
            )
            status = observed_status if consistent else "runner_error"
            line = record["line"]
        observations.append({
            "language": "rust",
            "id": test_id,
            "status": status,
            "line": line,
        })
    return observations


def _rust_breach_targets(parameters: dict[str, Any]) -> list[dict[str, str]]:
    """Validate the workflow-owned generated targets of a several-package round."""

    raw = parameters.get("breach_rust_targets")
    if not isinstance(raw, list) or len(raw) > _RUST_BREACH_MAX_PACKAGES:
        raise ValueError(
            "breach_rust_targets must list at most "
            f"{_RUST_BREACH_MAX_PACKAGES} generated breach targets"
        )
    targets: list[dict[str, str]] = []
    packages: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise ValueError("breach_rust_targets entries must be mappings")
        package = entry.get("package")
        target = entry.get("target")
        test_file = entry.get("test_file")
        if not isinstance(package, str) or not package:
            raise ValueError(
                "breach_rust_targets entry requires a non-empty package"
            )
        if not isinstance(target, str) or not _RUST_TEST_TARGET_RE.match(target):
            raise ValueError(
                f"breach_rust_targets entry has an invalid target: {target!r}"
            )
        if not isinstance(test_file, str) or not test_file:
            raise ValueError(
                "breach_rust_targets entry requires a test_file"
            )
        path = PurePosixPath(test_file)
        if (
            path.is_absolute()
            or ".." in path.parts
            or path.suffix != ".rs"
        ):
            raise ValueError(
                "breach_rust_targets test_file must be a relative .rs path "
                f"below /app: {test_file!r}"
            )
        if package in packages:
            raise ValueError(
                f"breach_rust_targets names package {package!r} twice"
            )
        packages.add(package)
        targets.append({
            "package": package,
            "target": target,
            "test_file": test_file,
        })
    if parameters.get("cargo_features"):
        raise ValueError(
            "breach_rust_targets excludes 'cargo_features'"
        )
    isolate = parameters.get("breach_rust_isolate_discovery")
    if "breach_rust_isolate_discovery" in parameters and isolate is not True:
        raise ValueError(
            "breach_rust_isolate_discovery must be true when present"
        )
    return targets


def _rust_exact_observations_by_target(
    container_id: str,
    parameters: dict[str, Any],
    *,
    deadline: _RunnerDeadline | None = None,
) -> list[dict[str, str]]:
    """Run each attack once, in the generated target that defines it.

    Each generated file is a separate integration-test target of its own
    package, so discovery is per target and an attack's verdict comes from
    a build of the package that defines it.  Only before the Defender
    (``breach_rust_isolate_discovery``) does a target that fails discovery
    become a repairable record for its unplaced attacks; afterwards it
    fails the observation as the one-package observer does, so a Defender
    edit that breaks a test target stays attributable.
    """

    from crucible.common.runners.lang.rust import _parse_libtest_observations
    from crucible.common.runners.observations import canonical_attack_test_ids

    identities = canonical_attack_test_ids(
        parameters.get("breach_attack_ids"), "rust",
    )
    targets = _rust_breach_targets(parameters)
    isolate = parameters.get("breach_rust_isolate_discovery") is True

    listed: list[tuple[dict[str, str], set[str]]] = []
    failed: list[tuple[dict[str, str], str]] = []
    # A listing the exec supervisor itself ended (window closed, deadline,
    # no containment, no client) says nothing about the file's code, so it
    # never becomes a record the Test Author is asked to repair.
    unrun: list[tuple[dict[str, str], str]] = []
    for entry in targets:
        prefix = (
            f"cargo test -p {shlex.quote(entry['package'])} "
            f"--test {shlex.quote(entry['target'])}"
        )
        rc, listed_stdout, listed_stderr = _run_started_docker_exec(
            container_id,
            f"cd /app && {prefix} -- --list",
            deadline=deadline,
        )
        if rc != 0:
            failed.append((entry, (listed_stderr or listed_stdout)[-1000:]))
            if rc in _PLACEMENT_INFRASTRUCTURE_RCS:
                unrun.append(failed[-1])
            continue
        listed.append((entry, {
            line[:-6]
            for line in listed_stdout.splitlines()
            if line.endswith(": test")
        }))

    def _discovery_failure(
        failures: list[tuple[dict[str, str], str]],
    ) -> ValueError:
        entry, tail = failures[0]
        return ValueError(
            "cargo test discovery failed for "
            f"{entry['package']}/{entry['target']}: " + tail
        )

    if failed and not isolate:
        raise _discovery_failure(failed)
    if unrun:
        raise _discovery_failure(unrun)

    placements: list[tuple[str, list[tuple[dict[str, str], str]]]] = []
    for attack_id, canonical_id in identities:
        owners: list[tuple[dict[str, str], str]] = []
        for entry, discovered in listed:
            matches = sorted(
                test_id for test_id in discovered
                if test_id.rsplit("::", 1)[-1] == canonical_id
            )
            if len(matches) > 1:
                raise ValueError(
                    f"ambiguous libtest attack identity {attack_id!r}: "
                    f"{matches!r}"
                )
            if matches:
                owners.append((entry, matches[0]))
        placements.append((canonical_id, owners))
    if failed and all(owners for _canonical, owners in placements):
        # The file that did not compile holds no attack the author could be
        # told about, so nothing here is repairable: fail closed.
        raise _discovery_failure(failed)

    observations: list[dict[str, str]] = []
    # Each compiler tail is carried once, by the first unplaced attack's
    # record; the others name the files and point to it.  Repeating every
    # tail per attack would overflow the bounded observation packet and
    # lose the repair turn these records exist for.
    tails_carried_by: str | None = None
    for canonical_id, owners in placements:
        if not owners:
            if failed and tails_carried_by is None:
                tails_carried_by = canonical_id
                reason = (
                    "canonical libtest node not discovered; generated breach "
                    "targets that did not compile: "
                    + "; ".join(
                        f"{entry['test_file']}: {tail}"
                        for entry, tail in failed
                    )
                )
            elif failed:
                reason = (
                    "canonical libtest node not discovered; generated breach "
                    "targets that did not compile: "
                    + ", ".join(entry["test_file"] for entry, _tail in failed)
                    + f" (compiler output in the record of {tails_carried_by})"
                )
            else:
                reason = (
                    "canonical libtest node absent from discovery of every "
                    "generated breach target"
                )
            observations.append({
                "language": "rust",
                "id": canonical_id,
                "status": "runner_error",
                "line": f"{canonical_id} ({reason})",
            })
            continue
        if len(owners) > 1:
            files = ", ".join(entry["test_file"] for entry, _test_id in owners)
            observations.append({
                "language": "rust",
                "id": canonical_id,
                "status": "runner_error",
                "line": (
                    f"{canonical_id} (defined in several generated breach "
                    f"targets: {files})"
                ),
            })
            continue
        entry, test_id = owners[0]
        test_rc, test_stdout, test_stderr = _run_started_docker_exec(
            container_id,
            f"cd /app && cargo test -p {shlex.quote(entry['package'])} "
            f"--test {shlex.quote(entry['target'])} {shlex.quote(test_id)} "
            "-- --exact --test-threads=1",
            deadline=deadline,
        )
        exact_records = [
            record
            for record in _parse_libtest_observations(test_stdout + test_stderr)
            if record["id"] == test_id
        ]
        if len(exact_records) != 1:
            status = "runner_error"
            line = (
                f"{test_id} (expected one exact libtest result, "
                f"observed={len(exact_records)}, rc={test_rc})"
            )
        else:
            record = exact_records[0]
            observed_status = record["status"]
            consistent = (
                (observed_status == "passed" and test_rc == 0)
                or (observed_status == "failed" and test_rc == 101)
                or (observed_status == "not_observed" and test_rc == 0)
            )
            status = observed_status if consistent else "runner_error"
            line = record["line"]
        observations.append({
            "language": "rust",
            "id": test_id,
            "status": status,
            "line": line,
            "package": entry["package"],
            "test_file": entry["test_file"],
        })
    return observations


def _go_exact_observations(
    container_id: str,
    parameters: dict[str, Any],
    *,
    deadline: _RunnerDeadline | None = None,
    builds: tuple[tuple[str, Any], ...] = (),
    inclusion: dict[str, bool] | None = None,
    inclusion_error: BaseException | None = None,
) -> list[dict[str, str]]:
    """Run each canonical Go attack in its one containing package.

    A task whose gate is a runner-owned Go form is observed with the form's
    environment and build tags; a free Go gate command is refused.  When the
    accepted plan records build settings, ``builds`` are the gate's builds
    (the default first) and ``inclusion`` says which compile the attack
    file: each attack is observed in every build that does, and its status
    is the worst of them.
    """

    from crucible.common.runners.observations import canonical_attack_test_ids
    from crucible.products.deepswe.dev_verify_overrides import (
        GoTestForm,
        resolve_go_test_form,
    )

    test_file = parameters.get("breach_test_file")
    if not isinstance(test_file, str) or not test_file:
        raise ValueError("breach_observations requires breach_test_file")
    path = PurePosixPath(test_file)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("breach_test_file must be relative to /app")
    metadata = parameters.get("deepswe_metadata") or {}
    gate_command = str(metadata.get("dev_verify_command") or "").strip()
    form = resolve_go_test_form(gate_command) if gate_command else GoTestForm()
    if form is None:
        raise ValueError(
            "Go exact observation requires the gate of a runner-owned Go "
            "form; the task's dev_verify_command is a free command string"
        )
    if inclusion_error is not None:
        raise inclusion_error
    parent = path.parent.as_posix()
    package = "." if parent in {"", "."} else f"./{parent}"
    attack_ids = parameters.get("breach_attack_ids")
    if not builds:
        return [
            {"language": "go", "id": test_id, "status": status, "line": line}
            for test_id, status, line in _go_observe_attacks(
                container_id, form, package, attack_ids, deadline=deadline,
            )
        ]
    per_build: list[tuple[str, dict[str, tuple[str, str]] | None]] = []
    for setting, build_form in builds:
        if not (inclusion or {}).get(setting, False):
            per_build.append((setting, None))
            continue
        per_build.append((setting, {
            test_id: (status, line)
            for test_id, status, line in _go_observe_attacks(
                container_id, build_form, package, attack_ids,
                deadline=deadline,
            )
        }))
    identities = canonical_attack_test_ids(attack_ids, "go")
    rank = {"passed": 0, "not_observed": 1, "failed": 2, "runner_error": 3}
    observations: list[dict[str, str]] = []
    for _attack_id, test_id in identities:
        statuses = [
            results[test_id][0]
            for _setting, results in per_build if results is not None
        ]
        lines = [
            f"[{_go_build_label(setting)}] "
            + (
                results[test_id][1] if results is not None
                else "excluded: the build does not compile the attack file"
            )
            for setting, results in per_build
        ]
        observations.append({
            "language": "go",
            "id": test_id,
            "status": max(statuses, key=rank.__getitem__),
            "line": " | ".join(lines),
        })
    return observations


def _go_observe_attacks(
    container_id: str,
    form: Any,
    package: str,
    attack_ids: object,
    *,
    deadline: _RunnerDeadline | None = None,
) -> list[tuple[str, str, str]]:
    """``(test_id, status, line)`` of each attack run alone in one build."""

    from crucible.common.runners.observations import canonical_attack_test_ids

    list_command = (
        f"cd /app && {form.go('list')} -f '{{{{.ImportPath}}}}' "
        + shlex.quote(package)
    )
    list_rc, list_stdout, list_stderr = _run_started_docker_exec(
        container_id,
        list_command,
        deadline=deadline,
    )
    import_paths = [line.strip() for line in list_stdout.splitlines() if line.strip()]
    if list_rc != 0 or len(import_paths) != 1:
        raise ValueError(
            "cannot resolve exact Go breach package: "
            f"package={package!r}, rc={list_rc}, "
            f"stdout={list_stdout[-500:]!r}, stderr={list_stderr[-500:]!r}"
        )
    expected_package = import_paths[0]
    identities = canonical_attack_test_ids(attack_ids, "go")

    observations: list[tuple[str, str, str]] = []
    for _attack_id, test_id in identities:
        command = (
            f"cd /app && {form.go('test')} -json "
            f"{shlex.quote(package)} -run {shlex.quote('^' + test_id + '$')} "
            "-count=1"
        )
        rc, stdout, stderr = _run_started_docker_exec(
            container_id,
            command,
            deadline=deadline,
        )
        terminal: list[tuple[str, str, str]] = []
        for line in stdout.splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(record, dict):
                continue
            action = record.get("Action")
            observed_id = record.get("Test")
            observed_package = record.get("Package")
            if (
                action in {"pass", "fail", "skip"}
                and observed_id == test_id
                and observed_package == expected_package
            ):
                terminal.append((action, observed_package, line))
        if len(terminal) != 1:
            status = "runner_error"
            line = (
                f"{test_id} (expected one exact go test terminal event, "
                f"observed={len(terminal)}, rc={rc}, stderr={stderr[-500:]!r})"
            )
        else:
            action, _package, line = terminal[0]
            observed_status = {
                "pass": "passed",
                "fail": "failed",
                "skip": "not_observed",
            }[action]
            consistent = (
                (observed_status == "passed" and rc == 0)
                or (observed_status == "failed" and rc == 1)
                or (observed_status == "not_observed" and rc == 0)
            )
            status = observed_status if consistent else "runner_error"
        observations.append((test_id, status, line))
    return observations


@dataclasses.dataclass(frozen=True)
class _GoBuildRun:
    """One Go build the gate ran: ``setting`` is ``""`` for the default."""

    setting: str
    form: Any
    outcome: TestOutcome
    stdout: str


def _go_gate_form(command: str) -> Any:
    """The runner-owned Go form whose rendered gate is ``command``."""

    from crucible.products.deepswe.dev_verify_overrides import (
        GoTestForm,
        resolve_go_test_form,
    )

    default = GoTestForm()
    if command == default.gate_command():
        return default
    form = resolve_go_test_form(command)
    if form is None:
        raise ValueError(
            "the Go added-test floor and recorded build settings require the "
            "gate of a runner-owned Go form; the gate is a free command string"
        )
    return form


def _declared_go_test_files(parameters: dict[str, Any]) -> tuple[str, ...]:
    """Every declared ``_test.go`` path of the workflow-owned surface."""

    raw_surface = parameters.get(DECLARED_VERIFICATION_SURFACE_KEY)
    if raw_surface is None:
        return ()
    selected = tuple(dict.fromkeys(
        path
        for item in parse_declared_verification_surface(raw_surface)
        for path in (*item.files_in_scope, *item.creates_paths)
        if path.endswith("_test.go")
    ))
    if len(selected) > _MAX_DECLARED_TEST_FILES:
        raise ValueError("declared verification selected too many test files")
    return selected


def _read_go_test_file(
    container_id: str,
    path: str,
    *,
    deadline: _RunnerDeadline | None = None,
) -> tuple[str, str]:
    """Return ``(state, text)`` of one declared Go test file in ``/app``.

    ``state`` is ``absent``, ``file`` (``text`` is the source) or ``refused``
    (``text`` is the reason: the path is not an ordinary unaliased file inside
    ``/app``, is larger than the limit, or is not UTF-8).  A command or
    transfer that does not behave raises ``ValueError``.
    """

    absolute = (PurePosixPath("/app") / PurePosixPath(path)).as_posix()
    command = (
        f"candidate={shlex.quote(absolute)}; "
        'if [ ! -e "$candidate" ] && [ ! -L "$candidate" ]; then '
        'printf "absent\\n"; exit 0; fi; '
        '[ -f "$candidate" ] && [ ! -L "$candidate" ] || exit 41; '
        'resolved=$(readlink -f "$candidate") || exit 42; '
        'case "$resolved" in /app/*) ;; *) exit 43 ;; esac; '
        '[ "$resolved" = "$candidate" ] || exit 44; '
        'size=$(wc -c < "$candidate") || exit 45; '
        f'if [ "$size" -gt {_MAX_GO_TEST_FILE_BYTES} ]; then '
        'printf "oversize\\n"; exit 0; fi; '
        'printf "file\\n"; base64 < "$candidate"'
    )
    rc, stdout, stderr = _run_started_docker_exec(
        container_id,
        command,
        timeout=60,
        deadline=deadline,
    )
    if rc in {41, 42, 43, 44}:
        return "refused", "not an ordinary file inside /app"
    marker, _newline, body = stdout.partition("\n")
    marker = marker.strip()
    if rc != 0 or marker not in {"absent", "oversize", "file"}:
        raise ValueError(
            "cannot read declared Go test file: "
            f"path={path!r}, rc={rc}, stderr={stderr[-500:]!r}"
        )
    if marker == "absent":
        return "absent", ""
    if marker == "oversize":
        return "refused", f"larger than {_MAX_GO_TEST_FILE_BYTES} bytes"
    try:
        raw = base64.b64decode("".join(body.split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(
            f"declared Go test file transfer is malformed: path={path!r}"
        ) from exc
    if len(raw) > _MAX_GO_TEST_FILE_BYTES:
        return "refused", f"larger than {_MAX_GO_TEST_FILE_BYTES} bytes"
    try:
        return "file", raw.decode("utf-8")
    except UnicodeDecodeError:
        return "refused", "not UTF-8 text"


def _go_package_build(
    container_id: str,
    form: Any,
    directory: str,
    *,
    deadline: _RunnerDeadline | None = None,
) -> tuple[str, frozenset[str]]:
    """Import path and test file names one build compiles in ``directory``."""

    argument = "." if directory in {"", "."} else f"./{directory}"
    command = (
        f"cd /app && {form.go('list')} -e -f "
        f"{shlex.quote(_GO_TEST_FILES_TEMPLATE)} {shlex.quote(argument)}"
    )
    rc, stdout, stderr = _run_started_docker_exec(
        container_id,
        command,
        timeout=120,
        deadline=deadline,
    )
    lines = [line for line in stdout.splitlines() if line.strip()]
    fields = lines[0].split("\t") if len(lines) == 1 else []
    if rc != 0 or len(fields) != 3 or not fields[0].strip():
        raise ValueError(
            "cannot list the Go package of a declared test file: "
            f"directory={directory!r}, rc={rc}, "
            f"stdout={stdout[-500:]!r}, stderr={stderr[-500:]!r}"
        )
    return fields[0].strip(), frozenset(
        name for part in fields[1:] for name in part.split("/") if name
    )


def _go_build_label(setting: str) -> str:
    return "default build" if not setting else f"build with -tags {setting}"


def _go_added_test_floor_message(
    *,
    missing: list[dict[str, str]],
    absent: list[str],
    refused: list[dict[str, str]],
    builds: list[str],
    plan_settings: tuple[str, ...],
) -> str:
    lines = ["[crucible added-test floor]"]
    if missing:
        lines.append(
            f"{len(missing)} test function(s) added in this slice's declared "
            "test files did not run in any build this gate ran; a skipped "
            "test did not run:"
        )
    entries = [
        *(f"  {item['path']}: {item['package']}.{item['test']}"
          for item in missing),
        *(f"  {path}: declared test file is absent" for path in absent),
        *(f"  {item['path']}: declared test file cannot be read "
          f"({item['reason']})" for item in refused),
    ]
    lines.extend(entries[:_MAX_FLOOR_MESSAGE_ENTRIES])
    if len(entries) > _MAX_FLOOR_MESSAGE_ENTRIES:
        lines.append(
            f"  ... and {len(entries) - _MAX_FLOOR_MESSAGE_ENTRIES} more"
        )
    lines.append(
        "Builds this gate ran: "
        + ", ".join(_go_build_label(setting) for setting in builds)
        + ". Build settings recorded in the accepted plan: "
        + (", ".join(plan_settings) if plan_settings else "none")
        + "."
    )
    lines.append(
        "A test runs only when a build the gate runs compiles its file: the "
        "file must be in a package directory the gate tests (not testdata, "
        "not a directory whose name starts with _ or ., not a package the "
        "gate leaves out), and the function must be a top-level "
        "func TestXxx(t *testing.T)."
    )
    lines.append(
        "If the task statement requires code to be built under a build "
        "setting, the gate runs that build only when the setting is recorded "
        "in the plan's build_settings; a slice cannot add it to the gate. A "
        "build constraint the task statement requires is part of the task "
        "and must be kept."
    )
    return "\n".join(lines)


def _go_added_test_floor(
    container_id: str,
    files: tuple[str, ...],
    *,
    runs: tuple[_GoBuildRun, ...],
    baseline: dict[str, str] | None,
    plan_settings: tuple[str, ...] = (),
    deadline: _RunnerDeadline | None = None,
) -> tuple[int, dict[str, float], str, dict[str, object]]:
    """Require every top-level test a slice added to have run in a build.

    The added tests of a declared file are its ``func TestXxx`` names less
    the clean base's (all of them without a clean base).  One is met when a
    build that compiled its file has a ``pass`` or ``fail`` record of it in
    its package.  Returns ``(rc, values, diagnostic, record)``: rc 1 when a
    test did not run or a declared file is absent or cannot be read, else 0.
    A command, toolchain or clean-base anomaly raises ``ValueError``.
    """

    required: list[dict[str, str]] = []
    absent: list[str] = []
    refused: list[dict[str, str]] = []
    for path in files:
        state, text = _read_go_test_file(container_id, path, deadline=deadline)
        if state == "absent":
            absent.append(path)
            continue
        if state == "refused":
            refused.append({"path": path, "reason": text})
            continue
        base_names: set[str] = set()
        if baseline is not None:
            base_state, base_text = _read_go_test_file(
                baseline["baseline_container_id"], path, deadline=deadline,
            )
            if base_state == "refused":
                raise ValueError(
                    "clean-base declared Go test file cannot be read: "
                    f"path={path!r}, reason={base_text}"
                )
            if base_state == "file":
                base_names = set(go_top_level_test_names(base_text))
        required.extend(
            {"path": path, "package": "", "test": name}
            for name in go_top_level_test_names(text)
            if name not in base_names
        )
    packages: dict[str, str] = {}
    built: dict[tuple[int, str], frozenset[str]] = {}
    for directory in dict.fromkeys(
        posixpath.dirname(entry["path"]) for entry in required
    ):
        for index, run in enumerate(runs):
            import_path, names = _go_package_build(
                container_id, run.form, directory, deadline=deadline,
            )
            if packages.setdefault(directory, import_path) != import_path:
                raise ValueError(
                    "Go builds disagree on the import path of a declared "
                    f"test directory: directory={directory!r}"
                )
            built[(index, directory)] = names
    ran = [
        go_json_top_level_test_ids(run.stdout)
        if run.outcome.structurally_valid else frozenset()
        for run in runs
    ]
    for entry in required:
        entry["package"] = packages[posixpath.dirname(entry["path"])]
    missing = [
        entry for entry in required
        if not any(
            posixpath.basename(entry["path"])
            in built[(index, posixpath.dirname(entry["path"]))]
            and (entry["package"], entry["test"]) in ran[index]
            for index in range(len(runs))
        )
    ]
    builds = [run.setting for run in runs]
    values = {
        "dev_verify_go_added_tests_required": float(len(required)),
        "dev_verify_go_added_tests_run": float(len(required) - len(missing)),
        "dev_verify_go_added_tests_missing": float(len(missing)),
        "dev_verify_go_declared_test_files_absent": float(len(absent)),
        "dev_verify_go_declared_test_files_refused": float(len(refused)),
        "dev_verify_go_added_test_floor_structural_failures": 0.0,
    }

    def bounded(items: list[Any]) -> list[Any]:
        return items[:_MAX_FLOOR_RECORD_ENTRIES]

    record: dict[str, object] = {
        "schema_version": GO_ADDED_TEST_FLOOR_SCHEMA,
        "builds": builds,
        "plan_build_settings": list(plan_settings),
        "required": bounded(required),
        "missing": bounded(missing),
        "absent_files": bounded(absent),
        "refused_files": bounded(refused),
        "truncated": any(
            len(items) > _MAX_FLOOR_RECORD_ENTRIES
            for items in (required, missing, absent, refused)
        ),
    }
    stopped = bool(missing or absent or refused)
    diagnostic = (
        _go_added_test_floor_message(
            missing=missing,
            absent=absent,
            refused=refused,
            builds=builds,
            plan_settings=plan_settings,
        )
        if stopped else ""
    )
    return (1 if stopped else 0), values, diagnostic, record


def _go_test_file_deps_enabled(metadata: dict[str, Any]) -> bool:
    """The product setting of the added-test-file dependency check.

    Absent or ``"on"`` is on, ``"off"`` is off; any other value is a
    configuration error (``ValueError``).
    """

    raw = metadata.get(GO_TEST_FILE_DEPS_SETTING_KEY)
    if raw is None or raw == "on":
        return True
    if raw == "off":
        return False
    raise ValueError(
        f"{GO_TEST_FILE_DEPS_SETTING_KEY} must be 'on' or 'off', got {raw!r}"
    )


def _go_tool_test_path(path: str) -> bool:
    """Whether the Go tool builds ``path`` as a test file of a package."""

    parts = PurePosixPath(path).parts
    return (
        bool(parts)
        and parts[-1].endswith("_test.go")
        and not parts[-1].startswith(("_", "."))
        and not any(
            part in _GO_IGNORED_DIRECTORIES or part.startswith(("_", "."))
            for part in parts[:-1]
        )
    )


def _go_new_test_files(
    container_id: str,
    *,
    deadline: _RunnerDeadline | None = None,
) -> tuple[str, ...]:
    """The candidate's new Go test files: untracked or added to the index.

    One read-only ``git status`` through the product's hermetic container
    Git (no hooks, fsmonitor, attributes or system and global config; no
    optional locks).  A command or listing that does not behave raises
    ``ValueError``.
    """

    from crucible.products.deepswe.git_safety import (
        hermetic_container_git_shell_function,
    )

    command = (
        "cd /app\n"
        + hermetic_container_git_shell_function()
        + "\ngit status --porcelain=v1 -z --untracked-files=all"
    )
    rc, stdout, stderr = _run_started_docker_exec(
        container_id,
        command,
        timeout=60,
        deadline=deadline,
    )
    if rc != 0:
        raise ValueError(
            "cannot list the candidate's new files: "
            f"rc={rc}, stderr={stderr[-500:]!r}"
        )
    if stdout and not stdout.endswith("\0"):
        raise ValueError("the candidate's file listing is malformed")
    entries = stdout.split("\0")[:-1] if stdout else []
    found: dict[str, None] = {}
    index = 0
    while index < len(entries):
        entry = entries[index]
        index += 1
        if len(entry) < 4 or entry[2] != " ":
            raise ValueError("the candidate's file listing is malformed")
        status, path = entry[:2], entry[3:]
        if status[0] in {"R", "C"}:
            # The entry's source path follows it; neither is a new file.
            if index >= len(entries):
                raise ValueError("the candidate's file listing is malformed")
            index += 1
            continue
        if status != "??" and status[0] != "A":
            continue
        normalized = posixpath.normpath(path)
        if (
            path.startswith("/")
            or normalized != path
            or normalized.startswith("../")
            or normalized in {".", ".."}
        ):
            raise ValueError(
                f"the candidate's file listing holds an unsafe path: {path!r}"
            )
        if _go_tool_test_path(path):
            found[path] = None
    if len(found) > _MAX_GO_NEW_TEST_FILES:
        raise ValueError(
            "the candidate added more than "
            f"{_MAX_GO_NEW_TEST_FILES} Go test files"
        )
    return tuple(sorted(found))


def _read_go_directory_sources(
    container_id: str,
    directory: str,
    *,
    deadline: _RunnerDeadline | None = None,
) -> tuple[dict[str, str], dict[str, str]]:
    """Every ``.go`` file directly in one ``/app`` directory.

    Returns ``({base name: text}, {base name: reason})``: a symlink, a file
    that is not regular, larger than the limit or not UTF-8 is listed as
    unread, not raised.  Names starting with ``_`` or ``.`` are left out, as
    the Go tool leaves them out.  One read-only command; a directory that is
    not an ordinary directory inside ``/app``, too many files or bytes, a
    non-zero status or a malformed transfer raises ``ValueError``.
    """

    absolute = (
        (PurePosixPath("/app") / PurePosixPath(directory)).as_posix()
        if directory else "/app"
    )
    command = (
        f"dir={shlex.quote(absolute)}\n"
        '[ -d "$dir" ] && [ ! -L "$dir" ] || exit 41\n'
        'resolved=$(readlink -f "$dir") || exit 42\n'
        '[ "$resolved" = "$dir" ] || exit 44\n'
        'for f in "$dir"/*.go; do\n'
        '  [ -e "$f" ] || [ -L "$f" ] || continue\n'
        '  name=$(printf "%s" "${f##*/}" | base64 | tr -d "\\n") || exit 45\n'
        '  if [ -L "$f" ]; then printf "symlink\\t%s\\n" "$name"; continue; fi\n'
        '  if [ ! -f "$f" ]; then printf "other\\t%s\\n" "$name"; continue; fi\n'
        '  size=$(wc -c < "$f") || exit 45\n'
        f'  if [ "$size" -gt {_MAX_GO_TEST_FILE_BYTES} ]; then '
        'printf "oversize\\t%s\\n" "$name"; continue; fi\n'
        '  printf "file\\t%s\\t" "$name"\n'
        '  base64 < "$f" | tr -d "\\n" || exit 45\n'
        '  printf "\\n"\n'
        "done\n"
        'printf "end\\n"'
    )
    rc, stdout, stderr = _run_started_docker_exec(
        container_id,
        command,
        timeout=120,
        deadline=deadline,
    )
    lines = stdout.split("\n")
    if rc != 0 or lines[-2:] != ["end", ""]:
        raise ValueError(
            "cannot read the Go files of a directory: "
            f"directory={directory!r}, rc={rc}, stderr={stderr[-500:]!r}"
        )
    texts: dict[str, str] = {}
    unread: dict[str, str] = {}
    total = 0
    reasons = {
        "symlink": "a symbolic link",
        "other": "not a regular file",
        "oversize": f"larger than {_MAX_GO_TEST_FILE_BYTES} bytes",
    }
    entries = lines[:-2]
    if len(entries) > _MAX_GO_DIRECTORY_FILES:
        raise ValueError(
            f"directory {directory!r} holds more than "
            f"{_MAX_GO_DIRECTORY_FILES} Go files"
        )
    for line in entries:
        fields = line.split("\t")
        try:
            name = base64.b64decode(fields[1], validate=True).decode(
                "utf-8", errors="replace",
            )
            raw = (
                base64.b64decode(fields[2], validate=True)
                if fields[0] == "file" and len(fields) == 3 else None
            )
        except (IndexError, binascii.Error, ValueError) as exc:
            raise ValueError(
                f"the Go files of directory {directory!r} are malformed"
            ) from exc
        if (
            not name or "/" in name
            or (fields[0] == "file") != (raw is not None)
            or (fields[0] != "file" and (
                fields[0] not in reasons or len(fields) != 2
            ))
        ):
            raise ValueError(
                f"the Go files of directory {directory!r} are malformed"
            )
        if name.startswith(("_", ".")):
            continue
        if raw is None:
            unread[name] = reasons[fields[0]]
            continue
        total += len(raw)
        if total > _MAX_GO_DIRECTORY_BYTES:
            raise ValueError(
                f"the Go files of directory {directory!r} exceed "
                f"{_MAX_GO_DIRECTORY_BYTES} bytes"
            )
        if len(raw) > _MAX_GO_TEST_FILE_BYTES:
            unread[name] = reasons["oversize"]
            continue
        try:
            texts[name] = raw.decode("utf-8")
        except UnicodeDecodeError:
            unread[name] = "not UTF-8 text"
    return texts, unread


def _testdeps_names(names: tuple[str, ...] | list[str]) -> str:
    shown = ", ".join(names[:_MAX_TESTDEPS_NAMES_PER_ENTRY])
    if len(names) > _MAX_TESTDEPS_NAMES_PER_ENTRY:
        shown += f", and {len(names) - _MAX_TESTDEPS_NAMES_PER_ENTRY} more"
    return shown


def _go_test_file_deps_message(
    *,
    dependencies: list[dict[str, Any]],
    incomplete: list[dict[str, str]],
    unread: list[dict[str, str]],
) -> str:
    """The repair feedback of the check, at most a fixed number of characters."""

    users = {item["user"] for item in dependencies}
    head = [
        "[crucible added test files depend on each other]",
        f"{len(users)} test file(s) that this candidate added use top-level "
        "names declared only in another test file that the candidate added. "
        "Each added test file must build on its own, without the other "
        "added test files, because they are not always present together "
        "where the tests are run later.",
    ]
    entries: list[str] = []
    for item in dependencies:
        names = _testdeps_names(item["names"])
        declarers = ", ".join(item["declarers"])
        if item["kind"] == "method":
            entries.append(
                f"  {item['user']}: calls method(s) {names} declared only in "
                f"{declarers}"
            )
        elif item["kind"] in {"selector", "dot_import"}:
            entries.append(
                f"  {item['user']}: uses {names} exported only by "
                f"{declarers} (an added internal test file)"
            )
        else:
            entries.append(
                f"  {item['user']}: uses {names} declared only in {declarers}"
            )
    entries.extend(
        f"  {item['path']}: could not be read or scanned as Go "
        f"({item['reason']}); this check could not decide its package"
        for item in incomplete
    )
    tail = [
        "How to meet this inside the file that uses the names: declare in "
        "that file the helpers, types, variables and constants it needs, "
        "under names that no other test file of the package declares, or "
        "write its tests without them. An external test package (package "
        "x_test) cannot rely on names that only an added internal test file "
        "exports: write those tests in the internal package in the same "
        "file, or use the package's non-test API. Keep every test you added.",
    ]
    if unread:
        tail.append(
            "Files taken to declare nothing because they could not be read: "
            + ", ".join(item["path"] for item in unread[:10])
            + (f", and {len(unread) - 10} more" if len(unread) > 10 else "")
        )
    budget = _MAX_TESTDEPS_MESSAGE_CHARS - sum(
        len(line) + 1 for line in (*head, *tail)
    )
    shown: list[str] = []
    for entry in entries[:_MAX_TESTDEPS_MESSAGE_ENTRIES]:
        if len(entry) + 1 > budget - 40:
            break
        shown.append(entry)
        budget -= len(entry) + 1
    if len(shown) < len(entries):
        shown.append(f"  ... and {len(entries) - len(shown)} more")
    return "\n".join((*head, *shown, *tail))[:_MAX_TESTDEPS_MESSAGE_CHARS]


def _go_test_file_dependency_check(
    container_id: str,
    declared: tuple[str, ...],
    *,
    baseline: dict[str, str] | None,
    command: str,
    candidate: TestOutcome,
    deadline: _RunnerDeadline | None = None,
) -> tuple[int, dict[str, float], str, dict[str, object] | None]:
    """Refuse a checked added test file that leans on another added one.

    The added test files are the candidate's new ``_test.go`` files, and the
    declared ones the clean base does not have.  Only the added files that
    the gate's surface ``declared`` names are checked; every added file
    declares.  A directory with fewer than two added test files, or none
    checked, is not read, and with no such directory the result is
    ``(0, {}, "", None)``.  Returns ``(rc, values, diagnostic, record)``:
    rc 1 when a checked file depends on another added test file, or when an
    added test file cannot be read or scanned (the candidate's own gate run
    having failed), else 0.  A command, transfer or clean-base anomaly, and
    a scan failure on an added file of a gate whose run passed, raise
    ``ValueError``.
    """

    new = _go_new_test_files(container_id, deadline=deadline)
    new_paths = set(new)
    new_directories = {posixpath.dirname(path) for path in new}
    added = set(new)
    for path in declared:
        if (
            path in new_paths
            or not _go_tool_test_path(path)
            or posixpath.dirname(path) not in new_directories
            or baseline is None
        ):
            continue
        state, reason = _read_go_test_file(
            baseline["baseline_container_id"], path, deadline=deadline,
        )
        if state == "refused":
            raise ValueError(
                "clean-base declared Go test file cannot be read: "
                f"path={path!r}, reason={reason}"
            )
        if state == "absent":
            added.add(path)
    checked = added & set(declared)
    by_directory: dict[str, set[str]] = {}
    for path in added:
        by_directory.setdefault(posixpath.dirname(path), set()).add(path)
    directories = sorted(
        directory for directory, paths in by_directory.items()
        if len(paths) >= 2 and paths & checked
    )
    if not directories:
        return 0, {}, "", None

    gate_failed = not candidate.structurally_valid or candidate.returncode != 0
    dependencies: list[dict[str, Any]] = []
    incomplete: list[dict[str, str]] = []
    unread: list[dict[str, str]] = []
    scan_faults: list[str] = []
    scanned: list[dict[str, Any]] = []
    for directory in directories:
        texts, unread_names = _read_go_directory_sources(
            container_id, directory, deadline=deadline,
        )
        facts: dict[str, GoFileFacts] = {}
        dir_added: list[str] = []
        undecided = False
        for path in sorted(by_directory[directory]):
            name = posixpath.basename(path)
            if name in texts:
                dir_added.append(name)
            elif name in unread_names:
                incomplete.append({"path": path, "reason": unread_names[name]})
                undecided = True
            elif path in new_paths:
                incomplete.append({
                    "path": path,
                    "reason": "listed as new but not found in its directory",
                })
                undecided = True
            # A declared path the candidate does not hold is the added-test
            # floor's finding, not this check's.
        for name, text in sorted(texts.items()):
            path = posixpath.join(directory, name)
            try:
                facts[name] = go_file_facts(text)
            except GoScanError as exc:
                if name in dir_added:
                    if gate_failed:
                        incomplete.append({"path": path, "reason": str(exc)})
                        undecided = True
                    else:
                        scan_faults.append(f"{path}: {exc}")
                else:
                    # Taken to declare nothing: it can only add a finding.
                    unread.append({"path": path, "reason": str(exc)})
        unread.extend(
            {"path": posixpath.join(directory, name), "reason": reason}
            for name, reason in sorted(unread_names.items())
            if posixpath.join(directory, name) not in by_directory[directory]
        )
        users = sorted(
            name for name in dir_added
            if posixpath.join(directory, name) in checked
        )
        if undecided or scan_faults or len(dir_added) < 2 or not users:
            continue
        try:
            internal = go_internal_package_clause(facts, frozenset(dir_added))
        except GoPackageClauseError as exc:
            incomplete.append({"path": directory or ".", "reason": str(exc)})
            continue
        import_path: str | None = None
        if internal is not None and any(
            facts[name].package == internal + "_test" for name in users
        ):
            import_path = _go_package_build(
                container_id, _go_gate_form(command), directory,
                deadline=deadline,
            )[0]
        scanned.append({
            "directory": directory,
            "added_test_files": [
                posixpath.join(directory, name) for name in dir_added
            ],
            "checked_files": [
                posixpath.join(directory, name) for name in users
            ],
            "import_path": import_path,
        })
        dependencies.extend(
            {
                "user": posixpath.join(directory, dependency.user),
                "declarers": [
                    posixpath.join(directory, name)
                    for name in dependency.declarers
                ],
                "kind": dependency.kind,
                "names": list(dependency.names),
            }
            for dependency in go_test_file_dependencies(
                facts,
                added_tests=frozenset(dir_added),
                users=frozenset(users),
                package_import_path=import_path,
            )
        )
    if scan_faults:
        raise ValueError(
            "the scanner could not read an added Go test file of a gate whose "
            "run passed: " + "; ".join(scan_faults)[:500]
        )
    values = {
        "dev_verify_go_test_deps_directories_scanned": float(len(scanned)),
        "dev_verify_go_test_deps_added_test_files": float(sum(
            len(item["added_test_files"]) for item in scanned
        )),
        "dev_verify_go_test_deps_dependent_files": float(
            len({item["user"] for item in dependencies})
        ),
        "dev_verify_go_test_deps_names": float(len({
            (item["user"], name)
            for item in dependencies for name in item["names"]
        })),
        "dev_verify_go_test_deps_incomplete": 1.0 if incomplete else 0.0,
    }

    def bounded(items: list[Any]) -> list[Any]:
        return items[:_MAX_TESTDEPS_RECORD_ENTRIES]

    record: dict[str, object] = {
        "schema_version": GO_TEST_FILE_DEPS_SCHEMA,
        "directories": bounded(scanned),
        "dependencies": bounded(dependencies),
        "incomplete_files": bounded(incomplete),
        "unread_files": bounded(unread),
        "truncated": any(
            len(items) > _MAX_TESTDEPS_RECORD_ENTRIES
            for items in (scanned, dependencies, incomplete, unread)
        ),
    }
    stopped = bool(dependencies or incomplete)
    diagnostic = (
        _go_test_file_deps_message(
            dependencies=dependencies,
            incomplete=incomplete,
            unread=unread,
        )
        if stopped else ""
    )
    return (1 if stopped else 0), values, diagnostic, record


def _plan_build_settings(parameters: dict[str, Any]) -> tuple[str, ...]:
    """The workflow-injected build settings of the accepted plan, or ``()``."""

    from crucible.products.deepswe.dev_verify_overrides import (
        MAX_BUILD_SETTINGS,
        go_build_setting_refusal,
    )

    raw = parameters.get(PLAN_BUILD_SETTINGS_KEY)
    if raw is None:
        return ()
    if (
        not isinstance(raw, dict)
        or set(raw) != {"schema_version", "settings"}
        or raw["schema_version"] != PLAN_BUILD_SETTINGS_SCHEMA
    ):
        raise ValueError("plan build settings payload is malformed")
    settings = raw["settings"]
    if (
        not isinstance(settings, list)
        or not 1 <= len(settings) <= MAX_BUILD_SETTINGS
        or not all(isinstance(setting, str) for setting in settings)
        or len(set(settings)) != len(settings)
    ):
        raise ValueError(
            "plan build settings must list 1 to "
            f"{MAX_BUILD_SETTINGS} distinct strings"
        )
    for setting in settings:
        refusal = go_build_setting_refusal(setting)
        if refusal is not None:
            raise ValueError(refusal)
    return tuple(settings)


def _go_breach_build_inclusion(
    container_id: str,
    parameters: dict[str, Any],
    builds: tuple[tuple[str, Any], ...],
    *,
    deadline: _RunnerDeadline | None = None,
) -> dict[str, bool]:
    """Which of the gate's builds compile the round's attack file.

    An attack file the default build compiles must be compiled by every
    build with a recorded setting, so its attacks are observed under each;
    one that only a recorded setting compiles is observed under the builds
    that compile it.  A file no build compiles cannot be observed.
    """

    test_file = parameters.get("breach_test_file")
    if not isinstance(test_file, str) or not test_file:
        raise ValueError("breach_observations requires breach_test_file")
    path = PurePosixPath(test_file)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("breach_test_file must be relative to /app")
    directory = path.parent.as_posix()
    inclusion: dict[str, bool] = {}
    import_paths: set[str] = set()
    for setting, form in builds:
        import_path, names = _go_package_build(
            container_id, form, directory, deadline=deadline,
        )
        import_paths.add(import_path)
        inclusion[setting] = path.name in names
    if len(import_paths) != 1:
        raise ValueError(
            "Go builds disagree on the import path of the attack file's "
            f"package: directory={directory!r}"
        )
    if not any(inclusion.values()):
        raise ValueError(
            "the attack file is compiled by no build this gate runs: "
            f"file={test_file!r}"
        )
    if inclusion[""] and not all(inclusion.values()):
        excluded = [
            _go_build_label(setting)
            for setting, included in inclusion.items() if not included
        ]
        raise ValueError(
            "the attack file is compiled by the default build but not by "
            f"{', '.join(excluded)}; an attack is observed under every build "
            f"with a recorded setting: file={test_file!r}"
        )
    return inclusion


@dataclasses.dataclass(frozen=True)
class _GoVariantResult:
    runs: tuple[_GoBuildRun, ...]
    effective_rc: int
    failed: int
    unavailable: bool
    failing_ids: tuple[str, ...]
    diagnostic: str


def _go_build_variant_runs(
    container_id: str,
    variants: tuple[tuple[str, Any], ...],
    *,
    parser_hint: str | None,
    baseline: dict[str, str] | None,
    gate_created_paths: tuple[str, ...],
    expected_extra: dict[str, int],
    deadline: _RunnerDeadline | None = None,
) -> _GoVariantResult:
    """Run the gate once more per recorded build setting.

    Each variant is the runner-owned form with one more build tag.  With a
    clean base it is compared with the clean base's run of the same command
    (cached under that command); a clean base that yields no valid outcome
    under the setting makes the comparison unavailable, never a pass.
    """

    runs: list[_GoBuildRun] = []
    effective_rc = 0
    failed = 0
    unavailable = False
    failing_ids: list[str] = []
    blocks: list[str] = []
    share = (_RAW_OUTPUT_LIMIT // 2) // max(1, len(variants))
    for setting, form in variants:
        command = form.gate_command()
        rc, run_stdout, run_stderr = _run_started_docker_exec(
            container_id, command, deadline=deadline,
        )
        if rc == CONTAINMENT_UNUSABLE_RC:
            raise ValueError(
                "the candidate checkout was unusable for the "
                f"{_go_build_label(setting)}"
            )
        outcome = parse_test_outcome(
            language="go",
            command=command,
            actual_returncode=rc,
            stdout=run_stdout,
            stderr=run_stderr,
            parser_hint=parser_hint,
        )
        run_rc = rc if rc in {124, 127} else outcome.returncode
        comparison: BaselineComparison | None = None
        if baseline is not None and outcome.structurally_valid:
            identity = baseline_identity(
                image_digest=baseline["image_digest"],
                base_commit=baseline["base_commit"],
                command=command,
                language="go",
                parser_hint=parser_hint,
            )

            def _produce(command: str = command) -> TestOutcome | None:
                probe_error = _probe_clean_baseline_container(
                    baseline, deadline=deadline,
                )
                if probe_error:
                    return _invalid_baseline_outcome(
                        parser_hint or "go", probe_error,
                    )
                base_rc, base_stdout, base_stderr = _run_docker_exec(
                    baseline["baseline_container_id"],
                    command,
                    deadline=deadline,
                )
                residue_error = _baseline_gate_residue_error(
                    baseline, gate_created_paths, deadline=deadline,
                )
                if residue_error:
                    return _invalid_baseline_outcome(
                        parser_hint or "go", residue_error,
                    )
                return parse_test_outcome(
                    language="go",
                    command=command,
                    actual_returncode=base_rc,
                    stdout=base_stdout,
                    stderr=base_stderr,
                    parser_hint=parser_hint,
                )

            base_outcome, cache_hit, cache_key, cache_error = (
                cached_baseline_outcome(identity, _produce)
            )
            if base_outcome is None or not base_outcome.structurally_valid:
                comparison = BaselineComparison(
                    mode="unavailable",
                    effective_returncode=2,
                    reason=(
                        "the clean base gave no valid outcome under the "
                        f"{_go_build_label(setting)}: "
                        + (cache_error or "clean-base outcome is invalid")
                    ),
                    cache_hit=cache_hit,
                    cache_key=cache_key,
                    baseline_returncode=(
                        base_outcome.returncode
                        if base_outcome is not None else None
                    ),
                )
            else:
                comparison = compare_outcomes(
                    outcome,
                    base_outcome,
                    expected_extra_tests=expected_extra.get(setting, 0),
                    cache_hit=cache_hit,
                    cache_key=cache_key,
                )
            run_rc = comparison.effective_returncode
        elif baseline is not None:
            comparison = BaselineComparison(
                mode="incomparable",
                effective_returncode=run_rc,
                reason="candidate outcome is structurally invalid",
            )
        if comparison is not None and comparison.mode == "unavailable":
            unavailable = True
        if comparison is not None and comparison.mode == "regressed":
            failing_ids.extend(comparison.regressed_failure_ids)
        if run_rc != 0:
            failed += 1
        effective_rc = max(effective_rc, run_rc)
        runs.append(_GoBuildRun(setting, form, outcome, run_stdout))
        header = (
            f"[crucible build setting run tags={','.join(form.build_tags)}]"
        )
        note = _diagnostic_output("", outcome, comparison)
        blocks.append(
            header + "\n"
            + _errors_first_output(
                run_stdout + run_stderr,
                share - len(header) - len(note) - 1,
            )
            + note
        )
    return _GoVariantResult(
        runs=tuple(runs),
        effective_rc=effective_rc,
        failed=failed,
        unavailable=unavailable,
        failing_ids=tuple(failing_ids),
        diagnostic="\n".join(blocks),
    )


def _last_json_object(text: str) -> dict[str, Any] | None:
    """Return the last complete JSON object embedded in runner output."""

    decoder = json.JSONDecoder()
    candidates: list[tuple[int, dict[str, Any]]] = []
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            value, end = decoder.raw_decode(text[index:])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            trailing = text[index + end :].strip()
            if not trailing:
                return value
            candidates.append((end, value))
    return max(candidates, key=lambda item: item[0])[1] if candidates else None


def _nearest_javascript_package_dir(
    container_id: str,
    test_file: str,
    *,
    deadline: _RunnerDeadline | None = None,
) -> str:
    """Resolve the nearest package.json without trusting project scripts."""

    absolute = (PurePosixPath("/app") / PurePosixPath(test_file)).as_posix()
    command = (
        f"candidate={shlex.quote(absolute)}; "
        'directory=${candidate%/*}; '
        'while [ "$directory" != "/" ]; do '
        'if [ -f "$directory/package.json" ]; then '
        'printf "%s\\n" "$directory"; exit 0; fi; '
        '[ "$directory" = "/app" ] && break; '
        'directory=${directory%/*}; done; '
        'printf "/app\\n"'
    )
    rc, stdout, stderr = _run_started_docker_exec(
        container_id,
        command,
        timeout=30,
        deadline=deadline,
    )
    directories = [line.strip() for line in stdout.splitlines() if line.strip()]
    if (
        rc != 0
        or len(directories) != 1
        or not (
            directories[0] == "/app"
            or directories[0].startswith("/app/")
        )
    ):
        raise ValueError(
            "cannot resolve nearest JavaScript package for exact probe: "
            f"file={test_file!r}, rc={rc}, stderr={stderr[-500:]!r}"
        )
    return directories[0]


def _relative_javascript_test_file(test_file: str, workdir: str) -> str:
    absolute = PurePosixPath("/app") / PurePosixPath(test_file)
    try:
        relative = absolute.relative_to(PurePosixPath(workdir))
    except ValueError as exc:
        raise ValueError(
            "exact-probe profile does not own the generated test file: "
            f"workdir={workdir!r}, file={test_file!r}"
        ) from exc
    if not relative.parts:
        raise ValueError("exact-probe test path cannot equal its package directory")
    return relative.as_posix()


def _javascript_package_prefix(configured_command: str) -> tuple[str, ...]:
    """Select a local-only package binary launcher from the sealed suite."""

    if re.search(r"\bpnpm\b", configured_command):
        return ("pnpm", "exec")
    if re.search(r"\byarn\b", configured_command):
        return ("yarn", "exec")
    if re.search(r"\bbun\b", configured_command):
        return ("bunx",)
    return ("npx", "--no-install")


# The suite parser the clean preflight recorded for the task (the key breach
# admission reads, ``workflows.breach.DEEPSWE_CLEAN_PARSER_KIND_KEY``).
CLEAN_PARSER_KIND_KEY = "dev_verify_clean_parser_kind"


# Suite parsers with a strict exact-probe adapter for one JS/TS test file.
# Breach admission reads the same set before any provider call.  lib0's
# adapter is a plain ``node`` harness, which cannot import a TypeScript file:
# it is admitted for JavaScript only (``JAVASCRIPT_ONLY_PARSER_KINDS``).
EXACT_JAVASCRIPT_PARSER_KINDS = frozenset({
    "jest", "vitest", "mocha", "node-tap", "ava-tap", "lib0",
})
JAVASCRIPT_ONLY_PARSER_KINDS = frozenset({"lib0"})


def _javascript_probe_context(
    container_id: str,
    test_file: str,
    *,
    language: str,
    parser_kind: str,
    metadata: dict[str, Any],
    deadline: _RunnerDeadline | None = None,
) -> tuple[str, tuple[str, ...], str, str]:
    """Resolve one runner-owned package context for an exact JS/TS file."""

    # lib0 has no package runner here: its harness is chosen before this.
    if parser_kind not in EXACT_JAVASCRIPT_PARSER_KINDS - {"lib0"}:
        raise ValueError(
            "JavaScript/TypeScript exact verification requires a strict "
            "Jest, Vitest, Mocha, node:test, or AVA TAP adapter; "
            f"parser={parser_kind!r}"
        )
    configured_command = str(metadata.get("dev_verify_command") or "")
    task_id = str(metadata.get("task_id") or "")
    from crucible.products.deepswe.dev_verify_overrides import (
        resolve_javascript_probe_profile,
    )

    profile = resolve_javascript_probe_profile(task_id=task_id)
    if profile is not None and profile.parser_kind != parser_kind:
        raise ValueError(
            "sealed JavaScript exact-probe profile disagrees with suite parser: "
            f"task={task_id!r}, profile={profile.parser_kind!r}, "
            f"parser={parser_kind!r}"
        )
    if profile is not None:
        workdir = profile.workdir
        executable = profile.executable
        setup_command = profile.setup_command
    else:
        workdir = _nearest_javascript_package_dir(
            container_id,
            test_file,
            deadline=deadline,
        )
        setup_command = ""
        if parser_kind == "node-tap":
            if language == "typescript":
                raise ValueError(
                    "TypeScript node:test exact verification requires a "
                    f"sealed task probe profile; task={task_id!r}"
                )
            executable = ("node",)
        else:
            runner_name = {
                "jest": "jest",
                "vitest": "vitest",
                "mocha": "mocha",
                "ava-tap": "ava",
            }[parser_kind]
            executable = (
                *_javascript_package_prefix(configured_command),
                runner_name,
            )
    relative_test_file = _relative_javascript_test_file(test_file, workdir)
    return workdir, executable, setup_command, relative_test_file


def _javascript_exact_observations(
    container_id: str,
    parameters: dict[str, Any],
    *,
    parser_kind: str,
    deadline: _RunnerDeadline | None = None,
) -> list[dict[str, str]]:
    """Run one package-aware exact probe per canonical JS/TS title."""

    from crucible.common.runners.observations import canonical_attack_test_ids

    language = str(
        (parameters.get("deepswe_metadata") or {}).get("language") or ""
    ).strip().lower()
    test_file = parameters.get("breach_test_file")
    if not isinstance(test_file, str) or not test_file:
        raise ValueError("breach_observations requires breach_test_file")
    path = PurePosixPath(test_file)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("breach_test_file must be relative to /app")
    # The lib0 observer is chosen by the clean base's parser only: a
    # candidate whose own output reads as lib0 keeps the refusal below.
    if (
        (parameters.get("deepswe_metadata") or {}).get(CLEAN_PARSER_KIND_KEY)
        == "lib0"
    ):
        return _lib0_exact_observations(
            container_id,
            parameters,
            language=language,
            test_file=test_file,
            deadline=deadline,
        )
    identities = canonical_attack_test_ids(
        parameters.get("breach_attack_ids"), language
    )
    metadata = parameters.get("deepswe_metadata") or {}
    workdir, executable, setup_command, relative_test_file = (
        _javascript_probe_context(
            container_id,
            test_file,
            language=language,
            parser_kind=parser_kind,
            metadata=metadata,
            deadline=deadline,
        )
    )

    observations: list[dict[str, str]] = []
    for _attack_id, test_id in identities:
        if parser_kind == "jest":
            argv = (
                *executable, "--runInBand", "--json",
                "--runTestsByPath", relative_test_file, "--testNamePattern",
                re.escape(test_id),
            )
        elif parser_kind == "vitest":
            argv = (
                *executable, "run", relative_test_file, "--reporter=json",
                "--testNamePattern", re.escape(test_id),
            )
        elif parser_kind == "mocha":
            argv = (
                *executable, relative_test_file,
                "--grep", re.escape(test_id), "--reporter", "json",
            )
        elif parser_kind == "node-tap":
            argv = (
                *executable,
                "--test",
                "--test-reporter=tap",
                "--test-name-pattern",
                re.escape(test_id),
                relative_test_file,
            )
        else:
            argv = (
                *executable,
                "--tap",
                "--match",
                test_id,
                relative_test_file,
            )
        invocation = " ".join(shlex.quote(arg) for arg in argv)
        command = f"cd {shlex.quote(workdir)} && "
        if setup_command:
            command += setup_command + " && "
        command += invocation
        rc, stdout, stderr = _run_started_docker_exec(
            container_id,
            command,
            deadline=deadline,
        )
        payload = _last_json_object(stdout)
        matches: list[tuple[str, str]] = []
        if parser_kind in {"jest", "vitest"} and isinstance(payload, dict):
            raw_results = payload.get("testResults")
            if isinstance(raw_results, list):
                for suite in raw_results:
                    assertions = (
                        suite.get("assertionResults")
                        if isinstance(suite, dict) else None
                    )
                    if not isinstance(assertions, list):
                        continue
                    for assertion in assertions:
                        if (
                            isinstance(assertion, dict)
                            and assertion.get("title") == test_id
                            and isinstance(assertion.get("status"), str)
                        ):
                            matches.append((assertion["status"], json.dumps(
                                assertion, sort_keys=True, ensure_ascii=True
                            )))
        elif parser_kind == "mocha" and isinstance(payload, dict):
            for key, status in (
                ("passes", "passed"),
                ("failures", "failed"),
                ("pending", "pending"),
            ):
                records = payload.get(key)
                if not isinstance(records, list):
                    continue
                for record in records:
                    if (
                        isinstance(record, dict)
                        and record.get("title") == test_id
                    ):
                        matches.append((status, json.dumps(
                            record, sort_keys=True, ensure_ascii=True
                        )))
        elif parser_kind in {"node-tap", "ava-tap"}:
            records = strict_tap_test_records(
                stdout,
                stderr,
                node_style=parser_kind == "node-tap",
            )
            matches.extend(
                (record.status, record.line)
                for record in records
                if record.title == test_id
            )
        if len(matches) != 1:
            status = "runner_error"
            line = (
                f"{test_id} (expected one exact {parser_kind} result, "
                f"observed={len(matches)}, rc={rc}, stderr={stderr[-500:]!r})"
            )
        else:
            raw_status, line = matches[0]
            observed_status = {
                "passed": "passed",
                "failed": "failed",
                "pending": "not_observed",
                "skipped": "not_observed",
                "todo": "not_observed",
                "not_observed": "not_observed",
            }.get(raw_status, "runner_error")
            consistent = (
                observed_status == "passed" and rc == 0
                or observed_status == "failed" and rc != 0
                or observed_status == "not_observed" and rc == 0
            )
            status = observed_status if consistent else "runner_error"
        observations.append({
            "language": language,
            "id": f"{test_file}::{test_id}",
            "status": status,
            "line": line,
        })
    return observations


def _lib0_attack_frame(
    container_id: str,
    metadata: dict[str, Any],
    test_file: object,
    *,
    deadline: _RunnerDeadline | None = None,
) -> tuple[int, str, str, TestOutcome]:
    """Run the attack file alone under the attack harness; parse its frame.

    The harness, its package directory and its package entry are the
    runner's and the clean base's; the frame must be lib0's, valid, and name
    the attack file's tests only.  A frame of skipped tests of the attack
    file only (which the strict parser holds vacuous) is read as those N
    skipped tests, so the gate is regressed (rc 1) as for the five package
    runners, not structurally invalid.  Returns the process status, its
    output and the outcome.
    """

    if (
        not isinstance(test_file, str)
        or not test_file
        or PurePosixPath(test_file).is_absolute()
        or ".." in PurePosixPath(test_file).parts
    ):
        raise ValueError("breach_test_file must be relative to /app")
    baseline, workdir = _lib0_base_package(
        metadata, test_file, deadline=deadline,
    )
    entry = _lib0_base_entry(baseline, workdir, deadline=deadline)
    relative = _relative_javascript_test_file(test_file, workdir)
    runner_call = _lib0_attack_preflight(container_id, test_file, deadline=deadline)
    if runner_call:
        # The observation reports it per attack; the frame is not run.
        raise ValueError(f"{runner_call}: file={test_file!r}")
    command = f"cd {shlex.quote(workdir)} && " + " ".join(
        shlex.quote(arg)
        for arg in (
            "node", "--input-type=module", "--eval", _LIB0_ATTACK_FRAME_HARNESS,
            relative, entry,
        )
    )
    rc, stdout, stderr = _run_docker_exec(
        container_id, command, deadline=deadline,
    )
    parsed = _parse_declared_probe_outcome(
        command,
        language="javascript",
        parser_kind="lib0",
        actual_returncode=rc,
        stdout=stdout,
        stderr=stderr,
    )
    if not parsed.structurally_valid and rc == 0:
        skipped = lib0_skipped_attack_outcome(stdout, stderr, relative)
        if skipped is not None:
            parsed = skipped
    return rc, stdout, stderr, parsed


def _lib0_exact_observations(
    container_id: str,
    parameters: dict[str, Any],
    *,
    language: str,
    test_file: str,
    deadline: _RunnerDeadline | None = None,
) -> list[dict[str, str]]:
    """Observe each attack export of a lib0 attack file alone.

    lib0 selects no test by name: the harness passes ``runTests`` exactly
    one module holding exactly one export.  An attack is ``passed`` or
    ``failed`` only when the frame on stdout names exactly one test, it is
    that export of the attack file, the process status agrees with the frame
    and stderr holds exactly one line with the runner's marker for that
    export and that result (the order of stdout and stderr is not checked);
    a skipped test is ``not_observed``.  What this proves is stated above
    ``_LIB0_NO_SUCH_EXPORT``: the output of the process the runner started,
    not an untampered lib0.  Weaker than the five package runners: lib0 has
    no structured report, so the frame is the text the process printed.
    """

    if language != "javascript":
        raise ValueError(
            "lib0 exact observation is JavaScript only; "
            f"language={language!r}"
        )
    exports = lib0_attack_exports(parameters.get("breach_attack_ids"))
    metadata = parameters.get("deepswe_metadata") or {}
    baseline, workdir = _lib0_base_package(
        metadata, test_file, deadline=deadline,
    )
    entry = _lib0_base_entry(baseline, workdir, deadline=deadline)
    relative = _relative_javascript_test_file(test_file, workdir)
    runner_call = _lib0_attack_preflight(container_id, test_file, deadline=deadline)
    observations: list[dict[str, str]] = []
    for attack_id, export, name in exports:
        if runner_call:
            # A runner error of each attack, as the five tools report a test
            # file that cannot run: the Test Author's repair receives it.
            observations.append({
                "language": language,
                "id": f"{test_file}::{attack_id}",
                "status": "runner_error",
                "line": f"{relative}: {name} ({export}, {runner_call})",
            })
            continue
        # The marker is an argument: the contained exec feeds no standard
        # input, so it cannot be passed there.  Spliced out of process.argv,
        # it stays readable in /proc/self/cmdline (and in the bash -c line
        # of the exec); code the attack file loads can read it there, which
        # is inside the in-process limit stated above _LIB0_NO_SUCH_EXPORT.
        marker = "crucible-lib0-observed-" + secrets.token_hex(16)
        command = f"cd {shlex.quote(workdir)} && " + " ".join(
            shlex.quote(arg)
            for arg in (
                "node", "--input-type=module", "--eval",
                _LIB0_EXPORT_HARNESS, relative, entry, export, marker,
            )
        )
        rc, stdout, stderr = _run_started_docker_exec(
            container_id, command, deadline=deadline,
        )
        parsed = parse_test_outcome(
            language="javascript",
            command=command,
            actual_returncode=rc,
            stdout=stdout,
            stderr=stderr,
            parser_hint="lib0",
        )
        summary = dict(parsed.summary)
        tests = lib0_frame_tests(stdout)
        markers = [
            line.strip() for line in stderr.splitlines()
            if line.strip().startswith(marker)
        ]
        status = "runner_error"
        if rc == 0 and lib0_single_skipped(stdout, relative, name):
            # The strict parser holds a frame of one skipped test vacuous.
            status, reason = "not_observed", "skipped"
        elif not parsed.structurally_valid:
            reason = parsed.structural_error or "invalid lib0 frame"
        elif tests != ((relative, name),):
            reason = f"frame is not one test {relative}: {name}; tests={tests[:3]!r}"
        elif summary.get("tests_passed", 0) == 1 and rc == 0:
            status, reason = "passed", "Success"
        elif summary.get("tests_failed", 0) == 1 and rc == 1:
            status, reason = "failed", "Failure"
        else:
            reason = "frame disagrees with process status"
        expected_marker = (
            f"{marker} {export} {'failed' if status == 'failed' else 'passed'}"
        )
        if status != "runner_error" and markers != [expected_marker]:
            status = "runner_error"
            reason = "the harness did not end with its marker for this export"
        observations.append({
            "language": language,
            "id": f"{test_file}::{attack_id}",
            "status": status,
            "line": (
                f"{relative}: {name} ({export}, {reason}, rc={rc}, "
                f"stderr={stderr[-300:]!r})"
                if status == "runner_error"
                else f"{relative}: {name} ({export}, {reason})"
            ),
        })
    return observations


def _declared_test_files_from_surface(
    raw_surface: object,
    language: str,
) -> tuple[str, ...]:
    slices = parse_declared_verification_surface(raw_surface)
    paths = (
        path
        for item in slices
        for path in (*item.files_in_scope, *item.creates_paths)
    )
    selected = tuple(dict.fromkeys(
        path for path in paths
        if _is_declared_native_test_path(path, language)
    ))
    if len(selected) > _MAX_DECLARED_TEST_FILES:
        raise ValueError("declared verification selected too many test files")
    return selected


def _declared_test_files(
    parameters: dict[str, Any],
    language: str,
) -> tuple[str, ...]:
    raw_surface = parameters.get(DECLARED_VERIFICATION_SURFACE_KEY)
    if raw_surface is None:
        return ()
    return _declared_test_files_from_surface(raw_surface, language)


def _accepted_predecessor_outcomes(
    parameters: dict[str, Any],
    *,
    language: str,
    parser_kind: str,
    cumulative_test_files: tuple[str, ...],
) -> tuple[dict[str, tuple[str, TestOutcome]], frozenset[str]]:
    """Return the accepted outcomes by path and the paths judged under the
    base-leftover rule (always empty with its accepted-path extension off)."""

    raw_reference = parameters.get(ACCEPTED_VERIFICATION_REFERENCE_KEY)
    if raw_reference is None:
        return {}, frozenset()
    reference = parse_accepted_verification_reference(raw_reference)
    if reference.language != language:
        raise ValueError(
            "accepted verification language does not match the active runner"
        )
    if reference.parser_kind != parser_kind:
        raise ValueError(
            "accepted verification parser does not match the active runner"
        )
    predecessor_test_files = _declared_test_files_from_surface(
        reference.predecessor_surface,
        language,
    )
    by_path: dict[str, tuple[str, TestOutcome]] = {}
    judged_paths: set[str] = set()
    # With the extension off a marked entry meets the strict decoder as it
    # always did.
    accepted_path_on = _base_leftover_accepted_path_on()
    for item in reference.outcomes:
        payload, marked = (
            _reference_outcome_and_mark(item.outcome)
            if accepted_path_on else (item.outcome, False)
        )
        outcome = TestOutcome.from_payload(payload)
        if not outcome.structurally_valid:
            raise ValueError(
                "accepted verification outcome must be structurally valid"
            )
        if marked:
            if outcome.returncode != 0 or not outcome.tests_run:
                raise ValueError(
                    "a judged accepted verification outcome must be a "
                    "passing play"
                )
            judged_paths.add(item.path)
        if outcome.parser_kind != parser_kind:
            raise ValueError(
                "accepted verification outcome parser does not match its "
                "reference"
            )
        by_path[item.path] = (item.command_sha256, outcome)
    # A support module the predecessor gate did not select has no accepted
    # outcome; it is played afresh in this gate and is judged again there.
    unbound = set(predecessor_test_files) - set(by_path)
    if set(by_path) - set(predecessor_test_files) or any(
        path not in cumulative_test_files
        or not _support_module_candidate(
            path, language=language, parser_kind=parser_kind,
        )
        for path in unbound
    ):
        raise ValueError(
            "accepted verification reference does not bind every predecessor "
            "declared test file"
        )
    if not set(predecessor_test_files).issubset(cumulative_test_files):
        raise ValueError(
            "accepted verification predecessor surface is not contained in "
            "the cumulative declared surface"
        )
    return by_path, frozenset(judged_paths)


def _nearest_rust_package_dir(
    container_id: str,
    test_file: str,
    *,
    deadline: _RunnerDeadline | None = None,
) -> str:
    absolute = (PurePosixPath("/app") / PurePosixPath(test_file)).as_posix()
    command = (
        f"candidate={shlex.quote(absolute)}; "
        'directory=${candidate%/*}; '
        'while [ "$directory" != "/" ]; do '
        'if [ -f "$directory/Cargo.toml" ]; then '
        'printf "%s\\n" "$directory"; exit 0; fi; '
        '[ "$directory" = "/app" ] && break; '
        'directory=${directory%/*}; done; exit 1'
    )
    rc, stdout, stderr = _run_started_docker_exec(
        container_id,
        command,
        timeout=30,
        deadline=deadline,
    )
    directories = [line.strip() for line in stdout.splitlines() if line.strip()]
    if (
        rc != 0
        or len(directories) != 1
        or not (
            directories[0] == "/app"
            or directories[0].startswith("/app/")
        )
    ):
        raise ValueError(
            "cannot resolve Cargo package for declared integration test: "
            f"file={test_file!r}, rc={rc}, stderr={stderr[-500:]!r}"
        )
    return directories[0]


def _declared_test_probe_command(
    container_id: str,
    test_file: str,
    *,
    language: str,
    parser_kind: str,
    metadata: dict[str, Any],
    parameters: dict[str, Any],
    baseline_container_id: str | None = None,
    deadline: _RunnerDeadline | None = None,
) -> str:
    if language == "python":
        argv = (
            "pytest",
            test_file,
            PYTEST_DEV_VERIFY_MAXFAIL_ARG,
            "--tb=short",
            "-q",
            PYTEST_DEV_VERIFY_REPORT_ARG,
        )
        return "cd /app && " + " ".join(shlex.quote(arg) for arg in argv)
    if (
        language == "javascript"
        and parser_kind == "lib0"
        and baseline_container_id is not None
    ):
        # TypeScript, and a lib0 file without a clean-base container, are
        # left to the strict adapter check below, which refuses them: plain
        # node cannot import a .ts file, and the route is decided on the
        # clean base.
        workdir = _nearest_javascript_package_dir(
            container_id,
            test_file,
            deadline=deadline,
        )
        relative = _relative_javascript_test_file(test_file, workdir)
        suite = (
            str(metadata.get("dev_verify_command") or "").strip()
            or _LANG_TO_COMMAND["javascript"]
        )
        absolute = posixpath.normpath(
            (PurePosixPath("/app") / PurePosixPath(test_file)).as_posix()
        )
        # The route is decided on the untouched clean base: the suite probes
        # only a file that exists at base and is the file the base's suite
        # command runs or exports no test there, and every other file runs
        # under the harness, where no outcome without a frame of its own
        # tests is a pass.  The one case that still passes on the suite's
        # result is an existing helper that gains a test export in the
        # candidate.
        on_suite = False
        if _declared_container_path_state(
            baseline_container_id, test_file, deadline=deadline,
        ) == "safe":
            on_suite = absolute == _lib0_suite_entry(
                baseline_container_id, suite, deadline=deadline,
            )
            if not on_suite:
                base_workdir = _nearest_javascript_package_dir(
                    baseline_container_id,
                    test_file,
                    deadline=deadline,
                )
                check = " ".join(
                    shlex.quote(arg)
                    for arg in (
                        "node", "--input-type=module", "--eval",
                        _LIB0_EXPORT_CHECK,
                        _relative_javascript_test_file(
                            test_file, base_workdir,
                        ),
                    )
                )
                check_rc, _stdout, _stderr = _run_started_docker_exec(
                    baseline_container_id,
                    f"cd {shlex.quote(base_workdir)} && {check}",
                    deadline=deadline,
                )
                on_suite = check_rc == _LIB0_NOT_A_TEST_MODULE
        if on_suite:
            # The suite runs the candidate's own package.json scripts: the
            # file is probed by it only while they are the clean base's.
            if _lib0_suite_scripts(
                container_id, suite, deadline=deadline,
            ) != _lib0_suite_scripts(
                baseline_container_id, suite, deadline=deadline,
            ):
                raise ValueError(
                    "lib0 declared file is probed by the suite, whose "
                    "package.json scripts differ from the clean base's: "
                    f"file={test_file!r}"
                )
            return f"cd {shlex.quote(workdir)} && ( {suite} )"
        harness = " ".join(
            shlex.quote(arg)
            for arg in (
                "node", "--input-type=module", "--eval", _LIB0_FILE_HARNESS,
                relative,
            )
        )
        return f"cd {shlex.quote(workdir)} && {harness}"
    if language in {"javascript", "typescript"}:
        workdir, executable, setup_command, relative = (
            _javascript_probe_context(
                container_id,
                test_file,
                language=language,
                parser_kind=parser_kind,
                metadata=metadata,
                deadline=deadline,
            )
        )
        if parser_kind == "jest":
            argv = (*executable, "--runInBand", "--runTestsByPath", relative)
        elif parser_kind == "vitest":
            argv = (*executable, "run", relative)
        elif parser_kind == "mocha":
            argv = (*executable, relative, "--reporter", "spec")
        elif parser_kind == "node-tap":
            argv = (*executable, "--test", "--test-reporter=tap", relative)
        else:
            argv = (*executable, "--tap", relative)
        command = f"cd {shlex.quote(workdir)} && "
        if setup_command:
            command += setup_command + " && "
        return command + " ".join(shlex.quote(arg) for arg in argv)
    if language == "rust":
        workdir = _nearest_rust_package_dir(
            container_id,
            test_file,
            deadline=deadline,
        )
        relative = _relative_javascript_test_file(test_file, workdir)
        relative_path = PurePosixPath(relative)
        if (
            len(relative_path.parts) != 2
            or relative_path.parts[0] != "tests"
            or relative_path.suffix != ".rs"
        ):
            raise ValueError(
                "declared Rust test must be a direct Cargo integration target: "
                f"file={test_file!r}"
            )
        raw_features = parameters.get("cargo_features") or []
        if not isinstance(raw_features, (list, tuple)) or not all(
            isinstance(feature, str) and feature for feature in raw_features
        ):
            raise ValueError("cargo_features must be a string list")
        argv: tuple[str, ...] = (
            "cargo", "test", "--test", relative_path.stem,
        )
        if raw_features:
            argv += ("--features", ",".join(raw_features))
        argv += ("--", "--test-threads=1")
        return (
            f"cd {shlex.quote(workdir)} && "
            + " ".join(shlex.quote(arg) for arg in argv)
        )
    raise ValueError(
        f"declared exact-test verification is unsupported for {language!r}"
    )


def _decide_support_modules(
    container_id: str,
    parameters: dict[str, Any],
    *,
    held: list[tuple[str, int, int]],
    passed_with_tests: dict[str, int],
    deadline: _RunnerDeadline | None = None,
) -> tuple[list[str], set[int]]:
    """Decide the held plays of weak-named files Jest did not take.

    A held file is not selected only when a declared test file of the same
    slice passed with tests in this gate and calls a static relative import
    of it.  Returns the ``not_selected`` lines in the held order and the
    indexes of the record lines of their plays.
    """

    slices = parse_declared_verification_surface(
        parameters[DECLARED_VERIFICATION_SURFACE_KEY]
    )
    exempted: list[str] = []
    dropped: set[int] = set()
    for test_file, start, end in held:
        for partner in sorted(passed_with_tests):
            slice_id = next(
                (
                    item.slice_id
                    for item in slices
                    if partner != test_file
                    and {test_file, partner}
                    <= {*item.files_in_scope, *item.creates_paths}
                ),
                None,
            )
            if slice_id is None or not _imports_support_module(
                container_id, partner, test_file, deadline=deadline,
            ):
                continue
            exempted.append(
                f"path={test_file} status=not_selected reason=the test runner "
                "took no test from this file (Jest: no tests found); the "
                f"declared test file {partner} of slice {slice_id}, which "
                f"passed with {passed_with_tests[partner]} tests in this "
                "gate, imports it and calls what it imports; it is verified "
                "through that file and the full suite"
            )
            dropped.update(range(start, end))
            break
    return exempted, dropped


def _run_declared_test_probes(
    container_id: str,
    parameters: dict[str, Any],
    *,
    language: str,
    parser_kind: str,
    baseline: dict[str, str] | None = None,
    gate_created_paths: tuple[str, ...] = (),
    deadline: _RunnerDeadline | None = None,
) -> tuple[int, dict[str, float], str, float, dict[str, object]]:
    """Run each declared native test file independently and non-vacuously.

    ``gate_created_paths`` are removed from the clean-base checkout after
    each focused baseline command; a checkout that cannot be restored that
    way ends the probes as unavailable.
    """

    test_files = _declared_test_files(parameters, language)
    type_test_files = _type_test_files_not_selected(
        parameters.get(DECLARED_VERIFICATION_SURFACE_KEY), language,
    )
    if len(test_files) + len(type_test_files) > _MAX_DECLARED_TEST_FILES:
        raise ValueError("declared verification selected too many test files")
    accepted_outcomes, judged_paths = _accepted_predecessor_outcomes(
        parameters,
        language=language,
        parser_kind=parser_kind,
        cumulative_test_files=test_files,
    )
    reference_entries: list[tuple[str, str, dict[str, object]]] = []
    not_selected = [
        f"path={path} status=not_selected "
        "reason=an in-crate Rust test module is verified by the full suite only"
        for path in (
            _rust_test_modules_not_selected(
                parameters.get(DECLARED_VERIFICATION_SURFACE_KEY)
            )
            if language == "rust" else ()
        )
    ]
    for path in type_test_files:
        # A present type-test file is named, never probed; an absent or
        # unsafe one stays an obligation, which the loop below fails.
        try:
            present = _declared_container_path_state(
                container_id, path, deadline=deadline,
            ) == "safe"
        except (OSError, TypeError, ValueError):
            present = False
        if present:
            not_selected.append(
                f"path={path} status=not_selected reason=a type-test file "
                "is checked by a type checker, not by the test runner; the "
                "full suite alone verifies the slice"
            )
        else:
            test_files += (path,)
    if not test_files:
        reference = accepted_verification_reference_payload(
            predecessor_surface=parameters[DECLARED_VERIFICATION_SURFACE_KEY],
            language=language,
            parser_kind=parser_kind,
            outcomes=(),
        )
        return 0, {
            "dev_verify_declared_test_files_required": 0.0,
            "dev_verify_declared_test_files_executed": 0.0,
            "dev_verify_declared_test_files_passed": 0.0,
            "dev_verify_declared_test_files_failed": 0.0,
            "dev_verify_declared_test_files_structural_failures": 0.0,
            "dev_verify_declared_test_baseline_files_compared": 0.0,
            "dev_verify_declared_test_baseline_files_absent": 0.0,
            "dev_verify_declared_test_baseline_cache_hits": 0.0,
            "dev_verify_declared_test_preexisting_failures": 0.0,
            "dev_verify_declared_test_accepted_files_compared": 0.0,
        }, (
            "\n".join(["[crucible declared-test verification]", *not_selected])
            if not_selected else ""
        ), 0.0, reference

    metadata = parameters.get("deepswe_metadata") or {}
    required = len(test_files)
    executed = passed = failed = structural = 0
    baseline_compared = baseline_absent = baseline_cache_hits = 0
    preexisting_failures = 0
    accepted_compared = 0
    base_unavailable = 0
    clean_base_counts: dict[str, int] = {}
    base_leftover_counts: dict[str, int] = {}
    effective_rc = 0
    wall_seconds = 0.0
    diagnostics = ["[crucible declared-test verification]", *not_selected]
    header_length = len(diagnostics)
    # Plays of a weak-named file Jest did not take, with their record lines,
    # decided after every file has played; and each file that passed with
    # tests in this gate, with its test count.
    held: list[tuple[str, int, int]] = []
    passed_with_tests: dict[str, int] = {}
    baseline_residue_errors: list[str] = []
    if baseline is not None:
        probe_error = _probe_clean_baseline_container(
            baseline,
            deadline=deadline,
        )
        if probe_error:
            raise ValueError(probe_error)
    for test_file in test_files:
        try:
            _validate_declared_container_path(
                container_id,
                test_file,
                deadline=deadline,
            )
            command = _declared_test_probe_command(
                container_id,
                test_file,
                language=language,
                parser_kind=parser_kind,
                metadata=metadata,
                parameters=parameters,
                baseline_container_id=(
                    baseline["baseline_container_id"]
                    if baseline is not None else None
                ),
                deadline=deadline,
            )
            command_sha256 = hashlib.sha256(command.encode("utf-8")).hexdigest()
            # With the rule on and a clean base present, the supervisor's
            # census is asked for on every play of a file with no accepted
            # outcome, also of a file absent at the clean base, where the
            # rule does not apply and a play under the leftover verdict
            # fails closed as before.  On a file with an accepted outcome it
            # is asked for only when that outcome was judged under the rule
            # (never with the accepted-path extension off) and its accepted
            # focused command is this play's.  A changed command still plays
            # and then fails the accepted command check below, with no
            # census.
            leftover_rule = (
                _BASE_LEFTOVER_RULE_ENABLED
                and baseline is not None
                and (
                    test_file not in accepted_outcomes
                    or (
                        test_file in judged_paths
                        and accepted_outcomes[test_file][0] == command_sha256
                    )
                )
            )
            start = time.monotonic()
            with (
                supervisor_census() if leftover_rule
                else contextlib.nullcontext()
            ) as candidate_sink:
                rc, probe_stdout, probe_stderr = _run_started_docker_exec(
                    container_id,
                    command,
                    deadline=deadline,
                )
            candidate_seconds = time.monotonic() - start
            wall_seconds += candidate_seconds
            executed += 1
            candidate_outcome = _parse_declared_probe_outcome(
                command,
                language=language,
                parser_kind=parser_kind,
                actual_returncode=rc,
                stdout=probe_stdout,
                stderr=probe_stderr,
            )
            if candidate_outcome.structurally_valid:
                reference_entries.append((
                    test_file,
                    command_sha256,
                    candidate_outcome.to_payload(),
                ))
            comparison: BaselineComparison | None = None
            baseline_state = "unavailable"
            clean_base_lines: list[str] = []
            leftover_judged = False
            accepted = accepted_outcomes.get(test_file)
            if accepted is not None:
                accepted_command_sha256, accepted_outcome = accepted
                if accepted_command_sha256 != command_sha256:
                    raise _DeclaredBaseUnavailable(
                        "accepted_command_changed",
                        "accepted verification focused command changed for "
                        f"path={test_file!r}"
                    )
                comparison = compare_outcomes(
                    candidate_outcome,
                    accepted_outcome,
                    expected_extra_tests=0,
                )
                baseline_state = "accepted_predecessor"
                if (
                    # A census was asked for: both switches are on, a clean
                    # base is present, and the file's entry is marked.
                    candidate_sink is not None
                    and baseline is not None
                    and test_file in judged_paths
                    and rc == _SUPERVISOR_LEFTOVER_RC
                    and not candidate_outcome.structurally_valid
                ):
                    (
                        comparison,
                        leftover_record,
                        judged_outcome,
                    ) = _judge_accepted_play_on_base_leftovers(
                        test_file,
                        accepted_outcome=accepted_outcome,
                        today=comparison,
                        command=command,
                        stdout=probe_stdout,
                        stderr=probe_stderr,
                        candidate_sink=candidate_sink,
                        candidate_seconds=candidate_seconds,
                        baseline=baseline,
                        language=language,
                        parser_kind=parser_kind,
                        metadata=metadata,
                        parameters=parameters,
                        gate_created_paths=gate_created_paths,
                        deadline=deadline,
                        residue_errors=baseline_residue_errors,
                    )
                    if leftover_record is not None:
                        for key, count in leftover_record.counts().items():
                            base_leftover_counts[key] = (
                                base_leftover_counts.get(key, 0) + count
                            )
                        clean_base_lines.append(leftover_record.line())
                        clean_base_lines.append(
                            f"path={test_file} note={leftover_record.note()}"
                        )
                    if judged_outcome is not None:
                        leftover_judged = True
                        baseline_state = "accepted_base_leftovers"
                        reference_entries.append((
                            test_file,
                            command_sha256,
                            _base_leftover_reference_payload(judged_outcome),
                        ))
                # The final comparison: today's, or the judged one.
                accepted_compared += 1
                preexisting_failures += comparison.preexisting_failures
            elif baseline is not None and candidate_outcome.structurally_valid:
                try:
                    baseline_state = _declared_container_path_state(
                        baseline["baseline_container_id"],
                        test_file,
                        deadline=deadline,
                    )
                except (OSError, ValueError) as exc:
                    raise _DeclaredBaseUnavailable(
                        "base_path_state", str(exc),
                    ) from exc
                if baseline_state == "safe":
                    identity = baseline_identity(
                        image_digest=baseline["image_digest"],
                        base_commit=baseline["base_commit"],
                        command=command,
                        language=language,
                        parser_hint=parser_kind,
                    )

                    # The plays this file's clean-base producer parsed, so an
                    # invalid outcome is told apart from a cached one.
                    produced: list[_CleanBasePlay] = []
                    residue_before = len(baseline_residue_errors)

                    def _produce_focused_baseline(
                        command: str = command,
                        produced: list[_CleanBasePlay] = produced,
                    ) -> TestOutcome | None:
                        play_start = time.monotonic()
                        deadline_bounded = (
                            deadline is not None
                            and deadline.expires_at - play_start
                            < float(_DEV_VERIFY_TIMEOUT_SEC)
                        )
                        baseline_rc, baseline_stdout, baseline_stderr = (
                            _run_started_docker_exec(
                                baseline["baseline_container_id"],
                                command,
                                deadline=deadline,
                            )
                        )
                        residue_error = _baseline_gate_residue_error(
                            baseline,
                            gate_created_paths,
                            deadline=deadline,
                        )
                        if residue_error:
                            baseline_residue_errors.append(residue_error)
                            return _invalid_baseline_outcome(
                                parser_kind,
                                residue_error,
                            )
                        parsed = _parse_declared_probe_outcome(
                            command,
                            language=language,
                            parser_kind=parser_kind,
                            actual_returncode=baseline_rc,
                            stdout=baseline_stdout,
                            stderr=baseline_stderr,
                        )
                        produced.append(_CleanBasePlay(
                            process_rc=baseline_rc,
                            outcome=parsed,
                            seconds=time.monotonic() - play_start,
                            cut_off=deadline_bounded and baseline_rc == 124,
                        ))
                        return parsed

                    (
                        baseline_outcome,
                        cache_hit,
                        cache_key,
                        cache_error,
                    ) = cached_baseline_outcome(
                        identity,
                        _produce_focused_baseline,
                    )
                    baseline_compared += 1
                    baseline_cache_hits += int(cache_hit)
                    if (
                        baseline_outcome is None
                        or not baseline_outcome.structurally_valid
                    ):
                        if len(baseline_residue_errors) > residue_before:
                            # Residue keeps its own path: the whole probe
                            # ends unavailable after the loop.
                            raise ValueError(
                                cache_error
                                or "focused clean-base outcome is invalid"
                            )
                        if baseline_outcome is None:
                            raise _DeclaredBaseUnavailable(
                                "cache",
                                cache_error
                                or "clean-base runner did not produce an "
                                "outcome",
                            )
                        if (
                            cache_hit
                            or not produced
                            or produced[-1].outcome is not baseline_outcome
                        ):
                            raise _DeclaredBaseUnavailable(
                                "cache",
                                "invalid clean-base outcome was not produced "
                                "by this play",
                            )
                        # The clean base's own play of the file was invalid:
                        # one more play, else the floor of the invalid plays.
                        (
                            comparison,
                            clean_base_record,
                            judged_counts,
                            second_hits,
                        ) = _judge_after_invalid_clean_base(
                            test_file,
                            command=command,
                            candidate_outcome=candidate_outcome,
                            identity=identity,
                            cache_key=cache_key,
                            producer=_produce_focused_baseline,
                            plays=produced,
                            residue_errors=baseline_residue_errors,
                            baseline=baseline,
                            language=language,
                            parser_kind=parser_kind,
                            metadata=metadata,
                            parameters=parameters,
                            deadline=deadline,
                        )
                        baseline_cache_hits += second_hits
                        for key, count in judged_counts.items():
                            clean_base_counts[key] = (
                                clean_base_counts.get(key, 0) + count
                            )
                        baseline_state = "unusable"
                        clean_base_lines.append(clean_base_record.line())
                        clean_base_lines.append(
                            f"path={test_file} note="
                            + (
                                _CLEAN_BASE_SECOND_PLAY_NOTE
                                if clean_base_record.judged
                                == "second_play_comparison"
                                else _clean_base_floor_note(
                                    clean_base_record, candidate_outcome,
                                )
                            )
                        )
                    else:
                        comparison = compare_outcomes(
                            candidate_outcome,
                            baseline_outcome,
                            expected_extra_tests=0,
                            cache_hit=cache_hit,
                            cache_key=cache_key,
                        )
                    preexisting_failures += comparison.preexisting_failures
                else:
                    baseline_absent += 1
            elif (
                candidate_sink is not None
                and baseline is not None
                and rc == _SUPERVISOR_LEFTOVER_RC
                and not candidate_outcome.structurally_valid
            ):
                (
                    comparison,
                    leftover_record,
                    judged_outcome,
                ) = _judge_candidate_on_base_leftovers(
                    test_file,
                    command=command,
                    stdout=probe_stdout,
                    stderr=probe_stderr,
                    candidate_sink=candidate_sink,
                    candidate_seconds=candidate_seconds,
                    baseline=baseline,
                    language=language,
                    parser_kind=parser_kind,
                    metadata=metadata,
                    parameters=parameters,
                    gate_created_paths=gate_created_paths,
                    deadline=deadline,
                    residue_errors=baseline_residue_errors,
                )
                if leftover_record is not None:
                    for key, count in leftover_record.counts().items():
                        base_leftover_counts[key] = (
                            base_leftover_counts.get(key, 0) + count
                        )
                    clean_base_lines.append(leftover_record.line())
                    clean_base_lines.append(
                        f"path={test_file} note={leftover_record.note()}"
                    )
                if judged_outcome is not None:
                    leftover_judged = True
                    baseline_state = "base_leftovers"
                    reference_entries.append((
                        test_file,
                        command_sha256,
                        _base_leftover_reference_payload(judged_outcome),
                    ))

            probe_rc = (
                comparison.effective_returncode
                if comparison is not None else candidate_outcome.returncode
            )
            hold = False
            if probe_rc == 0 and (
                candidate_outcome.structurally_valid or leftover_judged
            ):
                passed += 1
                status = (
                    comparison.mode
                    if comparison is not None else "passed"
                )
                if (
                    candidate_outcome.structurally_valid
                    and not leftover_judged
                    and candidate_outcome.returncode == 0
                    and (candidate_outcome.tests_run or 0) > 0
                ):
                    passed_with_tests[test_file] = int(
                        candidate_outcome.tests_run or 0
                    )
            elif (
                comparison is None
                and not leftover_judged
                and not clean_base_lines
                and not candidate_outcome.structurally_valid
                and _support_module_candidate(
                    test_file, language=language, parser_kind=parser_kind,
                )
                and jest_reported_no_tests(
                    probe_stdout,
                    probe_stderr,
                    rc,
                    shlex.split(command)[-1],
                )
            ):
                # Jest did not take this weak-named file.  It is counted after
                # the loop: it fails as below unless a declared test file of
                # its slice that passed with tests imports it.
                hold = True
                status = "structurally_invalid"
            else:
                failed += 1
                if (
                    not candidate_outcome.structurally_valid
                    or comparison is not None
                    and comparison.mode in {"unavailable", "incomparable"}
                ):
                    structural += 1
                    effective_rc = max(effective_rc, 2)
                    status = "structurally_invalid"
                else:
                    effective_rc = max(effective_rc, probe_rc, 1)
                    status = "failed"
            slot_start = len(diagnostics)
            reason = (
                comparison.reason
                if comparison is not None else candidate_outcome.structural_error
            )
            diagnostics.append(
                f"path={test_file} status={status} "
                f"parser={candidate_outcome.parser_kind} "
                f"tests_run={candidate_outcome.tests_run} "
                f"baseline={baseline_state} "
                f"comparison={comparison.mode if comparison else 'none'} "
                f"reason={reason[:500]}"
            )
            diagnostics.extend(clean_base_lines)
            if probe_rc != 0:
                output_tail = (probe_stdout + probe_stderr)[-1_500:]
                if output_tail:
                    diagnostics.append(
                        f"path={test_file} output_tail:\n{output_tail}"
                    )
            if hold:
                held.append((test_file, slot_start, len(diagnostics)))
        except (_RunnerDeadlineExceeded, _ContainedCommandNotStarted):
            # Neither is evidence about this file: the caller ends the
            # probes as a timeout or as unavailable.
            raise
        except _DeclaredBaseUnavailable as exc:
            # A clean-base fact: unavailable infrastructure for this file,
            # never a failure the model can act on.
            failed += 1
            structural += 1
            effective_rc = max(effective_rc, 2)
            base_unavailable += 1
            for key, count in exc.counts.items():
                clean_base_counts[key] = clean_base_counts.get(key, 0) + count
            if exc.record is not None:
                diagnostics.append(exc.record.line())
            diagnostics.append(
                f"path={test_file} status=clean_base_unavailable "
                f"kind={exc.kind} reason={exc.reason[:500]} "
                f"note={_CLEAN_BASE_UNAVAILABLE_NOTE}"
            )
        except (OSError, TypeError, ValueError) as exc:
            failed += 1
            structural += 1
            effective_rc = max(effective_rc, 2)
            diagnostics.append(
                f"path={test_file} status=runner_error "
                f"reason={str(exc)[:500]}"
            )
    if baseline_residue_errors:
        # The clean-base checkout no longer is one: no file comparison of
        # this run is evidence about the candidate.
        raise ValueError(baseline_residue_errors[0])
    if held:
        exempted, dropped = _decide_support_modules(
            container_id,
            parameters,
            held=held,
            passed_with_tests=passed_with_tests,
            deadline=deadline,
        )
        unexempted = len(held) - len(exempted)
        failed += unexempted
        structural += unexempted
        if unexempted:
            effective_rc = max(effective_rc, 2)
        # An exempted file is not an obligation, as a type-test file is not:
        # its line joins the header block and its play's lines are dropped.
        required -= len(exempted)
        executed -= len(exempted)
        diagnostics = [
            *diagnostics[:header_length],
            *exempted,
            *(
                line
                for index, line in enumerate(diagnostics)
                if index >= header_length and index not in dropped
            ),
        ]
    values = {
        "dev_verify_declared_test_files_required": float(required),
        "dev_verify_declared_test_files_executed": float(executed),
        "dev_verify_declared_test_files_passed": float(passed),
        "dev_verify_declared_test_files_failed": float(failed),
        "dev_verify_declared_test_files_structural_failures": float(structural),
        "dev_verify_declared_test_baseline_files_compared": float(
            baseline_compared
        ),
        "dev_verify_declared_test_baseline_files_absent": float(
            baseline_absent
        ),
        "dev_verify_declared_test_baseline_cache_hits": float(
            baseline_cache_hits
        ),
        "dev_verify_declared_test_preexisting_failures": float(
            preexisting_failures
        ),
        "dev_verify_declared_test_accepted_files_compared": float(
            accepted_compared
        ),
    }
    # Only when nonzero: a run whose every clean-base play is usable keeps
    # exactly the values above.
    clean_base_counts["dev_verify_declared_test_baseline_files_unavailable"] = (
        base_unavailable
    )
    for key in _CLEAN_BASE_COUNT_KEYS:
        if clean_base_counts.get(key, 0) > 0:
            values[key] = float(clean_base_counts[key])
    # The base-leftover rule's counts, likewise only when nonzero.
    for key in _BASE_LEFTOVER_COUNT_KEYS:
        if base_leftover_counts.get(key, 0) > 0:
            values[key] = float(base_leftover_counts[key])
    if base_unavailable:
        values["dev_verify_declared_probe_unavailable"] = 1.0
        values["dev_verify_infrastructure_unavailable"] = 1.0
    reference = accepted_verification_reference_payload(
        predecessor_surface=parameters[DECLARED_VERIFICATION_SURFACE_KEY],
        language=language,
        parser_kind=parser_kind,
        outcomes=reference_entries,
    )
    return (
        effective_rc,
        values,
        "\n".join(diagnostics),
        wall_seconds,
        reference,
    )


def _emit_kpi(
    stdout: Any,
    *,
    values: dict[str, float],
    wall_seconds: float,
    raw_output: str = "",
    test_observations: list[dict[str, Any]] | None = None,
    declared_verification_reference: dict[str, object] | None = None,
    repair_failure_set: dict[str, object] | None = None,
    clean_infrastructure_provenance: dict[str, object] | None = None,
    clean_probe_play: dict[str, object] | None = None,
    breach_observation_failure_payload: dict[str, str] | None = None,
    failing_test_ids: tuple[str, ...] = (),
    go_added_test_floor: dict[str, object] | None = None,
    go_test_file_dependencies: dict[str, object] | None = None,
    breach_rust_absence_diagnostics: dict[str, object] | None = None,
) -> None:
    payload = {
        "values": values,
        "wall_seconds": wall_seconds,
        "raw_output": raw_output,
    }
    bounded_ids = bounded_failing_test_ids(failing_test_ids)
    if bounded_ids:
        payload[FAILING_TEST_IDS_OUTPUT_KEY] = bounded_ids
    if test_observations is not None:
        payload["test_observations"] = test_observations
    if declared_verification_reference is not None:
        payload[DECLARED_VERIFICATION_REFERENCE_OUTPUT_KEY] = (
            declared_verification_reference
        )
    if repair_failure_set is not None:
        payload[REPAIR_FAILURE_SET_OUTPUT_KEY] = repair_failure_set
    if clean_infrastructure_provenance is not None:
        payload[CLEAN_INFRASTRUCTURE_PROVENANCE_KEY] = (
            clean_infrastructure_provenance
        )
    if clean_probe_play is not None:
        payload[CLEAN_PROBE_PLAY_KEY] = clean_probe_play
    if breach_observation_failure_payload is not None:
        payload[BREACH_OBSERVATION_FAILURE_KEY] = (
            breach_observation_failure_payload
        )
    if go_added_test_floor is not None:
        payload[GO_ADDED_TEST_FLOOR_KEY] = go_added_test_floor
    if go_test_file_dependencies is not None:
        payload[GO_TEST_FILE_DEPS_KEY] = go_test_file_dependencies
    if breach_rust_absence_diagnostics is not None:
        from crucible.common.runners.absent_code import ABSENCE_DIAGNOSTICS_KEY

        payload[ABSENCE_DIAGNOSTICS_KEY] = breach_rust_absence_diagnostics
    json.dump(payload, stdout)
    stdout.write("\n")


def _emit_runner_unavailable(
    stdout: Any,
    *,
    diagnostic: str,
    specific_flag: str,
    returncode: int = 2,
    runner_started: float | None = None,
    breach_observation_failure_payload: dict[str, str] | None = None,
) -> None:
    """Emit machine-readable setup unavailability before returning non-zero."""

    _emit_kpi(
        stdout,
        values={
            "returncode": float(returncode),
            "dev_verify_infrastructure_unavailable": 1.0,
            specific_flag: 1.0,
        },
        wall_seconds=(
            0.0
            if runner_started is None
            else time.monotonic() - runner_started
        ),
        raw_output=diagnostic,
        test_observations=[],
        breach_observation_failure_payload=breach_observation_failure_payload,
    )


def _unobserved_gate_failure(
    breach_observations: bool,
    diagnostic: str,
) -> dict[str, str] | None:
    """Type a gate run that Docker or the host ended before its observations.

    A breach round reads this envelope, not the infrastructure flag, to tell
    a gate that could not run from attack tests that need a repair turn.
    """

    if not breach_observations:
        return None
    return breach_observation_failure("infrastructure", diagnostic)


def _workspace_gate_options(
    profile: ContainerExecProfile,
) -> dict[str, Any]:
    """Return the keyword arguments that bind the gate to ``profile``.

    The DeepSWE profile needs none: its checkout is ``_CONTAINER_WORKSPACE``.
    Any other profile names its own workspace for the gate-created path
    scripts and itself for every contained exec.
    """

    if profile == DEEPSWE_EXEC_PROFILE:
        return {}
    return {
        "workspace_root": profile.workspace_destination,
        "profile": profile,
    }


def _non_default_workspace_refusal(
    profile: ContainerExecProfile,
    parameters: dict[str, Any],
    metadata: dict[str, Any],
    override: str,
) -> str:
    """Return why a gate on a non-DeepSWE workspace cannot run, or ``""``.

    The per-language default commands, the clean-base probes, the declared
    test probes, the exact breach observations, the runs a plan's recorded
    build settings add and the base evidence plays all address ``/app``.  On
    another workspace only a crucible-owned ``dev_verify_command`` runs, with
    the gate-created path cleanup, so none of those can address a directory
    the container does not have.

    A ``workspace_destination`` named in the metadata (the path the
    workflow's tools map to the checkout) must be the profile's workspace,
    and only the DeepSWE and ProgramBench authoring exec profiles are
    accepted: candidate test commands never run in a container of another
    kind, such as the reference-probe container.
    """

    named = metadata.get(
        "workspace_destination", profile.workspace_destination,
    )
    if named != profile.workspace_destination:
        return (
            f"deepswe_dev_verify: metadata names workspace {named!r}, but "
            f"the container profile's workspace is "
            f"{profile.workspace_destination!r}"
        )
    if profile == DEEPSWE_EXEC_PROFILE:
        return ""
    if profile != PROGRAMBENCH_EXEC_PROFILE:
        return (
            f"deepswe_dev_verify: profile {profile.name!r} is not an "
            "authoring exec profile the gate may run under"
        )
    try:
        validate_workspace_destination(
            profile.workspace_destination,
            other_mounts=(
                profile.logs_destination,
                profile.build_output_destination,
            ),
        )
    except ValueError as exc:
        return f"deepswe_dev_verify: {exc}"
    unsupported = [
        name
        for name, present in (
            ("dev_verify_command absent", not override),
            ("breach_observations", bool(parameters.get("breach_observations"))),
            (
                "clean-base metadata",
                any(
                    metadata.get(key) is not None and metadata.get(key) != ""
                    for key in (
                        "baseline_container_id", "image_digest", "base_commit",
                    )
                ),
            ),
            (
                DECLARED_VERIFICATION_SURFACE_KEY,
                DECLARED_VERIFICATION_SURFACE_KEY in parameters,
            ),
            # Recorded build settings add runs of the runner-owned Go form,
            # which addresses /app.
            (PLAN_BUILD_SETTINGS_KEY, PLAN_BUILD_SETTINGS_KEY in parameters),
            # A base evidence request plays the command on the clean base,
            # a DeepSWE container at /app.
            (
                FLAKY_BASE_EVIDENCE_REQUEST_KEY,
                FLAKY_BASE_EVIDENCE_REQUEST_KEY in parameters,
            ),
        )
        if present
    ]
    if unsupported:
        return (
            "deepswe_dev_verify: a gate on workspace "
            f"{profile.workspace_destination!r} runs only a "
            "dev_verify_command; unsupported: " + ", ".join(unsupported)
        )
    return ""


# Base evidence mode: commands that leave a clean-base play without a run.
_FLAKY_UNRUNNABLE_RCS = frozenset({
    CONTAINMENT_NOT_STARTED_RC,
    CONTAINMENT_UNUSABLE_RC,
    127,
})
# A further play starts only while twice the longest play so far plus this
# margin remains of the runner's window.
_FLAKY_TIME_MARGIN_SEC = 30.0


def _emit_flaky_base_evidence(
    stdout: Any,
    *,
    returncode: int,
    record: BaseEvidenceRecord,
    wall_seconds: float,
) -> int:
    """Write the one payload of the base evidence mode and return its rc."""

    found = sum(1 for entry in record.ids if entry.status == "found")
    values = {
        "returncode": float(returncode),
        FLAKY_BASE_EVIDENCE_VALUE: 1.0,
        f"{FLAKY_BASE_EVIDENCE_VALUE}_plays": float(len(record.plays)),
        f"{FLAKY_BASE_EVIDENCE_VALUE}_found": float(found),
    }
    if returncode == 2:
        values["dev_verify_infrastructure_unavailable"] = 1.0
        if record.status == "refused":
            values["dev_verify_runner_configuration_unavailable"] = 1.0
        else:
            values["dev_verify_baseline_unavailable"] = 1.0
    payload = {
        "values": values,
        "wall_seconds": wall_seconds,
        "raw_output": (
            f"flaky base evidence: status={record.status} "
            f"clean_after={str(record.clean_after).lower()} "
            f"plays={len(record.plays)} found={found}"
        ),
        FLAKY_BASE_EVIDENCE_OUTPUT_KEY: record_payload(record),
    }
    json.dump(payload, stdout)
    stdout.write("\n")
    return returncode


def _run_flaky_base_evidence(
    parameters: dict[str, Any],
    stdout: Any,
    *,
    language: str,
    metadata: dict[str, Any],
    command: str,
    container_id: str,
    gate_created_paths: tuple[str, ...],
    deadline: _RunnerDeadline,
    runner_started: float,
) -> int:
    """Play the gate's suite command on the clean base for requested ids.

    Each play is preceded by the clean-base producer's probe and followed by
    its residue removal.  The protocol gives every id a budget of exactly one
    play (``FLAKY_BASE_PLAYS_PER_CALL``), so a call plays the base once for
    all its ids; the workflow pairs each call with a play of the candidate
    and makes more calls for more plays.  A play that did not
    run, ended with another process status, parsed invalid or incomplete,
    or used another parser is no evidence and no failure of any id.  The
    baseline cache is never read or written, and the candidate's container
    is never used.  After the last play the clean base is probed once more;
    when it is not shown clean, nothing of the call counts.
    """

    def elapsed() -> float:
        return time.monotonic() - runner_started

    def refused() -> int:
        return _emit_flaky_base_evidence(
            stdout,
            returncode=2,
            record=BaseEvidenceRecord(
                status="refused",
                clean_after=False,
                base_identity=None,
                plays=(),
                ids=(),
            ),
            wall_seconds=elapsed(),
        )

    try:
        ids, budgets = parse_request(
            parameters.get(FLAKY_BASE_EVIDENCE_REQUEST_KEY)
        )
    except ValueError:
        return refused()
    if parameters.get("breach_observations") or any(
        key in parameters
        for key in (
            DECLARED_VERIFICATION_SURFACE_KEY,
            ACCEPTED_VERIFICATION_REFERENCE_KEY,
            PLAN_BUILD_SETTINGS_KEY,
        )
    ):
        return refused()
    budget = dict(zip(ids, budgets, strict=True))

    def id_entries(status: str, found: dict[str, IdEvidence], played):
        entries = []
        for test_id in ids:
            if budget[test_id] == 0:
                entries.append(BaseEvidenceId(
                    test_id, 0, 0, "not_requested", None,
                ))
            elif status not in {"complete", "time_exhausted"}:
                entries.append(BaseEvidenceId(
                    test_id, budget[test_id], played[test_id], status, None,
                ))
            elif test_id in found:
                entries.append(BaseEvidenceId(
                    test_id, budget[test_id], played[test_id], "found",
                    found[test_id],
                ))
            else:
                entries.append(BaseEvidenceId(
                    test_id,
                    budget[test_id],
                    played[test_id],
                    "not_found"
                    if played[test_id] == budget[test_id]
                    else "time_exhausted",
                    None,
                ))
        return tuple(entries)

    baseline, _baseline_error = _baseline_metadata(
        metadata,
        candidate_container_id=container_id,
    )
    if baseline is None:
        return _emit_flaky_base_evidence(
            stdout,
            returncode=2,
            record=BaseEvidenceRecord(
                status="base_unavailable",
                clean_after=False,
                base_identity=None,
                plays=(),
                ids=id_entries(
                    "base_unavailable", {}, {test_id: 0 for test_id in ids},
                ),
            ),
            wall_seconds=elapsed(),
        )
    raw_parser_hint = metadata.get("dev_verify_parser")
    parser_hint = (
        raw_parser_hint.strip()
        if isinstance(raw_parser_hint, str) and raw_parser_hint.strip()
        else None
    )
    identity = BaseIdentity(
        image_digest=baseline["image_digest"],
        base_commit=baseline["base_commit"],
        command_sha256=hashlib.sha256(command.encode("utf-8")).hexdigest(),
        language=language,
        parser=parser_hint or "",
    )
    raw_expected_parser = metadata.get(CLEAN_PARSER_KIND_KEY)
    expected_parser = (
        raw_expected_parser
        if isinstance(raw_expected_parser, str) and raw_expected_parser
        else None
    )
    played = {test_id: 0 for test_id in ids}
    found: dict[str, IdEvidence] = {}
    plays: list[BaseEvidencePlay] = []
    status = "complete"
    clean_after = False
    longest_play = 0.0
    first_parser: str | None = None
    try:
        while True:
            pending = [
                test_id for test_id in ids
                if test_id not in found and played[test_id] < budget[test_id]
            ]
            if not pending:
                break
            if plays and deadline.remaining() < (
                2.0 * longest_play + _FLAKY_TIME_MARGIN_SEC
            ):
                status = "time_exhausted"
                break
            if _probe_clean_baseline_container(baseline, deadline=deadline):
                status = "base_unavailable"
                break
            # Charged before it starts: a play that ends in an exception
            # still used the budget of every id it was made for.
            for test_id in pending:
                played[test_id] += 1
            started = time.monotonic()
            rc, exec_stdout, exec_stderr = _run_docker_exec(
                baseline["baseline_container_id"],
                command,
                deadline=deadline,
            )
            wall = time.monotonic() - started
            longest_play = max(longest_play, wall)
            residue_error = _baseline_gate_residue_error(
                baseline,
                gate_created_paths,
                deadline=deadline,
            )
            outcome = parse_test_outcome(
                language=language,
                command=command,
                actual_returncode=rc,
                stdout=exec_stdout,
                stderr=exec_stderr,
                parser_hint=parser_hint,
            )
            tests_run = outcome.tests_run
            if residue_error:
                reason = "gate_residue"
            elif rc not in {0, 1}:
                reason = "process_status"
            elif (
                not outcome.structurally_valid
                or not isinstance(tests_run, int)
                or tests_run <= 0
            ):
                reason = "invalid_parse"
            elif not outcome.failure_set_complete:
                reason = "incomplete_failure_set"
            elif (
                expected_parser is not None
                and outcome.parser_kind != expected_parser
            ) or (
                first_parser is not None
                and outcome.parser_kind != first_parser
            ):
                reason = "parser_differs"
            else:
                reason = "counted"
                first_parser = first_parser or outcome.parser_kind
            failing = [failure[0] for failure in outcome.failures]
            observed = bounded_failing_test_ids(failing)
            summary = dict(outcome.summary)
            play = BaseEvidencePlay(
                index=len(plays) + 1,
                process_returncode=rc,
                counted=reason == "counted",
                reason=reason,
                parser_kind=outcome.parser_kind,
                tests_run=tests_run,
                tests_failed=(
                    summary.get("tests_failed", 0)
                    + summary.get("tests_errored", 0)
                ),
                output_sha256=outcome.output_sha256,
                wall_seconds=wall,
                failing_ids=tuple(observed),
                failing_ids_truncated=observed != failing,
            )
            plays.append(play)
            if play.counted and isinstance(tests_run, int):
                by_id = {failure[0]: failure for failure in outcome.failures}
                for test_id in pending:
                    if test_id in by_id:
                        found[test_id] = IdEvidence(
                            play=play.index,
                            fingerprint=by_id[test_id][2],
                            output_sha256=play.output_sha256,
                            parser_kind=play.parser_kind,
                            tests_run=tests_run,
                            wall_seconds=wall,
                        )
            if residue_error or rc in _FLAKY_UNRUNNABLE_RCS:
                status = "base_unavailable"
                break
        clean_after = not _probe_clean_baseline_container(
            baseline,
            deadline=deadline,
        )
        if not clean_after:
            status = "base_unavailable"
    except _RunnerDeadlineExceeded:
        status, clean_after = "deadline", False
    except (OSError, _ContainedCommandNotStarted):
        status, clean_after = "base_unavailable", False
    entries = id_entries(status, found, played)
    if status == "deadline":
        returncode = 124
    elif status == "base_unavailable":
        returncode = 2
    elif all(
        entry.status in {"found", "not_requested"} for entry in entries
    ):
        returncode = 0
    else:
        returncode = 1
    return _emit_flaky_base_evidence(
        stdout,
        returncode=returncode,
        record=BaseEvidenceRecord(
            status=status,
            clean_after=clean_after,
            base_identity=identity,
            plays=tuple(plays),
            ids=entries,
        ),
        wall_seconds=elapsed(),
    )


def _run_dev_verify(
    parameters: dict[str, Any],
    stdout: Any,
    *,
    profile: ContainerExecProfile = DEEPSWE_EXEC_PROFILE,
) -> int:
    runner_started = time.monotonic()
    raw_metadata = parameters.get("deepswe_metadata")
    metadata = {} if raw_metadata is None else raw_metadata
    if not isinstance(metadata, dict):
        diagnostic = (
            "deepswe_dev_verify: ``deepswe_metadata`` must be a dict, "
            f"got {type(metadata).__name__}"
        )
        logger.error("%s", diagnostic)
        _emit_runner_unavailable(
            stdout,
            diagnostic=diagnostic,
            specific_flag="dev_verify_metadata_unavailable",
            runner_started=runner_started,
        )
        return 2

    # The dispatch language is threaded through deepswe_metadata by the
    # worker (``_build_run_architect_kwargs``) because the DeepSWE
    # starter spec carries no LanguagesConstraint, so _build_verify's
    # languages-injection path never sets a top-level ``language``. The
    # top-level read is a fallback for direct/unit invocations.
    raw_language = metadata.get("language") or parameters.get("language") or ""
    if not isinstance(raw_language, str):
        diagnostic = (
            "deepswe_dev_verify: language must be a string, "
            f"got {type(raw_language).__name__}"
        )
        logger.error("%s", diagnostic)
        _emit_runner_unavailable(
            stdout,
            diagnostic=diagnostic,
            specific_flag="dev_verify_language_unavailable",
            runner_started=runner_started,
        )
        return 2
    language = raw_language.strip().lower()
    try:
        parameters = for_language(parameters, language)
    except ValueError as exc:
        _emit_runner_unavailable(
            stdout,
            diagnostic=str(exc),
            specific_flag="dev_verify_language_unavailable",
            runner_started=runner_started,
        )
        return 2
    raw_metadata = parameters.get("deepswe_metadata")
    metadata = {} if raw_metadata is None else raw_metadata
    if not isinstance(metadata, dict):
        diagnostic = (
            "deepswe_dev_verify: language-specific ``deepswe_metadata`` "
            f"must be a dict, got {type(metadata).__name__}"
        )
        _emit_runner_unavailable(
            stdout,
            diagnostic=diagnostic,
            specific_flag="dev_verify_metadata_unavailable",
            runner_started=runner_started,
        )
        return 2
    try:
        deadline = _RunnerDeadline.from_parameters(parameters)
    except ValueError as exc:
        _emit_runner_unavailable(
            stdout,
            diagnostic=str(exc),
            specific_flag="dev_verify_runner_configuration_unavailable",
            runner_started=runner_started,
        )
        return 2
    # A crucible-owned per-project override (threaded by the worker from
    # dev_verify_overrides) wins over the per-language default — it's the
    # escape hatch for projects whose native orchestrator the default
    # bypasses, and it also rescues languages absent from _LANG_TO_COMMAND.
    # ``language`` is still read above for output-count parsing.
    raw_override = metadata.get("dev_verify_command")
    if raw_override is not None and not isinstance(raw_override, str):
        diagnostic = (
            "deepswe_dev_verify: dev_verify_command must be a string, "
            f"got {type(raw_override).__name__}"
        )
        _emit_runner_unavailable(
            stdout,
            diagnostic=diagnostic,
            specific_flag="dev_verify_runner_configuration_unavailable",
            runner_started=runner_started,
        )
        return 2
    override = (raw_override or "").strip()
    breach_observations = bool(parameters.get("breach_observations"))
    workspace_refusal = _non_default_workspace_refusal(
        profile, parameters, metadata, override,
    )
    if workspace_refusal:
        _emit_runner_unavailable(
            stdout,
            diagnostic=workspace_refusal,
            specific_flag="dev_verify_runner_configuration_unavailable",
            runner_started=runner_started,
        )
        return 2
    gate_options = _workspace_gate_options(profile)
    if language == "rust" and not override:
        try:
            command = _rust_breach_command(parameters)
        except ValueError as exc:
            _emit_runner_unavailable(
                stdout,
                diagnostic=str(exc),
                specific_flag="dev_verify_runner_configuration_unavailable",
                runner_started=runner_started,
            )
            return 2
    else:
        command = override or _LANG_TO_COMMAND.get(language)
    if command is None:
        diagnostic = (
            "deepswe_dev_verify: no project-native test command for "
            f"language {language!r} and no ``dev_verify_command`` override in "
            "deepswe_metadata. Supported languages: "
            f"{sorted(_LANG_TO_COMMAND)}. Register a "
            "per-project override in "
            "crucible.products.deepswe.dev_verify_overrides, or add an "
            "entry to _LANG_TO_COMMAND (calibrate against the pilot)."
        )
        logger.error("%s", diagnostic)
        _emit_runner_unavailable(
            stdout,
            diagnostic=diagnostic,
            specific_flag="dev_verify_language_unavailable",
            runner_started=runner_started,
        )
        return 2

    container_id = metadata.get("container_id")
    if (
        not isinstance(container_id, str)
        or _CONTAINER_REFERENCE_RE.fullmatch(container_id) is None
    ):
        diagnostic = (
            "deepswe_dev_verify: ``deepswe_metadata`` missing required "
            "valid ``container_id`` (got keys: "
            f"{sorted(str(key) for key in metadata)})"
        )
        logger.error("%s", diagnostic)
        _emit_runner_unavailable(
            stdout,
            diagnostic=diagnostic,
            specific_flag="dev_verify_container_unavailable",
            runner_started=runner_started,
        )
        return 2

    try:
        gate_created_paths = _validated_gate_created_paths(metadata)
    except ValueError as exc:
        _emit_runner_unavailable(
            stdout,
            diagnostic=f"deepswe_dev_verify: {exc}",
            specific_flag="dev_verify_runner_configuration_unavailable",
            runner_started=runner_started,
        )
        return 2

    # Base evidence mode, only on the workflow's own top-level request (no
    # Spec overlay can carry the key): clean-base plays of this command, no
    # candidate play.
    if FLAKY_BASE_EVIDENCE_REQUEST_KEY in parameters:
        return _run_flaky_base_evidence(
            parameters,
            stdout,
            language=language,
            metadata=metadata,
            command=command,
            container_id=str(container_id),
            gate_created_paths=gate_created_paths,
            deadline=deadline,
            runner_started=runner_started,
        )

    # The accepted plan's build settings: the gate runs its own command and
    # then the runner-owned Go form once more per setting.
    variant_builds: tuple[tuple[str, Any], ...] = ()
    settings_form: Any = None
    try:
        plan_settings = _plan_build_settings(parameters)
        if plan_settings:
            if language != "go":
                raise ValueError(
                    "recorded build settings are supported for Go gates "
                    f"only; language={language!r}"
                )
            settings_form = _go_gate_form(command)
            variant_builds = tuple(
                (setting, variant)
                for setting in plan_settings
                if (variant := settings_form.with_build_setting(setting))
                != settings_form
            )
    except ValueError as exc:
        diagnostic = f"deepswe_dev_verify: {exc}"
        _emit_runner_unavailable(
            stdout,
            diagnostic=diagnostic,
            specific_flag="dev_verify_build_settings_unavailable",
            runner_started=runner_started,
            breach_observation_failure_payload=_unobserved_gate_failure(
                breach_observations,
                diagnostic,
            ),
        )
        return 2

    # Recorded paths that do not exist now can only be created by the
    # commands of this invocation; those are removed again after them.
    restorable_paths: tuple[str, ...] = ()
    # A lib0 project's breach gate (read from the clean preflight's parser).
    lib0_gate = (
        breach_observations
        and language == "javascript"
        and metadata.get(CLEAN_PARSER_KIND_KEY) == "lib0"
    )
    lib0_attack: tuple[int, str, str, TestOutcome] | None = None
    try:
        if gate_created_paths:
            try:
                restorable_paths = _absent_gate_created_paths(
                    str(container_id),
                    gate_created_paths,
                    deadline=deadline,
                    **gate_options,
                )
            except (OSError, ValueError) as exc:
                diagnostic = f"deepswe_dev_verify: {exc}"
                _emit_runner_unavailable(
                    stdout,
                    diagnostic=diagnostic,
                    specific_flag="dev_verify_gate_residue_unavailable",
                    runner_started=runner_started,
                    breach_observation_failure_payload=(
                        _unobserved_gate_failure(
                            breach_observations,
                            diagnostic,
                        )
                    ),
                )
                return 2
        rc, exec_stdout, exec_stderr = _run_docker_exec(
            str(container_id),
            command,
            deadline=deadline,
            **_profile_option(profile),
        )
        if lib0_gate and rc not in {
            124, CONTAINMENT_NOT_STARTED_RC, CONTAINMENT_UNUSABLE_RC,
        }:
            # The suite never imports the attack file: the phase's gate is
            # the suite and the attack file alone under the runner's
            # harness, as two frames.  The suite above is the candidate's
            # own npm in the candidate's checkout, as in every JavaScript
            # gate; the harness and its package directory are the runner's
            # and the clean base's.
            try:
                attack_rc, attack_stdout, attack_stderr, attack_outcome = (
                    _lib0_attack_frame(
                        str(container_id),
                        metadata,
                        parameters.get("breach_test_file"),
                        deadline=deadline,
                    )
                )
            except _ContainedCommandNotStarted as exc:
                rc, exec_stdout, exec_stderr = (
                    CONTAINMENT_NOT_STARTED_RC, "", str(exc),
                )
            except _RunnerDeadlineExceeded as exc:
                attack_rc, attack_stdout, attack_stderr = 124, "", str(exc)
            except ValueError as exc:
                attack_rc, attack_stdout, attack_stderr = 2, "", str(exc)
                attack_outcome = _invalid_baseline_outcome(
                    "lib0", f"lib0 attack frame refused: {exc}",
                )
            if rc not in {
                CONTAINMENT_NOT_STARTED_RC, CONTAINMENT_UNUSABLE_RC,
            } and attack_rc == 124:
                # An attack that never returns is the gate command timing
                # out, as it is when the five package runners run the
                # attack inside the suite: the gate keeps rc 124 and is
                # judged, not unavailable.
                rc = 124
                attack_outcome = _invalid_baseline_outcome(
                    "lib0", "lib0 attack frame timed out",
                )
            if rc in {CONTAINMENT_NOT_STARTED_RC, CONTAINMENT_UNUSABLE_RC}:
                pass
            elif attack_rc in {
                CONTAINMENT_NOT_STARTED_RC, CONTAINMENT_UNUSABLE_RC,
            }:
                rc, exec_stdout, exec_stderr = (
                    attack_rc, attack_stdout, attack_stderr,
                )
            else:
                lib0_attack = (
                    attack_rc, attack_stdout, attack_stderr, attack_outcome,
                )
    except _RunnerDeadlineExceeded as exc:
        _emit_kpi(
            stdout,
            values={"returncode": 124.0},
            wall_seconds=time.monotonic() - runner_started,
            raw_output=str(exc),
            test_observations=[],
        )
        return 124
    except OSError as exc:
        # A host error around the contained command (helper cache, its lock,
        # the in-flight marker, spawning the Docker client) is not evidence
        # about the candidate, whether or not the command had started.
        diagnostic = (
            "deepswe_dev_verify: contained execution failed on the host: "
            f"{type(exc).__name__}: {exc}"
        )
        _emit_runner_unavailable(
            stdout,
            diagnostic=diagnostic,
            specific_flag="dev_verify_containment_unavailable",
            runner_started=runner_started,
            breach_observation_failure_payload=_unobserved_gate_failure(
                breach_observations,
                diagnostic,
            ),
        )
        return 2
    if exec_stdout:
        logger.info("deepswe_dev_verify: stdout (tail):\n%s", exec_stdout[-2000:])
    if exec_stderr:
        logger.info("deepswe_dev_verify: stderr (tail):\n%s", exec_stderr[-2000:])

    if rc == CONTAINMENT_NOT_STARTED_RC:
        # Docker or the supervisor failed before the command existed: this
        # command executed nothing the candidate wrote, so it has no outcome
        # to parse and nothing a model turn can act on.  The observer
        # commands of a breach round are not tried either; its gate ends
        # typed instead.
        _emit_kpi(
            stdout,
            values={
                "returncode": float(CONTAINMENT_NOT_STARTED_RC),
                "dev_verify_candidate_process_returncode": float(rc),
                "dev_verify_command_not_started": 1.0,
                "dev_verify_infrastructure_unavailable": 1.0,
            },
            wall_seconds=time.monotonic() - runner_started,
            raw_output=(exec_stdout + exec_stderr)[-_RAW_OUTPUT_LIMIT:],
            test_observations=[],
            breach_observation_failure_payload=_unobserved_gate_failure(
                breach_observations,
                _not_started_diagnostic(exec_stdout, exec_stderr),
            ),
        )
        return CONTAINMENT_NOT_STARTED_RC

    if rc == CONTAINMENT_UNUSABLE_RC:
        diagnostic = (exec_stdout + exec_stderr)[-_RAW_OUTPUT_LIMIT:]
        _emit_kpi(
            stdout,
            values={
                "returncode": float(CONTAINMENT_UNUSABLE_RC),
                "dev_verify_candidate_process_returncode": float(rc),
                "dev_verify_source_unusable": 1.0,
                "dev_verify_infrastructure_unavailable": 1.0,
            },
            wall_seconds=time.monotonic() - runner_started,
            raw_output=diagnostic,
            test_observations=[],
        )
        return CONTAINMENT_UNUSABLE_RC

    combined = exec_stdout + exec_stderr
    raw_parser_hint = metadata.get("dev_verify_parser")
    parser_hint = (
        raw_parser_hint.strip()
        if isinstance(raw_parser_hint, str) and raw_parser_hint.strip()
        else None
    )
    candidate = parse_test_outcome(
        language=language,
        command=command,
        actual_returncode=rc,
        stdout=exec_stdout,
        stderr=exec_stderr,
        parser_hint=parser_hint,
    )
    lib0_frames: tuple[TestOutcome, TestOutcome] | None = None
    if lib0_attack is not None:
        attack_rc, attack_stdout, attack_stderr, attack_outcome = lib0_attack
        lib0_frames = (candidate, attack_outcome)
        candidate = merge_lib0_frames(candidate, attack_outcome)
        combined += (
            f"\n[crucible lib0 attack frame rc={attack_rc}]\n"
            + attack_stdout + attack_stderr
        )
    clean_probe = metadata.get("dev_verify_clean_probe") is True
    proven_clean_flags = _validated_clean_infrastructure_flags(
        metadata,
        language=language,
        command=command,
    )
    values: dict[str, float] = {
        "dev_verify_candidate_process_returncode": float(rc),
        "dev_verify_candidate_returncode": float(candidate.returncode),
        **_outcome_values(candidate),
        **_candidate_infrastructure_values(
            language=language,
            process_returncode=rc,
            output=combined,
            parser_kind=candidate.parser_kind,
            clean_probe=clean_probe,
            proven_clean_flags=proven_clean_flags,
        ),
    }
    effective_rc = (
        rc if rc in {124, 127} else candidate.returncode
    )
    # With recorded settings, a breach round's attack tests are expected
    # only from the builds that compile the attack file.
    breach_inclusion: dict[str, bool] = {}
    breach_inclusion_error: BaseException | None = None
    if variant_builds and breach_observations:
        try:
            breach_inclusion = _go_breach_build_inclusion(
                str(container_id),
                parameters,
                (("", settings_form), *variant_builds),
                deadline=deadline,
            )
        except (
            _RunnerDeadlineExceeded,
            _ContainedCommandNotStarted,
            OSError,
            ValueError,
        ) as exc:
            breach_inclusion_error = exc

    def _expected_extra(setting: str) -> int:
        if not breach_inclusion.get(setting, True):
            return 0
        return _expected_breach_test_delta(parameters)

    comparison: BaselineComparison | None = None
    # The valid clean-base outcome ``compare_outcomes`` judged against.
    compared_baseline: TestOutcome | None = None
    baseline_attempted = False
    baseline, baseline_error = _baseline_metadata(
        metadata,
        candidate_container_id=str(container_id),
    )
    if baseline_error:
        effective_rc = 2
        comparison = BaselineComparison(
            mode="unavailable",
            effective_returncode=2,
            reason=baseline_error,
        )
    elif baseline is None:
        values["dev_verify_baseline_attempted"] = 0.0
    elif candidate.structurally_valid:
        baseline_attempted = True
        identity = baseline_identity(
            image_digest=baseline["image_digest"],
            base_commit=baseline["base_commit"],
            command=command,
            language=language,
            parser_hint=parser_hint,
        )

        def _produce_baseline() -> TestOutcome | None:
            probe_error = _probe_clean_baseline_container(
                baseline,
                deadline=deadline,
            )
            if probe_error:
                return _invalid_baseline_outcome(
                    parser_hint or language,
                    probe_error,
                )
            baseline_rc, baseline_stdout, baseline_stderr = _run_docker_exec(
                baseline["baseline_container_id"],
                command,
                deadline=deadline,
            )
            residue_error = _baseline_gate_residue_error(
                baseline,
                gate_created_paths,
                deadline=deadline,
            )
            if residue_error:
                return _invalid_baseline_outcome(
                    parser_hint or language,
                    residue_error,
                )
            return parse_test_outcome(
                language=language,
                command=command,
                actual_returncode=baseline_rc,
                stdout=baseline_stdout,
                stderr=baseline_stderr,
                parser_hint=parser_hint,
            )

        try:
            baseline_outcome, cache_hit, cache_key, cache_error = (
                cached_baseline_outcome(identity, _produce_baseline)
            )
        except _RunnerDeadlineExceeded as exc:
            comparison = BaselineComparison(
                mode="unavailable",
                effective_returncode=124,
                reason=str(exc),
            )
            effective_rc = 124
            values.update(_comparison_values(
                comparison,
                baseline_attempted=baseline_attempted,
            ))
        else:
            if (
                baseline_outcome is None
                or not baseline_outcome.structurally_valid
            ):
                comparison = BaselineComparison(
                    mode="unavailable",
                    effective_returncode=2,
                    reason=cache_error or "clean-base outcome is invalid",
                    cache_hit=cache_hit,
                    cache_key=cache_key,
                    baseline_returncode=(
                        baseline_outcome.returncode
                        if baseline_outcome is not None else None
                    ),
                )
            elif lib0_frames is not None:
                # The expected attack tests are counted against the attack
                # frame, the clean base's against the suite.
                comparison = compare_lib0_breach_outcomes(
                    *lib0_frames,
                    baseline_outcome,
                    expected_extra_tests=(
                        _expected_breach_test_delta(parameters)
                    ),
                    cache_hit=cache_hit,
                    cache_key=cache_key,
                )
            else:
                comparison = compare_outcomes(
                    candidate,
                    baseline_outcome,
                    expected_extra_tests=_expected_extra(""),
                    cache_hit=cache_hit,
                    cache_key=cache_key,
                )
                compared_baseline = baseline_outcome
            effective_rc = comparison.effective_returncode
            values.update(_comparison_values(
                comparison,
                baseline_attempted=baseline_attempted,
            ))
            if comparison.mode == "preexisting_only":
                # The generic build/verify layer treats tests_failed > 0 as a
                # partial failure independently of the process return code.
                values["dev_verify_candidate_tests_failed"] = values.get(
                    "tests_failed", 0.0
                )
                values["dev_verify_candidate_tests_errored"] = values.get(
                    "tests_errored", 0.0
                )
                values["tests_failed"] = 0.0
                values["tests_errored"] = 0.0
    elif baseline is not None:
        comparison = BaselineComparison(
            mode="incomparable",
            effective_returncode=effective_rc,
            reason="candidate outcome is structurally invalid",
        )
        values.update(_comparison_values(
            comparison,
            baseline_attempted=baseline_attempted,
        ))
    if comparison is not None and "dev_verify_baseline_attempted" not in values:
        values.update(_comparison_values(
            comparison,
            baseline_attempted=baseline_attempted,
        ))
    if comparison is not None and comparison.mode == "unavailable":
        values["dev_verify_infrastructure_unavailable"] = 1.0
    variant_runs: tuple[_GoBuildRun, ...] = ()
    variant_failing_ids: tuple[str, ...] = ()
    variant_diagnostic = ""
    if variant_builds:
        try:
            variant_result = _go_build_variant_runs(
                str(container_id),
                variant_builds,
                parser_hint=parser_hint,
                baseline=baseline,
                gate_created_paths=gate_created_paths,
                expected_extra={
                    setting: _expected_extra(setting)
                    for setting, _form in variant_builds
                },
                deadline=deadline,
            )
        except _RunnerDeadlineExceeded as exc:
            effective_rc = max(effective_rc, 124)
            values.update({
                "dev_verify_infrastructure_unavailable": 1.0,
                "dev_verify_build_settings_unavailable": 1.0,
            })
            variant_diagnostic = (
                "[crucible build setting run]\n"
                f"status=timeout reason={str(exc)[:500]}"
            )
        except (_ContainedCommandNotStarted, OSError, ValueError) as exc:
            effective_rc = max(effective_rc, 2)
            values["dev_verify_build_settings_unavailable"] = 1.0
            if rc != 124 or not isinstance(exc, _ContainedCommandNotStarted):
                values["dev_verify_infrastructure_unavailable"] = 1.0
            variant_diagnostic = (
                "[crucible build setting run]\n"
                f"status=runner_error reason={str(exc)[:500]}"
            )
        else:
            variant_runs = variant_result.runs
            variant_failing_ids = variant_result.failing_ids
            variant_diagnostic = variant_result.diagnostic
            effective_rc = max(effective_rc, variant_result.effective_rc)
            values["dev_verify_build_setting_runs"] = float(
                len(variant_result.runs)
            )
            values["dev_verify_build_setting_runs_failed"] = float(
                variant_result.failed
            )
            if variant_result.unavailable:
                values["dev_verify_infrastructure_unavailable"] = 1.0
    declared_diagnostic = ""
    declared_reference: dict[str, object] | None = None
    if DECLARED_VERIFICATION_SURFACE_KEY in parameters:
        try:
            (
                declared_rc,
                declared_values,
                declared_diagnostic,
                _declared_wall,
                declared_reference,
            ) = _run_declared_test_probes(
                str(container_id),
                parameters,
                language=language,
                parser_kind=candidate.parser_kind,
                baseline=baseline,
                gate_created_paths=gate_created_paths,
                deadline=deadline,
            )
            effective_rc = max(effective_rc, declared_rc)
            values.update(declared_values)
        except _RunnerDeadlineExceeded as exc:
            effective_rc = max(effective_rc, 124)
            values.update({
                "dev_verify_infrastructure_unavailable": 1.0,
                "dev_verify_declared_probe_unavailable": 1.0,
            })
            declared_diagnostic = (
                "[crucible declared-test verification]\n"
                f"status=timeout reason={str(exc)[:500]}"
            )
        except (
            _ContainedCommandNotStarted,
            OSError,
            TypeError,
            ValueError,
        ) as exc:
            effective_rc = max(effective_rc, 2)
            values.update({
                "dev_verify_declared_probe_unavailable": 1.0,
                "dev_verify_declared_test_files_required": 0.0,
                "dev_verify_declared_test_files_executed": 0.0,
                "dev_verify_declared_test_files_passed": 0.0,
                "dev_verify_declared_test_files_failed": 1.0,
                "dev_verify_declared_test_files_structural_failures": 1.0,
            })
            # A later command that never started is the exception after a
            # gate command that timed out: the timeout stays attributed to
            # the candidate, and the command is only reported.
            if rc != 124 or not isinstance(exc, _ContainedCommandNotStarted):
                values["dev_verify_infrastructure_unavailable"] = 1.0
            declared_diagnostic = (
                "[crucible declared-test verification]\n"
                f"path=<surface> status=runner_error reason={str(exc)[:500]}"
            )
    floor_diagnostic = ""
    floor_record: dict[str, object] | None = None
    if language == "go" and DECLARED_VERIFICATION_SURFACE_KEY in parameters:
        try:
            go_test_files = _declared_go_test_files(parameters)
            if go_test_files:
                floor_rc, floor_values, floor_diagnostic, floor_record = (
                    _go_added_test_floor(
                        str(container_id),
                        go_test_files,
                        runs=(
                            _GoBuildRun(
                                "", _go_gate_form(command), candidate,
                                exec_stdout,
                            ),
                            *variant_runs,
                        ),
                        baseline=baseline,
                        plan_settings=plan_settings,
                        deadline=deadline,
                    )
                )
                effective_rc = max(effective_rc, floor_rc)
                values.update(floor_values)
        except _RunnerDeadlineExceeded as exc:
            effective_rc = max(effective_rc, 124)
            values.update({
                "dev_verify_infrastructure_unavailable": 1.0,
                "dev_verify_go_added_test_floor_unavailable": 1.0,
            })
            floor_diagnostic = (
                "[crucible added-test floor]\n"
                f"status=timeout reason={str(exc)[:500]}"
            )
        except (
            _ContainedCommandNotStarted,
            OSError,
            TypeError,
            ValueError,
        ) as exc:
            # The runner, the toolchain or the clean base did not answer as
            # the floor requires: no evidence about the candidate either way.
            effective_rc = max(effective_rc, 2)
            values.update({
                "dev_verify_go_added_test_floor_unavailable": 1.0,
                "dev_verify_go_added_test_floor_structural_failures": 1.0,
            })
            if rc != 124 or not isinstance(exc, _ContainedCommandNotStarted):
                values["dev_verify_infrastructure_unavailable"] = 1.0
            floor_diagnostic = (
                "[crucible added-test floor]\n"
                f"status=runner_error reason={str(exc)[:500]}"
            )
    deps_diagnostic = ""
    deps_record: dict[str, object] | None = None
    if language == "go" and DECLARED_VERIFICATION_SURFACE_KEY in parameters:
        try:
            deps_enabled = _go_test_file_deps_enabled(metadata)
        except ValueError as exc:
            deps_enabled = False
            effective_rc = max(effective_rc, 2)
            values.update({
                "dev_verify_infrastructure_unavailable": 1.0,
                "dev_verify_runner_configuration_unavailable": 1.0,
            })
            deps_diagnostic = (
                "[crucible added test files depend on each other]\n"
                f"status=runner_error reason={str(exc)[:500]}"
            )
        try:
            declared_go = (
                _declared_go_test_files(parameters) if deps_enabled else ()
            )
            if declared_go and rc == 124:
                # The gate command timed out: the gate fails as it is, and no
                # later command may turn that into an unavailable gate.
                values["dev_verify_go_test_deps_skipped_after_timeout"] = 1.0
            elif declared_go:
                deps_rc, deps_values, deps_diagnostic, deps_record = (
                    _go_test_file_dependency_check(
                        str(container_id),
                        declared_go,
                        baseline=baseline,
                        command=command,
                        candidate=candidate,
                        deadline=deadline,
                    )
                )
                effective_rc = max(effective_rc, deps_rc)
                values.update(deps_values)
        except _RunnerDeadlineExceeded as exc:
            effective_rc = max(effective_rc, 124)
            values["dev_verify_go_test_deps_unavailable"] = 1.0
            if rc != 124:
                values["dev_verify_infrastructure_unavailable"] = 1.0
            deps_diagnostic = (
                "[crucible added test files depend on each other]\n"
                f"status=timeout reason={str(exc)[:500]}"
            )
        except (
            _ContainedCommandNotStarted,
            OSError,
            TypeError,
            ValueError,
        ) as exc:
            # The runner, Git, the toolchain, the clean base or the scanner
            # did not answer as the check requires: never a pass.
            effective_rc = max(effective_rc, 2)
            values.update({
                "dev_verify_go_test_deps_unavailable": 1.0,
                "dev_verify_go_test_deps_incomplete": 1.0,
            })
            if rc != 124 or not isinstance(exc, _ContainedCommandNotStarted):
                values["dev_verify_infrastructure_unavailable"] = 1.0
            deps_diagnostic = (
                "[crucible added test files depend on each other]\n"
                f"status=runner_error reason={str(exc)[:500]}"
            )
    if (
        clean_probe
        and values.get("dev_verify_infrastructure_unavailable") == 1.0
    ):
        # Clean-checkout infrastructure evidence is a setup failure even when
        # differential comparison would otherwise forgive identical candidate
        # and baseline outcomes as preexisting. Never admit paid model
        # transport behind such a preflight.
        effective_rc = 2
        values["dev_verify_clean_probe_unavailable"] = 1.0
    values["returncode"] = float(effective_rc)
    # raw_output mirrors the language-runner contract (python.py:176,
    # rust.py:155): combined stdout+stderr tail, capped to the tier repair
    # diagnostic budget.
    # breach.py::_extract_pytest_output reads this top-level key to give
    # the Defender round-over-round test feedback.
    observations = None
    observation_error: str | None = None
    observation_failure_payload: dict[str, str] | None = None
    # A one-package attack file that did not compile gives repairable
    # records, not an observation failure; its gate output is still kept
    # compiler errors first for the repair turn.
    rust_compile_failures: list[str] = []
    rust_absence_diagnostics: list[dict[str, object]] = []
    if breach_observations:
        from crucible.common.runners.observations import filter_test_observations

        try:
            if language == "python":
                raw_observations = _python_exact_observations(
                    str(container_id), parameters, deadline=deadline,
                )
            elif language == "rust":
                raw_observations = _rust_exact_observations(
                    str(container_id), parameters, deadline=deadline,
                    compile_failures=rust_compile_failures,
                    absence_diagnostics=rust_absence_diagnostics,
                )
            elif language == "go" and variant_builds:
                raw_observations = _go_exact_observations(
                    str(container_id), parameters, deadline=deadline,
                    builds=(("", settings_form), *variant_builds),
                    inclusion=breach_inclusion,
                    inclusion_error=breach_inclusion_error,
                )
            elif language == "go":
                raw_observations = _go_exact_observations(
                    str(container_id), parameters, deadline=deadline,
                )
            elif language in {"javascript", "typescript"}:
                raw_observations = _javascript_exact_observations(
                    str(container_id),
                    parameters,
                    parser_kind=candidate.parser_kind,
                    deadline=deadline,
                )
            else:
                raise ValueError(
                    "breach observations require an exact runner adapter; "
                    f"language={language!r} is unsupported"
                )
            observations = filter_test_observations(
                raw_observations,
                parameters.get("breach_attack_ids"),
                language=language,
            )
        except _RunnerDeadlineExceeded as exc:
            observations = []
            observation_error = str(exc)
            observation_failure_payload = breach_observation_failure(
                "infrastructure",
                exc,
            )
            effective_rc = max(effective_rc, 124)
            values["returncode"] = float(effective_rc)
        except (_ContainedCommandNotStarted, OSError) as exc:
            observations = []
            observation_error = str(exc)
            observation_failure_payload = breach_observation_failure(
                "infrastructure",
                f"{type(exc).__name__}: {exc}",
            )
            effective_rc = max(effective_rc, 2)
            values["returncode"] = float(effective_rc)
        except ValueError as exc:
            observations = []
            observation_error = str(exc)
            observation_failure_payload = breach_observation_failure(
                "channel",
                exc,
            )
            effective_rc = max(effective_rc, 2)
            values["returncode"] = float(effective_rc)
    residue_diagnostic = ""
    if restorable_paths:
        # Every candidate command of this invocation has run.  What exists
        # now of the paths that were absent before them is their residue.
        try:
            removed_paths = _remove_gate_created_paths(
                str(container_id),
                restorable_paths,
                deadline=deadline,
                **gate_options,
            )
        except _RunnerDeadlineExceeded as exc:
            # Nothing is removed after the workflow-owned window; the run is
            # a timeout and the journal deals with what was left.
            effective_rc = max(effective_rc, 124)
            values["returncode"] = float(effective_rc)
            residue_diagnostic = f"status=not_removed reason={str(exc)[:500]}"
        except (OSError, ValueError) as exc:
            # A gate whose own residue stays in the checkout is neither a
            # pass nor evidence against the slice.  A gate command that timed
            # out is the exception: the timeout stays attributed to the
            # candidate, and the failed removal is only reported.  Every
            # other status of the gate command, that of a gate whose tests
            # failed included, sets ``dev_verify_infrastructure_unavailable``
            # here.  Tier files such a slice ``dev_verify_unavailable`` and,
            # once its transaction is restored, halts ``slice_inconclusive``.
            effective_rc = max(effective_rc, 2)
            values.update({
                "returncode": float(effective_rc),
                "dev_verify_gate_residue_unavailable": 1.0,
            })
            if rc != 124:
                values["dev_verify_infrastructure_unavailable"] = 1.0
            residue_diagnostic = f"status=unavailable reason={str(exc)[:500]}"
        else:
            values["dev_verify_gate_created_paths_removed"] = float(
                removed_paths
            )
    if (
        observation_error or rust_compile_failures
    ) and not candidate.structurally_valid:
        # The candidate's own gate command did not produce a parseable run
        # (a compile error, typically), so the observer's failure is a
        # consequence of it.  Keep the gate's output ahead of the observer
        # line, its compiler errors first: a breach repair turn needs every
        # error, not only the observer's capped tail.
        observer_part = (
            "\n[crucible exact observer]\n" + observation_error
            if observation_error else ""
        )
        note_part = _diagnostic_output("", candidate, comparison)
        gate_part = _errors_first_output(
            combined,
            _RAW_OUTPUT_LIMIT - len(note_part) - len(observer_part),
        )
        raw_diagnostic = (
            gate_part + note_part + observer_part
        )[-_RAW_OUTPUT_LIMIT:]
    else:
        raw_diagnostic = (
            observation_error
            or _diagnostic_output(combined, candidate, comparison)
        )
    if declared_diagnostic:
        raw_diagnostic = (
            raw_diagnostic + "\n" + declared_diagnostic
        )[-_RAW_OUTPUT_LIMIT:]
    if variant_diagnostic:
        raw_diagnostic = (
            raw_diagnostic + "\n" + variant_diagnostic
        )[-_RAW_OUTPUT_LIMIT:]
    if floor_diagnostic:
        raw_diagnostic = (
            raw_diagnostic + "\n" + floor_diagnostic
        )[-_RAW_OUTPUT_LIMIT:]
    if deps_diagnostic:
        raw_diagnostic = (
            raw_diagnostic + "\n" + deps_diagnostic
        )[-_RAW_OUTPUT_LIMIT:]
    if residue_diagnostic:
        raw_diagnostic = (
            raw_diagnostic
            + "\n[crucible gate-created paths]\n"
            + residue_diagnostic
        )[-_RAW_OUTPUT_LIMIT:]
    try:
        deadline.remaining()
    except _RunnerDeadlineExceeded as exc:
        effective_rc = max(effective_rc, 124)
        values["returncode"] = float(effective_rc)
        raw_diagnostic = (
            raw_diagnostic + "\n[crucible runner deadline]\n" + str(exc)
        )[-_RAW_OUTPUT_LIMIT:]
    repair_failure_set = _repair_failure_set_payload(
        effective_rc=effective_rc,
        values=values,
        candidate=candidate,
        command=command,
        declared_reference=declared_reference,
    )
    _emit_kpi(
        stdout,
        values=values,
        wall_seconds=time.monotonic() - runner_started,
        raw_output=raw_diagnostic,
        test_observations=observations,
        declared_verification_reference=declared_reference,
        repair_failure_set=repair_failure_set,
        clean_infrastructure_provenance=(
            _clean_infrastructure_provenance(
                language=language,
                command=command,
                values=values,
            )
            if clean_probe
            else None
        ),
        clean_probe_play=(
            _clean_probe_play_record(
                process_returncode=rc,
                candidate=candidate,
                baseline=compared_baseline,
                comparison=comparison,
            )
            if clean_probe
            else None
        ),
        breach_observation_failure_payload=observation_failure_payload,
        failing_test_ids=(
            *(
                comparison.regressed_failure_ids
                if comparison is not None and comparison.mode == "regressed"
                else ()
            ),
            *variant_failing_ids,
        ),
        go_added_test_floor=floor_record,
        go_test_file_dependencies=deps_record,
        breach_rust_absence_diagnostics=(
            rust_absence_diagnostics[0]
            if len(rust_absence_diagnostics) == 1 else None
        ),
    )

    return effective_rc


def main(
    stdin: object = None,
    stdout: object = None,
    *,
    profile: ContainerExecProfile = DEEPSWE_EXEC_PROFILE,
) -> int:
    """Entry point. Reads BenchConfig JSON on stdin, runs the project's
    own tests inside the authoring container, writes KPI JSON on stdout.

    ``profile`` is the authoring container's containment profile, chosen by
    the calling code and never by BenchConfig; its workspace is the gate's
    working checkout.  The registered runner keeps the DeepSWE profile.
    """
    stdin_obj = stdin if stdin is not None else sys.stdin
    stdout_obj = stdout if stdout is not None else sys.stdout

    try:
        cfg = json.loads(stdin_obj.read())
    except (
        OSError,
        RecursionError,
        TypeError,
        UnicodeError,
        json.JSONDecodeError,
    ) as e:
        diagnostic = (
            "deepswe_dev_verify: BenchConfig stdin parse failed: "
            f"{type(e).__name__}: {e}"
        )
        logger.error("%s", diagnostic)
        _emit_runner_unavailable(
            stdout_obj,
            diagnostic=diagnostic,
            specific_flag="dev_verify_runner_protocol_unavailable",
        )
        return 2

    if not isinstance(cfg, dict):
        _emit_runner_unavailable(
            stdout_obj,
            diagnostic="deepswe_dev_verify: BenchConfig must be an object",
            specific_flag="dev_verify_runner_protocol_unavailable",
        )
        return 2
    raw_parameters = cfg.get("parameters")
    parameters = {} if raw_parameters is None else raw_parameters
    if not isinstance(parameters, dict):
        _emit_runner_unavailable(
            stdout_obj,
            diagnostic=(
                "deepswe_dev_verify: BenchConfig parameters must be an "
                f"object, got {type(parameters).__name__}"
            ),
            specific_flag="dev_verify_runner_protocol_unavailable",
        )
        return 2
    role = parameters.get("role", "dev_verify")
    if role not in ("dev_verify", "verify"):
        # ``verify`` tolerated only because _build_verify injects the
        # role name it dispatched under; the dev_verify role maps here.
        logger.error(
            "deepswe_dev_verify: role=%r not supported by this runner. "
            "The dataset gate is crucible.products.deepswe.runners."
            "deepswe_verifier; this runner serves the dev_verify role.",
            role,
        )
        _emit_runner_unavailable(
            stdout_obj,
            diagnostic=(
                "deepswe_dev_verify: unsupported runner role "
                f"{role!r}"
            ),
            specific_flag="dev_verify_runner_protocol_unavailable",
        )
        return 2

    return _run_dev_verify(parameters, stdout_obj, profile=profile)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
