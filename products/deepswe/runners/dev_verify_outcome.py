# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Strict public-suite outcomes and clean-base comparison for DeepSWE.

This module deliberately knows nothing about the hidden DeepSWE verifier.  It
parses only project-native development-test output and can cache one outcome
from a separately managed, pristine authoring container.  The cache identity
binds the immutable image, base commit, exact suite command, language, and
parser schema so stale evidence cannot be reused after any executable input
changes.
"""

from __future__ import annotations

import dataclasses
import fcntl
import hashlib
import json
import os
from pathlib import Path
import posixpath
import re
import tempfile
import unicodedata
from typing import Callable, Iterable


PARSER_SCHEMA = "crucible.deepswe.dev-verify-outcome.v6"
BASELINE_CACHE_SCHEMA = "crucible.deepswe.dev-verify-baseline.v1"
_CACHE_ENV = "CRUCIBLE_DEEPSWE_BASELINE_CACHE"
_MAX_FAILURES = 2_048
_MAX_FAILURE_FIELD_CHARS = 4_096
_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
# rustc names a panicking thread with its id, which differs in every run:
# "thread 'quote' (8368) panicked at vm/tests/surround.rs:22:44:".
_VOLATILE_RE = re.compile(
    r"(?:0x[0-9a-fA-F]+|\b\d+(?:\.\d+)?(?:ms|s)\b|\(\d+\)(?= panicked at\b))"
)
# Source positions move with every edit above a failing line, so a failure
# that is otherwise unchanged is compared without them. Only three forms are
# masked, and only their numbers; the path, the function and the message stay.
# A file reference "path.ext:L" or "path.ext:L:C", for these extensions only:
_SOURCE_EXTENSIONS = (
    "c", "cc", "cjs", "coffee", "cpp", "cs", "cts", "cxx", "go", "h", "hpp",
    "java", "js", "jsx", "kt", "mjs", "mts", "php", "py", "pyi", "rb", "rs",
    "scala", "svelte", "swift", "ts", "tsx", "vue",
)
_FILE_POSITION_RE = re.compile(
    r"(?<=\w)(?P<ext>\.(?:" + "|".join(_SOURCE_EXTENSIONS) + r"))"
    r":\d+(?P<column>:\d+)?"
)
# A Python frame: 'File "tests/test_api.py", line 12, in test_contract'.
_PYTHON_FRAME_LINE_RE = re.compile(r'(?P<frame>\bFile "[^"\n]*", line )\d+')
# The Rust test harness: "panicked at src/parse.rs:22:44:". A quoted message
# after the words is the older form and stays in whole.
_RUST_PANIC_POSITION_RE = re.compile(
    r"(?P<site>\bpanicked at (?![\"'])\S+?):\d+:\d+"
)
_COUNT_RE = re.compile(
    r"(?P<count>\d{1,9})\s+"
    r"(?P<kind>passed|failed|errors?|skipped|xfailed|xpassed|deselected|"
    r"warnings?|reruns?|pending|todo)",
    re.IGNORECASE,
)
_PYTEST_TERMINAL_RE = re.compile(
    r"^(?:=+\s*)?(?P<counts>.+?)\s+in\s+"
    r"\d+(?:\.\d+)?(?:s|\s+seconds?)(?:\s+\([^\n]*\))?\s*(?:=+)?$",
    re.IGNORECASE,
)
_PYTEST_SUMMARY_HEADER_RE = re.compile(
    r"^=+\s+short test summary info\s+=+$", re.IGNORECASE
)
_PYTEST_FAILURE_RE = re.compile(r"^(FAILED|ERROR)\s+(.+)$")
_PYTEST_INCOMPLETE_FAILURE_SET_RE = re.compile(
    r"^!+\s*(?:stopping after \d+ failures?|"
    r"Interrupted:\s+\d+ errors? during collection)\s*!+$",
    re.IGNORECASE,
)
_LIBTEST_RESULT_RE = re.compile(
    r"^test result:\s+(?P<status>ok|FAILED)\.\s+"
    r"(?P<passed>\d{1,9}) passed;\s+"
    r"(?P<failed>\d{1,9}) failed;\s+"
    r"(?P<ignored>\d{1,9}) ignored(?:;|$)",
    re.IGNORECASE,
)
# "test quote ... FAILED", or under `cargo test --quiet` "quote --- FAILED".
_LIBTEST_FAILURE_RE = re.compile(
    r"^(?:test\s+(.+?)\s+\.\.\.\s+FAILED|(\S.*?) --- FAILED)$"
)
_LIBTEST_FAILURE_BODY_RE = re.compile(r"^----\s+(.+?)\s+stdout\s+----$")
_CARGO_RUNNING_RE = re.compile(r"^\s*Running\s+(.+?)\s*$")
_CARGO_DOC_TEST_RE = re.compile(r"^\s*Doc-tests\s+(.+?)\s*$")
_JEST_TESTS_RE = re.compile(r"^Tests:\s+(?P<body>.+)$", re.IGNORECASE)
_JEST_FAILURE_RE = re.compile(r"^\s*●\s+(.+?)\s*$")
# A suite's result line, e.g. "FAIL test/jest/defaults.js (33.42 s)" or,
# under --logHeapUsage, "FAIL test/jest/defaults.js (130 MB heap size)"; the
# slow-suite time (jest 25 and older print it as "(5.123s)") and the heap
# are not part of the file's name.
_JEST_TIME = r"\d+(?:\.\d+)? ?m?s"
_JEST_HEAP = r"\d+ MB heap size"
_JEST_FILE_RE = re.compile(
    r"^(?:PASS|FAIL) (?P<file>\S.*?)"
    rf"(?: \((?:{_JEST_TIME}|{_JEST_HEAP}|{_JEST_TIME}, {_JEST_HEAP})\))?$"
)
# Lines after which no failure block continues: jest's repeat of every
# failure, its terminal suite count, and its own notice of a worker it killed,
# which it prints wherever the run happens to be.
_JEST_BLOCK_END_RE = re.compile(
    r"^(?:Summary of all failing tests|Test Suites: .*|"
    r"A worker process has failed to exit gracefully .*)$"
)
# Jest's Tests line does not count a suite that failed to load.
_JEST_SUITE_FAILED_TITLE = "Test suite failed to run"
_VITEST_TESTS_RE = re.compile(
    r"^\s*Tests\s+(?P<body>.+?)\s+\((?P<total>\d{1,9})\)\s*$",
    re.IGNORECASE,
)
_VITEST_FAILURE_RE = re.compile(r"^\s*FAIL\s{1,}(.+?)\s*$")
# Mocha prints a wall-clock difference, negative when the clock steps back.
_MOCHA_DURATION = r"-?\d+(?:\.\d+)?(?:ms|s|m|h|d|w|y)"
_MOCHA_PASSING_RE = re.compile(
    rf"^ {{2}}(?P<count>\d{{1,9}}) passing \({_MOCHA_DURATION}\)$"
)
_MOCHA_FAILING_RE = re.compile(r"^ {2}(?P<count>\d{1,9}) failing$")
_MOCHA_PENDING_RE = re.compile(r"^ {2}(?P<count>\d{1,9}) pending$")
_MOCHA_SUMMARY_PREFIX_RE = re.compile(
    r"^ {0,2}\d{1,9} (?:passing|failing|pending)\b"
)
_MOCHA_FAILURE_RE = re.compile(
    r"^ {2}(?P<number>\d{1,9})\) (?P<headline>\S.*?)\s*$"
)
_TAP_VERSION_RE = re.compile(r"^\s*TAP version 13\s*$", re.IGNORECASE)
_TAP_SUBTEST_RE = re.compile(r"^(?P<indent> *)# Subtest:\s*(?P<title>.+?)\s*$")
_TAP_RESULT_RE = re.compile(
    r"^(?P<indent> *)(?P<result>ok|not ok)\s+\d+"
    r"(?:\s*-\s*(?P<title>.*?))?\s*$",
    re.IGNORECASE,
)
_TAP_DIRECTIVE_RE = re.compile(
    r"\s+#\s*(?P<directive>SKIP|TODO)\b.*$", re.IGNORECASE
)
_TAP_SUMMARY_RE = re.compile(
    r"^\s*#\s*(?P<kind>tests|suites|pass|fail|cancelled|skip|skipped|todo)"
    r"\s+(?P<count>\d{1,9})\s*$",
    re.IGNORECASE,
)
_TAP_TYPE_RE = re.compile(r"^\s*type:\s*['\"]?(?P<type>test|suite)['\"]?\s*$")
_TAP_LOCATION_RE = re.compile(
    r"^\s*location:\s*['\"]?(?P<location>.+?)['\"]?\s*$"
)
# The ava-tap runner prints its plan once, at column 0, after its results.
_AVA_TAP_PLAN_RE = re.compile(r"^1\.\.(?P<count>\d{1,9})\s*$")
_TAP_BAIL_OUT_RE = re.compile(r"^\s*Bail out!")
# The only directive forms the runner was seen to print: the last token, in
# upper case, with nothing after it. Used with fullmatch.
_AVA_TAP_EXACT_DIRECTIVE_RE = re.compile(r"\s+# (?P<directive>SKIP|TODO)")
# Directive-shaped text on a line that is not a result line.
_AVA_TAP_STRAY_DIRECTIVE_RE = re.compile(
    r"\s+#\s*(?P<directive>SKIP|TODO)\b.*$", re.IGNORECASE
)
# lib0/testing names a test by its module key and its uncamelized function
# name, which holds no colon.
_LIB0_HEADER_RE = re.compile(
    r"^\[(?P<number>\d{1,9})/(?P<total>\d{1,9})\] "
    r"(?P<module>\S.*?): (?P<name>[^:]+)$"
)
_LIB0_STATUS_RE = re.compile(r"^(?P<status>Success|Failure|Skipped): (?P<rest>.*)$")
_LIB0_TERMINAL_RE = re.compile(
    r"^(?:All tests successful!(?: in .+)?|> (?P<failed>\d{1,9}) tests? failed)$"
)


@dataclasses.dataclass(frozen=True)
class TestOutcome:
    """One structurally validated project-suite result."""

    parser_kind: str
    returncode: int
    tests_run: int | None
    summary: tuple[tuple[str, int], ...]
    failures: tuple[tuple[str, str, str], ...]
    failure_set_complete: bool
    output_sha256: str
    structural_error: str = ""

    @property
    def structurally_valid(self) -> bool:
        return not self.structural_error and self.returncode in {0, 1}

    def to_payload(self) -> dict[str, object]:
        return {
            "schema": PARSER_SCHEMA,
            "parser_kind": self.parser_kind,
            "returncode": self.returncode,
            "tests_run": self.tests_run,
            "summary": [list(item) for item in self.summary],
            "failures": [list(item) for item in self.failures],
            "failure_set_complete": self.failure_set_complete,
            "output_sha256": self.output_sha256,
            "structural_error": self.structural_error,
        }

    @classmethod
    def from_payload(cls, raw: object) -> "TestOutcome":
        if not isinstance(raw, dict) or raw.get("schema") != PARSER_SCHEMA:
            raise ValueError("unsupported DeepSWE dev-verify outcome schema")
        expected = {
            "schema",
            "parser_kind",
            "returncode",
            "tests_run",
            "summary",
            "failures",
            "failure_set_complete",
            "output_sha256",
            "structural_error",
        }
        if set(raw) != expected:
            raise ValueError("invalid DeepSWE dev-verify outcome fields")
        parser_kind = raw["parser_kind"]
        returncode = raw["returncode"]
        tests_run = raw["tests_run"]
        failure_set_complete = raw["failure_set_complete"]
        output_sha256 = raw["output_sha256"]
        structural_error = raw["structural_error"]
        if (
            not isinstance(parser_kind, str)
            or not parser_kind
            or isinstance(returncode, bool)
            or not isinstance(returncode, int)
            or returncode not in {0, 1, 2}
            or (
                tests_run is not None
                and (
                    isinstance(tests_run, bool)
                    or not isinstance(tests_run, int)
                    or tests_run < 0
                )
            )
            or not isinstance(failure_set_complete, bool)
            or not isinstance(output_sha256, str)
            or re.fullmatch(r"[0-9a-f]{64}", output_sha256) is None
            or not isinstance(structural_error, str)
        ):
            raise ValueError("invalid DeepSWE dev-verify outcome scalar")
        summary = _tuple_pairs(raw["summary"])
        failures = _tuple_failures(raw["failures"])
        outcome = cls(
            parser_kind=parser_kind,
            returncode=returncode,
            tests_run=tests_run,
            summary=summary,
            failures=failures,
            failure_set_complete=failure_set_complete,
            output_sha256=output_sha256,
            structural_error=structural_error,
        )
        if outcome.structurally_valid and (tests_run is None or tests_run <= 0):
            raise ValueError("valid DeepSWE dev-verify outcome is vacuous")
        if outcome.returncode == 0 and not outcome.failure_set_complete:
            raise ValueError("passing DeepSWE outcome has an incomplete failure set")
        if not outcome.structurally_valid and outcome.failure_set_complete:
            raise ValueError("invalid DeepSWE outcome claims a complete failure set")
        return outcome


@dataclasses.dataclass(frozen=True)
class BaselineComparison:
    """Candidate effect relative to the same suite on the clean base."""

    mode: str
    effective_returncode: int
    reason: str
    cache_hit: bool = False
    cache_key: str = ""
    baseline_returncode: int | None = None
    preexisting_failures: int = 0
    new_failures: int = 0
    worsened_failures: int = 0
    # Ids of the new and worsened failures, in the candidate's order.
    regressed_failure_ids: tuple[str, ...] = ()


@dataclasses.dataclass(frozen=True)
class TapTestRecord:
    """One leaf result from a strict TAP13 stream."""

    title: str
    identity: str
    status: str
    diagnostic: str
    line: str


def _tuple_pairs(raw: object) -> tuple[tuple[str, int], ...]:
    if not isinstance(raw, list) or len(raw) > 128:
        raise ValueError("invalid DeepSWE outcome summary")
    pairs: list[tuple[str, int]] = []
    for item in raw:
        if (
            not isinstance(item, list)
            or len(item) != 2
            or not isinstance(item[0], str)
            or isinstance(item[1], bool)
            or not isinstance(item[1], int)
            or item[1] < 0
        ):
            raise ValueError("invalid DeepSWE outcome summary item")
        pairs.append((item[0], item[1]))
    return tuple(pairs)


def _tuple_failures(raw: object) -> tuple[tuple[str, str, str], ...]:
    if not isinstance(raw, list) or len(raw) > _MAX_FAILURES:
        raise ValueError("invalid DeepSWE outcome failures")
    failures: list[tuple[str, str, str]] = []
    for item in raw:
        if (
            not isinstance(item, list)
            or len(item) != 3
            or not all(isinstance(field, str) for field in item)
            or any(len(field) > _MAX_FAILURE_FIELD_CHARS for field in item)
            or item[1] not in {"FAILED", "ERROR"}
        ):
            raise ValueError("invalid DeepSWE outcome failure item")
        failures.append((item[0], item[1], item[2]))
    if len({item[0] for item in failures}) != len(failures):
        raise ValueError("duplicate DeepSWE outcome failure identity")
    return tuple(failures)


def _mask_source_positions(text: str) -> str:
    text = _RUST_PANIC_POSITION_RE.sub(r"\g<site>:<line>:<column>", text)
    text = _PYTHON_FRAME_LINE_RE.sub(r"\g<frame><line>", text)
    return _FILE_POSITION_RE.sub(
        lambda match: match.group("ext")
        + (":<line>:<column>" if match.group("column") else ":<line>"),
        text,
    )


def _normalize(text: str) -> str:
    masked = _mask_source_positions(text)
    return " ".join(_VOLATILE_RE.sub("<volatile>", masked).split())


def _fingerprint(text: str) -> str:
    normalized = _normalize(text)
    return "sha256:" + hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _invalid(
    parser_kind: str,
    actual_returncode: int,
    combined: str,
    reason: str,
) -> TestOutcome:
    return TestOutcome(
        parser_kind=parser_kind,
        returncode=2,
        tests_run=None,
        summary=(),
        failures=(),
        failure_set_complete=False,
        output_sha256=hashlib.sha256(combined.encode("utf-8")).hexdigest(),
        structural_error=(f"{reason}; process_returncode={actual_returncode}")[:2_000],
    )


def _finish_outcome(
    *,
    parser_kind: str,
    actual_returncode: int,
    combined: str,
    summary: dict[str, int],
    failures: tuple[tuple[str, str, str], ...],
    failure_set_complete: bool = True,
) -> TestOutcome:
    tests_run = sum(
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
    failed = summary.get("tests_failed", 0) + summary.get("tests_errored", 0)
    executed = summary.get("tests_passed", 0) + failed
    structurally_valid = bool(
        tests_run > 0
        and executed > 0
        and failed == len(failures)
        and len({failure[0] for failure in failures}) == len(failures)
        and (
            actual_returncode == 0
            and failed == 0
            or actual_returncode != 0
            and failed > 0
        )
    )
    if not structurally_valid:
        return TestOutcome(
            parser_kind=parser_kind,
            returncode=2,
            tests_run=tests_run if tests_run > 0 else None,
            summary=tuple(sorted(summary.items())),
            failures=tuple(sorted(failures)),
            failure_set_complete=False,
            output_sha256=hashlib.sha256(combined.encode("utf-8")).hexdigest(),
            structural_error=(
                "test output was vacuous or inconsistent with process status; "
                f"process_returncode={actual_returncode}"
            ),
        )
    return TestOutcome(
        parser_kind=parser_kind,
        returncode=0 if actual_returncode == 0 else 1,
        tests_run=tests_run,
        summary=tuple(sorted(summary.items())),
        failures=tuple(sorted(failures)),
        failure_set_complete=failure_set_complete,
        output_sha256=hashlib.sha256(combined.encode("utf-8")).hexdigest(),
    )


def _count_summary(body: str) -> dict[str, int]:
    aliases = {
        "passed": "tests_passed",
        "failed": "tests_failed",
        "error": "tests_errored",
        "errors": "tests_errored",
        "skipped": "tests_skipped",
        "xfailed": "tests_expected_failed",
        "xpassed": "tests_unexpected_successes",
        "deselected": "tests_deselected",
        "rerun": "tests_rerun",
        "reruns": "tests_rerun",
        "pending": "tests_skipped",
        "todo": "tests_skipped",
    }
    summary: dict[str, int] = {}
    for match in _COUNT_RE.finditer(body):
        key = aliases.get(match.group("kind").lower())
        if key is not None:
            summary[key] = summary.get(key, 0) + int(match.group("count"))
    return summary


def _pytest_outcome(actual_returncode: int, stdout: str, stderr: str) -> TestOutcome:
    combined = stdout + stderr
    parsed: list[tuple[str, list[str], int]] = []
    for stream in (stdout, stderr):
        lines = _ANSI_RE.sub("", stream).splitlines()
        nonempty = [index for index, line in enumerate(lines) if line.strip()]
        if not nonempty:
            continue
        terminal_index = nonempty[-1]
        match = _PYTEST_TERMINAL_RE.fullmatch(lines[terminal_index].strip())
        if match is not None:
            parsed.append((match.group("counts"), lines, terminal_index))
    if len(parsed) != 1:
        return _invalid(
            "pytest",
            actual_returncode,
            combined,
            "pytest emitted no unique terminal summary",
        )
    body, lines, terminal_index = parsed[0]
    summary = _count_summary(body)
    failure_set_complete = not any(
        _PYTEST_INCOMPLETE_FAILURE_SET_RE.fullmatch(line.strip())
        for stream in (stdout, stderr)
        for line in _ANSI_RE.sub("", stream).splitlines()
    )
    failed = summary.get("tests_failed", 0) + summary.get("tests_errored", 0)
    failures: list[tuple[str, str, str]] = []
    if failed:
        headers = [
            index
            for index, line in enumerate(lines[:terminal_index])
            if _PYTEST_SUMMARY_HEADER_RE.fullmatch(line.strip())
        ]
        if not headers:
            return _invalid(
                "pytest",
                actual_returncode,
                combined,
                "pytest failures lacked an authoritative short summary",
            )
        for raw_line in lines[headers[-1] + 1 : terminal_index]:
            match = _PYTEST_FAILURE_RE.match(raw_line.strip())
            if match is None:
                continue
            status, remainder = match.groups()
            node_id, separator, reason = remainder.partition(" - ")
            node_id = node_id.strip()
            if not node_id or len(node_id) > _MAX_FAILURE_FIELD_CHARS:
                continue
            failures.append(
                (
                    node_id,
                    "ERROR" if status == "ERROR" else "FAILED",
                    _fingerprint(reason if separator else raw_line),
                )
            )
    return _finish_outcome(
        parser_kind="pytest",
        actual_returncode=actual_returncode,
        combined=combined,
        summary=summary,
        failures=tuple(failures),
        failure_set_complete=failure_set_complete,
    )


def _cargo_harness_label(raw: str) -> str:
    """Return a stable Cargo harness label without the artifact hash."""

    target = " ".join(raw.split())
    match = re.fullmatch(r"(?P<kind>.+?)\s+\((?P<binary>[^()]*)\)", target)
    if match is None:
        return target
    binary = Path(match.group("binary")).name
    binary = re.sub(r"-[0-9a-fA-F]{8,}$", "", binary)
    return f"{match.group('kind')}@{binary}"


def _libtest_harness_labels(stdout: str, stderr: str) -> list[str]:
    labels: list[str] = []
    # Cargo progress normally lives on stderr while libtest records live on
    # stdout. Preserve the Cargo stream's order and only fall back to stdout
    # for direct/custom invocations that route everything through one stream.
    for stream in (stderr, stdout):
        found: list[str] = []
        for line in _ANSI_RE.sub("", stream).splitlines():
            if match := _CARGO_RUNNING_RE.match(line):
                found.append(_cargo_harness_label(match.group(1)))
            elif match := _CARGO_DOC_TEST_RE.match(line):
                found.append(f"doc-tests {match.group(1).strip()}")
        if found:
            labels.extend(found)
            if stream is stderr:
                break
    return labels


def _libtest_result_sections(stdout: str, stderr: str) -> list[list[str]]:
    """Split libtest output into harness-local sections.

    Keeping each result line with the preceding records prevents identical
    test names in two workspace members from sharing a failure body.
    """

    sections: list[list[str]] = []
    for stream in (stdout, stderr):
        lines = _ANSI_RE.sub("", stream).splitlines()
        start = 0
        for index, line in enumerate(lines):
            if _LIBTEST_RESULT_RE.match(line.strip()) is None:
                continue
            sections.append(lines[start : index + 1])
            start = index + 1
    return sections


def _libtest_outcome(actual_returncode: int, stdout: str, stderr: str) -> TestOutcome:
    combined = _ANSI_RE.sub("", stdout + stderr)
    summary = {
        "tests_passed": 0,
        "tests_failed": 0,
        "tests_skipped": 0,
    }
    sections = _libtest_result_sections(stdout, stderr)
    labels = _libtest_harness_labels(stdout, stderr)
    failures: list[tuple[str, str, str]] = []
    for ordinal, lines in enumerate(sections):
        match = next(
            (
                found
                for line in reversed(lines)
                if (found := _LIBTEST_RESULT_RE.match(line.strip())) is not None
            ),
            None,
        )
        assert match is not None
        summary["tests_passed"] += int(match.group("passed"))
        summary["tests_failed"] += int(match.group("failed"))
        summary["tests_skipped"] += int(match.group("ignored"))
        harness = labels[ordinal] if ordinal < len(labels) else f"harness[{ordinal}]"
        failure_bodies: dict[str, str] = {}
        body_headers = [
            (index, body_match.group(1).strip())
            for index, line in enumerate(lines)
            if (
                body_match := _LIBTEST_FAILURE_BODY_RE.match(line.strip())
            ) is not None
        ]
        for position, (index, raw_id) in enumerate(body_headers):
            end = (
                body_headers[position + 1][0]
                if position + 1 < len(body_headers)
                else next(
                    (
                        candidate
                        for candidate in range(index + 1, len(lines))
                        if lines[candidate].strip() == "failures:"
                    ),
                    len(lines),
                )
            )
            failure_bodies[raw_id] = "\n".join(lines[index + 1 : end])
        for line in lines:
            failure_match = _LIBTEST_FAILURE_RE.match(line.strip())
            if failure_match is None:
                continue
            raw_id = (failure_match.group(1) or failure_match.group(2)).strip()
            failures.append(
                (
                    f"{harness}::{raw_id}",
                    "FAILED",
                    _fingerprint(failure_bodies.get(raw_id, raw_id)),
                )
            )
    if not sections:
        return _invalid(
            "rust-libtest",
            actual_returncode,
            combined,
            "libtest emitted no result records",
        )
    return _finish_outcome(
        parser_kind="rust-libtest",
        actual_returncode=actual_returncode,
        combined=combined,
        summary=summary,
        failures=tuple(failures),
    )


def _go_json_outcome(actual_returncode: int, stdout: str, stderr: str) -> TestOutcome:
    combined = stdout + stderr
    outputs: dict[tuple[str, str], list[str]] = {}
    terminals: dict[tuple[str, str], str] = {}
    malformed = 0
    for raw_line in stdout.splitlines():
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError:
            malformed += 1
            continue
        if not isinstance(record, dict):
            malformed += 1
            continue
        package = record.get("Package")
        test_id = record.get("Test")
        action = record.get("Action")
        if not isinstance(package, str) or not isinstance(test_id, str):
            continue
        key = (package, test_id)
        output = record.get("Output")
        if isinstance(output, str):
            outputs.setdefault(key, []).append(output)
        if action in {"pass", "fail", "skip"}:
            if key in terminals:
                return _invalid(
                    "go-json",
                    actual_returncode,
                    combined,
                    "go test emitted duplicate terminal test records",
                )
            terminals[key] = str(action)
    if malformed:
        return _invalid(
            "go-json",
            actual_returncode,
            combined,
            "go test -json emitted malformed records",
        )
    summary = {
        "tests_passed": sum(action == "pass" for action in terminals.values()),
        "tests_failed": sum(action == "fail" for action in terminals.values()),
        "tests_skipped": sum(action == "skip" for action in terminals.values()),
    }
    failures = tuple(
        (
            f"{package}::{test_id}",
            "FAILED",
            _fingerprint("".join(outputs.get((package, test_id), ()))),
        )
        for (package, test_id), action in terminals.items()
        if action == "fail"
    )
    return _finish_outcome(
        parser_kind="go-json",
        actual_returncode=actual_returncode,
        combined=combined,
        summary=summary,
        failures=failures,
    )


# The go-json parser names a failure "<Package>::<Test>" (above).  Go names a
# sub-test "<parent>/<name>", and a top-level test is a Go identifier, so the
# part of <Test> before its first "/" is the top-level test every sub-test
# belongs to.  The id is split at its FIRST "::" (a Go import path holds no
# ":"), never on "/" as a whole: package paths hold "/" too.
def go_json_failure_parent(failure_id: str) -> str | None:
    """The top-level test a go-json sub-test failure belongs to, or ``None``.

    ``None`` for a top-level test and for any id this naming does not cover,
    so such an id counts alone.
    """

    package, separator, test = failure_id.partition("::")
    if not separator or not package or not test:
        return None
    top, slash, rest = test.partition("/")
    if not slash or not rest or not top.isidentifier():
        return None
    return f"{package}::{top}"


def failure_parents(
    parser_kind: str, failure_ids: Iterable[str],
) -> list[str | None] | None:
    """Each failure's top-level parent from the parser kind's own naming.

    Only go-json names sub-tests in a way that guarantees their parent;
    every other kind records none (``None``).
    """

    if parser_kind != "go-json":
        return None
    return [go_json_failure_parent(failure_id) for failure_id in failure_ids]


_GO_TEST_FUNCTION_RE = re.compile(r"(?<![\w.])func\s+(Test\w*)\s*[\[(]")


def _go_blank_comments_and_literals(source: str) -> str:
    """Replace Go comments and string/rune literals with spaces.

    Newlines are kept, so a declaration after a literal stays where it was.
    """

    out: list[str] = []
    index = 0
    length = len(source)

    def blank(end: int) -> None:
        nonlocal index
        out.extend("\n" if char == "\n" else " " for char in source[index:end])
        index = end

    while index < length:
        char = source[index]
        if source.startswith("//", index):
            end = source.find("\n", index)
            blank(length if end < 0 else end)
        elif source.startswith("/*", index):
            end = source.find("*/", index + 2)
            blank(length if end < 0 else end + 2)
        elif char == "`":
            end = source.find("`", index + 1)
            blank(length if end < 0 else end + 1)
        elif char in {'"', "'"}:
            end = index + 1
            while end < length and source[end] not in {char, "\n"}:
                end += 2 if source[end] == "\\" else 1
            blank(min(length, end + 1))
        else:
            out.append(char)
            index += 1
    return "".join(out)


def go_top_level_test_names(source: str) -> tuple[str, ...]:
    """Top-level ``func TestXxx`` names of one Go test file, in source order.

    A lexical scan: comments and literals are blanked first, a method never
    matches, and a name counts when ``go test`` treats it as a test (``Test``
    alone, or ``Test`` followed by a character that is not a lowercase letter
    in Go's sense).  ``TestMain`` is not a test.  The signature is not read:
    a misnamed helper fails ``go test`` itself.
    """

    names: dict[str, None] = {}
    for match in _GO_TEST_FUNCTION_RE.finditer(
        _go_blank_comments_and_literals(source)
    ):
        name = match.group(1)
        if name == "TestMain":
            continue
        if name == "Test" or unicodedata.category(name[4]) != "Ll":
            names.setdefault(name, None)
    return tuple(names)


class GoScanError(ValueError):
    """The scanner could not read a file as Go source."""


class GoPackageClauseError(ValueError):
    """The added internal test files of one directory declare two packages."""


_GO_KEYWORDS = frozenset({
    "break", "case", "chan", "const", "continue", "default", "defer",
    "else", "fallthrough", "for", "func", "go", "goto", "if", "import",
    "interface", "map", "package", "range", "return", "select", "struct",
    "switch", "type", "var",
})
_GO_OPERATORS = tuple(sorted(
    {
        "<<=", ">>=", "&^=", "...", "&&", "||", "<-", "++", "--", "==",
        "!=", "<=", ">=", ":=", "+=", "-=", "*=", "/=", "%=", "&=", "|=",
        "^=", "<<", ">>", "&^", "~", "+", "-", "*", "/", "%", "&", "|",
        "^", "<", ">", "=", "!", "(", ")", "[", "]", "{", "}", ",", ";",
        ".", ":",
    },
    key=len,
    reverse=True,
))
_GO_SEMICOLON_KEYWORDS = frozenset({
    "break", "continue", "fallthrough", "return",
})
_GO_SEMICOLON_OPERATORS = frozenset({"++", "--", ")", "]", "}"})
_GO_OPEN_BRACKETS = {"(": ")", "[": "]", "{": "}"}
_GO_CLOSE_BRACKETS = frozenset({")", "]", "}"})


def _go_letter(char: str) -> bool:
    return char == "_" or unicodedata.category(char).startswith("L")


def _go_letter_or_digit(char: str) -> bool:
    return _go_letter(char) or unicodedata.category(char) == "Nd"


def _go_number_end(source: str, index: int) -> int:
    """End of the number literal at ``index``; its form is not validated."""

    exponents = "pP" if source.startswith(("0x", "0X"), index) else "eE"
    end = index
    while end < len(source):
        char = source[end]
        if char in exponents and source[end + 1:end + 2] in {"+", "-"}:
            end += 2
        elif char == "." and source.startswith("..", end):
            break
        elif char == "." or char == "_" or (char.isascii() and char.isalnum()):
            end += 1
        else:
            break
    return end


def _go_quoted_end(source: str, index: int, quote: str) -> int:
    """Index after the interpreted string or rune literal at ``index``."""

    end = index + 1
    while True:
        if end >= len(source) or source[end] == "\n":
            kind = "string" if quote == '"' else "rune"
            raise GoScanError(f"unterminated {kind} literal at offset {index}")
        if source[end] == "\\":
            if source[end + 1:end + 2] in {"", "\n"}:
                raise GoScanError(f"unterminated escape at offset {end}")
            end += 2
            continue
        if source[end] == quote:
            if quote == "'" and end == index + 1:
                raise GoScanError(f"empty rune literal at offset {index}")
            return end + 1
        end += 1


def _go_tokens(source: str) -> list[tuple[str, str, int]]:
    """Tokens ``(kind, text, offset)`` of Go source, semicolons inserted.

    Kinds are ``ident``, ``keyword``, ``lit`` (a number, string, raw string
    or rune), ``op`` and ``;``.  A semicolon is inserted at a newline or at
    the end of the file after an identifier, a literal, one of the keywords
    ``break continue fallthrough return`` or one of ``++ -- ) ] }``, as the
    Go specification says; a block comment that spans a newline counts as
    one.  Text that is not Go raises ``GoScanError``.
    """

    tokens: list[tuple[str, str, int]] = []
    index = 1 if source.startswith("﻿") else 0
    length = len(source)

    def newline(offset: int) -> None:
        if not tokens:
            return
        kind, text, _offset = tokens[-1]
        if (
            kind in {"ident", "lit"}
            or (kind == "keyword" and text in _GO_SEMICOLON_KEYWORDS)
            or (kind == "op" and text in _GO_SEMICOLON_OPERATORS)
        ):
            tokens.append((";", "\n", offset))

    while index < length:
        char = source[index]
        if char == "\n":
            newline(index)
            index += 1
        elif char in {" ", "\t", "\r"}:
            index += 1
        elif source.startswith("//", index):
            end = source.find("\n", index)
            index = length if end < 0 else end
        elif source.startswith("/*", index):
            end = source.find("*/", index + 2)
            if end < 0:
                raise GoScanError(
                    f"unterminated block comment at offset {index}"
                )
            if "\n" in source[index:end]:
                newline(index)
            index = end + 2
        elif _go_letter(char):
            end = index + 1
            while end < length and _go_letter_or_digit(source[end]):
                end += 1
            word = source[index:end]
            tokens.append(
                ("keyword" if word in _GO_KEYWORDS else "ident", word, index)
            )
            index = end
        elif "0" <= char <= "9" or (
            char == "." and source[index + 1:index + 2] in set("0123456789")
        ):
            end = _go_number_end(source, index)
            tokens.append(("lit", source[index:end], index))
            index = end
        elif char in {'"', "'"}:
            end = _go_quoted_end(source, index, char)
            tokens.append(("lit", source[index:end], index))
            index = end
        elif char == "`":
            end = source.find("`", index + 1)
            if end < 0:
                raise GoScanError(
                    f"unterminated raw string literal at offset {index}"
                )
            tokens.append(("lit", source[index:end + 1], index))
            index = end + 1
        else:
            operator = next(
                (op for op in _GO_OPERATORS if source.startswith(op, index)),
                None,
            )
            if operator is None:
                raise GoScanError(
                    f"unexpected character {char!r} at offset {index}"
                )
            tokens.append(
                (";" if operator == ";" else "op", operator, index)
            )
            index += len(operator)
    newline(length)
    return tokens


@dataclasses.dataclass(frozen=True)
class GoFileFacts:
    """What one Go file declares and uses, read without type information.

    ``top_level`` holds the package-level names (functions, types, variables
    and constants; not methods, not ``_``).  ``members`` holds method names,
    struct field names and interface method names; ``methods`` holds each
    method as ``(receiver base type, name)``.  ``own_names`` is
    ``top_level`` and every local declaration (``:=``, local ``var``,
    ``const`` and ``type``, parameters, results, receivers and type
    parameters), whatever its scope.  ``bare_uses`` are identifiers used as
    names; ``selector_uses`` are ``(qualifier, name)`` of every ``x.name``,
    the qualifier ``""`` when the token before the dot is not an identifier.
    ``imports`` are ``(local, path)``, local being the alias, ``.``, ``_``
    or ``""``.
    """

    package: str
    top_level: frozenset[str]
    members: frozenset[str]
    methods: frozenset[tuple[str, str]]
    own_names: frozenset[str]
    bare_uses: frozenset[str]
    selector_uses: frozenset[tuple[str, str]]
    imports: tuple[tuple[str, str], ...]


def go_file_facts(source: str) -> GoFileFacts:
    """Read the declarations and uses of one Go file (see ``GoFileFacts``).

    A token scan with Go's semicolon rule; build constraints are not read,
    so a file is scanned whatever its ``//go:build`` line.  A file that is
    not Go (no package clause, a malformed import, unbalanced brackets, an
    unterminated literal or comment) raises ``GoScanError``.
    """

    tokens = _go_tokens(source)
    count = len(tokens)
    kinds = [token[0] for token in tokens]
    texts = [token[1] for token in tokens]
    match: dict[int, int] = {}
    depth = [0] * count
    stack: list[int] = []
    for index, (kind, text, offset) in enumerate(tokens):
        depth[index] = len(stack)
        if kind != "op":
            continue
        if text in _GO_OPEN_BRACKETS:
            stack.append(index)
        elif text in _GO_CLOSE_BRACKETS:
            if not stack or _GO_OPEN_BRACKETS[texts[stack[-1]]] != text:
                raise GoScanError(f"unbalanced {text!r} at offset {offset}")
            match[stack.pop()] = index
    if stack:
        raise GoScanError(f"unclosed bracket at offset {tokens[stack[-1]][2]}")

    def is_op(index: int, text: str) -> bool:
        return 0 <= index < count and kinds[index] == "op" and texts[index] == text

    def is_ident(index: int) -> bool:
        return 0 <= index < count and kinds[index] == "ident"

    def is_keyword(index: int, *words: str) -> bool:
        return (
            0 <= index < count
            and kinds[index] == "keyword"
            and texts[index] in words
        )

    if not (
        is_keyword(0, "package") and is_ident(1) and count > 2
        and kinds[2] == ";"
    ):
        raise GoScanError("the file does not start with a package clause")
    package = texts[1]
    marks: dict[int, str] = {1: "skip"}
    methods: set[tuple[str, str]] = set()

    def mark(index: int, kind: str) -> None:
        if is_ident(index):
            marks.setdefault(index, "skip" if texts[index] == "_" else kind)

    def entries(open_index: int, separator: str) -> list[tuple[int, int]]:
        """Non-empty ``[start, end)`` ranges between separators at one depth."""

        close = match[open_index]
        inner = depth[open_index] + 1
        ranges: list[tuple[int, int]] = []
        start = open_index + 1
        for index in range(open_index + 1, close + 1):
            at_separator = index == close or (
                depth[index] == inner
                and (
                    kinds[index] == ";" if separator == ";"
                    else kinds[index] == "op" and texts[index] == separator
                )
            )
            if at_separator:
                if index > start:
                    ranges.append((start, index))
                start = index + 1
        return ranges

    imports: list[tuple[str, str]] = []

    def import_spec(start: int, end: int) -> None:
        if end - start == 1 and kinds[start] == "lit":
            local, literal = "", texts[start]
        elif (
            end - start == 2
            and (is_ident(start) or is_op(start, "."))
            and kinds[start + 1] == "lit"
        ):
            local, literal = texts[start], texts[start + 1]
        else:
            raise GoScanError(
                f"malformed import at offset {tokens[start][2]}"
            )
        if literal[0] not in {'"', "`"}:
            raise GoScanError(
                f"malformed import path at offset {tokens[start][2]}"
            )
        value = literal[1:-1]
        imports.append((local, "" if literal[0] == '"' and "\\" in value
                        else value))
        for index in range(start, end):
            marks.setdefault(index, "skip")

    index = 3
    while is_keyword(index, "import"):
        if is_op(index + 1, "("):
            for start, end in entries(index + 1, ";"):
                import_spec(start, end)
            index = match[index + 1] + 1
        else:
            end = index + 1
            while end < count and kinds[end] != ";":
                end += 1
            import_spec(index + 1, end)
            index = end
        if index >= count or kinds[index] != ";":
            raise GoScanError("an import declaration is not terminated")
        index += 1
    declarations_start = index

    def mark_parameters(open_index: int, *, always_named: bool = False) -> None:
        groups = entries(open_index, ",")

        def named(start: int, end: int) -> bool:
            if end - start < 2 or not is_ident(start):
                return False
            if is_op(start + 1, "."):
                return False
            if is_op(start + 1, "["):
                # ``a []T`` and ``a [N]T`` name a parameter; ``T[int]``
                # alone is an instantiated generic type.
                return match[start + 1] != end - 1
            return True

        if always_named or any(named(start, end) for start, end in groups):
            for start, _end in groups:
                mark(start, "own")

    def mark_signature(open_index: int) -> None:
        if not is_op(open_index, "("):
            return
        mark_parameters(open_index)
        results = match[open_index] + 1
        if is_op(results, "("):
            mark_parameters(results)

    def mark_identifier_list(start: int, kind: str) -> None:
        index = start
        while is_ident(index):
            mark(index, kind)
            if not is_op(index + 1, ","):
                return
            index += 2

    def mark_type_spec(start: int, kind: str) -> None:
        if not is_ident(start):
            return
        mark(start, kind)
        bracket = start + 1
        if (
            is_op(bracket, "[")
            and is_ident(bracket + 1)
            and bracket + 2 < match[bracket]
            and not is_op(bracket + 2, ".")
        ):
            # ``type T[P any]``: a type parameter list, not ``type A [N]T``.
            mark_parameters(bracket, always_named=True)

    def spec_starts(keyword: int) -> list[int]:
        if is_op(keyword + 1, "("):
            return [start for start, _end in entries(keyword + 1, ";")]
        return [keyword + 1]

    def mark_receiver(open_index: int) -> str:
        mark_parameters(open_index)
        groups = entries(open_index, ",")
        if len(groups) != 1:
            return ""
        start, end = groups[0]
        if (
            end - start >= 2 and is_ident(start)
            and not is_op(start + 1, "[") and not is_op(start + 1, ".")
        ):
            start += 1
        while start < end and (is_op(start, "*") or is_op(start, "(")):
            start += 1
        if not is_ident(start):
            return ""
        if is_op(start + 1, "["):
            mark_parameters(start + 1, always_named=True)
        return texts[start]

    def field_entries(open_index: int) -> list[tuple[int, int]]:
        return entries(open_index, ";")

    for index in range(declarations_start, count):
        kind = kinds[index]
        text = texts[index]
        scope = "top" if depth[index] == 0 else "own"
        # A declaration starts a top-level statement; ``var f = func(...)``
        # at top level is a function literal.
        declaration = depth[index] == 0 and (
            index == declarations_start or kinds[index - 1] == ";"
        )
        if kind == "keyword" and text == "func":
            if declaration and is_op(index + 1, "("):
                base = mark_receiver(index + 1)
                name = match[index + 1] + 1
                if is_ident(name):
                    mark(name, "member")
                    methods.add((base, texts[name]))
                    mark_signature(name + 1)
            elif declaration and is_ident(index + 1):
                mark(index + 1, "top")
                parameters = index + 2
                if is_op(parameters, "["):
                    mark_parameters(parameters, always_named=True)
                    parameters = match[parameters] + 1
                mark_signature(parameters)
            else:
                mark_signature(index + 1)
        elif kind == "keyword" and text == "type":
            for start in spec_starts(index):
                mark_type_spec(start, scope)
        elif kind == "keyword" and text in {"var", "const"}:
            for start in spec_starts(index):
                mark_identifier_list(start, scope)
        elif kind == "op" and text == ":=":
            back = index - 1
            while is_ident(back) and not is_op(back - 1, "."):
                mark(back, "own")
                if not is_op(back - 1, ","):
                    break
                back -= 2
        elif kind == "keyword" and text == "struct" and is_op(index + 1, "{"):
            for start, end in field_entries(index + 1):
                if not is_ident(start):
                    continue
                after = start + 1
                if is_op(after, ","):
                    mark_identifier_list(start, "member")
                elif after >= end or is_op(after, ".") or kinds[after] == "lit":
                    continue  # an embedded field, a use
                elif is_op(after, "["):
                    closing = match[after]
                    if closing + 1 < end and kinds[closing + 1] != "lit":
                        mark(start, "member")
                else:
                    mark(start, "member")
        elif (
            kind == "keyword" and text == "interface"
            and is_op(index + 1, "{")
        ):
            for start, _end in field_entries(index + 1):
                if is_ident(start) and is_op(start + 1, "("):
                    mark(start, "member")
                    mark_signature(start + 1)

    top_level: set[str] = set()
    members: set[str] = set()
    own_names: set[str] = set()
    for index, mark_kind in marks.items():
        if mark_kind == "top":
            top_level.add(texts[index])
            own_names.add(texts[index])
        elif mark_kind == "own":
            own_names.add(texts[index])
        elif mark_kind == "member":
            members.add(texts[index])

    bare_uses: set[str] = set()
    selector_uses: set[tuple[str, str]] = set()
    # Each open bracket, and whether a ``case`` or ``default`` clause has
    # opened in it and not yet reached its ``:``.
    open_brackets: list[str] = []
    case_open: list[bool] = []
    for index in range(count):
        kind = kinds[index]
        text = texts[index]
        if kind == "op" and text in _GO_OPEN_BRACKETS:
            open_brackets.append(text)
            case_open.append(False)
            continue
        if kind == "op" and text in _GO_CLOSE_BRACKETS:
            open_brackets.pop()
            case_open.pop()
            continue
        if kind == "keyword" and text in {"case", "default"}:
            if case_open:
                case_open[-1] = True
            continue
        if kind == "op" and text == ":":
            if case_open:
                case_open[-1] = False
            continue
        if kind != "ident" or index in marks or index < declarations_start:
            continue
        if is_op(index - 1, "."):
            qualifier = texts[index - 2] if is_ident(index - 2) else ""
            selector_uses.add((qualifier, text))
            continue
        if is_keyword(index - 1, "break", "continue", "goto"):
            continue  # a label
        if (
            is_op(index + 1, ":")
            and open_brackets
            and open_brackets[-1] == "{"
            and not case_open[-1]
        ):
            continue  # a composite-literal key or a label
        bare_uses.add(text)
    return GoFileFacts(
        package=package,
        top_level=frozenset(top_level - {"_"}),
        members=frozenset(members),
        methods=frozenset(methods),
        own_names=frozenset(own_names),
        bare_uses=frozenset(bare_uses),
        selector_uses=frozenset(selector_uses),
        imports=tuple(imports),
    )


@dataclasses.dataclass(frozen=True)
class GoTestFileDependency:
    """A checked file that uses names only other added test files declare."""

    user: str
    declarers: tuple[str, ...]
    names: tuple[str, ...]
    kind: str


def _go_exported(name: str) -> bool:
    return unicodedata.category(name[0]) == "Lu"


def go_internal_package_clause(
    facts: dict[str, GoFileFacts],
    added_tests: frozenset[str],
) -> str | None:
    """The package clause of the added internal test files of a directory.

    ``None`` when no added test file is internal.  Two clauses raise
    ``GoPackageClauseError``: such files cannot build as one package.
    """

    clauses = sorted({
        facts[name].package for name in added_tests
        if name in facts and not facts[name].package.endswith("_test")
    })
    if len(clauses) > 1:
        raise GoPackageClauseError(
            "added internal test files declare different packages: "
            + ", ".join(clauses)
        )
    return clauses[0] if clauses else None


def go_test_file_dependencies(
    facts: dict[str, GoFileFacts],
    *,
    added_tests: frozenset[str],
    users: frozenset[str],
    package_import_path: str | None,
) -> tuple[GoTestFileDependency, ...]:
    """Names each user takes only from other added test files of its directory.

    ``facts`` holds every readable ``.go`` file of one directory by base
    name; ``added_tests`` are the added test files (the declarers) and
    ``users`` the files checked.  A name counts when every file that could
    supply it is an added test file:

    - ``same_package``: a bare use declared at top level by a file of the
      user's own package clause;
    - ``dot_import``: from an external test package that dot-imports the
      package under test, an exported bare use declared at top level only by
      added internal test files;
    - ``selector``: from an external test package, ``q.Name`` through the
      import of the package under test, ``Name`` declared at top level only
      by added internal test files (the ``export_test.go`` pattern);
    - ``method``: ``x.m`` with an unexported ``m`` where an added test file
      of the user's package declares a method ``m`` on a type that a file
      other than an added test file declares, and no such file declares a
      member ``m``.  An exported ``m`` never counts: the receiver of a
      selector is not typed here, and every method of an imported type is
      exported.  A method on a type an added test file declares is reached
      through that type's name.

    The user's own names (top level and local) are never counted.  The
    internal package is the clause of the added internal test files (see
    ``go_internal_package_clause``); an external package is that clause with
    ``_test``.
    """

    internal = go_internal_package_clause(facts, added_tests)

    def clause(name: str) -> str:
        return facts[name].package

    def declarers(
        name: str, package: str | None, *, other_than: str = "",
    ) -> set[str]:
        return {
            file for file in facts
            if file != other_than
            and clause(file) == package
            and name in facts[file].top_level
        }

    outside_members: set[str] = set()
    outside_types: dict[str, set[str]] = {}
    for file, file_facts in facts.items():
        if file in added_tests:
            continue
        outside_members |= file_facts.members
        outside_types.setdefault(file_facts.package, set()).update(
            file_facts.top_level
        )
    found: dict[tuple[str, str, tuple[str, ...]], set[str]] = {}

    def add(user: str, kind: str, files: set[str], name: str) -> None:
        found.setdefault((user, kind, tuple(sorted(files))), set()).add(name)

    for user in sorted(users):
        user_facts = facts[user]
        own = user_facts.own_names
        external = internal is not None and clause(user) == internal + "_test"
        locals_of_package = (
            [local for local, path in user_facts.imports
             if path == package_import_path]
            if external and package_import_path is not None else []
        )
        dot_import = "." in locals_of_package
        qualifiers = {
            local or str(internal) for local in locals_of_package
            if local not in {".", "_"}
        }
        for name in sorted(user_facts.bare_uses - own):
            files = declarers(name, clause(user), other_than=user)
            if files:
                if files <= added_tests:
                    add(user, "same_package", files, name)
                continue
            if dot_import and _go_exported(name):
                files = declarers(name, internal)
                if files and files <= added_tests:
                    add(user, "dot_import", files, name)
        through_import: set[tuple[str, str]] = set()
        for qualifier, name in sorted(user_facts.selector_uses):
            if qualifier in qualifiers and qualifier not in own:
                through_import.add((qualifier, name))
                files = declarers(name, internal)
                if files and files <= added_tests:
                    add(user, "selector", files, name)
        for qualifier, name in sorted(user_facts.selector_uses):
            if (
                (qualifier, name) in through_import
                or name in own
                or name in user_facts.members
                or name in outside_members
            ):
                continue
            if _go_exported(name):
                # A selector's receiver type is unknown here, and every
                # method of an imported type is exported: an exported name
                # never counts, so an ordinary call cannot fire.
                continue
            files = set()
            for file in added_tests:
                if file == user or file not in facts:
                    continue
                if clause(file) != clause(user):
                    continue
                if any(
                    method == name
                    and base in outside_types.get(clause(file), set())
                    for base, method in facts[file].methods
                ):
                    files.add(file)
            if files:
                add(user, "method", files, name)
    return tuple(
        GoTestFileDependency(
            user=user, declarers=files, names=tuple(sorted(names)), kind=kind,
        )
        for (user, kind, files), names in sorted(found.items())
    )


def go_json_top_level_test_ids(stdout: str) -> frozenset[tuple[str, str]]:
    """``(Package, Test)`` of every top-level test that passed or failed.

    A skipped test did not run its body and is left out, as are subtests,
    package records and lines that are not JSON objects.
    """

    ids: set[tuple[str, str]] = set()
    for raw_line in stdout.splitlines():
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        package = record.get("Package")
        test_id = record.get("Test")
        if (
            record.get("Action") in {"pass", "fail"}
            and isinstance(package, str)
            and isinstance(test_id, str)
            and "/" not in test_id
        ):
            ids.add((package, test_id))
    return frozenset(ids)


def _jest_outcome(actual_returncode: int, stdout: str, stderr: str) -> TestOutcome:
    combined = _ANSI_RE.sub("", stdout + stderr)
    matches = [
        match
        for line in combined.splitlines()
        if (match := _JEST_TESTS_RE.match(line.strip())) is not None
    ]
    if not matches:
        return _invalid(
            "jest",
            actual_returncode,
            combined,
            "Jest emitted no Tests summary",
        )
    summary = _count_summary(matches[-1].group("body"))
    lines = combined.splitlines()
    # A failure is named by its suite's file and the test's title.  Jest
    # prints one block per error of a test and repeats every block under
    # "Summary of all failing tests", so the blocks of one id are one
    # failure.  A "● Console" block holds a suite's console output, not a
    # failure.  Two failing tests of one file with one title therefore give
    # fewer ids than failed tests, and the outcome is invalid.
    boundaries: list[tuple[int, str | None]] = []
    current_file = ""
    for index, line in enumerate(lines):
        if (file_match := _JEST_FILE_RE.match(line)) is not None:
            current_file = file_match.group("file")
            boundaries.append((index, None))
        elif _JEST_BLOCK_END_RE.match(line) is not None:
            boundaries.append((index, None))
        elif (match := _JEST_FAILURE_RE.match(line)) is not None:
            title = match.group(1).strip()
            boundaries.append(
                (
                    index,
                    None if title == "Console"
                    else f"{current_file}::{title}" if current_file
                    else title,
                )
            )
    if any(
        node_id is not None
        and node_id.rpartition("::")[2] == _JEST_SUITE_FAILED_TITLE
        for _index, node_id in boundaries
    ):
        # Its block would stand outside the Tests count and could make up
        # for two same-title failures merged into one id.
        return _invalid(
            "jest",
            actual_returncode,
            combined,
            "a Jest suite failed to run; its tests are not counted",
        )
    bodies: dict[str, list[str]] = {}
    for position, (index, node_id) in enumerate(boundaries):
        if node_id is None:
            continue
        end = (
            boundaries[position + 1][0]
            if position + 1 < len(boundaries)
            else len(lines)
        )
        bodies.setdefault(node_id, []).append("\n".join(lines[index + 1 : end]))
    failures = [
        (node_id, "FAILED", _fingerprint("\n".join(blocks)))
        for node_id, blocks in bodies.items()
    ]
    return _finish_outcome(
        parser_kind="jest",
        actual_returncode=actual_returncode,
        combined=combined,
        summary=summary,
        failures=tuple(failures),
    )


# Jest's whole output, and nothing else, when a file named with
# ``--runTestsByPath`` falls outside its test pattern: it takes no test from
# the file and exits 1.  Each line must appear once; the root line names the
# configured root directory and the last line the path that was named.
_JEST_NO_TESTS_FIXED_LINES = (
    "No tests found, exiting with code 1",
    "Run with `--passWithNoTests` to exit with code 0",
    "Make sure Jest's configuration does not exclude this directory.",
    "To set up Jest, make sure a package.json file exists.",
    "Jest Documentation: https://jestjs.io/docs/configuration",
)
_JEST_NO_TESTS_ROOT_RE = re.compile(r"^No files found in /\S*\.$")


def jest_reported_no_tests(
    stdout: str,
    stderr: str,
    actual_returncode: int,
    played_path: str,
) -> bool:
    """Return whether one Jest play printed exactly its no-tests message.

    True only for process status 1 and an output whose non-empty lines are
    exactly the message's seven lines, once each, the last naming
    ``played_path``.  A missing summary alone, a crash (also one that prints
    the message beside a stack), a configuration error, a suite that ran and
    any other output are False.  The outcome of the play is not changed.
    """

    if actual_returncode != 1:
        return False
    lines = [
        line.strip()
        for line in _ANSI_RE.sub("", stdout + stderr).splitlines()
        if line.strip()
    ]
    expected = [*_JEST_NO_TESTS_FIXED_LINES, f'Files: "{played_path}"']
    roots = [line for line in lines if _JEST_NO_TESTS_ROOT_RE.match(line)]
    return (
        len(lines) == len(expected) + 1
        and len(roots) == 1
        and sorted(line for line in lines if line not in roots)
        == sorted(expected)
    )


# A ``/`` after one of these starts a regular expression literal.
_JS_REGEX_AFTER_PUNCTUATORS = frozenset("(,=:[!&|?{;+-*/%<>~^")
# A ``/`` after one of these may be a division or a regular expression; the
# scanner does not guess (``)`` ends a call or an ``if (...)`` head, ``}`` a
# block or an object, ``!`` after an operand is a TypeScript non-null mark).
_JS_SLASH_UNDECIDED_AFTER = frozenset({")", "}", "++", "--", "postfix!"})
_JS_REGEX_AFTER_WORDS = frozenset({
    "return", "typeof", "instanceof", "in", "of", "new", "delete", "void",
    "throw", "case", "do", "else", "yield", "await",
})


def _js_identifier_char(char: str) -> bool:
    return char.isalnum() or char in "_$" or ord(char) > 0x7F


def js_mask_source(text: str) -> str | None:
    """Blank comments, string and template text and regular expressions.

    Returns a text of the same length with the contents replaced by spaces
    (newlines and delimiters kept; a template substitution is code), or
    ``None`` when the text cannot be settled: an unterminated comment,
    string, template, substitution or regular expression, a newline inside a
    quoted string, or a ``/`` that is not a comment after ``)``, ``}``,
    ``++``/``--`` or a ``!`` that follows an operand (where a division and a
    regular expression cannot be told apart without parsing).
    """

    out = list(text)
    length = len(text)

    def blank(start: int, end: int) -> None:
        for index in range(start, end):
            if out[index] != "\n":
                out[index] = " "

    def template_text(start: int) -> tuple[int, bool] | None:
        index = start
        while index < length:
            char = text[index]
            if char == "\\":
                index += 2
                continue
            if char == "`":
                blank(start, index)
                return index + 1, False
            if char == "$" and text[index + 1 : index + 2] == "{":
                blank(start, index)
                return index + 2, True
            index += 1
        return None

    previous = ""
    substitutions: list[int] = []
    index = 0
    while index < length:
        char = text[index]
        following = text[index + 1 : index + 2]
        if char.isspace():
            index += 1
            continue
        if char == "/" and following == "/":
            end = text.find("\n", index)
            end = length if end < 0 else end
            blank(index + 2, end)
            index = end
            continue
        if char == "/" and following == "*":
            end = text.find("*/", index + 2)
            if end < 0:
                return None
            blank(index + 2, end)
            index = end + 2
            continue
        if char in "'\"":
            end = index + 1
            while end < length and text[end] != char:
                if text[end] == "\n":
                    return None
                end += 2 if text[end] == "\\" else 1
            if end >= length or "\n" in text[index:end]:
                return None
            blank(index + 1, end)
            index = end + 1
            previous = "literal"
            continue
        if char == "`":
            scanned = template_text(index + 1)
            if scanned is None:
                return None
            index, opened = scanned
            if opened:
                substitutions.append(0)
                previous = "{"
            else:
                previous = "literal"
            continue
        if char == "/":
            if previous in _JS_SLASH_UNDECIDED_AFTER:
                return None
            if (
                previous == ""
                or previous in _JS_REGEX_AFTER_PUNCTUATORS
                or previous in _JS_REGEX_AFTER_WORDS
            ):
                end = index + 1
                in_class = False
                while end < length:
                    current = text[end]
                    if current == "\n":
                        return None
                    if current == "\\":
                        end += 2
                        continue
                    if in_class:
                        in_class = current != "]"
                    elif current == "[":
                        in_class = True
                    elif current == "/":
                        break
                    end += 1
                if end >= length or "\n" in text[index:end]:
                    return None
                blank(index + 1, end)
                end += 1
                while end < length and _js_identifier_char(text[end]):
                    end += 1
                index = end
                previous = "literal"
                continue
            previous = "/"
            index += 1
            continue
        if char == "{":
            if substitutions:
                substitutions[-1] += 1
            previous = "{"
            index += 1
            continue
        if char == "}":
            if substitutions and substitutions[-1] == 0:
                substitutions.pop()
                scanned = template_text(index + 1)
                if scanned is None:
                    return None
                index, opened = scanned
                if opened:
                    substitutions.append(0)
                    previous = "{"
                else:
                    previous = "literal"
                continue
            if substitutions:
                substitutions[-1] -= 1
            previous = "}"
            index += 1
            continue
        if _js_identifier_char(char):
            end = index + 1
            while end < length and _js_identifier_char(text[end]):
                end += 1
            word = text[index:end]
            previous = (
                word if word in _JS_REGEX_AFTER_WORDS
                else "literal" if char.isdigit()
                else "name"
            )
            index = end
            continue
        if char in "+-" and following == char:
            previous = char * 2
            index += 2
            continue
        if char == "!" and following != "=" and previous in {
            "name", "literal", ")", "]",
        }:
            previous = "postfix!"
            index += 1
            continue
        previous = char
        index += 1
    if substitutions:
        return None
    return "".join(out)


# The import header of a JS/TS file is read token by token, one line at a
# time (lines split on LF alone).  A header line holds only these tokens; any
# other character ends the header.  No pattern here crosses a line end.
_JS_HEADER_TOKEN_RE = re.compile(
    r"[ \t]*(?:"
    r"(?P<name>[A-Za-z_$][A-Za-z0-9_$]*)"
    r"|(?P<punct>[{},*;])"
    r"|(?P<string>'[^'\\\n]*'|\"[^\"\\\n]*\")"
    r"|(?P<comment>//[^\n]*)"
    r")"
)
# A default binding of one of these names is another form of import
# (``import type X``, ``import defer``, ``import source``) or a misreading.
_JS_NOT_A_DEFAULT_NAME = frozenset({"type", "typeof", "defer", "source", "from"})
# A header line, or the line that ends the header, starting with one of these
# refuses the whole file: a hashbang (read by the language only at offset 0)
# and the HTML-like comments, which hide the rest of a line in a script.
_JS_HEADER_REFUSED_STARTS = ("#", "<!--", "-->")
# An attribute clause that continues the import above it.
_JS_ATTRIBUTE_CLAUSE_RE = re.compile(r"(?:with|assert)[ \t]*\{")
# A module-mock call of the runner, up to its first argument.
_JS_MODULE_MOCK_RE = re.compile(
    r"(?<![\w$])(?:mock|doMock|unstable_mockModule|setMock)\s*\(\s*"
)
_JS_SPECIFIER_EXTENSIONS = frozenset(
    {".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts"}
)

_JsToken = tuple[str, str]
_JsHeaderImport = tuple[str, tuple[str, ...]]


def _js_header_tokens(line: str) -> list[_JsToken] | None:
    """Split one header line into tokens; ``None`` on any other character."""

    tokens: list[_JsToken] = []
    index = 0
    while line[index:].strip(" \t"):
        match = _JS_HEADER_TOKEN_RE.match(line, index)
        if match is None or match.lastgroup is None:
            return None
        tokens.append((match.lastgroup, match.group(match.lastgroup)))
        index = match.end()
    return tokens


def _js_import_clause_bindings(clause: list[_JsToken]) -> tuple[str, ...] | None:
    """Return the value names an import clause binds, ``None`` if not a clause.

    A clause is ``<default>``, ``{named}``, ``* as <name>``, or a default
    followed by ``, {named}`` or ``, * as <name>``.  A named entry is
    ``<name>``, ``<name> as <local>``, or either after ``type``.  A namespace
    and a ``type`` entry bind no name here.
    """

    names: list[str] = []
    rest = clause
    if rest and rest[0][0] == "name":
        if rest[0][1] in _JS_NOT_A_DEFAULT_NAME:
            return None
        names.append(rest[0][1])
        if len(rest) == 1:
            return tuple(names)
        if rest[1] != ("punct", ",") or len(rest) == 2:
            return None
        rest = rest[2:]
    if (
        len(rest) == 3
        and rest[0] == ("punct", "*")
        and rest[1] == ("name", "as")
        and rest[2][0] == "name"
    ):
        return tuple(names)
    if len(rest) < 2 or rest[0] != ("punct", "{") or rest[-1] != ("punct", "}"):
        return None
    entries: list[list[str]] = []
    current: list[str] = []
    for kind, word in rest[1:-1]:
        if kind == "name":
            current.append(word)
        elif (kind, word) == ("punct", ",") and current:
            entries.append(current)
            current = []
        else:
            return None
    if current:
        entries.append(current)
    for entry in entries:
        if len(entry) == 1 or (len(entry) == 3 and entry[1] == "as"):
            if entry[0] != "type":
                names.append(entry[-1])
        elif entry[0] != "type" or not (
            len(entry) == 2 or (len(entry) == 4 and entry[2] == "as")
        ):
            return None
    return tuple(names)


def _js_header_import(tokens: list[_JsToken]) -> _JsHeaderImport | None:
    """Parse one whole import declaration of the header.

    ``import <clause> from '<s>'``, ``import type <clause> from '<s>'`` (binds
    nothing) or ``import '<s>'`` (binds nothing), then nothing but an optional
    ``;`` and an optional ``//`` comment.  The specifier holds no backslash
    (the token does not admit one).  Returns the specifier and the value names
    bound, or ``None`` for anything else: ``import(``, ``import.meta``,
    ``import x = require(...)``, ``import defer``, ``import source``, a quoted
    or commented clause entry, or any code after the declaration.
    """

    rest = list(tokens)
    if rest and rest[-1][0] == "comment":
        rest.pop()
    if rest and rest[-1] == ("punct", ";"):
        rest.pop()
    if len(rest) < 2 or rest[0] != ("name", "import") or rest[-1][0] != "string":
        return None
    specifier = rest[-1][1][1:-1]
    middle = rest[1:-1]
    if not specifier:
        return None
    if not middle:
        return specifier, ()
    if middle[-1] != ("name", "from"):
        return None
    clause = middle[:-1]
    type_only = (
        len(clause) > 1
        and clause[0] == ("name", "type")
        and clause[1] != ("punct", ",")
    )
    if type_only:
        if _js_import_clause_bindings(clause[1:]) is None:
            return None
        return specifier, ()
    bindings = _js_import_clause_bindings(clause)
    return None if bindings is None else (specifier, bindings)


def _js_multi_line_import(
    lines: list[str], index: int, tokens: list[_JsToken],
) -> tuple[list[_JsToken], int] | None:
    """Join an import whose ``{}`` clause opens on line ``index``.

    The lines after it up to the one that holds ``}`` may hold only names
    (``as`` among them) and commas; the first line may hold no comment.
    Returns the joined tokens and the index of the closing line, or ``None``.
    """

    if tokens[-1][0] == "comment":
        return None
    joined = list(tokens)
    for later in range(index + 1, len(lines)):
        more = _js_header_tokens(lines[later].removesuffix("\r"))
        if more is None:
            return None
        joined.extend(more)
        if ("punct", "}") in more:
            return joined, later
        if any(
            kind != "name" and (kind, word) != ("punct", ",")
            for kind, word in more
        ):
            return None
    return None


def js_import_header(
    text: str,
) -> tuple[tuple[_JsHeaderImport, ...], int] | None:
    """Read the import header of a JS/TS file: its leading lines.

    Nothing can be open at the start of a file: no comment, string, template,
    regular expression, bracket or template substitution precedes offset 0.
    Each element the grammar accepts is consumed to the end of its line and
    leaves nothing open there, so every line the grammar reaches starts in
    the state of the file's start, and the tokens it reads are those the
    language reads.  Lines are split on LF alone (never ``splitlines()``,
    which also splits on characters that end no line in the language); a
    file holding any other line terminator is refused, so an LF is the only
    line end.

    A header line is, after spaces and tabs: blank; a whole-line ``//``
    comment; a block comment that starts the line and whose ``*/`` is
    followed by nothing on its line; a directive (a quoted string with no
    backslash, then at most ``;``); or an import declaration
    (``_js_header_import``; its ``{}`` clause may span lines holding only
    names, ``as`` and commas).  The header ends at the first other line, or
    at an element that does not end where its line ends.

    Returns the header's imports (specifier and value names bound, in order)
    and the offset where the header ends; ``None`` refuses the whole file: a
    byte order mark, a CR not followed by LF, U+2028 or U+2029 anywhere; a
    header block comment that does not close; a header line, or the line
    that ends the header, that starts with ``#``, ``<!--`` or ``-->``, or
    with ``with {`` or ``assert {``.
    """

    if (
        "\ufeff" in text
        or "\u2028" in text
        or "\u2029" in text
        or re.search(r"\r(?!\n)", text)
    ):
        return None
    lines = text.split("\n")
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line) + 1)
    imports: list[_JsHeaderImport] = []
    index = 0
    while index < len(lines):
        line = lines[index].removesuffix("\r")
        stripped = line.lstrip(" \t")
        if stripped.startswith(_JS_HEADER_REFUSED_STARTS) or (
            _JS_ATTRIBUTE_CLAUSE_RE.match(stripped)
        ):
            return None
        if not stripped:
            index += 1
            continue
        if stripped.startswith("/*"):
            opened = starts[index] + len(line) - len(stripped)
            closed = text.find("*/", opened + 2)
            if closed < 0:
                return None
            last = text.count("\n", 0, closed)
            closing_line = lines[last].removesuffix("\r")
            if closing_line[closed + 2 - starts[last] :].strip(" \t"):
                break
            index = last + 1
            continue
        tokens = _js_header_tokens(line)
        if tokens is None:
            break
        if len(tokens) == 1 and tokens[0][0] == "comment":
            index += 1
            continue
        if tokens[0][0] == "string":
            if tokens[1:] not in ([], [("punct", ";")]):
                break
            index += 1
            continue
        if tokens[0] != ("name", "import"):
            break
        end = index
        if ("punct", "{") in tokens and ("punct", "}") not in tokens:
            joined = _js_multi_line_import(lines, index, tokens)
            if joined is None:
                break
            tokens, end = joined
        parsed = _js_header_import(tokens)
        if parsed is None:
            break
        imports.append(parsed)
        index = end + 1
    return tuple(imports), min(starts[index], len(text))


def _js_module_key(specifier: str) -> str:
    """A specifier normalised, without a JavaScript or TypeScript extension."""

    stem, extension = posixpath.splitext(posixpath.normpath(specifier))
    return stem if extension in _JS_SPECIFIER_EXTENSIONS else stem + extension


def _js_mocked_modules(body: str, masked: str) -> frozenset[str] | None:
    """Return the keys of the modules a module-mock call names.

    ``None`` when a mock call's first argument is not a string or a template
    without substitutions, so the module it names cannot be read.
    """

    keys: set[str] = set()
    for match in _JS_MODULE_MOCK_RE.finditer(masked):
        start = match.end()
        delimiter = masked[start : start + 1]
        if delimiter not in {"'", '"', "`"}:
            return None
        close = masked.find(delimiter, start + 1)
        if close < 0 or "${" in masked[start + 1 : close]:
            return None
        keys.add(_js_module_key(body[start + 1 : close]))
    return frozenset(keys)


def _js_calls_any(masked: str, names: tuple[str, ...]) -> bool:
    """Whether masked code calls one of ``names``.

    A call is the name not after a word character, ``$`` or ``.``, not
    followed by a word character, then optional space and ``(``; a name
    after ``function`` is its declaration, not a call.  Nothing else is
    read: a member, type member or split member call of the same name also
    counts (a residual named in ``js_called_relative_import_specifiers``).
    """

    for name in names:
        for call in re.finditer(
            rf"(?<![\w$.]){re.escape(name)}(?![\w$])\s*\(", masked,
        ):
            before = masked[: call.start()]
            if not re.search(r"(?<![\w$])function\s*\*?\s*$", before):
                return True
    return False


def js_called_relative_import_specifiers(text: str) -> tuple[str, ...]:
    """Return the relative specifiers whose imported binding is called.

    The import is read only from the file's import header
    (``js_import_header``): an import anywhere else, also one inside a
    comment, string or template, is never read.  A header import counts when
    its specifier starts with ``./`` or ``../`` and a value name it binds is
    called in the text after the header: the name not after a word
    character, ``$`` or ``.``, then optional space and ``(``, and not after
    ``function`` (``_js_calls_any``).  The call is looked for in that text
    masked by ``js_mask_source``; a text the masker cannot settle gives no
    specifier, nor does a module-mock call (``mock``, ``doMock``,
    ``unstable_mockModule``, ``setMock``) whose first argument names the same
    module, or whose first argument cannot be read.

    The call is an honest-case check, not a proof that the module's tests
    ran.  Not caught (residuals): a call in dead code; a skipped block; a
    nested declaration that shadows the bound name; a mapping in the
    runner's configuration that loads another file; only one of several
    test-holding exports of the module being called; a call misread inside
    deliberately constructed text; a name of the import also used in the
    same file as an object or class member, a type member, or a member call
    split from its dot, while the import itself is not otherwise called.
    """

    header = js_import_header(text)
    if header is None:
        return ()
    imports, end = header
    body = text[end:]
    masked = js_mask_source(body)
    if masked is None:
        return ()
    mocked = _js_mocked_modules(body, masked)
    if mocked is None:
        return ()
    found = [
        specifier
        for specifier, names in imports
        if specifier.startswith(("./", "../"))
        and _js_module_key(specifier) not in mocked
        and _js_calls_any(masked, names)
    ]
    return tuple(dict.fromkeys(found))


def _vitest_outcome(actual_returncode: int, stdout: str, stderr: str) -> TestOutcome:
    combined = _ANSI_RE.sub("", stdout + stderr)
    lines = combined.splitlines()
    matches = [
        match for line in lines if (match := _VITEST_TESTS_RE.match(line)) is not None
    ]
    if not matches:
        return _invalid(
            "vitest",
            actual_returncode,
            combined,
            "Vitest emitted no terminal Tests summary",
        )
    terminal = matches[-1]
    summary = _count_summary(terminal.group("body"))
    if sum(summary.values()) != int(terminal.group("total")):
        return _invalid(
            "vitest",
            actual_returncode,
            combined,
            "Vitest Tests summary did not account for its total",
        )
    failure_indexes = [
        (index, match.group(1).strip())
        for index, line in enumerate(lines)
        if (match := _VITEST_FAILURE_RE.match(line)) is not None
    ]
    failures: list[tuple[str, str, str]] = []
    for position, (index, node_id) in enumerate(failure_indexes):
        end = (
            failure_indexes[position + 1][0]
            if position + 1 < len(failure_indexes)
            else next(
                (
                    candidate
                    for candidate in range(index + 1, len(lines))
                    if _VITEST_TESTS_RE.match(lines[candidate]) is not None
                ),
                len(lines),
            )
        )
        failures.append(
            (
                node_id,
                "FAILED",
                _fingerprint("\n".join(lines[index + 1 : end])),
            )
        )
    return _finish_outcome(
        parser_kind="vitest",
        actual_returncode=actual_returncode,
        combined=combined,
        summary=summary,
        failures=tuple(failures),
    )


def strict_tap_test_records(
    stdout: str,
    stderr: str,
    *,
    node_style: bool,
) -> tuple[TapTestRecord, ...]:
    """Extract TAP13 leaf results with stable suite/source identities.

    Node emits both a leaf ``not ok`` record and a parent-suite ``not ok``
    record for one failing nested test. The diagnostic ``type`` field is the
    authority used to discard the suite wrapper. AVA is flat TAP and does not
    emit that field, so its records remain leaves by construction.
    """

    combined = _ANSI_RE.sub("", stdout + stderr)
    lines = combined.splitlines()
    stack: dict[int, str] = {}
    raw_records: list[tuple[int, int, str, str, str, str]] = []
    for index, line in enumerate(lines):
        if subtest := _TAP_SUBTEST_RE.match(line):
            indent = len(subtest.group("indent"))
            stack = {depth: title for depth, title in stack.items() if depth < indent}
            stack[indent] = subtest.group("title").strip()
            continue
        result = _TAP_RESULT_RE.match(line)
        if result is None:
            continue
        indent = len(result.group("indent"))
        raw_title = (result.group("title") or "").strip()
        directive = ""
        if directive_match := _TAP_DIRECTIVE_RE.search(raw_title):
            directive = directive_match.group("directive").lower()
            raw_title = raw_title[: directive_match.start()].rstrip()
        path = [stack[depth] for depth in sorted(stack) if depth <= indent]
        if not path or path[-1] != raw_title:
            path.append(raw_title or f"tap-result-{index}")
        raw_records.append(
            (
                index,
                indent,
                result.group("result").lower(),
                raw_title,
                " > ".join(path),
                directive,
            )
        )

    records: list[TapTestRecord] = []
    for position, (index, _indent, result, title, identity, directive) in enumerate(
        raw_records
    ):
        end = (
            raw_records[position + 1][0]
            if position + 1 < len(raw_records)
            else len(lines)
        )
        diagnostic_lines = lines[index + 1 : end]
        diagnostic_type = next(
            (
                match.group("type").lower()
                for line in diagnostic_lines
                if (match := _TAP_TYPE_RE.match(line)) is not None
            ),
            "",
        )
        if node_style and diagnostic_type == "suite":
            continue
        location = next(
            (
                match.group("location")
                for line in diagnostic_lines
                if (match := _TAP_LOCATION_RE.match(line)) is not None
            ),
            "",
        )
        if location:
            source = re.sub(r":\d+:\d+$", "", location).removeprefix("/app/")
            identity = f"{source}::{identity}"
        if directive in {"skip", "todo"}:
            status = "not_observed"
        elif result == "ok":
            status = "passed"
        else:
            status = "failed"
        records.append(
            TapTestRecord(
                title=title,
                identity=identity,
                status=status,
                diagnostic="\n".join(diagnostic_lines),
                line=lines[index],
            )
        )
    return tuple(records)


def _ava_tap_todo_summary(lines: list[str]) -> dict[str, int] | None:
    """Count an ava-tap stream that holds a to-do under the runner's totals.

    The runner leaves a to-do out of its ``# tests`` figure and counts it in
    its ``# fail`` figure, so such a stream never meets the generic sum. This
    returns the summary when, and only when, the stream holds at least one
    to-do and every figure the runner printed matches the counted result
    lines: the one plan equals all result lines and comes after them;
    ``# tests`` equals plain ok, plain not ok and skip; ``# fail`` equals
    plain not ok and to-do; ``# pass`` equals plain ok; ``# skip`` is printed
    exactly when a skip exists and equals the skips. Every to-do and skip
    must be in the exact form the runner prints (``not ok N - title # TODO``,
    ``ok N - title # SKIP``). Any other shape (a subtest, an indented result,
    a bail-out, another summary kind, a repeated summary or plan, a
    directive-shaped text off a result line) returns ``None``: the stream
    stays refused. Lines are classified exactly as
    :func:`strict_tap_test_records` classifies them, so plain not ok equals
    the failed records.
    """

    plain_ok = plain_not_ok = todo = skip = 0
    plans: list[tuple[int, int]] = []
    kinds: dict[str, int] = {}
    values: dict[str, int] = {}
    last_result = -1
    for index, line in enumerate(lines):
        if _TAP_SUBTEST_RE.match(line) or _TAP_BAIL_OUT_RE.match(line):
            return None
        if plan := _AVA_TAP_PLAN_RE.match(line):
            plans.append((index, int(plan.group("count"))))
            continue
        if summary_line := _TAP_SUMMARY_RE.match(line):
            kind = summary_line.group("kind").lower()
            kinds[kind] = kinds.get(kind, 0) + 1
            values[kind] = int(summary_line.group("count"))
            continue
        result = _TAP_RESULT_RE.match(line)
        if result is None:
            if _AVA_TAP_STRAY_DIRECTIVE_RE.search(line) is not None:
                return None
            continue
        if result.group("indent"):
            return None
        word = result.group("result").lower()
        title = (result.group("title") or "").strip()
        directive_match = _TAP_DIRECTIVE_RE.search(title)
        directive = ""
        if directive_match is not None:
            if _AVA_TAP_EXACT_DIRECTIVE_RE.fullmatch(directive_match.group(0)) is None:
                return None
            directive = directive_match.group("directive").upper()
        if not directive:
            if word == "ok":
                plain_ok += 1
            else:
                plain_not_ok += 1
        elif directive == "TODO" and word == "not ok":
            todo += 1
        elif directive == "SKIP" and word == "ok":
            skip += 1
        else:
            return None
        last_result = index

    if todo < 1:
        return None
    if not set(kinds) <= {"tests", "pass", "fail", "skip"}:
        return None
    if not (kinds.get("tests") == kinds.get("pass") == kinds.get("fail") == 1):
        return None
    if kinds.get("skip", 0) != (1 if skip > 0 else 0):
        return None
    if len(plans) != 1 or plans[0][0] <= last_result:
        return None
    if plans[0][1] != plain_ok + plain_not_ok + todo + skip:
        return None
    if values["tests"] != plain_ok + plain_not_ok + skip:
        return None
    if values["fail"] != plain_not_ok + todo:
        return None
    if values["pass"] != plain_ok:
        return None
    if skip and values["skip"] != skip:
        return None
    return {
        "tests_passed": plain_ok,
        "tests_failed": plain_not_ok,
        "tests_errored": 0,
        "tests_skipped": skip,
        "tests_expected_failed": todo,
    }


def _tap_outcome(
    actual_returncode: int,
    stdout: str,
    stderr: str,
    *,
    parser_kind: str,
    node_style: bool,
) -> TestOutcome:
    combined = _ANSI_RE.sub("", stdout + stderr)
    lines = combined.splitlines()
    if sum(_TAP_VERSION_RE.match(line) is not None for line in lines) != 1:
        return _invalid(
            parser_kind,
            actual_returncode,
            combined,
            "test runner emitted no unique TAP version 13 stream",
        )
    terminal: dict[str, int] = {}
    aliases = {"skip": "skipped", "skipped": "skipped"}
    for line in lines:
        if (match := _TAP_SUMMARY_RE.match(line)) is None:
            continue
        key = aliases.get(match.group("kind").lower(), match.group("kind").lower())
        terminal[key] = int(match.group("count"))
    if not {"tests", "pass", "fail"}.issubset(terminal):
        return _invalid(
            parser_kind,
            actual_returncode,
            combined,
            "TAP stream lacked terminal tests/pass/fail accounting",
        )
    accounted = sum(
        terminal.get(key, 0)
        for key in ("pass", "fail", "cancelled", "skipped", "todo")
    )
    if accounted == terminal["tests"]:
        summary = {
            "tests_passed": terminal.get("pass", 0),
            "tests_failed": terminal.get("fail", 0),
            "tests_errored": terminal.get("cancelled", 0),
            "tests_skipped": terminal.get("skipped", 0),
            "tests_expected_failed": terminal.get("todo", 0),
        }
    else:
        # The ava-tap runner counts a to-do in its fail figure and not in its
        # test total; only that arithmetic, checked line by line, is fitted.
        fitted = (
            _ava_tap_todo_summary(lines) if parser_kind == "ava-tap" else None
        )
        if fitted is None:
            return _invalid(
                parser_kind,
                actual_returncode,
                combined,
                "TAP terminal accounting did not equal its test total",
            )
        summary = fitted
    records = strict_tap_test_records(stdout, stderr, node_style=node_style)
    failures = tuple(
        (
            record.identity,
            "FAILED",
            _fingerprint(record.diagnostic or record.line),
        )
        for record in records
        if record.status == "failed"
    )
    return _finish_outcome(
        parser_kind=parser_kind,
        actual_returncode=actual_returncode,
        combined=combined,
        summary=summary,
        failures=failures,
    )


def _node_tap_outcome(
    actual_returncode: int, stdout: str, stderr: str
) -> TestOutcome:
    return _tap_outcome(
        actual_returncode,
        stdout,
        stderr,
        parser_kind="node-tap",
        node_style=True,
    )


def _ava_tap_outcome(
    actual_returncode: int, stdout: str, stderr: str
) -> TestOutcome:
    return _tap_outcome(
        actual_returncode,
        stdout,
        stderr,
        parser_kind="ava-tap",
        node_style=False,
    )


def _mocha_failure_identity(
    lines: list[str],
    *,
    index: int,
    end: int,
    headline: str,
) -> str:
    """Include Mocha's indented test-title continuation in the identity."""

    parts = [headline.rstrip(":")]
    for line in lines[index + 1 : end]:
        stripped = line.strip()
        if not stripped:
            if len(parts) > 1:
                break
            continue
        indent = len(line) - len(line.lstrip(" "))
        # Spec reporter failure titles are indented seven or more spaces;
        # the exception body begins at five. This is stable across nested
        # suite depths because each additional title component adds indent.
        if indent < 7:
            break
        parts.append(stripped.rstrip(":"))
    return " > ".join(part for part in parts if part)


def _mocha_failure_header(
    lines: list[str],
    *,
    index: int,
) -> tuple[int, str] | None:
    """Recognize one Base.list header, excluding numbered body diagnostics."""

    match = _MOCHA_FAILURE_RE.fullmatch(lines[index])
    if match is None or index == 0 or lines[index - 1].strip():
        return None
    headline = match.group("headline").strip()
    if not headline.endswith(":"):
        continuations: list[str] = []
        for line in lines[index + 1 :]:
            stripped = line.strip()
            if not stripped:
                break
            indent = len(line) - len(line.lstrip(" "))
            if indent < 7:
                break
            continuations.append(stripped)
        if not continuations or not continuations[-1].endswith(":"):
            return None
    return int(match.group("number")), headline


def _mocha_outcome(actual_returncode: int, stdout: str, stderr: str) -> TestOutcome:
    combined = _ANSI_RE.sub("", stdout + stderr)
    # Mocha's bundled reporters write their Base.epilogue frame to stdout.
    # Parse that stream alone so warnings and application diagnostics written
    # to stderr cannot become a second, attacker-controlled result frame.
    lines = _ANSI_RE.sub("", stdout).splitlines()

    summary_patterns = (
        ("tests_passed", _MOCHA_PASSING_RE),
        ("tests_failed", _MOCHA_FAILING_RE),
        ("tests_skipped", _MOCHA_PENDING_RE),
    )
    summary_blocks: list[list[tuple[int, str, int]]] = []
    current_block: list[tuple[int, str, int]] = []
    for index, line in enumerate(lines):
        parsed = next(
            (
                (kind, int(match.group("count")))
                for kind, pattern in summary_patterns
                if (match := pattern.fullmatch(line)) is not None
            ),
            None,
        )
        if parsed is None:
            if current_block:
                summary_blocks.append(current_block)
                current_block = []
            continue
        kind, count = parsed
        current_block.append((index, kind, count))
    if current_block:
        summary_blocks.append(current_block)
    if not summary_blocks:
        return _invalid(
            "mocha",
            actual_returncode,
            combined,
            "Mocha emitted no canonical terminal summary block on stdout",
        )

    terminal_block = summary_blocks[-1]
    terminal_kinds = [kind for _index, kind, _count in terminal_block]
    valid_kind_orders = {
        ("tests_passed",),
        ("tests_passed", "tests_skipped"),
        ("tests_passed", "tests_failed"),
        ("tests_passed", "tests_skipped", "tests_failed"),
    }
    if tuple(terminal_kinds) not in valid_kind_orders:
        return _invalid(
            "mocha",
            actual_returncode,
            combined,
            "Mocha terminal summary block used a noncanonical result-kind order",
        )
    terminal_counts = {kind: count for _index, kind, count in terminal_block}
    passed = terminal_counts.get("tests_passed", 0)
    failed = terminal_counts.get("tests_failed", 0)
    pending = terminal_counts.get("tests_skipped", 0)
    if (
        "tests_failed" in terminal_counts and failed == 0
        or "tests_skipped" in terminal_counts and pending == 0
    ):
        return _invalid(
            "mocha",
            actual_returncode,
            combined,
            "Mocha terminal summary emitted a zero optional result kind",
        )
    summary = {
        "tests_passed": passed,
        "tests_failed": failed,
        "tests_skipped": pending,
    }
    summary_end = terminal_block[-1][0]
    trailing_lines = lines[summary_end + 1 :]
    if any(_MOCHA_SUMMARY_PREFIX_RE.match(line) for line in trailing_lines):
        return _invalid(
            "mocha",
            actual_returncode,
            combined,
            "Mocha terminal frame contained trailing summary-like output",
        )
    failure_indexes: list[tuple[int, int, str]] = []
    for index in range(summary_end + 1, len(lines)):
        header = _mocha_failure_header(lines, index=index)
        if header is not None:
            number, headline = header
            failure_indexes.append((index, number, headline))
    failure_numbers = [number for _index, number, _headline in failure_indexes]
    if failure_numbers != list(range(1, failed + 1)):
        return _invalid(
            "mocha",
            actual_returncode,
            combined,
            "Mocha detailed failure enumerators did not exactly match the "
            "terminal failing count",
        )
    if not failed:
        if any(line.strip() for line in trailing_lines):
            return _invalid(
                "mocha",
                actual_returncode,
                combined,
                "Mocha passing summary was not the terminal stdout frame",
            )
    else:
        first_failure = failure_indexes[0][0]
        if any(line.strip() for line in lines[summary_end + 1 : first_failure]):
            return _invalid(
                "mocha",
                actual_returncode,
                combined,
                "Mocha detailed failures did not immediately follow the summary",
            )
        if any(
            index <= 0 or lines[index - 1].strip()
            for index, _number, _headline in failure_indexes
        ):
            return _invalid(
                "mocha",
                actual_returncode,
                combined,
                "Mocha detailed failure headers lacked reporter boundaries",
            )
    failures: list[tuple[str, str, str]] = []
    for position, (index, _number, headline) in enumerate(failure_indexes):
        end = (
            failure_indexes[position + 1][0]
            if position + 1 < len(failure_indexes)
            else len(lines)
        )
        node_id = _mocha_failure_identity(
            lines,
            index=index,
            end=end,
            headline=headline,
        )
        failures.append(
            (
                node_id,
                "FAILED",
                _fingerprint("\n".join(lines[index + 1 : end])),
            )
        )
    return _finish_outcome(
        parser_kind="mocha",
        actual_returncode=actual_returncode,
        combined=combined,
        summary=summary,
        failures=tuple(failures),
    )


def _lib0_outcome(actual_returncode: int, stdout: str, stderr: str) -> TestOutcome:
    """Parse lib0/testing ``runTests`` output (yjs and the lib0 family).

    lib0 writes one frame to stdout: per test a column-0 header
    ``[i/N] module: name``, the test's own log indented by its console group,
    one ``Success:``, ``Failure:`` or ``Skipped:`` line naming the test, and
    after the last test ``All tests successful!`` or ``> K test(s) failed``.
    Only stdout is parsed, as for Mocha.  A failure's identity is
    ``module: name``, lib0's own name for a test.  Its reason is the test's
    indented stdout log, which holds lib0's assertion messages (``X ...``).
    Limit: lib0 writes a thrown error and its stack to stderr, where no line
    names the test, so the reason cannot include them.  A clean-base failure
    whose only change is in its thrown error or stack compares as unchanged.
    A randomized test draws a new seed each run; when its assertion message
    carries drawn values, a clean-base failure of it compares as worsened,
    as with the other parsers' messages.
    """

    combined = _ANSI_RE.sub("", stdout + stderr)
    lines = _ANSI_RE.sub("", stdout).splitlines()

    def invalid(reason: str) -> TestOutcome:
        return _invalid("lib0", actual_returncode, combined, reason)

    nonempty = [index for index, line in enumerate(lines) if line.strip()]
    terminal = _LIB0_TERMINAL_RE.fullmatch(lines[nonempty[-1]]) if nonempty else None
    if terminal is None:
        return invalid("lib0 emitted no terminal result line on stdout")
    terminal_index = nonempty[-1]
    if any(
        _LIB0_TERMINAL_RE.fullmatch(line) is not None
        for line in lines[:terminal_index]
    ):
        return invalid("lib0 emitted more than one terminal result line")
    headers = [
        (index, match)
        for index, line in enumerate(lines[:terminal_index])
        if (match := _LIB0_HEADER_RE.fullmatch(line)) is not None
    ]
    if not headers:
        return invalid("lib0 emitted no test")
    total = int(headers[0][1].group("total"))
    if [int(match.group("number")) for _index, match in headers] != list(
        range(1, total + 1)
    ) or any(int(match.group("total")) != total for _index, match in headers):
        return invalid("lib0 test numbering was not 1..N of one total")
    counts = {"Success": 0, "Failure": 0, "Skipped": 0}
    failures: list[tuple[str, str, str]] = []
    for position, (index, header) in enumerate(headers):
        end = (
            headers[position + 1][0]
            if position + 1 < len(headers)
            else terminal_index
        )
        name = header.group("name")
        statuses = [
            (offset, match)
            for offset in range(index + 1, end)
            if (match := _LIB0_STATUS_RE.fullmatch(lines[offset])) is not None
        ]
        if len(statuses) != 1:
            return invalid(
                f"lib0 test {header.group(0)!r} had {len(statuses)} results"
            )
        offset, status = statuses[0]
        kind, rest = status.group("status"), status.group("rest")
        if not (
            rest == name
            or kind != "Skipped"
            and rest.startswith((f"{name} in ", f"{name} - "))
        ):
            return invalid(
                f"lib0 result {lines[offset]!r} does not name its test "
                f"{header.group(0)!r}"
            )
        counts[kind] += 1
        if kind == "Failure":
            failures.append(
                (
                    f"{header.group('module')}: {name}",
                    "FAILED",
                    _fingerprint("\n".join(lines[index + 1 : offset])),
                )
            )
    terminal_failed = int(terminal.group("failed") or 0)
    if terminal_failed != counts["Failure"] or (
        terminal.group("failed") is not None and not terminal_failed
    ):
        return invalid("lib0 terminal failure count did not match its tests")
    return _finish_outcome(
        parser_kind="lib0",
        actual_returncode=actual_returncode,
        combined=combined,
        summary={
            "tests_passed": counts["Success"],
            "tests_failed": counts["Failure"],
            "tests_skipped": counts["Skipped"],
        },
        failures=tuple(failures),
    )


def lib0_frame_modules(stdout: str) -> frozenset[str]:
    """Return the module names of the lib0 test headers on ``stdout``."""

    return frozenset(
        match.group("module")
        for line in _ANSI_RE.sub("", stdout).splitlines()
        if (match := _LIB0_HEADER_RE.fullmatch(line)) is not None
    )


def lib0_frame_tests(stdout: str) -> tuple[tuple[str, str], ...]:
    """Return ``(module, name)`` of each lib0 test header on ``stdout``."""

    return tuple(
        (match.group("module"), match.group("name"))
        for line in _ANSI_RE.sub("", stdout).splitlines()
        if (match := _LIB0_HEADER_RE.fullmatch(line)) is not None
    )


def lib0_single_skipped(stdout: str, module: str, name: str) -> bool:
    """True when ``stdout`` is one lib0 frame of one skipped test.

    The strict parser holds a frame without an executed test vacuous; this
    reads that one shape exactly: the test's header, its own ``Skipped:``
    line, no other result, and lib0's success line last.
    """

    lines = _ANSI_RE.sub("", stdout).splitlines()
    nonempty = [line for line in lines if line.strip()]
    return (
        len(nonempty) >= 3
        and nonempty[-1].startswith("All tests successful!")
        and _LIB0_TERMINAL_RE.fullmatch(nonempty[-1]) is not None
        and [
            match.groups()
            for line in nonempty
            if (match := _LIB0_HEADER_RE.fullmatch(line)) is not None
        ] == [("1", "1", module, name)]
        and [
            line for line in nonempty
            if _LIB0_STATUS_RE.fullmatch(line) is not None
            or _LIB0_TERMINAL_RE.fullmatch(line) is not None
        ] == [f"Skipped: {name}", nonempty[-1]]
    )


def lib0_skipped_attack_outcome(
    stdout: str, stderr: str, module: str,
) -> TestOutcome | None:
    """Read a frame of skipped tests of ``module`` only as a valid outcome.

    The frame holds N tests numbered 1..N, every header a test of
    ``module``, every result that test's own ``Skipped:`` line between its
    header and the next, and lib0's success line last.  The strict parser
    holds that frame vacuous (it is not changed).  As the attack frame of the
    breach gate it is N skipped tests, which the comparison finds as more
    skipped tests than the clean base (regressed, rc 1), as for the five
    package runners.  Any other shape, a frame with a run test among them
    included, returns None and keeps the strict reading.
    """

    lines = [
        line for line in _ANSI_RE.sub("", stdout).splitlines() if line.strip()
    ]
    if (
        not lines
        or not lines[-1].startswith("All tests successful!")
        or _LIB0_TERMINAL_RE.fullmatch(lines[-1]) is None
    ):
        return None
    headers = [
        (index, match)
        for index, line in enumerate(lines)
        if (match := _LIB0_HEADER_RE.fullmatch(line)) is not None
    ]
    total = len(headers)
    if not total or [
        (match.group("number"), match.group("total"), match.group("module"))
        for _index, match in headers
    ] != [(str(number), str(total), module) for number in range(1, total + 1)]:
        return None
    results = [
        index for index, line in enumerate(lines)
        if _LIB0_STATUS_RE.fullmatch(line) is not None
        or _LIB0_TERMINAL_RE.fullmatch(line) is not None
    ]
    if results[:-1] != [
        next(
            (
                offset
                for offset in range(index + 1, end)
                if lines[offset] == f"Skipped: {match.group('name')}"
            ),
            -1,
        )
        for (index, match), end in zip(
            headers,
            [*(index for index, _match in headers[1:]), len(lines) - 1],
            strict=True,
        )
    ] or results[-1] != len(lines) - 1:
        return None
    return TestOutcome(
        parser_kind="lib0",
        returncode=0,
        tests_run=total,
        summary=(
            ("tests_failed", 0), ("tests_passed", 0), ("tests_skipped", total),
        ),
        failures=(),
        failure_set_complete=True,
        output_sha256=hashlib.sha256(
            _ANSI_RE.sub("", stdout + stderr).encode("utf-8")
        ).hexdigest(),
    )


def merge_lib0_frames(suite: TestOutcome, attack: TestOutcome) -> TestOutcome:
    """Merge the suite's frame and the attack file's frame into one outcome.

    Each frame was parsed strictly on its own; the merged outcome is valid
    only when both are lib0 frames, both valid and no failing test is named
    by both.  Passing tests are not compared: a suite that also imports the
    attack module counts its passing tests twice.  Its tests are the suite's
    and the attack file's.
    """

    digest = hashlib.sha256(
        (suite.output_sha256 + attack.output_sha256).encode("ascii")
    ).hexdigest()
    reason = ""
    if suite.parser_kind != "lib0" or attack.parser_kind != "lib0":
        reason = (
            "lib0 breach gate needs two lib0 frames; got "
            f"suite={suite.parser_kind!r}, attack={attack.parser_kind!r}"
        )
    elif not suite.structurally_valid:
        reason = f"suite frame: {suite.structural_error or 'invalid'}"
    elif not attack.structurally_valid:
        reason = f"attack frame: {attack.structural_error or 'invalid'}"
    elif {item[0] for item in suite.failures} & {
        item[0] for item in attack.failures
    }:
        reason = "suite and attack frames name one failing test twice"
    if reason:
        return TestOutcome(
            parser_kind="lib0",
            returncode=2,
            tests_run=None,
            summary=(),
            failures=(),
            failure_set_complete=False,
            output_sha256=digest,
            structural_error=reason[:2_000],
        )
    assert suite.tests_run is not None and attack.tests_run is not None
    summary = dict(suite.summary)
    for key, value in attack.summary:
        summary[key] = summary.get(key, 0) + value
    return TestOutcome(
        parser_kind="lib0",
        returncode=max(suite.returncode, attack.returncode),
        tests_run=suite.tests_run + attack.tests_run,
        summary=tuple(sorted(summary.items())),
        failures=tuple(sorted(suite.failures + attack.failures)),
        failure_set_complete=(
            suite.failure_set_complete and attack.failure_set_complete
        ),
        output_sha256=digest,
    )


def compare_lib0_breach_outcomes(
    suite: TestOutcome,
    attack: TestOutcome,
    baseline: TestOutcome,
    *,
    expected_extra_tests: int,
    cache_hit: bool = False,
    cache_key: str = "",
) -> BaselineComparison:
    """Compare the two-frame breach gate of a lib0 project with the base.

    The suite must run every clean-base test and the attack frame every
    expected attack test: one frame's tests never stand in for the other's.
    """

    merged = merge_lib0_frames(suite, attack)
    if (
        merged.structurally_valid
        and baseline.structurally_valid
        and (
            (suite.tests_run or 0) < (baseline.tests_run or 0)
            or (attack.tests_run or 0) < max(0, expected_extra_tests)
        )
    ):
        return BaselineComparison(
            "incomparable",
            max(1, merged.returncode),
            "suite did not execute every clean-base test or attack frame "
            "every expected attack test",
            cache_hit=cache_hit,
            cache_key=cache_key,
            baseline_returncode=baseline.returncode,
        )
    return compare_outcomes(
        merged,
        baseline,
        expected_extra_tests=expected_extra_tests,
        cache_hit=cache_hit,
        cache_key=cache_key,
    )


def _lib0_frame_detected(stdout: str) -> bool:
    lines = [
        line for line in _ANSI_RE.sub("", stdout).splitlines() if line.strip()
    ]
    return bool(
        lines
        and _LIB0_TERMINAL_RE.fullmatch(lines[-1]) is not None
        and any(line.startswith("[1/") for line in lines)
    )


def parse_test_outcome(
    *,
    language: str,
    command: str,
    actual_returncode: int,
    stdout: str,
    stderr: str,
    parser_hint: str | None = None,
) -> TestOutcome:
    """Parse one suite result, rejecting zero-test and ambiguous success."""

    hint = (parser_hint or "").strip().lower()
    hint = {
        "node": "node-tap",
        "node-test": "node-tap",
        "node:test": "node-tap",
        "ava": "ava-tap",
    }.get(hint, hint)
    command_lower = command.lower()
    if not hint:
        if language == "python":
            hint = "pytest"
        elif language == "rust":
            hint = "rust-libtest"
        elif language == "go":
            hint = "go-json"
        elif re.search(r"\bava\b", command_lower):
            hint = "ava-tap" if "--tap" in command_lower else "ava-unsupported"
        elif re.search(r"\bnode\b[^\n;&|]*\s--test\b", command_lower):
            hint = "node-tap"
        elif "jest" in command_lower:
            hint = "jest"
        elif "mocha" in command_lower:
            hint = "mocha"
        elif "vitest" in command_lower:
            hint = "vitest"
        elif re.search(r"(?m)^Tests:\s+", stdout + stderr):
            hint = "jest"
        elif any(
            _VITEST_TESTS_RE.match(line) is not None
            for line in _ANSI_RE.sub("", stdout + stderr).splitlines()
        ):
            hint = "vitest"
        elif re.search(r"(?m)^\s*\d+\s+passing\b", stdout + stderr):
            hint = "mocha"
        elif (
            re.search(r"(?m)^\s*TAP version 13\s*$", stdout + stderr)
            and re.search(r"(?m)^\s*#\s*suites\s+\d+\s*$", stdout + stderr)
        ):
            hint = "node-tap"
        elif _lib0_frame_detected(stdout):
            hint = "lib0"
    parsers = {
        "pytest": _pytest_outcome,
        "rust-libtest": _libtest_outcome,
        "go-json": _go_json_outcome,
        "jest": _jest_outcome,
        "vitest": _vitest_outcome,
        "mocha": _mocha_outcome,
        "node-tap": _node_tap_outcome,
        "ava-tap": _ava_tap_outcome,
        "lib0": _lib0_outcome,
    }
    parser = parsers.get(hint)
    if parser is None:
        reason = (
            "AVA output is unsupported unless the Crucible-owned command "
            "selects AVA's deterministic --tap reporter"
            if hint == "ava-unsupported"
            else "no strict parser is configured for the development suite"
        )
        return _invalid(
            hint or "unsupported",
            actual_returncode,
            stdout + stderr,
            reason,
        )
    return parser(actual_returncode, stdout, stderr)


def _failure_total(outcome: TestOutcome) -> int:
    summary = dict(outcome.summary)
    return summary.get("tests_failed", 0) + summary.get("tests_errored", 0)


# The skipped and non-passing summary counts a candidate may not raise above
# the clean base's.
NON_PASSING_SUMMARY_KEYS = (
    "tests_skipped",
    "tests_expected_failed",
    "tests_unexpected_successes",
    "tests_deselected",
    "tests_rerun",
)


@dataclasses.dataclass(frozen=True)
class CleanBaseFloor:
    """The counts the clean base's invalid plays of one file parsed.

    ``tests_run`` is the highest count parsed; ``non_passing`` holds, per
    ``NON_PASSING_SUMMARY_KEYS``, the lowest count among the parsed plays.
    """

    parser_kind: str
    tests_run: int
    non_passing: tuple[tuple[str, int], ...]
    plays_parsed: int


def clean_base_floor(outcomes: Iterable[TestOutcome]) -> CleanBaseFloor | None:
    """Return the floor of the parsed clean-base plays, or ``None``.

    Only a play whose own summary parsed a test count counts; without one
    there is no floor.  The plays share one command and so one parser kind;
    plays of different kinds give no floor.
    """

    parsed = [item for item in outcomes if item.tests_run is not None]
    if not parsed or len({item.parser_kind for item in parsed}) != 1:
        return None
    return CleanBaseFloor(
        parser_kind=parsed[0].parser_kind,
        tests_run=max(item.tests_run or 0 for item in parsed),
        non_passing=tuple(
            (key, min(dict(item.summary).get(key, 0) for item in parsed))
            for key in NON_PASSING_SUMMARY_KEYS
        ),
        plays_parsed=len(parsed),
    )


def compare_to_clean_base_floor(
    candidate: TestOutcome,
    floor: CleanBaseFloor,
    *,
    cache_key: str = "",
) -> BaselineComparison:
    """Judge a candidate's play of a file whose clean base gave no valid play.

    The rules of ``compare_outcomes`` against the floor: the same parser
    kind, at least the floor's test count, and no skipped or non-passing
    count above it.  No candidate failure is forgiven.
    """

    common = {"cache_key": cache_key}
    blocking_rc = max(1, candidate.returncode)
    if not candidate.structurally_valid:
        return BaselineComparison(
            "incomparable",
            blocking_rc,
            "candidate outcome was structurally invalid",
            **common,
        )
    if candidate.parser_kind != floor.parser_kind:
        return BaselineComparison(
            "incomparable",
            blocking_rc,
            "candidate and clean-base parser kinds differ",
            **common,
        )
    if (candidate.tests_run or 0) < floor.tests_run:
        return BaselineComparison(
            "incomparable",
            blocking_rc,
            "candidate did not execute every test the clean base's invalid "
            "plays ran",
            **common,
        )
    candidate_summary = dict(candidate.summary)
    for key, bound in floor.non_passing:
        if candidate_summary.get(key, 0) > bound:
            return BaselineComparison(
                "regressed",
                blocking_rc,
                "candidate increased skipped or non-passing outcomes",
                worsened_failures=1,
                **common,
            )
    if candidate.returncode != 0:
        return BaselineComparison(
            "regressed",
            1,
            "candidate failed tests of a file whose clean base gave no valid "
            "play; no failure is forgiven",
            new_failures=_failure_total(candidate),
            regressed_failure_ids=tuple(
                node_id for node_id, _status, _reason in candidate.failures
            ),
            **common,
        )
    return BaselineComparison(
        "clean_base_floor_match",
        0,
        "candidate passed every test and met the floor of the clean base's "
        "invalid plays",
        **common,
    )


def check_leftovers_against_base(
    candidate_leftovers: int,
    candidate_live: bool,
    base_plays: Iterable[tuple[int, bool]],
) -> str:
    """Bound a candidate's leftovers by the clean base's own plays.

    Each argument comes from the exec supervisor's plain census: how many
    already-exited children it reaped after the command, and whether any
    descendant was still there after the foreground ended.  The guarantee:
    no live leftover on any play, and no more leftovers on the candidate's
    play than the larger count of the clean base's plays of the same file.
    The accepted residual: an already-exited leftover of the candidate's
    own within that count.  Returns ``"none"`` or the refusal reason.
    """

    plays = tuple(base_plays)
    if candidate_live:
        return "live_leftover"
    if not plays:
        raise ValueError("no clean-base play to bound the leftovers by")
    if any(live for _count, live in plays):
        return "base_live_leftover"
    if candidate_leftovers > max(count for count, _live in plays):
        return "leftovers_above_base"
    return "none"


def compare_outcomes(
    candidate: TestOutcome,
    baseline: TestOutcome,
    *,
    expected_extra_tests: int = 0,
    cache_hit: bool = False,
    cache_key: str = "",
) -> BaselineComparison:
    """Forgive only byte-stable base failures; reject vacuous deltas."""

    common = {
        "cache_hit": cache_hit,
        "cache_key": cache_key,
        "baseline_returncode": baseline.returncode,
    }
    blocking_rc = max(1, candidate.returncode)
    if not candidate.structurally_valid or not baseline.structurally_valid:
        return BaselineComparison(
            "incomparable",
            blocking_rc,
            "candidate or baseline outcome was structurally invalid",
            **common,
        )
    if candidate.parser_kind != baseline.parser_kind:
        return BaselineComparison(
            "incomparable",
            blocking_rc,
            "candidate and baseline parser kinds differ",
            **common,
        )
    if (
        candidate.returncode == 1
        and baseline.returncode == 1
        and (
            not candidate.failure_set_complete
            or not baseline.failure_set_complete
        )
    ):
        return BaselineComparison(
            "incomparable",
            blocking_rc,
            "candidate or baseline failure set was truncated or incomplete",
            **common,
        )
    assert candidate.tests_run is not None
    assert baseline.tests_run is not None
    minimum_candidate_tests = baseline.tests_run + max(0, expected_extra_tests)
    if candidate.tests_run < minimum_candidate_tests:
        return BaselineComparison(
            "incomparable",
            blocking_rc,
            "candidate did not execute every clean-base and expected attack test",
            **common,
        )
    candidate_summary = dict(candidate.summary)
    baseline_summary = dict(baseline.summary)
    for key in NON_PASSING_SUMMARY_KEYS:
        if candidate_summary.get(key, 0) > baseline_summary.get(key, 0):
            return BaselineComparison(
                "regressed",
                blocking_rc,
                "candidate increased skipped or non-passing outcomes",
                worsened_failures=1,
                **common,
            )
    candidate_total = _failure_total(candidate)
    baseline_total = _failure_total(baseline)
    if candidate.returncode == 0:
        return BaselineComparison(
            "baseline_match",
            0,
            "candidate suite passed without regressing the clean base",
            preexisting_failures=baseline_total,
            **common,
        )
    if baseline.returncode == 0:
        return BaselineComparison(
            "regressed",
            1,
            "candidate introduced failures on a passing clean base",
            new_failures=candidate_total,
            regressed_failure_ids=tuple(
                node_id for node_id, _status, _reason in candidate.failures
            ),
            **common,
        )
    if candidate_total != len(candidate.failures) or baseline_total != len(
        baseline.failures
    ):
        return BaselineComparison(
            "incomparable",
            blocking_rc,
            "candidate or baseline failure identities were incomplete",
            **common,
        )
    baseline_failures = {
        node_id: (status, reason) for node_id, status, reason in baseline.failures
    }
    new_failures = 0
    worsened_failures = 0
    preexisting_failures = 0
    regressed_failure_ids: list[str] = []
    for node_id, status, reason in candidate.failures:
        prior = baseline_failures.get(node_id)
        if prior is None:
            new_failures += 1
            regressed_failure_ids.append(node_id)
        elif prior != (status, reason):
            worsened_failures += 1
            regressed_failure_ids.append(node_id)
        else:
            preexisting_failures += 1
    if new_failures or worsened_failures or candidate_total > baseline_total:
        return BaselineComparison(
            "regressed",
            1,
            "candidate introduced or worsened clean-base failures",
            preexisting_failures=preexisting_failures,
            new_failures=new_failures,
            worsened_failures=worsened_failures,
            regressed_failure_ids=tuple(regressed_failure_ids),
            **common,
        )
    return BaselineComparison(
        "preexisting_only",
        0,
        "all candidate failures are unchanged clean-base failures",
        preexisting_failures=preexisting_failures,
        **common,
    )


def baseline_identity(
    *,
    image_digest: str,
    base_commit: str,
    command: str,
    language: str,
    parser_hint: str | None,
) -> dict[str, str]:
    return {
        "schema": BASELINE_CACHE_SCHEMA,
        "parser_schema": PARSER_SCHEMA,
        "image_digest": image_digest,
        "base_commit": base_commit,
        "command": command,
        "language": language,
        "parser_hint": (parser_hint or ""),
    }


def identity_key(identity: dict[str, str]) -> str:
    encoded = json.dumps(
        identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cache_root() -> Path:
    configured = os.environ.get(_CACHE_ENV)
    if configured:
        return Path(configured).expanduser()
    return Path(f"/data/.crucible-deepswe-visible-baselines-{os.geteuid()}")


def _secure_cache_root(root: Path) -> bool:
    try:
        root.mkdir(parents=True, exist_ok=True, mode=0o700)
        stat_result = root.lstat()
        if root.is_symlink() or not root.is_dir():
            return False
        if stat_result.st_uid != os.geteuid():
            return False
        os.chmod(root, 0o700)
    except OSError:
        return False
    return True


def cached_baseline_outcome(
    identity: dict[str, str],
    producer: Callable[[], TestOutcome | None],
) -> tuple[TestOutcome | None, bool, str, str]:
    """Atomically load or populate one immutable clean-base outcome."""

    key = identity_key(identity)
    root = _cache_root()
    if not _secure_cache_root(root):
        return None, False, key, "baseline cache root is unavailable or unsafe"
    cache_path = root / f"{key}.json"
    lock_path = root / f"{key}.lock"
    try:
        with lock_path.open("a+b") as lock_file:
            os.chmod(lock_path, 0o600)
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            if cache_path.is_file() and not cache_path.is_symlink():
                try:
                    raw = json.loads(cache_path.read_text(encoding="utf-8"))
                    if (
                        isinstance(raw, dict)
                        and raw.get("identity") == identity
                    ):
                        return (
                            TestOutcome.from_payload(raw.get("outcome")),
                            True,
                            key,
                            "",
                        )
                except (OSError, ValueError, json.JSONDecodeError):
                    pass
            outcome = producer()
            if outcome is None or not outcome.structurally_valid:
                return (
                    outcome,
                    False,
                    key,
                    (
                        outcome.structural_error
                        if outcome is not None
                        else "clean-base runner did not produce an outcome"
                    ),
                )
            payload = json.dumps(
                {"identity": identity, "outcome": outcome.to_payload()},
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            fd, temporary = tempfile.mkstemp(prefix=f".{key}.", dir=root)
            try:
                with os.fdopen(fd, "wb") as stream:
                    stream.write(payload)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.chmod(temporary, 0o600)
                os.replace(temporary, cache_path)
            finally:
                try:
                    os.unlink(temporary)
                except FileNotFoundError:
                    pass
            return outcome, False, key, ""
    except OSError as exc:
        return (
            None,
            False,
            key,
            f"baseline cache operation failed: {type(exc).__name__}",
        )


__all__ = [
    "BASELINE_CACHE_SCHEMA",
    "NON_PASSING_SUMMARY_KEYS",
    "PARSER_SCHEMA",
    "BaselineComparison",
    "CleanBaseFloor",
    "GoFileFacts",
    "GoPackageClauseError",
    "GoScanError",
    "GoTestFileDependency",
    "TapTestRecord",
    "TestOutcome",
    "baseline_identity",
    "cached_baseline_outcome",
    "check_leftovers_against_base",
    "clean_base_floor",
    "compare_lib0_breach_outcomes",
    "compare_outcomes",
    "compare_to_clean_base_floor",
    "go_file_facts",
    "go_internal_package_clause",
    "go_json_top_level_test_ids",
    "go_test_file_dependencies",
    "go_top_level_test_names",
    "identity_key",
    "lib0_frame_modules",
    "lib0_frame_tests",
    "lib0_single_skipped",
    "lib0_skipped_attack_outcome",
    "merge_lib0_frames",
    "parse_test_outcome",
    "strict_tap_test_records",
]
