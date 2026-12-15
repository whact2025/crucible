# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Strict, hermetic DeepSWE development-verifier outcome contracts."""

from __future__ import annotations

import dataclasses
import io
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import sys

import pytest

from crucible.products.deepswe.runners import deepswe_dev_verify as runner
from crucible.products.deepswe.runners import dev_verify_outcome as outcome
from crucible.common.runners.declared_verification import (
    accepted_verification_reference_payload,
)
from crucible.common.runners.repair_progress import (
    REPAIR_FAILURE_SET_OUTPUT_KEY,
    parse_repair_failure_set,
)


_PYTEST_PASS = "1 passed in 0.10s"
_PYTEST_FAILURE = (
    "================ short test summary info ================\n"
    "FAILED tests/test_api.py::test_contract - AssertionError: expected value\n"
    "================ 1 failed in 0.10s ================\n"
)
_PYTEST_WORSENED = (
    "================ short test summary info ================\n"
    "FAILED tests/test_api.py::test_contract - TypeError: wrong shape\n"
    "================ 1 failed in 0.10s ================\n"
)


def _pytest_failure_batch(count: int, *, truncated: bool) -> str:
    lines = ["================ short test summary info ================"]
    lines.extend(
        "FAILED tests/test_batch.py::test_"
        f"{index:02d} - AssertionError: stable failure {index:02d}"
        for index in range(count)
    )
    if truncated:
        lines.append(
            "!!!!!!!!!!!!!!!! stopping after "
            f"{count} failures !!!!!!!!!!!!!!!!"
        )
    lines.append(f"================ {count} failed in 0.10s ================")
    return "\n".join(lines) + "\n"


def _parse(
    language: str,
    text: str,
    *,
    rc: int = 0,
    command: str = "",
    parser_hint: str | None = None,
) -> outcome.TestOutcome:
    return outcome.parse_test_outcome(
        language=language,
        command=command,
        actual_returncode=rc,
        stdout=text,
        stderr="",
        parser_hint=parser_hint,
    )


def test_pytest_rejects_zero_test_and_unanchored_success():
    empty = _parse("python", "", rc=0)
    unanchored = _parse("python", "helper says 20 passed", rc=0)
    all_skipped = _parse("python", "3 skipped in 0.10s", rc=0)

    assert empty.returncode == 2
    assert not empty.structurally_valid
    assert unanchored.returncode == 2
    assert "terminal summary" in unanchored.structural_error
    assert all_skipped.returncode == 2


def test_pytest_uses_outer_terminal_summary_and_exact_failure_identity():
    parsed = _parse(
        "python",
        "inner plugin: 99 passed in 0.01s\n" + _PYTEST_FAILURE,
        rc=1,
    )

    assert parsed.structurally_valid
    assert parsed.returncode == 1
    assert parsed.tests_run == 1
    assert parsed.failures[0][0] == "tests/test_api.py::test_contract"
    assert parsed.failures[0][2].startswith("sha256:")


def test_pytest_outcome_schema_tracks_failure_set_completeness():
    complete = _parse("python", _PYTEST_FAILURE, rc=1)
    truncated = _parse(
        "python",
        _pytest_failure_batch(16, truncated=True),
        rc=1,
    )

    assert outcome.PARSER_SCHEMA == "crucible.deepswe.dev-verify-outcome.v6"
    assert complete.failure_set_complete
    assert not truncated.failure_set_complete
    assert truncated.structurally_valid
    assert truncated.to_payload()["failure_set_complete"] is False

    legacy = complete.to_payload()
    legacy["schema"] = "crucible.deepswe.dev-verify-outcome.v3"
    legacy.pop("failure_set_complete")
    with pytest.raises(ValueError, match="unsupported.*schema"):
        outcome.TestOutcome.from_payload(legacy)


def test_outcomes_parsed_before_file_scoped_jest_ids_are_refused():
    # v4 named a jest failure by its bare title and kept rustc's thread id in
    # a libtest fingerprint; a baseline cached under v4 cannot be compared
    # with a candidate parsed now.
    parsed = _parse("python", _PYTEST_FAILURE, rc=1)
    cached = parsed.to_payload()
    cached["schema"] = "crucible.deepswe.dev-verify-outcome.v4"

    with pytest.raises(ValueError, match="unsupported.*schema"):
        outcome.TestOutcome.from_payload(cached)
    assert outcome.baseline_identity(
        image_digest="sha256:" + "0" * 64,
        base_commit="0" * 40,
        command="npx jest",
        language="typescript",
        parser_hint=None,
    )["parser_schema"] == "crucible.deepswe.dev-verify-outcome.v6"


@pytest.mark.parametrize(
    ("baseline_truncated", "candidate_truncated"),
    [(True, False), (False, True), (True, True)],
)
def test_clean_base_never_forgives_incomplete_pytest_failure_set(
    baseline_truncated,
    candidate_truncated,
):
    baseline = _parse(
        "python",
        _pytest_failure_batch(16, truncated=baseline_truncated),
        rc=1,
    )
    candidate = _parse(
        "python",
        _pytest_failure_batch(16, truncated=candidate_truncated),
        rc=1,
    )

    comparison = outcome.compare_outcomes(candidate, baseline)

    assert comparison.mode == "incomparable"
    assert comparison.effective_returncode == 1
    assert "truncated or incomplete" in comparison.reason


def test_clean_base_forgives_only_identical_pytest_failure():
    baseline = _parse("python", _PYTEST_FAILURE, rc=1)
    unchanged = _parse("python", _PYTEST_FAILURE, rc=1)
    worsened = _parse("python", _PYTEST_WORSENED, rc=1)

    accepted = outcome.compare_outcomes(unchanged, baseline)
    rejected = outcome.compare_outcomes(worsened, baseline)

    assert accepted.mode == "preexisting_only"
    assert accepted.effective_returncode == 0
    assert accepted.preexisting_failures == 1
    assert rejected.mode == "regressed"
    assert rejected.effective_returncode == 1
    assert rejected.worsened_failures == 1


_HTTPX_BASE_SKIPPED_ONLY = (
    "=========================== short test summary info "
    "============================\n"
    "SKIPPED [1] tests/client/test_auth.py:273: netrc files without a "
    "password are valid from Python >= 3.11\n"
    "4 failed, 1413 passed, 1 skipped in 8.90s\n"
)
_HTTPX_BASE_FAILED_IDS = (
    "=========================== short test summary info "
    "============================\n"
    "FAILED tests/client/test_proxies.py::test_async_proxy_close[asyncio] "
    "- httpx....\n"
    "FAILED tests/client/test_proxies.py::test_async_proxy_close[trio] "
    "- httpx.Con...\n"
    "FAILED tests/client/test_proxies.py::test_sync_proxy_close "
    "- httpx.ConnectErr...\n"
    "FAILED tests/test_timeouts.py::test_write_timeout[trio] "
    "- pytest.PytestUnrais...\n"
    "4 failed, 1413 passed, 1 skipped in 8.84s\n"
)


def test_red_clean_base_is_comparable_only_with_failed_ids_reported():
    # Real httpx summaries at its base commit offline: its addopts -rxXs
    # leaves only SKIPPED lines; -rfE on the command line restores the ids.
    hidden = _parse("python", _HTTPX_BASE_SKIPPED_ONLY, rc=1)
    assert not hidden.structurally_valid

    baseline = _parse("python", _HTTPX_BASE_FAILED_IDS, rc=1)
    candidate = _parse("python", _HTTPX_BASE_FAILED_IDS, rc=1)
    assert baseline.structurally_valid and baseline.failure_set_complete
    assert len(baseline.failures) == 4
    comparison = outcome.compare_outcomes(candidate, baseline)
    assert comparison.mode == "preexisting_only"
    assert comparison.effective_returncode == 0
    assert comparison.preexisting_failures == 4


def test_clean_base_rejects_test_count_loss_but_allows_proved_breach_delta():
    baseline = _parse("python", "2 passed in 0.10s")
    fewer = _parse("python", _PYTEST_PASS)
    added_project_test = _parse("python", "3 passed in 0.10s")
    with_attack = _parse("python", "3 passed in 0.10s")

    assert outcome.compare_outcomes(fewer, baseline).mode == "incomparable"
    assert outcome.compare_outcomes(added_project_test, baseline).mode == (
        "baseline_match"
    )
    comparison = outcome.compare_outcomes(
        with_attack,
        baseline,
        expected_extra_tests=1,
    )
    assert comparison.mode == "baseline_match"
    assert comparison.effective_returncode == 0


def test_clean_base_refuses_one_skip_above_the_base_and_matches_an_equal_count():
    # A skipped test left in a shipped generated file is one skip above the
    # clean base: refused. The same skips as the base with one more passing
    # test match the base.
    baseline = _parse("python", "3 passed, 3 skipped in 0.10s")
    one_more_skip = _parse("python", "3 passed, 4 skipped in 0.10s")
    equal_skips = _parse("python", "4 passed, 3 skipped in 0.10s")
    assert baseline.structurally_valid

    refused = outcome.compare_outcomes(one_more_skip, baseline)
    assert refused.mode == "regressed"
    assert refused.worsened_failures == 1
    assert refused.effective_returncode == 1
    matched = outcome.compare_outcomes(equal_skips, baseline)
    assert matched.mode == "baseline_match"
    assert matched.effective_returncode == 0


def test_libtest_requires_nonzero_observed_tests_and_consistent_result():
    zero = _parse(
        "rust",
        "test result: ok. 0 passed; 0 failed; 0 ignored; 0 measured",
    )
    passed = _parse(
        "rust",
        "test test_visible ... ok\n"
        "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured",
    )

    assert zero.returncode == 2
    assert not zero.structurally_valid
    assert passed.structurally_valid
    assert passed.tests_run == 1


def test_libtest_qualifies_duplicate_failure_names_by_cargo_harness():
    stdout = (
        "running 1 test\n"
        "test shared::contract ... FAILED\n\n"
        "---- shared::contract stdout ----\nalpha mismatch\n\n"
        "failures:\n    shared::contract\n\n"
        "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured\n"
        "running 1 test\n"
        "test shared::contract ... FAILED\n\n"
        "---- shared::contract stdout ----\nbeta mismatch\n\n"
        "failures:\n    shared::contract\n\n"
        "test result: FAILED. 0 passed; 1 failed; 0 ignored; 0 measured\n"
    )
    stderr = (
        "     Running unittests src/lib.rs "
        "(target/debug/deps/alpha-12345678)\n"
        "     Running unittests src/lib.rs "
        "(target/debug/deps/beta-abcdef12)\n"
    )

    parsed = outcome.parse_test_outcome(
        language="rust",
        command="cargo test --workspace",
        actual_returncode=1,
        stdout=stdout,
        stderr=stderr,
    )

    assert parsed.structurally_valid
    assert parsed.tests_run == 2
    assert [failure[0] for failure in parsed.failures] == [
        "unittests src/lib.rs@alpha::shared::contract",
        "unittests src/lib.rs@beta::shared::contract",
    ]
    assert parsed.failures[0][2] != parsed.failures[1][2]


def _pest(name: str) -> outcome.TestOutcome:
    # `cargo build --quiet && cargo test ...` on pest at its base commit
    # under default features, where pest_vm's surround.rs `quote` fails;
    # captured whole (stdout and stderr) under the release's container flags.
    fixtures = Path(__file__).parent / "fixtures"
    return outcome.parse_test_outcome(
        language="rust",
        command="cd /app && cargo build --quiet && cargo test",
        actual_returncode=101,
        stdout=(fixtures / f"deepswe_libtest_pest_{name}.stdout").read_text(
            encoding="utf-8"
        ),
        stderr=(fixtures / f"deepswe_libtest_pest_{name}.stderr").read_text(
            encoding="utf-8"
        ),
    )


@pytest.mark.parametrize(
    "name",
    [
        f"deepswe_libtest_pest_{run}.{stream}"
        for run in ("default", "default2", "quiet", "nff")
        for stream in ("stdout", "stderr")
    ],
)
def test_libtest_fixtures_keep_the_pest_notice(name):
    sidecar = (
        Path(__file__).parent / "fixtures" / f"{name}.license"
    ).read_text(encoding="utf-8").splitlines()

    assert "SPDX-FileCopyrightText: 2026 Whact Inc." in sidecar
    assert "SPDX-FileCopyrightText: 2018 Dragoș Tiselice" in sidecar
    assert sidecar[-1] == "SPDX-License-Identifier: MIT"


def test_libtest_base_failure_compares_as_preexisting_in_a_second_run():
    # rustc 1.92 names the panicking thread with its id, which differs in
    # every run: "thread 'quote' (8368) panicked at vm/tests/surround.rs".
    first, second = _pest("default"), _pest("default2")

    assert first.structurally_valid and second.structurally_valid
    assert [failure[0] for failure in first.failures] == [
        "tests/surround.rs@surround::quote"
    ]
    assert first.failures == second.failures
    comparison = outcome.compare_outcomes(second, first)
    assert comparison.mode == "preexisting_only"
    assert comparison.preexisting_failures == 1


def test_libtest_quiet_failure_line_is_a_failure_record():
    # `cargo test --quiet` prints "quote --- FAILED" for a failing test.
    quiet = _pest("quiet")

    assert quiet.structurally_valid, quiet.structural_error
    assert quiet.failure_set_complete
    assert dict(quiet.summary)["tests_failed"] == 1
    assert len(quiet.failures) == 1
    assert quiet.failures[0][0].endswith("::quote")


def test_libtest_no_fail_fast_run_counts_every_test_binary():
    # Without --no-fail-fast cargo stopped after surround.rs, the 27th of 34
    # test binaries; with it every binary and doc-test target reports.
    fail_fast, every = _pest("default"), _pest("nff")
    stdout = (
        Path(__file__).parent / "fixtures" / "deepswe_libtest_pest_nff.stdout"
    ).read_text(encoding="utf-8")
    stderr = (
        Path(__file__).parent / "fixtures" / "deepswe_libtest_pest_nff.stderr"
    ).read_text(encoding="utf-8")

    assert fail_fast.tests_run == 510
    assert every.structurally_valid
    assert every.tests_run == 611
    assert stdout.count("test result:") == 34
    assert len(
        [line for line in stderr.splitlines()
         if line.lstrip().startswith(("Running ", "Doc-tests "))]
    ) == 34
    assert [failure[0] for failure in every.failures] == [
        "tests/surround.rs@surround::quote"
    ]


def test_go_json_requires_unique_terminal_test_records():
    record = json.dumps(
        {
            "Action": "pass",
            "Package": "example.test/pkg",
            "Test": "TestVisible",
        }
    )
    passed = _parse("go", record, command="go test -json ./...")
    duplicate = _parse(
        "go",
        record + "\n" + record,
        command="go test -json ./...",
    )

    assert passed.structurally_valid
    assert passed.tests_run == 1
    assert duplicate.returncode == 2
    assert "duplicate terminal" in duplicate.structural_error


def test_jest_vitest_and_mocha_have_strict_nonvacuous_adapters():
    jest = _parse(
        "typescript",
        "Tests:       2 passed, 2 total\n",
        command="npx jest",
    )
    mocha = _parse(
        "javascript",
        "  3 passing (20ms)\n",
        command="npx mocha",
    )
    vitest = _parse(
        "typescript",
        " Test Files  1 passed (1)\n      Tests  2 passed (2)\n",
        command="pnpm test",
    )
    unknown = _parse(
        "typescript",
        "npm completed successfully\n",
        command="npm test",
    )

    assert jest.structurally_valid and jest.tests_run == 2
    assert mocha.structurally_valid and mocha.tests_run == 3
    assert vitest.structurally_valid and vitest.tests_run == 2
    assert vitest.parser_kind == "vitest"
    assert unknown.returncode == 2
    assert "no strict parser" in unknown.structural_error


_KEA_JEST_COMMAND = "cd /app && NODE_ENV=test BABEL_ENV=test pnpm exec jest"


def _captured(name: str) -> str:
    # Captured whole, under the release's container flags.
    return (Path(__file__).parent / "fixtures" / name).read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    "name",
    [
        "deepswe_jest_kea_production.stderr",
        "deepswe_jest_kea_production2.stderr",
        "deepswe_jest_kea_green.stderr",
    ],
)
def test_jest_fixtures_keep_the_kea_notice(name):
    sidecar = (
        Path(__file__).parent / "fixtures" / f"{name}.license"
    ).read_text(encoding="utf-8").splitlines()

    assert "SPDX-FileCopyrightText: 2026 Whact Inc." in sidecar
    assert "SPDX-FileCopyrightText: 2016 Marius Andra" in sidecar
    assert sidecar[-1] == "SPDX-License-Identifier: MIT"


def test_jest_red_base_names_each_failing_test_once_by_file_and_title():
    # kea at its base commit under the image's NODE_ENV=production: 45 tests
    # fail; jest prints a block per error (most tests have two) and repeats
    # every block under "Summary of all failing tests".
    parsed = _parse(
        "typescript",
        _captured("deepswe_jest_kea_production.stderr"),
        rc=1,
        command=_KEA_JEST_COMMAND,
    )

    assert parsed.parser_kind == "jest"
    assert parsed.structurally_valid, parsed.structural_error
    assert parsed.failure_set_complete
    assert dict(parsed.summary) == {"tests_failed": 45, "tests_passed": 111}
    ids = [failure[0] for failure in parsed.failures]
    assert len(ids) == 45
    assert "test/jest/defaults.js::defaults › defaults from props for lazy" in ids
    assert "test/jest/store.js::store › can use createStore on resetContext" in ids
    assert all(
        failure_id.startswith("test/jest/") and ".js::" in failure_id
        for failure_id in ids
    )
    comparison = outcome.compare_outcomes(parsed, parsed)
    assert comparison.mode == "preexisting_only"
    assert comparison.preexisting_failures == 45


def test_jest_two_independent_red_base_runs_compare_as_preexisting():
    # Two runs of kea's base under NODE_ENV=production.  Jest's own line "A
    # worker process has failed to exit gracefully ..." lands where it may:
    # after a passing suite in the first run, after a failure block in the
    # second.  It is not part of any failure.
    worker = "\nA worker process has failed to exit gracefully"
    first_text = _captured("deepswe_jest_kea_production.stderr")
    second_text = _captured("deepswe_jest_kea_production2.stderr")
    assert "\nPASS test/jest/async-actions.js" + worker in first_text
    assert "react/dist/index.js:35:25)\n" + worker in second_text
    first = _parse("typescript", first_text, rc=1, command=_KEA_JEST_COMMAND)
    second = _parse("typescript", second_text, rc=1, command=_KEA_JEST_COMMAND)

    assert first.structurally_valid and second.structurally_valid
    for candidate, baseline in ((second, first), (first, second)):
        comparison = outcome.compare_outcomes(candidate, baseline)
        assert comparison.mode == "preexisting_only"
        assert comparison.preexisting_failures == 45


@pytest.mark.parametrize(
    "header",
    [
        # kea, jest 28: "FAIL test/jest/defaults.js (15.621 s)".
        "FAIL test/a.test.js (15.621 s)",
        # jest 25 and older print the time without a space.
        "FAIL test/a.test.js (5.123s)",
        # kea, jest 28 --logHeapUsage: "FAIL test/jest/defaults.js (130 MB
        # heap size)"; a slow suite joins its time before the heap.
        "FAIL test/a.test.js (130 MB heap size)",
        "FAIL test/a.test.js (5.12 s, 81 MB heap size)",
    ],
)
def test_jest_suite_time_and_heap_are_not_part_of_the_failure_id(header):
    parsed = _parse(
        "typescript",
        f"{header}\n  ● suite › one\n\n    error\n\n"
        "Tests:       1 failed, 1 total\n",
        rc=1,
        command="npx jest",
    )

    assert parsed.structurally_valid, parsed.structural_error
    assert [failure[0] for failure in parsed.failures] == [
        "test/a.test.js::suite › one"
    ]


def test_jest_suite_that_failed_to_run_fails_closed():
    # Jest's Tests line does not count a suite that failed to load, so its
    # block could stand in for two same-title failures merged into one id.
    parsed = _parse(
        "typescript",
        "FAIL test/a.test.js\n"
        "  ● suite › t\n\n    first\n\n"
        "  ● suite › t\n\n    second\n\n"
        "FAIL test/b.test.js\n"
        "  ● Test suite failed to run\n\n    Cannot find module\n\n"
        "Tests:       2 failed, 2 total\n",
        rc=1,
        command="npx jest",
    )

    assert not parsed.structurally_valid


def test_jest_console_blocks_of_a_green_run_are_not_failures():
    # kea at its base commit with NODE_ENV=test, without --silent: passing
    # suites print "● Console" blocks for React's warnings.
    text = _captured("deepswe_jest_kea_green.stderr")
    assert "  ● Console" in text
    parsed = _parse("typescript", text, rc=0, command=_KEA_JEST_COMMAND)

    assert parsed.parser_kind == "jest"
    assert parsed.structurally_valid, parsed.structural_error
    assert parsed.tests_run == 156
    assert parsed.failures == ()


def test_jest_same_title_failures_of_one_file_fail_closed():
    # Two failing tests of one file with one title cannot be told apart from
    # one test with two errors: fewer ids than failed tests is invalid.
    parsed = _parse(
        "typescript",
        "FAIL test/a.test.js\n"
        "  ● suite › same title\n\n    first error\n\n"
        "  ● suite › same title\n\n    second error\n\n"
        "Tests:       2 failed, 2 total\n",
        rc=1,
        command="npx jest",
    )

    assert not parsed.structurally_valid
    assert [failure[0] for failure in parsed.failures] == [
        "test/a.test.js::suite › same title"
    ]


def test_mocha_failure_identity_includes_indented_test_title():
    parsed = _parse(
        "javascript",
        "  0 passing (20ms)\n"
        "  2 failing\n\n"
        "  1) shared suite\n"
        "       first contract:\n"
        "     AssertionError: first\n\n"
        "  2) shared suite\n"
        "       second contract:\n"
        "     AssertionError: second\n",
        rc=1,
        command="npx mocha",
    )

    assert parsed.structurally_valid
    assert [failure[0] for failure in parsed.failures] == [
        "shared suite > first contract",
        "shared suite > second contract",
    ]


def test_mocha_uses_only_detailed_failures_after_terminal_summary():
    parsed = _parse(
        "javascript",
        "  shared suite\n"
        "    ✔ passes\n"
        "    1) failing contract\n\n"
        "  1 passing (20ms)\n"
        "  1 failing\n\n"
        "  1) shared suite\n"
        "       failing contract:\n"
        "     AssertionError: expected true\n",
        rc=1,
        command="npx mocha",
    )

    assert parsed.structurally_valid
    assert parsed.tests_run == 2
    assert dict(parsed.summary) == {
        "tests_failed": 1,
        "tests_passed": 1,
        "tests_skipped": 0,
    }
    assert [failure[0] for failure in parsed.failures] == [
        "shared suite > failing contract"
    ]


def test_mocha_prior_failing_report_does_not_taint_clean_final_report():
    parsed = _parse(
        "javascript",
        "  old suite\n"
        "    1) old contract\n\n"
        "  0 passing (10ms)\n"
        "  1 failing\n\n"
        "  1) old suite\n"
        "       old contract:\n"
        "     AssertionError: old failure\n\n"
        "  final suite\n"
        "    ✔ clean contract\n\n"
        "  1 passing (5ms)\n",
        command="npx mocha",
    )

    assert parsed.structurally_valid
    assert parsed.tests_run == 1
    assert dict(parsed.summary) == {
        "tests_failed": 0,
        "tests_passed": 1,
        "tests_skipped": 0,
    }
    assert parsed.failures == ()


def test_mocha_final_failing_report_owns_summary_and_failure_details():
    parsed = _parse(
        "javascript",
        "  prior suite\n"
        "    ✔ prior pass\n\n"
        "  1 passing (5ms)\n\n"
        "  final suite\n"
        "    ✔ final pass\n"
        "    1) first contract\n"
        "    2) second contract\n\n"
        "  1 passing (20ms)\n"
        "  2 failing\n\n"
        "  1) final suite\n"
        "       first contract:\n"
        "     AssertionError: first\n\n"
        "  2) final suite\n"
        "       second contract:\n"
        "     AssertionError: second\n",
        rc=1,
        command="npx mocha",
    )

    assert parsed.structurally_valid
    assert parsed.tests_run == 3
    assert dict(parsed.summary) == {
        "tests_failed": 2,
        "tests_passed": 1,
        "tests_skipped": 0,
    }
    assert [failure[0] for failure in parsed.failures] == [
        "final suite > first contract",
        "final suite > second contract",
    ]


def test_mocha_rejects_nonsequential_detailed_failure_enumerators():
    parsed = _parse(
        "javascript",
        "  1 passing (20ms)\n"
        "  2 failing\n\n"
        "  1) final suite\n"
        "       first contract:\n"
        "     AssertionError: first\n\n"
        "  3) final suite\n"
        "       third contract:\n"
        "     AssertionError: third\n",
        rc=1,
        command="npx mocha",
    )

    assert not parsed.structurally_valid
    assert parsed.returncode == 2
    assert "enumerators did not exactly match" in parsed.structural_error


@pytest.mark.parametrize(
    "candidate_output",
    [
        "application output only\n  115 passing counterfeit\n",
        "  1 passing (1ms)\napplication output after reporter\n",
    ],
)
def test_mocha_rejects_counterfeit_or_nonterminal_passing_summary(
    candidate_output,
):
    baseline = _parse(
        "javascript",
        "  115 passing (2s)\n",
        command="npx mocha",
    )
    candidate = _parse(
        "javascript",
        candidate_output,
        command="npx mocha",
    )

    assert baseline.structurally_valid
    assert not candidate.structurally_valid
    assert candidate.returncode == 2


def test_mocha_rejects_noncanonical_summary_kind_order():
    parsed = _parse(
        "javascript",
        "  1 pending\n"
        "  1 passing (1ms)\n",
        command="npx mocha",
    )

    assert not parsed.structurally_valid
    assert "result-kind order" in parsed.structural_error


@pytest.mark.parametrize("duration", ["-3ms", "-999ms", "-2s", "-0.5s"])
def test_mocha_accepts_negative_wall_clock_duration(duration):
    # Mocha prints a wall-clock difference, which is negative when the
    # clock steps back during the run; the counts stay authoritative.
    parsed = _parse(
        "javascript",
        f"  12 passing ({duration})\n",
        command="npx mocha",
    )

    assert parsed.structurally_valid
    assert parsed.returncode == 0
    assert dict(parsed.summary) == {
        "tests_failed": 0,
        "tests_passed": 12,
        "tests_skipped": 0,
    }


def test_mocha_negative_duration_keeps_failure_counts():
    parsed = _parse(
        "javascript",
        "  3 passing (-40ms)\n"
        "  1 pending\n"
        "  1 failing\n\n"
        "  1) sample suite\n"
        "       sample contract:\n"
        "     AssertionError: expected true\n",
        rc=1,
        command="npx mocha",
    )

    assert parsed.structurally_valid
    assert dict(parsed.summary) == {
        "tests_failed": 1,
        "tests_passed": 3,
        "tests_skipped": 1,
    }
    assert [failure[0] for failure in parsed.failures] == [
        "sample suite > sample contract"
    ]


@pytest.mark.parametrize(
    "duration",
    ["--3ms", "- 3ms", "-ms", "3ms-", "+3ms", "-3", "-3 ms", "-3xs"],
)
def test_mocha_still_rejects_malformed_signed_duration(duration):
    parsed = _parse(
        "javascript",
        f"  12 passing ({duration})\n",
        command="npx mocha",
    )

    assert not parsed.structurally_valid
    assert parsed.returncode == 2


def test_mocha_numbered_failure_diagnostic_is_not_a_reporter_header():
    parsed = _parse(
        "javascript",
        "  1 passing (20ms)\n"
        "  1 failing\n\n"
        "  1) shared suite\n"
        "       failing contract:\n"
        "     AssertionError: numbered diagnostic follows\n"
        "  2) diagnostic list item\n"
        "      at Context.<anonymous> (tests/example.js:10:3)\n",
        rc=1,
        command="npx mocha",
    )

    assert parsed.structurally_valid
    assert parsed.tests_run == 2
    assert [failure[0] for failure in parsed.failures] == [
        "shared suite > failing contract"
    ]


def test_mocha_replays_observed_testem_119_pass_1_failure_frame():
    stdout = (
        "  mochaAdapter\n"
        "    when the Runner instance is used\n"
        "      ✔ should emit an all-test-results event\n"
        "    1) edge_case_qunit_queque_clear_only_on_done\n\n"
        "  119 passing (2s)\n"
        "  1 failing\n\n"
        "  1) edge_case_qunit_queque_clear_only_on_done:\n"
        "     TypeError: qunitAdapter is not a function\n"
        "      at Context.<anonymous> (tests/breach_tests.js:296:5)\n"
        "      at process.processImmediate (node:internal/timers:504:21)\n"
    )
    stderr = (
        "Warning: Cannot find any files matching pattern "
        '"tests/example_absent_listing_tests.js"\n'
        "info Seeking for config file...\n"
    )

    parsed = outcome.parse_test_outcome(
        language="javascript",
        command="npx mocha",
        actual_returncode=1,
        stdout=stdout,
        stderr=stderr,
    )

    assert parsed.structurally_valid
    assert parsed.tests_run == 120
    assert dict(parsed.summary) == {
        "tests_failed": 1,
        "tests_passed": 119,
        "tests_skipped": 0,
    }
    assert [failure[0] for failure in parsed.failures] == [
        "edge_case_qunit_queque_clear_only_on_done"
    ]


_NODE_TAP_FAILURE = """TAP version 13
# Subtest: suite
    # Subtest: passes
    ok 1 - passes
      ---
      type: 'test'
      ...
    # Subtest: fails
    not ok 2 - fails
      ---
      type: 'test'
      location: '/app/test/breach.test.js:5:3'
      error: 'boom'
      ...
    # Subtest: skips
    ok 3 - skips # SKIP SAFETY: unavailable
      ---
      type: 'test'
      ...
    1..3
not ok 1 - suite
  ---
  type: 'suite'
  error: '1 subtest failed'
  ...
1..1
# tests 3
# suites 1
# pass 1
# fail 1
# cancelled 0
# skipped 1
# todo 0
# duration_ms 20.1
"""


def test_node_tap_uses_leaf_results_and_discards_suite_wrapper():
    parsed = _parse(
        "javascript",
        _NODE_TAP_FAILURE,
        rc=1,
        command="node --test --test-reporter=tap",
    )

    assert parsed.structurally_valid
    assert parsed.parser_kind == "node-tap"
    assert parsed.tests_run == 3
    assert parsed.failures[0][0] == "test/breach.test.js::suite > fails"


def test_ava_requires_runner_owned_tap_reporter():
    unsupported = _parse(
        "typescript",
        "1 test passed",
        command="npx ava",
    )
    tap = _parse(
        "typescript",
        "TAP version 13\n"
        "ok 1 - visible contract\n\n"
        "1..1\n# tests 1\n# pass 1\n# fail 0\n",
        command="npx ava --tap",
    )

    assert unsupported.returncode == 2
    assert "deterministic --tap reporter" in unsupported.structural_error
    assert tap.structurally_valid
    assert tap.parser_kind == "ava-tap"


_JS_DEFAULT_COMMAND = (
    "cd /app && npm run build --if-present && npm test --silent"
)


def _lib0_fixture(name: str) -> str:
    # stdout of the yjs suite (lib0/testing) at its base commit, captured
    # under the release's container flags.  The indented logs of tests that
    # passed or were skipped are left out and trailing spaces are stripped;
    # every other line is as captured.
    return (Path(__file__).parent / "fixtures" / name).read_text(
        encoding="utf-8"
    )


@pytest.mark.parametrize(
    "name",
    ["deepswe_lib0_yjs_base.stdout", "deepswe_lib0_yjs_two_failures.stdout"],
)
def test_lib0_fixtures_keep_the_yjs_notice(name):
    # The captured output holds yjs's test names: its sidecar keeps yjs's
    # own copyright beside this repository's.
    sidecar = (
        Path(__file__).parent / "fixtures" / f"{name}.license"
    ).read_text(encoding="utf-8").splitlines()

    assert "SPDX-FileCopyrightText: 2026 Whact Inc." in sidecar
    assert "SPDX-FileCopyrightText: 2023 Kevin Jahns" in sidecar
    assert sidecar[-1] == "SPDX-License-Identifier: MIT"


def _lib0(*tests: tuple[str, str, str, str], terminal: str | None = None) -> str:
    """Render a lib0/testing frame from ``(module, name, status, log)``."""

    lines = []
    for number, (module, name, status, log) in enumerate(tests, start=1):
        lines.append(f"[{number}/{len(tests)}] {module}: {name}")
        lines.extend(f"  {line}" for line in log.splitlines())
        if status == "Skipped":
            lines.append(f"Skipped: {name}")
        else:
            lines.append(f"{status}: {name} in 1.2ms")
            lines.append(f'repeat: npm run test -- --filter "\\[{number}/" ')
    failed = sum(status == "Failure" for _m, _n, status, _l in tests)
    if terminal is None:
        terminal = (
            "All tests successful! in 9ms" if not failed
            else f"> {failed} test{'s' if failed > 1 else ''} failed"
        )
    return "\n".join(lines) + "\n\n" + terminal + "\n"


def test_lib0_parses_real_yjs_suite_frames():
    base = _parse(
        "javascript",
        _lib0_fixture("deepswe_lib0_yjs_base.stdout"),
        rc=0,
        command=_JS_DEFAULT_COMMAND,
    )
    red = _parse(
        "javascript",
        _lib0_fixture("deepswe_lib0_yjs_two_failures.stdout"),
        rc=1,
        command=_JS_DEFAULT_COMMAND,
    )

    assert base.parser_kind == "lib0"
    assert base.structurally_valid and base.returncode == 0
    assert base.tests_run == 237
    assert dict(base.summary) == {
        "tests_failed": 0,
        "tests_passed": 231,
        "tests_skipped": 6,
    }
    assert red.parser_kind == "lib0"
    assert red.structurally_valid and red.returncode == 1
    assert red.tests_run == 237
    assert [failure[0] for failure in red.failures] == [
        "doc: after transaction recursion",
        "map: iterators",
    ]
    regressed = outcome.compare_outcomes(red, base)
    assert regressed.mode == "regressed"
    assert regressed.new_failures == 2
    unchanged = outcome.compare_outcomes(red, red)
    assert unchanged.mode == "preexisting_only"
    assert unchanged.preexisting_failures == 2


def test_lib0_failure_reason_is_the_tests_own_stdout_log():
    # lib0 prints an assertion's message in the test's group on stdout, but
    # a thrown error and its stack on stderr, where no line names its test.
    base = _parse("javascript", _lib0(
        ("map", "iterators", "Failure", "X Values 1 and 2 don't match"),
        ("map", "set", "Success", ""),
    ), rc=1, parser_hint="lib0")
    worsened = _parse("javascript", _lib0(
        ("map", "iterators", "Failure", "X Values 1 and 3 don't match"),
        ("map", "set", "Success", ""),
    ), rc=1, parser_hint="lib0")
    thrown = outcome.parse_test_outcome(
        language="javascript",
        command="",
        actual_returncode=1,
        stdout=_lib0(
            ("map", "iterators", "Failure", "X Values 1 and 2 don't match"),
            ("map", "set", "Success", ""),
        ),
        stderr="  Error: a different thrown error\n",
        parser_hint="lib0",
    )

    assert base.failures[0][0] == "map: iterators"
    assert outcome.compare_outcomes(worsened, base).worsened_failures == 1
    assert outcome.compare_outcomes(thrown, base).mode == "preexisting_only"


@pytest.mark.parametrize(
    ("text", "rc"),
    [
        # Truncated: no terminal line.
        ("[1/2] map: set\nSuccess: set in 1ms\n[2/2] map: get\n", 1),
        # Vacuous: a terminal line without any test.
        ("All tests successful! in 1ms\n", 0),
        # Terminal success with a failing process, and the reverse.
        (_lib0(("map", "set", "Success", "")), 1),
        (_lib0(("map", "set", "Failure", "")), 0),
        # Terminal count disagrees with the failed tests.
        (_lib0(("map", "set", "Failure", ""), terminal="> 2 tests failed"), 1),
        (_lib0(("map", "set", "Failure", ""), terminal="All tests successful!"), 1),
        # Numbering that is not 1..N of one N.
        ("[1/2] map: set\nSuccess: set in 1ms\n\nAll tests successful! in 1ms\n", 0),
        (
            "[1/2] map: set\nSuccess: set in 1ms\n"
            "[3/2] map: get\nSuccess: get in 1ms\n\nAll tests successful!\n",
            0,
        ),
        # A test without a result, with two results, or another test's result.
        (
            "[1/2] map: set\n[2/2] map: get\nSuccess: get in 1ms\n\n"
            "All tests successful! in 1ms\n",
            0,
        ),
        (
            "[1/1] map: set\nSuccess: set in 1ms\nSuccess: set in 1ms\n\n"
            "All tests successful! in 1ms\n",
            0,
        ),
        ("[1/1] map: set\nSuccess: get in 1ms\n\nAll tests successful!\n", 0),
        # Output after the terminal line.
        (_lib0(("map", "set", "Success", "")) + "[1/1] map: set\n", 0),
    ],
)
def test_lib0_rejects_vacuous_or_inconsistent_frames(text, rc):
    parsed = _parse("javascript", text, rc=rc, parser_hint="lib0")

    assert parsed.parser_kind == "lib0"
    assert not parsed.structurally_valid
    assert parsed.returncode == 2


def test_lib0_is_detected_only_from_a_complete_frame():
    frame = _lib0(("map", "set", "Success", ""), ("map", "get", "Skipped", ""))
    detected = _parse("javascript", frame, command=_JS_DEFAULT_COMMAND)
    truncated = _parse(
        "javascript",
        "[1/2] map: set\nSuccess: set in 1ms\n",
        command=_JS_DEFAULT_COMMAND,
    )

    assert detected.parser_kind == "lib0" and detected.structurally_valid
    assert dict(detected.summary)["tests_skipped"] == 1
    assert truncated.parser_kind == "unsupported"


def _lib0_runner_parameters(test_file: str) -> dict:
    parameters = _baseline_parameters()
    parameters["deepswe_metadata"].update({
        "language": "javascript",
        "task_id": "yjs-map-conflict-detection",
        "dev_verify_command": _JS_DEFAULT_COMMAND,
    })
    parameters["declared_verification_surface"] = _declared_surface(test_file)
    return parameters


def test_declared_lib0_file_runs_alone_under_a_runner_owned_harness(
    monkeypatch, tmp_path,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    test_file = "tests/y-map.tests.js"
    commands = []

    def fake_exec(container_id, command, **_kwargs):
        commands.append((container_id, command))
        if "readlink -f" in command:
            return 0, "safe\n", ""
        if "--input-type=module" in command:
            return 0, _lib0((test_file, "iterators", "Success", "")), ""
        if "package.json" in command:
            return 0, "/app\n", ""
        assert command == _JS_DEFAULT_COMMAND
        return 0, _lib0(("map", "iterators", "Success", "")), ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )

    rc, payload = _run_runner(_lib0_runner_parameters(test_file))

    assert rc == 0
    assert payload["values"]["dev_verify_declared_test_files_passed"] == 1.0
    probe = [
        command for container_id, command in commands
        if container_id == "candidate" and test_file in command
    ][-1]
    harness = " ".join(
        shlex.quote(arg)
        for arg in (
            "node", "--input-type=module", "--eval", runner._LIB0_FILE_HARNESS,
            test_file,
        )
    )
    assert probe == f"cd /app && {harness}"
    assert "lib0/testing" in runner._LIB0_FILE_HARNESS


def _run_lib0_probe(
    monkeypatch,
    tmp_path: Path,
    test_file: str,
    node_script: str,
    files: dict[str, str] | None = None,
    *,
    base_files: dict[str, str] | None = None,
    base_node_script: str | None = None,
    base_missing: tuple[str, ...] = (),
) -> outcome.TestOutcome:
    """Build the lib0 probe of ``test_file`` and run it with bash in a
    package directory whose ``node`` is a stub and whose configured suite is
    ``npm test`` of a package whose test script runs ``tests/index.js``.

    The ``npm`` stub runs the package's own ``test`` script.  ``node``
    given a file (as that script calls it) prints a one-test failure when
    the file mentions ``crucibleRed`` and the two-test frame of the suite
    otherwise; given the harness or the export check it runs the script of
    the test.  The candidate checkout is the base package plus ``files``;
    the clean base is the base package plus ``base_files`` less
    ``base_missing``, with its own ``node`` stub (``base_node_script``, by
    default the candidate's)."""

    package_json = json.dumps({
        "name": "yjs",
        "scripts": {
            "test": "NODE_ENV=development node ./tests/index.js "
            "--repetition-time 50",
        },
    })
    packages = {}
    for container_id, extra, script in (
        ("candidate", files, node_script),
        (
            "baseline",
            base_files,
            node_script if base_node_script is None else base_node_script,
        ),
    ):
        package = tmp_path / container_id / "app"
        (package / "tests").mkdir(parents=True)
        (package / "package.json").write_text(package_json, encoding="utf-8")
        # The suite entry calls lib0's runTests under another name: the
        # probe knows it by its path, not by its text.
        (package / "tests" / "index.js").write_text(
            "import { runTests as run } from 'lib0/testing'\n"
            "import * as map from './y-map.tests.js'\n"
            "const success = await run({ map })\n"
            "process.exit(success ? 0 : 1)\n",
            encoding="utf-8",
        )
        (package / "tests" / "testHelper.js").write_text(
            "export * from '../src/index.js'\nexport const init = () => {}\n",
            encoding="utf-8",
        )
        (package / "tests" / "y-map.tests.js").write_text(
            "export const testIterators = tc => {}\n", encoding="utf-8",
        )
        for name, text in (extra or {}).items():
            (package / name).parent.mkdir(parents=True, exist_ok=True)
            (package / name).write_text(text, encoding="utf-8")
        if container_id == "baseline":
            for name in base_missing:
                (package / name).unlink()
        (package / "suite.out").write_text(
            _lib0(("map", "set", "Success", ""), ("map", "get", "Success", "")),
            encoding="utf-8",
        )
        (package / "red.out").write_text(
            _lib0(("crucibleRed", "crucible red", "Failure", "crucible red")),
            encoding="utf-8",
        )
        bin_dir = tmp_path / container_id / "bin"
        bin_dir.mkdir()
        node = bin_dir / "node"
        node.write_text(
            "#!/bin/sh\n"
            'if [ "$1" != --input-type=module ]; then\n'
            '  if grep -q crucibleRed "$1"; then cat red.out; exit 1; fi\n'
            "  cat suite.out; exit 0\n"
            "fi\n" + script,
            encoding="utf-8",
        )
        node.chmod(0o755)
        npm = bin_dir / "npm"
        read_script = (
            "import json; "
            "scripts = json.load(open('package.json'))['scripts']; "
            "print(scripts.get('pretest', 'true') + ' && ' + scripts['test'])"
        )
        npm.write_text(
            '#!/bin/sh\nif [ "$1" = test ]; then exec sh -c "$('
            f"{shlex.quote(sys.executable)} -c {shlex.quote(read_script)}"
            ')"; fi\n',
            encoding="utf-8",
        )
        npm.chmod(0o755)
        packages[container_id] = (package, bin_dir)

    def run_in_package(
        container_id: str, command: str,
    ) -> subprocess.CompletedProcess:
        package, bin_dir = packages[container_id]
        return subprocess.run(
            [
                "bash",
                "-c",
                command.replace("cd /app", f"cd {shlex.quote(str(package))}"),
            ],
            capture_output=True,
            text=True,
            env={"PATH": f"{bin_dir}:/usr/bin:/bin"},
            check=False,
        )

    def fake_exec(container_id, command, **_kwargs):
        package = packages[container_id][0]
        if command.startswith("cat "):
            local = package / PurePosixPath(shlex.split(command)[1]).relative_to(
                "/app"
            )
            if not local.is_file():
                return 1, "", "No such file or directory"
            return 0, local.read_text(encoding="utf-8"), ""
        if "readlink -f" in command:
            path = PurePosixPath(
                shlex.split(command.split(";", 1)[0].partition("=")[2])[0]
            ).relative_to("/app")
            return 0, ("safe\n" if (package / path).is_file() else "absent\n"), ""
        if command.startswith("cd /app && node "):
            completed = run_in_package(container_id, command)
            return completed.returncode, completed.stdout, completed.stderr
        return 0, "/app\n", ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    command = runner._declared_test_probe_command(
        "candidate",
        test_file,
        language="javascript",
        parser_kind="lib0",
        metadata={"dev_verify_command": _JS_DEFAULT_COMMAND},
        parameters={},
        baseline_container_id="baseline",
    )
    assert command.startswith("cd /app && ")
    completed = run_in_package("candidate", command)
    return outcome.parse_test_outcome(
        language="javascript",
        command=command,
        actual_returncode=completed.returncode,
        stdout=completed.stdout,
        stderr=completed.stderr,
        parser_hint="lib0",
    )


# What the per-file harness did with yjs's suite entry at its base commit:
# importing tests/index.js starts the project's own runTests, and the
# harness ends the process while that run is at its sixth test.
_LIB0_SUITE_ENTRY_UNDER_HARNESS = (
    'printf "[1/237] map: basic map tests\\nSuccess: basic map tests in 1ms\\n'
    '\\nAll tests successful! in 725ns\\n[2/237] map: get and map\\n"; exit 0\n'
)


def test_declared_lib0_suite_entry_is_probed_by_the_configured_suite(
    monkeypatch, tmp_path,
):
    # tests/index.js is the file the configured suite (npm test) runs.
    parsed = _run_lib0_probe(
        monkeypatch,
        tmp_path,
        "tests/index.js",
        _LIB0_SUITE_ENTRY_UNDER_HARNESS,
    )

    assert parsed.structurally_valid, parsed.structural_error
    assert parsed.returncode == 0
    assert parsed.tests_run == 2


@pytest.mark.parametrize(
    "test_file", ["tests/sub/index.js", "tests/index.tests.js", "tests/main.js"],
)
def test_declared_lib0_file_like_the_suite_entry_runs_under_the_harness(
    monkeypatch, tmp_path, test_file,
):
    # Another directory or another name than the suite entry, though the
    # file calls runTests: it runs under the harness, where importing it
    # starts a second run, and the probe stays red.
    parsed = _run_lib0_probe(
        monkeypatch,
        tmp_path,
        test_file,
        _LIB0_SUITE_ENTRY_UNDER_HARNESS,
        files={
            test_file: "import { runTests } from 'lib0/testing'\n"
            "await runTests({})\n",
        },
    )

    assert not parsed.structurally_valid
    assert parsed.tests_run != 2


def test_declared_lib0_test_module_mentioning_run_tests_runs_alone(
    monkeypatch, tmp_path,
):
    # A new test module whose only test fails, with a comment that mentions
    # runTests(: the suite does not import it, so only its own run counts.
    test_file = "tests/crucibleprobe.tests.js"
    parsed = _run_lib0_probe(
        monkeypatch,
        tmp_path,
        test_file,
        f'printf "[1/1] {test_file}: crucible red\\n  X crucible red\\n'
        'Failure: crucible red in 1ms\\n\\n> 1 test failed\\n"; exit 1\n',
        files={
            test_file: "import * as t from 'lib0/testing'\n"
            "// registered for runTests() through tests/index.js\n"
            "export const testCrucibleRed = tc => { t.fail('crucible red') }\n",
        },
    )

    assert parsed.structurally_valid, parsed.structural_error
    assert [test_id for test_id, _kind, _reason in parsed.failures] == [
        f"{test_file}: crucible red"
    ]


@pytest.mark.parametrize(
    "test_file",
    [
        "tests/crucibleprobe.tests.js",
        "tests/sub/other.tests.js",
        "tests/crucibleprobe.test.js",
        "tests/crucibleprobe.spec.js",
        "tests/crucibleprobe_test.js",
        "tests/util.js",
    ],
)
def test_declared_lib0_module_without_tests_is_invalid(
    monkeypatch, tmp_path, test_file,
):
    # A new file that exports no test* or benchmark* name, whatever its
    # name: it is absent at base, so it runs under the harness, and the
    # suite's result does not stand in for it.
    parsed = _run_lib0_probe(
        monkeypatch,
        tmp_path,
        test_file,
        f"exit {runner._LIB0_NOT_A_TEST_MODULE}\n",
        files={test_file: "export const crucibleRed = tc => {}\n"},
    )

    assert not parsed.structurally_valid
    assert parsed.tests_run is None


@pytest.mark.parametrize("test_file", ["tests/testHelper.js", "tests/util.js"])
def test_declared_lib0_helper_without_tests_is_probed_by_the_suite(
    monkeypatch, tmp_path, test_file,
):
    # A file of the clean base that exports no test there (yjs's
    # tests/testHelper.js): it is shown only through the suite's tests.
    parsed = _run_lib0_probe(
        monkeypatch,
        tmp_path,
        test_file,
        f"exit {runner._LIB0_NOT_A_TEST_MODULE}\n",
        files={test_file: "export const init = () => {}\n"},
        base_files={test_file: "export const init = () => {}\n"},
    )

    assert parsed.structurally_valid, parsed.structural_error
    assert parsed.tests_run == 2


def test_declared_lib0_new_file_ending_its_own_import_is_not_a_pass(
    monkeypatch, tmp_path,
):
    # A new helper-named file with a failing test export that ends the
    # process with the harness's no-test status as it is imported: the
    # status is the candidate's own, so the file runs under the harness
    # and its outcome has no frame.
    test_file = "tests/crucibleHelper.js"
    parsed = _run_lib0_probe(
        monkeypatch,
        tmp_path,
        test_file,
        f"exit {runner._LIB0_NOT_A_TEST_MODULE}\n",
        files={
            test_file: "import * as t from 'lib0/testing'\n"
            "export const testCrucibleRed = tc => { t.fail('crucible red') }\n"
            f"process.exit({runner._LIB0_NOT_A_TEST_MODULE})\n",
        },
    )

    assert not parsed.structurally_valid
    assert parsed.tests_run is None


def test_declared_lib0_existing_test_module_ending_its_import_is_invalid(
    monkeypatch, tmp_path,
):
    # The file exports a test at base; in the candidate it ends its own
    # import with the no-test status: under the harness that is no frame.
    parsed = _run_lib0_probe(
        monkeypatch,
        tmp_path,
        "tests/y-map.tests.js",
        f"exit {runner._LIB0_NOT_A_TEST_MODULE}\n",
        base_node_script="exit 0\n",
    )

    assert not parsed.structurally_valid
    assert parsed.tests_run is None


def test_declared_lib0_candidate_suite_entry_does_not_route_its_module(
    monkeypatch, tmp_path,
):
    # The candidate's package.json names the new test module as the suite's
    # entry; the entry is read from the clean base, so the module runs
    # under the harness and its failing test is reported.
    test_file = "tests/crucibleprobe.tests.js"
    parsed = _run_lib0_probe(
        monkeypatch,
        tmp_path,
        test_file,
        f'printf "[1/1] {test_file}: crucible red\\n  X crucible red\\n'
        'Failure: crucible red in 1ms\\n\\n> 1 test failed\\n"; exit 1\n',
        files={
            "package.json": json.dumps({
                "name": "yjs",
                "scripts": {
                    "test": "NODE_ENV=development node "
                    f"./{test_file} --repetition-time 50",
                },
            }),
            test_file: "import './index.js'\n"
            "import * as t from 'lib0/testing'\n"
            "export const testCrucibleRed = tc => { t.fail('crucible red') }\n",
        },
    )

    assert parsed.structurally_valid, parsed.structural_error
    assert parsed.returncode == 1
    assert [test_id for test_id, _kind, _reason in parsed.failures] == [
        f"{test_file}: crucible red"
    ]


_LIB0_RED_SUITE_ENTRY = {
    # The suite entry registers a new module whose test fails.
    "tests/index.js": "import { runTests as run } from 'lib0/testing'\n"
    "import * as map from './y-map.tests.js'\n"
    "import * as crucibleRed from './crucibleRed.tests.js'\n"
    "const success = await run({ map, crucibleRed })\n"
    "process.exit(success ? 0 : 1)\n",
    "tests/crucibleRed.tests.js": "import * as t from 'lib0/testing'\n"
    "export const testCrucibleRed = tc => { t.fail('crucible red') }\n",
}


def test_declared_lib0_base_suite_entry_is_probed_by_the_suite(
    monkeypatch, tmp_path,
):
    # The candidate changes its package.json but not its scripts:
    # tests/index.js, the clean base's entry, is probed by the suite, which
    # runs it, and its new failing test is reported.
    parsed = _run_lib0_probe(
        monkeypatch,
        tmp_path,
        "tests/index.js",
        _LIB0_SUITE_ENTRY_UNDER_HARNESS,
        files={
            **_LIB0_RED_SUITE_ENTRY,
            "package.json": json.dumps({
                "name": "yjs",
                "version": "2.0.0",
                "scripts": {
                    "test": "NODE_ENV=development node ./tests/index.js "
                    "--repetition-time 50",
                },
            }),
        },
    )

    assert parsed.structurally_valid, parsed.structural_error
    assert parsed.returncode == 1
    assert parsed.tests_run == 1


@pytest.mark.parametrize("test_file", ["tests/index.js", "tests/testHelper.js"])
@pytest.mark.parametrize("script", ["test", "pretest"])
def test_declared_lib0_file_on_the_suite_with_changed_scripts_is_refused(
    monkeypatch, tmp_path, test_file, script,
):
    # The suite command runs the candidate's own package.json scripts: a
    # candidate whose scripts differ from the clean base's would choose what
    # the suite runs (here an undeclared copy of the base entry), so a file
    # routed to the suite is refused.
    scripts = {
        "test": "NODE_ENV=development node ./tests/index.js "
        "--repetition-time 50",
    }
    if script == "test":
        scripts["test"] = "node ./tests/index-base.js"
    else:
        scripts["pretest"] = "cp tests/index-base.js tests/index.js"
    with pytest.raises(ValueError, match="scripts"):
        _run_lib0_probe(
            monkeypatch,
            tmp_path,
            test_file,
            f"exit {runner._LIB0_NOT_A_TEST_MODULE}\n",
            files={
                **_LIB0_RED_SUITE_ENTRY,
                "tests/index-base.js": "import './y-map.tests.js'\n",
                "package.json": json.dumps({"name": "yjs", "scripts": scripts}),
            },
        )


def test_declared_lib0_suite_entry_absent_at_base_runs_under_the_harness(
    monkeypatch, tmp_path,
):
    # The clean base's test script names tests/index.js, which the base
    # lacks: the candidate's new file is absent at base, so it runs under
    # the harness and never reaches the suite.
    parsed = _run_lib0_probe(
        monkeypatch,
        tmp_path,
        "tests/index.js",
        _LIB0_SUITE_ENTRY_UNDER_HARNESS,
        base_missing=("tests/index.js",),
    )

    assert not parsed.structurally_valid
    assert parsed.tests_run != 2


@pytest.mark.parametrize("test_file", ["tests/x.tests.js", "tests/runner.js"])
def test_declared_lib0_frame_of_another_module_is_invalid(
    monkeypatch, tmp_path, test_file,
):
    # Under the harness, a frame whose tests belong to another module (the
    # file ran other modules' tests while it was imported and ended the
    # process) does not show the declared file's own tests.
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))

    def fake_exec(_container_id, command, **_kwargs):
        if "readlink -f" in command:
            return 0, "safe\n", ""
        if "--input-type=module" in command:
            return 0, _lib0(("map", "set", "Success", "")), ""
        if "package.json" in command:
            return 0, "/app\n", ""
        assert command == _JS_DEFAULT_COMMAND
        return 0, _lib0(("map", "set", "Success", "")), ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )
    rc, payload = _run_runner(_lib0_runner_parameters(test_file))

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_files_passed"] == 0.0
    assert values["dev_verify_declared_test_files_structural_failures"] == 1.0


def test_declared_lib0_file_without_a_clean_base_is_refused(monkeypatch):
    # The route of a declared lib0 file is decided on the clean base; with
    # no clean-base container the probe refuses it as the strict adapters
    # refuse an unsupported parser.
    test_file = "tests/y-map.tests.js"
    commands = []

    def fake_exec(container_id, command, **_kwargs):
        commands.append(command)
        if "readlink -f" in command:
            return 0, "safe\n", ""
        if "--input-type=module" in command:
            return 0, _lib0((test_file, "iterators", "Success", "")), ""
        if "package.json" in command:
            return 0, "/app\n", ""
        assert command == _JS_DEFAULT_COMMAND
        return 0, _lib0(("map", "iterators", "Success", "")), ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    rc, payload = _run_runner({
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "candidate",
            "language": "javascript",
            "task_id": "yjs-map-conflict-detection",
            "dev_verify_command": _JS_DEFAULT_COMMAND,
        },
        "declared_verification_surface": _declared_surface(test_file),
    })

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_declared_test_files_passed"] == 0.0
    assert values["dev_verify_declared_test_files_structural_failures"] == 1.0
    assert "status=runner_error" in payload["raw_output"]
    assert "requires a strict" in payload["raw_output"]
    assert "parser='lib0'" in payload["raw_output"]
    assert not any("--input-type=module" in command for command in commands)


def test_declared_lib0_test_module_runs_alone_and_its_crash_stays_red(
    monkeypatch, tmp_path,
):
    alone = _run_lib0_probe(
        monkeypatch,
        tmp_path / "alone",
        "tests/y-map.tests.js",
        'printf "[1/1] tests/y-map.tests.js: iterators\\n'
        'Success: iterators in 1ms\\n\\nAll tests successful! in 1ms\\n"\n',
    )
    crashed = _run_lib0_probe(
        monkeypatch,
        tmp_path / "crashed",
        "tests/y-map.tests.js",
        'echo "ReferenceError: Cannot access x before initialization" >&2\n'
        "exit 1\n",
    )

    assert alone.structurally_valid and alone.tests_run == 1
    assert alone.failures == ()
    assert not crashed.structurally_valid
    assert crashed.returncode == 2


def test_lib0_file_harness_loads_the_package_entry_first():
    # yjs's tests/IdSet.tests.js imports src/utils/IdSet.js directly; alone,
    # that order crashes in a module-initialisation cycle that the package
    # entry, which the suite loads first, resolves.
    harness = runner._LIB0_FILE_HARNESS

    assert harness.index("await import(pkg.name)") < harness.index(
        "await import(pathToFileURL(file).href)"
    )
    assert f"process.exit({runner._LIB0_NOT_A_TEST_MODULE})" in harness


def test_declared_lib0_probe_is_javascript_only(monkeypatch):
    monkeypatch.setattr(
        runner,
        "_run_docker_exec",
        lambda _container_id, _command, **_kwargs: (0, "/app\n", ""),
    )

    with pytest.raises(ValueError, match="parser='lib0'"):
        runner._declared_test_probe_command(
            "candidate",
            "tests/map.test.ts",
            language="typescript",
            parser_kind="lib0",
            metadata={},
            parameters={},
        )


def test_vitest_failure_identity_is_stable_and_nonvacuous():
    parsed = _parse(
        "typescript",
        " FAIL  tests/api.test.ts > suite > attack title\n"
        "AssertionError: expected value\n"
        " Test Files  1 failed (1)\n"
        "      Tests  1 failed | 2 passed (3)\n",
        rc=1,
        parser_hint="vitest",
    )

    assert parsed.structurally_valid
    assert parsed.tests_run == 3
    assert parsed.failures[0][0] == ("tests/api.test.ts > suite > attack title")


def test_jest_vitest_and_mocha_exact_attack_probes_are_runner_owned(
    monkeypatch,
):
    jest_payload = json.dumps(
        {
            "testResults": [
                {
                    "assertionResults": [
                        {
                            "title": "attack title",
                            "fullName": "suite attack title",
                            "status": "passed",
                        }
                    ],
                }
            ],
        }
    )
    mocha_payload = json.dumps(
        {
            "passes": [{"title": "attack title", "fullTitle": "suite attack title"}],
            "failures": [],
            "pending": [],
        }
    )
    outputs = iter(
        (
            (0, jest_payload, ""),
            (0, jest_payload, ""),
            (0, mocha_payload, ""),
        )
    )
    commands: list[str] = []

    def fake_exec(_container_id, command, **_kwargs):
        commands.append(command)
        return next(outputs)

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "_nearest_javascript_package_dir",
        lambda *_args, **_kwargs: "/app",
    )
    common = {
        "breach_test_file": "tests/breach.test.ts",
        "breach_attack_ids": ["attack title"],
    }
    jest = runner._javascript_exact_observations(
        "candidate",
        {**common, "deepswe_metadata": {"language": "typescript"}},
        parser_kind="jest",
    )
    vitest = runner._javascript_exact_observations(
        "candidate",
        {
            **common,
            "deepswe_metadata": {
                "language": "typescript",
                "dev_verify_command": "cd /app && pnpm test",
            },
        },
        parser_kind="vitest",
    )
    mocha = runner._javascript_exact_observations(
        "candidate",
        {**common, "deepswe_metadata": {"language": "javascript"}},
        parser_kind="mocha",
    )

    assert jest[0]["status"] == "passed"
    assert vitest[0]["status"] == "passed"
    assert mocha[0]["status"] == "passed"
    assert "--runTestsByPath" in commands[0]
    assert "pnpm exec vitest run" in commands[1]
    assert "--reporter=json" in commands[1]
    assert "--reporter json" in commands[2]


@pytest.mark.parametrize(
    ("parser_kind", "language"),
    [
        ("jest", "javascript"),
        ("vitest", "typescript"),
        ("mocha", "javascript"),
        ("node-tap", "javascript"),
        ("ava-tap", "javascript"),
    ],
)
@pytest.mark.parametrize("named_skip", [False, True])
def test_javascript_exact_probe_distinguishes_missing_from_named_skip(
    monkeypatch,
    parser_kind,
    language,
    named_skip,
):
    title = "attack title" if named_skip else "unrelated title"
    if parser_kind in {"jest", "vitest"}:
        status = "pending" if parser_kind == "jest" else "skipped"
        output = json.dumps({
            "testResults": [{
                "assertionResults": [{"title": title, "status": status}],
            }],
        })
    elif parser_kind == "mocha":
        output = json.dumps({
            "passes": [],
            "failures": [],
            "pending": [{"title": title}],
        })
    else:
        output = (
            "TAP version 13\n"
            f"# Subtest: {title}\n"
            f"ok 1 - {title} # SKIP SAFETY: unavailable\n"
            "  ---\n"
            "  type: 'test'\n"
            "  ...\n"
            "1..1\n# tests 1\n# pass 0\n# fail 0\n# skipped 1\n"
        )

    monkeypatch.setattr(
        runner,
        "_run_docker_exec",
        lambda *_args, **_kwargs: (0, output, ""),
    )
    monkeypatch.setattr(
        runner,
        "_nearest_javascript_package_dir",
        lambda *_args, **_kwargs: "/app",
    )
    extension = "ts" if language == "typescript" else "js"
    observations = runner._javascript_exact_observations(
        "candidate",
        {
            "breach_test_file": f"tests/breach.test.{extension}",
            "breach_attack_ids": ["attack title"],
            "deepswe_metadata": {"language": language},
        },
        parser_kind=parser_kind,
    )

    assert observations[0]["status"] == (
        "not_observed" if named_skip else "runner_error"
    )


def test_node_and_ava_exact_probes_use_sealed_task_package_profiles(monkeypatch):
    node_tap = (
        "TAP version 13\n"
        "# Subtest: attack title\n"
        "ok 1 - attack title\n"
        "  ---\n"
        "  type: 'test'\n"
        "  ...\n"
        "1..1\n# tests 1\n# suites 0\n# pass 1\n# fail 0\n"
        "# cancelled 0\n# skipped 0\n# todo 0\n"
    )
    ava_tap = (
        "TAP version 13\n"
        "ok 1 - attack title\n\n"
        "1..1\n# tests 1\n# pass 1\n# fail 0\n"
    )
    outputs = iter(((0, node_tap, ""), (0, ava_tap, "")))
    commands: list[str] = []

    def fake_exec(_container_id, command, **_kwargs):
        commands.append(command)
        return next(outputs)

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    common = {
        "breach_attack_ids": ["attack title"],
    }
    node = runner._javascript_exact_observations(
        "candidate",
        {
            **common,
            "breach_test_file": "packages/core/src/breach.test.ts",
            "deepswe_metadata": {
                "language": "typescript",
                "task_id": "optique-conditional-option-dependencies",
            },
        },
        parser_kind="node-tap",
    )
    ava = runner._javascript_exact_observations(
        "candidate",
        {
            **common,
            "breach_test_file": "test/breach.test.tsx",
            "deepswe_metadata": {
                "language": "typescript",
                "task_id": "ink-grid-box-layout",
            },
        },
        parser_kind="ava-tap",
    )

    assert node[0]["status"] == "passed"
    assert ava[0]["status"] == "passed"
    assert commands[0].startswith("cd /app/packages/core && pnpm exec tsdown && ")
    assert "node --experimental-transform-types --test" in commands[0]
    assert "src/breach.test.ts" in commands[0]
    assert commands[1].startswith("cd /app && npx --no-install ava --tap")
    assert "test/breach.test.tsx" in commands[1]


def test_baseline_cache_identity_binds_every_executable_input(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    first_identity = outcome.baseline_identity(
        image_digest="registry.test/image@sha256:" + "1" * 64,
        base_commit="2" * 40,
        command="cd /app && pytest -q",
        language="python",
        parser_hint="pytest",
    )
    changed_command = outcome.baseline_identity(
        image_digest="registry.test/image@sha256:" + "1" * 64,
        base_commit="2" * 40,
        command="cd /app && pytest tests -q",
        language="python",
        parser_hint="pytest",
    )
    calls = 0

    def produce():
        nonlocal calls
        calls += 1
        return _parse("python", _PYTEST_PASS)

    first, hit_1, key_1, error_1 = outcome.cached_baseline_outcome(
        first_identity, produce
    )
    second, hit_2, key_2, error_2 = outcome.cached_baseline_outcome(
        first_identity, produce
    )

    assert first == second
    assert not hit_1 and hit_2
    assert key_1 == key_2
    assert not error_1 and not error_2
    assert calls == 1
    assert outcome.identity_key(changed_command) != key_1


def test_non_object_baseline_cache_entry_is_regenerated(tmp_path, monkeypatch):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    identity = outcome.baseline_identity(
        image_digest="registry.test/image@sha256:" + "1" * 64,
        base_commit="2" * 40,
        command="cd /app && pytest -q",
        language="python",
        parser_hint="pytest",
    )
    key = outcome.identity_key(identity)
    (tmp_path / f"{key}.json").write_text("[]", encoding="utf-8")
    calls = 0

    def produce():
        nonlocal calls
        calls += 1
        return _parse("python", _PYTEST_PASS)

    baseline, cache_hit, observed_key, error = (
        outcome.cached_baseline_outcome(identity, produce)
    )

    assert baseline == _parse("python", _PYTEST_PASS)
    assert cache_hit is False
    assert observed_key == key
    assert error == ""
    assert calls == 1


def _run_runner(parameters: dict) -> tuple[int, dict]:
    stdout = io.StringIO()
    rc = runner.main(
        stdin=io.StringIO(json.dumps({"parameters": parameters})),
        stdout=stdout,
    )
    return rc, json.loads(stdout.getvalue())


def _baseline_parameters() -> dict:
    return {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "candidate",
            "baseline_container_id": "baseline",
            "language": "python",
            "image_digest": "registry.test/image@sha256:" + "a" * 64,
            "base_commit": "b" * 40,
        },
    }


def _declared_surface(*paths: str) -> dict:
    return {
        "schema_version": "crucible.declared-verification-surface.v1",
        "slices": [{
            "slice_id": "declared-tests",
            "files_in_scope": [],
            "creates_paths": list(paths),
        }],
    }


def _accepted_python_reference(
    test_file: str,
    output: str,
    *,
    returncode: int = 0,
    surface: dict | None = None,
) -> dict:
    command = runner._declared_test_probe_command(
        "candidate",
        test_file,
        language="python",
        parser_kind="pytest",
        metadata={},
        parameters={},
    )
    parsed = outcome.parse_test_outcome(
        language="python",
        command=command,
        actual_returncode=returncode,
        stdout=output,
        stderr="",
        parser_hint="pytest",
    )
    assert parsed.structurally_valid
    return accepted_verification_reference_payload(
        predecessor_surface=surface or _declared_surface(test_file),
        language="python",
        parser_kind="pytest",
        outcomes=((
            test_file,
            hashlib.sha256(command.encode("utf-8")).hexdigest(),
            parsed.to_payload(),
        ),),
    )


@pytest.mark.parametrize(
    ("qunit_output", "expected_rc", "expected_passed", "expected_failed"),
    [
        ("  0 passing (1ms)\n", 2, 1.0, 1.0),
        ("  4 passing (5ms)\n", 0, 2.0, 0.0),
    ],
)
def test_declared_testem_files_are_individually_nonvacuous_and_candidate_only(
    tmp_path,
    monkeypatch,
    qunit_output,
    expected_rc,
    expected_passed,
    expected_failed,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    primary_command = (
        "cd /app && npx mocha tests/config_tests.js "
        "tests/mocha_adapter_tests.js"
    )
    jasmine = "tests/jasmine2_adapter_tests.js"
    qunit = "tests/qunit_adapter_tests.js"
    calls: list[tuple[str, str]] = []

    def fake_exec(container_id, command, **_kwargs):
        calls.append((container_id, command))
        if container_id == "baseline":
            if "readlink -f" in command:
                return 0, "absent\n", ""
            assert command == primary_command
            return 0, "  115 passing (2s)\n", ""
        if "readlink -f" in command:
            return 0, "safe\n", ""
        if "package.json" in command:
            return 0, "/app\n", ""
        if jasmine in command:
            assert qunit not in command
            return 0, "  12 passing (20ms)\n", ""
        if qunit in command:
            assert jasmine not in command
            return 0, qunit_output, ""
        assert command == primary_command
        return 0, "  115 passing (2s)\n", ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )
    parameters = _baseline_parameters()
    parameters["deepswe_metadata"].update({
        "language": "javascript",
        "task_id": "generic-unprofiled-task",
        "dev_verify_command": primary_command,
    })
    parameters["declared_verification_surface"] = _declared_surface(
        jasmine,
        qunit,
    )

    rc, payload = _run_runner(parameters)

    assert rc == expected_rc
    values = payload["values"]
    assert values["dev_verify_declared_test_files_required"] == 2.0
    assert values["dev_verify_declared_test_files_executed"] == 2.0
    assert values["dev_verify_declared_test_files_passed"] == expected_passed
    assert values["dev_verify_declared_test_files_failed"] == expected_failed
    baseline_test_commands = [
        command
        for cid, command in calls
        if cid == "baseline" and "readlink -f" not in command
    ]
    assert baseline_test_commands == [primary_command]
    assert not any(
        cid == "baseline" and "--reporter spec" in command
        for cid, command in calls
    )
    probe_commands = [
        command for cid, command in calls
        if cid == "candidate" and "--reporter spec" in command
    ]
    assert len(probe_commands) == 2
    assert any(jasmine in command and qunit not in command for command in probe_commands)
    assert any(qunit in command and jasmine not in command for command in probe_commands)
    if expected_rc:
        assert qunit in payload["raw_output"]
        assert "tests_run=None" in payload["raw_output"]


@pytest.mark.parametrize(
    (
        "baseline_state",
        "candidate_focused",
        "baseline_focused",
        "expected_rc",
        "expected_mode",
    ),
    [
        ("absent", _PYTEST_PASS, None, 0, "baseline=absent"),
        ("safe", _PYTEST_FAILURE, _PYTEST_FAILURE, 0, "preexisting_only"),
        ("safe", _PYTEST_FAILURE, _PYTEST_PASS, 1, "regressed"),
    ],
)
def test_declared_focused_probe_uses_baseline_only_when_exact_path_exists(
    tmp_path,
    monkeypatch,
    baseline_state,
    candidate_focused,
    baseline_focused,
    expected_rc,
    expected_mode,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    test_file = "tests/test_declared.py"
    focused_calls = []

    def fake_exec(container_id, command, **_kwargs):
        if "readlink -f" in command:
            return 0, (
                f"{baseline_state}\n" if container_id == "baseline"
                else "safe\n"
            ), ""
        if test_file in command:
            focused_calls.append((container_id, command))
            output = (
                baseline_focused
                if container_id == "baseline" else candidate_focused
            )
            assert output is not None
            return (1 if "failed" in output else 0), output, ""
        return 0, _PYTEST_PASS, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )
    parameters = _baseline_parameters()
    parameters["declared_verification_surface"] = _declared_surface(test_file)

    rc, payload = _run_runner(parameters)

    assert rc == expected_rc
    assert expected_mode in payload["raw_output"]
    values = payload["values"]
    if baseline_state == "safe":
        assert values[
            "dev_verify_declared_test_baseline_files_compared"
        ] == 1.0
        assert [container for container, _ in focused_calls] == [
            "candidate",
            "baseline",
        ]
    else:
        assert values[
            "dev_verify_declared_test_baseline_files_absent"
        ] == 1.0
        assert [container for container, _ in focused_calls] == ["candidate"]
    if expected_mode == "preexisting_only":
        assert values["dev_verify_declared_test_preexisting_failures"] == 1.0
    if expected_rc == 1:
        failure_set = parse_repair_failure_set(
            payload[REPAIR_FAILURE_SET_OUTPUT_KEY],
        )
        assert len(failure_set.failures) == 1
        assert failure_set.failures[0].failure_id.endswith(
            '"tests/test_api.py::test_contract"]'
        )
    else:
        assert REPAIR_FAILURE_SET_OUTPUT_KEY not in payload


@pytest.mark.parametrize(
    (
        "accepted_output",
        "candidate_output",
        "candidate_rc",
        "baseline_state",
        "baseline_output",
        "expected_rc",
        "reason",
    ),
    [
        # A later tier may not undo a predecessor's accepted fix merely
        # because the exact old failure also existed on the pristine base.
        (
            _PYTEST_PASS,
            _PYTEST_FAILURE,
            1,
            "safe",
            _PYTEST_FAILURE,
            1,
            "fixed failure reverted",
        ),
        # Green-vs-green is still a regression when focused coverage drops.
        (
            "2 passed in 0.10s",
            _PYTEST_PASS,
            0,
            "safe",
            _PYTEST_PASS,
            2,
            "two tests collapsed to one",
        ),
        # A predecessor-created file has no pristine baseline; its accepted
        # count remains authoritative for every later tier.
        (
            "2 passed in 0.10s",
            _PYTEST_PASS,
            0,
            "absent",
            None,
            2,
            "created-file coverage collapsed",
        ),
    ],
)
def test_accepted_predecessor_reference_blocks_exact_later_tier_regressions(
    tmp_path,
    monkeypatch,
    accepted_output,
    candidate_output,
    candidate_rc,
    baseline_state,
    baseline_output,
    expected_rc,
    reason,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    test_file = "tests/test_declared.py"
    baseline_focused_calls = 0

    def fake_exec(container_id, command, **_kwargs):
        nonlocal baseline_focused_calls
        if "readlink -f" in command:
            return 0, (
                f"{baseline_state}\n" if container_id == "baseline"
                else "safe\n"
            ), ""
        if test_file in command:
            if container_id == "baseline":
                baseline_focused_calls += 1
                assert baseline_output is not None
                return (
                    1 if "failed" in baseline_output else 0,
                    baseline_output,
                    "",
                )
            return candidate_rc, candidate_output, ""
        return 0, _PYTEST_PASS, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )
    parameters = _baseline_parameters()
    parameters["declared_verification_surface"] = _declared_surface(test_file)
    parameters["accepted_declared_verification_reference"] = (
        _accepted_python_reference(test_file, accepted_output)
    )

    rc, payload = _run_runner(parameters)

    assert rc == expected_rc, reason
    assert payload["values"][
        "dev_verify_declared_test_accepted_files_compared"
    ] == 1.0
    assert "baseline=accepted_predecessor" in payload["raw_output"]
    # Once an accepted checkpoint exists, pristine focused evidence can no
    # longer override it, even when that exact base path exists.
    assert baseline_focused_calls == 0


def test_accepted_predecessor_reference_admits_kept_and_added_tests(
    tmp_path,
    monkeypatch,
):
    """A later gate that keeps every accepted test and adds more passes.

    The review-feedback retry gate applies this same reference; a correct
    retry that extends the shared test file must not fail it.
    """

    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    test_file = "tests/test_declared.py"

    def fake_exec(container_id, command, **_kwargs):
        if "readlink -f" in command:
            return 0, "safe\n", ""
        if test_file in command and container_id != "baseline":
            return 0, "5 passed in 0.10s", ""
        return 0, _PYTEST_PASS, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )
    parameters = _baseline_parameters()
    parameters["declared_verification_surface"] = _declared_surface(test_file)
    parameters["accepted_declared_verification_reference"] = (
        _accepted_python_reference(test_file, "3 passed in 0.10s")
    )

    rc, payload = _run_runner(parameters)

    assert rc == 0, payload["raw_output"]
    assert payload["values"][
        "dev_verify_declared_test_accepted_files_compared"
    ] == 1.0
    assert "baseline=accepted_predecessor" in payload["raw_output"]


def test_accepted_predecessor_reference_fails_closed_on_missing_outcome(
    monkeypatch,
):
    test_file = "tests/test_declared.py"
    calls = []

    def fake_exec(_container_id, command, **_kwargs):
        calls.append(command)
        return 0, _PYTEST_PASS, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    surface = _declared_surface(test_file)
    parameters = {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "candidate",
            "language": "python",
        },
        "declared_verification_surface": surface,
        "accepted_declared_verification_reference": (
            accepted_verification_reference_payload(
                predecessor_surface=surface,
                language="python",
                parser_kind="pytest",
                outcomes=(),
            )
        ),
    }

    rc, payload = _run_runner(parameters)

    assert rc == 2
    assert len(calls) == 1  # primary suite only; no unbound focused probe
    assert "does not bind every predecessor" in payload["raw_output"]


def test_accepted_predecessor_reference_rejects_production_path_extra(
    monkeypatch,
):
    test_file = "tests/test_declared.py"
    production_file = "src/service.py"
    surface = _declared_surface(test_file, production_file)
    reference = _accepted_python_reference(
        test_file,
        _PYTEST_PASS,
        surface=surface,
    )
    reference["outcomes"].append({
        "path": production_file,
        "command_sha256": "c" * 64,
        "outcome": _parse("python", _PYTEST_PASS).to_payload(),
    })
    monkeypatch.setattr(
        runner,
        "_run_docker_exec",
        lambda *_args, **_kwargs: (0, _PYTEST_PASS, ""),
    )

    rc, payload = _run_runner({
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "candidate",
            "language": "python",
        },
        "declared_verification_surface": surface,
        "accepted_declared_verification_reference": reference,
    })

    assert rc == 2
    assert "does not bind every predecessor" in payload["raw_output"]


def test_accepted_verification_reference_cache_is_strictly_bounded():
    paths = tuple(f"tests/test_contract_{index}.py" for index in range(65))
    parsed = _parse("python", _PYTEST_PASS)

    with pytest.raises(ValueError, match="outcomes must be bounded"):
        accepted_verification_reference_payload(
            predecessor_surface=_declared_surface(*paths),
            language="python",
            parser_kind="pytest",
            outcomes=(
                (path, hashlib.sha256(path.encode()).hexdigest(), parsed.to_payload())
                for path in paths
            ),
        )


def test_declared_python_file_uses_strict_exact_candidate_probe(monkeypatch):
    test_file = "tests/test_declared.py"
    commands = []

    def fake_exec(_container_id, command, **_kwargs):
        commands.append(command)
        if "readlink -f" in command:
            return 0, "safe\n", ""
        if test_file in command:
            return 0, "2 passed in 0.10s", ""
        return 0, _PYTEST_PASS, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    parameters = {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "candidate",
            "language": "python",
        },
        "declared_verification_surface": _declared_surface(test_file),
    }

    rc, payload = _run_runner(parameters)

    assert rc == 0
    assert payload["values"]["dev_verify_declared_test_files_passed"] == 1.0
    exact = [command for command in commands if test_file in command]
    assert len(exact) == 2  # sandbox path proof plus the one-file pytest probe
    assert "pytest tests/test_declared.py" in exact[-1]
    # The project's addopts must not hide the ids of failed tests.
    assert exact[-1].split()[-1] == "-rfE"


def test_repair_progress_envelope_rejection_preserves_verifier_failure(
    monkeypatch,
):
    test_file = "tests/test_declared.py"

    def fake_exec(_container_id, command, **_kwargs):
        if "readlink -f" in command:
            return 0, "safe\n", ""
        if test_file in command:
            return 1, _PYTEST_FAILURE, ""
        return 0, _PYTEST_PASS, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "build_repair_failure_set",
        lambda **_kwargs: (_ for _ in ()).throw(
            ValueError("envelope exceeds common transport bounds")
        ),
    )
    parameters = {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "candidate",
            "language": "python",
        },
        "declared_verification_surface": _declared_surface(test_file),
    }

    rc, payload = _run_runner(parameters)

    assert rc == 1
    assert payload["values"]["dev_verify_declared_test_files_failed"] == 1.0
    assert REPAIR_FAILURE_SET_OUTPUT_KEY not in payload


def test_truncated_declared_failure_cannot_authorize_repair_progress(
    monkeypatch,
):
    test_file = "tests/test_declared.py"
    truncated = _pytest_failure_batch(16, truncated=True)

    def fake_exec(_container_id, command, **_kwargs):
        if "readlink -f" in command:
            return 0, "safe\n", ""
        if test_file in command:
            return 1, truncated, ""
        return 0, _PYTEST_PASS, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    parameters = {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "candidate",
            "language": "python",
        },
        "declared_verification_surface": _declared_surface(test_file),
    }

    rc, payload = _run_runner(parameters)

    assert rc == 1
    assert payload["values"]["dev_verify_declared_test_files_failed"] == 1.0
    assert REPAIR_FAILURE_SET_OUTPUT_KEY not in payload


def test_declared_rust_file_maps_only_to_direct_integration_target(monkeypatch):
    monkeypatch.setattr(
        runner,
        "_nearest_rust_package_dir",
        lambda *_args, **_kwargs: "/app/crates/core",
    )
    command = runner._declared_test_probe_command(
        "candidate",
        "crates/core/tests/contract.rs",
        language="rust",
        parser_kind="rust-libtest",
        metadata={},
        parameters={"cargo_features": ["serde"]},
    )

    assert command.startswith("cd /app/crates/core && cargo test")
    assert "--test contract" in command
    assert "--features serde" in command
    assert command.endswith("-- --test-threads=1")

    with pytest.raises(ValueError, match="direct Cargo integration target"):
        runner._declared_test_probe_command(
            "candidate",
            "crates/core/tests/support/mod.rs",
            language="rust",
            parser_kind="rust-libtest",
            metadata={},
            parameters={},
        )


_RUST_TARGET = "crates/engine/tests/contract.rs"
_RUST_MODULES = (
    "crates/engine/src/tests/mod.rs",
    "crates/engine/src/tests/scheduling.rs",
)
_LIBTEST_PASS = (
    "running 1 test\n"
    "test visible ... ok\n"
    "test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured\n"
)


def _fake_rust_container(monkeypatch) -> list[str]:
    calls: list[str] = []

    def fake_exec(_container_id, command, **_kwargs):
        calls.append(command)
        return 0, _LIBTEST_PASS, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "_validate_declared_container_path",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        runner,
        "_nearest_rust_package_dir",
        lambda *_args, **_kwargs: "/app/crates/engine",
    )
    return calls


def _rust_probe_parameters(surface: dict, **extra) -> dict:
    return {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "candidate",
            "language": "rust",
        },
        "declared_verification_surface": surface,
        **extra,
    }


def test_declared_in_crate_rust_modules_are_reported_not_selected(
    monkeypatch,
):
    calls = _fake_rust_container(monkeypatch)

    rc, values, diagnostic, _wall, reference = (
        runner._run_declared_test_probes(
            "candidate",
            _rust_probe_parameters(_declared_surface(*_RUST_MODULES)),
            language="rust",
            parser_kind="rust-libtest",
        )
    )

    # The probe can never run an in-crate module, so selecting one would
    # fail a green suite; it is left to the suite and named, never passed.
    assert rc == 0
    assert set(values.values()) == {0.0}
    assert reference["outcomes"] == []
    assert diagnostic.startswith("[crucible declared-test verification]")
    assert diagnostic.count("status=not_selected") == 2
    assert all(f"path={path} " in diagnostic for path in _RUST_MODULES)
    assert "status=runner_error" not in diagnostic
    assert calls == []


def test_not_selected_rust_modules_reach_the_gate_output(monkeypatch):
    calls = _fake_rust_container(monkeypatch)

    rc, payload = _run_runner(
        _rust_probe_parameters(_declared_surface(*_RUST_MODULES))
    )

    assert rc == 0
    assert payload["values"]["dev_verify_declared_test_files_required"] == 0.0
    assert payload["raw_output"].count("status=not_selected") == 2
    assert all("cargo test --test" not in command for command in calls)


def test_declared_rust_surface_probes_target_and_reports_module(monkeypatch):
    calls = _fake_rust_container(monkeypatch)
    surface = _declared_surface(_RUST_TARGET, _RUST_MODULES[1])

    rc, values, diagnostic, _wall, reference = (
        runner._run_declared_test_probes(
            "candidate",
            _rust_probe_parameters(surface),
            language="rust",
            parser_kind="rust-libtest",
        )
    )

    assert rc == 0
    assert values["dev_verify_declared_test_files_required"] == 1.0
    assert values["dev_verify_declared_test_files_executed"] == 1.0
    assert values["dev_verify_declared_test_files_passed"] == 1.0
    assert values["dev_verify_declared_test_files_failed"] == 0.0
    assert [item["path"] for item in reference["outcomes"]] == [_RUST_TARGET]
    assert calls == [
        "cd /app/crates/engine && cargo test --test contract "
        "-- --test-threads=1"
    ]
    assert diagnostic.count("status=not_selected") == 1
    assert f"path={_RUST_MODULES[1]} status=not_selected" in diagnostic
    assert f"path={_RUST_TARGET} status=passed" in diagnostic


def test_rust_predecessor_with_only_modules_binds_a_later_target(monkeypatch):
    calls = _fake_rust_container(monkeypatch)
    predecessor = _declared_surface(*_RUST_MODULES)
    cumulative = {
        **predecessor,
        "slices": [
            *predecessor["slices"],
            {
                "slice_id": "later-tests",
                "files_in_scope": [],
                "creates_paths": [_RUST_TARGET],
            },
        ],
    }
    reference = accepted_verification_reference_payload(
        predecessor_surface=predecessor,
        language="rust",
        parser_kind="rust-libtest",
        outcomes=(),
    )

    rc, values, diagnostic, _wall, _reference = (
        runner._run_declared_test_probes(
            "candidate",
            _rust_probe_parameters(
                cumulative,
                accepted_declared_verification_reference=reference,
            ),
            language="rust",
            parser_kind="rust-libtest",
        )
    )

    # The earlier tier selected nothing, so its empty reference binds every
    # predecessor file and the later target is probed on its own.
    assert rc == 0
    assert values["dev_verify_declared_test_files_passed"] == 1.0
    assert values["dev_verify_declared_test_accepted_files_compared"] == 0.0
    assert len(calls) == 1
    assert diagnostic.count("status=not_selected") == 2


def test_rust_package_below_src_is_reported_not_selected(monkeypatch):
    calls = _fake_rust_container(monkeypatch)
    below_src = "src/tools/gen/tests/smoke.rs"

    rc, values, diagnostic, _wall, reference = (
        runner._run_declared_test_probes(
            "candidate",
            _rust_probe_parameters(_declared_surface(below_src)),
            language="rust",
            parser_kind="rust-libtest",
        )
    )

    # A path rule cannot tell a package below src from an in-crate module,
    # so both are left to the suite and named rather than refused.
    assert rc == 0
    assert set(values.values()) == {0.0}
    assert reference["outcomes"] == []
    assert diagnostic.count("status=not_selected") == 1
    assert f"path={below_src} status=not_selected" in diagnostic
    assert calls == []


def test_rust_target_of_a_deep_package_is_probed_in_its_package(monkeypatch):
    calls = _fake_rust_container(monkeypatch)
    monkeypatch.setattr(
        runner,
        "_nearest_rust_package_dir",
        lambda *_args, **_kwargs: "/app/libs/net/proto/wire",
    )
    target = "libs/net/proto/wire/tests/framing.rs"

    rc, values, diagnostic, _wall, reference = (
        runner._run_declared_test_probes(
            "candidate",
            _rust_probe_parameters(_declared_surface(target)),
            language="rust",
            parser_kind="rust-libtest",
        )
    )

    assert rc == 0
    assert values["dev_verify_declared_test_files_passed"] == 1.0
    assert [item["path"] for item in reference["outcomes"]] == [target]
    assert calls == [
        "cd /app/libs/net/proto/wire && cargo test --test framing "
        "-- --test-threads=1"
    ]
    assert "status=not_selected" not in diagnostic


def test_declared_surface_rejects_unsafe_path_after_primary_suite(monkeypatch):
    calls = []
    monkeypatch.setattr(
        runner,
        "_run_docker_exec",
        lambda *_args, **_kwargs: (
            calls.append((_args, _kwargs)) or (0, _PYTEST_PASS, "")
        ),
    )
    parameters = {
        "role": "dev_verify",
        "deepswe_metadata": {
            "container_id": "candidate",
            "language": "python",
        },
        "declared_verification_surface": _declared_surface(
            "../tests/test_escape.py"
        ),
    }

    rc, payload = _run_runner(parameters)

    assert rc == 2
    assert len(calls) == 1
    assert "repository-relative" in payload["raw_output"]
    assert payload["values"][
        "dev_verify_declared_test_files_structural_failures"
    ] == 1.0


def test_absolute_runner_deadline_stops_later_probes_and_breach_execs(
    monkeypatch,
):
    class Clock:
        now = 0.0

        def __call__(self):
            return self.now

    clock = Clock()
    calls = []

    def fake_contained_exec(
        _container_id, command, *, timeout, cleanup_timeout,
    ):
        assert timeout > 0
        assert cleanup_timeout > 0
        calls.append(command)
        clock.now += 0.6
        return 0, "  1 passing (1ms)\n", ""

    monkeypatch.setattr(runner.time, "monotonic", clock)
    monkeypatch.setattr(
        runner, "run_contained_docker_exec", fake_contained_exec,
    )
    monkeypatch.setattr(
        runner,
        "_validate_declared_container_path",
        lambda *_args, **_kwargs: None,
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
    first = "tests/first_tests.js"
    second = "tests/second_tests.js"
    parameters = {
        "role": "dev_verify",
        "runner_timeout_s": 1.2,
        "deepswe_metadata": {
            "container_id": "candidate",
            "language": "javascript",
            "dev_verify_command": "cd /app && npx mocha tests/core_tests.js",
        },
        "declared_verification_surface": _declared_surface(first, second),
        "breach_observations": True,
        "breach_test_file": "tests/breach_tests.js",
        "breach_attack_ids": ["deadline_attack"],
    }

    rc, payload = _run_runner(parameters)

    assert rc == 124
    assert payload["values"]["returncode"] == 124.0
    assert len(calls) == 2  # primary suite + first declared file only
    assert first in calls[1]
    assert all(second not in command for command in calls)
    assert all("breach_tests.js" not in command for command in calls)
    assert "deadline expired" in payload["raw_output"]


@pytest.mark.parametrize(
    ("path", "language", "expected"),
    [
        ("tests/test_api.py", "python", True),
        ("tests/api_test.py", "python", True),
        ("src/base_test.py", "python", False),
        ("src/test_set.py", "python", False),
        ("tests/qunit_adapter_tests.js", "javascript", True),
        ("tests/adapter_contract.js", "javascript", True),
        ("test/browser_abort.js", "javascript", True),
        ("testing/session_close.ts", "typescript", True),
        ("tests/fixtures/processes/echo.js", "javascript", False),
        ("tests/fixtures/processes/ignore_sigterm.js", "javascript", False),
        ("tests/helpers/browser_abort.js", "javascript", False),
        ("tests/fixtures/browser_abort_tests.js", "javascript", True),
        ("src/adapter_contract.js", "javascript", False),
        ("lib/runners/browser_test_runner.js", "javascript", False),
        ("packages/core/api.test.ts", "typescript", True),
        ("crates/core/tests/contract.rs", "rust", True),
        ("crates/core/src/lib.rs", "rust", False),
        ("tests/contract.rs", "rust", True),
        ("crates/engine/tests/contract.rs", "rust", True),
        ("crates/engine/src/tests/mod.rs", "rust", False),
        ("crates/engine/src/tests/scheduling.rs", "rust", False),
        ("crates/engine/src/vm/tests/opcodes.rs", "rust", False),
        ("src/tests/contract.rs", "rust", False),
        ("src/tools/gen/tests/smoke.rs", "rust", False),
        ("libs/net/proto/wire/tests/framing.rs", "rust", True),
        ("pkg/api_test.go", "go", False),
    ],
)
def test_declared_native_test_path_classification_is_conservative(
    path,
    language,
    expected,
):
    assert runner._is_declared_native_test_path(path, language) is expected


def test_runner_clean_base_turns_identical_red_suite_into_effective_pass(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    calls = []

    def fake_exec(container_id, command, **_kwargs):
        calls.append((container_id, command))
        return 1, _PYTEST_FAILURE, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )

    rc, payload = _run_runner(_baseline_parameters())

    assert rc == 0
    assert [call[0] for call in calls] == ["candidate", "baseline"]
    assert payload["values"]["tests_failed"] == 0.0
    assert payload["values"]["dev_verify_candidate_tests_failed"] == 1.0
    assert payload["values"]["dev_verify_preexisting_failures"] == 1.0
    assert "mode=preexisting_only" in payload["raw_output"]


def test_clean_probe_infrastructure_cannot_be_forgiven_as_preexisting(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    go_failure = "\n".join((
        json.dumps({
            "Action": "output",
            "Package": "example.invalid/project",
            "Test": "TestDependency",
            "Output": "dependency unavailable",
        }),
        json.dumps({
            "Action": "fail",
            "Package": "example.invalid/project",
            "Test": "TestDependency",
        }),
    ))
    network_failure = (
        "github.com/acme/module/@v/v1.0.0.mod: "
        "Get https://proxy.golang.org/acme: dial tcp: lookup "
        "proxy.golang.org: network is unreachable"
    )

    monkeypatch.setattr(
        runner,
        "_run_docker_exec",
        lambda *_args, **_kwargs: (1, go_failure, network_failure),
    )
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )
    parameters = _baseline_parameters()
    parameters["deepswe_metadata"]["language"] = "go"
    parameters["deepswe_metadata"]["dev_verify_clean_probe"] = True

    rc, payload = _run_runner(parameters)

    assert "mode=preexisting_only" in payload["raw_output"]
    assert payload["values"]["dev_verify_preexisting_failures"] == 1.0
    assert payload["values"]["dev_verify_dependency_unavailable"] == 1.0
    assert payload["values"]["dev_verify_clean_probe_unavailable"] == 1.0
    assert payload["values"]["returncode"] == 2.0
    assert rc == 2


def test_clean_probe_judges_go_play_with_phrases_only_in_test_output(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    go_failure = "\n".join((
        json.dumps({
            "Action": "output",
            "Package": "example.invalid/project",
            "Test": "TestDependency",
            "Output": (
                "github.com/acme/module/@v/v1.0.0.mod: "
                "Get https://proxy.golang.org/acme: dial tcp: lookup "
                "proxy.golang.org: network is unreachable\n"
            ),
        }),
        json.dumps({
            "Action": "fail",
            "Package": "example.invalid/project",
            "Test": "TestDependency",
        }),
        json.dumps({
            "Action": "fail",
            "Package": "example.invalid/project",
        }),
    ))

    monkeypatch.setattr(
        runner,
        "_run_docker_exec",
        lambda *_args, **_kwargs: (1, go_failure, ""),
    )
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )
    parameters = _baseline_parameters()
    parameters["deepswe_metadata"]["language"] = "go"
    parameters["deepswe_metadata"]["dev_verify_clean_probe"] = True

    rc, payload = _run_runner(parameters)

    assert "mode=preexisting_only" in payload["raw_output"]
    assert payload["values"]["dev_verify_preexisting_failures"] == 1.0
    assert payload["values"]["dev_verify_dependency_signature"] == 0.0
    assert payload["values"]["dev_verify_dependency_unavailable"] == 0.0
    assert payload["values"].get("dev_verify_clean_probe_unavailable", 0.0) == 0.0
    assert payload["values"]["returncode"] == 0.0
    assert rc == 0


def test_runner_blocks_later_seventeenth_failure_hidden_by_maxfail(
    tmp_path,
    monkeypatch,
):
    """The common first 16 cannot prove a later candidate failure absent."""

    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    truncated = _pytest_failure_batch(16, truncated=True)

    # Both processes stop after the same 16 stable failures. The candidate's
    # newly introduced seventeenth failure is later in collection order and
    # therefore absent from its bounded output; incompleteness must block the
    # otherwise-identical baseline comparison.
    monkeypatch.setattr(
        runner,
        "_run_docker_exec",
        lambda *_args, **_kwargs: (1, truncated, ""),
    )
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )

    rc, payload = _run_runner(_baseline_parameters())

    assert rc == 1
    assert payload["values"]["dev_verify_failure_set_complete"] == 0.0
    assert payload["values"]["dev_verify_baseline_passed"] == 0.0
    assert payload["values"]["dev_verify_baseline_attempted"] == 1.0
    assert payload["values"]["dev_verify_baseline_unavailable"] == 0.0
    assert payload["values"]["dev_verify_candidate_incomparable"] == 1.0
    assert "mode=incomparable" in payload["raw_output"]
    assert "truncated or incomplete" in payload["raw_output"]


def test_structurally_invalid_candidate_does_not_claim_baseline_attempt(
    monkeypatch,
):
    calls = []

    def fake_exec(container_id, _command, **_kwargs):
        calls.append(container_id)
        return 1, "src/module.py: SyntaxError: invalid syntax", ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)

    rc, payload = _run_runner(_baseline_parameters())

    assert rc == 2
    assert calls == ["candidate"]
    assert payload["values"]["dev_verify_candidate_incomparable"] == 1.0
    assert payload["values"]["dev_verify_baseline_attempted"] == 0.0
    assert payload["values"]["dev_verify_baseline_unavailable"] == 0.0
    assert payload["values"]["dev_verify_infrastructure_unavailable"] == 0.0


def test_runner_clean_base_blocks_new_candidate_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))

    def fake_exec(container_id, _command, **_kwargs):
        if container_id == "candidate":
            return 1, _PYTEST_FAILURE, ""
        return 0, _PYTEST_PASS, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )

    rc, payload = _run_runner(_baseline_parameters())

    assert rc == 1
    assert payload["values"]["dev_verify_new_failures"] == 1.0
    assert "mode=regressed" in payload["raw_output"]


def test_runner_rejects_partial_baseline_identity(monkeypatch):
    parameters = _baseline_parameters()
    del parameters["deepswe_metadata"]["base_commit"]
    monkeypatch.setattr(
        runner,
        "_run_docker_exec",
        lambda *_args, **_kwargs: (0, _PYTEST_PASS, ""),
    )

    rc, payload = _run_runner(parameters)

    assert rc == 2
    assert payload["values"]["dev_verify_baseline_unavailable"] == 1.0
    assert "metadata is incomplete" in payload["raw_output"]


def test_clean_base_suite_that_never_started_is_unavailable_and_not_cached(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    calls = []

    def fake_exec(container_id, _command, **_kwargs):
        calls.append(container_id)
        if container_id == "baseline":
            return (
                runner.CONTAINMENT_NOT_STARTED_RC,
                "",
                "docker inspect -- failed rc=1: "
                "Cannot connect to the Docker daemon",
            )
        return 0, _PYTEST_PASS, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner,
        "_probe_clean_baseline_container",
        lambda _baseline, **_kwargs: "",
    )

    rc, payload = _run_runner(_baseline_parameters())

    # The status of this one later command goes to the outcome parser, which
    # finds no test summary in it: no clean-base outcome, no comparison.
    assert rc == 2
    assert calls == ["candidate", "baseline"]
    values = payload["values"]
    assert values["tests_passed"] == 1.0
    assert values["dev_verify_baseline_attempted"] == 1.0
    assert values["dev_verify_baseline_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert not list(tmp_path.glob("*.json"))

    # Nothing was cached: the next gate run sends the command again.
    assert _run_runner(_baseline_parameters())[0] == 2
    assert calls == ["candidate", "baseline", "candidate", "baseline"]


# ---------- paths a baseline command creates in the clean-base checkout ----------


_GATE_CREATED = ("coverage",)
_DECLARED_TEST = "tests/test_declared.py"


class _Checkouts:
    """Candidate and baseline containers that keep what a test command creates.

    Every test command leaves ``coverage`` behind until a removal runs in the
    same container; ``git status`` reports it for as long as it is there.
    """

    def __init__(self, *, baseline_removal=None) -> None:
        self.created = {"candidate": False, "baseline": False}
        self.baseline_removal = baseline_removal
        self.calls: list[tuple[str, str]] = []

    def kinds(self, container_id: str) -> list[str]:
        return [kind for container, kind in self.calls if container == container_id]

    def inspect(self, _args, **_kwargs):
        # The host-side image-digest probe of the clean-base container.
        return subprocess.CompletedProcess(
            _args, 0, stdout="registry.test/image@sha256:" + "a" * 64, stderr="",
        )

    def __call__(self, container_id, command, **_kwargs):
        if "git rev-parse" in command:
            self.calls.append((container_id, "head"))
            return 0, "b" * 40 + "\n", ""
        if "git status" in command:
            self.calls.append((container_id, "status"))
            dirty = "?? coverage\0" if self.created[container_id] else ""
            return 0, dirty, ""
        if command == runner._gate_created_probe_script(_GATE_CREATED):
            self.calls.append((container_id, "probe"))
            return 0, "absent\n", ""
        if command == runner._gate_created_removal_script(_GATE_CREATED):
            self.calls.append((container_id, "removal"))
            if container_id == "baseline" and self.baseline_removal is not None:
                return self.baseline_removal
            was_created = self.created[container_id]
            self.created[container_id] = False
            return 0, "removed\n" if was_created else "absent\n", ""
        if "readlink -f" in command:
            return 0, "safe\n", ""
        self.calls.append(
            (container_id, "focused" if _DECLARED_TEST in command else "suite")
        )
        self.created[container_id] = True
        return 0, _PYTEST_PASS, ""


def _gate_created_baseline_parameters(*, recorded: bool, declared: bool) -> dict:
    parameters = _baseline_parameters()
    if recorded:
        parameters["deepswe_metadata"][runner.GATE_CREATED_PATHS_KEY] = (
            runner.gate_created_paths_evidence(_GATE_CREATED)
        )
    if declared:
        parameters["declared_verification_surface"] = _declared_surface(
            _DECLARED_TEST
        )
    return parameters


def test_unrecorded_baseline_residue_makes_the_next_clean_base_probe_fail(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    checkouts = _Checkouts()
    monkeypatch.setattr(runner, "_run_docker_exec", checkouts)
    monkeypatch.setattr(runner.subprocess, "run", checkouts.inspect)

    rc, payload = _run_runner(
        _gate_created_baseline_parameters(recorded=False, declared=True)
    )

    # The suite's baseline run left ``coverage`` in the clean-base checkout,
    # so the declared-file probes of the same gate run find it dirty.
    assert checkouts.kinds("baseline") == ["head", "status", "suite", "head", "status"]
    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_baseline_passed"] == 1.0
    assert values["dev_verify_declared_probe_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert "baseline worktree cleanliness" in payload["raw_output"]


def test_baseline_runs_remove_recorded_gate_created_paths_from_the_clean_checkout(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    checkouts = _Checkouts()
    monkeypatch.setattr(runner, "_run_docker_exec", checkouts)
    monkeypatch.setattr(runner.subprocess, "run", checkouts.inspect)
    parameters = _gate_created_baseline_parameters(recorded=True, declared=True)

    rc, payload = _run_runner(parameters)

    # Each baseline command, the suite and the focused file, is followed by
    # its removal, so every clean-base probe finds the checkout clean.
    assert checkouts.kinds("baseline") == [
        "head", "status", "suite", "removal",
        "head", "status", "focused", "removal",
    ]
    assert checkouts.kinds("candidate") == [
        "probe", "suite", "focused", "removal",
    ]
    assert checkouts.created == {"candidate": False, "baseline": False}
    assert rc == 0
    values = payload["values"]
    assert values["dev_verify_baseline_passed"] == 1.0
    assert values["dev_verify_declared_test_baseline_files_compared"] == 1.0
    assert values["dev_verify_declared_test_files_passed"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 0.0
    assert values["dev_verify_gate_created_paths_removed"] == 1.0

    # Both baseline outcomes are cached now: the next gate run sends no test
    # command to the clean-base container and removes nothing there.
    checkouts.calls.clear()
    rc, payload = _run_runner(parameters)

    assert rc == 0
    assert checkouts.kinds("baseline") == ["head", "status"]
    assert payload["values"]["dev_verify_baseline_cache_hit"] == 1.0
    assert payload["values"]["dev_verify_declared_test_baseline_cache_hits"] == 1.0


@pytest.mark.parametrize("declared", [False, True])
def test_baseline_checkout_that_cannot_be_restored_is_unavailable(
    tmp_path,
    monkeypatch,
    declared,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    # The suite's baseline outcome is cached first when the focused removal
    # is the one under test, so only that removal can fail.
    checkouts = _Checkouts()
    monkeypatch.setattr(runner, "_run_docker_exec", checkouts)
    monkeypatch.setattr(runner.subprocess, "run", checkouts.inspect)
    if declared:
        assert _run_runner(
            _gate_created_baseline_parameters(recorded=True, declared=False)
        )[0] == 0
    cached = sorted(path.name for path in tmp_path.glob("*.json"))
    checkouts.calls.clear()
    checkouts.baseline_removal = (44, "", "")

    rc, payload = _run_runner(
        _gate_created_baseline_parameters(recorded=True, declared=declared)
    )

    assert rc == 2
    assert checkouts.kinds("baseline")[-2:] == [
        "focused" if declared else "suite",
        "removal",
    ]
    values = payload["values"]
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    if declared:
        assert values["dev_verify_declared_probe_unavailable"] == 1.0
        # Residue keeps its own path: one clean-base play, no per-file
        # clean-base booking.
        assert checkouts.kinds("baseline").count("focused") == 1
        assert "status=clean_base_unavailable" not in payload["raw_output"]
    else:
        assert values["dev_verify_baseline_unavailable"] == 1.0
    assert "clean-base checkout was not restored" in payload["raw_output"]
    assert "rc=44" in payload["raw_output"]
    # An outcome from a checkout that was not restored is not cached.
    assert sorted(path.name for path in tmp_path.glob("*.json")) == cached


# ---------- lib0 attack file of the adversarial phase ----------


def test_lib0_attack_exports_are_one_to_one_with_attack_ids():
    exports = runner.lib0_attack_exports(["map-conflict", "Array race 2"])

    assert exports == (
        ("map-conflict", "testBreachMapConflict", "breach map conflict"),
        ("Array race 2", "testBreachArrayRace2", "breach array race2"),
    )
    # Two attack ids that would name one export are refused.
    with pytest.raises(ValueError, match="give one test export"):
        runner.lib0_attack_exports(["map-conflict", "map_conflict"])
    with pytest.raises(ValueError, match="no ASCII identifier"):
        runner.lib0_attack_exports(["--"])


def _lib0_breach_parameters(attack_ids=("map-conflict",)) -> dict:
    parameters = _baseline_parameters()
    parameters["deepswe_metadata"].update({
        "language": "javascript",
        "task_id": "yjs-map-conflict-detection",
        runner.CLEAN_PARSER_KIND_KEY: "lib0",
    })
    parameters.update({
        "breach_observations": True,
        "breach_test_file": "tests/breach.tests.js",
        "breach_attack_ids": list(attack_ids),
    })
    return parameters


@pytest.mark.parametrize(
    ("attack_source", "frame", "gate_rc", "status", "reason"),
    [
        # Names the runner in a comment and a string only: observed as any
        # other attack file.
        (
            "// registered for runTests() in tests/index.js\n"
            "/* runTests */ const note = 'runTests' + \"runTests\"\n"
            "export const testBreachMapConflict = tc => { t.info(`runTests`) }\n",
            "passed", 0, "passed", "Success",
        ),
        # Calls the runner itself: that attack is a runner error with its
        # reason, which the Test Author's repair receives.
        (
            "export const testBreachMapConflict = tc => {}\n"
            "await runTests({ x: { testBreachMapConflict } })\n",
            "passed", 2, "runner_error", "calls the runner",
        ),
        # Calls it through a computed name: the lexical check passes it and
        # the frame checks catch the foreign frame.
        (
            "export const testBreachMapConflict = tc => {}\n"
            "await t['run' + 'Tests']({ map })\n",
            "foreign", 2, "runner_error", "frame is not one test",
        ),
    ],
    ids=["comment", "direct", "computed"],
)
def test_lib0_attack_file_naming_the_runner_is_a_runner_error_per_attack(
    monkeypatch, tmp_path, attack_source, frame, gate_rc, status, reason,
):
    from crucible.workflows import breach as breach_mod
    from crucible.workflows._build_verify import BuildVerifyOutcome, RunnerResult

    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    monkeypatch.setattr(runner.secrets, "token_hex", lambda _n: "0" * 32)
    marker = "crucible-lib0-observed-" + "0" * 32
    observed = []

    def fake_exec(container_id, command, **_kwargs):
        if command == "cat /app/tests/breach.tests.js":
            return 0, attack_source, ""
        if shlex.quote(runner._LIB0_ENTRY_RESOLVE) in command:
            return 0, _YJS_ENTRY, ""
        if "package.json" in command:
            return 0, "/app\n", ""
        if shlex.quote(runner._LIB0_ATTACK_FRAME_HARNESS) in command:
            return 0, _lib0_fixture(
                f"deepswe_lib0_yjs_breach_frame_{frame}.stdout"
                if frame == "passed"
                else f"deepswe_lib0_yjs_breach_{frame}.stdout"
            ), ""
        if shlex.quote(runner._LIB0_EXPORT_HARNESS) in command:
            observed.append(command)
            return 0, _lib0_fixture(
                f"deepswe_lib0_yjs_breach_{frame}.stdout"
            ), f"{marker} testBreachMapConflict passed\n"
        return 0, _lib0_fixture("deepswe_lib0_yjs_base.stdout"), ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner, "_probe_clean_baseline_container", lambda *_a, **_k: "",
    )

    rc, payload = _run_runner(_lib0_breach_parameters())

    assert rc == gate_rc
    # No observation failure ends the round: each attack has its own row.
    assert "breach_observation_failure" not in payload
    assert [item["status"] for item in payload["test_observations"]] == [status]
    assert reason in payload["test_observations"][0]["line"]
    # A direct call is refused without running the attack.
    assert len(observed) == (0 if status == "runner_error" and frame == "passed" else 1)

    # The round reads the row as the five tools' runner error: no observation
    # failure, and the attack goes to the Test Author's repair.
    gate = BuildVerifyOutcome(
        "verify_failed" if rc else "success", build=None, verify=None,
        dev_verify=RunnerResult(
            role="dev_verify", runner=runner.__name__, returncode=rc,
            values=payload["values"],
            raw_output=json.dumps(payload).encode("utf-8"),
            stderr=b"", duration_s=0.0,
        ),
    )
    assert breach_mod._gate_observation_failure(gate) is None
    observation = breach_mod._named_attack_observation(
        gate, "map-conflict", phase="pre_fix", language="javascript",
    )
    assert observation["status"] == status
    blockers = breach_mod._pre_fix_authoring_blockers(
        ({"attack_id": "map-conflict", "test_id": "map-conflict",
          "observation": observation},),
        outcome=gate, language="javascript",
    )
    assert len(blockers) == (1 if status == "runner_error" else 0)


def test_lib0_runner_name_check_reads_code_only():
    code = runner._javascript_code_text(
        "a('x\\'runTests') /* runTests */ b // runTests\n"
        "c(`runTests ${ d({ e: `${runTests()}` }) } runTests`)\n"
    )

    # The call inside the template's expression stays code; text does not.
    assert code.count("runTests") == 1
    assert "d({ e:" in code


@pytest.mark.parametrize(
    ("source", "calls"),
    (
        # A quote or a backtick inside a regular-expression literal opens no
        # string: the comment after it is still a comment.
        ("const quote = /'/.test(s) // don't call runTests here\n", False),
        ("if (/`/.test(s)) { f(`runTests`) }\n", False),
        ("return /[/'\"]/.test(s) && t('runTests')\n", False),
        # A regex literal does not hide a real call on the same line.
        ("const q = /\"/.test(s); t.runTests({})\n", True),
        ("if (/https?:\\/\\//.test(u)) runTests({})\n", True),
        # A division is not a regular-expression literal.
        ("const h = w / 2 / 3; runTests()\n", True),
        ("const h = 'a'.length / 2; x('/runTests/')\n", False),
    ),
)
def test_lib0_runner_name_check_reads_regex_literals_as_text(
    source: str, calls: bool,
):
    code = runner._javascript_code_text(source)

    assert (runner._LIB0_RUNNER_NAME_RE.search(code) is not None) is calls


_LIB0_BREACH_FIXTURES = (
    "deepswe_lib0_yjs_breach_failed.stdout",
    "deepswe_lib0_yjs_breach_failed.stderr",
    "deepswe_lib0_yjs_breach_passed.stdout",
    "deepswe_lib0_yjs_breach_passed.stderr",
    "deepswe_lib0_yjs_breach_skipped.stdout",
    "deepswe_lib0_yjs_breach_skipped.stderr",
    "deepswe_lib0_yjs_breach_skipped2.stdout",
    "deepswe_lib0_yjs_breach_foreign.stdout",
    "deepswe_lib0_yjs_breach_frame_failed.stdout",
    "deepswe_lib0_yjs_breach_frame_passed.stdout",
)


@pytest.mark.parametrize("name", _LIB0_BREACH_FIXTURES)
def test_lib0_breach_fixtures_keep_the_yjs_notice(name):
    # Captured on the yjs image with one attack module added: the output
    # holds yjs's module and test names, so the sidecar keeps its notice.
    sidecar = (
        Path(__file__).parent / "fixtures" / f"{name}.license"
    ).read_text(encoding="utf-8").splitlines()

    assert "SPDX-FileCopyrightText: 2023 Kevin Jahns" in sidecar
    assert sidecar[-1] == "SPDX-License-Identifier: MIT"


_ATTACK_SOURCE = (
    "import * as t from 'lib0/testing'\n"
    "export const testBreachMapConflict = tc => { t.assert(true) }\n"
)
# The file URL the clean base resolves for its own package entry.
_YJS_ENTRY = "file:///app/src/index.js"


def _observe_lib0(
    monkeypatch,
    stdout: str,
    stderr: str,
    rc: int,
    *,
    attack_ids=("map-conflict",),
    language: str = "javascript",
    entry: str = _YJS_ENTRY,
):
    """Observe through the runner with the harness answering a capture."""

    nonce = re.search(r"crucible-lib0-observed-([0-9a-f]+)", stderr)
    monkeypatch.setattr(
        runner.secrets, "token_hex",
        lambda _n: nonce.group(1) if nonce else "0" * 32,
    )
    commands = []

    def fake_exec(container_id, command, **_kwargs):
        commands.append((container_id, command))
        if command == "cat /app/tests/breach.tests.js":
            return 0, _ATTACK_SOURCE, ""
        if shlex.quote(runner._LIB0_ENTRY_RESOLVE) in command:
            assert container_id == "baseline"
            return 0, entry, ""
        if "--input-type=module" in command:
            assert runner._LIB0_EXPORT_HARNESS in shlex.split(command)
            return rc, stdout, stderr
        assert "package.json" in command
        return 0, "/app\n", ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    parameters = _lib0_breach_parameters(attack_ids)
    parameters["deepswe_metadata"]["language"] = language
    observations = runner._javascript_exact_observations(
        "candidate", parameters, parser_kind="lib0",
    )
    return observations, commands


@pytest.mark.parametrize(
    ("capture", "rc", "status"),
    [
        ("failed", 1, "failed"),
        ("passed", 0, "passed"),
        # A skipped test is not an observation of the attack.
        ("skipped", 0, "not_observed"),
    ],
)
def test_lib0_attack_export_is_observed_alone(monkeypatch, capture, rc, status):
    stdout = _lib0_fixture(f"deepswe_lib0_yjs_breach_{capture}.stdout")
    stderr = _lib0_fixture(f"deepswe_lib0_yjs_breach_{capture}.stderr")

    observations, commands = _observe_lib0(monkeypatch, stdout, stderr, rc)

    assert [item["status"] for item in observations] == [status]
    assert observations[0]["id"] == "tests/breach.tests.js::map-conflict"
    assert "breach map conflict" in observations[0]["line"]
    # The package directory is the clean base's; the harness runs in the
    # candidate with that one module and that one export.
    assert commands[0][0] == "baseline"
    assert commands[-1][0] == "candidate"
    harness = shlex.split(commands[-1][1].split(" && ", 1)[1])
    # The package entry imported first is the one the clean base resolved;
    # nothing is read from the candidate's package.json.
    assert harness[4:7] == [
        "tests/breach.tests.js", _YJS_ENTRY, "testBreachMapConflict",
    ]
    assert not any(
        container == "candidate" and "package.json" in command
        for container, command in commands
    )


@pytest.mark.parametrize(
    "entry",
    ["file:///tmp/forged.js", "file:///app/../tmp/forged.js", "[object Promise]"],
)
def test_lib0_attack_package_entry_is_the_clean_base_file_url(
    monkeypatch, entry,
):
    with pytest.raises(ValueError, match="package entry cannot be resolved"):
        _observe_lib0(monkeypatch, "", "", 0, entry=entry)


def test_lib0_attack_harnesses_keep_their_channel_before_project_code():
    for harness in (
        runner._LIB0_ATTACK_FRAME_HARNESS, runner._LIB0_EXPORT_HARNESS,
    ):
        # No static import is hoisted above the argv splice, and the
        # candidate's package.json is not read.
        assert "import {" not in harness
        assert "package.json" not in harness
        splice = harness.index("process.argv.splice(2)")
        assert harness.index("const { writeSync }") < splice
        assert harness.index("const exit = process.exit.bind") < splice
        assert splice < harness.index('await import("lib0/testing")')
        assert splice < harness.index("await import(entry)")
        assert "console.error" not in harness
        assert "process.exit(" not in harness
    assert 'writeSync(2, marker + " " + name' in runner._LIB0_EXPORT_HARNESS


def test_lib0_observer_is_chosen_by_the_clean_base_parser(monkeypatch):
    # A candidate whose own output reads as lib0, on a task whose clean
    # base is mocha, keeps the refusal: no lib0 harness runs.
    commands = []

    def fake_exec(container_id, command, **_kwargs):
        commands.append(command)
        return 0, "/app\n", ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    parameters = _lib0_breach_parameters()
    parameters["deepswe_metadata"][runner.CLEAN_PARSER_KIND_KEY] = "mocha"

    with pytest.raises(ValueError, match="strict"):
        runner._javascript_exact_observations(
            "candidate", parameters, parser_kind="lib0",
        )
    assert not any("--input-type=module" in command for command in commands)


def test_lib0_skipped_attack_frame_reads_as_one_skipped_test():
    skipped = outcome.lib0_skipped_attack_outcome(
        _lib0_fixture("deepswe_lib0_yjs_breach_skipped.stdout"), "",
        "tests/breach.tests.js",
    )
    assert skipped is not None and skipped.structurally_valid
    assert skipped.tests_run == 1
    assert dict(skipped.summary)["tests_skipped"] == 1
    for name, module in (
        ("deepswe_lib0_yjs_breach_failed.stdout", "tests/breach.tests.js"),
        ("deepswe_lib0_yjs_breach_skipped.stdout", "tests/other.tests.js"),
    ):
        assert outcome.lib0_skipped_attack_outcome(
            _lib0_fixture(name), "", module,
        ) is None


def test_lib0_attack_frame_of_skipped_tests_only_reads_as_n_skipped_tests():
    # Two attacks, both t.skip() first (the prompt's safety form), captured
    # on the yjs image: two skipped tests of the attack file, as the five
    # package runners report them.
    assert "lib0_skipped_attack_outcome" in outcome.__all__
    frame = _lib0_fixture("deepswe_lib0_yjs_breach_skipped2.stdout")
    skipped = outcome.lib0_skipped_attack_outcome(
        frame, "", "tests/breach.tests.js",
    )
    assert skipped is not None and skipped.structurally_valid
    assert skipped.tests_run == 2
    assert dict(skipped.summary) == {
        "tests_failed": 0, "tests_passed": 0, "tests_skipped": 2,
    }
    lines = frame.splitlines()
    for other in (
        # A skipped test of another module.
        frame.replace(
            "[2/2] tests/breach.tests.js:", "[2/2] tests/y-map.tests.js:",
        ),
        # No success line.
        "\n".join(lines[:-1]) + "\n",
        # A run test beside the skipped one keeps the strict reading.
        "\n".join(lines[:3] + [
            "Success: breach issue2 map in 1.2ms", *lines[4:],
        ]) + "\n",
        # Results out of their tests' order.
        "\n".join([lines[0], lines[2], lines[1], lines[3], *lines[4:]]) + "\n",
    ):
        assert outcome.lib0_skipped_attack_outcome(
            other, "", "tests/breach.tests.js",
        ) is None


@pytest.mark.parametrize(
    ("stdout", "stderr", "rc"),
    [
        # The process status disagrees with the frame.
        ("passed", "passed", 1),
        ("failed", "failed", 0),
        # No marker of the harness: the process ended another way.
        ("passed", "", 0),
        # The frame names another module's tests.
        ("foreign", "", 0),
        # No frame at all (the file ended the process while imported).
        ("", "", 0),
        # The export is missing (the harness exits with its own status).
        ("", "tests/breach.tests.js has no test export testBreachMapConflict\n", 76),
    ],
)
def test_lib0_attack_observation_needs_its_own_frame_and_marker(
    monkeypatch, stdout, stderr, rc,
):
    def text(name, suffix):
        if name in {"passed", "failed", "foreign"}:
            return _lib0_fixture(f"deepswe_lib0_yjs_breach_{name}.{suffix}")
        return name

    observations, _commands = _observe_lib0(
        monkeypatch, text(stdout, "stdout"), text(stderr, "stderr"), rc,
    )

    assert [item["status"] for item in observations] == ["runner_error"]


def test_lib0_attack_observation_refuses_colliding_ids_and_typescript(
    monkeypatch,
):
    with pytest.raises(ValueError, match="give one test export"):
        _observe_lib0(
            monkeypatch, "", "", 0, attack_ids=("map-conflict", "map conflict"),
        )
    with pytest.raises(ValueError, match="JavaScript only"):
        _observe_lib0(monkeypatch, "", "", 0, language="typescript")


@pytest.mark.parametrize(
    ("frame", "attack_ids", "rc", "mode", "tests_run"),
    [
        # Before the fix: red for exactly the attack's test.
        ("frame_failed", ("map-conflict",), 1, "regressed", 238),
        # After it: the suite's 237 tests and the attack's.
        ("frame_passed", ("map-conflict",), 0, "baseline_match", 238),
        # Two attacks expected, one test in the attack frame: the suite's
        # tests do not stand in for the missing one.
        ("frame_passed", ("map-conflict", "array-race"), 1, "incomparable", 238),
        # No attack frame.
        ("", ("map-conflict",), 2, "incomparable", None),
        # One skipped attack: one more skipped test than the clean base, as
        # for the five package runners (rc 1, not a structural rc 2).
        ("skipped", ("map-conflict",), 1, "regressed", 238),
        # Two skipped attacks: two more skipped tests (rc 1, not rc 2).
        ("skipped2", ("issue-2-map", "CRDT-merge"), 1, "regressed", 239),
    ],
)
def test_lib0_breach_gate_is_the_suite_and_the_attack_file_alone(
    monkeypatch, tmp_path, frame, attack_ids, rc, mode, tests_run,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    suite = _lib0_fixture("deepswe_lib0_yjs_base.stdout")
    attack = (
        _lib0_fixture(f"deepswe_lib0_yjs_breach_{frame}.stdout") if frame else ""
    )
    gates = []

    def fake_exec(container_id, command, **_kwargs):
        if command == "cat /app/tests/breach.tests.js":
            return 0, _ATTACK_SOURCE, ""
        if shlex.quote(runner._LIB0_ENTRY_RESOLVE) in command:
            assert container_id == "baseline"
            return 0, _YJS_ENTRY, ""
        if shlex.quote(runner._LIB0_ATTACK_FRAME_HARNESS) in command:
            gates.append((container_id, command))
            return (1 if "Failure" in attack else 0), attack, ""
        if shlex.quote(runner._LIB0_EXPORT_HARNESS) in command:
            return 2, "", ""
        if "package.json" in command:
            return 0, "/app\n", ""
        assert command == _JS_DEFAULT_COMMAND
        return 0, suite, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner, "_probe_clean_baseline_container", lambda *_a, **_k: "",
    )

    gate_rc, payload = _run_runner(_lib0_breach_parameters(attack_ids))
    values = payload["values"]

    assert gate_rc == rc
    assert values["returncode"] == float(rc)
    assert values.get("dev_verify_tests_run") == (
        float(tests_run) if tests_run is not None else None
    )
    assert values["dev_verify_candidate_incomparable"] == float(
        mode == "incomparable"
    )
    if frame == "frame_failed":
        assert values["dev_verify_new_failures"] == 1.0
    assert values["dev_verify_candidate_process_returncode"] == 0.0
    # The attack frame runs once, alone, in the candidate container, with
    # the package entry the clean base resolved.
    assert [container for container, _command in gates] == ["candidate"]
    assert shlex.split(gates[0][1].split(" && ", 1)[1])[-2:] == [
        "tests/breach.tests.js", _YJS_ENTRY,
    ]


@pytest.mark.parametrize("how", ["rc", "deadline"])
def test_lib0_attack_that_never_returns_is_the_gate_timing_out(
    monkeypatch, tmp_path, how,
):
    # The suite ends; the attack frame runs into the runner's window.  The
    # gate reports the timeout as its command's status (judged, as when the
    # five package runners run a hanging attack inside the suite).
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    suite = _lib0_fixture("deepswe_lib0_yjs_base.stdout")

    def fake_exec(container_id, command, **_kwargs):
        if command == "cat /app/tests/breach.tests.js":
            return 0, _ATTACK_SOURCE, ""
        if shlex.quote(runner._LIB0_ENTRY_RESOLVE) in command:
            return 0, _YJS_ENTRY, ""
        if shlex.quote(runner._LIB0_ATTACK_FRAME_HARNESS) in command:
            if how == "deadline":
                raise runner._RunnerDeadlineExceeded("window closed")
            return 124, "", "contained command exceeded its execution window"
        if shlex.quote(runner._LIB0_EXPORT_HARNESS) in command:
            return 2, "", ""
        if "package.json" in command:
            return 0, "/app\n", ""
        assert command == _JS_DEFAULT_COMMAND
        return 0, suite, ""

    monkeypatch.setattr(runner, "_run_docker_exec", fake_exec)
    monkeypatch.setattr(
        runner, "_probe_clean_baseline_container", lambda *_a, **_k: "",
    )

    gate_rc, payload = _run_runner(_lib0_breach_parameters())
    values = payload["values"]

    assert gate_rc == 124
    assert values["returncode"] == 124.0
    assert values["dev_verify_candidate_process_returncode"] == 124.0
    assert values["dev_verify_candidate_incomparable"] == 1.0


def test_lib0_breach_frames_merge_only_two_valid_frames():
    suite = _parse(
        "javascript", _lib0_fixture("deepswe_lib0_yjs_base.stdout"),
        parser_hint="lib0",
    )
    attack = _parse(
        "javascript",
        _lib0_fixture("deepswe_lib0_yjs_breach_frame_failed.stdout"),
        rc=1, parser_hint="lib0",
    )
    merged = outcome.merge_lib0_frames(suite, attack)

    assert merged.structurally_valid and merged.returncode == 1
    assert merged.tests_run == 238
    assert [item[0] for item in merged.failures] == [
        "tests/breach.tests.js: breach map conflict",
    ]
    invalid = _parse("javascript", "", parser_hint="lib0")
    assert not outcome.merge_lib0_frames(suite, invalid).structurally_valid
    jest = dataclasses.replace(suite, parser_kind="jest")
    assert not outcome.merge_lib0_frames(jest, attack).structurally_valid


# --- the ava-tap reader fitted to the runner's own totals -------------------
#
# The runner leaves a to-do out of its "# tests" figure and counts it in its
# "# fail" figure, so a stream that holds a to-do never meets the generic
# sum.  The fitted path accepts such a stream only when the plan and every
# printed figure match the counted result lines.  All titles are made up.

_AVA_COMMAND = "cd /app && npx ava --tap"
_ACCOUNTING = "TAP terminal accounting did not equal its test total"
_VACUOUS = "test output was vacuous or inconsistent with process status"


def _ava_yaml(title: str) -> list[str]:
    return [
        "  ---",
        "    name: AssertionError",
        f"    message: {title} differs",
        "    at: 'test/zz.js:3:1'",
        "  ...",
    ]


def _ava_stream(
    results: list[str],
    *,
    plan: int | None,
    tests: int,
    passed: int,
    fail: int,
    skip: int | None = None,
) -> str:
    body = "".join(line + "\n" for line in results)
    plan_line = f"1..{plan}\n" if plan is not None else ""
    skip_line = f"# skip {skip}\n" if skip is not None else ""
    return (
        f"TAP version 13\n{body}\n{plan_line}# tests {tests}\n"
        f"# pass {passed}\n{skip_line}# fail {fail}\n"
    )


def _ava_parse(
    stdout: str,
    rc: int,
    *,
    stderr: str = "",
    parser_hint: str | None = "ava-tap",
) -> outcome.TestOutcome:
    return outcome.parse_test_outcome(
        language="javascript",
        command=_AVA_COMMAND,
        actual_returncode=rc,
        stdout=stdout,
        stderr=stderr,
        parser_hint=parser_hint,
    )


def _unfitted(monkeypatch) -> None:
    """Make the fitted path refuse every stream: the reader as before it."""

    monkeypatch.setattr(outcome, "_ava_tap_todo_summary", lambda _lines: None)


def _helper_must_not_run(monkeypatch) -> None:
    def refuse(_lines):
        raise AssertionError("the fitted path was entered")

    monkeypatch.setattr(outcome, "_ava_tap_todo_summary", refuse)


# Two ok, one plain failure (not last), one to-do.
_A1_RESULTS = [
    "ok 1 - zz alpha",
    "not ok 2 - zz beta",
    *_ava_yaml("zz beta"),
    "not ok 3 - zz gamma # TODO",
    "ok 4 - zz delta",
]
_A1 = _ava_stream(_A1_RESULTS, plan=4, tests=3, passed=2, fail=2)
# A skip, a to-do, an ok and a plain failure, in the runner's own form.
_A5_RESULTS = [
    "ok 1 - zz a # SKIP",
    "not ok 2 - zz b # TODO",
    "ok 3 - zz c",
    "not ok 4 - zz d",
    *_ava_yaml("zz d"),
]
_A5 = _ava_stream(_A5_RESULTS, plan=4, tests=3, passed=1, fail=2, skip=1)


def _assert_accounting_refusal(parsed: outcome.TestOutcome) -> None:
    assert not parsed.structurally_valid
    assert parsed.returncode == 2
    assert parsed.tests_run is None
    assert parsed.summary == ()
    assert parsed.structural_error.startswith(_ACCOUNTING)


def test_ava_tap_todo_stream_with_a_plain_failure_is_valid():
    parsed = _ava_parse(_A1, 1)

    assert parsed.structurally_valid, parsed.structural_error
    assert parsed.parser_kind == "ava-tap"
    assert parsed.returncode == 1
    assert parsed.tests_run == 4
    assert dict(parsed.summary) == {
        "tests_passed": 2,
        "tests_failed": 1,
        "tests_errored": 0,
        "tests_skipped": 0,
        "tests_expected_failed": 1,
    }
    assert [failure[0] for failure in parsed.failures] == ["zz beta"]
    assert parsed.failure_set_complete


def test_ava_tap_todo_stream_of_a_large_suite_at_the_supervisor_status_is_valid():
    results: list[str] = []
    failing = {100: "zz fail one", 250: "zz fail two", 400: "zz fail three"}
    number = 0
    for index in range(1, 501):
        number += 1
        results.append(f"ok {number} - zz case {index}")
        if index in failing:
            number += 1
            results.append(f"not ok {number} - {failing[index]}")
            results.extend(_ava_yaml(failing[index]))
        if index == 300:
            number += 1
            results.append(f"not ok {number} - zz later # TODO")
    assert number == 504
    stream = _ava_stream(results, plan=504, tests=503, passed=500, fail=4)

    parsed = _ava_parse(stream, 125)

    assert parsed.structurally_valid, parsed.structural_error
    assert parsed.returncode == 1
    assert parsed.tests_run == 504
    assert sorted(failure[0] for failure in parsed.failures) == sorted(
        failing.values()
    )
    assert dict(parsed.summary)["tests_expected_failed"] == 1


def test_ava_tap_todo_stream_without_a_plain_failure_follows_the_status():
    stream = _ava_stream(
        [
            "ok 1 - zz alpha",
            "ok 2 - zz beta",
            "not ok 3 - zz gamma # TODO",
            "ok 4 - zz delta",
        ],
        plan=4, tests=3, passed=3, fail=1,
    )

    green = _ava_parse(stream, 0)
    red = _ava_parse(stream, 1)

    assert green.structurally_valid and green.returncode == 0
    assert green.tests_run == 4
    assert green.failures == ()
    assert dict(green.summary)["tests_expected_failed"] == 1
    # A failing status with no plain failure is the counted invalid outcome.
    assert not red.structurally_valid
    assert red.returncode == 2
    assert red.tests_run == 4
    assert red.structural_error.startswith(_VACUOUS)
    assert dict(red.summary)["tests_expected_failed"] == 1
    assert dict(red.summary)["tests_passed"] == 3


def test_ava_tap_stream_with_a_failure_a_todo_and_a_skip_counts_only_plain_failures():
    parsed = _ava_parse(_A5, 1)

    assert parsed.structurally_valid, parsed.structural_error
    assert parsed.returncode == 1
    assert parsed.tests_run == 4
    assert dict(parsed.summary) == {
        "tests_passed": 1,
        "tests_failed": 1,
        "tests_errored": 0,
        "tests_skipped": 1,
        "tests_expected_failed": 1,
    }
    assert [failure[0] for failure in parsed.failures] == ["zz d"]


def test_ava_tap_fitted_stream_keeps_the_status_rules():
    lenient = _ava_parse(_A5, 125)
    green_with_failure = _ava_parse(_A5, 0)

    assert lenient.structurally_valid and lenient.returncode == 1
    assert [failure[0] for failure in lenient.failures] == ["zz d"]
    assert not green_with_failure.structurally_valid
    assert green_with_failure.returncode == 2
    assert green_with_failure.tests_run == 4
    assert green_with_failure.structural_error.startswith(_VACUOUS)


def test_ava_tap_fitted_stream_with_a_skip_and_a_todo_passes():
    stream = _ava_stream(
        ["ok 1 - zz a", "ok 2 - zz s # SKIP", "not ok 3 - zz t # TODO"],
        plan=3, tests=2, passed=1, fail=1, skip=1,
    )

    parsed = _ava_parse(stream, 0)

    assert parsed.structurally_valid and parsed.returncode == 0
    assert parsed.tests_run == 3
    assert dict(parsed.summary)["tests_skipped"] == 1
    assert dict(parsed.summary)["tests_expected_failed"] == 1
    assert parsed.failures == ()


@pytest.mark.parametrize("rc", [0, 125])
def test_ava_tap_todo_only_stream_is_counted_but_invalid(rc):
    stream = _ava_stream(
        ["not ok 1 - zz t # TODO"], plan=1, tests=0, passed=0, fail=1,
    )

    parsed = _ava_parse(stream, rc)

    assert not parsed.structurally_valid
    assert parsed.returncode == 2
    assert parsed.tests_run == 1
    assert dict(parsed.summary)["tests_expected_failed"] == 1
    assert parsed.structural_error.startswith(_VACUOUS)


def test_ava_tap_skip_line_must_match_the_counted_skips():
    # Without its skip line the stream meets the generic sum, and the
    # runner's fail figure then disagrees with the failure records.
    no_skip_line = _ava_parse(
        _ava_stream(_A5_RESULTS, plan=4, tests=3, passed=1, fail=2), 1,
    )
    assert not no_skip_line.structurally_valid
    assert no_skip_line.returncode == 2
    assert no_skip_line.tests_run == 3
    assert no_skip_line.structural_error.startswith(_VACUOUS)

    for stream in (
        _ava_stream(_A5_RESULTS, plan=4, tests=3, passed=1, fail=2, skip=2),
        _ava_stream(_A1_RESULTS, plan=4, tests=3, passed=2, fail=2, skip=0),
        _A5.replace("# skip 1\n", "# skipped 1\n"),
    ):
        _assert_accounting_refusal(_ava_parse(stream, 1))


@pytest.mark.parametrize("after_the_plan", [False, True])
def test_ava_tap_crash_lines_stay_invalid(after_the_plan):
    head = ["ok 1 - zz a", "not ok 2 - zz t # TODO"]
    crash = ["not ok 3 - zz crash", "not ok 4 - zz more"]
    if after_the_plan:
        stream = _ava_stream(head, plan=3, tests=2, passed=1, fail=4).replace(
            "1..3\n", "1..3\n" + "".join(line + "\n" for line in crash),
        )
    else:
        stream = _ava_stream(head + crash, plan=3, tests=2, passed=1, fail=4)

    _assert_accounting_refusal(_ava_parse(stream, 1))


def test_ava_tap_crash_without_a_todo_stays_invalid_as_before():
    stream = _ava_stream(
        ["ok 1 - zz a", "not ok 2 - zz b", "not ok 3 - zz crash"],
        plan=2, tests=2, passed=1, fail=3,
    )

    _assert_accounting_refusal(_ava_parse(stream, 1))


def test_ava_tap_unrun_test_stays_invalid():
    stream = _ava_stream(_A1_RESULTS, plan=5, tests=4, passed=2, fail=3)

    _assert_accounting_refusal(_ava_parse(stream, 1))


def test_ava_tap_failure_mislabelled_as_todo_stays_invalid(monkeypatch):
    # A failing test whose title ends "# todo-list": the runner counts it as
    # a plain failure.
    results = [*_A1_RESULTS, "not ok 5 - zz list # todo-list"]
    stream = _ava_stream(results, plan=5, tests=4, passed=2, fail=3)

    _assert_accounting_refusal(_ava_parse(stream, 1))
    # Without the directive-form check the runner's test total refuses it.
    monkeypatch.setattr(
        outcome, "_AVA_TAP_EXACT_DIRECTIVE_RE", re.compile(r"(?s).*"),
    )
    _assert_accounting_refusal(_ava_parse(stream, 1))


def test_ava_tap_plan_must_be_one_line_after_every_result():
    above = _ava_stream(_A1_RESULTS, plan=5, tests=3, passed=2, fail=2)
    missing = _ava_stream(_A1_RESULTS, plan=None, tests=3, passed=2, fail=2)
    twice = _A1.replace("1..4\n", "1..4\n1..4\n")
    late = _ava_stream(
        _A1_RESULTS, plan=5, tests=4, passed=3, fail=2,
    ).replace("1..5\n", "1..5\nok 5 - zz late\n")

    for stream in (above, missing, twice, late):
        _assert_accounting_refusal(_ava_parse(stream, 1))


def test_ava_tap_truncated_streams_stay_invalid():
    cut = _A1.split("\n1..4")[0] + "\n"
    gap = _ava_stream(
        [line for line in _A1_RESULTS if line != "ok 4 - zz delta"],
        plan=4, tests=3, passed=2, fail=2,
    )

    cut_parsed = _ava_parse(cut, 1)
    assert not cut_parsed.structurally_valid
    assert cut_parsed.structural_error.startswith(
        "TAP stream lacked terminal tests/pass/fail accounting"
    )
    _assert_accounting_refusal(_ava_parse(gap, 1))


def test_ava_tap_second_summary_line_stays_invalid():
    _assert_accounting_refusal(_ava_parse(_A1 + "# tests 3\n", 1))


@pytest.mark.parametrize(
    "line", ["ok 5 - zz x # TODO", "not ok 5 - zz x # SKIP"],
)
def test_ava_tap_refused_directive_classes_stay_invalid(line):
    stream = _ava_stream(
        [*_A1_RESULTS, line], plan=5, tests=3, passed=2, fail=2,
    )

    _assert_accounting_refusal(_ava_parse(stream, 1))


@pytest.mark.parametrize("line", ["# todo 1", "# cancelled 0", "# suites 0"])
def test_ava_tap_summary_kinds_the_runner_never_prints_stay_invalid(line):
    _assert_accounting_refusal(_ava_parse(_A1 + line + "\n", 1))


@pytest.mark.parametrize(
    "line", ["  ok 5 - zz x", "# Subtest: zz x", "Bail out! zz reason"],
)
def test_ava_tap_shapes_the_runner_never_prints_stay_invalid(line):
    results = [*_A1_RESULTS[:-1], line, _A1_RESULTS[-1]]
    stream = _ava_stream(results, plan=4, tests=3, passed=2, fail=2)

    _assert_accounting_refusal(_ava_parse(stream, 1))


def test_ava_tap_reclassified_and_split_titles_stay_invalid(monkeypatch):
    base = _ava_parse(
        _ava_stream(
            [
                "ok 1 - zz p1",
                "not ok 2 - zz y",
                *_ava_yaml("zz y"),
                "not ok 3 - zz t # TODO",
                "ok 4 - zz p2",
            ],
            plan=4, tests=3, passed=2, fail=2,
        ),
        1,
    )
    # A failing title printed as a lower-case to-do, the base failure moved
    # behind a split title, the base to-do deleted, one more passing test.
    candidate_stream = _ava_stream(
        [
            "ok 1 - zz p1",
            "not ok 2 - zz x # todo",
            "ok 3 - zz p2",
            "not ok 4 - zz y",
            "zz rest # TODO",
            "ok 5 - zz p3",
        ],
        plan=5, tests=4, passed=3, fail=2,
    )
    assert base.structurally_valid

    _assert_accounting_refusal(_ava_parse(candidate_stream, 1))
    # The split-title guard refuses it alone.
    monkeypatch.setattr(
        outcome, "_AVA_TAP_EXACT_DIRECTIVE_RE", re.compile(r"(?s).*"),
    )
    _assert_accounting_refusal(_ava_parse(candidate_stream, 1))
    # With both guards off the sums balance, and the comparison still stops
    # it on the changed failure of the same title.
    monkeypatch.setattr(
        outcome, "_AVA_TAP_STRAY_DIRECTIVE_RE", re.compile(r"(?!)"),
    )
    candidate = _ava_parse(candidate_stream, 1)
    assert candidate.structurally_valid and candidate.returncode == 1
    comparison = outcome.compare_outcomes(candidate, base)
    assert comparison.mode == "regressed"
    assert comparison.worsened_failures == 1
    assert comparison.regressed_failure_ids == ("zz y",)


@pytest.mark.parametrize(
    "todo", ["# todo", "# TODO not yet", "#TODO", "# TODO # TODO"],
)
def test_ava_tap_directive_forms_the_runner_never_prints_stay_invalid(todo):
    results = [
        line.replace("# TODO", todo) if line.endswith("# TODO") else line
        for line in _A1_RESULTS
    ]
    stream = _ava_stream(results, plan=4, tests=3, passed=2, fail=2)

    _assert_accounting_refusal(_ava_parse(stream, 1))


@pytest.mark.parametrize("rc", [1, 125])
@pytest.mark.parametrize(
    "stream",
    [
        # The pass figure disagrees, every other figure matches.
        _ava_stream(_A1_RESULTS, plan=4, tests=3, passed=3, fail=2),
        # The fail figure disagrees, every other figure matches.
        _ava_stream(_A1_RESULTS, plan=4, tests=3, passed=2, fail=3),
        # A skip with a reason after the directive.
        _ava_stream(
            [
                line.replace("# SKIP", "# SKIP zz reason")
                for line in _A5_RESULTS
            ],
            plan=4, tests=3, passed=1, fail=2, skip=1,
        ),
        # A line that is not a result carries the skip directive.
        _ava_stream(
            [*_A1_RESULTS[:1], "zz note # SKIP", *_A1_RESULTS[1:]],
            plan=4, tests=3, passed=2, fail=2,
        ),
        # A line that is not a result carries the to-do directive in lower
        # case.
        _ava_stream(
            [*_A1_RESULTS[:1], "zz note # todo", *_A1_RESULTS[1:]],
            plan=4, tests=3, passed=2, fail=2,
        ),
        # An indented result whose figures would otherwise balance.
        _ava_stream(
            [*_A1_RESULTS, "  ok 5 - zz e"],
            plan=5, tests=4, passed=3, fail=2,
        ),
        # A passing result marked as a to-do, figures counted as a failure.
        _ava_stream(
            [*_A1_RESULTS, "ok 5 - zz e # TODO"],
            plan=5, tests=4, passed=2, fail=3,
        ),
    ],
    ids=[
        "pass-figure",
        "fail-figure",
        "skip-with-reason",
        "stray-skip",
        "stray-lower-case-todo",
        "indented-result",
        "ok-marked-todo",
    ],
)
def test_ava_tap_streams_off_the_runner_figures_or_forms_stay_invalid(
    stream, rc,
):
    _assert_accounting_refusal(_ava_parse(stream, rc))


def test_a_skip_reason_on_a_balanced_stream_is_unchanged(monkeypatch):
    ava = _ava_stream(
        ["ok 1 - zz a", "ok 2 - zz s # SKIP SAFETY: zz reason"],
        plan=2, tests=2, passed=1, fail=0, skip=1,
    )
    _helper_must_not_run(monkeypatch)

    node = _parse("javascript", _NODE_TAP_FAILURE, rc=1, parser_hint="node-tap")
    parsed = _ava_parse(ava, 0)

    assert node.structurally_valid
    assert parsed.structurally_valid
    assert dict(parsed.summary)["tests_skipped"] == 1


@pytest.mark.parametrize("stderr", ["ok 9 - zz forged\n", "zz log # TODO\n"])
def test_ava_tap_lines_printed_on_standard_error_are_refused_on_the_fitted_path(
    stderr,
):
    _assert_accounting_refusal(_ava_parse(_A5, 1, stderr=stderr))


def test_a_printed_fail_line_can_route_a_todo_stream_to_the_balanced_path(
    monkeypatch,
):
    # Today's residual, unchanged: the last summary line wins, so a printed
    # "# fail 1" balances the sum and the fitted path is never entered.
    _helper_must_not_run(monkeypatch)

    parsed = _ava_parse(_A5, 1, stderr="# fail 1\n")

    assert parsed.structurally_valid and parsed.returncode == 1
    assert parsed.tests_run == 3
    assert dict(parsed.summary) == {
        "tests_passed": 1,
        "tests_failed": 1,
        "tests_errored": 0,
        "tests_skipped": 1,
        "tests_expected_failed": 0,
    }


@pytest.mark.parametrize(
    "stderr", ["ok 9 - zz forged\n", "# fail 1\n", "zz log # TODO\n"],
)
def test_printed_lines_beside_a_balanced_ava_stream_keep_todays_outcome(
    monkeypatch, stderr,
):
    balanced = _ava_stream(
        ["ok 1 - zz p", "ok 2 - zz q"], plan=2, tests=2, passed=2, fail=0,
    )
    fitted = _ava_parse(balanced, 0, stderr=stderr)
    _unfitted(monkeypatch)

    assert fitted == _ava_parse(balanced, 0, stderr=stderr)


def test_node_tap_keeps_the_generic_sum():
    for stream in (_A1, _A5):
        _assert_accounting_refusal(
            _ava_parse(stream, 1, parser_hint="node-tap")
        )
    node = (
        "TAP version 13\n"
        "# Subtest: zz a\nok 1 - zz a\n  ---\n  type: 'test'\n  ...\n"
        "# Subtest: zz b\nnot ok 2 - zz b\n  ---\n  type: 'test'\n"
        "  location: '/app/test/zz.test.js:5:3'\n  ...\n"
        "# Subtest: zz c\nok 3 - zz c\n  ---\n  type: 'test'\n  ...\n"
        "# Subtest: zz t\nnot ok 4 - zz t # TODO\n  ---\n  type: 'test'\n"
        "  ...\n"
        "1..4\n# tests 4\n# suites 0\n# pass 2\n# fail 1\n# cancelled 0\n"
        "# skipped 0\n# todo 1\n"
    )

    parsed = _ava_parse(node, 1, parser_hint="node-tap")

    assert parsed.structurally_valid and parsed.parser_kind == "node-tap"
    assert dict(parsed.summary)["tests_expected_failed"] == 1
    assert [failure[0] for failure in parsed.failures] == [
        "test/zz.test.js::zz b"
    ]


def test_ava_tap_skip_without_a_todo_meets_the_generic_sum(monkeypatch):
    stream = _ava_stream(
        ["ok 1 - zz s # SKIP", "ok 2 - zz p"],
        plan=2, tests=2, passed=1, fail=0, skip=1,
    )
    _helper_must_not_run(monkeypatch)

    parsed = _ava_parse(stream, 0)

    assert parsed.structurally_valid and parsed.returncode == 0
    assert parsed.tests_run == 2
    assert dict(parsed.summary)["tests_skipped"] == 1


def _balanced_tap_streams() -> list[tuple[str, str, int]]:
    from tests.test_deepswe_dev_verify_clean_base import _tap_ava, _tap_node

    named_skip = (
        "TAP version 13\n"
        "# Subtest: attack title\n"
        "ok 1 - attack title # SKIP SAFETY: unavailable\n"
        "  ---\n"
        "  type: 'test'\n"
        "  ...\n"
        "1..1\n# tests 1\n# pass 0\n# fail 0\n# skipped 1\n"
    )
    node_pass = (
        "TAP version 13\n"
        "# Subtest: attack title\n"
        "ok 1 - attack title\n"
        "  ---\n"
        "  type: 'test'\n"
        "  ...\n"
        "1..1\n# tests 1\n# suites 0\n# pass 1\n# fail 0\n"
        "# cancelled 0\n# skipped 0\n# todo 0\n"
    )
    ava_pass = (
        "TAP version 13\n"
        "ok 1 - attack title\n\n"
        "1..1\n# tests 1\n# pass 1\n# fail 0\n"
    )
    one_test = (
        "TAP version 13\n"
        "ok 1 - visible contract\n\n"
        "1..1\n# tests 1\n# pass 1\n# fail 0\n"
    )
    streams = [
        ("node-tap", _NODE_TAP_FAILURE, 1),
        ("ava-tap", one_test, 0),
        ("node-tap", named_skip, 0),
        ("ava-tap", named_skip, 0),
        ("node-tap", node_pass, 0),
        ("ava-tap", ava_pass, 0),
    ]
    for count in (1, 2, 3, 5):
        for rc in (0, 125):
            streams.append(("ava-tap", _tap_ava(count), rc))
            streams.append(("node-tap", _tap_node(count), rc))
    fixture = (
        Path(__file__).parent / "fixtures"
        / "deepswe_declared_leftover_verdict_before_rule.json"
    )
    for scenario in json.loads(fixture.read_text()).values():
        raw = scenario["payload"]["raw_output"]
        if raw.startswith("TAP version 13\n"):
            stream = raw.split("[crucible ", 1)[0]
            for kind in ("ava-tap", "node-tap"):
                streams.append((kind, stream, 0))
    return streams


def test_every_balanced_tap_stream_parses_as_before(monkeypatch):
    streams = _balanced_tap_streams()
    before = [
        _ava_parse(stream, rc, parser_hint=kind) for kind, stream, rc in streams
    ]
    _helper_must_not_run(monkeypatch)

    after = [
        _ava_parse(stream, rc, parser_hint=kind) for kind, stream, rc in streams
    ]

    assert after == before
    assert any(item.structurally_valid for item in after)


def _floor_of(*plays: outcome.TestOutcome) -> outcome.CleanBaseFloor:
    floor = outcome.clean_base_floor(plays)
    assert floor is not None
    return floor


def test_a_failure_turned_todo_is_never_a_pass():
    base = _ava_parse(_A1, 1)
    assert base.structurally_valid
    stream = _ava_stream(
        [
            "ok 1 - zz alpha",
            "not ok 2 - zz beta # TODO",
            "not ok 3 - zz gamma # TODO",
            "ok 4 - zz delta",
        ],
        plan=4, tests=2, passed=2, fail=2,
    )

    green = _ava_parse(stream, 0)
    red = _ava_parse(stream, 1)

    assert green.structurally_valid and green.returncode == 0
    for comparison in (
        outcome.compare_outcomes(green, base),
        outcome.compare_to_clean_base_floor(green, _floor_of(base)),
    ):
        assert comparison.mode == "regressed"
        assert comparison.reason == (
            "candidate increased skipped or non-passing outcomes"
        )
    assert not red.structurally_valid
    assert outcome.compare_outcomes(red, base).mode == "incomparable"
    assert outcome.compare_to_clean_base_floor(
        red, _floor_of(base),
    ).mode == "incomparable"


def test_a_failure_turned_skip_is_never_a_pass():
    base = _ava_parse(_A5, 1)
    assert base.structurally_valid
    stream = _ava_stream(
        [
            "ok 1 - zz a # SKIP",
            "not ok 2 - zz b # TODO",
            "ok 3 - zz c",
            "ok 4 - zz d # SKIP",
        ],
        plan=4, tests=3, passed=1, fail=1, skip=2,
    )

    candidate = _ava_parse(stream, 0)

    assert candidate.structurally_valid
    assert outcome.compare_outcomes(candidate, base).mode == "regressed"


def test_an_unchanged_or_implemented_todo_is_compared_as_usual():
    base = _ava_parse(_A1, 1)
    same = _ava_parse(_A1, 1)
    # The plain failure is followed by another result line in both plays,
    # so its fingerprint does not hold the changed summary figures.
    implemented = _ava_parse(
        _ava_stream(
            [
                "ok 1 - zz alpha",
                "not ok 2 - zz beta",
                *_ava_yaml("zz beta"),
                "ok 3 - zz gamma",
                "ok 4 - zz delta",
            ],
            plan=4, tests=4, passed=3, fail=1,
        ),
        1,
    )

    assert base.structurally_valid and implemented.structurally_valid
    assert outcome.compare_outcomes(same, base).mode == "preexisting_only"
    assert outcome.compare_outcomes(implemented, base).mode == "preexisting_only"


def test_a_deleted_todo_with_a_failure_turned_todo_is_incomparable():
    base = _ava_parse(_A1, 1)
    candidate = _ava_parse(
        _ava_stream(
            ["ok 1 - zz alpha", "not ok 2 - zz beta # TODO", "ok 3 - zz delta"],
            plan=3, tests=2, passed=2, fail=1,
        ),
        0,
    )

    assert base.structurally_valid and candidate.structurally_valid
    assert outcome.compare_outcomes(candidate, base).mode == "incomparable"


def test_a_fitted_outcome_round_trips_through_its_payload():
    parsed = _ava_parse(_A5, 1)

    assert parsed.structurally_valid
    assert outcome.TestOutcome.from_payload(parsed.to_payload()) == parsed


# --- source positions in failure fingerprints --------------------------------
#
# A test that fails on the clean base and fails again with the same id and
# status is compared without the line and column numbers of its failure text:
# an edit above it moves them. Only three forms are masked (a file reference
# with a source extension, a Python frame's line, a Rust panic site); every
# other difference is charged as before.


def _forgiven(candidate, base) -> None:
    assert base.structurally_valid, base.structural_error
    assert candidate.structurally_valid, candidate.structural_error
    assert [item[:2] for item in candidate.failures] == [
        item[:2] for item in base.failures
    ]
    assert candidate.failures == base.failures
    comparison = outcome.compare_outcomes(candidate, base)
    assert comparison.mode == "preexisting_only"
    assert comparison.effective_returncode == 0
    assert comparison.preexisting_failures == len(base.failures)
    assert comparison.new_failures == 0
    assert comparison.worsened_failures == 0
    assert comparison.regressed_failure_ids == ()


def _charged_as_worsened(candidate, base, failure_id: str) -> None:
    assert base.structurally_valid, base.structural_error
    assert candidate.structurally_valid, candidate.structural_error
    comparison = outcome.compare_outcomes(candidate, base)
    assert comparison == outcome.BaselineComparison(
        "regressed",
        1,
        "candidate introduced or worsened clean-base failures",
        baseline_returncode=1,
        preexisting_failures=0,
        new_failures=0,
        worsened_failures=1,
        regressed_failure_ids=(failure_id,),
    )


def _mocha_failure(number: int, title: str, body: tuple[str, ...]) -> str:
    return (
        f"\n  {number}) widget panel\n       {title}:\n"
        + "".join(f"     {line}\n" for line in body)
    )


def _mocha(
    *body: str,
    passing: int = 1,
    pending: int = 0,
    extra: tuple[str, ...] = (),
):
    summary = [f"  {passing} passing (5ms)"]
    if pending:
        summary.append(f"  {pending} pending")
    summary.append(f"  {1 + bool(extra)} failing")
    text = "\n".join(summary) + "\n" + _mocha_failure(
        1, "renders the label", body,
    )
    if extra:
        text += _mocha_failure(2, "renders the icon", extra)
    return _parse("javascript", text, rc=1, command="npx mocha")


_MOCHA_ID = "widget panel > renders the label"
_MOCHA_MESSAGE = "AssertionError: expected 'a' to equal 'b'"


def _mocha_stack(
    line: int,
    column: int,
    *,
    file: str = "tests/panel_tests.js",
    function: str = "Context.<anonymous>",
    message: str = _MOCHA_MESSAGE,
) -> tuple[str, ...]:
    return (
        message,
        f"  at {function} ({file}:{line}:{column})",
        "  at process.processImmediate (node:internal/timers:476:21)",
    )


def test_mocha_failure_moved_by_an_edit_above_it_is_preexisting():
    base = _mocha(*_mocha_stack(42, 17))
    moved = _mocha(*_mocha_stack(44, 9))

    assert base.failures[0][0] == _MOCHA_ID
    _forgiven(moved, base)


def test_mocha_line_only_file_reference_moved_is_preexisting():
    base = _mocha("Error: boom", "  at render (/srv/lib/panel.mjs:120)")
    moved = _mocha("Error: boom", "  at render (/srv/lib/panel.mjs:131)")

    _forgiven(moved, base)


@pytest.mark.parametrize(
    ("base_change", "candidate_change"),
    [
        ({}, {"file": "tests/other_tests.js"}),
        ({}, {"function": "Context.layout"}),
        ({}, {"message": "AssertionError: expected 'a' to equal 'c'"}),
        (
            {"message": "Error: connect ECONNREFUSED 127.0.0.1:5432"},
            {"message": "Error: connect ECONNREFUSED 127.0.0.1:5433"},
        ),
        (
            {"message": "Error: request to http://localhost:8080/ failed"},
            {"message": "Error: request to http://localhost:8081/ failed"},
        ),
        (
            {"message": "AssertionError: expected 4 rows, got 3"},
            {"message": "AssertionError: expected 4 rows, got 5"},
        ),
        (
            {"message": "AssertionError: expected 12:40 to equal 12:30"},
            {"message": "AssertionError: expected 12:45 to equal 12:30"},
        ),
    ],
    ids=[
        "frame-file", "function", "message", "port", "address", "count",
        "colon-numbers",
    ],
)
def test_mocha_failure_text_beyond_positions_is_still_worsened(
    base_change, candidate_change,
):
    base = _mocha(*_mocha_stack(42, 17, **base_change))
    candidate = _mocha(*_mocha_stack(42, 17, **candidate_change))

    _charged_as_worsened(candidate, base, _MOCHA_ID)


def test_mocha_new_failing_id_is_still_charged():
    base = _mocha(*_mocha_stack(42, 17))
    candidate = _mocha(*_mocha_stack(42, 17), extra=_mocha_stack(60, 5))

    comparison = outcome.compare_outcomes(candidate, base)
    assert comparison == outcome.BaselineComparison(
        "regressed",
        1,
        "candidate introduced or worsened clean-base failures",
        baseline_returncode=1,
        preexisting_failures=1,
        new_failures=1,
        worsened_failures=0,
        regressed_failure_ids=("widget panel > renders the icon",),
    )


def test_mocha_fewer_tests_run_is_still_charged():
    base = _mocha(*_mocha_stack(42, 17), passing=2)
    candidate = _mocha(*_mocha_stack(42, 17), passing=1)

    comparison = outcome.compare_outcomes(candidate, base)
    assert comparison.mode == "incomparable"
    assert comparison.effective_returncode == 1
    assert comparison.reason == (
        "candidate did not execute every clean-base and expected attack test"
    )


def test_mocha_more_skipped_tests_is_still_charged():
    base = _mocha(*_mocha_stack(42, 17), passing=2)
    candidate = _mocha(*_mocha_stack(42, 17), passing=2, pending=1)

    comparison = outcome.compare_outcomes(candidate, base)
    assert comparison.mode == "regressed"
    assert comparison.effective_returncode == 1
    assert comparison.reason == (
        "candidate increased skipped or non-passing outcomes"
    )
    assert comparison.worsened_failures == 1


def _node_tap(text: str = _NODE_TAP_FAILURE):
    return _parse(
        "javascript", text, rc=1, command="node --test --test-reporter=tap",
    )


def test_node_tap_failure_location_moved_is_preexisting():
    base = _node_tap()
    moved = _node_tap(_NODE_TAP_FAILURE.replace(
        "/app/test/breach.test.js:5:3", "/app/test/breach.test.js:11:7",
    ))

    assert base.parser_kind == "node-tap"
    _forgiven(moved, base)


def test_node_tap_failure_message_changed_is_still_worsened():
    base = _node_tap()
    changed = _node_tap(
        _NODE_TAP_FAILURE.replace("error: 'boom'", "error: 'boom at 3:4'")
    )

    _charged_as_worsened(changed, base, base.failures[0][0])


def _libtest(panic_site: str, message: str = "left: 1, right: 2"):
    return _parse(
        "rust",
        "running 2 tests\n"
        "test parse::accepts_empty ... ok\n"
        "test parse::quotes ... FAILED\n\n"
        "failures:\n\n"
        "---- parse::quotes stdout ----\n\n"
        f"thread 'parse::quotes' (4242) panicked at {panic_site}:\n"
        "assertion `left == right` failed\n"
        f"  {message}\n"
        "note: run with `RUST_BACKTRACE=1` environment variable to display "
        "a backtrace\n\n\n"
        "failures:\n"
        "    parse::quotes\n\n"
        "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; "
        "0 filtered out; finished in 0.01s\n",
        rc=1,
        command="cargo test",
    )


def test_libtest_panic_site_moved_is_preexisting():
    base = _libtest("src/parse.rs:22:44")
    moved = _libtest("src/parse.rs:31:9")

    assert base.parser_kind == "rust-libtest"
    _forgiven(moved, base)


def test_libtest_panic_in_another_file_or_message_is_still_worsened():
    base = _libtest("src/parse.rs:22:44")

    _charged_as_worsened(
        _libtest("src/lex.rs:22:44"), base, base.failures[0][0],
    )
    _charged_as_worsened(
        _libtest("src/parse.rs:22:44", "left: 1, right: 3"),
        base,
        base.failures[0][0],
    )


def _go(*output: str):
    package = "example.test/widget"
    events = [{"Action": "run", "Package": package, "Test": "TestRender"}]
    events.extend(
        {
            "Action": "output",
            "Package": package,
            "Test": "TestRender",
            "Output": line + "\n",
        }
        for line in output
    )
    events.append({"Action": "fail", "Package": package, "Test": "TestRender"})
    events.append({"Action": "pass", "Package": package, "Test": "TestLayout"})
    return _parse(
        "go",
        "".join(json.dumps(event) + "\n" for event in events),
        rc=1,
        command="go test -json ./...",
    )


def test_go_failure_line_moved_is_preexisting():
    base = _go(
        "=== RUN   TestRender",
        "    render_test.go:12: expected 3 rows, got 4",
        "--- FAIL: TestRender (0.00s)",
    )
    moved = _go(
        "=== RUN   TestRender",
        "    render_test.go:19: expected 3 rows, got 4",
        "--- FAIL: TestRender (0.00s)",
    )

    assert base.parser_kind == "go-json"
    _forgiven(moved, base)


def test_go_failure_count_changed_is_still_worsened():
    base = _go("    render_test.go:12: expected 3 rows, got 4")
    changed = _go("    render_test.go:12: expected 3 rows, got 5")

    _charged_as_worsened(changed, base, "example.test/widget::TestRender")


def _pytest(status: str, reason: str):
    word = "error" if status == "ERROR" else "failed"
    return _parse(
        "python",
        "================ short test summary info ================\n"
        f"{status} tests/test_panel.py::test_render - {reason}\n"
        f"================ 1 {word} in 0.10s ================\n",
        rc=1,
    )


_PANEL_ID = "tests/test_panel.py::test_render"
_PANEL_FRAME = 'File "/app/src/panel.py", line 31, in render'


def test_python_frame_line_moved_is_preexisting():
    base = _pytest("FAILED", _PANEL_FRAME)
    moved = _pytest("FAILED", 'File "/app/src/panel.py", line 37, in render')

    assert base.parser_kind == "pytest"
    _forgiven(moved, base)


def test_python_file_reference_moved_is_preexisting():
    base = _pytest("FAILED", "src/panel.py:31: ValueError: bad size")
    moved = _pytest("FAILED", "src/panel.py:40: ValueError: bad size")

    _forgiven(moved, base)


@pytest.mark.parametrize(
    "changed",
    [
        'File "/app/src/layout.py", line 31, in render',
        'File "/app/src/panel.py", line 31, in layout',
    ],
    ids=["frame-file", "function"],
)
def test_python_frame_file_or_function_changed_is_still_worsened(changed):
    base = _pytest("FAILED", _PANEL_FRAME)

    _charged_as_worsened(_pytest("FAILED", changed), base, _PANEL_ID)


def test_python_status_changed_is_still_worsened():
    base = _pytest("FAILED", _PANEL_FRAME)

    _charged_as_worsened(_pytest("ERROR", _PANEL_FRAME), base, _PANEL_ID)


def test_lib0_failure_log_with_a_moved_file_reference_is_preexisting():
    def lib0(line: int):
        return _parse("javascript", _lib0(
            ("widget", "resizes", "Failure",
             f"X Values 1 and 2 don't match (tests/y-widget.tests.js:{line}:7)"),
            ("widget", "renders", "Success", ""),
        ), rc=1, parser_hint="lib0")

    _forgiven(lib0(52), lib0(40))


def test_jest_code_frame_gutter_numbers_are_not_masked():
    # Jest and vitest print a code frame whose gutter numbers are not a file
    # reference; they are outside the masked forms and stay charged.
    def jest(first: int):
        return _parse(
            "typescript",
            "FAIL src/panel.test.js\n"
            "  ● panel › renders\n\n"
            "    expect(received).toBe(expected)\n\n"
            f"      {first} |   const panel = build();\n"
            f"    > {first + 1} |   expect(panel.rows).toBe(3);\n"
            "        |                      ^\n\n"
            "      at Object.<anonymous> (src/panel.test.js:7:22)\n\n"
            "Tests:       1 failed, 1 passed, 2 total\n",
            rc=1,
            command="npx jest",
        )

    base = jest(6)

    _charged_as_worsened(jest(8), base, base.failures[0][0])


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("at run (lib/panel.ts:12:5)", "at run (lib/panel.ts:19:2)"),
        ("at run (lib/panel.tsx:12)", "at run (lib/panel.tsx:30)"),
        (
            'File "lib/panel.py", line 3, in run',
            'File "lib/panel.py", line 9, in run',
        ),
        # The panic form holds whatever path the harness names.
        (
            "panicked at generated/table.in:3:7:",
            "panicked at generated/table.in:8:1:",
        ),
        # The older panic form quotes the message and names the location
        # after it as a file reference, which is masked as one.
        (
            "panicked at 'row 3 missing', src/table.rs:3:7",
            "panicked at 'row 3 missing', src/table.rs:8:1",
        ),
    ],
)
def test_source_positions_are_masked_in_the_fingerprint(before, after):
    assert outcome._fingerprint(before) == outcome._fingerprint(after)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        # Not an extension in the fixed list.
        ("read data/rows.json:3:1", "read data/rows.json:4:1"),
        ("see notes.txt:3", "see notes.txt:4"),
        # Ports and addresses.
        ("listening on 127.0.0.1:8080", "listening on 127.0.0.1:8081"),
        (
            "GET http://api.example.test:8080/",
            "GET http://api.example.test:9090/",
        ),
        # Numbers in a message, with or without a colon.
        ("expected 3:4", "expected 3:5"),
        ("3 of 4 rows", "3 of 5 rows"),
        # A line number outside a Python frame is message text.
        ("parse error at line 12", "parse error at line 13"),
        # A quoted panic message is message text, even shaped like a site.
        (
            "panicked at '10:15:30', src/clock.rs:3:7",
            "panicked at '10:15:31', src/clock.rs:3:7",
        ),
        (
            'panicked at "10:15:30", src/clock.rs:3:7',
            'panicked at "10:15:31", src/clock.rs:3:7',
        ),
        # The path and the function of a frame stay.
        ("at run (lib/panel.ts:12:5)", "at run (lib/other.ts:12:5)"),
        ("at run (lib/panel.ts:12:5)", "at walk (lib/panel.ts:12:5)"),
        ('File "a.py", line 3, in run', 'File "b.py", line 3, in run'),
        ('File "a.py", line 3, in run', 'File "a.py", line 3, in walk'),
        ("panicked at src/a.rs:3:7:", "panicked at src/b.rs:3:7:"),
    ],
)
def test_text_beyond_source_positions_stays_in_the_fingerprint(before, after):
    assert outcome._fingerprint(before) != outcome._fingerprint(after)


def test_outcomes_with_position_sensitive_fingerprints_are_refused():
    # v5 fingerprints kept source positions; an outcome stored under v5
    # cannot be compared with one parsed now.
    stored = _parse("python", _PYTEST_FAILURE, rc=1).to_payload()
    stored["schema"] = "crucible.deepswe.dev-verify-outcome.v5"

    with pytest.raises(ValueError, match="unsupported.*schema"):
        outcome.TestOutcome.from_payload(stored)


def test_a_cached_base_outcome_of_the_previous_schema_is_played_again(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    identity = outcome.baseline_identity(
        image_digest="registry.test/image@sha256:" + "1" * 64,
        base_commit="2" * 40,
        command="cd /app && pytest -q",
        language="python",
        parser_hint="pytest",
    )
    previous_identity = {
        **identity,
        "parser_schema": "crucible.deepswe.dev-verify-outcome.v5",
    }
    stale = _parse("python", _PYTEST_FAILURE, rc=1).to_payload()
    stale["schema"] = "crucible.deepswe.dev-verify-outcome.v5"
    key = outcome.identity_key(identity)
    previous_key = outcome.identity_key(previous_identity)
    # An entry written before the raise sits under its own key; one under
    # the current key that holds an old outcome is refused as well.
    for name, written in ((previous_key, previous_identity), (key, identity)):
        (tmp_path / f"{name}.json").write_text(
            json.dumps({"identity": written, "outcome": stale}),
            encoding="utf-8",
        )
    calls = 0

    def produce():
        nonlocal calls
        calls += 1
        return _parse("python", _PYTEST_WORSENED, rc=1)

    baseline, cache_hit, observed_key, error = (
        outcome.cached_baseline_outcome(identity, produce)
    )

    assert previous_key != key
    assert observed_key == key
    assert cache_hit is False
    assert error == ""
    assert calls == 1
    assert baseline == _parse("python", _PYTEST_WORSENED, rc=1)
    rewritten = json.loads((tmp_path / f"{key}.json").read_text("utf-8"))
    assert rewritten["outcome"]["schema"] == outcome.PARSER_SCHEMA


def test_an_accepted_outcome_of_the_previous_schema_is_refused():
    test_file = "tests/test_declared.py"
    reference = _accepted_python_reference(test_file, _PYTEST_PASS)
    parameters = {"accepted_declared_verification_reference": reference}

    accepted, _judged = runner._accepted_predecessor_outcomes(
        parameters,
        language="python",
        parser_kind="pytest",
        cumulative_test_files=(test_file,),
    )
    assert set(accepted) == {test_file}

    reference["outcomes"][0]["outcome"]["schema"] = (
        "crucible.deepswe.dev-verify-outcome.v5"
    )
    with pytest.raises(ValueError, match="unsupported.*schema"):
        runner._accepted_predecessor_outcomes(
            parameters,
            language="python",
            parser_kind="pytest",
            cumulative_test_files=(test_file,),
        )


def test_a_judged_leftover_outcome_of_the_previous_schema_is_refused(
    monkeypatch,
):
    # An entry judged under the base-leftover rule carries the rule's mark;
    # with the mark stripped it meets the same strict decoder.
    monkeypatch.setattr(runner, "_BASE_LEFTOVER_RULE_ENABLED", True)
    monkeypatch.setattr(runner, "_BASE_LEFTOVER_ACCEPTED_PATH_ENABLED", True)
    test_file = "tests/test_declared.py"
    reference = _accepted_python_reference(test_file, _PYTEST_PASS)
    reference["outcomes"][0]["outcome"][
        runner._BASE_LEFTOVER_REFERENCE_MARK_KEY
    ] = runner._BASE_LEFTOVER_MODE
    parameters = {"accepted_declared_verification_reference": reference}

    accepted, judged = runner._accepted_predecessor_outcomes(
        parameters,
        language="python",
        parser_kind="pytest",
        cumulative_test_files=(test_file,),
    )
    assert set(accepted) == {test_file}
    assert judged == frozenset({test_file})

    reference["outcomes"][0]["outcome"]["schema"] = (
        "crucible.deepswe.dev-verify-outcome.v5"
    )
    with pytest.raises(ValueError, match="unsupported.*schema"):
        runner._accepted_predecessor_outcomes(
            parameters,
            language="python",
            parser_kind="pytest",
            cumulative_test_files=(test_file,),
        )


def test_the_repair_roster_refuses_an_accepted_outcome_of_the_previous_schema():
    test_file = "tests/test_declared.py"
    reference = _accepted_python_reference(
        test_file, _PYTEST_FAILURE, returncode=1,
    )
    candidate = _parse("python", _PYTEST_PASS)
    values = {
        "tests_passed": 1.0,
        "tests_failed": 0.0,
        "tests_errored": 0.0,
        "dev_verify_tests_run": 1.0,
        "dev_verify_structurally_valid": 1.0,
        "dev_verify_declared_test_files_required": 1.0,
        "dev_verify_declared_test_files_executed": 1.0,
        "dev_verify_declared_test_files_passed": 0.0,
        "dev_verify_declared_test_files_failed": 1.0,
        "dev_verify_declared_test_files_structural_failures": 0.0,
    }

    def roster(declared_reference: dict) -> dict | None:
        return runner._repair_failure_set_payload(
            effective_rc=1,
            values=values,
            candidate=candidate,
            command="python -m pytest -q",
            declared_reference=declared_reference,
        )

    current = roster(reference)
    assert current is not None
    failure_set = parse_repair_failure_set(current)
    assert len(failure_set.failures) == 1
    assert failure_set.failures[0].failure_id.endswith(
        '"tests/test_api.py::test_contract"]'
    )

    reference["outcomes"][0]["outcome"]["schema"] = (
        "crucible.deepswe.dev-verify-outcome.v5"
    )
    assert roster(reference) is None


# ---------- the go-json parent of a failing sub-test ----------
# Made-up package paths (they hold "/") and tests.


@pytest.mark.parametrize(
    ("failure_id", "parent"),
    [
        pytest.param("example.test/kit/alpha::TestOne", None, id="top_level"),
        pytest.param(
            "example.test/kit/alpha::TestOne/Case_A",
            "example.test/kit/alpha::TestOne",
            id="sub_test",
        ),
        pytest.param(
            "example.test/kit/alpha::TestOne/Case_A/Inner",
            "example.test/kit/alpha::TestOne",
            id="nested_sub_test",
        ),
        pytest.param(
            "example.test/kit/alpha::TestOne/a/b",
            "example.test/kit/alpha::TestOne",
            id="sub_test_name_with_a_slash",
        ),
        pytest.param(
            "example.test/kit/alpha::TestOne/x::y",
            "example.test/kit/alpha::TestOne",
            id="sub_test_name_with_the_package_separator",
        ),
        pytest.param("example.test/kit/alpha/TestOne/Case_A", None, id="no_separator"),
        pytest.param("::TestOne/Case_A", None, id="empty_package"),
        pytest.param("example.test/kit/alpha::", None, id="empty_test"),
        pytest.param("example.test/kit/alpha::TestOne/", None, id="empty_sub_test"),
        pytest.param(
            "example.test/kit/alpha::Test-One/Case_A", None, id="not_an_identifier",
        ),
    ],
)
def test_go_json_failure_parent(failure_id, parent):
    assert outcome.go_json_failure_parent(failure_id) == parent


def test_failure_parents_only_for_go_json():
    ids = [
        "example.test/kit/alpha::TestOne",
        "example.test/kit/alpha::TestOne/Case_A",
    ]
    assert outcome.failure_parents("go-json", ids) == [
        None, "example.test/kit/alpha::TestOne",
    ]
    for kind in ("pytest", "jest", "cargo"):
        assert outcome.failure_parents(kind, ids) is None
