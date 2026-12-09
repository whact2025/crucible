# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Decisions of the shipping gate's narrow flaky replay (no I/O)."""

from __future__ import annotations

import ast
import dataclasses
import json
from pathlib import Path

import pytest

from crucible.common.runners.flaky_replay import (
    FLAKY_BASE_EVIDENCE_VALUE,
    FLAKY_BASE_PLAYS_PER_ID,
    base_identity_key,
    record_payload,
)
from crucible.products.deepswe.runners.dev_verify_outcome import (
    parse_test_outcome,
)
from crucible.workflows import _flaky_gate_replay as fgr
from crucible.workflows._build_verify import BuildVerifyOutcome

from tests._flaky_replay_fixtures import (
    DEV_RUNNER,
    FLAKY_ID,
    OTHER_ID,
    evidence_record,
    evidence_result,
    green_outcome,
    identity,
    red_outcome,
    runner_result,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CANDIDATE = (b"diff --git a/src/widget.js b/src/widget.js\n", ("src/widget.js",), "1" * 40)
_KEY = "sha256:" + "c" * 64


def _earlier(outcome: BuildVerifyOutcome | None = None, key: str | None = _KEY):
    return fgr.GatePlay("final", _CANDIDATE, key, outcome or green_outcome())


def _checkout(root: Path, files: dict[str, str | bytes]) -> Path:
    """A made-up checkout: a ``.git`` entry at its root and ``files``."""

    (root / ".git").mkdir(parents=True, exist_ok=True)
    for relative, data in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(data, bytes):
            path.write_bytes(data)
        else:
            path.write_text(data, encoding="utf-8")
    return root


def _reader(root: Path):
    """The tier's one reader of a checkout, as the tier hands it in."""

    from crucible.workflows import tier as tier_mod

    return tier_mod._flaky_checkout_reader(str(root))


def _select(failing=None, *, earlier=None, key=_KEY, runner=DEV_RUNNER,
            breach_paths_present=False):
    return fgr.select_replay_ids(
        failing=failing or red_outcome(),
        earlier=_earlier() if earlier is None else earlier,
        current_key=key,
        runner=runner,
        breach_paths_present=breach_paths_present,
    )


# ----------------------------------------------------------------------
# The switch
# ----------------------------------------------------------------------


def test_the_switch_ships_off():
    assert fgr.FLAKY_GATE_REPLAY_ENABLED is False


def test_the_module_performs_no_io():
    """Decisions only: no subprocess, file, network or environment use."""

    tree = ast.parse(
        (_REPO_ROOT / "workflows" / "_flaky_gate_replay.py").read_text(
            encoding="utf-8",
        )
    )
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            imported.add((node.module or "").split(".")[0])
    assert not imported & {
        "os", "subprocess", "socket", "shutil", "pathlib", "io", "tempfile",
    }
    called = {
        node.func.id for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "open" not in called


# ----------------------------------------------------------------------
# Eligibility of a red play
# ----------------------------------------------------------------------


def test_a_comparable_regression_on_the_earlier_bytes_is_eligible():
    assert _select() == ((FLAKY_ID,), "eligible")


def test_up_to_three_ids_are_eligible():
    ids = (FLAKY_ID, OTHER_ID, "test/third.test.js::third")
    assert _select(red_outcome(ids)) == (ids, "eligible")


def _with_payload(outcome: BuildVerifyOutcome, payload: dict) -> BuildVerifyOutcome:
    result = outcome.dev_verify
    return dataclasses.replace(
        outcome,
        dev_verify=dataclasses.replace(
            result,
            raw_output=json.dumps({"values": result.values, **payload}).encode(),
        ),
    )


@pytest.mark.parametrize(
    ("failing", "kwargs", "reason"),
    [
        (red_outcome(dev_verify_worsened_failures=1.0), {}, "worsened_failure"),
        (
            red_outcome((FLAKY_ID, OTHER_ID, "t/a.js::a", "t/b.js::b")),
            {},
            "over_cap",
        ),
        (
            _with_payload(red_outcome(), {"failing_test_ids": ["x" * 297 + "..."]}),
            {},
            "ids_incomplete",
        ),
        (red_outcome(tests_failed=2.0), {}, "ids_incomplete"),
        (
            _with_payload(red_outcome(), {"failing_test_ids": [FLAKY_ID, OTHER_ID]}),
            {},
            "ids_incomplete",
        ),
        (
            _with_payload(red_outcome(), {"failing_test_ids": [FLAKY_ID, FLAKY_ID]}),
            {},
            "ids_incomplete",
        ),
        # The raw list is longer than the new failures although bounding
        # drops the entry that is not text: the list is not the failure set.
        (
            _with_payload(red_outcome(), {"failing_test_ids": [FLAKY_ID, 5]}),
            {},
            "ids_incomplete",
        ),
        (
            red_outcome(dev_verify_candidate_process_returncode=125.0),
            {},
            "not_a_comparable_regression",
        ),
        (
            red_outcome(dev_verify_candidate_incomparable=1.0),
            {},
            "not_a_comparable_regression",
        ),
        (
            red_outcome(dev_verify_declared_test_files_failed=1.0),
            {},
            "other_check_failed",
        ),
        (
            red_outcome(dev_verify_infrastructure_unavailable=1.0),
            {},
            "other_check_failed",
        ),
        (
            red_outcome(dev_verify_container_unavailable=1.0),
            {},
            "other_check_failed",
        ),
        (
            red_outcome(dev_verify_go_added_tests_missing=1.0),
            {},
            "other_check_failed",
        ),
        (
            red_outcome(dev_verify_build_setting_runs=2.0),
            {},
            "plan_build_settings",
        ),
        (
            red_outcome(dev_verify_tests_run=39.0),
            {},
            "test_set_differs",
        ),
        (red_outcome(tests_skipped=3.0), {}, "test_set_differs"),
        (red_outcome(), {"key": "sha256:" + "d" * 64}, "command_differs"),
        (red_outcome(), {"key": None}, "command_differs"),
        (red_outcome(), {"runner": "crucible.common.runners.polyglot"}, "unsupported_runner"),
        (red_outcome(), {"breach_paths_present": True}, "breach_restored_existing_file"),
        (red_outcome(classification="verify_failed"), {}, "not_a_comparable_regression"),
        (red_outcome(classification="dev_verify_unavailable"), {}, "not_a_comparable_regression"),
        (red_outcome(returncode=2), {}, "not_a_comparable_regression"),
        (
            dataclasses.replace(
                red_outcome(),
                dev_verify=dataclasses.replace(
                    red_outcome().dev_verify, raw_output=b"not json",
                ),
            ),
            {},
            "ids_incomplete",
        ),
    ],
)
def test_an_ineligible_red_play_names_why(failing, kwargs, reason):
    assert _select(failing, **kwargs) == ((), reason)


@pytest.mark.parametrize(
    ("earlier", "reason"),
    [
        (
            fgr.GatePlay(
                "final", _CANDIDATE, _KEY,
                BuildVerifyOutcome(
                    "success_skipped_by_policy", build=None, verify=None,
                ),
            ),
            "no_earlier_pass",
        ),
        (
            fgr.GatePlay(
                "final", _CANDIDATE, _KEY,
                BuildVerifyOutcome("success", build=None, verify=None),
            ),
            "no_earlier_pass",
        ),
        (_earlier(green_outcome(dev_verify_new_failures=1.0)), "earlier_not_clean"),
        (_earlier(green_outcome(dev_verify_structurally_valid=0.0)), "earlier_not_clean"),
        (_earlier(green_outcome(dev_verify_tests_run=41.0)), "test_set_differs"),
    ],
)
def test_an_earlier_play_that_proves_nothing_makes_it_ineligible(earlier, reason):
    assert _select(earlier=earlier) == ((), reason)


def test_no_earlier_play_is_ineligible():
    assert fgr.select_replay_ids(
        failing=red_outcome(),
        earlier=None,
        current_key=_KEY,
        runner=DEV_RUNNER,
        breach_paths_present=False,
    ) == ((), "no_earlier_pass")


def test_an_id_altered_by_bounding_is_ineligible_or_unfound():
    """Control characters are stripped by the bound: the id then differs
    from the parser's, and the count check or the base fails closed."""

    altered = _with_payload(
        red_outcome(), {"failing_test_ids": ["test/w.test.js::a\x07b"]},
    )
    ids, reason = _select(altered)
    assert reason == "eligible" and ids == ("test/w.test.js::ab",)
    record = evidence_record(ids, (10,), found=())
    tolerated, _entries, why = fgr.judge(
        ids=ids, budgets=(10,), assumed_key=None,
        evidence_result=evidence_result(record),
        evidence=fgr.FlakyEvidenceRecord(),
        replay=green_outcome(), failing=altered, earlier=_earlier(),
    )
    assert (tolerated, why) == (False, "no_base_evidence")


def test_selection_never_raises():
    broken = BuildVerifyOutcome(
        "dev_verify_failed", build=None, verify=None, dev_verify=object(),
    )
    assert _select(broken) == ((), "ids_incomplete")


# ----------------------------------------------------------------------
# Test files the run changed
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("test_id", "changed"),
    [
        ("test/widget.test.js::renders", ("test/widget.test.js",)),
        # The test tool prints the path relative to a package directory.
        ("widget.test.js::renders", ("packages/ui/widget.test.js",)),
        ("packages/ui/widget.test.js::renders", ("widget.test.js",)),
        # A package-style id names the directory of a changed test file.
        ("example.com/mod/store::TestPut", ("store/put_test.go",)),
        # A bare harness or module id holds a changed file's stem.
        ("integration::cache::evicts", ("tests/cache.rs",)),
        ("cache_suite", ("tests/cache_suite.rs",)),
    ],
)
def test_an_id_whose_test_the_run_changed_is_refused(test_id, changed):
    assert fgr.changed_path_reason((test_id,), changed) == (
        "test_file_in_run_changes"
    )


def test_an_id_unrelated_to_every_changed_path_passes(tmp_path):
    root = _checkout(tmp_path, {
        "test/widget.test.js": "it('renders', () => {});\n",
        "src/widget.js": "export const widget = 1;\n",
        "src/lib/format.js": "export const format = 1;\n",
        "README.md": "A widget.\n",
    })
    assert fgr.changed_path_reason(
        ("test/widget.test.js::renders",),
        ("src/widget.js", "src/lib/format.js", "README.md"),
        reader=_reader(root),
    ) is None


# Ids in the shapes the runner's parsers emit: a Cargo harness label
# "<kind>@<binary>" or "doc-tests <crate>" before "::", and titles with no
# file part at all ("suite > title", "module: name", a bare title).
@pytest.mark.parametrize(
    ("test_id", "changed"),
    [
        ("tests/store.rs@store::put_roundtrip", ("tests/store.rs",)),
        ("tests/store.rs@store::put_roundtrip", ("crates/kv/tests/store.rs",)),
        ("unittests src/lib.rs@kv::store::tests::put", ("src/store.rs",)),
        (
            "unittests src/lib.rs@kv::store::tests::put",
            ("crates/kv/src/store/mod.rs",),
        ),
        ("unittests src/main.rs::cli::tests::parses", ("src/cli.rs",)),
        ("doc-tests kv::src/store.rs - store::put (line 12)", ("src/store.rs",)),
        ("doc-tests kv::src/store.rs - store::put (line 12)", ("src/lib.rs",)),
        ("harness[0]::store::put", ("lib/store.rs",)),
        ("Encoder > handles 1.5 values", ("test/encoder.js",)),
        ("Encoder > handles values", ("test/encoder.js",)),
        ("Encoder > handles values", ("lib/encoder.js",)),
        ("encoding: round trip", ("tests/encoding.js",)),
        ("renders a/b.c title", ("src/__tests__/widget.js",)),
        ("renders the widget", ("src/widget.spec.ts",)),
    ],
)
def test_a_parser_shaped_id_whose_test_the_run_changed_is_refused(
    test_id, changed,
):
    assert fgr.changed_path_reason((test_id,), changed) == (
        "test_file_in_run_changes"
    )


@pytest.mark.parametrize(
    ("test_id", "changed", "content"),
    [
        # An integration target's id refuses every changed .rs path under
        # its kind's first directory (its module files live there), so the
        # unrelated change here is outside "tests/".
        (
            "tests/store.rs@store::put_roundtrip",
            ("src/other.rs", "README.md"),
            None,
        ),
        # The path rules let the next two through; their leaf title "put"
        # is below the content rule's minimum.
        (
            "unittests src/lib.rs@kv::store::tests::put",
            ("tests/other.rs", "docs/guide.md"),
            "test_title_too_short",
        ),
        # A doc-test may be included from any text file, so the unrelated
        # change here has a source extension.
        (
            "doc-tests kv::src/store.rs - store::put (line 12)",
            ("tests/other.rs", "scripts/gen.py"),
            "test_title_too_short",
        ),
        ("Encoder > handles values", ("lib/format.js", "README.md"), None),
        ("encoding: round trip", ("src/format.js",), None),
    ],
)
def test_a_parser_shaped_id_unrelated_to_every_changed_path_passes(
    test_id, changed, content, tmp_path,
):
    files = {path: "unrelated\n" for path in changed}
    target = fgr._content_target(fgr._id_scope(test_id), test_id)
    if target is not None:
        named, leaf = target
        files[named] = f"fn {leaf}() {{}}\n"
    assert fgr.changed_path_reason(
        (test_id,), changed, reader=_reader(_checkout(tmp_path, files)),
    ) == content


# Ids built by the runner's own parser from made-up suite output, so the
# shapes below cannot drift from what a red play really reports.

_PYTEST = (
    "============================= test session starts =============================\n"
    "collected 3 items\n\n"
    "tests/test_store.py F..                                                 [100%]\n\n"
    "=========================== short test summary info ===========================\n"
    "FAILED tests/test_store.py::test_put - AssertionError: boom\n"
    "========================= 1 failed, 2 passed in 0.10s =========================\n"
)
_PYTEST_ERROR = (
    "============================= test session starts =============================\n"
    "collected 2 items / 1 error\n\n"
    "=========================== short test summary info ===========================\n"
    "ERROR tests/test_store.py - ImportError: boom\n"
    "==================== 2 passed, 1 error in 0.10s ====================\n"
)
_PYTEST_DOCTEST = (
    "============================= test session starts =============================\n"
    "collected 3 items\n\n"
    "=========================== short test summary info ===========================\n"
    "FAILED src/kv/store.py::kv.store.put\n"
    "========================= 1 failed, 2 passed in 0.10s =========================\n"
)


def _cargo(label: str, test: str) -> tuple[str, str]:
    stdout = (
        "\nrunning 2 tests\n"
        f"test {test} ... FAILED\n"
        "test other ... ok\n\n"
        "failures:\n\n"
        f"---- {test} stdout ----\nboom\n\n"
        f"failures:\n    {test}\n\n"
        "test result: FAILED. 1 passed; 1 failed; 0 ignored; 0 measured; "
        "0 filtered out; finished in 0.00s\n"
    )
    return stdout, f"{label}\n" if label else ""


def _go(package: str, test: str) -> str:
    events = [
        {"Action": "run", "Package": package, "Test": test},
        {"Action": "output", "Package": package, "Test": test, "Output": "boom\n"},
        {"Action": "fail", "Package": package, "Test": test},
        {"Action": "run", "Package": package, "Test": "TestOther"},
        {"Action": "pass", "Package": package, "Test": "TestOther"},
    ]
    return "".join(json.dumps(event) + "\n" for event in events)


def _jest(file_line: str) -> str:
    return (
        f"{file_line}\n"
        "  Widget\n"
        "    x renders (5 ms)\n\n"
        "  ● Widget › renders\n\n"
        "    expect(received).toBe(expected)\n\n"
        "Test Suites: 1 failed, 1 total\n"
        "Tests:       1 failed, 2 passed, 3 total\n"
    )


_VITEST = (
    " FAIL  test/widget.test.ts > Widget > renders\n"
    "AssertionError: boom\n"
    "      Tests  1 failed | 2 passed (3)\n"
)


def _mocha(suite: str, title: str) -> str:
    return (
        f"\n  {suite}\n"
        f"    1) {title}\n"
        "    ok other\n\n\n"
        "  1 passing (5ms)\n"
        "  1 failing\n\n"
        f"  1) {suite}\n"
        f"       {title}:\n"
        "     Error: boom\n"
        "      at x\n"
    )


def _node_tap(location: str | None, suite: str = "Widget") -> str:
    where = f"  location: '{location}:3:1'\n" if location else ""
    return (
        "TAP version 13\n"
        f"# Subtest: {suite}\n"
        "    # Subtest: renders\n"
        "    not ok 1 - renders\n"
        "      ---\n"
        "      type: 'test'\n"
        f"    {where}"
        "      ...\n"
        "    ok 2 - other\n"
        "      ---\n"
        "      type: 'test'\n"
        "      ...\n"
        f"not ok 1 - {suite}\n"
        "  ---\n"
        "  type: 'suite'\n"
        "  ...\n"
        "# tests 2\n# suites 1\n# pass 1\n# fail 1\n"
    )


def _ava(failing: str, passing: str) -> str:
    return (
        "TAP version 13\n"
        f"not ok 1 - {failing}\n"
        "  ---\n  message: boom\n  ...\n"
        f"ok 2 - {passing}\n"
        "1..2\n# tests 2\n# pass 1\n# fail 1\n"
    )


_AVA = _ava("widget › renders", "widget › other")


def _lib0(module: str) -> str:
    return (
        f"[1/2] {module}: insert\n"
        "  X boom\n"
        "Failure: insert\n"
        f"[2/2] {module}: delete\n"
        "Success: delete\n"
        "> 1 test failed\n"
    )


_LIB0 = _lib0("map")
_HASH = "1a2b3c4d5e6f7a8b"

# (shape, (language, command, parser hint, stdout, stderr), the id the
#  parser emits, a changed path that must refuse it, changed paths unrelated
#  to it)
_PARSED_SHAPES = [
    (
        "pytest",
        ("python", "pytest", "pytest", _PYTEST, ""),
        "tests/test_store.py::test_put",
        "tests/test_store.py",
        ("src/kv/store.py", "README.md"),
    ),
    (
        "pytest_error",
        ("python", "pytest", "pytest", _PYTEST_ERROR, ""),
        "tests/test_store.py",
        "tests/test_store.py",
        ("src/kv/codec.py", "README.md"),
    ),
    (
        "pytest_doctest",
        ("python", "pytest", "pytest", _PYTEST_DOCTEST, ""),
        "src/kv/store.py::kv.store.put",
        "src/kv/store.py",
        ("src/kv/codec.py", "README.md"),
    ),
    (
        "cargo_integration",
        ("rust", "cargo test", None, *_cargo(
            f"     Running tests/store.rs (target/debug/deps/store-{_HASH})",
            "put",
        )),
        "tests/store.rs@store::put",
        "tests/store.rs",
        ("src/other.rs", "README.md"),
    ),
    (
        "cargo_integration_module",
        ("rust", "cargo test", None, *_cargo(
            f"     Running tests/store.rs (target/debug/deps/store-{_HASH})",
            "cases::put",
        )),
        "tests/store.rs@store::cases::put",
        "tests/store/cases.rs",
        ("src/other.rs", "README.md"),
    ),
    (
        "cargo_unittests",
        ("rust", "cargo test", None, *_cargo(
            f"     Running unittests src/lib.rs (target/debug/deps/kv-{_HASH})",
            "store::tests::put",
        )),
        "unittests src/lib.rs@kv::store::tests::put",
        "src/store.rs",
        ("tests/other.rs", "README.md"),
    ),
    (
        "cargo_doc_tests",
        ("rust", "cargo test", None, *_cargo(
            "   Doc-tests kv", "src/store.rs - store::put (line 12)",
        )),
        "doc-tests kv::src/store.rs - store::put (line 12)",
        "src/store.rs",
        ("tests/other.rs", "scripts/gen.py"),
    ),
    (
        # A doc-test included from a text document lives in that document,
        # although the harness names the Rust file that includes it.
        "cargo_doc_tests_included_document",
        ("rust", "cargo test", None, *_cargo(
            "   Doc-tests kv", "src/lib.rs - (line 1)",
        )),
        "doc-tests kv::src/lib.rs - (line 1)",
        "README.md",
        ("tests/other.rs", "scripts/gen.py"),
    ),
    (
        "cargo_harness_n",
        ("rust", "cargo test", None, *_cargo("", "put")),
        "harness[0]::put",
        "tests/store.rs",
        ("README.md", "docs/guide.md"),
    ),
    (
        "cargo_legacy_integration",
        ("rust", "cargo test", None, *_cargo(
            f"     Running target/debug/deps/store-{_HASH}", "put",
        )),
        f"target/debug/deps/store-{_HASH}::put",
        "tests/store.rs",
        ("README.md", "docs/guide.md"),
    ),
    (
        "cargo_legacy_unit",
        ("rust", "cargo test", None, *_cargo(
            f"     Running target/debug/deps/kv-{_HASH}", "store::tests::put",
        )),
        f"target/debug/deps/kv-{_HASH}::store::tests::put",
        "src/store.rs",
        ("README.md", "docs/guide.md"),
    ),
    (
        "go_sub_package",
        ("go", "go test -json ./...", None,
         _go("example.com/kv/store", "TestPut"), ""),
        "example.com/kv/store::TestPut",
        "store/put_test.go",
        ("cmd/tool/main.go", "README.md"),
    ),
    (
        "go_root_package",
        ("go", "go test -json ./...", None, _go("example.com/kv", "TestPut"), ""),
        "example.com/kv::TestPut",
        "put_test.go",
        ("cmd/tool/main.go", "README.md"),
    ),
    (
        "go_root_package_major_version",
        ("go", "go test -json ./...", None,
         _go("example.com/kv/v2", "TestPut"), ""),
        "example.com/kv/v2::TestPut",
        "put_test.go",
        ("cmd/tool/main.go", "README.md"),
    ),
    (
        # A module path whose last element ends in ".go" names no file.
        "go_module_path_with_source_extension",
        ("go", "go test -json ./...", None,
         _go("example.com/redis.go", "TestPut"), ""),
        "example.com/redis.go::TestPut",
        "conn_test.go",
        ("cmd/tool/main.go", "README.md"),
    ),
    (
        "jest",
        ("javascript", "npx jest", "jest", _jest("FAIL test/widget.test.js"), ""),
        "test/widget.test.js::Widget › renders",
        "test/widget.test.js",
        ("src/widget.js", "README.md"),
    ),
    (
        "jest_display_name",
        ("javascript", "npx jest", "jest",
         _jest("FAIL ui test/widget.test.js"), ""),
        "ui test/widget.test.js::Widget › renders",
        "test/widget.test.js",
        ("src/widget.js", "README.md"),
    ),
    (
        "jest_display_name_path_with_space",
        ("javascript", "npx jest", "jest",
         _jest("FAIL ui test/my widget.test.js"), ""),
        "ui test/my widget.test.js::Widget › renders",
        "test/my widget.test.js",
        ("src/widget.js", "README.md"),
    ),
    (
        "jest_bare_title",
        ("javascript", "npx jest", "jest", _jest(""), ""),
        "Widget › renders",
        "test/widget.test.js",
        ("src/format.js", "README.md"),
    ),
    (
        "vitest",
        ("javascript", "npx vitest run", "vitest", _VITEST, ""),
        "test/widget.test.ts > Widget > renders",
        "test/widget.test.ts",
        ("src/format.ts", "README.md"),
    ),
    (
        "mocha",
        ("javascript", "npx mocha", "mocha", _mocha("Encoder", "handles values"), ""),
        "Encoder > handles values",
        "test/encoder.js",
        ("lib/format.js", "README.md"),
    ),
    (
        "mocha_suite_with_separator_and_dot",
        ("javascript", "npx mocha", "mocha", _mocha("Buffer.from::copy", "works"), ""),
        "Buffer.from::copy > works",
        "test/buffer.js",
        ("lib/format.js", "README.md"),
    ),
    (
        # A suite title with a path-like head before "::" names no file.
        "mocha_suite_with_path_head",
        ("javascript", "npx mocha", "mocha",
         _mocha("lib/encoder::encode", "works"), ""),
        "lib/encoder::encode > works",
        # Its stem is not in the id: only the rules for ids that name no
        # file refuse it.
        "test/codec.js",
        ("lib/format.js", "README.md"),
    ),
    (
        # A suite title with a file-like head before "::": it may name a
        # file, but a changed test file whose stem is in the id refuses it.
        "mocha_suite_with_file_head",
        ("javascript", "npx mocha", "mocha",
         _mocha("parser.js::tokenize", "works"), ""),
        "parser.js::tokenize > works",
        "test/parser.test.js",
        ("lib/format.js", "README.md"),
    ),
    (
        # A suite title whose head names a product file, not a test file:
        # it names no file, so a changed test-looking file refuses it even
        # when that file's stem is not in the id.
        "mocha_suite_with_product_file_head",
        ("javascript", "npx mocha", "mocha",
         _mocha("lib/config.js::load", "works"), ""),
        "lib/config.js::load > works",
        "test/loader.spec.js",
        ("lib/format.js", "README.md"),
    ),
    (
        "node_test_with_location",
        ("javascript", "node --test", "node-tap",
         _node_tap("/app/test/widget.test.js"), ""),
        "test/widget.test.js::Widget > renders",
        "test/widget.test.js",
        ("src/widget.js", "README.md"),
    ),
    (
        "node_test_without_location",
        ("javascript", "node --test", "node-tap", _node_tap(None), ""),
        "Widget > renders",
        "test/widget.test.js",
        ("src/format.js", "README.md"),
    ),
    (
        "node_test_without_location_suite_with_product_file_head",
        ("javascript", "node --test", "node-tap",
         _node_tap(None, suite="lib/config.js::load"), ""),
        "lib/config.js::load > renders",
        "test/loader.test.js",
        ("src/format.js", "README.md"),
    ),
    (
        "ava",
        ("javascript", "npx ava --tap", "ava-tap", _AVA, ""),
        "widget › renders",
        "test/widget.js",
        ("src/format.js", "README.md"),
    ),
    (
        # A single test file prints titles without a file prefix.
        "ava_single_file_title_with_product_file_head",
        ("javascript", "npx ava --tap", "ava-tap",
         _ava("lib/router.js::match", "lib/router.js::other"), ""),
        "lib/router.js::match",
        "test/routes.js",
        ("src/format.js", "README.md"),
    ),
    (
        "lib0",
        ("javascript", "npm test", "lib0", _LIB0, ""),
        "map: insert",
        "tests/map.tests.js",
        ("src/format.js", "README.md"),
    ),
    (
        "lib0_module_with_product_file_head",
        ("javascript", "npm test", "lib0", _lib0("lib/map.js::x"), ""),
        "lib/map.js::x: insert",
        "tests/y.tests.js",
        ("src/format.js", "README.md"),
    ),
]


def _parsed_failure(suite) -> tuple[str, str]:
    """The one failing id the real parser emits, and the parser's kind."""

    language, command, hint, stdout, stderr = suite
    outcome = parse_test_outcome(
        language=language,
        command=command,
        actual_returncode=1,
        stdout=stdout,
        stderr=stderr,
        parser_hint=hint,
    )
    assert outcome.structurally_valid, outcome.structural_error
    (failure,) = outcome.failures
    return failure[0], outcome.parser_kind


def _parsed_id(suite) -> str:
    return _parsed_failure(suite)[0]


def _outcome_parser_kinds() -> set[str]:
    """The kinds ``parse_test_outcome`` dispatches to, read from its source."""

    source = (
        _REPO_ROOT / "products/deepswe/runners/dev_verify_outcome.py"
    ).read_text(encoding="utf-8")
    function = next(
        node for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
        and node.name == "parse_test_outcome"
    )
    (parsers,) = [
        node.value for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and [getattr(target, "id", None) for target in node.targets]
        == ["parsers"]
    ]
    assert isinstance(parsers, ast.Dict)
    return {ast.literal_eval(key) for key in parsers.keys}


def test_the_parsed_shapes_cover_every_parser_kind_and_recognised_shape():
    """Every runner kind the outcome parser supports, and every id shape the
    changed-path rule recognises, has a parsed case with one refused and one
    unrelated changed path (the two tests above)."""

    kinds = set()
    shapes = set()
    for _name, suite, emitted, _refusing, _unrelated in _PARSED_SHAPES:
        test_id, kind = _parsed_failure(suite)
        assert test_id == emitted
        kinds.add(kind)
        shapes.add(fgr._id_scope(test_id).shape)
    assert kinds == _outcome_parser_kinds()
    assert len(kinds) == 9
    assert shapes == set(fgr.RECOGNISED_ID_SHAPES)
    assert "unrecognised" not in fgr.RECOGNISED_ID_SHAPES


# Ids of shapes the rule does not positively recognise, and ids that could
# live in a changed test-looking file although their shape is recognised.
_UNKNOWN_SHAPE_IDS = [
    "",
    "   ",
    "!!!",
    "#$%::^&*",
    "a::::b",
    "a:::b",
    "::renders",
    "test/widget.test.js::",
    "test/widget.test.js:: ::renders",
    "x\ty::renders",
    "line\nbreak::renders",
    "C:\\work\\widget.test.js::renders",
    "test/../widget.test.js::renders",
    "test//widget.test.js::renders",
    "ui test/my widget.test.js::Widget › renders",
    "renders the output of widget.test.js",
    "src/app.js::loads widget.test.js fixtures",
    "Widget::renders::with::many::separators",
    "@scope/pkg::Widget > renders",
]
# The ids above whose shape is not recognised at all: refused beside any
# changed path, test-looking or not.
_UNRECOGNISED_IDS = _UNKNOWN_SHAPE_IDS[:14]


@pytest.mark.parametrize("test_id", _UNKNOWN_SHAPE_IDS)
def test_an_id_of_unknown_shape_beside_a_changed_test_file_is_refused(test_id):
    assert fgr.changed_path_reason(
        (test_id,), ("test/widget.test.js",),
    ) == "test_file_in_run_changes"


@pytest.mark.parametrize("test_id", _UNRECOGNISED_IDS)
def test_an_unrecognised_id_shape_is_refused_by_default(test_id):
    assert fgr._id_scope(test_id).shape == "unrecognised"
    assert fgr.changed_path_reason(
        (test_id,), ("docs/guide.md",),
    ) == "test_file_in_run_changes"


@pytest.mark.parametrize(
    ("test_id", "changed"),
    [
        ("example.com/redis.go::TestPut", "put_test.go"),
        ("lib/encoder::encode > works", "test/encoder.js"),
        ("parser.js::tokenize > works", "test/parser.test.js"),
        ("ui test/my widget.test.js::Widget › renders", "test/my widget.test.js"),
    ],
)
def test_the_shapes_the_second_recheck_named_are_refused(test_id, changed):
    assert fgr.changed_path_reason((test_id,), (changed,)) == (
        "test_file_in_run_changes"
    )


def test_a_changed_go_test_file_refuses_every_id():
    for test_id in (
        "example.com/redis.go::TestPut",
        "test/widget.test.js::Widget › renders",
        "tests/test_store.py::test_put",
    ):
        assert fgr.changed_path_reason(
            (test_id,), ("internal/conn_test.go",),
        ) == "test_file_in_run_changes"


# A head before "::" ending in a source extension names a file only when
# that file looks like a test file; otherwise it is a title (a suite, a
# module key) and a changed test-looking file refuses it whatever its stem.
@pytest.mark.parametrize(
    ("test_id", "changed"),
    [
        ("lib/config.js::load > works", "test/loader.spec.js"),
        ("lib/config.js::load > works", "test/loader.test.js"),
        ("config.js::load > works", "test/loader.js"),
        ("my lib/a b.js::x > works", "test/loader.js"),
        ("lib/router.js::match", "test/routes.js"),
        ("lib/map.js::x: insert", "tests/y.tests.js"),
    ],
)
def test_a_title_whose_head_names_a_product_file_is_refused(test_id, changed):
    assert fgr._id_scope(test_id).names_file is False
    assert fgr.changed_path_reason((test_id,), (changed,)) == (
        "test_file_in_run_changes"
    )


# A Cargo doc-test may be included from any text document
# ("#![doc = include_str!(...)]"), which then holds the test.
@pytest.mark.parametrize(
    "test_id",
    [
        "doc-tests kv::src/lib.rs - (line 1)",
        "doc-tests kv::src/store.rs - store::put (line 12)",
        "doc-tests kv::guide - (line 1)",
    ],
)
@pytest.mark.parametrize("changed", ["README.md", "docs/intro.txt", "notes"])
def test_a_doc_test_beside_a_changed_document_is_refused(test_id, changed):
    assert fgr.changed_path_reason((test_id,), (changed,)) == (
        "test_file_in_run_changes"
    )


def test_a_doc_test_rule_leaves_other_cargo_ids_alone():
    # The path rules let them through; an id that names a file then needs
    # the content rule's reader, which is not handed in here.
    for test_id, answer in (
        ("tests/store.rs@store::put", "content_reader_missing"),
        ("unittests src/lib.rs@kv::store::tests::put", "content_reader_missing"),
        ("harness[0]::put", None),
    ):
        assert fgr.changed_path_reason(
            (test_id,), ("docs/intro.txt",),
        ) == answer


def test_a_title_only_id_beside_a_changed_spec_file_is_refused():
    """The word spec alone makes a changed path test-looking."""

    assert fgr.changed_path_reason(
        ("Widget > renders",), ("src/loader.spec.ts",),
    ) == "test_file_in_run_changes"


def test_a_changed_path_that_is_a_suffix_of_the_ids_path_refuses_it():
    """The changed path is a "/"-boundary suffix of the id's path (the test
    tool printed a longer path); the changed path is not test-looking, so
    only the suffix rule can refuse it."""

    assert fgr.changed_path_reason(
        ("/work/tests/kv/store.py::test_put",), ("kv/store.py",),
    ) == "test_file_in_run_changes"


@pytest.mark.parametrize(
    "test_id",
    [
        "test/unit/widget.test.js::Widget > renders",
        "test/widget.test.js::Widget › renders",
    ],
)
def test_a_run_that_changed_product_files_and_added_other_tests_stays_eligible(
    test_id, tmp_path,
):
    """The shape that stopped a real run: a test file with a location, the
    run having changed only product files and added test files elsewhere
    whose stems are not in the id."""

    changed = (
        "src/widget.js",
        "src/format/number.js",
        "lib/codec.js",
        "package.json",
        "test/unit/codec.test.js",
        "test/integration/number.spec.js",
        "test/fixtures/sample.json",
    )
    root = _checkout(tmp_path, {
        test_id.partition("::")[0]: (
            "describe('Widget', () => {\n  it('renders', () => {});\n});\n"
        ),
        **{path: "{}\n" for path in changed},
    })
    assert fgr._id_scope(test_id).names_file is True
    assert fgr.changed_path_reason(
        (test_id,), changed, reader=_reader(root),
    ) is None


@pytest.mark.parametrize(
    ("suite", "emitted", "refusing"),
    [shape[1:4] for shape in _PARSED_SHAPES],
    ids=[shape[0] for shape in _PARSED_SHAPES],
)
def test_a_parsed_id_whose_test_the_run_changed_is_refused(
    suite, emitted, refusing,
):
    test_id = _parsed_id(suite)
    assert test_id == emitted
    assert fgr.changed_path_reason((test_id,), (refusing,)) == (
        "test_file_in_run_changes"
    )


# Parsed shapes that name a file whose leaf title the content rule refuses:
# libtest's "put" is below the minimum length, and a doc-test without an
# item yields no leaf.  The path rules let each of them through.
_PARSED_CONTENT_REFUSED = {
    "cargo_integration": "test_title_too_short",
    "cargo_integration_module": "test_title_too_short",
    "cargo_unittests": "test_title_too_short",
    "cargo_doc_tests": "test_title_too_short",
    "cargo_doc_tests_included_document": "test_title_undefined",
}


@pytest.mark.parametrize(
    ("name", "suite", "emitted", "unrelated"),
    [(shape[0], shape[1], shape[2], shape[4]) for shape in _PARSED_SHAPES],
    ids=[shape[0] for shape in _PARSED_SHAPES],
)
def test_a_parsed_id_unrelated_to_every_changed_path_passes(
    name, suite, emitted, unrelated, tmp_path,
):
    test_id = _parsed_id(suite)
    assert test_id == emitted
    files = {path: "unrelated\n" for path in unrelated}
    target = fgr._content_target(fgr._id_scope(test_id), test_id)
    if target is not None and target[1] is not None:
        named, leaf = target
        files[named] = f"it('{leaf}', () => {{}});\n"
    root = _checkout(tmp_path, files)
    assert fgr.changed_path_reason(
        (test_id,), unrelated, reader=_reader(root),
    ) == _PARSED_CONTENT_REFUSED.get(name)


@pytest.mark.parametrize(
    "changed",
    [
        "put_test.go",
        "internal/put_test.go",
        "v2/put_test.go",
    ],
)
def test_a_package_style_id_refuses_every_changed_go_test_file(changed):
    """A Go id names an import path, which need not match a directory of the
    repository (the module root, a major-version suffix, a vanity path)."""

    for test_id in (
        "example.com/kv::TestPut",
        "example.com/kv/v2::TestPut",
        "example.com/kv/store::TestPut/case_1",
    ):
        assert fgr.changed_path_reason((test_id,), (changed,)) == (
            "test_file_in_run_changes"
        )


def test_an_id_head_without_a_path_or_source_extension_names_no_file():
    """A suite title holding "::" and "." is not a file: the rules for ids
    that name no file apply to it."""

    assert fgr.changed_path_reason(
        ("Buffer.from::copy > works",), ("test/buffer.js",),
    ) == "test_file_in_run_changes"
    assert fgr.changed_path_reason(
        ("Buffer.from::copy > works",), ("lib/format.js",),
    ) is None


# ----------------------------------------------------------------------
# Content verification of an id that names a JavaScript or TypeScript test
# file.  Ids are built by the real parser from made-up suite output; files
# live in a temporary checkout.

def _jest_failure(file_line: str, suite: str, title: str):
    return (
        "javascript", "npx jest", "jest",
        f"{file_line}\n"
        f"  {suite}\n"
        f"    x {title} (5 ms)\n\n"
        f"  ● {suite} › {title}\n\n"
        "    expect(received).toBe(expected)\n\n"
        "Test Suites: 1 failed, 1 total\n"
        "Tests:       1 failed, 2 passed, 3 total\n",
        "",
    )


def _node_test_failure(location: str, suite: str, title: str):
    return (
        "javascript", "node --test", "node-tap",
        "TAP version 13\n"
        f"# Subtest: {suite}\n"
        f"    # Subtest: {title}\n"
        f"    not ok 1 - {title}\n"
        "      ---\n"
        "      type: 'test'\n"
        f"      location: '{location}:3:1'\n"
        "      ...\n"
        "    ok 2 - other\n"
        "      ---\n"
        "      type: 'test'\n"
        "      ...\n"
        f"not ok 1 - {suite}\n"
        "  ---\n"
        "  type: 'suite'\n"
        "  ...\n"
        "# tests 2\n# suites 1\n# pass 1\n# fail 1\n",
        "",
    )


def _git_run(root: Path, *argv: str) -> str:
    import subprocess

    completed = subprocess.run(
        [
            "git", "-c", "user.email=content@example.invalid",
            "-c", "user.name=Content", "-c", "commit.gpgsign=false", *argv,
        ],
        cwd=root, capture_output=True, text=True, check=True,
    )
    return completed.stdout.strip()


def _run_checkout(
    tmp_path: Path,
    base: dict[str, str],
    after: dict[str, str],
    deleted: tuple[str, ...] = (),
) -> tuple[Path, tuple[str, ...]]:
    """A Git checkout at ``base``, then the run's edits; the changed paths
    as the tier computes them (tracked changes and untracked files)."""

    from crucible.workflows import tier as tier_mod

    root = tmp_path / "checkout"
    root.mkdir()
    _git_run(root, "init", "-q")
    for relative, text in base.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    _git_run(root, "add", "-A")
    _git_run(root, "commit", "-qm", "base")
    base_commit = _git_run(root, "rev-parse", "HEAD")
    for relative, text in after.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    for relative in deleted:
        (root / relative).unlink()
    changed = tier_mod._run_changed_paths(str(root), base_commit)
    assert changed is not None
    return root, changed


_TOKENIZE_CASES = (
    "describe('Parser', () => {\n"
    "  it('reads config', () => {\n"
    "    expect(parse('a=1')).toEqual({ a: 1 });\n"
    "  });\n"
    "});\n"
)


@pytest.mark.parametrize("status", ["modified", "added"])
@pytest.mark.parametrize(
    ("entry", "module"),
    [
        ("test/index.js", "test/cases/tokenize.js"),
        ("test/index.test.js", "test/cases/tokenize.test.js"),
    ],
)
def test_an_entry_file_id_beside_a_changed_module_holding_the_test_is_refused(
    tmp_path, entry, module, status,
):
    """X1: Jest names the entry file it ran; the test is declared in a module
    that file loads, and the run changed (or added) that module."""

    test_id = _parsed_id(_jest_failure(f"FAIL {entry}", "Parser", "reads config"))
    assert test_id == f"{entry}::Parser › reads config"
    assert fgr._id_scope(test_id).names_file is True
    base = {entry: "require('./cases/tokenize');\n", "src/parser.js": "x;\n"}
    if status == "modified":
        base[module] = _TOKENIZE_CASES.replace("a=1", "b=2")
    root, changed = _run_checkout(
        tmp_path, base,
        {module: _TOKENIZE_CASES, "src/parser.js": "y;\n"},
    )
    assert set(changed) == {module, "src/parser.js"}
    reason = fgr.changed_path_reason(
        (test_id,), changed, reader=_reader(root),
    )
    assert reason == "test_title_not_in_named_file"
    # Even when the entry file also holds the title as text, the changed
    # module holding it refuses the id.
    (root / entry).write_text(
        "require('./cases/tokenize'); // reads config\n", encoding="utf-8",
    )
    assert fgr.changed_path_reason(
        (test_id,), changed, reader=_reader(root),
    ) == "test_title_in_changed_file"


def test_a_bundle_id_beside_a_changed_test_source_is_refused(tmp_path):
    """X2: node test reports the test's location in a built bundle; the run
    changed the test's source."""

    test_id = _parsed_id(_node_test_failure(
        "/app/dist/tests.bundle.js", "Parser", "reads config",
    ))
    assert test_id == "dist/tests.bundle.js::Parser > reads config"
    root, changed = _run_checkout(
        tmp_path,
        {"test/tokenize.test.ts": _TOKENIZE_CASES.replace("a=1", "b=2"),
         "dist/tests.bundle.js": _TOKENIZE_CASES},
        {"test/tokenize.test.ts": _TOKENIZE_CASES},
    )
    assert changed == ("test/tokenize.test.ts",)
    reader = _reader(root)
    assert fgr.changed_path_reason((test_id,), changed, reader=reader) == (
        "test_title_in_changed_file"
    )
    # Without the bundle in the checkout the named file is missing.
    (root / "dist/tests.bundle.js").unlink()
    assert fgr.changed_path_reason((test_id,), changed, reader=reader) == (
        "named_test_file_missing"
    )


_WIDGET_TEST = (
    "describe('Widget', () => {\n"
    "  it('renders', () => {\n"
    "    expect(render()).toBe('<p></p>');\n"
    "  });\n"
    "});\n"
)


@pytest.mark.parametrize(
    "suite",
    [
        _node_test_failure("/app/test/unit/widget.test.js", "Widget", "renders"),
        _jest_failure("FAIL test/widget.test.js", "Widget", "renders"),
    ],
    ids=["node_test_with_location", "jest"],
)
def test_the_real_stops_shape_stays_eligible_on_content(tmp_path, suite):
    """K2: the id names an existing test file the run did not change, the leaf
    title is in it, and the run changed product files and added and modified
    other test files, none of which holds the title."""

    test_id = _parsed_id(suite)
    named = test_id.partition("::")[0]
    assert fgr._content_target(fgr._id_scope(test_id), test_id) == (
        named, "renders",
    )
    root, changed = _run_checkout(
        tmp_path,
        {
            named: _WIDGET_TEST,
            "src/widget.js": "export function render() { return ''; }\n",
            "src/format/number.js": "export const digits = 2;\n",
            "lib/codec.js": "module.exports = {};\n",
            "lib/old.js": "module.exports = 1;\n",
            "package.json": "{\"name\": \"widget\"}\n",
            "test/integration/number.spec.js": "it('formats', () => {});\n",
        },
        {
            "src/widget.js": "export function render() { return '<p></p>'; }\n",
            "src/format/number.js": "export const digits = 3;\n",
            "lib/codec.js": "module.exports = { encode() {} };\n",
            "package.json": "{\"name\": \"widget\", \"version\": \"1.0.1\"}\n",
            "test/integration/number.spec.js": "it('formats two', () => {});\n",
            "test/unit/codec.test.js": "it('encodes', () => {});\n",
            "test/fixtures/sample.json": "{}\n",
        },
        deleted=("lib/old.js",),
    )
    assert set(changed) == {
        "src/widget.js", "src/format/number.js", "lib/codec.js", "lib/old.js",
        "package.json", "test/integration/number.spec.js",
        "test/unit/codec.test.js", "test/fixtures/sample.json",
    }
    assert fgr.changed_path_reason(
        (test_id,), changed, reader=_reader(root),
    ) is None


_LIST_ID = "test/widget.test.js::Widget › renders the list"
_LIST_TEST = "describe('Widget', () => {\n  it('renders the list', () => {});\n});\n"


def _content(root, changed, test_id=_LIST_ID):
    reason = fgr.changed_path_reason(
        (test_id,), tuple(changed), reader=_reader(root),
    )
    assert reason is None or reason in fgr.CONTENT_REFUSAL_REASONS
    return reason


def test_the_list_id_is_the_parsers():
    assert _parsed_id(_jest_failure(
        "FAIL test/widget.test.js", "Widget", "renders the list",
    )) == _LIST_ID


def test_a_missing_named_file_is_refused(tmp_path):
    root = _checkout(tmp_path, {"src/widget.js": "x\n"})
    assert _content(root, ["src/widget.js"]) == "named_test_file_missing"


def test_a_changed_named_file_is_refused(tmp_path):
    root = _checkout(tmp_path, {"test/widget.test.js": _LIST_TEST})
    reader = _reader(root)
    # The path rules refuse it first ...
    assert fgr.changed_path_reason(
        (_LIST_ID,), ("test/widget.test.js",), reader=reader,
    ) == "test_file_in_run_changes"
    # ... and the content rule refuses it on its own.
    assert fgr._content_reason(
        [("test/widget.test.js", "renders the list")],
        ("src/widget.js", "test/widget.test.js"),
        reader,
    ) == "named_test_file_changed"


def test_a_generated_title_not_in_the_named_file_is_refused(tmp_path):
    test_id = _parsed_id(_jest_failure(
        "FAIL test/widget.test.js", "Widget", "renders 3 rows",
    ))
    root = _checkout(tmp_path, {
        "test/widget.test.js": (
            "for (const n of [1, 2, 3]) {\n"
            "  it(`renders ${n} rows`, () => {});\n"
            "}\n"
        ),
    })
    assert _content(root, ["src/widget.js"], test_id) == (
        "test_title_not_in_named_file"
    )


@pytest.mark.parametrize(
    "holder", ["src/helpers.js", "test/other.test.js", "docs/notes.md"],
)
def test_the_title_in_a_changed_or_added_file_is_refused(tmp_path, holder):
    root, changed = _run_checkout(
        tmp_path,
        {"test/widget.test.js": _LIST_TEST, "src/helpers.js": "x\n"},
        {holder: "// renders the list\n"},
    )
    assert holder in changed
    assert _content(root, changed) == "test_title_in_changed_file"


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"\xff\xfe\x00not text", "changed_file_not_text"),
        (b"x" * 201, "changed_file_too_large"),
        (None, "changed_file_not_regular"),
    ],
    ids=["undecodable", "oversized", "directory"],
)
def test_a_changed_file_that_cannot_be_read_is_refused(
    tmp_path, monkeypatch, data, reason,
):
    monkeypatch.setattr(fgr, "CONTENT_FILE_MAX_BYTES", 200)
    root = _checkout(tmp_path, {"test/widget.test.js": _LIST_TEST})
    if data is None:
        (root / "src/blob").mkdir(parents=True)
    else:
        _checkout(root, {"src/blob": data})
    assert _content(root, ["src/blob"]) == reason


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"\xff\xfe renders the list", "named_test_file_not_text"),
        (_LIST_TEST.encode() + b" " * 200, "named_test_file_too_large"),
    ],
    ids=["undecodable", "oversized"],
)
def test_a_named_file_that_cannot_be_read_is_refused(
    tmp_path, monkeypatch, data, reason,
):
    monkeypatch.setattr(fgr, "CONTENT_FILE_MAX_BYTES", 200)
    root = _checkout(tmp_path, {"test/widget.test.js": data})
    assert _content(root, ["src/widget.js"]) == reason


def test_a_named_directory_is_refused(tmp_path):
    root = _checkout(tmp_path, {})
    (root / "test/widget.test.js").mkdir(parents=True)
    assert _content(root, ["src/widget.js"]) == "named_test_file_not_regular"


def test_a_deleted_changed_path_holds_nothing(tmp_path):
    root = _checkout(tmp_path, {"test/widget.test.js": _LIST_TEST})
    assert _content(root, ["src/removed.js", "lib/gone/deep.js"]) is None


def test_a_named_file_that_is_a_link_is_refused(tmp_path):
    root = _checkout(tmp_path, {"test/real.js": _LIST_TEST})
    (root / "test/widget.test.js").symlink_to("real.js")
    assert _content(root, ["src/widget.js"]) == "named_test_file_link"


def test_a_named_file_under_a_linked_directory_is_refused(tmp_path):
    outside = _checkout(tmp_path / "elsewhere", {"widget.test.js": _LIST_TEST})
    root = _checkout(tmp_path / "checkout", {})
    (root / "test").symlink_to(outside, target_is_directory=True)
    assert _content(root, ["src/widget.js"]) == "named_test_file_link"


def test_a_changed_file_that_is_a_link_is_refused(tmp_path):
    root = _checkout(tmp_path, {
        "test/widget.test.js": _LIST_TEST, "src/real.js": "x\n",
    })
    (root / "src/alias.js").symlink_to("real.js")
    assert _content(root, ["src/alias.js"]) == "changed_file_link"


def test_a_link_to_a_missing_target_is_not_a_deleted_path(tmp_path):
    root = _checkout(tmp_path, {"test/widget.test.js": _LIST_TEST})
    (root / "src").mkdir()
    (root / "src/dangling.js").symlink_to("nowhere.js")
    assert _content(root, ["src/dangling.js"]) == "changed_file_link"


def test_a_named_file_outside_the_checkout_is_refused(tmp_path):
    test_id = _parsed_id(_node_test_failure(
        "/work/repo/test/widget.test.js", "Widget", "renders the list",
    ))
    assert test_id == "/work/repo/test/widget.test.js::Widget > renders the list"
    root = _checkout(tmp_path, {"test/widget.test.js": _LIST_TEST})
    assert _content(root, ["src/widget.js"], test_id) == (
        "named_test_file_outside_checkout"
    )


@pytest.mark.parametrize(
    "changed", ["/etc/hostname", "../outside.js", "src/../../outside.js"],
)
def test_a_changed_path_outside_the_checkout_is_refused(tmp_path, changed):
    root = _checkout(tmp_path / "checkout", {"test/widget.test.js": _LIST_TEST})
    _checkout(tmp_path, {"outside.js": "x\n"})
    assert _content(root, [changed]) == "changed_file_outside_checkout"


@pytest.mark.parametrize("title", ["ok", "add", "a b"])
def test_a_title_below_the_minimum_length_is_refused(tmp_path, title):
    test_id = _parsed_id(_jest_failure("FAIL test/widget.test.js", "Widget", title))
    root = _checkout(tmp_path, {
        "test/widget.test.js": f"it('{title}', () => {{}});\n",
    })
    assert fgr.CONTENT_TITLE_MIN_CHARS == 4
    assert _content(root, ["src/widget.js"], test_id) == "test_title_too_short"


def test_the_read_budget_of_files_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(fgr, "CONTENT_READ_MAX_FILES", 3)
    root = _checkout(tmp_path, {
        "test/widget.test.js": _LIST_TEST,
        "src/a.js": "a\n", "src/b.js": "b\n", "src/c.js": "c\n",
    })
    assert _content(root, ["src/a.js", "src/b.js"]) is None
    assert _content(root, ["src/a.js", "src/b.js", "src/c.js"]) == (
        "content_read_budget_exceeded"
    )


def test_the_read_budget_of_bytes_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(fgr, "CONTENT_READ_MAX_BYTES", len(_LIST_TEST) + 10)
    root = _checkout(tmp_path, {
        "test/widget.test.js": _LIST_TEST, "src/a.js": "a" * 10,
        "src/b.js": "b",
    })
    assert _content(root, ["src/a.js"]) is None
    assert _content(root, ["src/a.js", "src/b.js"]) == (
        "content_read_budget_exceeded"
    )


def test_the_bounds_are_the_stated_ones():
    assert fgr.CONTENT_FILE_MAX_BYTES == 4 * 1024 * 1024
    assert fgr.CONTENT_READ_MAX_FILES == 512
    assert fgr.CONTENT_READ_MAX_BYTES == 32 * 1024 * 1024
    assert fgr.CONTENT_TITLE_MIN_CHARS == 4
    assert fgr.CONTENT_VERIFIED_EXTENSIONS == {
        "js", "jsx", "mjs", "cjs", "ts", "tsx", "mts", "cts",
    }


def test_without_a_reader_a_content_verified_id_is_refused():
    assert fgr.changed_path_reason((_LIST_ID,), ("src/widget.js",)) == (
        "content_reader_missing"
    )


def test_a_root_that_is_not_a_checkout_top_level_is_refused(tmp_path):
    (tmp_path / "test").mkdir()
    (tmp_path / "test/widget.test.js").write_text(_LIST_TEST, encoding="utf-8")
    assert _content(tmp_path, ["src/widget.js"]) == (
        "named_test_file_not_checkout_root"
    )


@pytest.mark.parametrize(
    "reader",
    [
        lambda path, limit: "not bytes",
        lambda path, limit: (_ for _ in ()).throw(RuntimeError("boom")),
    ],
    ids=["wrong_type", "raises"],
)
def test_a_reader_fault_refuses(reader):
    assert fgr.changed_path_reason(
        (_LIST_ID,), ("src/widget.js",), reader=reader,
    ) == "content_check_failed"


def test_the_reader_is_asked_only_for_the_named_and_changed_paths(tmp_path):
    root = _checkout(tmp_path, {
        "test/widget.test.js": _LIST_TEST, "src/a.js": "a\n",
        "test/other.test.js": "it('x', () => {});\n",
    })
    real = _reader(root)
    asked: list[str] = []

    def reader(path, limit):
        asked.append(path)
        return real(path, limit)

    assert fgr.changed_path_reason(
        (_LIST_ID, "test/widget.test.js::Widget › renders the list again"),
        ("src/a.js", "src/a.js", "src/gone.js"),
        reader=reader,
    ) == "test_title_not_in_named_file"
    assert asked == ["test/widget.test.js", "src/a.js", "src/gone.js"]


@pytest.mark.parametrize(
    ("test_id", "changed"),
    [
        ("example.com/kv/store::TestPut", ("cmd/tool/main.go",)),
        ("lib/config.js::load > works", ("src/format.js",)),
        ("Widget > renders", ("src/format.js",)),
        ("harness[0]::store::put_roundtrip", ("README.md",)),
        ("src/kv/store.py::kv.store.put", ("src/kv/codec.py",)),
    ],
)
def test_ids_that_name_no_file_never_reach_the_reader(test_id, changed):
    def reader(path, limit):  # noqa: ARG001
        pytest.fail("the content rule read a file for an id naming none")

    assert fgr._content_target(fgr._id_scope(test_id), test_id) is None
    assert fgr.changed_path_reason((test_id,), changed, reader=reader) is None
    assert fgr.changed_path_reason((test_id,), changed) is None


@pytest.mark.parametrize(
    ("suite", "leaf"),
    [
        (_jest_failure("FAIL test/a.test.js", "Widget › nested", "renders it"),
         "renders it"),
        (_jest_failure("FAIL test/a.test.js", "Widget", "maps a > b"),
         "maps a > b"),
        (_node_test_failure("/app/test/a.test.mjs", "Widget", "renders it"),
         "renders it"),
        (_node_test_failure("/app/test/a.test.ts", "Widget > inner", "renders"),
         "renders"),
    ],
)
def test_the_leaf_title_is_the_last_part_after_the_runners_separator(
    suite, leaf,
):
    test_id = _parsed_id(suite)
    named, found = fgr._content_target(fgr._id_scope(test_id), test_id)
    assert found == leaf
    assert named == test_id.partition("::")[0]


@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("missing.js", "missing"),
        ("gone/deep.js", "missing"),
        ("", "outside_checkout"),
        ("/abs.js", "outside_checkout"),
        ("../x.js", "outside_checkout"),
        ("a//b.js", "outside_checkout"),
        ("./a.js", "outside_checkout"),
        ("a\\b.js", "outside_checkout"),
        ("a\0b.js", "outside_checkout"),
        ("dir", "not_regular"),
        ("big.js", "too_large"),
    ],
)
def test_the_checkout_reader_refuses_what_it_cannot_give(tmp_path, path, kind):
    root = _checkout(tmp_path, {"big.js": "x" * 11, "a.js": "a\n"})
    (root / "dir").mkdir()
    with pytest.raises(fgr.CheckoutReadError) as caught:
        _reader(root)(path, 10)
    assert caught.value.kind == kind


def test_the_checkout_reader_gives_a_files_bytes(tmp_path):
    root = _checkout(tmp_path, {"src/a.js": b"a\r\nb"})
    assert _reader(root)("src/a.js", 4) == b"a\r\nb"


def test_every_refusal_word_of_the_content_rule_is_named():
    words = set()
    for kind in fgr.READ_FAILURES | {"not_text"}:
        if kind == "outside_checkout":
            words |= {"named_test_file_outside_checkout",
                      "changed_file_outside_checkout"}
        else:
            words.add(f"named_test_file_{kind}")
            if kind != "missing":
                words.add(f"changed_file_{kind}")
    assert words <= fgr.CONTENT_REFUSAL_REASONS
    assert "test_file_in_run_changes" not in fgr.CONTENT_REFUSAL_REASONS
    assert "test_title_undefined" in fgr.CONTENT_REFUSAL_REASONS


# ----------------------------------------------------------------------
# Content verification of every id that names a file, whatever the named
# file's extension and whichever row of the recognised shapes it belongs
# to.  Ids are built by the real parser from made-up suite output.


def _pytest_failure(node_id: str):
    return (
        "python", "pytest", "pytest",
        "============================= test session starts "
        "=============================\n"
        "collected 3 items\n\n"
        "=========================== short test summary info "
        "===========================\n"
        f"FAILED {node_id} - AssertionError: boom\n"
        "========================= 1 failed, 2 passed in 0.10s "
        "=========================\n",
        "",
    )


def _cargo_failure(label: str, test: str):
    return ("rust", "cargo test", None, *_cargo(label, test))


_RUNNING_STORE = f"     Running tests/store.rs (target/debug/deps/store-{_HASH})"
_RUNNING_UNIT = f"     Running unittests src/lib.rs (target/debug/deps/kv-{_HASH})"

# (name, suite, the id the parser emits, its row, the named file, the leaf
#  title the row defines)
_FILE_ROWS = [
    (
        "pytest_function",
        _pytest_failure("tests/test_store.py::test_put_roundtrip"),
        "tests/test_store.py::test_put_roundtrip",
        "file_title", "tests/test_store.py", "test_put_roundtrip",
    ),
    (
        "pytest_class_method_with_parameters",
        _pytest_failure(
            "tests/test_store.py::TestStore::test_put_many[small-1]",
        ),
        "tests/test_store.py::TestStore::test_put_many[small-1]",
        "file_title", "tests/test_store.py", "test_put_many",
    ),
    (
        "pytest_doctest_in_a_test_file",
        _pytest_failure("tests/test_doc.py::tests.test_doc.round_trip"),
        "tests/test_doc.py::tests.test_doc.round_trip",
        "file_title", "tests/test_doc.py", "round_trip",
    ),
    (
        "cargo_target",
        _cargo_failure(_RUNNING_STORE, "cases::put_roundtrip"),
        "tests/store.rs@store::cases::put_roundtrip",
        "cargo_target", "tests/store.rs", "put_roundtrip",
    ),
    (
        "cargo_unittests",
        _cargo_failure(_RUNNING_UNIT, "store::tests::put_roundtrip"),
        "unittests src/lib.rs@kv::store::tests::put_roundtrip",
        "cargo_unittests", "src/lib.rs", "put_roundtrip",
    ),
    (
        "cargo_doctest",
        _cargo_failure(
            "   Doc-tests kv", "src/store.rs - store::Store::insert (line 12)",
        ),
        "doc-tests kv::src/store.rs - store::Store::insert (line 12)",
        "cargo_doctest", "src/store.rs", "insert",
    ),
    (
        "cargo_doctest_with_attribute",
        _cargo_failure(
            "   Doc-tests kv",
            "src/store.rs - store::Store::insert (line 12) - compile fail",
        ),
        "doc-tests kv::src/store.rs - store::Store::insert (line 12)"
        " - compile fail",
        "cargo_doctest", "src/store.rs", "insert",
    ),
    (
        "rust_file_without_artifact",
        _cargo_failure("     Running tests/store.rs", "cases::put_roundtrip"),
        "tests/store.rs::cases::put_roundtrip",
        "file_title", "tests/store.rs", "put_roundtrip",
    ),
]


@pytest.mark.parametrize(
    ("suite", "emitted", "shape", "named", "leaf"),
    [row[1:] for row in _FILE_ROWS],
    ids=[row[0] for row in _FILE_ROWS],
)
def test_each_row_that_names_a_file_defines_its_leaf_title(
    suite, emitted, shape, named, leaf,
):
    test_id = _parsed_id(suite)
    assert test_id == emitted
    scope = fgr._id_scope(test_id)
    assert (scope.shape, scope.names_file) == (shape, True)
    assert fgr._content_target(scope, test_id) == (named, leaf)


# Ids that name a file whose row yields no leaf title: refused, never
# guessed.
_UNDEFINED_LEAF_SUITES = [
    (
        "node_test_location_in_a_ruby_file",
        _node_test_failure("/app/spec/widget_spec.rb", "Widget", "renders it"),
        "spec/widget_spec.rb::Widget > renders it",
    ),
    (
        "node_test_location_in_a_go_file",
        _node_test_failure("/app/test/widget_test.go", "Widget", "renders it"),
        "test/widget_test.go::Widget > renders it",
    ),
    (
        "jest_vue_file",
        _jest_failure("FAIL test/Widget.spec.vue", "Widget", "renders it"),
        "test/Widget.spec.vue::Widget › renders it",
    ),
    (
        "libtest_should_panic",
        _cargo_failure(_RUNNING_STORE, "cases::rejects_empty - should panic"),
        "tests/store.rs@store::cases::rejects_empty - should panic",
    ),
    (
        "doc_test_without_an_item",
        _cargo_failure("   Doc-tests kv", "src/lib.rs - (line 1)"),
        "doc-tests kv::src/lib.rs - (line 1)",
    ),
    (
        "doc_test_of_a_generic_item",
        _cargo_failure("   Doc-tests kv", "src/lib.rs - Store<K> (line 3)"),
        "doc-tests kv::src/lib.rs - Store<K> (line 3)",
    ),
    (
        "pytest_parameters_cut_by_the_reason_separator",
        _pytest_failure("tests/test_store.py::test_put_many[a - b]"),
        "tests/test_store.py::test_put_many[a",
    ),
]


@pytest.mark.parametrize(
    ("suite", "emitted"),
    [row[1:] for row in _UNDEFINED_LEAF_SUITES],
    ids=[row[0] for row in _UNDEFINED_LEAF_SUITES],
)
def test_an_id_whose_row_defines_no_leaf_title_is_refused(
    suite, emitted, tmp_path,
):
    test_id = _parsed_id(suite)
    assert test_id == emitted
    scope = fgr._id_scope(test_id)
    assert scope.names_file is True
    named, leaf = fgr._content_target(scope, test_id)
    assert leaf is None
    root = _checkout(tmp_path, {
        named: "renders it rejects_empty Store test_put_many\n",
        "scripts/gen.py": "x = 1\n",
    })
    assert fgr.changed_path_reason(
        (test_id,), ("scripts/gen.py",), reader=_reader(root),
    ) == "test_title_undefined"


def test_an_other_family_id_beside_a_changed_file_holding_its_test_is_refused(
    tmp_path,
):
    """The closing check's case: an id of another runner family whose named
    file has neither a JavaScript nor a Python nor a Rust extension, beside a
    changed file that holds its test."""

    test_id = _parsed_id(_node_test_failure(
        "/app/spec/widget_spec.rb", "Widget", "renders it",
    ))
    root = _checkout(tmp_path, {
        "spec/widget_spec.rb": "require_relative 'support/cases'\n",
        "spec/support/cases.rb": "it 'renders it' do\nend\n",
    })
    # The path rules let it through (the stem "cases" is not in the id).
    assert fgr.changed_path_reason((test_id,), ("spec/support/cases.rb",)) == (
        "content_reader_missing"
    )
    assert fgr.changed_path_reason(
        (test_id,), ("spec/support/cases.rb",), reader=_reader(root),
    ) == "test_title_undefined"


_PY_CASES = (
    "def test_put_roundtrip():\n"
    "    assert put_get('a') == 'a'\n"
)


@pytest.mark.parametrize("status", ["modified", "added"])
def test_a_pytest_id_beside_a_changed_module_holding_its_test_is_refused(
    tmp_path, status,
):
    """pytest names the module that collected the test; the test is defined
    in a module it imports, and the run changed (or added) that module."""

    test_id = _parsed_id(_pytest_failure("tests/test_store.py::test_put_roundtrip"))
    assert test_id == "tests/test_store.py::test_put_roundtrip"
    base = {
        "tests/test_store.py": "from tests.cases import *  # noqa\n",
        "src/kv/store.py": "x = 1\n",
    }
    if status == "modified":
        base["tests/cases.py"] = _PY_CASES.replace("'a'", "'b'")
    root, changed = _run_checkout(
        tmp_path, base,
        {"tests/cases.py": _PY_CASES, "src/kv/store.py": "x = 2\n"},
    )
    assert set(changed) == {"tests/cases.py", "src/kv/store.py"}
    # The path rules let it through (the stem "cases" is not in the id).
    assert fgr.changed_path_reason((test_id,), changed) == (
        "content_reader_missing"
    )
    assert fgr.changed_path_reason(
        (test_id,), changed, reader=_reader(root),
    ) == "test_title_not_in_named_file"
    (root / "tests/test_store.py").write_text(
        "from tests.cases import *  # noqa: test_put_roundtrip\n",
        encoding="utf-8",
    )
    assert fgr.changed_path_reason(
        (test_id,), changed, reader=_reader(root),
    ) == "test_title_in_changed_file"


def test_a_cargo_id_beside_a_changed_module_outside_its_tree_is_refused(
    tmp_path,
):
    """A Cargo target loads a module through a path attribute from outside
    the directory the path rule covers; the run changed that module."""

    test_id = _parsed_id(_cargo_failure(_RUNNING_STORE, "cases::put_roundtrip"))
    root, changed = _run_checkout(
        tmp_path,
        {
            "tests/store.rs": (
                "#[path = \"../shared/cases.rs\"]\nmod cases;\n"
                "// put_roundtrip\n"
            ),
            "shared/cases.rs": "#[test]\nfn put_roundtrip() { assert!(false); }\n",
        },
        {"shared/cases.rs": "#[test]\nfn put_roundtrip() { assert!(true); }\n"},
    )
    assert changed == ("shared/cases.rs",)
    assert fgr.changed_path_reason((test_id,), changed) == (
        "content_reader_missing"
    )
    assert fgr.changed_path_reason(
        (test_id,), changed, reader=_reader(root),
    ) == "test_title_in_changed_file"


# The named file's content per row, declaring the leaf title.
_ROW_FILES = {
    "file_title": "def test_put_roundtrip():\n    assert True\n",
    "cargo_target": "#[test]\nfn put_roundtrip() {}\n",
    "cargo_unittests": "#[cfg(test)]\nmod tests {\n    #[test]\n"
                       "    fn put_roundtrip() {}\n}\n",
    "cargo_doctest": "/// ```\n/// kv::Store::new().insert(1);\n/// ```\n"
                     "pub fn insert() {}\n",
}
_ELIGIBLE_ROWS = [
    row for row in _FILE_ROWS
    if row[0] in {
        "pytest_function", "cargo_target", "cargo_unittests", "cargo_doctest",
    }
]


@pytest.mark.parametrize(
    ("suite", "named", "shape"),
    [(row[1], row[4], row[3]) for row in _ELIGIBLE_ROWS],
    ids=[row[0] for row in _ELIGIBLE_ROWS],
)
def test_the_real_stops_shape_stays_eligible_in_every_row(
    tmp_path, suite, named, shape,
):
    """K2 per row: the named file is unchanged and holds the leaf title; the
    run modified product files and another test file and added a test file
    and a fixture module (a doc-test id is refused beside any changed path
    without a source extension, so every changed path here has one), none
    of which holds the leaf title."""

    test_id = _parsed_id(suite)
    root, changed = _run_checkout(
        tmp_path,
        {
            named: _ROW_FILES[shape],
            "scripts/build.py": "x = 1\n",
            "web/app.js": "export const app = 1;\n",
            "checks/other_test.py": "def test_other(): pass\n",
        },
        {
            "scripts/build.py": "x = 2\n",
            "web/app.js": "export const app = 2;\n",
            "checks/other_test.py": "def test_other(): assert 1\n",
            "checks/new_test.py": "def test_new(): pass\n",
            "checks/fixtures.py": "DATA = {}\n",
        },
    )
    assert set(changed) == {
        "scripts/build.py", "web/app.js", "checks/other_test.py",
        "checks/new_test.py", "checks/fixtures.py",
    }
    assert fgr.changed_path_reason(
        (test_id,), changed, reader=_reader(root),
    ) is None


def _row_case(root: Path, case: str, named: str, leaf: str, text: str):
    """Make ``root`` for one K3 case; the changed paths it gives."""

    if case != "named_missing":
        if case == "named_link":
            _checkout(root, {"real/holder.txt": text})
            (root / named).parent.mkdir(parents=True, exist_ok=True)
            (root / named).symlink_to(root / "real/holder.txt")
        else:
            body = "nothing here\n" if case == "not_in_named" else text
            _checkout(root, {named: body})
    _checkout(root, {"scripts/helper.py": "x = 1\n"})
    if case == "in_changed":
        _checkout(root, {"scripts/helper.py": f"# {leaf}\n"})
    elif case == "changed_not_text":
        _checkout(root, {"scripts/helper.py": b"\xff\xfe\x00 x"})
    elif case == "changed_too_large":
        _checkout(root, {"scripts/helper.py": "x" * 9000})
    elif case == "changed_link":
        (root / "scripts/alias.py").symlink_to("helper.py")
        return ["scripts/alias.py"]
    elif case == "changed_outside":
        return ["../outside.py"]
    elif case == "budget":
        _checkout(root, {"scripts/other.py": "y = 1\n"})
        return ["scripts/helper.py", "scripts/other.py"]
    return ["scripts/helper.py"]


_ROW_CASES = {
    "named_missing": "named_test_file_missing",
    "not_in_named": "test_title_not_in_named_file",
    "in_changed": "test_title_in_changed_file",
    "changed_not_text": "changed_file_not_text",
    "changed_too_large": "changed_file_too_large",
    "named_link": "named_test_file_link",
    "changed_link": "changed_file_link",
    "changed_outside": "changed_file_outside_checkout",
    "budget": "content_read_budget_exceeded",
}


@pytest.mark.parametrize("case", list(_ROW_CASES))
@pytest.mark.parametrize(
    ("suite", "named", "leaf", "shape"),
    [(row[1], row[4], row[5], row[3]) for row in _ELIGIBLE_ROWS],
    ids=[row[0] for row in _ELIGIBLE_ROWS],
)
def test_every_row_is_refused_by_construction(
    tmp_path, monkeypatch, suite, named, leaf, shape, case,
):
    """K3 per row: each condition that cannot be established refuses."""

    monkeypatch.setattr(fgr, "CONTENT_FILE_MAX_BYTES", 8192)
    monkeypatch.setattr(fgr, "CONTENT_READ_MAX_FILES", 2)
    test_id = _parsed_id(suite)
    root = _checkout(tmp_path / "checkout", {})
    _checkout(tmp_path, {"outside.py": f"# {leaf}\n"})
    changed = _row_case(root, case, named, leaf, _ROW_FILES[shape])
    assert fgr.changed_path_reason(
        (test_id,), tuple(changed), reader=_reader(root),
    ) == _ROW_CASES[case]


@pytest.mark.parametrize(
    ("suite", "named"),
    [(row[1], row[4]) for row in _ELIGIBLE_ROWS],
    ids=[row[0] for row in _ELIGIBLE_ROWS],
)
def test_every_row_refuses_a_changed_named_file(tmp_path, suite, named):
    test_id = _parsed_id(suite)
    target = fgr._content_target(fgr._id_scope(test_id), test_id)
    assert target is not None and target[0] == named
    reader = _reader(_checkout(tmp_path, {}))
    assert fgr._content_reason(
        [target], ("scripts/helper.py", named), reader,
    ) == "named_test_file_changed"


@pytest.mark.parametrize(
    ("suite", "leaf"),
    [
        (_pytest_failure("tests/test_store.py::TestStore::run"), "run"),
        (_cargo_failure(_RUNNING_STORE, "cases::put"), "put"),
        (_cargo_failure("   Doc-tests kv", "src/store.rs - Store::get (line 3)"),
         "get"),
    ],
    ids=["pytest", "cargo_target", "cargo_doctest"],
)
def test_a_short_leaf_title_of_any_row_is_refused(tmp_path, suite, leaf):
    test_id = _parsed_id(suite)
    named, found = fgr._content_target(fgr._id_scope(test_id), test_id)
    assert found == leaf
    root = _checkout(tmp_path, {named: f"fn {leaf}() {{}}\n"})
    assert fgr.changed_path_reason(
        (test_id,), ("scripts/helper.py",), reader=_reader(root),
    ) == "test_title_too_short"


def test_a_pytest_id_outside_the_checkout_is_refused(tmp_path):
    test_id = _parsed_id(_pytest_failure(
        "/work/repo/tests/test_store.py::test_put_roundtrip",
    ))
    assert fgr._id_scope(test_id).names_file is True
    root = _checkout(tmp_path, {"tests/test_store.py": _PY_CASES})
    assert fgr.changed_path_reason(
        (test_id,), ("scripts/helper.py",), reader=_reader(root),
    ) == "named_test_file_outside_checkout"


# Every row that names a file, the JavaScript row included: (name, suite,
# the named file, the leaf title).
_WHITESPACE_ROWS = [
    (
        "javascript",
        _jest_failure("FAIL test/widget.test.js", "Widget", "renders the list"),
        "test/widget.test.js", "renders the list",
    ),
    *[(row[0], row[1], row[4], row[5]) for row in _FILE_ROWS],
]
# Changed files whose name is only whitespace: one space, a tab, and a
# space-named file inside a space-named directory.
_WHITESPACE_NAMES = {"space": " ", "tab": "\t", "space_in_space": " / "}


def _whitespace_checkout(tmp_path, named, leaf, holder, status, holder_text):
    base = {named: f"// {leaf}\n", "scripts/build.py": "x = 1\n"}
    if status == "modified":
        base[holder] = "nothing here\n"
    root, changed = _run_checkout(
        tmp_path, base, {holder: holder_text, "scripts/build.py": "x = 2\n"},
    )
    assert set(changed) == {holder, "scripts/build.py"}
    return root, changed


@pytest.mark.parametrize("status", ["modified", "added"])
@pytest.mark.parametrize("name", list(_WHITESPACE_NAMES))
@pytest.mark.parametrize(
    ("suite", "named", "leaf"),
    [row[1:] for row in _WHITESPACE_ROWS],
    ids=[row[0] for row in _WHITESPACE_ROWS],
)
def test_a_changed_file_named_only_whitespace_holding_the_title_is_refused(
    tmp_path, suite, named, leaf, name, status,
):
    """A changed or added regular file whose name is only whitespace is
    read like any other changed file."""

    test_id = _parsed_id(suite)
    assert fgr._content_target(fgr._id_scope(test_id), test_id) == (named, leaf)
    holder = _WHITESPACE_NAMES[name]
    root, changed = _whitespace_checkout(
        tmp_path, named, leaf, holder, status, f"// {leaf}\n",
    )
    assert fgr.changed_path_reason(
        (test_id,), changed, reader=_reader(root),
    ) == "test_title_in_changed_file"


@pytest.mark.parametrize("name", list(_WHITESPACE_NAMES))
@pytest.mark.parametrize(
    ("suite", "named", "leaf"),
    [row[1:] for row in _WHITESPACE_ROWS],
    ids=[row[0] for row in _WHITESPACE_ROWS],
)
def test_a_changed_file_named_only_whitespace_without_the_title_passes(
    tmp_path, suite, named, leaf, name,
):
    test_id = _parsed_id(suite)
    holder = _WHITESPACE_NAMES[name]
    root, changed = _whitespace_checkout(
        tmp_path, named, leaf, holder, "added", "nothing here\n",
    )
    assert fgr.changed_path_reason(
        (test_id,), changed, reader=_reader(root),
    ) is None


# ----------------------------------------------------------------------
# The run's evidence record and the request plan
# ----------------------------------------------------------------------


def _note(evidence, ids, budgets, record, *, result=None, tier_id="t0"):
    evidence.note_base_evidence(
        ids=ids, budgets=budgets, runner_record=record,
        result=(
            result if result is not None
            else evidence_result(record) if record is not None
            else None
        ),
        gate="shipping", tier_id=tier_id,
    )


def test_a_fresh_run_plans_ten_plays_per_id():
    evidence = fgr.FlakyEvidenceRecord()
    assert fgr.plan_request(evidence, (FLAKY_ID, OTHER_ID)) == (
        (10, 10), None, "planned",
    )


def test_a_found_id_is_kept_once_and_not_played_again_on_that_base():
    evidence = fgr.FlakyEvidenceRecord()
    first = evidence_record((FLAKY_ID,), (10,), found=(FLAKY_ID,))
    _note(evidence, (FLAKY_ID,), (10,), first)
    key = base_identity_key(identity())
    origin = evidence.lookup(key, FLAKY_ID)
    assert origin is not None and origin.play == 1 and origin.tier_id == "t0"
    assert evidence.plays_used(FLAKY_ID) == 1
    assert fgr.plan_request(evidence, (FLAKY_ID, OTHER_ID)) == (
        (0, 10), key, "planned",
    )
    # A later finding never replaces the original.
    _note(evidence, (FLAKY_ID,), (9,),
          evidence_record((FLAKY_ID,), (9,), found=(FLAKY_ID,)), tier_id="t1")
    assert evidence.lookup(key, FLAKY_ID).tier_id == "t0"


def test_plays_are_counted_per_id_and_run_until_none_are_left():
    evidence = fgr.FlakyEvidenceRecord()
    _note(evidence, (FLAKY_ID,), (10,), evidence_record((FLAKY_ID,), (10,)))
    assert evidence.plays_used(FLAKY_ID) == FLAKY_BASE_PLAYS_PER_ID
    assert fgr.plan_request(evidence, (FLAKY_ID,)) == (
        (), None, "evidence_budget_used",
    )


def test_plays_spent_under_another_base_still_count():
    evidence = fgr.FlakyEvidenceRecord()
    _note(evidence, (OTHER_ID,), (10,),
          evidence_record((OTHER_ID,), (10,), found=(OTHER_ID,), commit="1" * 40))
    _note(evidence, (FLAKY_ID,), (6,),
          evidence_record((FLAKY_ID,), (6,), commit="2" * 40))
    # Two bases are known: nothing is assumed, and every id gets only the
    # plays it has left over all bases (4 and 9).
    assert len(evidence.identities()) == 2
    assert fgr.plan_request(evidence, (FLAKY_ID, OTHER_ID)) == (
        (4, 9), None, "planned",
    )


def test_a_call_that_raised_or_was_refused_charges_its_whole_budget():
    evidence = fgr.FlakyEvidenceRecord()
    _note(evidence, (FLAKY_ID,), (7,), None)
    assert evidence.plays_used(FLAKY_ID) == 7
    refused = dataclasses.replace(
        evidence_record((FLAKY_ID,), (3,)),
        status="refused", base_identity=None, plays=(), ids=(),
    )
    evidence.note_base_evidence(
        ids=(FLAKY_ID,), budgets=(3,), runner_record=refused,
        result=None, gate="shipping", tier_id="t0",
    )
    assert evidence.plays_used(FLAKY_ID) == 10
    assert evidence.identities() == frozenset()


def test_a_record_of_other_ids_or_budgets_charges_the_whole_budget():
    evidence = fgr.FlakyEvidenceRecord()
    record = evidence_record((OTHER_ID,), (10,), found=(OTHER_ID,))
    _note(evidence, (FLAKY_ID,), (5,), record)
    assert evidence.plays_used(FLAKY_ID) == 5
    assert evidence.lookup(base_identity_key(identity()), OTHER_ID) is None


def test_nothing_is_kept_from_a_base_not_shown_clean():
    evidence = fgr.FlakyEvidenceRecord()
    record = evidence_record(
        (FLAKY_ID,), (10,), status="base_unavailable", clean_after=False,
    )
    _note(evidence, (FLAKY_ID,), (10,), record)
    assert evidence.plays_used(FLAKY_ID) == 1
    assert evidence.lookup(base_identity_key(identity()), FLAKY_ID) is None


# ----------------------------------------------------------------------
# The judge
# ----------------------------------------------------------------------


def _judge(*, ids=(FLAKY_ID,), budgets=(10,), assumed_key=None, result=None,
           evidence=None, replay=None, failing=None, earlier=None):
    if result is None:
        result = evidence_result(evidence_record(ids, budgets, found=ids))
    return fgr.judge(
        ids=ids,
        budgets=budgets,
        assumed_key=assumed_key,
        evidence_result=result,
        evidence=evidence or fgr.FlakyEvidenceRecord(),
        replay=green_outcome() if replay is None else replay,
        failing=failing or red_outcome(ids),
        earlier=earlier or _earlier(),
    )


def test_fresh_base_evidence_and_a_green_replay_are_tolerated():
    tolerated, entries, why = _judge()
    assert (tolerated, why) == (True, "tolerated")
    assert entries[0]["source"] == "fresh_base_plays"
    assert entries[0]["original"]["play"] == 1


def test_the_run_record_with_its_original_is_the_second_source():
    evidence = fgr.FlakyEvidenceRecord()
    first = evidence_record((FLAKY_ID,), (10,), found=(FLAKY_ID,))
    first_result = evidence_result(first)
    _note(evidence, (FLAKY_ID,), (10,), first, result=first_result)
    key = base_identity_key(identity())
    tolerated, entries, why = _judge(
        budgets=(0,),
        assumed_key=key,
        evidence=evidence,
        result=evidence_result(evidence_record((FLAKY_ID,), (0,))),
    )
    assert (tolerated, why) == (True, "tolerated")
    original = entries[0]["original"]
    assert entries[0]["source"] == "run_record"
    assert original["play"] == 1
    assert original["fingerprint"] == first.ids[0].evidence.fingerprint
    assert original["output_sha256"] == first.ids[0].evidence.output_sha256
    assert original["gate"] == "shipping" and original["tier_id"] == "t0"


def test_the_run_record_under_another_base_is_no_evidence():
    evidence = fgr.FlakyEvidenceRecord()
    _note(evidence, (FLAKY_ID,), (10,),
          evidence_record((FLAKY_ID,), (10,), found=(FLAKY_ID,)))
    tolerated, _entries, why = _judge(
        budgets=(0,),
        assumed_key=base_identity_key(identity()),
        evidence=evidence,
        result=evidence_result(
            evidence_record((FLAKY_ID,), (0,), commit="9" * 40)
        ),
    )
    assert (tolerated, why) == (False, "no_base_evidence")


def test_a_budget_zero_without_a_kept_original_is_no_evidence():
    tolerated, _entries, why = _judge(
        budgets=(0,),
        assumed_key=base_identity_key(identity()),
        result=evidence_result(evidence_record((FLAKY_ID,), (0,))),
    )
    assert (tolerated, why) == (False, "no_base_evidence")


@pytest.mark.parametrize(
    ("result", "why"),
    [
        (evidence_result(evidence_record((FLAKY_ID,), (10,))), "no_base_evidence"),
        (
            evidence_result(evidence_record(
                (FLAKY_ID,), (10,), status="base_unavailable", clean_after=False,
            )),
            "record_invalid",
        ),
        (
            evidence_result(
                evidence_record(
                    (FLAKY_ID,), (10,), status="base_unavailable",
                    clean_after=False,
                ),
                returncode=1,
            ),
            "base_unavailable",
        ),
        (
            evidence_result(evidence_record((FLAKY_ID,), (9,), found=(FLAKY_ID,))),
            "record_invalid",
        ),
        (
            evidence_result(evidence_record((OTHER_ID,), (10,), found=(OTHER_ID,))),
            "record_invalid",
        ),
        (
            dataclasses.replace(
                evidence_result(evidence_record((FLAKY_ID,), (10,), found=(FLAKY_ID,))),
                values={"returncode": 0.0},
            ),
            "record_invalid",
        ),
        (
            dataclasses.replace(
                evidence_result(evidence_record((FLAKY_ID,), (10,), found=(FLAKY_ID,))),
                raw_output=b"{",
            ),
            "record_invalid",
        ),
        (runner_result(0, {"returncode": 0.0}), "record_invalid"),
        (None, "record_invalid"),
    ],
)
def test_evidence_that_does_not_hold_fails_closed(result, why):
    tolerated, entries, reason = fgr.judge(
        ids=(FLAKY_ID,),
        budgets=(10,),
        assumed_key=None,
        evidence_result=result,
        evidence=fgr.FlakyEvidenceRecord(),
        replay=green_outcome(),
        failing=red_outcome(),
        earlier=_earlier(),
    )
    assert (tolerated, reason) == (False, why)
    assert entries[0]["source"] is None


def test_a_forged_evidence_play_is_refused():
    """Evidence naming a play that did not fail the id never parses."""

    record = evidence_record((FLAKY_ID,), (10,), found=(FLAKY_ID,))
    payload = record_payload(record)
    payload["plays"][0]["failing_ids"] = [OTHER_ID]
    tolerated, _entries, why = _judge(
        result=evidence_result(record, payload=payload),
    )
    assert (tolerated, why) == (False, "record_invalid")
    payload = record_payload(record)
    payload["plays"][0]["counted"] = False
    payload["plays"][0]["reason"] = "process_status"
    tolerated, _entries, why = _judge(
        result=evidence_result(record, payload=payload),
    )
    assert (tolerated, why) == (False, "record_invalid")


@pytest.mark.parametrize(
    ("replay", "why"),
    [
        (red_outcome(), "replay_red"),
        (
            BuildVerifyOutcome("dev_verify_unavailable", build=None, verify=None),
            "replay_red",
        ),
        (green_outcome(dev_verify_baseline_passed=0.0), "replay_red"),
        (green_outcome(dev_verify_new_failures=1.0), "replay_red"),
        (green_outcome(dev_verify_tests_run=31.0), "replay_test_set_differs"),
        (green_outcome(tests_skipped=9.0), "replay_test_set_differs"),
        (
            BuildVerifyOutcome("partial", build=None, verify=None),
            "replay_red",
        ),
        # A play that carries the base evidence mode's key is an evidence
        # play, never the gate's replay, whatever the key's value.
        (green_outcome(**{FLAKY_BASE_EVIDENCE_VALUE: 1.0}), "replay_red"),
        (green_outcome(**{FLAKY_BASE_EVIDENCE_VALUE: 0.0}), "replay_red"),
    ],
)
def test_a_replay_that_is_not_fully_green_fails_closed(replay, why):
    tolerated, _entries, reason = _judge(replay=replay)
    assert (tolerated, reason) == (False, why)


def test_a_replay_is_never_judged_without_one():
    tolerated, _entries, why = fgr.judge(
        ids=(FLAKY_ID,), budgets=(10,), assumed_key=None,
        evidence_result=evidence_result(
            evidence_record((FLAKY_ID,), (10,), found=(FLAKY_ID,))
        ),
        evidence=fgr.FlakyEvidenceRecord(), replay=None,
        failing=red_outcome(), earlier=_earlier(),
    )
    assert (tolerated, why) == (False, "replay_red")


def test_every_id_needs_its_own_evidence():
    ids = (FLAKY_ID, OTHER_ID)
    record = evidence_record(ids, (10, 10), found=(FLAKY_ID,))
    tolerated, entries, why = _judge(
        ids=ids, budgets=(10, 10), result=evidence_result(record),
    )
    assert (tolerated, why) == (False, "no_base_evidence")
    assert entries[0]["source"] == "fresh_base_plays"
    assert entries[1]["source"] is None


# ----------------------------------------------------------------------
# The gate record and the play key
# ----------------------------------------------------------------------


def test_the_gate_record_has_its_exact_shape():
    record = evidence_record((FLAKY_ID,), (10,), found=(FLAKY_ID,))
    result = evidence_result(record)
    _tolerated, entries, _why = _judge(result=result)
    gate_record = fgr.replay_record(
        gate="shipping",
        status="tolerated",
        reason="tolerated",
        ids=(FLAKY_ID,),
        earlier=_earlier(),
        failing=red_outcome(),
        budgets=(10,),
        evidence_result=result,
        evidence_entries=entries,
        replay=green_outcome(),
        workspace={
            "delta_unchanged": True,
            "candidate_unchanged": True,
            "scope_escapes": [],
            "integrity_error": None,
        },
    )
    assert set(gate_record) == {
        "schema_version", "gate", "status", "reason", "cap",
        "max_base_plays_per_id", "ids", "earlier_pass", "identity",
        "earlier_play", "failing_play", "evidence_call",
        "baseline_clean_after", "evidence", "replay_play",
        "workspace_after_replay",
    }
    assert gate_record["schema_version"] == "crucible.tier.flaky-gate-replay.v2"
    assert gate_record["cap"] == 3
    assert gate_record["max_base_plays_per_id"] == 10
    assert gate_record["earlier_pass"] == "derived_from_counts"
    assert gate_record["baseline_clean_after"] is True
    assert gate_record["evidence_call"]["record"] == record_payload(record)
    assert gate_record["failing_play"]["failing_test_ids"] == [FLAKY_ID]
    assert gate_record["failing_play"]["new_failures"] == 1
    assert gate_record["earlier_play"]["gate"] == "final"
    assert gate_record["replay_play"]["classification"] == "success"
    # Every nested mapping has its exact key set too.
    play_keys = {
        "classification", "returncode", "tests_run", "log_name",
        "stdout_sha256", "process_settlement_digest",
    }
    assert set(gate_record["identity"]) == {
        "candidate_diff_sha256", "candidate_paths", "base_treeish",
        "play_key", "tests_run",
    }
    assert set(gate_record["earlier_play"]) == play_keys | {"gate"}
    assert set(gate_record["failing_play"]) == play_keys | {
        "new_failures", "preexisting_failures", "failing_test_ids",
    }
    assert set(gate_record["replay_play"]) == play_keys | {
        "new_failures", "worsened_failures", "duration_s",
    }
    assert set(gate_record["evidence_call"]) == {
        "budgets", "returncode", "duration_s", "log_name", "stdout_sha256",
        "process_settlement_digest", "record",
    }
    runner_record = gate_record["evidence_call"]["record"]
    assert set(runner_record) == {
        "schema_version", "status", "clean_after", "base_identity",
        "max_plays_per_id", "plays", "ids",
    }
    assert set(runner_record["base_identity"]) == {
        "image_digest", "base_commit", "command_sha256", "language", "parser",
    }
    assert runner_record["plays"]
    for play in runner_record["plays"]:
        assert set(play) == {
            "index", "process_returncode", "counted", "reason",
            "parser_kind", "tests_run", "tests_failed", "output_sha256",
            "wall_seconds", "failing_ids", "failing_ids_truncated",
        }
    (runner_id,) = runner_record["ids"]
    assert set(runner_id) == {"id", "budget", "plays", "status", "evidence"}
    assert set(runner_id["evidence"]) == {
        "play", "fingerprint", "output_sha256", "parser_kind", "tests_run",
        "wall_seconds",
    }
    (entry,) = gate_record["evidence"]
    assert set(entry) == {"id", "source", "plays_used_in_run", "original"}
    assert entry["source"] == "fresh_base_plays"
    assert set(entry["original"]) == {"play", "fingerprint", "output_sha256"}
    assert set(gate_record["workspace_after_replay"]) == {
        "delta_unchanged", "candidate_unchanged", "scope_escapes",
        "integrity_error",
    }
    json.dumps(gate_record)
    with pytest.raises(ValueError):
        fgr.replay_record(
            gate="shipping", status="passed", reason="", ids=(FLAKY_ID,),
            earlier=_earlier(), failing=red_outcome(), budgets=None,
            evidence_result=None, evidence_entries=[], replay=None,
            workspace=None,
        )


def test_the_gate_record_of_a_run_record_source_has_its_exact_shape():
    evidence = fgr.FlakyEvidenceRecord()
    first = evidence_record((FLAKY_ID,), (10,), found=(FLAKY_ID,))
    _note(evidence, (FLAKY_ID,), (10,), first, result=evidence_result(first))
    result = evidence_result(evidence_record((FLAKY_ID,), (0,)))
    tolerated, entries, why = _judge(
        budgets=(0,),
        assumed_key=base_identity_key(identity()),
        evidence=evidence,
        result=result,
    )
    assert (tolerated, why) == (True, "tolerated")
    gate_record = fgr.replay_record(
        gate="shipping",
        status="tolerated",
        reason="tolerated",
        ids=(FLAKY_ID,),
        earlier=_earlier(),
        failing=red_outcome(),
        budgets=(0,),
        evidence_result=result,
        evidence_entries=entries,
        replay=green_outcome(),
        workspace=None,
    )
    (entry,) = gate_record["evidence"]
    assert set(entry) == {"id", "source", "plays_used_in_run", "original"}
    assert entry["source"] == "run_record"
    assert set(entry["original"]) == {
        "play", "fingerprint", "output_sha256", "runner_stdout_sha256",
        "runner_log_name", "process_settlement_digest", "gate", "tier_id",
    }
    (runner_id,) = gate_record["evidence_call"]["record"]["ids"]
    assert set(runner_id) == {"id", "budget", "plays", "status", "evidence"}
    assert runner_id["evidence"] is None
    assert gate_record["workspace_after_replay"] is None
    json.dumps(gate_record)


def test_a_play_key_that_cannot_be_formed_is_none():
    class _Broken:
        project_context = None

    assert fgr.play_key(
        _Broken(), None, slice_id="s", slice_directive=None, gate="dev_verify",
    ) is None
