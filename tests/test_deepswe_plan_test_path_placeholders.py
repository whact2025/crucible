# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The placeholder each runner accepts at a planned new test path."""

from __future__ import annotations

import pytest

from crucible.products.deepswe import plan_test_path_placeholders as table


_JEST = b'test("crucible placeholder", () => {});\n'
_VITEST = (
    b'import { test } from "vitest";\ntest("crucible placeholder", () => {});\n'
)


@pytest.mark.parametrize(
    ("kind", "path", "content", "adds"),
    [
        ("pytest", "tests/unit/test_new.py", b"", 0),
        ("mocha", "tests/new_tests.js", b"", 0),
        ("mocha", "tests/new_tests.cjs", b"", 0),
        ("mocha", "tests/new_tests.mjs", b"", 0),
        ("mocha", "tests/new_tests.jsx", b"", 0),
        ("mocha", "test/new.test.ts", b"export {};\n", 0),
        ("mocha", "test/new.test.tsx", b"export {};\n", 0),
        ("jest", "src/new.test.js", _JEST, 1),
        ("jest", "src/new.test.cjs", _JEST, 1),
        ("jest", "src/new.test.mjs", _JEST, 1),
        ("jest", "src/new.test.jsx", _JEST, 1),
        ("jest", "src/new.test.ts", _JEST, 1),
        ("jest", "src/NEW.TEST.TSX", _JEST, 1),
        ("vitest", "src/new.test.js", _VITEST, 1),
        ("vitest", "src/new.test.mjs", _VITEST, 1),
        ("vitest", "src/new.test.jsx", _VITEST, 1),
        ("vitest", "src/new.test.ts", _VITEST, 1),
        ("vitest", "src/new.test.tsx", _VITEST, 1),
        ("node-tap", "test/new.test.js", b"", 1),
        ("node-tap", "test/new.test.cjs", b"", 1),
        ("node-tap", "test/new.test.mjs", b"", 1),
        ("rust-libtest", "tests/new_case.rs", b"", 0),
    ],
)
def test_each_runner_gets_its_smallest_valid_placeholder(kind, path, content, adds):
    placeholder = table.placeholder_for(kind, path)

    assert placeholder is not None
    assert (placeholder.content, placeholder.adds_tests) == (content, adds)


@pytest.mark.parametrize(
    ("kind", "path"),
    [
        # A CommonJS file cannot import the Vitest test API safely.
        ("vitest", "src/new.test.cjs"),
        ("ava-tap", "test/new.test.js"),
        ("ava-tap", "test/new.test.ts"),
        ("lib0", "tests/new.tests.js"),
        ("go-json", "pkg/new_test.go"),
        # A suffix the runner's entry does not list.
        ("pytest", "tests/test_new.pyi"),
        ("node-tap", "test/new.test.ts"),
        ("rust-libtest", "tests/new_case.py"),
        # An unknown or unrecorded parser kind.
        ("unknown-runner", "tests/test_new.py"),
        (None, "tests/test_new.py"),
    ],
)
def test_no_safe_placeholder_is_none(kind, path):
    assert table.placeholder_for(kind, path) is None


def test_the_table_names_every_runner_the_outcome_parser_knows():
    from crucible.workflows._plan_test_path_probe import KNOWN_PARSER_KINDS

    assert set(table.PLACEHOLDERS) == KNOWN_PARSER_KINDS
    assert table.PLACEHOLDERS["vitest"][".cjs"] is None
    for kind in ("ava-tap", "lib0", "go-json"):
        assert table.PLACEHOLDERS[kind] == {}
    assert table.PLACEHOLDER_TABLE_VERSION == (
        "crucible.deepswe.test-path-placeholders.v1"
    )
