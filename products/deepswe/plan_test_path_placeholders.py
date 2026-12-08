# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The placeholder file the test-path probe writes at a planned test path.

A placeholder is the smallest file the project's own test runner accepts at
that path. It carries no content of a model's; the planner chooses only its
location. ``adds_tests`` is the most tests the placeholder can add to the
run. A parser kind or suffix with no entry, or an entry of ``None``, has no
safe placeholder: the probe of that candidate is then inconclusive.
"""

from __future__ import annotations

import dataclasses
import posixpath
from collections.abc import Mapping


PLACEHOLDER_TABLE_VERSION = "crucible.deepswe.test-path-placeholders.v1"


@dataclasses.dataclass(frozen=True)
class Placeholder:
    content: bytes
    adds_tests: int


_EMPTY = Placeholder(b"", 0)
_TS_MODULE = Placeholder(b"export {};\n", 0)
# Jest and Vitest fail a test file that declares no test.
_JEST_TEST = Placeholder(b'test("crucible placeholder", () => {});\n', 1)
_VITEST_TEST = Placeholder(
    b'import { test } from "vitest";\ntest("crucible placeholder", () => {});\n',
    1,
)
# node --test counts a file that declares no test as at most one passing test.
_NODE_TAP_FILE = Placeholder(b"", 1)

PLACEHOLDERS: Mapping[str, Mapping[str, Placeholder | None]] = {
    "pytest": {".py": _EMPTY},
    "mocha": {
        ".js": _EMPTY,
        ".cjs": _EMPTY,
        ".mjs": _EMPTY,
        ".jsx": _EMPTY,
        ".ts": _TS_MODULE,
        ".tsx": _TS_MODULE,
    },
    "jest": {
        suffix: _JEST_TEST
        for suffix in (".js", ".cjs", ".mjs", ".jsx", ".ts", ".tsx")
    },
    "vitest": {
        ".js": _VITEST_TEST,
        ".mjs": _VITEST_TEST,
        ".jsx": _VITEST_TEST,
        ".ts": _VITEST_TEST,
        ".tsx": _VITEST_TEST,
        # A CommonJS file cannot import the test API safely.
        ".cjs": None,
    },
    "node-tap": {".js": _NODE_TAP_FILE, ".cjs": _NODE_TAP_FILE, ".mjs": _NODE_TAP_FILE},
    # An empty integration target compiles with no test.
    "rust-libtest": {".rs": _EMPTY},
    # No form is known to be safe for these runners.
    "ava-tap": {},
    "lib0": {},
    "go-json": {},
}


def placeholder_for(parser_kind: str | None, path: str) -> Placeholder | None:
    """The placeholder for ``path`` under ``parser_kind``, or ``None``."""

    if parser_kind is None:
        return None
    suffix = posixpath.splitext(path)[1].casefold()
    return PLACEHOLDERS.get(parser_kind, {}).get(suffix)


__all__ = [
    "PLACEHOLDERS",
    "PLACEHOLDER_TABLE_VERSION",
    "Placeholder",
    "placeholder_for",
]
