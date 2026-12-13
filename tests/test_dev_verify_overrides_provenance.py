# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Offline source audit of the gate settings' provenance rule.

The rule lives in the docstring of
``products/deepswe/dev_verify_overrides.py``: every entry of its four
mappings states its visible ground in one ``# Ground: <kind>: <text>``
comment line directly above its key. This audit checks the form only. It
cannot check that a ground is true, that a measurement was made, or that a
filter name comes from the visible repository; review does that.

The entries whose line carries ``none-stated-yet`` are pinned by their
count, never by their keys: the count may only go down, and an entry that
gains a real ground lowers it in the same change.
"""

from __future__ import annotations

import ast
import io
import re
import shlex
import tokenize
from pathlib import Path, PurePosixPath

import pytest

from crucible.products.deepswe import dev_verify_overrides


_ROOT = Path(__file__).resolve().parents[1]
_MODULE = _ROOT / "products" / "deepswe" / "dev_verify_overrides.py"
_DOCUMENT = _ROOT / "docs" / "workflows" / "deepswe.md"

_MAPPINGS = (
    "_TASK_OVERRIDES",
    "_JAVASCRIPT_PROBE_PROFILES",
    "_GO_TEST_FORMS",
    "_REPO_OVERRIDES",
)
_KINDS = frozenset({
    "repository-configuration",
    "measured-unchanged",
    "public-description",
    "none-stated-yet",
})
_NO_GROUND_KIND = "none-stated-yet"
# The exact number of entries with no stated ground. It may only go down.
_NO_GROUND_COUNT = 8
_GROUND_RE = re.compile(r"# Ground: (?P<kind>[a-z-]+): (?P<text>\S.*)")
_CLOSED_WORDS = ("hidden", "solution", "grader", "reward", "oracle")
_CODE_SUFFIXES = (
    ".py", ".js", ".mjs", ".cjs", ".jsx", ".ts", ".tsx", ".mts", ".cts",
    ".rs", ".go",
)
# Closing brackets, quotes and punctuation stripped from a word's end before
# the suffix test.
_WORD_TAIL = ")]}\"';,&|"
_MAX_SKIP_TESTS = 2
_MAX_EXCLUDE_PACKAGES = 2


def _comments(source: str, *, own_line: bool = False) -> dict[int, str]:
    """Line number to comment text, for every comment token.

    With ``own_line``, only comments that are the first token of their line:
    a trailing comment after a value is never a Ground line of the next key.
    """

    return {
        token.start[0]: token.string
        for token in tokenize.generate_tokens(io.StringIO(source).readline)
        if token.type == tokenize.COMMENT
        and (not own_line or not token.line[: token.start[1]].strip())
    }


def _entry_keys(source: str) -> list[tuple[str, str, int]]:
    """(mapping, key, line) for every key of the four mappings."""

    keys: list[tuple[str, str, int]] = []
    for node in ast.parse(source).body:
        if not isinstance(node, ast.AnnAssign | ast.Assign):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        names = [t.id for t in targets if isinstance(t, ast.Name)]
        if not names or names[0] not in _MAPPINGS:
            continue
        assert isinstance(node.value, ast.Dict), names[0]
        for key in node.value.keys:
            assert isinstance(key, ast.Constant) and isinstance(key.value, str)
            keys.append((names[0], key.value, key.lineno))
    return keys


def _ground_problems(source: str) -> list[str]:
    """Every way the source misses the one-line-per-entry form."""

    comments = _comments(source, own_line=True)
    keys = _entry_keys(source)
    problems: list[str] = []
    found = {mapping for mapping, _key, _line in keys}
    problems += [f"mapping missing: {name}" for name in _MAPPINGS if name not in found]
    owned: set[int] = set()
    for mapping, key, line in keys:
        block: list[int] = []
        above = line - 1
        while above in comments:
            block.append(above)
            above -= 1
        grounds = [n for n in block if comments[n].startswith("# Ground:")]
        owned.update(grounds)
        if block[:1] != grounds[:1] or len(grounds) != 1:
            problems.append(f"{mapping}[{key!r}]: not one Ground line directly above")
            continue
        match = _GROUND_RE.fullmatch(comments[grounds[0]].rstrip())
        if match is None or match["kind"] not in _KINDS:
            problems.append(f"{mapping}[{key!r}]: Ground line has no closed kind")
    stray = [
        n for n, text in _comments(source).items() if "Ground:" in text and n not in owned
    ]
    problems += [f"line {n}: Ground line belongs to no entry" for n in stray]
    return problems


def _no_ground_count(source: str) -> int:
    comments = _comments(source, own_line=True)
    return sum(
        1
        for _mapping, _key, line in _entry_keys(source)
        if (m := _GROUND_RE.fullmatch(comments.get(line - 1, "").rstrip()))
        and m["kind"] == _NO_GROUND_KIND
    )


def _closed_words_in_comments(source: str) -> list[str]:
    return [
        word
        for text in _comments(source).values()
        for word in _CLOSED_WORDS
        if re.search(rf"\b{word}", text, re.IGNORECASE)
    ]


def _cd_head_problem(command: str) -> str | None:
    """Why a command does not begin with ``cd /app[/<rel>] &&``, or None."""

    words = shlex.split(command)
    if len(words) < 3 or words[0] != "cd" or words[2] != "&&":
        return "does not begin with cd <folder> &&"
    target = words[1]
    if target == "/app":
        return None
    relative = target.removeprefix("/app/")
    if (
        relative == target
        or not relative
        or PurePosixPath(relative).as_posix() != relative
        or any(part in {".", ".."} for part in relative.split("/"))
    ):
        return f"cd target is not /app or a folder beneath it: {target!r}"
    return None


def _code_file_words(words: list[str]) -> list[str]:
    """Words that end with a code suffix (after any ``::`` test id part,
    with closing brackets, quotes and punctuation stripped from the end).

    A small conservative reading for this audit; the guard's own token rule
    may replace it.
    """

    return [
        w
        for w in words
        if w.split("::", 1)[0].rstrip(_WORD_TAIL).endswith(_CODE_SUFFIXES)
    ]


def _command_entries() -> list[tuple[str, str]]:
    return [
        *(("task", c) for c in dev_verify_overrides._TASK_OVERRIDES.values()),
        *(("repository", c) for c in dev_verify_overrides._REPO_OVERRIDES.values()),
    ]


# ---- the live module ---------------------------------------------------


def test_every_entry_has_exactly_one_ground_line_directly_above_its_key():
    source = _MODULE.read_text(encoding="utf-8")
    assert _entry_keys(source)
    assert _ground_problems(source) == []


def test_the_entries_without_a_stated_ground_are_pinned_by_count():
    source = _MODULE.read_text(encoding="utf-8")
    assert _no_ground_count(source) == _NO_GROUND_COUNT


def test_no_comment_of_the_module_uses_a_closed_word():
    source = _MODULE.read_text(encoding="utf-8")
    assert _closed_words_in_comments(source) == []


def test_every_command_entry_begins_with_cd_to_the_application_folder():
    problems = [
        (kind, problem)
        for kind, command in _command_entries()
        if (problem := _cd_head_problem(command)) is not None
    ]
    assert problems == []


def test_no_command_entry_or_probe_profile_names_a_code_file():
    words = [w for _kind, c in _command_entries() for w in shlex.split(c)]
    for profile in dev_verify_overrides._JAVASCRIPT_PROBE_PROFILES.values():
        words += list(profile.executable)
        words += shlex.split(profile.setup_command)
    assert words
    assert len(_code_file_words(words)) == 0


def test_go_forms_and_probe_profiles_stay_within_the_present_bounds():
    for form in dev_verify_overrides._GO_TEST_FORMS.values():
        assert len(form.skip_tests) <= _MAX_SKIP_TESTS
        assert len(form.exclude_packages) <= _MAX_EXCLUDE_PACKAGES
    for profile in dev_verify_overrides._JAVASCRIPT_PROBE_PROFILES.values():
        assert profile.workdir == "/app" or profile.workdir.startswith("/app/")


def test_the_rule_is_written_in_the_module_and_the_workflow_document():
    docstring = ast.get_docstring(ast.parse(_MODULE.read_text(encoding="utf-8")))
    document = _DOCUMENT.read_text(encoding="utf-8")
    for text in (" ".join((docstring or "").split()), " ".join(document.split())):
        assert "# Ground: <kind>: <text>" in text
        for kind in _KINDS:
            assert kind in text
        assert "An entry does not list test files" in text


# ---- the audit itself, on made-up entries -------------------------------

_MADE_UP = '''\
_TASK_OVERRIDES: dict[str, str] = {
    # Ground: measured-unchanged: made-up count 3 passed (2000-01-01).
    "made-up-task": "cd /app && make check",
}
_JAVASCRIPT_PROBE_PROFILES: dict[str, object] = {
    # Ground: none-stated-yet: no visible ground is stated yet.
    "made-up-profile": None,
}
_GO_TEST_FORMS: dict[str, object] = {
    # a note
    # Ground: repository-configuration: the made-up Makefile names it.
    "example/go-project": None,
}
_REPO_OVERRIDES: dict[str, str] = {
    # Ground: none-stated-yet: no visible ground is stated yet.
    "example/project": "cd /app/pkg && make check",
}
'''


def test_made_up_module_meets_the_form():
    assert _ground_problems(_MADE_UP) == []
    assert _no_ground_count(_MADE_UP) == 2


@pytest.mark.parametrize(
    ("before", "after", "expected"),
    [
        (
            '    # Ground: measured-unchanged: made-up count 3 passed (2000-01-01).\n',
            "",
            "not one Ground line directly above",
        ),
        (
            "measured-unchanged: made-up",
            "guessed: made-up",
            "Ground line has no closed kind",
        ),
        (
            "    # Ground: repository-configuration: the made-up Makefile names it.\n",
            "    # Ground: repository-configuration: the made-up Makefile names it.\n"
            "    # a note below the ground\n",
            "not one Ground line directly above",
        ),
        (
            "    # a note\n",
            "    # Ground: public-description: a second line.\n",
            "not one Ground line directly above",
        ),
        (
            "_REPO_OVERRIDES",
            "_OTHER_OVERRIDES",
            "mapping missing: _REPO_OVERRIDES",
        ),
        (
            "}\n_JAVASCRIPT",
            "}\n# Ground: public-description: of nothing.\n_JAVASCRIPT",
            "belongs to no entry",
        ),
    ],
)
def test_made_up_module_missing_the_form_is_caught(before, after, expected):
    source = _MADE_UP.replace(before, after, 1)
    assert source != _MADE_UP
    problems = _ground_problems(source)
    assert any(expected in problem for problem in problems), problems


def test_a_trailing_comment_is_not_the_ground_line_of_the_next_key():
    source = _MADE_UP.replace(
        '    "made-up-task": "cd /app && make check",\n',
        '    "made-up-task": "cd /app && make check",'
        "  # Ground: none-stated-yet: trailing.\n"
        '    "made-up-task-2": "cd /app && make check",\n',
    )
    problems = _ground_problems(source)
    expected = "_TASK_OVERRIDES['made-up-task-2']: not one Ground line directly above"
    assert expected in problems, problems
    assert not any("'made-up-task'" in problem for problem in problems), problems
    assert any("belongs to no entry" in problem for problem in problems), problems


def test_a_further_entry_without_a_ground_changes_the_count():
    source = _MADE_UP.replace(
        "    # Ground: measured-unchanged: made-up count 3 passed (2000-01-01).\n",
        "    # Ground: none-stated-yet: no visible ground is stated yet.\n",
    )
    assert _no_ground_count(source) == 3


def test_closed_words_are_found_in_comments_only():
    source = (
        '"""A docstring may say solution."""\n'
        "VALUE = 1  # an Oracle of made-up facts\n"
        "# the grader's folder\n"
    )
    assert sorted(_closed_words_in_comments(source)) == ["grader", "oracle"]


@pytest.mark.parametrize(
    ("command", "fine"),
    [
        ("cd /app && npx jest", True),
        ("cd /app/packages/made-up && pnpm test", True),
        ("npx jest", False),
        ("cd /tmp && npx jest", False),
        ("cd /application && npx jest", False),
        ("cd /app/../etc && make", False),
        ("cd /app; make", False),
    ],
)
def test_cd_head_reading(command, fine):
    assert (_cd_head_problem(command) is None) is fine


def test_code_file_reading_is_conservative():
    words = shlex.split(
        "cd /app && npx jest made/up/one.test.ts --x=y made_up.py::case "
        "made-up-pattern ./... test:types"
    )
    assert _code_file_words(words) == ["made/up/one.test.ts", "made_up.py::case"]


def test_code_file_reading_strips_closing_brackets_quotes_and_punctuation():
    words = shlex.split(
        "cd /app && made-up-run made/up/two.js; "
        '"$(test -f made/up/three.mjs && echo made/up/three.mjs)" '
        "'made/up/four.rs' made-up-word)"
    )
    assert _code_file_words(words) == [
        "made/up/two.js;",
        "$(test -f made/up/three.mjs && echo made/up/three.mjs)",
        "made/up/four.rs",
    ]
