# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Added Go test files of a candidate may not depend on each other.

Each added test file that a gate's declared surface names must build without
the other test files the candidate added: it may not use top-level names
that only another added test file declares.  The scanner is a model-free
token scan that ignores build constraints; the runner lists the candidate's
new test files, reads each directory that holds two or more of them, and
fails the gate with the file and the names.  Hermetic: the contained
commands are answered by a scripted container.  All sources are made up.
"""

from __future__ import annotations

import base64
import io
import json
import re
import shlex
from pathlib import Path
from typing import Any

import pytest

from crucible.products.deepswe.runners import deepswe_dev_verify as dv
from crucible.products.deepswe.runners.dev_verify_outcome import (
    GoPackageClauseError,
    GoScanError,
    GoTestFileDependency,
    _go_tokens,
    go_file_facts,
    go_internal_package_clause,
    go_test_file_dependencies,
)

GO_GATE = "cd /app && go build ./... && go test -json ./..."
MODULE = "example.test/widget"
_IMAGE = "registry.test/image@sha256:" + "c" * 64
FIXTURE = (
    Path(__file__).parent / "fixtures" / "deepswe_go_test_deps_unchanged.json"
)


# --- the tokenizer ----------------------------------------------------------


def _kinds(source: str) -> list[tuple[str, str]]:
    return [(kind, text) for kind, text, _offset in _go_tokens(source)]


@pytest.mark.parametrize(
    ("line", "last"),
    [
        ("x", ("ident", "x")),
        ("1", ("lit", "1")),
        ('"s"', ("lit", '"s"')),
        ("f()", ("op", ")")),
        ("a[1]", ("op", "]")),
        ("T{}", ("op", "}")),
        ("return", ("keyword", "return")),
        ("i++", ("op", "++")),
    ],
)
def test_tokenizer_inserts_a_semicolon_at_a_newline_after(line, last):
    tokens = _kinds(line + "\nnext")
    position = tokens.index(last) if last in tokens else -1
    assert tokens[position + 1] == (";", "\n")


@pytest.mark.parametrize("line", ["f(a,", "x +", "x :=", "if x {"])
def test_tokenizer_inserts_no_semicolon_after_a_comma_or_operator(line):
    assert (";", "\n") not in _kinds(line + "\n")


def test_block_comment_across_a_newline_counts_as_one_and_one_line_does_not():
    assert _kinds("x /* a\n b */ y") == [
        ("ident", "x"), (";", "\n"), ("ident", "y"), (";", "\n"),
    ]
    assert _kinds("x /* a */ y") == [
        ("ident", "x"), ("ident", "y"), (";", "\n"),
    ]


def test_tokenizer_reads_every_number_form_as_one_literal():
    numbers = ["0x1p-2", "1_000", "0b1", "0o7", "1i", ".5", "1.e3", "0X1P+3",
               "1e-9", "0xE"]
    tokens = _kinds("x := " + " + ".join(numbers))
    assert [text for kind, text in tokens if kind == "lit"] == numbers


def test_tokenizer_reads_rune_escapes_raw_strings_and_tags():
    source = (
        "a := '\\''\n"
        "b := '\\x41'\n"
        "c := '\u00e9'\n"
        "d := `line one\nline two`\n"
        "type S struct { F int `json:\"f\"` }\n"
    )
    literals = [text for kind, text in _kinds(source) if kind == "lit"]
    assert literals == [
        "'\\''", "'\\x41'", "'\u00e9'", "`line one\nline two`",
        '`json:"f"`',
    ]


def test_tokenizer_reads_the_tilde_and_compound_operators():
    tokens = _kinds("f[T ~int | ~string](x...) <-ch &^= y ::")
    assert ("op", "~") in tokens
    assert ("op", "...") in tokens
    assert ("op", "<-") in tokens
    assert ("op", "&^=") in tokens
    assert tokens.count(("op", ":")) == 2


@pytest.mark.parametrize(
    "source",
    [
        'x := "open\n',
        "x := `open",
        "x := 'a\n",
        "x := ''",
        "x /* open",
        "x := 1 ? 2",
        'x := "a\\\nb"',
    ],
)
def test_tokenizer_refuses_text_that_is_not_go(source):
    with pytest.raises(GoScanError):
        _go_tokens(source)


# --- the declarations and uses of one file ----------------------------------


def test_every_kind_of_top_level_declaration_is_found():
    facts = go_file_facts(
        "package p\n"
        "func f() {}\n"
        "func g[T any](v T) T { return v }\n"
        "func (r *R) m() {}\n"
        "type A int\n"
        "type (\n\tB int\n\tC[T any] struct{}\n)\n"
        "var x, y = 1, 2\n"
        "var (\n\tz int\n\tw = 3\n)\n"
        "const (\n\tK = iota\n\tL\n)\n"
        "var _ = 4\n"
    )
    assert facts.top_level == frozenset(
        {"f", "g", "A", "B", "C", "x", "y", "z", "w", "K", "L"}
    )
    assert "m" in facts.members
    assert facts.methods == frozenset({("R", "m")})


def test_type_parameters_of_types_and_receivers_are_declarations():
    facts = go_file_facts(
        "package p\n"
        "type Set[K comparable, V any] struct{ items map[K]V }\n"
        "type Pair[T ~int | ~string] [2]T\n"
        "type Arr [N]int\n"
        "func (s *Set[K, V]) Add(k K, v V) {}\n"
    )
    assert {"K", "V", "T"} <= facts.own_names
    # An array length is a use, not a type parameter.
    assert "N" in facts.bare_uses
    assert "N" not in facts.own_names
    # So another added file's top-level ``K`` is never taken as used.
    assert _deps(
        {"a_test.go": "package p\nvar K, V, T = 1, 2, 3\n",
         "b_test.go": (
             "package p\n"
             "type Set[K comparable, V any] struct{ items map[K]V }\n"
             "func (s *Set[K, V]) Add(k K, v V) {}\n"
             "type Pair[T any] [2]T\n"
         )},
        added=("a_test.go", "b_test.go"), users=("b_test.go",),
    ) == ()
    assert ("Set", "Add") in facts.methods


def test_names_in_comments_strings_and_raw_strings_are_neither():
    facts = go_file_facts(
        "package p\n"
        "// helper()\n"
        "/* func other() {} */\n"
        'var s = "helper()"\n'
        "var r = `func another() {}`\n"
    )
    assert facts.top_level == frozenset({"s", "r"})
    assert not {"helper", "other", "another"} & facts.bare_uses


def test_keys_labels_slices_cases_and_selectors_are_told_apart():
    facts = go_file_facts(
        "package p\n"
        "func f(s []int, x X) {\n"
        "\tv := T{key: 1}\n"
        "\t_ = s[low:]\n"
        "\tswitch v {\n"
        "\tcase pick:\n"
        "\t}\n"
        "\t_ = x.field\n"
        "loop:\n"
        "\tfor {\n"
        "\t\tbreak loop\n"
        "\t}\n"
        "}\n"
    )
    assert "key" not in facts.bare_uses
    assert "loop" not in facts.bare_uses
    assert {"low", "pick", "T", "X"} <= facts.bare_uses
    assert "field" not in facts.bare_uses
    assert ("x", "field") in facts.selector_uses


def test_parameters_results_locals_and_receivers_are_own_names():
    facts = go_file_facts(
        "package p\n"
        "func f(a, b int, fn func(inner int) error) (n int, err error) {\n"
        "\tc, d := 1, 2\n"
        "\tvar e int\n"
        "\tconst g = 1\n"
        "\ttype h int\n"
        "\tfor i, j := range []int{} { _, _ = i, j }\n"
        "\treturn a + b + c + d + e + g, nil\n"
        "}\n"
        "func (r R) m() {}\n"
        "var lit = func(q int) (z int) { return q }\n"
    )
    assert {"a", "b", "fn", "inner", "n", "err", "c", "d", "e", "g", "h",
            "i", "j", "r", "q", "z"} <= facts.own_names
    assert facts.top_level == frozenset({"f", "lit"})


def test_unnamed_parameters_and_generic_types_are_uses():
    facts = go_file_facts(
        "package p\n"
        "func f(int, Opt, pkg.T, List[int]) {}\n"
    )
    assert {"Opt", "List", "int"} <= facts.bare_uses
    assert not {"Opt", "List"} & facts.own_names


def test_struct_fields_and_interface_methods_are_members():
    facts = go_file_facts(
        "package p\n"
        "type S struct {\n"
        "\ta, b int\n"
        "\tname string `json:\"name\"`\n"
        "\tEmbedded\n"
        "\t*Ptr\n"
        "\tother.Kind\n"
        "\tlist []Item\n"
        "}\n"
        "type I interface {\n"
        "\tRun(ctx Ctx) error\n"
        "\tBase\n"
        "\t~int | ~string\n"
        "}\n"
    )
    assert {"a", "b", "name", "list", "Run"} <= facts.members
    assert {"Embedded", "Ptr", "Item", "Base", "Ctx"} <= facts.bare_uses
    assert "ctx" in facts.own_names


def test_imports_are_read_with_their_local_names():
    facts = go_file_facts(
        "package p_test\n"
        "import (\n"
        '\t"testing"\n'
        '\tw "example.test/widget"\n'
        '\t. "example.test/dot"\n'
        '\t_ "example.test/side"\n'
        ")\n"
        'import "fmt"\n'
        "func TestX(t *testing.T) { fmt.Println(w.Peek) }\n"
    )
    assert facts.imports == (
        ("", "testing"), ("w", "example.test/widget"),
        (".", "example.test/dot"), ("_", "example.test/side"), ("", "fmt"),
    )
    assert ("w", "Peek") in facts.selector_uses


@pytest.mark.parametrize(
    "source",
    [
        "func f() {}\n",
        "package p\nimport (\n\t1\n)\n",
        "package p\nfunc f() {\n",
        "package p\nfunc f() )\n",
    ],
)
def test_a_file_that_is_not_go_raises(source):
    with pytest.raises(GoScanError):
        go_file_facts(source)


# --- dependencies between added test files ----------------------------------


A_HELPERS = (
    "//go:build slow\n\n"
    "package widget\n\n"
    "func mkGraph() int { return 1 }\n\n"
    "var wantText = \"x\"\n"
)
B_USES = (
    "package widget\n\n"
    'import "testing"\n\n'
    "func TestB(t *testing.T) {\n"
    "\tif mkGraph() != 1 || wantText == \"\" {\n"
    "\t\tt.Fatal()\n"
    "\t}\n"
    "}\n"
)
PRODUCTION = "package widget\n\ntype Graph struct{ size int }\n\nfunc peek() int { return 0 }\n"


def _deps(
    files: dict[str, str],
    *,
    added: tuple[str, ...],
    users: tuple[str, ...] | None = None,
    import_path: str | None = MODULE,
) -> tuple[GoTestFileDependency, ...]:
    return go_test_file_dependencies(
        {name: go_file_facts(text) for name, text in files.items()},
        added_tests=frozenset(added),
        users=frozenset(added if users is None else users),
        package_import_path=import_path,
    )


def test_helpers_used_from_another_added_file_are_a_dependency_behind_a_constraint():
    deps = _deps(
        {"a_test.go": A_HELPERS, "b_test.go": B_USES, "widget.go": PRODUCTION},
        added=("a_test.go", "b_test.go"),
        users=("b_test.go",),
    )
    assert deps == (GoTestFileDependency(
        user="b_test.go", declarers=("a_test.go",),
        names=("mkGraph", "wantText"), kind="same_package",
    ),)


def test_helpers_the_using_file_declares_itself_are_no_dependency():
    own = B_USES + "\nfunc mkGraph() int { return 1 }\n\nvar wantText = \"y\"\n"
    assert _deps(
        {"a_test.go": A_HELPERS, "b_test.go": own},
        added=("a_test.go", "b_test.go"),
    ) == ()


@pytest.mark.parametrize(
    "shadow",
    [
        "\tmkGraph := func() int { return 2 }\n\twantText := \"\"\n",
        "\tvar mkGraph = func() int { return 2 }\n\tvar wantText string\n",
    ],
)
def test_a_local_with_the_helper_name_is_the_files_own_name(shadow):
    source = B_USES.replace("\tif mkGraph", shadow + "\tif mkGraph")
    assert _deps(
        {"a_test.go": A_HELPERS, "b_test.go": source},
        added=("a_test.go", "b_test.go"),
    ) == ()


def test_a_parameter_with_the_helper_name_is_the_files_own_name():
    source = (
        "package widget\n"
        "func check(mkGraph func() int, wantText string) bool {\n"
        "\treturn mkGraph() == 1 && wantText != \"\"\n"
        "}\n"
    )
    assert _deps(
        {"a_test.go": A_HELPERS, "b_test.go": source},
        added=("a_test.go", "b_test.go"),
    ) == ()


def test_a_function_passed_as_a_value_is_a_use():
    source = "package widget\nvar build = run(mkGraph)\n"
    deps = _deps(
        {"a_test.go": A_HELPERS, "b_test.go": source},
        added=("a_test.go", "b_test.go"),
    )
    assert [(d.user, d.names) for d in deps] == [("b_test.go", ("mkGraph",))]


def test_a_name_an_existing_test_file_declares_is_no_dependency():
    assert _deps(
        {"a_test.go": A_HELPERS, "b_test.go": B_USES, "old_test.go": A_HELPERS},
        added=("a_test.go", "b_test.go"),
    ) == ()


def test_a_name_a_production_file_declares_is_no_dependency():
    source = "package widget\nvar n = peek()\n"
    assert _deps(
        {"a_test.go": A_HELPERS, "b_test.go": source, "widget.go": PRODUCTION},
        added=("a_test.go", "b_test.go"),
    ) == ()


EXPORT_TEST = "package widget\n\nvar Peek = peek\n"
EXTERNAL_USER = (
    "package widget_test\n\n"
    'import (\n\t"testing"\n\n\t"example.test/widget"\n)\n\n'
    "func TestPeek(t *testing.T) { _ = widget.Peek() }\n"
)


def test_an_external_selector_into_an_added_internal_test_file_is_a_dependency():
    deps = _deps(
        {"export_test.go": EXPORT_TEST, "peek_test.go": EXTERNAL_USER,
         "widget.go": PRODUCTION},
        added=("export_test.go", "peek_test.go"),
        users=("peek_test.go",),
    )
    assert deps == (GoTestFileDependency(
        user="peek_test.go", declarers=("export_test.go",),
        names=("Peek",), kind="selector",
    ),)


def test_an_external_selector_to_a_name_the_package_declares_is_none():
    production = PRODUCTION + "\nvar Peek = peek\n"
    assert _deps(
        {"export_test.go": "package widget\n\nvar Other = 1\n",
         "peek_test.go": EXTERNAL_USER, "widget.go": production},
        added=("export_test.go", "peek_test.go"),
    ) == ()


def test_an_aliased_import_is_followed_and_another_package_is_not():
    aliased = EXTERNAL_USER.replace(
        '\t"example.test/widget"', '\tw "example.test/widget"',
    ).replace("widget.Peek", "w.Peek")
    deps = _deps(
        {"export_test.go": EXPORT_TEST, "peek_test.go": aliased},
        added=("export_test.go", "peek_test.go"),
    )
    assert [d.kind for d in deps] == ["selector"]
    assert _deps(
        {"export_test.go": EXPORT_TEST, "peek_test.go": EXTERNAL_USER},
        added=("export_test.go", "peek_test.go"),
        import_path="example.test/elsewhere",
    ) == ()


def test_a_dot_import_makes_exported_names_bare_uses():
    dotted = (
        "package widget_test\n\n"
        'import . "example.test/widget"\n\n'
        "var got = Peek()\n"
    )
    deps = _deps(
        {"export_test.go": EXPORT_TEST, "peek_test.go": dotted},
        added=("export_test.go", "peek_test.go"),
    )
    assert deps == (GoTestFileDependency(
        user="peek_test.go", declarers=("export_test.go",),
        names=("Peek",), kind="dot_import",
    ),)


def test_an_internal_name_used_bare_without_a_dot_import_is_none():
    bare = "package widget_test\n\nvar got = Peek()\n"
    assert _deps(
        {"export_test.go": EXPORT_TEST, "peek_test.go": bare},
        added=("export_test.go", "peek_test.go"),
    ) == ()


def test_a_method_an_added_file_hangs_on_a_production_type_is_a_dependency():
    adds = "package widget\n\nfunc (g *Graph) reset() { g.size = 0 }\n"
    user = "package widget\n\nfunc clear(g *Graph) { g.reset() }\n"
    deps = _deps(
        {"a_test.go": adds, "b_test.go": user, "widget.go": PRODUCTION},
        added=("a_test.go", "b_test.go"),
        users=("b_test.go",),
    )
    assert deps == (GoTestFileDependency(
        user="b_test.go", declarers=("a_test.go",), names=("reset",),
        kind="method",
    ),)


def test_a_production_field_of_the_same_name_clears_the_method_rule():
    adds = "package widget\n\nfunc (g *Graph) reset() {}\n"
    user = "package widget\n\nfunc clear(o *Other) { o.reset() }\n"
    production = PRODUCTION + "\ntype Other struct{ reset func() }\n"
    assert _deps(
        {"a_test.go": adds, "b_test.go": user, "widget.go": production},
        added=("a_test.go", "b_test.go"),
    ) == ()


def test_ordinary_method_calls_never_fire_on_an_added_helper_type():
    adds = (
        "package widget\n\n"
        "type stubErr struct{}\n\n"
        "func (stubErr) Error() string { return \"stub\" }\n\n"
        "type fakeWriter struct{}\n\n"
        "func (fakeWriter) Write(p []byte) (int, error) { return len(p), nil }\n\n"
        "type recorder struct{}\n\n"
        "func (recorder) Run(name string) {}\n"
        "func (recorder) close() {}\n"
    )
    user = (
        "package widget\n\n"
        'import (\n\t"bytes"\n\t"errors"\n\t"testing"\n)\n\n'
        "func TestCalls(t *testing.T) {\n"
        "\terr := errors.New(\"x\")\n"
        "\t_ = err.Error()\n"
        "\tvar buf bytes.Buffer\n"
        "\tbuf.Write(nil)\n"
        "\tt.Run(\"sub\", func(t *testing.T) {})\n"
        "}\n"
    )
    assert _deps(
        {"a_test.go": adds, "b_test.go": user, "widget.go": PRODUCTION},
        added=("a_test.go", "b_test.go"),
    ) == ()


def test_an_exported_method_on_a_production_type_never_fires():
    adds = "package widget\n\nfunc (g *Graph) Error() string { return \"\" }\n"
    same = (
        "package widget\n\n"
        'import "errors"\n\n'
        "var msg = errors.New(\"x\").Error()\n"
    )
    assert _deps(
        {"a_test.go": adds, "b_test.go": same, "widget.go": PRODUCTION},
        added=("a_test.go", "b_test.go"),
    ) == ()
    # A known false negative: the receiver of a selector is not typed, so a
    # real use of the added exported method is not told from an ordinary
    # call of another type's method of the same name.
    external = (
        "package widget_test\n\n"
        'import "example.test/widget"\n\n'
        "func size(g *widget.Graph) string { return g.Error() }\n"
    )
    assert _deps(
        {"a_test.go": adds, "b_test.go": external, "widget.go": PRODUCTION},
        added=("a_test.go", "b_test.go"),
        users=("b_test.go",),
    ) == ()


EXPORTED_METHODS_ON_A_PRODUCTION_TYPE = (
    "package widget\n\n"
    "func (g *Graph) Run(name string) {}\n"
    "func (g *Graph) Error() string { return \"\" }\n"
    "func (g *Graph) Is(target error) bool { return false }\n"
    "func (g *Graph) Contains(s, sub string) bool { return false }\n"
    "func (g *Graph) Equal(a, b int) {}\n"
)


@pytest.mark.parametrize(
    "call",
    [
        't.Run("sub", func(t *testing.T) {})',
        "_ = err.Error()",
        "_ = errors.Is(err, err)",
        '_ = strings.Contains("ab", "a")',
        "assert.Equal(t, 1, 1)",
    ],
)
def test_ordinary_calls_from_an_external_package_never_fire(call):
    external = (
        "package widget_test\n\n"
        "import (\n"
        '\t"errors"\n\t"strings"\n\t"testing"\n\n'
        '\t"example.test/assert"\n\t"example.test/widget"\n'
        ")\n\n"
        "var _ widget.Graph\n\n"
        "func TestCalls(t *testing.T) {\n"
        '\terr := errors.New("x")\n'
        f"\t{call}\n"
        "}\n"
    )
    assert _deps(
        {
            "export_test.go": EXPORTED_METHODS_ON_A_PRODUCTION_TYPE,
            "b_test.go": external,
            "widget.go": PRODUCTION,
        },
        added=("export_test.go", "b_test.go"),
        users=("b_test.go",),
    ) == ()


def test_a_generator_of_another_package_in_the_directory_is_ignored():
    generator = (
        "//go:build ignore\n\n"
        "package main\n\n"
        "var Peek = 2\n\n"
        "func main() {}\n"
    )
    files = {
        "export_test.go": EXPORT_TEST,
        "peek_test.go": EXTERNAL_USER,
        "widget.go": PRODUCTION,
        "gen.go": generator,
    }
    facts = {name: go_file_facts(text) for name, text in files.items()}
    assert go_internal_package_clause(
        facts, frozenset({"export_test.go", "peek_test.go"}),
    ) == "widget"
    deps = _deps(files, added=("export_test.go", "peek_test.go"),
                 users=("peek_test.go",))
    assert [d.kind for d in deps] == ["selector"]


def test_added_internal_test_files_of_two_packages_raise():
    facts = {
        "a_test.go": go_file_facts("package widget\n"),
        "b_test.go": go_file_facts("package main\n"),
    }
    with pytest.raises(GoPackageClauseError, match="main, widget"):
        go_internal_package_clause(facts, frozenset(facts))


def test_only_the_users_are_checked_and_every_added_file_declares():
    deps = _deps(
        {"a_test.go": B_USES.replace("TestB", "TestA") + A_HELPERS.split(
            "package widget\n\n", 1)[1],
         "b_test.go": B_USES},
        added=("a_test.go", "b_test.go"),
        users=(),
    )
    assert deps == ()


# --- the scripted container -------------------------------------------------


def _record(action: str, test: str, package: str = MODULE) -> str:
    return json.dumps({"Action": action, "Package": package, "Test": test})


def _suite(*records: tuple[str, str]) -> str:
    return "\n".join(_record(*record) for record in records) + "\n"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


class DepsContainer:
    """Answer the commands of one Go gate run.

    ``files`` maps ``(container, path)`` to bytes, ``None`` (absent), an int
    (the single-file read's refusal status) or ``"symlink"``.  ``status`` is
    the candidate's ``git status --porcelain=v1 -z`` output.  ``suites``
    maps ``(container, tags)`` to ``(rc, stdout)``; ``lists`` maps
    ``(tags, package argument)`` to the ``go list`` line.
    """

    def __init__(
        self,
        *,
        files: dict[tuple[str, str], Any],
        suites: dict[tuple[str, str], tuple[int, str]],
        lists: dict[tuple[str, str], str] | None = None,
        status: str = "",
        status_rc: int = 0,
        directory_reply: dict[str, tuple[int, str]] | None = None,
    ) -> None:
        self.files = files
        self.suites = suites
        self.lists = lists or {}
        self.status = status
        self.status_rc = status_rc
        self.directory_reply = directory_reply or {}
        self.calls: list[tuple[str, str]] = []

    @staticmethod
    def tags(command: str) -> str:
        match = re.search(r" -tags (\S+)", command)
        return shlex.split(match.group(1))[0] if match else ""

    @staticmethod
    def kind(command: str) -> str:
        if "status --porcelain=v1" in command:
            return "status"
        if 'for f in "$dir"/*.go' in command:
            return "directory"
        if command.startswith("candidate="):
            return "read"
        if "TestGoFiles" in command:
            return "list"
        if "{{.ImportPath}}" in command:
            return "package"
        return "suite"

    def _directory(self, container_id: str, command: str) -> tuple[int, str, str]:
        quoted = re.search(r"^dir=(.+?)\n", command).group(1)
        absolute = shlex.split(quoted)[0]
        directory = absolute.removeprefix("/app").lstrip("/")
        if directory in self.directory_reply:
            rc, stdout = self.directory_reply[directory]
            return rc, stdout, ""
        lines = []
        for (container, path), content in sorted(self.files.items()):
            parent, _, name = path.rpartition("/")
            if (
                container != container_id or parent != directory
                or not name.endswith(".go") or content is None
            ):
                continue
            if content == "symlink":
                lines.append(f"symlink\t{_b64(name.encode())}")
            elif isinstance(content, int):
                lines.append(f"other\t{_b64(name.encode())}")
            elif len(content) > dv._MAX_GO_TEST_FILE_BYTES:
                lines.append(f"oversize\t{_b64(name.encode())}")
            else:
                lines.append(
                    f"file\t{_b64(name.encode())}\t{_b64(content)}"
                )
        return 0, "".join(line + "\n" for line in lines) + "end\n", ""

    def __call__(self, container_id, command, **_kwargs):
        self.calls.append((container_id, command))
        kind = self.kind(command)
        if kind == "status":
            return self.status_rc, self.status, ""
        if kind == "directory":
            return self._directory(container_id, command)
        if kind == "read":
            quoted = re.search(r"^candidate=(.+?); ", command).group(1)
            path = shlex.split(quoted)[0].removeprefix("/app/")
            content = self.files.get((container_id, path))
            if content is None:
                return 0, "absent\n", ""
            if content == "symlink":
                return 41, "", ""
            if isinstance(content, int):
                return content, "", ""
            if len(content) > dv._MAX_GO_TEST_FILE_BYTES:
                return 0, "oversize\n", ""
            return 0, "file\n" + _b64(content) + "\n", ""
        if kind == "list":
            argument = shlex.split(command)[-1]
            return 0, self.lists[(self.tags(command), argument)] + "\n", ""
        if kind == "package":
            return 0, MODULE + "\n", ""
        rc, stdout = self.suites[(container_id, self.tags(command))]
        return rc, stdout, ""

    def kinds(self) -> list[str]:
        return [self.kind(command) for _container, command in self.calls]


def _status(*entries: str) -> str:
    return "".join(entry + "\0" for entry in entries)


def _params(
    creates: tuple[str, ...] = ("a_test.go", "b_test.go"),
    *,
    surface: bool = True,
    setting: str | None = None,
    baseline: bool = True,
    files_in_scope: tuple[str, ...] = ("widget.go",),
) -> dict:
    metadata: dict[str, Any] = {"container_id": "candidate", "language": "go"}
    if baseline:
        metadata.update({
            "baseline_container_id": "baseline",
            "image_digest": _IMAGE,
            "base_commit": "d" * 40,
        })
    if setting is not None:
        metadata["dev_verify_go_test_file_deps"] = setting
    parameters: dict[str, Any] = {
        "role": "dev_verify",
        "deepswe_metadata": metadata,
    }
    if surface:
        parameters[dv.DECLARED_VERIFICATION_SURFACE_KEY] = {
            "schema_version": "crucible.declared-verification-surface.v1",
            "slices": [{
                "slice_id": "s1",
                "files_in_scope": list(files_in_scope),
                "creates_paths": list(creates),
            }],
        }
    return parameters


@pytest.fixture
def clean_base(monkeypatch, tmp_path):
    monkeypatch.setenv("CRUCIBLE_DEEPSWE_BASELINE_CACHE", str(tmp_path))
    monkeypatch.setattr(
        dv, "_probe_clean_baseline_container", lambda _b, **_k: "",
    )


def _run(monkeypatch, container: DepsContainer, parameters: dict):
    monkeypatch.setattr(dv, "_run_docker_exec", container)
    out = io.StringIO()
    rc = dv.main(stdin=io.StringIO(json.dumps({"parameters": parameters})),
                 stdout=out)
    payload = json.loads(out.getvalue())
    payload["wall_seconds"] = 0.0
    return rc, payload


def _evidence_unavailable(rc: int, values: dict) -> bool:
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


A_FILE = A_HELPERS.encode()
B_FILE = B_USES.encode()
WIDGET = PRODUCTION.encode()
OLD_SUITE = _suite(("pass", "TestOld"))
NEW_SUITE = _suite(("pass", "TestOld"), ("pass", "TestB"))
LIST_LINE = f"{MODULE}\told_test.go/a_test.go/b_test.go\t"


def _two_files(**overrides: Any) -> DepsContainer:
    options: dict[str, Any] = {
        "files": {
            ("candidate", "a_test.go"): A_FILE,
            ("candidate", "b_test.go"): B_FILE,
            ("candidate", "widget.go"): WIDGET,
            ("baseline", "widget.go"): WIDGET,
        },
        "suites": {
            ("candidate", ""): (0, NEW_SUITE),
            ("baseline", ""): (0, OLD_SUITE),
        },
        "lists": {("", "."): LIST_LINE},
        "status": _status("?? a_test.go", "?? b_test.go"),
    }
    options.update(overrides)
    return DepsContainer(**options)


def _unchanged_scenarios() -> dict[str, tuple[DepsContainer, dict]]:
    """Gates whose commands and records must equal the base's."""

    one = _two_files(status=_status("?? b_test.go"))
    one.files[("baseline", "a_test.go")] = A_FILE
    return {
        # The check is switched off: a dependency is not looked for.
        "off_with_a_dependency": (_two_files(), _params(setting="off")),
        # No surface (a clean preflight, a breach gate without binding).
        "go_without_a_surface": (_two_files(), _params(surface=False)),
        # A surface that names no Go test file: no file is ever checked.
        "surface_without_a_go_test_file": (
            _two_files(), _params(creates=()),
        ),
        # One added test file in its directory: one listing, nothing else.
        "one_added_test_file": (one, _params(creates=("b_test.go",))),
        # The gate command timed out: the check is skipped.
        "gate_timed_out": (
            _two_files(suites={
                ("candidate", ""): (124, _suite(("pass", "TestOld"))),
                ("baseline", ""): (0, OLD_SUITE),
            }),
            _params(),
        ),
    }


def _observe(monkeypatch, name: str) -> dict:
    container, parameters = _unchanged_scenarios()[name]
    rc, payload = _run(monkeypatch, container, parameters)
    return {"rc": rc, "calls": [list(call) for call in container.calls],
            "payload": payload}


# --- the check in a gate run -------------------------------------------------


def test_a_declared_file_using_another_added_files_helpers_fails_the_gate(
    monkeypatch, clean_base,
):
    container = _two_files()

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 1
    values = payload["values"]
    assert values["returncode"] == 1.0
    assert values["dev_verify_go_test_deps_directories_scanned"] == 1.0
    assert values["dev_verify_go_test_deps_added_test_files"] == 2.0
    assert values["dev_verify_go_test_deps_dependent_files"] == 1.0
    assert values["dev_verify_go_test_deps_names"] == 2.0
    assert values["dev_verify_go_test_deps_incomplete"] == 0.0
    # An ordinary failure the implementer repairs, never an unavailable gate.
    assert not _evidence_unavailable(rc, values)
    record = payload[dv.GO_TEST_FILE_DEPS_KEY]
    assert record["schema_version"] == dv.GO_TEST_FILE_DEPS_SCHEMA
    assert record["directories"] == [{
        "directory": "",
        "added_test_files": ["a_test.go", "b_test.go"],
        "checked_files": ["a_test.go", "b_test.go"],
        "import_path": None,
    }]
    assert record["dependencies"] == [{
        "user": "b_test.go", "declarers": ["a_test.go"],
        "kind": "same_package", "names": ["mkGraph", "wantText"],
    }]
    assert record["incomplete_files"] == []
    assert record["truncated"] is False
    output = payload["raw_output"]
    assert "[crucible added test files depend on each other]" in output
    assert (
        "  b_test.go: uses mkGraph, wantText declared only in a_test.go"
        in output
    )
    # The listing is the product's hermetic container Git, read only.
    status = [command for _c, command in container.calls
              if DepsContainer.kind(command) == "status"]
    assert len(status) == 1
    assert "/usr/bin/git" in status[0]
    assert "core.fsmonitor=false" in status[0]
    assert "GIT_OPTIONAL_LOCKS=0" in status[0]
    # The gate's own command is unchanged and runs first.
    assert container.calls[0] == ("candidate", GO_GATE)


def test_an_undeclared_added_file_is_a_declarer_found_by_the_listing(
    monkeypatch, clean_base,
):
    container = _two_files()

    rc, payload = _run(monkeypatch, container, _params(creates=("b_test.go",)))

    assert rc == 1
    record = payload[dv.GO_TEST_FILE_DEPS_KEY]
    assert record["directories"][0]["checked_files"] == ["b_test.go"]
    assert record["dependencies"][0]["declarers"] == ["a_test.go"]


def test_helpers_declared_in_the_using_file_pass(monkeypatch, clean_base):
    own = B_FILE + b"\nfunc mkGraph() int { return 2 }\n\nvar wantText = \"y\"\n"
    container = _two_files()
    container.files[("candidate", "b_test.go")] = own

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 0
    assert payload["values"]["dev_verify_go_test_deps_dependent_files"] == 0.0
    assert payload[dv.GO_TEST_FILE_DEPS_KEY]["dependencies"] == []
    assert "depend on each other" not in payload["raw_output"]


def test_test_files_in_different_directories_are_not_read(
    monkeypatch, clean_base,
):
    container = _two_files(
        status=_status("?? a_test.go", "?? sub/b_test.go"),
        lists={("", "."): LIST_LINE,
               ("", "./sub"): f"{MODULE}/sub\tb_test.go\t"},
    )
    container.files[("candidate", "sub/b_test.go")] = B_FILE

    rc, payload = _run(
        monkeypatch, container, _params(creates=("a_test.go", "sub/b_test.go")),
    )

    assert dv.GO_TEST_FILE_DEPS_KEY not in payload
    assert "directory" not in container.kinds()
    assert not any(key.startswith("dev_verify_go_test_deps")
                   for key in payload["values"])
    assert rc != 2


@pytest.mark.parametrize(
    ("base_holds_it", "expected_rc"), [(False, 1), (True, 0)],
)
def test_a_declared_file_absent_from_the_clean_base_counts_as_added(
    monkeypatch, clean_base, base_holds_it, expected_rc,
):
    # ``a_test.go`` is tracked in the candidate's index, so not listed.
    container = _two_files(status=_status("?? b_test.go"))
    if base_holds_it:
        container.files[("baseline", "a_test.go")] = A_FILE

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == expected_rc
    if base_holds_it:
        assert dv.GO_TEST_FILE_DEPS_KEY not in payload
    else:
        assert payload[dv.GO_TEST_FILE_DEPS_KEY]["dependencies"][0][
            "declarers"] == ["a_test.go"]


def test_a_file_that_is_not_go_is_incomplete_when_the_gate_already_failed(
    monkeypatch, clean_base,
):
    container = _two_files(suites={
        ("candidate", ""): (1, "# example.test/widget\nsyntax error\n"),
        ("baseline", ""): (0, OLD_SUITE),
    })
    container.files[("candidate", "b_test.go")] = b"package widget\nvar s = \"open\n"

    rc, payload = _run(monkeypatch, container, _params())

    assert rc != 0
    values = payload["values"]
    assert values["dev_verify_go_test_deps_incomplete"] == 1.0
    assert values.get("dev_verify_go_test_deps_unavailable") is None
    record = payload[dv.GO_TEST_FILE_DEPS_KEY]
    assert record["incomplete_files"][0]["path"] == "b_test.go"
    assert "could not be read or scanned as Go" in payload["raw_output"]


def test_a_scan_failure_on_a_gate_that_passed_is_unavailable(
    monkeypatch, clean_base,
):
    container = _two_files()
    container.files[("candidate", "b_test.go")] = (
        b"package widget\nvar s = \"open\n"
    )

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_go_test_deps_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert _evidence_unavailable(rc, values)


def test_an_unreadable_added_file_is_incomplete_and_a_production_one_is_not(
    monkeypatch, clean_base,
):
    container = _two_files()
    container.files[("candidate", "b_test.go")] = "symlink"
    container.files[("candidate", "zz.go")] = b"\xff\xfe not utf-8"

    rc, payload = _run(monkeypatch, container, _params())

    assert rc in {1, 2}
    record = payload[dv.GO_TEST_FILE_DEPS_KEY]
    assert {"path": "b_test.go", "reason": "a symbolic link"} in record[
        "incomplete_files"]
    assert {"path": "zz.go", "reason": "not UTF-8 text"} in record[
        "unread_files"]
    assert payload["values"]["dev_verify_go_test_deps_incomplete"] == 1.0


@pytest.mark.parametrize(
    "container_options",
    [
        {"status_rc": 128},
        {"status": "?? a_test.go"},  # not terminated
        {"status": _status("?x")},
        {"status": _status("?? ../escape_test.go", "?? b_test.go")},
        {"status": _status("R  b_test.go")},  # rename without its source
        {"directory_reply": {"": (0, "file\tnot base64!\t\nend\n")}},
        {"directory_reply": {"": (0, "file\tYS5nbw==\tAAAA\n")}},  # no end
        {"directory_reply": {"": (44, "")}},
    ],
)
def test_a_listing_or_transfer_that_does_not_behave_is_unavailable(
    monkeypatch, clean_base, container_options,
):
    container = _two_files(**container_options)

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_go_test_deps_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert "status=runner_error" in payload["raw_output"]


def test_a_rename_entry_and_ignored_directories_are_not_new_test_files(
    monkeypatch, clean_base,
):
    container = _two_files(status=_status(
        "R  a_test.go", "old_test.go", "?? b_test.go",
        "?? testdata/x_test.go", "?? vendor/y_test.go", "?? _skip/z_test.go",
        "?? .hidden_test.go", "M  widget.go",
    ))

    rc, payload = _run(monkeypatch, container, _params(creates=("b_test.go",)))

    assert rc == 0
    assert dv.GO_TEST_FILE_DEPS_KEY not in payload


def test_the_attack_file_is_never_checked_but_still_declares(
    monkeypatch, clean_base,
):
    attack = (
        b"package widget\n\nimport \"testing\"\n\n"
        b"func attackHelper() int { return 1 }\n\n"
        b"func TestAttack(t *testing.T) { _ = mkGraph() }\n"
    )
    # A gate with a surface and no breach keys (a settlement, clean-final or
    # final gate) that still holds the attack file, which uses a helper of a
    # declared added test file: no finding.
    container = _two_files(status=_status("?? a_test.go", "?? breach_test.go"))
    container.files[("candidate", "breach_test.go")] = attack

    rc, payload = _run(monkeypatch, container, _params(creates=("a_test.go",)))

    assert rc == 0
    assert payload[dv.GO_TEST_FILE_DEPS_KEY]["dependencies"] == []
    assert payload[dv.GO_TEST_FILE_DEPS_KEY]["directories"][0][
        "checked_files"] == ["a_test.go"]
    # A declared candidate file that leans on the attack file is a finding.
    leaning = b"package widget\n\nvar n = attackHelper()\n"
    container = _two_files(status=_status("?? a_test.go", "?? breach_test.go"))
    container.files[("candidate", "breach_test.go")] = attack
    container.files[("candidate", "a_test.go")] = leaning

    rc, payload = _run(monkeypatch, container, _params(creates=("a_test.go",)))

    assert rc == 1
    assert payload[dv.GO_TEST_FILE_DEPS_KEY]["dependencies"] == [{
        "user": "a_test.go", "declarers": ["breach_test.go"],
        "kind": "same_package", "names": ["attackHelper"],
    }]


def test_an_external_test_file_through_an_added_export_file_is_found(
    monkeypatch, clean_base,
):
    container = _two_files(
        status=_status("?? export_test.go", "?? peek_test.go"),
        lists={("", "."): f"{MODULE}\texport_test.go\tpeek_test.go"},
        suites={
            ("candidate", ""): (
                0, _suite(("pass", "TestOld"), ("pass", "TestPeek")),
            ),
            ("baseline", ""): (0, OLD_SUITE),
        },
    )
    container.files.update({
        ("candidate", "export_test.go"): EXPORT_TEST.encode(),
        ("candidate", "peek_test.go"): EXTERNAL_USER.encode(),
    })
    del container.files[("candidate", "a_test.go")]
    del container.files[("candidate", "b_test.go")]

    rc, payload = _run(
        monkeypatch, container,
        _params(creates=("export_test.go", "peek_test.go")),
    )

    assert rc == 1
    record = payload[dv.GO_TEST_FILE_DEPS_KEY]
    assert record["directories"][0]["import_path"] == MODULE
    assert record["dependencies"] == [{
        "user": "peek_test.go", "declarers": ["export_test.go"],
        "kind": "selector", "names": ["Peek"],
    }]
    assert "exported only by export_test.go" in payload["raw_output"]


def test_added_internal_test_files_of_two_packages_are_incomplete(
    monkeypatch, clean_base,
):
    container = _two_files()
    container.files[("candidate", "a_test.go")] = b"package other\n"

    rc, payload = _run(monkeypatch, container, _params())

    assert rc == 1
    record = payload[dv.GO_TEST_FILE_DEPS_KEY]
    assert record["incomplete_files"] == [{
        "path": ".",
        "reason": "added internal test files declare different packages: "
                  "other, widget",
    }]


def test_a_gate_that_timed_out_stays_a_retriable_failure(
    monkeypatch, clean_base,
):
    container, parameters = _unchanged_scenarios()["gate_timed_out"]

    rc, payload = _run(monkeypatch, container, parameters)

    assert rc == 124
    values = payload["values"]
    assert values["dev_verify_go_test_deps_skipped_after_timeout"] == 1.0
    assert values.get("dev_verify_infrastructure_unavailable", 0.0) == 0.0
    assert not _evidence_unavailable(rc, values)
    assert "status" not in container.kinds()


def test_the_setting_off_runs_no_new_command_and_a_bad_value_is_refused(
    monkeypatch, clean_base,
):
    container = _two_files()
    rc, payload = _run(monkeypatch, container, _params(setting="off"))
    assert rc == 0
    assert "status" not in container.kinds()
    assert dv.GO_TEST_FILE_DEPS_KEY not in payload

    container = _two_files()
    rc, payload = _run(monkeypatch, container, _params(setting="on"))
    assert rc == 1

    container = _two_files()
    rc, payload = _run(monkeypatch, container, _params(setting="maybe"))
    assert rc == 2
    values = payload["values"]
    assert values["dev_verify_runner_configuration_unavailable"] == 1.0
    assert values["dev_verify_infrastructure_unavailable"] == 1.0
    assert "status" not in container.kinds()


def test_the_message_never_asks_to_drop_tests_and_is_capped():
    dependencies = [
        {"user": f"dir/user{index:02d}_test.go",
         "declarers": ["dir/helpers_test.go"], "kind": "same_package",
         "names": [f"name{n}" for n in range(15)]}
        for index in range(30)
    ]
    message = dv._go_test_file_deps_message(
        dependencies=dependencies, incomplete=[], unread=[],
    )
    assert not re.search(r"delete|remove|move", message, re.IGNORECASE)
    assert len(message) <= dv._MAX_TESTDEPS_MESSAGE_CHARS
    assert "and 5 more" in message  # names per entry
    assert re.search(r"\.\.\. and \d+ more", message)
    assert "Keep every test you added." in message


def test_paths_are_quoted_as_data(monkeypatch, clean_base):
    directory = "a b/$(touch x)"
    container = _two_files(
        status=_status(
            f"?? {directory}/a_test.go", f"?? {directory}/b_test.go",
        ),
        lists={("", f"./{directory}"): (
            f"{MODULE}/sub\ta_test.go/b_test.go\t"
        )},
    )
    container.files.update({
        ("candidate", f"{directory}/a_test.go"): A_FILE,
        ("candidate", f"{directory}/b_test.go"): B_FILE,
    })

    rc, payload = _run(
        monkeypatch, container,
        _params(creates=(f"{directory}/a_test.go", f"{directory}/b_test.go")),
    )

    reads = [command for _c, command in container.calls
             if DepsContainer.kind(command) == "directory"]
    assert reads and reads[0].startswith(
        "dir=" + shlex.quote(f"/app/{directory}") + "\n"
    )
    assert payload[dv.GO_TEST_FILE_DEPS_KEY]["dependencies"][0]["user"] == (
        f"{directory}/b_test.go"
    )
    assert rc != 2


@pytest.mark.parametrize("name", sorted(json.loads(FIXTURE.read_text())))
def test_commands_and_records_equal_the_base_where_nothing_is_checked(
    monkeypatch, clean_base, name,
):
    """Recorded from the base before this check existed."""

    expected = json.loads(FIXTURE.read_text())[name]
    observed = _observe(monkeypatch, name)

    expected_calls = [tuple(call) for call in expected["calls"]]
    observed_calls = [tuple(call) for call in observed["calls"]]
    expected_payload = expected["payload"]
    if name == "one_added_test_file":
        # The one listing that tells one added test file from two.
        listing = [call for call in observed_calls
                   if DepsContainer.kind(call[1]) == "status"]
        assert len(listing) == 1
        observed_calls.remove(listing[0])
    if name == "gate_timed_out":
        expected_payload = json.loads(json.dumps(expected_payload))
        expected_payload["values"][
            "dev_verify_go_test_deps_skipped_after_timeout"] = 1.0
    assert observed["rc"] == expected["rc"]
    assert observed_calls == expected_calls
    assert json.dumps(observed["payload"], sort_keys=True) == json.dumps(
        expected_payload, sort_keys=True,
    )
