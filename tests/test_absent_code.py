# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The absence form of a Rust attack test and its code-checked proof."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from crucible.common.runners import absent_code as ac

FILE = "quill/tests/breach_round.rs"
AID = "intent_store_purge_entry"
SIBLING = "intent_store_reset_flag_boundary"
TEST_IDS = {AID: f"test_{AID}", SIBLING: f"test_{SIBLING}"}
BINDING = frozenset(ac.identifier_tokens(
    "The store exposes purge_with_scope on a StoreHandle."
))

ABSENT_NODE = (
    "// CRUCIBLE-ABSENT: purge_with_scope, StoreHandle\n"
    "#[test]\n"
    f"fn test_{AID}() {{\n"
    "    use quill::{purge_with_scope, StoreHandle};\n"
    "    let handle = StoreHandle::open();\n"
    "    assert!(purge_with_scope(&handle, \"}\").is_ok());\n"
    "}\n"
)
SIBLING_NODE = (
    "#[test]\n"
    f"fn test_{SIBLING}() {{\n"
    "    assert_eq!(quill::reset_flag(), 0);\n"
    "}\n"
)
SOURCE = "use quill as _;\n\n" + ABSENT_NODE + "\n" + SIBLING_NODE
# The marker is line 3, the closing brace of the node line 9.
FIRST, LAST = 3, 9


def _nodes(source: str = SOURCE) -> dict[str, ac.AbsenceNode]:
    nodes, error = ac.rust_absence_nodes(source, TEST_IDS)
    assert error is None
    return nodes


def _message(
    code: str | None,
    text: str,
    *,
    line: int = 6,
    file: str = FILE,
    children: tuple[str, ...] = (),
) -> str:
    spans = (
        []
        if file is None
        else [{
            "file_name": file,
            "line_start": line,
            "line_end": line,
            "is_primary": True,
        }]
    )
    return json.dumps({
        "reason": "compiler-message",
        "message": {
            "level": "error",
            "message": text,
            "code": None if code is None else {"code": code},
            "spans": spans,
            "children": [
                {"level": "help", "message": child, "spans": []}
                for child in children
            ],
        },
    })


FINISHED = json.dumps({"reason": "build-finished", "success": False})
WARNING = json.dumps({
    "reason": "compiler-message",
    "message": {
        "level": "warning",
        "message": "unused import",
        "code": None,
        "spans": [],
        "children": [],
    },
})
ABORTING = _message(None, "aborting due to 2 previous errors", file=None)


def _diagnostics(*lines: str, returncode: int = 101) -> dict:
    return ac.parse_cargo_json_diagnostics(
        "\n".join(lines) + "\n", returncode, test_file=FILE,
    )


def _proving() -> dict:
    return _diagnostics(
        WARNING,
        _message("E0432", "unresolved imports `quill::purge_with_scope`, "
                 "`quill::StoreHandle`", line=6),
        _message("E0433", "failed to resolve: use of undeclared type "
                 "`StoreHandle`", line=7),
        ABORTING,
        FINISHED,
    )


def _prove(
    diagnostics: object = None,
    *,
    nodes: dict | None = None,
    binding: dict | None = None,
    source_tokens: frozenset[str] | None = frozenset({"reset_flag"}),
):
    return ac.absence_proof(
        _nodes() if nodes is None else nodes,
        _proving() if diagnostics is None else diagnostics,
        test_file=FILE,
        binding_tokens={AID: BINDING} if binding is None else binding,
        source_tokens=source_tokens,
    )


# ----------------------------------------------------------------------
# The form
# ----------------------------------------------------------------------


def test_one_marker_directly_above_the_test_is_one_node() -> None:
    nodes = _nodes()

    assert list(nodes) == [AID]
    node = nodes[AID]
    assert node.names == ("StoreHandle", "purge_with_scope")
    assert node.test_id == f"test_{AID}"
    assert SOURCE[node.start:node.end] == ABSENT_NODE
    assert (node.first_line, node.last_line) == (FIRST, LAST)


def test_a_file_without_the_marker_has_no_node() -> None:
    assert ac.rust_absence_nodes(SIBLING_NODE, TEST_IDS) == ({}, None)


def _with_node(node: str) -> str:
    return "use quill as _;\n\n" + node + "\n" + SIBLING_NODE


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            _with_node(ABSENT_NODE.replace(
                "purge_with_scope, StoreHandle",
                ", ".join(f"name_{index}" for index in range(17)),
            )),
            id="seventeen_names",
        ),
        pytest.param(
            _with_node(ABSENT_NODE.replace("StoreHandle\n", "purge_with_scope\n", 1)),
            id="duplicate_name",
        ),
        pytest.param(
            _with_node(ABSENT_NODE.replace("StoreHandle\n", "Store-Handle\n", 1)),
            id="non_identifier",
        ),
        pytest.param(
            _with_node(ABSENT_NODE.replace(
                "purge_with_scope, StoreHandle", "n" * 65,
            )),
            id="name_too_long",
        ),
        pytest.param(
            _with_node("    " + ABSENT_NODE),
            id="indented",
        ),
        pytest.param(
            _with_node(ABSENT_NODE.replace("\n#[test]", "\n\n#[test]", 1)),
            id="blank_line_between",
        ),
        pytest.param(
            _with_node(ABSENT_NODE.replace(
                "#[test]\n", '#[test]\n#[ignore = "SAFETY: no"]\n', 1,
            )),
            id="above_ignore",
        ),
        pytest.param(
            _with_node(ABSENT_NODE.replace(
                "#[test]\n", "#[test]\n#[should_panic]\n", 1,
            )),
            id="above_should_panic",
        ),
        pytest.param(
            _with_node("// CRUCIBLE-ABSENT: other_name\n" + ABSENT_NODE),
            id="two_markers",
        ),
        pytest.param(
            SOURCE + "\n// CRUCIBLE-ABSENT: purge_with_scope\n",
            id="stray_marker_above_nothing",
        ),
        pytest.param(
            SOURCE + "\n// CRUCIBLE-ABSENT: purge_with_scope\nfn helper() {}\n",
            id="stray_marker_above_a_helper",
        ),
        pytest.param(
            _with_node(ABSENT_NODE.replace(
                "    let handle",
                f"    fn test_{SIBLING}() {{}}\n    let handle",
                1,
            )),
            id="node_holds_another_admitted_fn",
        ),
        pytest.param(
            _with_node(ABSENT_NODE) + f"\nfn test_{AID}() {{}}\n",
            id="node_defined_twice",
        ),
        pytest.param(
            _with_node(ABSENT_NODE.replace(
                "// CRUCIBLE-ABSENT: purge_with_scope, StoreHandle",
                "// CRUCIBLE-ABSENT:",
            )),
            id="no_names",
        ),
    ],
)
def test_malformed_forms_refuse_the_whole_file(source: str) -> None:
    assert ac.rust_absence_nodes(source, TEST_IDS) == ({}, "malformed_form")


def test_a_marker_of_an_earlier_round_or_tier_is_ignored() -> None:
    earlier = (
        "// CRUCIBLE-ABSENT: open_ledger\n"
        "#[test]\n"
        "fn test_ledger_open_boundary() {\n"
        "    use quill::open_ledger;\n"
        "    open_ledger();\n"
        "}\n\n"
    )

    nodes, error = ac.rust_absence_nodes(earlier + SOURCE, TEST_IDS)

    assert error is None
    assert list(nodes) == [AID]
    assert nodes[AID].first_line == FIRST + 7
    # Alone, the earlier node is not a node of this round.
    assert ac.rust_absence_nodes(earlier + SIBLING_NODE, TEST_IDS) == ({}, None)


def test_doc_lines_between_the_marker_and_the_test_are_allowed() -> None:
    source = _with_node(ABSENT_NODE.replace(
        "\n#[test]", "\n/// Purges one scope.\n#[test]", 1,
    ))

    assert list(_nodes(source)) == [AID]


# ----------------------------------------------------------------------
# Names an error reports
# ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("code", "message", "names"),
    [
        ("E0425", "cannot find function `purge_with_scope` in this scope",
         ("purge_with_scope",)),
        ("E0425", "cannot find value `scope_limit` in this scope",
         ("scope_limit",)),
        ("E0425", "cannot find function `purge_with_scope` in crate `quill`",
         ("purge_with_scope",)),
        ("E0433", "failed to resolve: use of undeclared type `StoreHandle`",
         ("StoreHandle",)),
        ("E0433", "failed to resolve: could not find `purge` in `quill`",
         ("purge",)),
        ("E0433", "failed to resolve: use of undeclared crate or module "
         "`ledger`", ("ledger",)),
        ("E0412", "cannot find type `StoreHandle` in this scope",
         ("StoreHandle",)),
        ("E0422", "cannot find struct, variant or union type `PurgeScope` in "
         "this scope", ("PurgeScope",)),
        ("E0432", "unresolved import `quill::purge_with_scope`",
         ("purge_with_scope",)),
        ("E0432", "unresolved imports `quill::purge_with_scope`, "
         "`quill::StoreHandle`", ("purge_with_scope", "StoreHandle")),
        ("E0599", "no method named `purge_with_scope` found for struct "
         "`Store` in the current scope", ("purge_with_scope",)),
        ("E0599", "no function or associated item named `open` found for "
         "struct `Store` in the current scope", ("open",)),
        ("E0603", "function `purge` is private", None),
        ("E0308", "mismatched types", None),
        ("E0282", "type annotations needed", None),
        (None, "expected one of `.`, `;`", None),
        ("E0425", "cannot find value in this scope", None),
        ("E0425", "cannot find value `a b` in this scope", None),
    ],
)
def test_absent_names_of_reads_only_unresolved_codes(
    code: str | None, message: str, names: tuple[str, ...] | None,
) -> None:
    assert ac.absent_names_of(code, message) == names


# ----------------------------------------------------------------------
# The proof
# ----------------------------------------------------------------------


def test_errors_naming_exactly_the_listed_names_inside_the_node_prove() -> None:
    proof, reason, line = _prove()

    assert (reason, line) == (None, None)
    assert proof == {AID: (
        {"code": "E0432", "name": "StoreHandle", "line": 6},
        {"code": "E0432", "name": "purge_with_scope", "line": 6},
        {"code": "E0433", "name": "StoreHandle", "line": 7},
    )}


def test_a_listed_name_never_reported_refuses() -> None:
    diagnostics = _diagnostics(
        _message("E0432", "unresolved import `quill::purge_with_scope`"),
        FINISHED,
    )

    assert _prove(diagnostics)[1] == "listed_name_not_unresolved"


def test_an_unlisted_name_inside_the_node_refuses() -> None:
    diagnostics = _diagnostics(
        _message("E0432", "unresolved imports `quill::purge_with_scope`, "
                 "`quill::StoreHandle`, `quill::open_scope`"),
        FINISHED,
    )

    assert _prove(diagnostics)[1] == "name_not_listed"


def test_a_file_level_error_is_outside_every_node_and_names_its_line() -> None:
    diagnostics = _diagnostics(
        _message("E0432", "unresolved import `quill::purge_with_scope`",
                 line=1),
        FINISHED,
    )

    assert _prove(diagnostics)[1:] == ("error_outside_absence_node", 1)


def test_an_error_in_the_sibling_node_is_outside_every_node() -> None:
    diagnostics = _diagnostics(
        _message("E0432", "unresolved import `quill::purge_with_scope`"),
        _message("E0425", "cannot find function `reset_flag` in crate "
                 "`quill`", line=13),
        FINISHED,
    )

    assert _prove(diagnostics)[1:] == ("error_outside_absence_node", 13)


@pytest.mark.parametrize(
    "child",
    [
        "a function with a similar name exists: `purge_within_scope`",
        "similarly named function `purge_within_scope` defined here",
        "consider importing this function: `crate::store::purge_with_scope`",
        "function `purge_with_scope` exists but is inaccessible",
        "the item is implemented but not in scope",
        "perhaps you want to import `purge_with_scope`",
        "the item is configured out",
    ],
)
def test_a_compiler_note_about_an_existing_item_refuses(child: str) -> None:
    diagnostics = _diagnostics(
        _message("E0432", "unresolved imports `quill::purge_with_scope`, "
                 "`quill::StoreHandle`", children=(child,)),
        FINISHED,
    )

    assert _prove(diagnostics)[1] == "compiler_suggests_existing_item"


def test_a_private_item_is_not_absent() -> None:
    diagnostics = _diagnostics(
        _message("E0603", "function `purge_with_scope` is private"),
        FINISHED,
    )

    assert _prove(diagnostics)[1] == "unexpected_error_code"


def test_a_name_any_source_holds_refuses() -> None:
    assert _prove(
        source_tokens=frozenset({"reset_flag", "StoreHandle"}),
    )[1] == "name_in_source"


def test_a_source_scan_over_its_caps_refuses() -> None:
    assert _prove(source_tokens=None)[1] == "source_scan_too_large"


def test_names_must_be_in_the_bound_requirement_text() -> None:
    assert _prove(binding={AID: frozenset({"purge_with_scope"})})[1] == (
        "name_not_in_authority"
    )


def test_without_a_bound_requirement_the_proof_is_refused() -> None:
    assert _prove(binding={AID: None})[1] == "no_authority"
    assert _prove(binding={})[1] == "no_authority"


@pytest.mark.parametrize(
    "diagnostics",
    [
        pytest.param(
            _diagnostics(_message("E0425", "cannot find function `x`"),
                         FINISHED, returncode=1),
            id="returncode",
        ),
        pytest.param(
            _diagnostics(_message("E0425", "cannot find function `x`")),
            id="no_build_finished",
        ),
        pytest.param(
            _diagnostics(
                *(
                    _message("E0425", "cannot find function `purge_with_scope`")
                    for _ in range(ac.MAX_ERRORS + 1)
                ),
                FINISHED,
            ),
            id="too_many_errors",
        ),
        pytest.param(
            _diagnostics("{not json", FINISHED),
            id="bad_json_line",
        ),
    ],
)
def test_incomplete_diagnostics_refuse(diagnostics: dict) -> None:
    assert diagnostics["complete"] is False
    assert _prove(diagnostics)[1] == "diagnostics_incomplete"


@pytest.mark.parametrize(
    "diagnostics",
    [
        None,
        {"schema_version": ac.ABSENCE_DIAGNOSTICS_SCHEMA},
        "text",
    ],
)
def test_missing_or_misshapen_diagnostics_refuse(diagnostics: object) -> None:
    assert ac.absence_proof(
        _nodes(), diagnostics, test_file=FILE,
        binding_tokens={AID: BINDING}, source_tokens=frozenset(),
    )[1] == "diagnostics_missing"


def test_diagnostics_of_another_file_or_without_errors_refuse() -> None:
    other = ac.parse_cargo_json_diagnostics(
        _message("E0425", "cannot find function `x`") + "\n" + FINISHED,
        101,
        test_file="other/tests/breach_round.rs",
    )
    assert _prove(other)[1] == "diagnostics_missing"
    assert _prove(_diagnostics(ABORTING, FINISHED))[1] == "diagnostics_missing"


def test_an_error_in_another_file_refuses() -> None:
    diagnostics = _diagnostics(
        _message("E0425", "cannot find function `purge_with_scope`",
                 file="quill/src/lib.rs"),
        FINISHED,
    )

    assert _prove(diagnostics)[1] == "error_outside_test_file"


def test_a_primary_location_under_app_is_the_same_file() -> None:
    diagnostics = _diagnostics(
        _message("E0432", "unresolved imports `quill::purge_with_scope`, "
                 "`quill::StoreHandle`", file=f"/app/{FILE}"),
        FINISHED,
    )

    proof, reason, _line = _prove(diagnostics)
    assert reason is None and proof is not None


def test_one_unprovable_node_refuses_the_whole_set() -> None:
    second = (
        "// CRUCIBLE-ABSENT: reset_scope\n"
        + SIBLING_NODE.replace("quill::reset_flag()", "quill::reset_scope()")
    )
    source = "use quill as _;\n\n" + ABSENT_NODE + "\n" + second
    nodes = _nodes(source)
    assert sorted(nodes) == sorted(TEST_IDS)
    diagnostics = _diagnostics(
        _message("E0432", "unresolved imports `quill::purge_with_scope`, "
                 "`quill::StoreHandle`", line=4),
        _message("E0425", "cannot find function `reset_scope` in crate "
                 "`quill`", line=14),
        FINISHED,
    )

    proof, reason, _line = _prove(
        diagnostics,
        nodes=nodes,
        binding={AID: BINDING, SIBLING: frozenset()},
    )

    assert proof is None and reason == "name_not_in_authority"
    proof, reason, _line = _prove(
        diagnostics,
        nodes=nodes,
        binding={AID: BINDING, SIBLING: frozenset({"reset_scope"})},
    )
    assert reason is None and sorted(proof) == sorted(TEST_IDS)


# ----------------------------------------------------------------------
# Hold-out, SAFETY nodes, the brace matcher, the source scan, the parser
# ----------------------------------------------------------------------


def test_hold_out_removes_only_the_node_spans() -> None:
    source = "use quill as _;\n\n\n\n" + ABSENT_NODE + "\n\n\n" + SIBLING_NODE
    nodes = _nodes(source)

    held = ac.hold_out(source, nodes)

    assert held == "use quill as _;\n\n\n\n" + "\n\n\n" + SIBLING_NODE
    restored = held[:nodes[AID].start] + ABSENT_NODE + held[nodes[AID].start:]
    assert hashlib.sha256(restored.encode()).digest() == hashlib.sha256(
        source.encode()
    ).digest()


SAFETY_NODE = (
    "// The store must expose purge_with_scope and StoreHandle, which this\n"
    "// tier has not built.\n"
    "#[test]\n"
    '#[ignore = "SAFETY: needs purge_scope_limit, not built"]\n'
    f"fn test_{AID}() {{\n"
    "    let not_observed = 1;\n"
    "    assert_eq!(not_observed, 1);\n"
    "}\n"
)


def _safety_names(node_file: str, binding: frozenset[str], source: frozenset[str]):
    node = ac.rust_node_text_with_comments(node_file, f"test_{AID}")
    assert node is not None
    return ac.safety_node_absent_names(
        node, node_file, binding, source,
        exclude=frozenset({f"test_{AID}", AID}),
    )


def test_a_safety_node_naming_absent_bound_items_in_comments_is_found() -> None:
    binding = BINDING | {"purge_scope_limit"}

    assert _safety_names(SAFETY_NODE, binding, frozenset()) == (
        "StoreHandle", "purge_scope_limit", "purge_with_scope",
    )
    # Present in source, or not in the bound text: nothing.
    assert _safety_names(
        SAFETY_NODE, binding,
        frozenset({"StoreHandle", "purge_scope_limit", "purge_with_scope"}),
    ) == ()
    assert _safety_names(SAFETY_NODE, frozenset({"not_observed"}), frozenset()) == ()


def test_a_safety_node_whose_identifiers_compiled_is_not_refused() -> None:
    # A hang guard that uses a standard item and a local, both named by the
    # requirement and its comment: they resolved, so they are not absent.
    node = (
        "// Guard with catch_unwind and max_depth.\n"
        "#[test]\n"
        '#[ignore = "SAFETY: may not terminate"]\n'
        f"fn test_{AID}() {{\n"
        "    let max_depth = 3;\n"
        "    let _ = std::panic::catch_unwind(|| max_depth);\n"
        "}\n"
    )
    binding = ac.identifier_tokens("Recursion stops at max_depth; catch_unwind.")

    assert _safety_names(node, binding, frozenset()) == ()


def test_node_text_includes_comment_lines_and_needs_one_definition() -> None:
    assert ac.rust_node_text_with_comments(SAFETY_NODE, f"test_{AID}") == (
        SAFETY_NODE.rstrip("\n")
    )
    assert ac.rust_node_text_with_comments(
        SAFETY_NODE + SAFETY_NODE, f"test_{AID}",
    ) is None
    assert ac.rust_node_text_with_comments(SAFETY_NODE, "test_other") is None


@pytest.mark.parametrize(
    "source",
    [
        'fn a() { let s = r#"}{"#; }',
        "fn a() { let c = '}'; let d = '\\''; }",
        "fn a<'a>(x: &'a str) { { x } }",
        "fn a() { /* } /* nested */ { */ let x = 1; }",
        'fn a() { let s = "\\"}"; // }\n }',
        "fn a() { b(r\"}\"); }",
    ],
)
def test_brace_end_matches_the_workflow_matcher(source: str) -> None:
    from crucible.workflows.breach import _match_delim

    brace = source.index("{")
    assert ac.rust_brace_end(source, brace) == _match_delim(
        source, brace, "{", "}", "rust",
    )


def test_source_scan_excludes_generated_files_and_build_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / "quill" / "src").mkdir(parents=True)
    (tmp_path / "quill" / "tests").mkdir()
    (tmp_path / "target" / "debug").mkdir(parents=True)
    (tmp_path / "quill" / "src" / "lib.rs").write_text(
        "// mentions reset_flag\npub fn open() {}\n", encoding="utf-8",
    )
    (tmp_path / FILE).write_text("fn purge_with_scope() {}\n", encoding="utf-8")
    (tmp_path / "target" / "debug" / "gen.rs").write_text(
        "fn StoreHandle() {}\n", encoding="utf-8",
    )
    (tmp_path / "notes.txt").write_text("StoreHandle\n", encoding="utf-8")

    tokens = ac.source_token_index(tmp_path, (FILE,))

    assert tokens is not None
    assert {"reset_flag", "open", "mentions"} <= tokens
    assert not {"purge_with_scope", "StoreHandle"} & tokens
    monkeypatch.setattr(ac, "SOURCE_SCAN_MAX_FILES", 0)
    assert ac.source_token_index(tmp_path, (FILE,)) is None
    monkeypatch.setattr(ac, "SOURCE_SCAN_MAX_FILES", 10)
    monkeypatch.setattr(ac, "SOURCE_SCAN_MAX_BYTES", 5)
    assert ac.source_token_index(tmp_path, (FILE,)) is None


def test_cargo_json_is_read_into_an_exact_bounded_record() -> None:
    record = _diagnostics(
        "   Compiling quill v0.1.0",
        WARNING,
        _message("E0425", "cannot find function `purge_with_scope` in crate "
                 "`quill`", children=("x" * 600,)),
        ABORTING,
        FINISHED,
    )

    assert record == {
        "schema_version": ac.ABSENCE_DIAGNOSTICS_SCHEMA,
        "test_file": FILE,
        "returncode": 101,
        "complete": True,
        "errors": [
            {
                "code": "E0425",
                "message": "cannot find function `purge_with_scope` in crate "
                "`quill`",
                "file": FILE,
                "line_start": 6,
                "line_end": 6,
                "children": [
                    {"level": "help", "message": "x" * 512, "files": []},
                ],
            },
            {
                "code": None,
                "message": "aborting due to 2 previous errors",
                "file": None,
                "line_start": None,
                "line_end": None,
                "children": [],
            },
        ],
    }
    assert ac.validate_absence_diagnostics(record) is record


def test_oversized_diagnostics_are_incomplete() -> None:
    lines = [
        _message("E0425", "cannot find function `purge_with_scope` " + "y" * 500,
                 children=tuple("z" * 500 for _ in range(8)))
        for _ in range(20)
    ]
    record = _diagnostics(*lines, FINISHED)

    assert record["complete"] is False
    assert record["errors"] == []
    assert _prove(record)[1] == "diagnostics_incomplete"


def test_validation_refuses_an_extra_key() -> None:
    record = _proving()
    with pytest.raises(ValueError):
        ac.validate_absence_diagnostics({**record, "extra": 1})
    with pytest.raises(ValueError):
        ac.validate_absence_diagnostics({
            **record,
            "errors": [{**record["errors"][0], "line_start": True}],
        })
