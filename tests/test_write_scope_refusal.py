# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The tool result of a write refused by the write-authorization check.

When the write-authorization check refuses a path, the write tools keep the
refusal's existing start and add one fixed sentence and the call's own write
scope and exact write scope.  The same sentence is given for every refusal of
that check, a path under the deny scope included, and no deny-scope entry is
listed.  Every other refusal (a link, version-control metadata, a resolver
error) keeps its existing text.  The in-process tools and the isolated
mutation host give the same text.
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from assay import Invocation
from crucible.backends.openai_compat import OpenAIBackend
from crucible.tools import ToolContext, composite
from crucible.tools import _isolated_mutation_host as host_module
from crucible.tools._dispatch_budget import ProgressBoundedMutatingToolSet
from crucible.tools._isolated_mutation_host import (
    IsolatedMutationHost,
    build_isolated_toolset_spec,
)
from crucible.tools.source import build_source_tools
from crucible.tools.write import build_write_tools
from tests.test_backends_openai_compat import _stub_response, _tool_call


SENTENCE = "The path is outside the write scope of this call."
_TEXT_TOOLS = frozenset({"write_source", "apply_patch"})
_HOST_ERRORS = (
    host_module.MutationHostProtocolError,
    host_module.MutationHostQualificationError,
    host_module.MutationHostLifecycleError,
)


def _today(path: str) -> str:
    return f"Error: cannot resolve write path for '{path}'"


def _expected(
    path: str,
    scope: tuple[str, ...],
    exact: tuple[str, ...] = (),
) -> str:
    return (
        f"{_today(path)}. {SENTENCE} Write scope: {json.dumps(list(scope))}; "
        f"exact write scope: {json.dumps(list(exact))}."
    )


def _ctx(
    root: Path,
    *,
    scope: tuple[str, ...] = ("pkg",),
    exact: tuple[str, ...] = (),
    deny: tuple[str, ...] = (),
    path_resolver=None,
) -> ToolContext:
    return ToolContext(
        workspace_root=root,
        repo_root=root,
        write_scope=scope,
        write_exact_scope=exact,
        write_deny_scope=deny,
        path_resolver=path_resolver,
    )


def _in_process(ctx: ToolContext, name: str, arguments: dict) -> str:
    return build_write_tools(ctx).dispatch(name, arguments)


def _host(ctx: ToolContext, name: str, arguments: dict) -> str:
    toolset = composite(
        build_source_tools(ctx),
        build_write_tools(ctx).filter_to(_TEXT_TOOLS),
    )
    spec = build_isolated_toolset_spec(toolset, expected_write_names=_TEXT_TOOLS)
    host = IsolatedMutationHost(
        spec,
        invocation_deadline=time.monotonic() + 60.0,
    )
    host.start()
    try:
        return host.dispatch(name, arguments)
    finally:
        host.stop()


_COPIES = pytest.mark.parametrize("dispatch", [_in_process, _host], ids=["in_process", "host"])


def _layout(root: Path) -> None:
    (root / "pkg" / "secret").mkdir(parents=True)
    (root / "pkg" / "a.py").write_text("alpha\n")
    (root / "pkg" / "secret" / "kept.py").write_text("alpha\n")
    (root / "other").mkdir()
    (root / "other" / "x.py").write_text("alpha\n")


@_COPIES
def test_out_of_scope_write_names_the_reason_and_the_scope(tmp_path, dispatch):
    _layout(tmp_path)
    result = dispatch(
        _ctx(tmp_path),
        "write_source",
        {"file_path": "other/new.py", "content": "x = 1\n"},
    )
    assert result.startswith(_today("other/new.py"))
    assert result == _expected("other/new.py", ("pkg",))
    assert not (tmp_path / "other" / "new.py").exists()


@_COPIES
def test_out_of_scope_targeted_edit_names_the_reason_and_the_scope(
    tmp_path, dispatch,
):
    _layout(tmp_path)
    result = dispatch(
        _ctx(tmp_path),
        "apply_patch",
        {"file_path": "other/x.py", "before": "alpha", "after": "beta"},
    )
    assert result == _expected("other/x.py", ("pkg",))
    assert (tmp_path / "other" / "x.py").read_text() == "alpha\n"


@_COPIES
def test_a_path_missing_from_the_exact_scope_gets_the_same_sentence(
    tmp_path, dispatch,
):
    _layout(tmp_path)
    result = dispatch(
        _ctx(tmp_path, exact=("pkg/a.py",)),
        "write_source",
        {"file_path": "pkg/b.py", "content": "x = 1\n"},
    )
    assert result == _expected("pkg/b.py", ("pkg",), ("pkg/a.py",))
    assert not (tmp_path / "pkg" / "b.py").exists()


@_COPIES
def test_a_denied_path_reads_as_an_out_of_scope_path(tmp_path, dispatch):
    _layout(tmp_path)
    denied_ctx = _ctx(tmp_path, deny=("pkg/secret",))
    denied = dispatch(
        denied_ctx,
        "apply_patch",
        {"file_path": "pkg/secret/kept.py", "before": "alpha", "after": "beta"},
    )
    assert denied == _expected("pkg/secret/kept.py", ("pkg",))
    assert (tmp_path / "pkg" / "secret" / "kept.py").read_text() == "alpha\n"
    assert "deny" not in denied.casefold()
    after_start = denied[len(_today("pkg/secret/kept.py")):]
    assert "secret" not in after_start
    # The same call refusing a path outside its scope gives the same text
    # apart from the echoed path, and so does the same scope with no deny
    # scope at all.  A context with no deny scope cannot both list "pkg" and
    # refuse a path under it, so the pair differs in the path, not the list.
    outside = dispatch(
        denied_ctx,
        "write_source",
        {"file_path": "other/new.py", "content": "x = 1\n"},
    )
    no_deny_outside = dispatch(
        _ctx(tmp_path),
        "write_source",
        {"file_path": "other/new.py", "content": "x = 1\n"},
    )
    assert denied.replace("pkg/secret/kept.py", "<p>") == outside.replace(
        "other/new.py", "<p>",
    )
    assert outside == no_deny_outside


@_COPIES
def test_scope_entries_at_or_under_a_deny_entry_are_not_listed(
    tmp_path, dispatch,
):
    _layout(tmp_path)
    ctx = _ctx(
        tmp_path,
        scope=("pkg", "pkg/secret", "pkg/secret/kept.py"),
        exact=("pkg/a.py", "pkg/secret", "pkg/secret/kept.py"),
        deny=("pkg/secret",),
    )
    result = dispatch(
        ctx,
        "apply_patch",
        {"file_path": "pkg/secret/kept.py", "before": "alpha", "after": "beta"},
    )
    assert result == _expected("pkg/secret/kept.py", ("pkg",), ("pkg/a.py",))
    assert "deny" not in result.casefold()
    assert (tmp_path / "pkg" / "secret" / "kept.py").read_text() == "alpha\n"


@_COPIES
@pytest.mark.parametrize("path", ["../outside.py", "", "pkg/../../outside.py"])
def test_a_path_that_does_not_normalize_gets_the_same_sentence(
    tmp_path, dispatch, path,
):
    _layout(tmp_path)
    result = dispatch(
        _ctx(tmp_path),
        "write_source",
        {"file_path": path, "content": "x = 1\n"},
    )
    assert result == _expected(path, ("pkg",))
    assert not (tmp_path.parent / "outside.py").exists()


def test_an_odd_scope_entry_cannot_break_the_line(tmp_path):
    _layout(tmp_path)
    scope = ("pkg", "odd\nname 'quoted' \u00e9")
    result = _in_process(
        _ctx(tmp_path, scope=scope),
        "write_source",
        {"file_path": "other/new.py", "content": "x = 1\n"},
    )
    assert result == _expected("other/new.py", scope)
    assert "\n" not in result


def test_an_empty_write_scope_is_said_to_be_empty(tmp_path):
    _layout(tmp_path)
    result = _in_process(
        _ctx(tmp_path, scope=()),
        "write_source",
        {"file_path": "pkg/new.py", "content": "x = 1\n"},
    )
    assert result == _expected("pkg/new.py", ())


def test_materialize_destination_out_of_scope_names_the_reason(tmp_path):
    source = tmp_path / "target" / "staging" / "artifact.bin"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"payload")
    result = _in_process(
        _ctx(tmp_path, scope=("artifacts",)),
        "materialize_artifact",
        {
            "source_path": "target/staging/artifact.bin",
            "destination_path": "elsewhere/out.bin",
        },
    )
    assert result == _expected("elsewhere/out.bin", ("artifacts",))
    assert not (tmp_path / "elsewhere").exists()


class _RaisingResolver:
    def __init__(self, root: Path, *, root_missing: bool = False) -> None:
        self._root = root
        self._root_missing = root_missing

    def resolve_read(self, relative: str) -> Path:
        return self._root / relative

    def resolve_write(self, relative: str) -> Path:
        if not self._root_missing:
            raise ValueError("resolver failure")
        return self._root / relative

    def resolve_worktree_root(self, project: str = ".") -> Path | None:
        return None if self._root_missing else self._root


def _link_cases(root: Path) -> dict[str, tuple[ToolContext, str]]:
    _layout(root)
    (root / "pkg" / "link.py").symlink_to(root / "pkg" / "a.py")
    (root / "pkg" / "realdir").mkdir()
    (root / "pkg" / "linkdir").symlink_to(
        root / "pkg" / "realdir", target_is_directory=True,
    )
    (root / "pkg" / "b.py").write_text("alpha\n")
    (root / "pkg" / "b_alias.py").hardlink_to(root / "pkg" / "b.py")
    return {
        "symlinked_final_component": (_ctx(root), "pkg/link.py"),
        "symlinked_parent": (_ctx(root), "pkg/linkdir/new.py"),
        "hard_link": (_ctx(root), "pkg/b.py"),
        "vcs_metadata": (_ctx(root), "pkg/.git/config"),
        "vcs_metadata_case": (_ctx(root), "pkg/.Git/config"),
        "resolver_raises": (
            _ctx(root, path_resolver=_RaisingResolver(root)), "pkg/new.py",
        ),
        "resolver_has_no_root": (
            _ctx(root, path_resolver=_RaisingResolver(root, root_missing=True)),
            "pkg/new.py",
        ),
    }


@pytest.mark.parametrize(
    "case",
    [
        "symlinked_final_component",
        "symlinked_parent",
        "hard_link",
        "vcs_metadata",
        "vcs_metadata_case",
        "resolver_raises",
        "resolver_has_no_root",
    ],
)
def test_other_refusals_keep_their_text_in_process(tmp_path, case):
    ctx, path = _link_cases(tmp_path)[case]
    result = _in_process(
        ctx,
        "write_source",
        {"file_path": path, "content": "x = 1\n"},
    )
    assert result == _today(path)
    assert "write scope" not in result
    assert (tmp_path / "pkg" / "a.py").read_text() == "alpha\n"
    assert (tmp_path / "pkg" / "b.py").read_text() == "alpha\n"


def test_a_targeted_edit_through_a_link_keeps_its_text_in_process(tmp_path):
    ctx, path = _link_cases(tmp_path)["symlinked_final_component"]
    result = _in_process(
        ctx,
        "apply_patch",
        {"file_path": path, "before": "alpha", "after": "beta"},
    )
    assert result == _today(path)
    assert (tmp_path / "pkg" / "a.py").read_text() == "alpha\n"


@pytest.mark.parametrize("path", ["pkg/.git/config", "pkg/.Git/config"])
def test_vcs_metadata_keeps_its_text_on_the_host(tmp_path, path):
    _layout(tmp_path)
    result = _host(
        _ctx(tmp_path),
        "write_source",
        {"file_path": path, "content": "x = 1\n"},
    )
    assert result == _today(path)


@pytest.mark.parametrize(
    ("case", "tool"),
    [
        ("symlinked_final_component", "write_source"),
        ("symlinked_final_component", "apply_patch"),
        ("hard_link", "write_source"),
        ("hard_link", "apply_patch"),
    ],
)
def test_host_link_refusals_carry_no_scope_sentence(tmp_path, case, tool):
    ctx, path = _link_cases(tmp_path)[case]
    arguments = (
        {"file_path": path, "content": "x = 1\n"}
        if tool == "write_source"
        else {"file_path": path, "before": "alpha", "after": "beta"}
    )
    with pytest.raises(_HOST_ERRORS) as caught:
        _host(ctx, tool, arguments)
    assert SENTENCE not in str(caught.value)
    assert "write scope" not in str(caught.value)
    assert (tmp_path / "pkg" / "a.py").read_text() == "alpha\n"
    assert (tmp_path / "pkg" / "b.py").read_text() == "alpha\n"


_AGREEMENT_CASES = [
    ({}, "other/new.py"),
    ({"exact": ("pkg/a.py",)}, "pkg/b.py"),
    ({"deny": ("pkg/secret",)}, "pkg/secret/new.py"),
    (
        {"scope": ("pkg", "pkg/secret"), "exact": ("pkg/secret/new.py",),
         "deny": ("pkg/secret",)},
        "pkg/secret/new.py",
    ),
    ({}, "../outside.py"),
    ({}, ""),
    ({}, "pkg/.git/config"),
]


@pytest.mark.parametrize(("settings", "path"), _AGREEMENT_CASES)
def test_both_copies_give_the_same_text(tmp_path, settings, path):
    _layout(tmp_path)
    ctx = _ctx(tmp_path, **settings)
    arguments = {"file_path": path, "content": "x = 1\n"}
    in_process = _in_process(ctx, "write_source", arguments)
    hosted = _host(ctx, "write_source", arguments)
    assert in_process == hosted
    assert in_process.startswith(_today(path))


@pytest.fixture
def _zero_priced_test_model(monkeypatch, tmp_path_factory):
    """The made-up model id of the adapter test is zero-priced."""

    monkeypatch.delenv("INFER_BASE_URL", raising=False)
    monkeypatch.delenv("INFER_AUTH_TOKEN", raising=False)
    pricing = tmp_path_factory.mktemp("pricing") / "pricing.yaml"
    pricing.write_text(
        "x:\n  input_per_mtok: 0\n  output_per_mtok: 0\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("CRUCIBLE_PRICING_CONFIG", str(pricing))


def test_the_refusal_still_counts_as_a_refused_write(
    tmp_path, _zero_priced_test_model,
):
    _layout(tmp_path)
    refused = _in_process(
        _ctx(tmp_path),
        "write_source",
        {"file_path": "other/new.py", "content": "x = 1\n"},
    )
    assert refused == _expected("other/new.py", ("pkg",))
    check = ProgressBoundedMutatingToolSet.write_result_succeeded
    assert check(refused) is False
    assert check(refused) == check(_today("other/new.py"))

    # The adapter's tool loop: a cut reply, a forced write refused by the
    # real handler, then the one rejected-write recovery and an accepted write.
    toolset = build_write_tools(_ctx(tmp_path))
    backend = OpenAIBackend(model="x", capability="workspace_write")
    backend.attach_toolset(toolset)
    calls: list[dict] = []

    def _create(**kwargs):
        calls.append(copy.deepcopy(kwargs))
        index = len(calls) - 1
        if index == 0:
            return _stub_response("partial", finish_reason="length")
        if index > 2:
            return _stub_response("done")
        path = "other/new.py" if index == 1 else "pkg/new.py"
        return _stub_response(
            "",
            tool_calls=[_tool_call(
                f"write-{index}",
                "write_source",
                json.dumps({"file_path": path, "content": "x = 1\n"}),
            )],
        )

    backend._client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=_create)),
    )
    backend.invoke(Invocation(
        system="s", user="u", tools=None, max_turns=6, budget_usd=None,
    ))

    assert len(calls) >= 3
    assert calls[2]["tool_choice"] == "required"
    assert "Bounded source-edit recovery" in calls[2]["messages"][-1]["content"]
    tool_results = [
        message["content"]
        for message in calls[2]["messages"]
        if message.get("role") == "tool"
    ]
    assert tool_results == [_expected("other/new.py", ("pkg",))]
    assert (tmp_path / "pkg" / "new.py").read_text() == "x = 1\n"
    assert not (tmp_path / "other" / "new.py").exists()


def test_delete_and_patch_texts_with_a_reason_are_unchanged(tmp_path):
    _layout(tmp_path)
    (tmp_path / "pkg" / "c.py").write_text("one\none\n")
    (tmp_path / "pkg" / "c_alias.py").hardlink_to(tmp_path / "pkg" / "c.py")
    ctx = _ctx(tmp_path, scope=("pkg", "pkg/c.py"))
    assert _in_process(
        ctx, "delete_source", {"file_path": "other/x.py", "recursive": False},
    ) == (
        "Error: delete target must exactly match an explicit, permitted "
        "write_scope entry: 'other/x.py'"
    )
    assert _in_process(
        ctx, "delete_source", {"file_path": "pkg/c.py", "recursive": False},
    ) == "Error: cannot resolve delete path for 'pkg/c.py'"
    assert _in_process(
        ctx, "apply_patch", {"file_path": "pkg/a.py", "before": "zeta", "after": "eta"},
    ) == (
        "Error: before text not found in pkg/a.py. Searched for: 'zeta'... "
        "File has 1 lines. Re-read the file and try again with exact text."
    )
    assert _in_process(
        ctx, "apply_patch", {"file_path": "pkg/c.py", "before": "one", "after": "two"},
    ) == (
        "Error: before text matches 2 locations in pkg/c.py. "
        "Add more surrounding context to make the match unique."
    )
    assert _in_process(
        ctx, "apply_patch", {"file_path": "pkg/a.py", "before": "alpha", "after": "alpha"},
    ) == (
        "Error: replacement for pkg/a.py is identical to the matched text; "
        "apply_patch requires an actual edit."
    )
    assert _in_process(
        ctx,
        "write_source",
        {"file_path": "pkg/a.py", "content": "x\n", "expected_sha256": "0" * 64},
    ) == (
        "Error: stale expected_sha256 for pkg/a.py; re-read the file before "
        "replacing it."
    )
