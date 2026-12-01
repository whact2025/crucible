# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Independent planners cannot discover sibling drafts through source tools."""

from __future__ import annotations

import os
from pathlib import Path
import stat
import subprocess

import pytest

from crucible.common import read_only_sources
from crucible.tools import ToolContext
from crucible.tools.source import build_source_tools
from crucible.workflows import _plan_source_snapshot as snapshot


def _git(root: Path, *arguments: str) -> None:
    subprocess.run(
        ["git", "-c", "core.hooksPath=/dev/null", "-C", str(root), *arguments],
        check=True, capture_output=True,
    )


def _repo(path: Path) -> Path:
    path.mkdir()
    _git(path, "init", "-b", "main")
    return path


def _write(root: Path, relative: str, blob: bytes = b"original\n") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(blob)
    return path


def test_snapshot_preserves_current_source_and_narrows_to_explicit_project(tmp_path):
    repo = _repo(tmp_path / "repo")
    project = repo / "project"
    project.mkdir()
    tracked = _write(project, "src/app.py")
    tracked.chmod(0o755)
    _write(project, "deleted.py")
    _write(project, "README.md", b"User-facing source documentation\n")
    _write(repo, "sibling/unrelated.py")
    _write(project, ".gitignore", b"ignored/\n")
    for relative in (
        ".crucible/specs/app/goal/spec.yaml", ".claude/settings.json",
        ".codex/settings.json", ".agents/skills/local/SKILL.md",
        ".aws/credentials", ".env.local", "AGENTS.md", "controls/call.json",
    ):
        _write(project, relative, b"Excluded even when tracked\n")
    _git(repo, "add", ".")
    tracked.write_bytes(b"dirty tracked bytes\r\n")
    (project / "deleted.py").unlink()
    _write(project, "new.py", b"nonignored untracked bytes\n")
    _write(project, "ignored/cache.py")
    output = snapshot.create_plan_source_snapshot(
        project, tmp_path / "snapshot", excluded_roots=(project / "controls",),
    )
    assert {p.relative_to(output).as_posix() for p in output.rglob("*") if p.is_file()} == {
        ".gitignore", "README.md", "src/app.py", "new.py",
    }
    assert (output / "src/app.py").read_bytes() == b"dirty tracked bytes\r\n"
    assert stat.S_IMODE((output / "src/app.py").stat().st_mode) == 0o555
    assert not stat.S_IMODE(output.stat().st_mode) & 0o222


def test_snapshot_source_tools_never_see_live_sibling_drafts(tmp_path):
    repo = _repo(tmp_path / "repo")
    source = b"def visible_source():\n    return 1\n\nvisible_source()\n"
    _write(repo, "app.py", source)
    _git(repo, "add", "app.py")
    index_before = (repo / ".git/index").read_bytes()
    (repo / ".git/info/exclude").write_text("/.crucible/\n")
    corpus = repo / ".crucible/specs/app/goal"
    _write(corpus, "runs/planner_1/debug.txt", b"OPPONENT_DRAFT\n")
    output = snapshot.create_plan_source_snapshot(
        repo, corpus / "source", excluded_roots=(corpus,),
    )
    assert (repo / ".git/index").read_bytes() == index_before
    assert (repo / "app.py").read_bytes() == source
    _write(corpus, "runs/planner_2/debug.txt", b"LATER_OPPONENT_DRAFT\n")
    (repo / "app.py").write_bytes(b"live source changed after capture\n")
    tools = build_source_tools(ToolContext(workspace_root=output, repo_root=output))
    assert "visible_source" in tools.dispatch("read_source", {"file_path": "app.py"})
    assert "app.py:" in tools.dispatch("grep_symbol", {"pattern": "visible_source"})
    assert "app.py:" in tools.dispatch("find_callers", {
        "function_name": "visible_source", "languages": ["python"],
    })
    assert tools.dispatch("grep_symbol", {"pattern": "OPPONENT_DRAFT"}).startswith("No matches")
    for relative in (
        ".crucible/specs/app/goal/runs/planner_1/debug.txt",
        "../runs/planner_2/debug.txt", str(corpus / "runs/planner_1/debug.txt"),
    ):
        assert "OPPONENT_DRAFT" not in tools.dispatch("read_source", {"file_path": relative})
    assert "outside the repository" in tools.dispatch("grep_symbol", {
        "pattern": "OPPONENT_DRAFT", "directory": str(corpus),
    })
    assert (output / "app.py").read_bytes() == source


def _snapshot_tree(output: Path) -> dict[str, tuple[str, int, bytes]]:
    tree = {}
    for path in sorted(output.rglob("*")):
        info = path.lstat()
        kind = "link" if stat.S_ISLNK(info.st_mode) else "dir" if path.is_dir() else "file"
        tree[path.relative_to(output).as_posix()] = (
            kind, stat.S_IMODE(info.st_mode), b"" if kind != "file" else path.read_bytes(),
        )
    return tree


def test_snapshot_leaves_out_links_and_submodule_entries_without_following(tmp_path):
    repo = _repo(tmp_path / "repo")
    secret = b"OUTSIDE_TARGET_CONTENT\n"
    outside = _write(tmp_path, "outside/private.py", secret)
    regular = {
        "LICENSE": b"licence text\n",
        "src/app.py": b"def app():\n    return 1\n",
        "data/sets/a.txt": b"row\n",
        "tools/real.sh": b"#!/bin/sh\nexit 0\n",
    }
    for relative, blob in regular.items():
        _write(repo, relative, blob)
    (repo / "COPYING").symlink_to("LICENSE")
    (repo / "outside.py").symlink_to(outside)
    (repo / "dangling.py").symlink_to("missing/nowhere.py")
    (repo / "data/linked").symlink_to("sets", target_is_directory=True)
    (repo / "tools/shim").symlink_to("real.sh")
    _git(repo, "add", ".")
    module = _repo(tmp_path / "module")
    _write(module, "inside.py", b"SUBMODULE_CONTENT\n")
    _git(module, "add", ".")
    _git(module, "-c", "user.name=t", "-c", "user.email=t", "commit", "-qm", "m")
    head = subprocess.run(
        ["git", "-C", str(module), "rev-parse", "HEAD"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    (repo / "vendor/module").mkdir(parents=True)
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{head},vendor/module")
    output = snapshot.create_plan_source_snapshot(repo, tmp_path / "snapshot", excluded_roots=())
    tree = _snapshot_tree(output)
    assert {name for name, entry in tree.items() if entry[0] == "file"} == set(regular)
    assert all(entry[0] != "link" for entry in tree.values())
    for relative, blob in regular.items():
        assert (output / relative).read_bytes() == blob
    for left_out in (
        "COPYING", "outside.py", "dangling.py", "data/linked", "tools/shim",
        "vendor/module", "vendor",
    ):
        assert not os.path.lexists(output / left_out)
    for path in output.rglob("*"):
        if path.is_file():
            assert secret not in path.read_bytes()
            assert b"SUBMODULE_CONTENT" not in path.read_bytes()
    assert outside.read_bytes() == secret
    # A planner handed a left-out name elsewhere gets a plain not-found.
    tools = build_source_tools(ToolContext(workspace_root=output, repo_root=output))
    for name in ("COPYING", "outside.py", "tools/shim", "data/linked/a.txt"):
        assert "file not found" in tools.dispatch("read_source", {"file_path": name})
    assert tools.dispatch("grep_symbol", {"pattern": "OUTSIDE_TARGET"}).startswith("No matches")


def test_snapshot_still_rejects_hard_links_without_partial_copy(tmp_path):
    repo = _repo(tmp_path / "repo")
    outside = _write(tmp_path, "outside/private.py")
    os.link(outside, repo / "alias.py")
    output = tmp_path / "snapshot"
    with pytest.raises(snapshot.PlanSourceSnapshotError, match="unaliased"):
        snapshot.create_plan_source_snapshot(repo, output, excluded_roots=())
    assert not output.exists()
    assert outside.read_bytes() == b"original\n"


@pytest.mark.parametrize("first", ["link", "file"])
@pytest.mark.parametrize("late", [False, True])
def test_snapshot_refuses_a_path_swapped_between_link_and_file(tmp_path, monkeypatch, first, late):
    repo = _repo(tmp_path / "repo")
    _write(repo, "app.py")
    _write(repo, "target.py")
    swapped = repo / "swap.py"
    if first == "link":
        swapped.symlink_to("target.py")
    else:
        _write(repo, "swap.py")
    real_read = snapshot._read_file
    real_inventory = snapshot._source_paths
    calls = []

    def swap() -> None:
        swapped.unlink()
        if first == "link":
            _write(repo, "swap.py")
        else:
            swapped.symlink_to("target.py")

    def racing_read(root, relative, submodule):
        blob = real_read(root, relative, submodule)
        # The swapped path was already looked at; the next file is later.
        if not late and relative == "target.py":
            swap()
        return blob

    def racing_inventory(*arguments):
        paths = real_inventory(*arguments)
        if late and calls:
            swap()
        calls.append("inventory")
        return paths

    monkeypatch.setattr(snapshot, "_read_file", racing_read)
    monkeypatch.setattr(snapshot, "_source_paths", racing_inventory)
    output = tmp_path / "snapshot"
    with pytest.raises(snapshot.PlanSourceSnapshotError, match="changed"):
        snapshot.create_plan_source_snapshot(repo, output, excluded_roots=())
    assert not output.exists()


def test_snapshot_detects_source_changes_after_a_read_and_cleans_up(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "repo")
    source = _write(repo, "app.py")
    real_read = snapshot._read_file

    def racing_read(*arguments):
        blob = real_read(*arguments)
        source.write_bytes(b"raced\n")
        return blob

    monkeypatch.setattr(snapshot, "_read_file", racing_read)
    output = tmp_path / "snapshot"
    with pytest.raises(snapshot.PlanSourceSnapshotError, match="changed"):
        snapshot.create_plan_source_snapshot(repo, output, excluded_roots=())
    assert not output.exists()


def test_snapshot_limits_fail_closed_and_existing_destination_is_preserved(tmp_path, monkeypatch):
    repo = _repo(tmp_path / "repo")
    _write(repo, "app.py", b"source exceeds the injected aggregate bound\n")
    output = tmp_path / "snapshot"
    monkeypatch.setattr(snapshot, "_MAX_SNAPSHOT_BYTES", 8)
    with pytest.raises(snapshot.PlanSourceSnapshotError, match="byte limit"):
        snapshot.create_plan_source_snapshot(repo, output, excluded_roots=())
    assert not output.exists()
    output.mkdir()
    sentinel = _write(output, "operator.txt")
    with pytest.raises(snapshot.PlanSourceSnapshotError, match="already exists"):
        snapshot.create_plan_source_snapshot(repo, output, excluded_roots=())
    assert sentinel.read_bytes() == b"original\n"


# The shared whole-file bound is patched down so the tests do not depend on it.
_LIMIT = 32
_OVER = b"OVER_LIMIT_CONTENT" * 4


def test_snapshot_leaves_out_an_over_size_file_and_keeps_the_rest(tmp_path, monkeypatch):
    monkeypatch.setattr(read_only_sources, "MAX_FILE_BYTES", _LIMIT)
    repo = _repo(tmp_path / "repo")
    regular = {"main.go": b"package main\n", "data/small.txt": b"row\n"}
    for relative, blob in regular.items():
        _write(repo, relative, blob)
    _write(repo, "data/generated.bin", _OVER)
    _write(repo, "data/exact.bin", b"e" * _LIMIT)
    _git(repo, "add", ".")
    output = snapshot.create_plan_source_snapshot(repo, tmp_path / "first", excluded_roots=())
    tree = _snapshot_tree(output)
    assert {name for name, entry in tree.items() if entry[0] == "file"} == {
        *regular, "data/exact.bin",
    }
    assert not os.path.lexists(output / "data/generated.bin")
    assert (repo / "data/generated.bin").read_bytes() == _OVER
    again = snapshot.create_plan_source_snapshot(repo, tmp_path / "second", excluded_roots=())
    assert _snapshot_tree(again) == tree
    # A planner sees a left-out file exactly as a left-out link: not found.
    tools = build_source_tools(ToolContext(workspace_root=output, repo_root=output))
    assert "file not found" in tools.dispatch("read_source", {"file_path": "data/generated.bin"})
    assert tools.dispatch("grep_symbol", {"pattern": "OVER_LIMIT"}).startswith("No matches")


def test_snapshot_records_an_over_size_file_by_kind_and_size(tmp_path, monkeypatch):
    monkeypatch.setattr(read_only_sources, "MAX_FILE_BYTES", _LIMIT)
    repo = _repo(tmp_path / "repo")
    big = _write(repo, "big.bin", _OVER)
    assert snapshot._left_out(big.lstat()) == ("over_file_byte_limit", len(_OVER))
    assert snapshot._left_out(_write(repo, "small.txt").lstat()) is None
    os.link(big, repo / "alias.bin")
    assert snapshot._left_out(big.lstat()) is None
    output = tmp_path / "snapshot"
    with pytest.raises(snapshot.PlanSourceSnapshotError, match="unaliased"):
        snapshot.create_plan_source_snapshot(repo, output, excluded_roots=())
    assert not output.exists()


@pytest.mark.parametrize("change", ["grows_before_read", "grows_after_read", "shrinks", "grows_further"])
def test_snapshot_refuses_a_file_crossing_the_bound_during_capture(tmp_path, monkeypatch, change):
    monkeypatch.setattr(read_only_sources, "MAX_FILE_BYTES", _LIMIT)
    repo = _repo(tmp_path / "repo")
    _write(repo, "a.txt")
    changing = _write(repo, "b.bin", _OVER if change in {"shrinks", "grows_further"} else b"small\n")
    _write(repo, "c.txt")
    _git(repo, "add", ".")
    real_read = snapshot._read_file

    def racing_read(root, relative, submodule):
        if change == "grows_before_read" and relative == "b.bin":
            changing.write_bytes(_OVER)
        blob = real_read(root, relative, submodule)
        if relative == "c.txt":
            changing.write_bytes({
                "grows_after_read": _OVER, "shrinks": b"small\n", "grows_further": _OVER * 2,
            }.get(change, _OVER))
        return blob

    monkeypatch.setattr(snapshot, "_read_file", racing_read)
    output = tmp_path / "snapshot"
    with pytest.raises(snapshot.PlanSourceSnapshotError, match="changed"):
        snapshot.create_plan_source_snapshot(repo, output, excluded_roots=())
    assert not output.exists()


def test_snapshot_of_only_over_size_files_is_empty_as_one_of_only_links(tmp_path, monkeypatch):
    monkeypatch.setattr(read_only_sources, "MAX_FILE_BYTES", _LIMIT)
    links = _repo(tmp_path / "links")
    (links / "COPYING").symlink_to("missing")
    _git(links, "add", ".")
    big = _repo(tmp_path / "big")
    _write(big, "one.bin", _OVER)
    _write(big, "two/two.bin", _OVER * 2)
    _git(big, "add", ".")
    for repo in (links, big):
        output = snapshot.create_plan_source_snapshot(
            repo, tmp_path / f"{repo.name}_snapshot", excluded_roots=(),
        )
        assert _snapshot_tree(output) == {}
