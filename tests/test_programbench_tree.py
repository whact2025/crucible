# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Tests for ``crucible.products.programbench.tree``.

Hermetic: every tree is built under ``tmp_path`` from invented files. No
network, no docker, no subprocess.
"""

from __future__ import annotations

import os
import shutil
import socket
import stat
import sys
from pathlib import Path

import pytest

from crucible.products.programbench import tree as tree_module
from crucible.products.programbench.submission import (
    ArchiveRule,
    SubmissionTreeChangedError,
)
from crucible.products.programbench.tree import (
    TreeCopyRefused,
    TreeCopyReport,
    copy_tree_nofollow,
    empty_directory_except,
    make_owner_writable,
    tree_digest_nofollow,
)

pytestmark = pytest.mark.skipif(
    not hasattr(os, "O_NOFOLLOW") or sys.platform == "win32",
    reason="the tree walks need POSIX descriptor-relative calls",
)

_NOTHING = frozenset[str]()
_LIMIT = 1 << 20


def _tree(root: Path, files: dict[str, bytes] | None = None) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    content = {
        "compile.sh": b"#!/bin/sh\ncc -o executable main.c\n",
        "main.c": b"int main(void) { return 0; }\n",
        "doc/README.md": b"invented documentation\n",
    }
    if files is not None:
        content.update(files)
    for relative, data in content.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    os.chmod(root / "compile.sh", 0o755)
    return root


def _mode(path: Path) -> int:
    return stat.S_IMODE(os.lstat(path).st_mode)


# ---------- copy ----------


def test_copy_recreates_the_tree_and_its_modes(tmp_path: Path):
    source = _tree(tmp_path / "src", {".git/HEAD": b"ref", ".pb/obs/1": b"o"})
    (source / "empty").mkdir()
    os.chmod(source / "main.c", 0o600)
    os.chmod(source / "doc", 0o700)
    report = copy_tree_nofollow(
        source, tmp_path / "copy", exclude_top=frozenset({".git", ".pb"}), max_bytes=_LIMIT
    )
    copy = tmp_path / "copy"
    assert sorted(os.listdir(copy)) == ["compile.sh", "doc", "empty", "main.c"]
    assert (copy / "doc" / "README.md").read_bytes() == b"invented documentation\n"
    assert _mode(copy) == 0o755
    assert _mode(copy / "compile.sh") == 0o755
    assert _mode(copy / "main.c") == 0o644
    assert _mode(copy / "doc") == 0o755
    assert _mode(copy / "empty") == 0o755
    expected_bytes = sum(
        len(data)
        for data in (
            (source / "compile.sh").read_bytes(),
            (source / "main.c").read_bytes(),
            (source / "doc" / "README.md").read_bytes(),
        )
    )
    assert report == TreeCopyReport(files=3, bytes=expected_bytes, links=0)


def test_copy_excludes_only_top_level_names(tmp_path: Path):
    source = _tree(tmp_path / "src", {"executable": b"x", "sub/executable": b"y"})
    copy_tree_nofollow(
        source, tmp_path / "copy", exclude_top=frozenset({"executable"}), max_bytes=_LIMIT
    )
    assert not (tmp_path / "copy" / "executable").exists()
    assert (tmp_path / "copy" / "sub" / "executable").read_bytes() == b"y"


def test_copy_recreates_relative_links_without_resolving_them(tmp_path: Path):
    source = _tree(tmp_path / "src", {"lib/real/data.txt": b"payload"})
    os.symlink("lib/real", source / "dirlink")
    os.symlink("../main.c", source / "doc" / "main-link")
    os.symlink("missing/yet", source / "dangling")
    os.symlink("./lib//real", source / "dotted")
    os.symlink("..", source / "lib" / "up")
    report = copy_tree_nofollow(source, tmp_path / "copy", exclude_top=_NOTHING, max_bytes=_LIMIT)
    copy = tmp_path / "copy"
    assert os.readlink(copy / "dirlink") == "lib/real"
    assert os.readlink(copy / "doc" / "main-link") == "../main.c"
    assert os.readlink(copy / "dangling") == "missing/yet"
    assert os.readlink(copy / "dotted") == "./lib//real"
    assert os.readlink(copy / "lib" / "up") == ".."
    assert report.links == 5
    # The link to a directory was recreated, not descended: the file below it
    # was copied once, through the real directory.
    assert report.files == 4


@pytest.mark.parametrize(
    ("link", "target", "rule"),
    [
        ("abs", "/etc/hostname", ArchiveRule.SYMLINK_ABSOLUTE),
        ("up", "../outside", ArchiveRule.SYMLINK_ESCAPE),
        ("doc/up2", "../../outside", ArchiveRule.SYMLINK_ESCAPE),
        ("doc/through", "x/../../..", ArchiveRule.SYMLINK_TARGET),
        ("mid", "doc/../main.c", ArchiveRule.SYMLINK_TARGET),
    ],
)
def test_copy_refuses_link_targets(tmp_path: Path, link: str, target: str, rule: ArchiveRule):
    source = _tree(tmp_path / "src")
    os.symlink(target, source / link)
    with pytest.raises(TreeCopyRefused) as caught:
        copy_tree_nofollow(source, tmp_path / "copy", exclude_top=_NOTHING, max_bytes=_LIMIT)
    assert caught.value.rule is rule
    assert caught.value.path == link
    assert not os.path.lexists(tmp_path / "copy")


def test_copy_refuses_hard_links(tmp_path: Path):
    source = _tree(tmp_path / "src")
    os.link(source / "main.c", source / "doc" / "again.c")
    with pytest.raises(TreeCopyRefused) as caught:
        copy_tree_nofollow(source, tmp_path / "copy", exclude_top=_NOTHING, max_bytes=_LIMIT)
    assert caught.value.rule is ArchiveRule.HARD_LINK
    assert not os.path.lexists(tmp_path / "copy")


def test_copy_refuses_a_fifo(tmp_path: Path):
    source = _tree(tmp_path / "src")
    os.mkfifo(source / "doc" / "pipe")
    with pytest.raises(TreeCopyRefused) as caught:
        copy_tree_nofollow(source, tmp_path / "copy", exclude_top=_NOTHING, max_bytes=_LIMIT)
    assert (caught.value.rule, caught.value.path) == (ArchiveRule.SPECIAL_FILE, "doc/pipe")


def test_copy_refuses_a_socket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = _tree(tmp_path / "src")
    # A short relative name keeps the socket path within the AF_UNIX limit.
    monkeypatch.chdir(source)
    listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        listener.bind("sock")
        with pytest.raises(TreeCopyRefused) as caught:
            copy_tree_nofollow(
                source, tmp_path / "copy", exclude_top=_NOTHING, max_bytes=_LIMIT
            )
    finally:
        listener.close()
    assert (caught.value.rule, caught.value.path) == (ArchiveRule.SPECIAL_FILE, "sock")


def test_copy_refuses_a_file_changed_while_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    source = _tree(tmp_path / "src", {"grow.txt": b"start"})
    real_read = os.read
    target_inode = (source / "grow.txt").stat().st_ino

    def growing_read(descriptor: int, size: int) -> bytes:
        if os.fstat(descriptor).st_ino == target_inode:
            with open(source / "grow.txt", "ab") as handle:
                handle.write(b"-more")
        return real_read(descriptor, size)

    monkeypatch.setattr(os, "read", growing_read)
    with pytest.raises(SubmissionTreeChangedError, match="grow.txt"):
        copy_tree_nofollow(source, tmp_path / "copy", exclude_top=_NOTHING, max_bytes=_LIMIT)
    assert not os.path.lexists(tmp_path / "copy")


def test_both_refusals_are_caught_by_the_refusal_tuple(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    assert tree_module.TREE_WALK_REFUSALS == (TreeCopyRefused, SubmissionTreeChangedError)
    source = _tree(tmp_path / "src", {"grow.txt": b"start"})
    os.symlink("/etc/passwd", source / "absolute")
    with pytest.raises(tree_module.TREE_WALK_REFUSALS):
        copy_tree_nofollow(source, tmp_path / "copy", exclude_top=_NOTHING, max_bytes=_LIMIT)
    os.unlink(source / "absolute")
    real_read = os.read
    target_inode = (source / "grow.txt").stat().st_ino

    def growing_read(descriptor: int, size: int) -> bytes:
        if os.fstat(descriptor).st_ino == target_inode:
            with open(source / "grow.txt", "ab") as handle:
                handle.write(b"-more")
        return real_read(descriptor, size)

    monkeypatch.setattr(os, "read", growing_read)
    with pytest.raises(tree_module.TREE_WALK_REFUSALS):
        tree_digest_nofollow(source)


def test_copy_stops_at_max_bytes(tmp_path: Path):
    source = _tree(tmp_path / "src")
    total = sum(path.stat().st_size for path in source.rglob("*") if path.is_file())
    report = copy_tree_nofollow(source, tmp_path / "exact", exclude_top=_NOTHING, max_bytes=total)
    assert report.bytes == total
    with pytest.raises(TreeCopyRefused) as caught:
        copy_tree_nofollow(source, tmp_path / "copy", exclude_top=_NOTHING, max_bytes=total - 1)
    assert caught.value.rule is ArchiveRule.OVERSIZE_CONTENT
    assert not os.path.lexists(tmp_path / "copy")


def test_copy_contract(tmp_path: Path):
    source = _tree(tmp_path / "src")
    (tmp_path / "taken").mkdir()
    with pytest.raises(FileExistsError):
        copy_tree_nofollow(source, tmp_path / "taken", exclude_top=_NOTHING, max_bytes=_LIMIT)
    assert os.listdir(tmp_path / "taken") == []
    with pytest.raises(ValueError, match="outside"):
        copy_tree_nofollow(source, source / "doc" / "copy", exclude_top=_NOTHING, max_bytes=_LIMIT)
    os.symlink(source, tmp_path / "alias")
    with pytest.raises(NotADirectoryError):
        copy_tree_nofollow(
            tmp_path / "alias", tmp_path / "copy", exclude_top=_NOTHING, max_bytes=_LIMIT
        )
    assert not os.path.lexists(tmp_path / "copy")
    with pytest.raises(ValueError):
        copy_tree_nofollow(source, tmp_path / "copy", exclude_top=_NOTHING, max_bytes=-1)
    with pytest.raises(ValueError):
        copy_tree_nofollow(
            source, tmp_path / "copy", exclude_top={".git"}, max_bytes=_LIMIT  # type: ignore[arg-type]
        )


# ---------- digest ----------


def test_digest_is_stable_and_well_formed(tmp_path: Path):
    source = _tree(tmp_path / "src")
    first = tree_digest_nofollow(source)
    assert first.startswith("sha256:") and len(first) == len("sha256:") + 64
    assert tree_digest_nofollow(source) == first
    copy_tree_nofollow(source, tmp_path / "copy", exclude_top=_NOTHING, max_bytes=_LIMIT)
    os.chmod(source / "main.c", 0o644)
    os.chmod(source / "doc", 0o755)
    os.chmod(source / "doc" / "README.md", 0o644)
    assert tree_digest_nofollow(tmp_path / "copy") == tree_digest_nofollow(source)


@pytest.mark.parametrize(
    "change",
    [
        lambda root: (root / "main.c").write_bytes(b"int main(void) { return 1; }\n"),
        lambda root: os.chmod(root / "main.c", 0o755),
        lambda root: (root / "empty").mkdir(),
        lambda root: (root / "doc" / "README.md").rename(root / "doc" / "README.txt"),
        lambda root: os.symlink("main.c", root / "link"),
    ],
)
def test_digest_binds_content_modes_empty_directories_and_names(tmp_path: Path, change):
    source = _tree(tmp_path / "src")
    before = tree_digest_nofollow(source)
    change(source)
    assert tree_digest_nofollow(source) != before


def test_digest_binds_link_targets_and_never_reads_through_them(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "data").write_bytes(b"first")
    source = _tree(tmp_path / "src")
    os.symlink(str(outside / "data"), source / "abs")
    os.symlink(str(outside), source / "dir")
    before = tree_digest_nofollow(source)
    (outside / "data").write_bytes(b"second, longer")
    (outside / "more").write_bytes(b"x")
    assert tree_digest_nofollow(source) == before
    os.unlink(source / "abs")
    os.symlink("main.c", source / "abs")
    assert tree_digest_nofollow(source) != before


def test_digest_records_a_fifo_without_opening_it(tmp_path: Path):
    source = _tree(tmp_path / "src")
    before = tree_digest_nofollow(source)
    os.mkfifo(source / "pipe")
    assert tree_digest_nofollow(source) != before


def test_digest_root_must_be_a_real_directory(tmp_path: Path):
    source = _tree(tmp_path / "src")
    os.symlink(source, tmp_path / "alias")
    with pytest.raises(NotADirectoryError):
        tree_digest_nofollow(tmp_path / "alias")


# ---------- emptying ----------


def test_empty_directory_except_keeps_named_entries_and_unlinks_links(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep-me").write_bytes(b"precious")
    root = _tree(tmp_path / "ws", {".git/HEAD": b"ref", "deep/a/b/c.txt": b"c"})
    os.symlink(str(outside), root / "outlink")
    os.symlink(str(outside), root / "deep" / "inner-link")
    os.chmod(root / "deep" / "a" / "b", 0o555)
    os.chmod(root / "deep" / "a", 0o555)
    empty_directory_except(root, keep=frozenset({".git"}))
    assert os.listdir(root) == [".git"]
    assert (root / ".git" / "HEAD").read_bytes() == b"ref"
    assert (outside / "keep-me").read_bytes() == b"precious"


def test_empty_directory_except_root_must_be_a_real_directory(tmp_path: Path):
    root = _tree(tmp_path / "ws")
    os.symlink(root, tmp_path / "alias")
    with pytest.raises(NotADirectoryError):
        empty_directory_except(tmp_path / "alias", keep=_NOTHING)
    assert (root / "main.c").exists()


# ---------- permissions ----------


def test_make_owner_writable_lets_rmtree_remove_a_read_only_tree(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.write_bytes(b"read only")
    os.chmod(outside, 0o444)
    root = _tree(tmp_path / "pristine", {"deep/a/b.txt": b"b"})
    os.symlink(str(outside), root / "deep" / "link")
    for path in sorted(root.rglob("*"), key=lambda item: len(item.parts), reverse=True):
        if path.is_symlink():
            continue
        os.chmod(path, 0o555 if path.is_dir() else 0o444)
    os.chmod(root, 0o555)
    make_owner_writable(root)
    assert _mode(root) & stat.S_IWUSR
    assert _mode(root / "deep" / "a") & (stat.S_IWUSR | stat.S_IXUSR) == stat.S_IWUSR | stat.S_IXUSR
    assert _mode(root / "main.c") == 0o644
    assert _mode(outside) == 0o444
    shutil.rmtree(root)
    assert not os.path.lexists(root)
    assert outside.read_bytes() == b"read only"


def test_make_owner_writable_refuses_a_link_root_and_a_foreign_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root = _tree(tmp_path / "pristine")
    os.symlink(root, tmp_path / "alias")
    with pytest.raises(NotADirectoryError):
        make_owner_writable(tmp_path / "alias")
    real_uid = os.geteuid()
    monkeypatch.setattr(tree_module.os, "geteuid", lambda: real_uid + 1)
    with pytest.raises(PermissionError, match="another user"):
        make_owner_writable(root)


# ---------- deep trees ----------


def _deep(root: Path, depth: int, *, leaf: bytes = b"leaf") -> list[str]:
    """Build ``depth`` nested directories below ``root`` through directory
    descriptors (the full path may pass PATH_MAX) with a file at the bottom.
    Returns the directory names from the top."""

    # The depths used here derive from a module constant. Refuse an absurd
    # one before anything is allocated, so that a changed constant can never
    # turn a test into an unbounded allocation.
    assert depth <= 4096, f"a test may not build a tree {depth} levels deep"
    root.mkdir(parents=True, exist_ok=True)
    names = [f"d{index % 10}" for index in range(depth)]
    current = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in names:
            os.mkdir(name, 0o755, dir_fd=current)
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY, dir_fd=current)
            os.close(current)
            current = child
        descriptor = os.open("leaf.txt", os.O_WRONLY | os.O_CREAT, 0o644, dir_fd=current)
        os.write(descriptor, leaf)
        os.close(descriptor)
    finally:
        os.close(current)
    return names


def _remove_deep(root: Path) -> None:
    make_owner_writable(root)
    empty_directory_except(root, keep=_NOTHING)
    os.rmdir(root)


def _open_descriptors() -> int:
    return len(os.listdir("/proc/self/fd"))


@pytest.mark.parametrize("depth", [tree_module.MAX_TREE_DEPTH + 1, 1200])
def test_a_tree_deeper_than_the_bound_is_refused_as_too_long(tmp_path: Path, depth: int):
    source = tmp_path / "deep"
    _deep(source, depth)
    try:
        with pytest.raises(TreeCopyRefused) as copied:
            copy_tree_nofollow(source, tmp_path / "copy", exclude_top=_NOTHING, max_bytes=_LIMIT)
        assert copied.value.rule is ArchiveRule.PATH_TOO_LONG
        assert len(copied.value.path.split("/")) == tree_module.MAX_TREE_DEPTH + 1
        assert not os.path.lexists(tmp_path / "copy")
        with pytest.raises(TreeCopyRefused) as digested:
            tree_digest_nofollow(source)
        assert digested.value.rule is ArchiveRule.PATH_TOO_LONG
        assert digested.value.path == copied.value.path
    finally:
        _remove_deep(source)


def test_a_tree_at_the_bound_is_copied_and_digested(tmp_path: Path):
    source = tmp_path / "deep"
    # The leaf file sits at MAX_TREE_DEPTH components.
    _deep(source, tree_module.MAX_TREE_DEPTH - 1)
    try:
        report = copy_tree_nofollow(
            source, tmp_path / "copy", exclude_top=_NOTHING, max_bytes=_LIMIT
        )
        assert report == TreeCopyReport(files=1, bytes=4, links=0)
        assert tree_digest_nofollow(source) == tree_digest_nofollow(tmp_path / "copy")
    finally:
        _remove_deep(source)
        if os.path.lexists(tmp_path / "copy"):
            _remove_deep(tmp_path / "copy")


def test_removal_and_permissions_handle_a_tree_of_any_depth(tmp_path: Path):
    root = tmp_path / "ws"
    names = _deep(root, 1500)
    (root / ".git").mkdir()
    # Read-only levels on the way down must not stop either walk.
    current = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        for name in names[:-1]:
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY, dir_fd=current)
            os.close(current)
            current = child
        os.chmod(names[-1], 0o500, dir_fd=current)
    finally:
        os.close(current)
    make_owner_writable(root)
    empty_directory_except(root, keep=frozenset({".git"}))
    assert os.listdir(root) == [".git"]


def test_removal_and_permissions_keep_descriptors_bounded(tmp_path: Path):
    resource = pytest.importorskip("resource")
    if not os.path.isdir("/proc/self/fd"):
        pytest.skip("needs /proc/self/fd")
    root = tmp_path / "ws"
    # Deeper than the lowered descriptor limit, within the recursion limit.
    _deep(root, 300)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    limit = _open_descriptors() + 32
    resource.setrlimit(resource.RLIMIT_NOFILE, (limit, hard))
    try:
        make_owner_writable(root)
        empty_directory_except(root, keep=_NOTHING)
    finally:
        resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
    assert os.listdir(root) == []


def test_removal_refuses_a_directory_moved_during_the_walk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    root = _tree(tmp_path / "ws", {"a/b/c.txt": b"c"})
    elsewhere = tmp_path / "elsewhere"
    moved: list[bool] = []
    real_stat = tree_module.os.stat

    def stat_then_move(name, *args, **kwargs):
        result = real_stat(name, *args, **kwargs)
        # Once the walk is inside "a/b", move "b" to another parent.
        if name == "c.txt" and not moved:
            moved.append(True)
            os.rename(root / "a" / "b", elsewhere)
        return result

    monkeypatch.setattr(tree_module.os, "stat", stat_then_move)
    with pytest.raises(SubmissionTreeChangedError, match="moved"):
        empty_directory_except(root, keep=_NOTHING)
    monkeypatch.setattr(tree_module.os, "stat", real_stat)
    assert moved == [True]
    # The walk stopped instead of climbing into the new parent.
    assert elsewhere.is_dir()
    assert (root / "a").is_dir()
    assert sorted(os.listdir(tmp_path)) == ["elsewhere", "ws"]
