# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A full rollback keeps a captured directory that is provably the captured one.

A child journal whose scope is a directory restores that directory in full.
Before, every directory of the root was removed and created again, so a live
ancestor journal that recorded the directory's identity refused on it.  Now a
directory whose device, inode number, inode generation, owner and inode flags
are the ones captured at begin stays in place and its contents are reconciled;
anything else is replaced as before.

The tests watch the objects, not their numbers: a descriptor held across the
restore shows a link count of zero when the object was replaced.  Holding it
also keeps the old inode allocated, so a replacement always receives another
number.  The keep needs a volume that answers the inode flag and generation
reads (ext4, XFS, btrfs or F2FS on Linux); elsewhere those tests are skipped
and the rest show that nothing is kept.
"""

from __future__ import annotations

import errno
import json
import logging
import os
import shutil
import stat
import struct
import sys
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

import pytest

from crucible.workflows import _mutation_journal as journals
from .test_mutation_journal_nested_full_rollback import (
    _begin,
    _held,
    _links,
    _set_aside,
)
from .test_workflows_tier_mutation_transaction import _git, _setup


_TREE = {
    "pkgdir/top.txt": "top baseline\n",
    "pkgdir/sub/leaf.txt": "leaf baseline\n",
    "pkgdir/sub/deep/inner.txt": "inner baseline\n",
    "outside/keep.txt": "outside baseline\n",
}
_DIRECTORIES = ("pkgdir", "pkgdir/sub", "pkgdir/sub/deep")
_FILES = ("pkgdir/top.txt", "pkgdir/sub/leaf.txt", "pkgdir/sub/deep/inner.txt")
_KEY = "snapshot_entry_attributes"
_FS_NODUMP_FL = 0x00000040


def _volume_refusal(path: Path) -> str | None:
    """Why the keep cannot run on the volume of ``path``, or ``None``."""

    if not sys.platform.startswith("linux"):
        return "the inode generation is read on Linux only"
    import fcntl

    width = struct.calcsize("l")
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        values = []
        for kind in ("f", "v"):
            buffer = bytearray(width)
            request = (2 << 30) | (width << 16) | (ord(kind) << 8) | 1
            try:
                fcntl.ioctl(descriptor, request, buffer, True)
            except OSError as exc:
                return f"inode read unanswered here ({errno.errorcode.get(exc.errno)})"
            values.append(struct.unpack_from("=I", buffer, 0)[0])
    finally:
        os.close(descriptor)
    if values[1] == 0:
        return "the inode generation reads zero here"
    device = path.stat().st_dev
    wanted = f"{os.major(device)}:{os.minor(device)}"
    types = set()
    with open("/proc/self/mountinfo", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            fields = line.split()
            if len(fields) > 6 and fields[2] == wanted and "-" in fields[6:]:
                types.add(fields[fields.index("-", 6) + 1])
    if len(types) != 1 or not types <= {"ext4", "xfs", "btrfs", "f2fs"}:
        return f"file system type {sorted(types)} keeps nothing"
    return None


@pytest.fixture
def keep_volume(tmp_path: Path) -> Path:
    reason = _volume_refusal(tmp_path)
    if reason is not None:
        pytest.skip(reason)
    return tmp_path


def _workspace(
    tmp_path: Path,
    extra: dict[str, str] | None = None,
    empty: tuple[str, ...] = (),
):
    """A repository with a committed ``pkgdir`` tree and a set-aside parent."""

    repo, corpus = _setup(tmp_path)
    (repo / ".gitignore").write_text("*.cache\n")
    for relative, text in {**_TREE, **(extra or {})}.items():
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "tree")
    for relative in empty:
        (repo / relative).mkdir()
    parent = _begin(repo, corpus, "set_aside", scope=("a.py",), sequence=1)
    _set_aside(repo, corpus, parent)
    return repo, corpus, parent


def _child(repo: Path, corpus, parent, name: str = "child", *, sequence: int = 2):
    child = _begin(
        repo, corpus, name, scope=("pkgdir/",), sequence=sequence, parent=parent,
    )
    assert "pkgdir" in child._manifest["recursive_scope"]
    return child


def _hold(stack: ExitStack, repo: Path, paths) -> dict[str, int]:
    held = {}
    for relative in paths:
        flags = os.O_RDONLY
        if (repo / relative).is_dir():
            flags |= os.O_DIRECTORY
        held[relative] = stack.enter_context(_held(repo / relative, flags=flags))
    return held


def _refuses(journal, caplog, text: str) -> None:
    caplog.set_level(logging.INFO, logger=journals.__name__)
    caplog.clear()
    assert journal.restore(full=True) is False
    assert journal.active
    assert any(
        text in record.getMessage() or text in str(record.exc_info)
        for record in caplog.records
    )


def _edit_manifest(journal, edit) -> None:
    """Change the journal's manifest on disk and in memory alike."""

    path = journal.journal_dir / journals._MANIFEST
    manifest = json.loads(path.read_bytes())
    edit(manifest)
    path.write_text(json.dumps(manifest, indent=2))
    edit(journal._manifest)


def _tree_bytes(repo: Path) -> dict[str, str]:
    return {relative: (repo / relative).read_text() for relative in _TREE}


# -- the shape that refused before: kept, and the ancestor settles ------------


def test_child_full_restore_keeps_directory_root_and_parent_settles(
    keep_volume: Path,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    with ExitStack() as stack:
        held = _hold(stack, repo, (*_DIRECTORIES, *_FILES))
        assert child.restore(full=True)
        assert all(_links(fd) >= 1 for fd in held.values())
        assert parent.settle_or_restore(corpus)
    assert _tree_bytes(repo) == _TREE


def test_parent_full_restore_succeeds_after_kept_child(keep_volume: Path) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    with ExitStack() as stack:
        held = _hold(stack, repo, _DIRECTORIES)
        assert child.restore(full=True)
        assert all(_links(fd) >= 1 for fd in held.values())
        assert parent.restore(full=True)
        assert all(_links(fd) >= 1 for fd in held.values())


def test_three_children_in_a_row_then_parent_settles(keep_volume: Path) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    with ExitStack() as stack:
        held = _hold(stack, repo, _DIRECTORIES)
        for sequence, name in enumerate(("c1", "c2", "c3"), start=2):
            child = _child(repo, corpus, parent, name, sequence=sequence)
            (repo / "pkgdir" / "top.txt").write_text(f"{name} edit\n")
            assert child.restore(full=True)
            assert all(_links(fd) >= 1 for fd in held.values())
        assert parent.settle_or_restore(corpus)
    assert _tree_bytes(repo) == _TREE


# -- the reconcile beneath a kept directory -----------------------------------


def test_changed_file_is_replaced_and_unchanged_ones_kept(keep_volume: Path) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    (repo / "pkgdir" / "top.txt").write_text("changed by the writer\n")
    with ExitStack() as stack:
        held = _hold(stack, repo, (*_DIRECTORIES, *_FILES))
        assert child.restore(full=True)
        assert _links(held["pkgdir/top.txt"]) == 0
        assert _links(held["pkgdir/sub/leaf.txt"]) == 1
        assert all(_links(held[path]) >= 1 for path in _DIRECTORIES)
        assert parent.restore(full=True)
    assert _tree_bytes(repo) == _TREE


def test_added_entries_of_every_kind_are_removed(keep_volume: Path) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    (repo / "pkgdir" / "untracked.txt").write_text("added\n")
    (repo / "pkgdir" / "sub" / "x.cache").write_text("ignored\n")
    closed = repo / "pkgdir" / "sub" / "closed"
    closed.mkdir()
    (closed / "inside.txt").write_text("inside\n")
    closed.chmod(0)
    os.mkfifo(repo / "pkgdir" / "sub" / "deep" / "pipe")
    with ExitStack() as stack:
        held = _hold(stack, repo, _DIRECTORIES)
        assert child.restore(full=True)
        assert all(_links(fd) >= 1 for fd in held.values())
    assert sorted(os.listdir(repo / "pkgdir")) == ["sub", "top.txt"]
    assert sorted(os.listdir(repo / "pkgdir" / "sub")) == ["deep", "leaf.txt"]
    assert sorted(os.listdir(repo / "pkgdir" / "sub" / "deep")) == ["inner.txt"]
    assert parent.restore(full=True)


def test_removed_file_is_installed_and_mode_restored(keep_volume: Path) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    sub = repo / "pkgdir" / "sub"
    mode = stat.S_IMODE(sub.lstat().st_mode)
    child = _child(repo, corpus, parent)
    (sub / "leaf.txt").unlink()
    sub.chmod(0o750 if mode != 0o750 else 0o700)
    with ExitStack() as stack:
        held = _hold(stack, repo, _DIRECTORIES)
        assert child.restore(full=True)
        assert all(_links(fd) >= 1 for fd in held.values())
    assert stat.S_IMODE(sub.lstat().st_mode) == mode
    assert _tree_bytes(repo) == _TREE
    assert parent.restore(full=True)


def test_each_file_installed_beneath_a_kept_root_has_its_folder_synced(
    keep_volume: Path, monkeypatch,
) -> None:
    """A file linked into a folder the keep created anew is followed by a
    sync of that folder before the keep goes on to its kept directories."""

    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    events: list[tuple[str, str]] = []
    original_install = journals._install_bound_workspace_entry
    original_sync = journals._fsync_bound_directory

    def folder_of(descriptor: int) -> str:
        relative = os.path.relpath(os.readlink(f"/proc/self/fd/{descriptor}"), repo)
        return "" if relative == "." else Path(relative).as_posix()

    def install(root_fd, relative, *args, **kwargs):
        identity = original_install(root_fd, relative, *args, **kwargs)
        if kwargs.get("kind") == "file":
            events.append(("file", relative))
        return identity

    def sync(descriptor: int) -> None:
        events.append(("sync", folder_of(descriptor)))
        original_sync(descriptor)

    monkeypatch.setattr(journals, "_install_bound_workspace_entry", install)
    monkeypatch.setattr(journals, "_fsync_bound_directory", sync)
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        shutil.rmtree(repo / "pkgdir" / "sub")
        assert child.restore(full=True)
        assert _links(held["pkgdir"]) >= 1
    monkeypatch.undo()
    installed = [
        (index, path) for index, (kind, path) in enumerate(events) if kind == "file"
    ]
    assert sorted(path for _index, path in installed) == [
        "pkgdir/sub/deep/inner.txt", "pkgdir/sub/leaf.txt",
    ]
    # The keep turns to its kept directories once its installs are done; a
    # file's folder is synced before that, not left to any later pass.
    for index, path in installed:
        folder = PurePosixPath(path).parent.as_posix()
        later = events[index + 1:]
        assert ("sync", folder) in later, path
        assert later.index(("sync", folder)) < later.index(("sync", "pkgdir")), path
    assert _tree_bytes(repo) == _TREE


def test_added_symlink_is_removed_without_following(keep_volume: Path) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    outside = repo / "outside" / "keep.txt"
    before = outside.lstat()
    child = _child(repo, corpus, parent)
    os.symlink("../outside", repo / "pkgdir" / "ln")
    with ExitStack() as stack:
        held = _hold(stack, repo, _DIRECTORIES)
        assert child.restore(full=True)
        assert all(_links(fd) >= 1 for fd in held.values())
    assert not os.path.lexists(repo / "pkgdir" / "ln")
    after = outside.lstat()
    assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)
    assert outside.read_text() == _TREE["outside/keep.txt"]


def test_hard_linked_file_is_replaced_and_its_other_name_untouched(
    keep_volume: Path,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    other = repo / "outside" / "hard.cache"
    os.link(repo / "pkgdir" / "top.txt", other)
    linked = other.lstat()
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        assert child.restore(full=True)
        assert _links(held["pkgdir"]) >= 1
    top = (repo / "pkgdir" / "top.txt").lstat()
    assert (top.st_dev, top.st_ino) != (linked.st_dev, linked.st_ino)
    assert top.st_nlink == 1
    kept_other = other.lstat()
    assert (kept_other.st_dev, kept_other.st_ino) == (linked.st_dev, linked.st_ino)
    assert other.read_text() == _TREE["pkgdir/top.txt"]
    assert parent.restore(full=True)


def test_changed_file_flag_under_kept_directory_is_restored(
    keep_volume: Path,
) -> None:
    import fcntl

    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    target = repo / "pkgdir" / "top.txt"
    width = struct.calcsize("l")
    get_request = (2 << 30) | (width << 16) | (ord("f") << 8) | 1
    set_request = (1 << 30) | (width << 16) | (ord("f") << 8) | 2
    descriptor = os.open(target, os.O_RDONLY | os.O_NONBLOCK)
    try:
        buffer = bytearray(width)
        fcntl.ioctl(descriptor, get_request, buffer, True)
        flags = struct.unpack_from("=I", buffer, 0)[0] | _FS_NODUMP_FL
        update = bytearray(width)
        struct.pack_into("=I", update, 0, flags)
        try:
            fcntl.ioctl(descriptor, set_request, update)
        except OSError as exc:
            pytest.skip(f"cannot set a file flag here ({errno.errorcode.get(exc.errno)})")
        with ExitStack() as stack:
            held = _hold(stack, repo, ("pkgdir", "pkgdir/sub/leaf.txt"))
            assert child.restore(full=True)
            assert _links(descriptor) == 0
            assert _links(held["pkgdir"]) >= 1
            assert _links(held["pkgdir/sub/leaf.txt"]) == 1
    finally:
        os.close(descriptor)
    assert target.read_text() == _TREE["pkgdir/top.txt"]
    assert parent.restore(full=True)


# -- what still refuses, and what keeps nothing --------------------------------


def test_removed_captured_directory_is_installed_and_ancestor_refuses(
    keep_volume: Path, caplog,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir", "pkgdir/sub"))
        shutil.rmtree(repo / "pkgdir" / "sub")
        assert child.restore(full=True)
        assert _links(held["pkgdir"]) >= 1
        assert _links(held["pkgdir/sub"]) == 0
        assert _tree_bytes(repo) == _TREE
        _refuses(parent, caplog, "changed identity")


def test_directory_swapped_for_symlink_is_replaced_without_following(
    keep_volume: Path, caplog,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    keep = repo / "outside" / "keep.txt"
    before = keep.lstat()
    child = _child(repo, corpus, parent)
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir", "pkgdir/sub"))
        os.rename(repo / "pkgdir" / "sub", repo / "moved")
        os.symlink("../outside", repo / "pkgdir" / "sub")
        assert child.restore(full=True)
        assert _links(held["pkgdir"]) >= 1
        assert (repo / "pkgdir" / "sub").is_dir()
        assert not (repo / "pkgdir" / "sub").is_symlink()
        after = keep.lstat()
        assert (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino)
        assert keep.read_text() == _TREE["outside/keep.txt"]
        _refuses(parent, caplog, "changed identity")


def test_added_vcs_metadata_beneath_keeps_nothing(keep_volume: Path) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    (repo / "pkgdir" / "sub" / ".git").mkdir()
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        assert child.restore(full=True)
        # The plan meets a name it cannot address and replaces the root.
        assert _links(held["pkgdir"]) == 0
    assert not os.path.lexists(repo / "pkgdir" / "sub" / ".git")
    assert _tree_bytes(repo) == _TREE


def test_scoped_restore_still_recreates_its_directory_root(keep_volume: Path) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        assert child.restore(full=False)
        assert _links(held["pkgdir"]) == 0


def test_unreadable_flags_at_restore_keep_nothing(
    keep_volume: Path, monkeypatch, caplog,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    monkeypatch.setattr(journals, "_bound_descriptor_inode_flags", lambda fd: None)
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        assert child.restore(full=True)
        assert _links(held["pkgdir"]) == 0
    monkeypatch.undo()
    _refuses(parent, caplog, "changed identity")


def test_other_file_system_type_or_zero_generation_keeps_nothing(
    keep_volume: Path, monkeypatch,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    first = _child(repo, corpus, parent, "first")
    monkeypatch.setattr(journals, "_descriptor_filesystem_type", lambda fd: "tmpfs")
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        assert first.restore(full=True)
        assert _links(held["pkgdir"]) == 0
    monkeypatch.undo()

    second = _child(repo, corpus, parent, "second", sequence=3)
    real_word = journals._inode_ioctl_word

    def zero_generation(descriptor: int, kind: str, number: int):
        return 0 if kind == "v" else real_word(descriptor, kind, number)

    monkeypatch.setattr(journals, "_inode_ioctl_word", zero_generation)
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        assert second.restore(full=True)
        assert _links(held["pkgdir"]) == 0


def test_journal_without_attributes_key_keeps_nothing(
    keep_volume: Path, caplog,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    assert _KEY in child._manifest
    _edit_manifest(child, lambda manifest: manifest.pop(_KEY))
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        assert child.restore(full=True)
        assert _links(held["pkgdir"]) == 0
    _refuses(parent, caplog, "changed identity")


def test_corrupted_attributes_blob_restores_as_before(keep_volume: Path) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    binding = {**child._manifest[_KEY], "sha256": "0" * 64}
    _edit_manifest(child, lambda manifest: manifest.update({_KEY: dict(binding)}))
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        assert child.restore(full=True)
        assert _links(held["pkgdir"]) == 0
    assert _tree_bytes(repo) == _TREE


def test_name_added_before_reproof_fails_and_retains_journal(
    keep_volume: Path, monkeypatch, caplog,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    real = journals._reprove_bound_kept_directory
    added: list[str] = []

    def adding(*args, **kwargs):
        if not added:
            (repo / "pkgdir" / "late.txt").write_text("late\n")
            added.append("late")
        return real(*args, **kwargs)

    monkeypatch.setattr(journals, "_reprove_bound_kept_directory", adding)
    caplog.set_level(logging.INFO, logger=journals.__name__)
    assert child.restore(full=True) is False
    assert child.active
    assert any(
        "kept directory changed during reconcile" in record.getMessage()
        or "kept directory changed during reconcile" in str(record.exc_info)
        for record in caplog.records
    )


@pytest.mark.parametrize("code", [errno.EACCES, errno.EMFILE, errno.ENOTTY])
def test_failed_attribute_open_at_capture_never_raises(
    keep_volume: Path, monkeypatch, code: int,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)

    def failing(path, kind):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(journals, "_open_entry_attribute_descriptor", failing)
    child = _child(repo, corpus, parent)
    monkeypatch.undo()
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        assert child.restore(full=True)
        assert _links(held["pkgdir"]) == 0
    assert _tree_bytes(repo) == _TREE


def test_file_swapped_during_capture_has_no_record_and_is_replaced(
    keep_volume: Path, monkeypatch,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    target = repo / "pkgdir" / "top.txt"
    real = journals._open_entry_attribute_descriptor

    def swapping(path, kind):
        if Path(path) == target:
            stage = target.with_name(".stage")
            stage.write_bytes(target.read_bytes())
            stage.chmod(stat.S_IMODE(target.lstat().st_mode))
            os.replace(stage, target)
        return real(path, kind)

    monkeypatch.setattr(journals, "_open_entry_attribute_descriptor", swapping)
    child = _child(repo, corpus, parent)
    monkeypatch.undo()
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir", "pkgdir/top.txt", "pkgdir/sub/leaf.txt"))
        assert child.restore(full=True)
        assert _links(held["pkgdir"]) >= 1
        assert _links(held["pkgdir/top.txt"]) == 0
        assert _links(held["pkgdir/sub/leaf.txt"]) == 1
    assert _tree_bytes(repo) == _TREE


def test_oversized_attributes_are_omitted_and_begin_succeeds(
    keep_volume: Path, monkeypatch,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    monkeypatch.setattr(journals, "_SNAPSHOT_ENTRY_ATTRIBUTES_MAX_BYTES", 8)
    child = _child(repo, corpus, parent)
    assert _KEY not in child._manifest
    monkeypatch.setattr(journals, "_SNAPSHOT_ENTRY_ATTRIBUTES_MAX_BYTES", 1 << 26)
    monkeypatch.setattr(
        journals,
        "_SNAPSHOT_ENTRY_ATTRIBUTES_MANIFEST_HEADROOM",
        journals._MUTATION_JOURNAL_MAX_MANIFEST_BYTES,
    )
    second = _child(repo, corpus, parent, "second", sequence=3)
    assert _KEY not in second._manifest
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        assert second.restore(full=True)
        assert _links(held["pkgdir"]) == 0


def test_attributes_are_one_compact_blob_with_a_small_key(keep_volume: Path) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    binding = child._manifest[_KEY]
    assert sorted(binding) == ["sha256", "size"]
    blob = child.journal_dir / "blobs" / binding["sha256"]
    payload = blob.read_bytes()
    assert len(payload) == binding["size"]
    records = json.loads(payload)["records"]
    assert set(_DIRECTORIES) | set(_FILES) <= set(records)
    assert b"\n" not in payload


def test_swapped_directory_with_another_generation_is_not_kept(
    keep_volume: Path,
) -> None:
    descriptor = os.open(keep_volume, os.O_RDONLY | os.O_DIRECTORY)
    try:
        opened = os.fstat(descriptor)
        generation = journals._bound_descriptor_generation(descriptor)
        flags = journals._bound_descriptor_inode_flags(descriptor)
        record = {
            "device": opened.st_dev,
            "inode": opened.st_ino,
            "generation": generation,
            "uid": opened.st_uid,
            "gid": opened.st_gid,
            "inode_flags": flags,
            "project_id": None,
        }
        identity = (opened.st_dev, opened.st_ino)
        keep = journals._kept_bound_directory_identity(
            descriptor, opened, record=record, captured_identity=identity,
            root_device=opened.st_dev,
        )
        assert keep == (opened.st_dev, opened.st_ino, generation)
        swapped = journals._kept_bound_directory_identity(
            descriptor, opened, record={**record, "generation": generation + 1},
            captured_identity=identity, root_device=opened.st_dev,
        )
        assert swapped is None
        other_device = journals._kept_bound_directory_identity(
            descriptor, opened, record=record, captured_identity=identity,
            root_device=opened.st_dev + 1,
        )
        assert other_device is None
    finally:
        os.close(descriptor)


def test_reused_inode_number_is_replaced_and_ancestor_refuses(
    keep_volume: Path, caplog,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    sub = repo / "pkgdir" / "sub"
    old = sub.lstat()
    shutil.rmtree(sub)
    for _attempt in range(64):
        sub.mkdir()
        if sub.lstat().st_ino == old.st_ino:
            break
        sub.rmdir()
    else:
        pytest.skip("the freed inode number was not handed out again here")
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir", "pkgdir/sub"))
        assert child.restore(full=True)
        assert _links(held["pkgdir"]) >= 1
        assert _links(held["pkgdir/sub"]) == 0
    _refuses(parent, caplog, "changed identity")


def _deep_tree(depth: int, width: int) -> dict[str, str]:
    files = {}
    for branch in range(width):
        parts = ["pkgdir", f"b{branch}"]
        for level in range(depth - 1):
            parts.append(f"d{level}")
        files["/".join(parts) + "/f.txt"] = f"{branch}\n"
    return files


@pytest.mark.parametrize(
    ("depth", "width", "limit"),
    # The deep variant gets a larger limit: the later directory proofs that
    # every full restore runs hold about two descriptors per depth level.
    [(8, 25, 64), (40, 2, 128)],
)
def test_many_kept_directories_fit_a_small_open_file_limit(
    keep_volume: Path, depth: int, width: int, limit: int,
) -> None:
    resource = pytest.importorskip("resource")
    repo, corpus, parent = _workspace(keep_volume, _deep_tree(depth, width))
    child = _child(repo, corpus, parent)
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    root = repo / "pkgdir" / "b0"
    with _held(root, flags=os.O_RDONLY | os.O_DIRECTORY) as held:
        resource.setrlimit(resource.RLIMIT_NOFILE, (min(limit, hard), hard))
        try:
            restored = child.restore(full=True)
        finally:
            resource.setrlimit(resource.RLIMIT_NOFILE, (soft, hard))
        assert restored
        assert _links(held) >= 1
    assert parent.restore(full=True)


# -- the attribute blob and the manifest's ceiling -----------------------------


def _lone_journal(base: Path, name: str, extra: dict[str, str]):
    """A journal of a committed ``pkgdir`` tree, alone in its run."""

    base.mkdir()
    repo, corpus = _setup(base)
    for relative, text in {**_TREE, **extra}.items():
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "tree")
    return _begin(repo, corpus, name, scope=("pkgdir/",), sequence=1)


def _attribute_blobs(journal_dir: Path) -> list[str]:
    marker = b'"schema":"' + journals._SNAPSHOT_ENTRY_ATTRIBUTES_SCHEMA.encode()
    found = []
    for blob in (journal_dir / "blobs").iterdir():
        if blob.is_file() and blob.stat().st_size < (1 << 24):
            if marker in blob.read_bytes():
                found.append(blob.name)
    return found


def test_manifest_rule_leaves_no_unreferenced_blob(
    keep_volume: Path, monkeypatch,
) -> None:
    monkeypatch.setattr(
        journals,
        "_SNAPSHOT_ENTRY_ATTRIBUTES_MANIFEST_HEADROOM",
        journals._MUTATION_JOURNAL_MAX_MANIFEST_BYTES,
    )
    journal = _lone_journal(keep_volume / "wa", "lone", {})
    monkeypatch.undo()
    assert _KEY not in journal._manifest
    assert _attribute_blobs(journal.journal_dir) == []


def test_failed_blob_write_leaves_no_blob(keep_volume: Path, monkeypatch) -> None:
    real = journals._write_snapshot_entry_attributes_blob

    def failing(journal_dir, blob, payload):
        real(journal_dir, blob, payload)
        raise OSError(errno.EIO, os.strerror(errno.EIO))

    monkeypatch.setattr(journals, "_write_snapshot_entry_attributes_blob", failing)
    journal = _lone_journal(keep_volume / "wa", "lone", {})
    monkeypatch.undo()
    assert _KEY not in journal._manifest
    assert _attribute_blobs(journal.journal_dir) == []


def test_manifest_replace_near_its_ceiling_still_succeeds(
    keep_volume: Path, monkeypatch,
) -> None:
    for name in ("wa", "wb"):
        (keep_volume / name).mkdir()
    probe_repo, probe_corpus, probe_parent = _workspace(keep_volume / "wa")
    probe = _child(probe_repo, probe_corpus, probe_parent)
    probe_size = (probe.journal_dir / journals._MANIFEST).stat().st_size
    headroom = journals._SNAPSHOT_ENTRY_ATTRIBUTES_MANIFEST_HEADROOM
    ceiling = probe_size + headroom + 4096
    repo, corpus, parent = _workspace(keep_volume / "wb")
    monkeypatch.setattr(journals, "_MUTATION_JOURNAL_MAX_MANIFEST_BYTES", ceiling)
    child = _child(repo, corpus, parent)
    size = (child.journal_dir / journals._MANIFEST).stat().st_size
    # The key is kept and the begin manifest sits just inside the headroom.
    assert _KEY in child._manifest
    assert ceiling - headroom - 8192 <= size <= ceiling - headroom
    real_write = journals.WorkspaceMutationJournal._write
    writes: list[int] = []

    def counting(self) -> None:
        writes.append(1)
        real_write(self)

    monkeypatch.setattr(journals.WorkspaceMutationJournal, "_write", counting)
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        assert child.restore(full=True)
        assert _links(held["pkgdir"]) >= 1
    assert writes
    assert parent.settle_or_restore(corpus)


def _manifest_bytes(manifest) -> int:
    return len(json.dumps(manifest, indent=2, default=str).encode("utf-8"))


def _lone_repository_journal(base: Path):
    """A repository with a committed ``pkgdir`` tree and one journal of it."""

    base.mkdir()
    repo, corpus = _setup(base)
    for relative, text in _TREE.items():
        target = repo / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "tree")
    return repo, _begin(repo, corpus, "lone", scope=("pkgdir/",), sequence=1)


def test_manifest_replace_within_the_keys_bytes_of_the_ceiling_still_succeeds(
    keep_volume: Path, monkeypatch,
) -> None:
    # One journal alone, so that only its own manifest meets the ceiling.
    # Measure the key's bytes and how far a full restore grows the manifest
    # it replaces.  Two journals of the same tree differ in their manifests'
    # sizes (their Git object stores need not hold the same number of
    # directories), so no size of this journal is applied to the next.
    _probe_repo, probe = _lone_repository_journal(keep_volume / "wa")
    probe_path = probe.journal_dir / journals._MANIFEST
    probe_size = probe_path.stat().st_size
    keyless = dict(probe._manifest)
    del keyless[_KEY]
    key_bytes = probe_size - _manifest_bytes(keyless)
    real_write = journals.WorkspaceMutationJournal._write
    sizes: dict[Path, list[int]] = {}

    def measuring(self) -> None:
        real_write(self)
        path = self.journal_dir / journals._MANIFEST
        sizes.setdefault(self.journal_dir, []).append(path.stat().st_size)

    monkeypatch.setattr(journals.WorkspaceMutationJournal, "_write", measuring)
    assert probe.restore(full=True)
    monkeypatch.undo()
    growth = max(sizes[probe.journal_dir]) - probe_size
    assert growth >= 0 and key_bytes > 0
    # Begun under a ceiling inside the key's headroom, the journal leaves
    # the key out.
    headroom = journals._SNAPSHOT_ENTRY_ATTRIBUTES_MANIFEST_HEADROOM
    monkeypatch.setattr(journals, "_MUTATION_JOURNAL_MAX_MANIFEST_BYTES", headroom)
    repo, journal = _lone_repository_journal(keep_volume / "wb")
    assert _KEY not in journal._manifest
    blobs = _attribute_blobs(journal.journal_dir)
    begin_size = (journal.journal_dir / journals._MANIFEST).stat().st_size
    # A ceiling, set from this journal's own manifest, that the replace fits
    # under without the key and would exceed with it.
    ceiling = begin_size + growth + key_bytes - key_bytes // 2
    monkeypatch.setattr(journals, "_MUTATION_JOURNAL_MAX_MANIFEST_BYTES", ceiling)
    monkeypatch.setattr(journals.WorkspaceMutationJournal, "_write", measuring)
    (repo / "pkgdir" / "top.txt").write_text("changed by the writer\n")
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir",))
        assert journal.restore(full=True)
        # The key was left out, so nothing is kept: today's replacement.
        assert _links(held["pkgdir"]) == 0
    largest = max([begin_size, *sizes[journal.journal_dir]])
    assert largest <= ceiling < largest + key_bytes
    assert _KEY not in journal._manifest
    assert blobs == []
    assert _tree_bytes(repo) == _TREE


# -- capture swaps, verity, set-gid and a moved HEAD ---------------------------


def _attribute_records(journal) -> dict[str, object]:
    binding = journal._manifest[_KEY]
    payload = (journal.journal_dir / "blobs" / binding["sha256"]).read_bytes()
    return json.loads(payload)["records"]


def test_directory_swapped_for_symlink_at_capture_has_no_record(
    keep_volume: Path, monkeypatch,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    sub = repo / "pkgdir" / "sub"
    moved = repo / "moved"
    real = journals._open_entry_attribute_descriptor

    def swapping(path, kind):
        if Path(path) != sub:
            return real(path, kind)
        os.rename(sub, moved)
        os.symlink("../outside", sub)
        try:
            return real(path, kind)
        finally:
            os.unlink(sub)
            os.rename(moved, sub)

    monkeypatch.setattr(journals, "_open_entry_attribute_descriptor", swapping)
    child = _child(repo, corpus, parent)
    monkeypatch.undo()
    records = _attribute_records(child)
    assert "pkgdir/sub" not in records
    assert "pkgdir" in records
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir/sub",))
        assert child.restore(full=True)
        assert _links(held["pkgdir/sub"]) == 0
    assert _tree_bytes(repo) == _TREE


def test_verity_enabled_on_a_kept_file_is_replaced(keep_volume: Path) -> None:
    import fcntl

    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    target = repo / "pkgdir" / "top.txt"
    # version 1, SHA-256, 4096-byte blocks, no salt, no signature
    argument = bytearray(128)
    struct.pack_into("=IIII", argument, 0, 1, 1, 4096, 0)
    enable_request = (1 << 30) | (len(argument) << 16) | (ord("f") << 8) | 133
    descriptor = os.open(target, os.O_RDONLY)
    try:
        try:
            fcntl.ioctl(descriptor, enable_request, bytes(argument))
        except OSError as exc:
            pytest.skip(f"cannot enable verity here ({errno.errorcode.get(exc.errno)})")
        with ExitStack() as stack:
            held = _hold(stack, repo, ("pkgdir", "pkgdir/sub/leaf.txt"))
            assert child.restore(full=True)
            assert _links(descriptor) == 0
            assert _links(held["pkgdir"]) >= 1
            assert _links(held["pkgdir/sub/leaf.txt"]) == 1
    finally:
        os.close(descriptor)
    assert target.read_text() == _TREE["pkgdir/top.txt"]


def test_set_gid_added_on_a_kept_parent_checks_files_by_the_snapshot_mode(
    keep_volume: Path,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    sub = repo / "pkgdir" / "sub"
    others = [group for group in os.getgroups() if group != os.getegid()]
    if not others:
        pytest.skip("no supplementary group to give the parent directory")
    try:
        os.chown(sub, -1, others[0])
    except OSError as exc:
        pytest.skip(f"cannot change the directory's group ({errno.errorcode.get(exc.errno)})")
    mode = stat.S_IMODE(sub.lstat().st_mode)
    assert not mode & stat.S_ISGID
    leaf = sub / "leaf.txt"
    assert leaf.lstat().st_gid == os.getegid()
    child = _child(repo, corpus, parent)
    # The writer adds set-gid: by the live mode the file would need the
    # directory's group; by the snapshot mode it keeps the process group.
    sub.chmod(mode | stat.S_ISGID)
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir/sub", "pkgdir/sub/leaf.txt"))
        assert child.restore(full=True)
        assert _links(held["pkgdir/sub"]) >= 1
        assert _links(held["pkgdir/sub/leaf.txt"]) == 1
    assert stat.S_IMODE(sub.lstat().st_mode) == mode
    assert leaf.lstat().st_gid == os.getegid()
    assert _tree_bytes(repo) == _TREE


def _observe_after_reset(monkeypatch, path: Path) -> list[bool]:
    real = journals._git
    seen: list[bool] = []

    def observing(cwd, *args, **kwargs):
        result = real(cwd, *args, **kwargs)
        if "reset" in args and "--hard" in args:
            seen.append(os.path.lexists(path))
        return result

    monkeypatch.setattr(journals, "_git", observing)
    return seen


def test_directory_removed_by_the_reset_is_installed_anew_and_ancestor_refuses(
    keep_volume: Path, monkeypatch, caplog,
) -> None:
    # Empty at capture: Git tracks no directory, so the reset removes it
    # once the writer's committed file inside it is gone.
    repo, corpus, parent = _workspace(keep_volume, empty=("pkgdir/emptyish",))
    emptyish = repo / "pkgdir" / "emptyish"
    child = _child(repo, corpus, parent)
    captured = child._manifest["directory_identities"]["pkgdir/emptyish"]
    assert parent._manifest["directory_identities"]["pkgdir/emptyish"] == captured
    (emptyish / "new.txt").write_text("committed by the writer\n")
    _git(repo, "add", "pkgdir/emptyish/new.txt")
    _git(repo, "commit", "-qm", "writer")
    current = emptyish.lstat()
    assert (current.st_dev, current.st_ino) == (
        captured["device"], captured["inode"],
    )
    seen = _observe_after_reset(monkeypatch, emptyish)
    with ExitStack() as stack:
        held = _hold(stack, repo, ("pkgdir", "pkgdir/emptyish"))
        assert child.restore(full=True)
        assert seen == [False]
        assert _links(held["pkgdir/emptyish"]) == 0
        assert _links(held["pkgdir"]) >= 1
    monkeypatch.undo()
    after = emptyish.lstat()
    assert stat.S_ISDIR(after.st_mode)
    assert (after.st_dev, after.st_ino) != (captured["device"], captured["inode"])
    assert not (emptyish / "new.txt").exists()
    _refuses(parent, caplog, "changed identity")


def test_head_moved_outside_the_directory_keeps_it_and_ancestor_settles(
    keep_volume: Path, monkeypatch,
) -> None:
    repo, corpus, parent = _workspace(keep_volume)
    child = _child(repo, corpus, parent)
    (repo / "other.txt").write_text("committed by the writer\n")
    _git(repo, "add", "other.txt")
    _git(repo, "commit", "-qm", "writer")
    seen = _observe_after_reset(monkeypatch, repo / "pkgdir")
    with ExitStack() as stack:
        held = _hold(stack, repo, (*_DIRECTORIES, *_FILES))
        assert child.restore(full=True)
        assert seen == [True]
        assert all(_links(fd) >= 1 for fd in held.values())
        monkeypatch.undo()
        assert parent.settle_or_restore(corpus)
    assert not (repo / "other.txt").exists()
    assert _tree_bytes(repo) == _TREE
