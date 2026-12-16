# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A nested child's full rollback and the files its live parent tracks.

A slice that is set aside keeps its journal open in ``prepared_rollback``.
Later journals are begun with it as their parent.  When such a child is
restored in full, every dirty tracked file of the workspace is a root of that
restore, the parent's out-of-scope files included.  The parent's own scoped
restore later compares each tracked path's device and inode with what it
recorded.

These tests watch the file object, not its inode number: a descriptor held
across the child's restore shows a link count of zero when the object was
replaced and one when it was kept.  Holding that descriptor also keeps the old
inode allocated, so a replacement always receives another number and the
parent's refusal is shown deterministically on every volume.
"""

from __future__ import annotations

import errno
import logging
import os
import stat
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import pytest

from assay import Implementation
from crucible.workflows import _mutation_journal as journals
from .test_workflows_tier_mutation_transaction import _git, _setup


EARLIER = "prior.py"
EARLIER_BYTES = b"# landed by an earlier tier\n"
_REFUSAL = "tracked path authority changed"


def _begin(repo: Path, corpus, name: str, *, scope, sequence, parent=None,
           recorded: tuple[str, ...] = ()):
    return journals.WorkspaceMutationJournal.begin(
        cwd=repo,
        journal_root=corpus.spec_dir / "runs" / name / "mutations",
        slice_id=name,
        scope=scope,
        sequence=sequence,
        spec=corpus.latest_spec(),
        parent_transaction_id=(
            parent.transaction_id if parent is not None else None
        ),
        _recorded_tracked_rewrites=recorded,
    )


def _set_aside(repo: Path, corpus, journal) -> None:
    """Leave a slice's journal open in ``prepared_rollback`` like a deferral."""

    from assay.primitives.implement import capture_workspace_delta
    from crucible.workflows._run import exec_ctx_now

    (repo / "a.py").write_text("# set-aside slice edit\n")
    diff, files, base = capture_workspace_delta(
        cwd=str(repo), path_scope=("a.py",),
    )
    failed = Implementation(
        slice_id="s0",
        base_commit=base,
        result_commit=None,
        diff_ref=corpus.put_artifact(
            diff, kind="diffs", name_hint="set-aside.diff",
        ),
        transcript_ref=corpus.put_artifact(
            b"[]", kind="transcripts", name_hint="set-aside.json",
        ),
        files_modified=files,
        scope_escapes=(),
        classification="dev_verify_failed",
        execution=exec_ctx_now("test"),
    )
    journal.prepare(failed, keep=False)
    assert journal.state == "prepared_rollback"


def _parent(tmp_path: Path, *, recorded: tuple[str, ...] = ()):
    """A workspace with an earlier tier's dirty file and a set-aside parent."""

    repo, corpus = _setup(tmp_path)
    (repo / EARLIER).write_bytes(EARLIER_BYTES)
    parent = _begin(
        repo, corpus, "set_aside", scope=("a.py",), sequence=1,
        recorded=recorded,
    )
    _set_aside(repo, corpus, parent)
    return repo, corpus, parent


def _child(repo: Path, corpus, parent, name: str = "attack", *,
           scope=("a.py",), sequence: int = 2,
           recorded: tuple[str, ...] = ()):
    return _begin(
        repo, corpus, name, scope=scope, sequence=sequence, parent=parent,
        recorded=recorded,
    )


@contextmanager
def _held(path: Path, *, flags: int = os.O_RDONLY) -> Iterator[int]:
    descriptor = os.open(path, flags | os.O_NOFOLLOW)
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _links(descriptor: int) -> int:
    return os.fstat(descriptor).st_nlink


def _identity(path: Path) -> tuple[int, int]:
    metadata = path.lstat()
    return metadata.st_dev, metadata.st_ino


def _parent_refuses(
    parent, corpus, caplog, text: str = _REFUSAL, *, recover: bool = True,
) -> None:
    caplog.set_level(logging.INFO, logger=journals.__name__)
    caplog.clear()
    assert parent.settle_or_restore(corpus) is False
    assert parent.active
    assert any(text in record.getMessage() or text in str(record.exc_info)
               for record in caplog.records)
    if recover:
        # The refusal stays fail-closed and recoverable: the parent's own
        # full restore installs every root with its own authority.
        assert parent.restore(full=True)


# -- kept: the same object survives, and the parent's restore passes ---------


def test_unchanged_out_of_scope_file_is_kept_and_parent_restore_passes(
    tmp_path: Path,
) -> None:
    repo, corpus, parent = _parent(tmp_path)
    child = _child(repo, corpus, parent)
    (repo / "a.py").write_text("# attack-phase edit\n")
    before = _identity(repo / EARLIER)

    with _held(repo / EARLIER) as descriptor:
        assert child.restore(full=True)
        assert _links(descriptor) == 1
    assert _identity(repo / EARLIER) == before
    assert (repo / EARLIER).read_bytes() == EARLIER_BYTES
    assert (repo / "a.py").read_text() == "# set-aside slice edit\n"

    assert parent.settle_or_restore(corpus)
    assert not parent.active
    assert (repo / "a.py").read_text() == "# baseline a.py\n"
    assert (repo / EARLIER).read_bytes() == EARLIER_BYTES
    assert _identity(repo / EARLIER) == before


def test_kept_file_with_drifted_ctime_passes_the_child_post_restore_check(
    tmp_path: Path,
) -> None:
    repo, corpus, parent = _parent(tmp_path)
    child = _child(repo, corpus, parent)
    target = repo / EARLIER
    original = target.lstat()
    # A metadata round trip: same bytes and mode, a later change time, so
    # the path drifts from the child's recorded metadata.
    target.chmod(0o600)
    target.chmod(stat.S_IMODE(original.st_mode))
    os.utime(target, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert target.lstat().st_ctime_ns != original.st_ctime_ns
    assert EARLIER in child._tracked_metadata_drift_paths(repo)

    with _held(target) as descriptor:
        assert child.restore(full=True)
        assert _links(descriptor) == 1
    assert target.read_bytes() == EARLIER_BYTES

    assert parent.settle_or_restore(corpus)
    assert not parent.active


def test_three_nested_children_restored_in_order_then_parent_settles(
    tmp_path: Path,
) -> None:
    repo, corpus, parent = _parent(tmp_path)
    post = _child(
        repo, corpus, parent, "post", scope=("a.py", "added_test.py"),
        sequence=2,
    )
    tests = _child(
        repo, corpus, post, "tests", scope=("added_test.py",), sequence=3,
    )
    attack = _child(
        repo, corpus, tests, "breach", scope=("a.py",), sequence=4,
    )
    (repo / "a.py").write_text("# breach edit\n")
    (repo / "added_test.py").write_text("# added by the attack phase\n")
    before = _identity(repo / EARLIER)

    with _held(repo / EARLIER) as descriptor:
        # The innermost journal first, then the stack unwinds outward.
        assert attack.restore(full=True)
        assert _links(descriptor) == 1
        assert tests.restore(full=True)
        assert _links(descriptor) == 1
        assert post.settle_or_restore(corpus)
        assert _links(descriptor) == 1
        assert parent.settle_or_restore(corpus)
        assert _links(descriptor) == 1
    assert not any(j.active for j in (attack, tests, post, parent))
    assert _identity(repo / EARLIER) == before
    assert (repo / EARLIER).read_bytes() == EARLIER_BYTES
    assert (repo / "a.py").read_text() == "# baseline a.py\n"
    assert not (repo / "added_test.py").exists()


# -- replaced as today: any difference or doubt ------------------------------


def test_really_changed_out_of_scope_file_is_replaced_and_parent_still_refuses(
    tmp_path: Path, caplog,
) -> None:
    repo, corpus, parent = _parent(tmp_path)
    child = _child(repo, corpus, parent)
    (repo / EARLIER).write_bytes(b"# changed during the attack phase\n")

    with _held(repo / EARLIER) as descriptor:
        assert child.restore(full=True)
        assert _links(descriptor) == 0
        assert (repo / EARLIER).read_bytes() == EARLIER_BYTES
        # This stays a refusal: the parent recorded the replaced object.
        _parent_refuses(parent, corpus, caplog)


def test_hard_linked_file_is_never_kept_and_parent_still_refuses(
    tmp_path: Path, caplog,
) -> None:
    repo, corpus, parent = _parent(tmp_path)
    child = _child(repo, corpus, parent)
    alias = tmp_path / "alias-outside-the-checkout"
    os.link(repo / EARLIER, alias)

    with _held(repo / EARLIER) as descriptor:
        assert _links(descriptor) == 2
        assert child.restore(full=True)
        # The name was removed: only the alias still links the old object.
        assert _links(descriptor) == 1
        assert os.stat(alias).st_ino == os.fstat(descriptor).st_ino
        assert (repo / EARLIER).lstat().st_ino != os.fstat(descriptor).st_ino
        assert (repo / EARLIER).lstat().st_nlink == 1
        _parent_refuses(parent, corpus, caplog)


def test_symlink_root_is_recreated_as_today(tmp_path: Path, caplog) -> None:
    repo, corpus = _setup(tmp_path)
    os.symlink("a.py", repo / "link")
    _git(repo, "add", "link")
    _git(repo, "commit", "-qm", "link")
    (repo / "link").unlink()
    os.symlink("b.py", repo / "link")
    parent = _begin(repo, corpus, "set_aside", scope=("a.py",), sequence=1)
    _set_aside(repo, corpus, parent)
    child = _child(repo, corpus, parent)

    with _held(repo / "link", flags=os.O_PATH) as descriptor:
        assert child.restore(full=True)
        assert _links(descriptor) == 0
        assert os.readlink(repo / "link") == "b.py"
        _parent_refuses(parent, corpus, caplog)


def test_non_regular_entry_is_recreated_as_today(
    tmp_path: Path, caplog,
) -> None:
    repo, corpus, parent = _parent(tmp_path)
    child = _child(repo, corpus, parent)
    target = repo / EARLIER

    with _held(target) as descriptor:
        target.unlink()
        os.mkfifo(target)
        assert child.restore(full=True)
        assert stat.S_ISREG(target.lstat().st_mode)
        assert target.read_bytes() == EARLIER_BYTES
        _parent_refuses(parent, corpus, caplog)


def test_file_whose_mode_differs_is_replaced(tmp_path: Path, caplog) -> None:
    repo, corpus, parent = _parent(tmp_path)
    child = _child(repo, corpus, parent)
    target = repo / EARLIER
    mode = stat.S_IMODE(target.lstat().st_mode)
    target.chmod(0o600)

    with _held(target) as descriptor:
        assert child.restore(full=True)
        assert _links(descriptor) == 0
        assert stat.S_IMODE(target.lstat().st_mode) == mode
        _parent_refuses(parent, corpus, caplog)


def _xattrs_supported(path: Path) -> bool:
    if not hasattr(os, "setxattr"):
        return False
    probe = path / "xattr-probe"
    probe.write_bytes(b"probe\n")
    try:
        os.setxattr(probe, "user.crucible_probe", b"1")
    except OSError as exc:
        if exc.errno in {errno.ENOTSUP, errno.EOPNOTSUPP, errno.EPERM}:
            return False
        raise
    finally:
        probe.unlink()
    return True


def test_file_whose_extended_attribute_differs_is_replaced(
    tmp_path: Path, caplog,
) -> None:
    if not _xattrs_supported(tmp_path):
        pytest.skip("the test volume does not store user extended attributes")
    repo, corpus, parent = _parent(tmp_path)
    child = _child(repo, corpus, parent)
    target = repo / EARLIER
    os.setxattr(target, "user.crucible_marker", b"set during the attack")

    with _held(target) as descriptor:
        assert child.restore(full=True)
        assert _links(descriptor) == 0
        assert "user.crucible_marker" not in os.listxattr(target)
        _parent_refuses(parent, corpus, caplog)


def _other_owner() -> tuple[int, int] | None:
    """Return a (uid, gid) change this process may apply, or ``None``."""

    if os.geteuid() == 0:
        return 65534, -1
    for group in os.getgroups():
        if group != os.getegid():
            return -1, group
    return None


def test_file_whose_owner_differs_is_replaced(tmp_path: Path, caplog) -> None:
    change = _other_owner()
    if change is None:
        pytest.skip(
            "this process can neither change a file's user nor move it to "
            "another group it belongs to"
        )
    repo, corpus, parent = _parent(tmp_path)
    child = _child(repo, corpus, parent)
    target = repo / EARLIER
    os.chown(target, *change)

    with _held(target) as descriptor:
        assert child.restore(full=True)
        assert _links(descriptor) == 0
        assert target.lstat().st_uid == os.geteuid()
        assert target.lstat().st_gid == os.getegid()
        _parent_refuses(parent, corpus, caplog)


def test_directory_root_under_recursive_scope_is_kept_and_parent_settles(
    tmp_path: Path, caplog,
) -> None:
    from .test_mutation_journal_directory_keep import _volume_refusal

    reason = _volume_refusal(tmp_path)
    if reason is not None:
        pytest.skip(reason)
    repo, corpus = _setup(tmp_path)
    (repo / "pkg").mkdir()
    (repo / "pkg" / "mod.py").write_text("# baseline module\n")
    _git(repo, "add", "pkg")
    _git(repo, "commit", "-qm", "pkg")
    (repo / "pkg" / "mod.py").write_text("# landed by an earlier tier\n")
    parent = _begin(repo, corpus, "set_aside", scope=("a.py",), sequence=1)
    _set_aside(repo, corpus, parent)
    child = _child(repo, corpus, parent, scope=("pkg/",))
    assert "pkg" in child._manifest["recursive_scope"]

    with _held(repo / "pkg", flags=os.O_RDONLY | os.O_DIRECTORY) as directory:
        with _held(repo / "pkg" / "mod.py") as descriptor:
            assert child.restore(full=True)
            # A directory root that is the captured object stays in place
            # with its unchanged file, so the parent finds what it recorded.
            assert _links(descriptor) == 1
            assert _links(directory) >= 1
            assert parent.settle_or_restore(corpus)


def test_same_bytes_replacement_before_child_begins_still_refuses_parent(
    tmp_path: Path, caplog,
) -> None:
    repo, corpus, parent = _parent(tmp_path)
    target = repo / EARLIER
    with _held(target) as original:
        stage = target.with_name(".stage")
        stage.write_bytes(EARLIER_BYTES)
        stage.chmod(stat.S_IMODE(target.lstat().st_mode))
        os.replace(stage, target)
        assert _links(original) == 0
        child = _child(repo, corpus, parent)
        with _held(target) as replacement:
            assert child.restore(full=True)
            # The child keeps the object it snapshotted, but that is not the
            # object the parent recorded: unchanged, the parent refuses.
            assert _links(replacement) == 1
            _parent_refuses(parent, corpus, caplog)


def test_recorded_same_bytes_replacement_before_child_begins_parent_passes(
    tmp_path: Path,
) -> None:
    recorded = (EARLIER,)
    repo, corpus, parent = _parent(tmp_path, recorded=recorded)
    target = repo / EARLIER
    with _held(target) as original:
        stage = target.with_name(".stage")
        stage.write_bytes(EARLIER_BYTES)
        stage.chmod(stat.S_IMODE(target.lstat().st_mode))
        os.replace(stage, target)
        assert _links(original) == 0
        child = _child(repo, corpus, parent, recorded=recorded)
        assert child.restore(full=True)
        # A recorded rewrite rebinds by content, exactly as before.
        assert parent.settle_or_restore(corpus)
    assert target.read_bytes() == EARLIER_BYTES


def test_write_racing_the_examination_is_not_kept(
    tmp_path: Path, monkeypatch, caplog,
) -> None:
    repo, corpus, parent = _parent(tmp_path)
    child = _child(repo, corpus, parent)
    target = repo / EARLIER
    original = target.lstat()
    real_inventory = journals._bound_descriptor_xattr_inventory
    raced: list[str] = []

    def racing_inventory(descriptor: int, *, label: str):
        opened = os.fstat(descriptor)
        if (
            not raced
            and (opened.st_dev, opened.st_ino)
            == (original.st_dev, original.st_ino)
        ):
            # Another writer changes the object's first byte while it is examined.
            with open(target, "r+b") as stream:
                stream.write(b"!")
            raced.append(label)
        return real_inventory(descriptor, label=label)

    monkeypatch.setattr(
        journals, "_bound_descriptor_xattr_inventory", racing_inventory,
    )
    with _held(target) as descriptor:
        assert child.restore(full=True)
        assert raced == [EARLIER]
        assert _links(descriptor) == 0
        assert target.read_bytes() == EARLIER_BYTES
        monkeypatch.undo()
        _parent_refuses(parent, corpus, caplog)


# -- a run that never restores in full is unaffected -------------------------


def test_scoped_restore_is_unaffected_and_still_recreates_its_roots(
    tmp_path: Path, monkeypatch,
) -> None:
    repo, corpus = _setup(tmp_path)
    (repo / EARLIER).write_bytes(EARLIER_BYTES)
    journal = _begin(repo, corpus, "scoped", scope=("a.py",), sequence=1)
    examined: list[str] = []
    real_examination = journals._unchanged_bound_workspace_file_identity

    def spy(*args, **kwargs):
        examined.append(kwargs["label"])
        return real_examination(*args, **kwargs)

    monkeypatch.setattr(
        journals, "_unchanged_bound_workspace_file_identity", spy,
    )
    _set_aside(repo, corpus, journal)
    (repo / "a.py").write_text("# baseline a.py\n")
    other_before = _identity(repo / EARLIER)

    with _held(repo / "a.py") as descriptor:
        assert journal.settle_or_restore(corpus)
        # A scoped root holding its snapshot bytes is still replaced.
        assert _links(descriptor) == 0
    assert examined == []
    assert (repo / "a.py").read_text() == "# baseline a.py\n"
    assert _identity(repo / EARLIER) == other_before
    assert (repo / EARLIER).read_bytes() == EARLIER_BYTES
