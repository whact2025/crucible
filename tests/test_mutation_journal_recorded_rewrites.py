# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Recorded same-content rewrites of tracked paths outside a slice's scope.

A task's own gate run may rewrite tracked files or symlinks with identical
content on every run.  A journal begun with such a record accepts a drifted
recorded path only when its kind, link count, permission bits, xattrs and
content (or symlink target) still equal that journal's baseline, verified by
content at every look.  Everything else is refused or charged as before.
"""

from __future__ import annotations

import errno
import hashlib
import json
import logging
import os
import shutil
import stat
from pathlib import Path

import pytest

from crucible.workflows import _mutation_journal as journals
from tests.test_workflows_tier_mutation_transaction import (
    _add_clean_submodule,
    _git,
    _setup,
)


FIXTURE = "data/fixture.txt"
OTHER = "data/other.txt"
LINK = "data/link"
_PREFIX = "changed tracked path type, link count, or Git-invisible mode: "


def _setup_fixtures(tmp_path: Path):
    repo, corpus = _setup(tmp_path)
    data = repo / "data"
    data.mkdir()
    (data / "fixture.txt").write_bytes(b"fixture baseline\n")
    (data / "other.txt").write_bytes(b"other baseline\n")
    os.symlink("fixture.txt", data / "link")
    _git(repo, "add", "data")
    _git(repo, "commit", "-qm", "fixtures")
    return repo, corpus


def _begin(
    repo: Path,
    corpus,
    name: str,
    *,
    scope: tuple[str, ...] = ("a.py",),
    recorded: tuple[str, ...] = (),
    sequence: int = 1,
    parent=None,
):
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


def _rewrite(path: Path, how: str, payload: bytes | None = None) -> None:
    """Rewrite one tracked file or symlink the way a test suite might."""

    if path.is_symlink():
        target = os.readlink(path) if payload is None else payload.decode()
        if how == "recreate":
            path.unlink()
            os.symlink(target, path)
        elif how == "rename_over":
            stage = path.with_name(f".{path.name}.stage")
            os.symlink(target, stage)
            os.replace(stage, path)
        elif how == "touch":
            os.utime(path, follow_symlinks=False)
        else:
            raise AssertionError(how)
        return
    data = path.read_bytes() if payload is None else payload
    mode = stat.S_IMODE(path.stat().st_mode)
    if how == "in_place":
        path.write_bytes(data)
    elif how == "recreate":
        path.unlink()
        path.write_bytes(data)
        path.chmod(mode)
    elif how == "rename_over":
        stage = path.with_name(f".{path.name}.stage")
        stage.write_bytes(data)
        stage.chmod(mode)
        os.replace(stage, path)
    elif how == "touch":
        os.utime(path)
    else:
        raise AssertionError(how)


def _same_size_poison(path: Path, monkeypatch) -> None:
    """Write other bytes Git and the stat record cannot tell apart."""

    before = path.stat()
    path.write_bytes(b"!" * before.st_size)
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    monkeypatch.setattr(journals, "_git_status_paths", lambda _cwd: set())


def _xattrs_supported(tmp_path: Path) -> bool:
    if not hasattr(os, "setxattr"):
        return False
    probe = tmp_path / "xattr-probe"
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


def _guard_message(journal) -> str:
    with pytest.raises(journals.MutationJournalError) as raised:
        journal.assert_repository_metadata_unchanged()
    return str(raised.value)


def _changed_fields(message: str, relative: str) -> list[str]:
    """Return the fields the guard message names for one path."""

    _head, _separator, tail = message.partition(f"{relative!r}: ")
    return tail.split(";", 1)[0].split(",")


@pytest.mark.parametrize("how", ["in_place", "recreate", "rename_over", "touch"])
def test_recorded_file_rewrites_pass_the_guard_and_scope_escapes(
    tmp_path: Path, caplog, how: str,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "rewrite", recorded=(FIXTURE,))
    baseline = (repo / FIXTURE).read_bytes()

    _rewrite(repo / FIXTURE, how)
    assert FIXTURE in journal._tracked_metadata_drift_paths(repo)
    caplog.set_level(logging.INFO, logger=journals.__name__)
    journal.assert_repository_metadata_unchanged()
    assert journal.detected_scope_escapes() == ()
    assert (
        "mutation journal rewrite: accepted 1 recorded same-content tracked "
        "rewrite(s)"
    ) in caplog.messages
    assert all(FIXTURE not in message for message in caplog.messages)
    assert journal.restore()
    assert (repo / FIXTURE).read_bytes() == baseline


@pytest.mark.parametrize("how", ["recreate", "rename_over", "touch"])
def test_recorded_symlink_recreated_with_the_same_target_passes(
    tmp_path: Path, how: str,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "symlink", recorded=(LINK,))

    _rewrite(repo / LINK, how)
    assert LINK in journal._tracked_metadata_drift_paths(repo)
    journal.assert_repository_metadata_unchanged()
    assert journal.detected_scope_escapes() == ()
    assert journal.restore()
    assert os.readlink(repo / LINK) == "fixture.txt"


def test_unrecorded_same_bytes_rewrite_still_raises_with_its_fields(
    tmp_path: Path,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "unrecorded", recorded=(FIXTURE,))

    _rewrite(repo / "b.py", "rename_over")
    assert _guard_message(journal) == (
        f"slice unrecorded {_PREFIX}['b.py']; changed fields: "
        "'b.py': ctime_ns,inode,mtime_ns"
    )
    assert journal.detected_scope_escapes() == ("b.py",)
    assert journal.restore()


def test_recorded_rewrite_with_other_bytes_is_refused_when_stat_and_git_agree(
    tmp_path: Path, monkeypatch,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "poison", recorded=(FIXTURE,))
    baseline = (repo / FIXTURE).read_bytes()

    _same_size_poison(repo / FIXTURE, monkeypatch)
    message = _guard_message(journal)
    assert message.startswith(f"slice poison {_PREFIX}['{FIXTURE}']")
    assert message.endswith(f"'{FIXTURE}': ctime_ns,content")
    assert journal.detected_scope_escapes() == (FIXTURE,)
    monkeypatch.undo()
    assert journal.restore()
    assert (repo / FIXTURE).read_bytes() == baseline


def test_recorded_rewrite_content_check_ignores_the_git_stat_cache(
    tmp_path: Path, monkeypatch,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    fixture = repo / FIXTURE
    baseline = fixture.read_bytes()
    journal = _begin(repo, corpus, "stat_cache", recorded=(FIXTURE,))

    # Other bytes of the same size on a new inode with the old mtime, while
    # Git answers as an index whose stat data matched them would.  The
    # journal refuses every configuration that lets real Git answer so, so
    # the answer is supplied here.
    before = fixture.stat()
    _rewrite(fixture, "rename_over", b"!" * len(baseline))
    os.utime(fixture, ns=(before.st_atime_ns, before.st_mtime_ns))
    monkeypatch.setattr(journals, "_git_status_paths", lambda _cwd: set())
    message = _guard_message(journal)
    assert message.endswith(f"'{FIXTURE}': ctime_ns,inode,content")
    assert journal.detected_scope_escapes() == (FIXTURE,)
    monkeypatch.undo()
    assert journal.restore()
    assert fixture.read_bytes() == baseline

    # A stale index entry over identical bytes is no reason to refuse.
    _rewrite(fixture, "rename_over")
    assert FIXTURE not in journals._git_status_paths(repo)
    stale = _begin(repo, corpus, "stale_index", recorded=(FIXTURE,), sequence=2)
    _rewrite(fixture, "rename_over")
    stale.assert_repository_metadata_unchanged()
    assert stale.detected_scope_escapes() == ()
    assert stale.restore()


def test_recorded_rewrite_with_a_mode_change_is_refused(tmp_path: Path) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "mode", recorded=(FIXTURE,))
    fixture = repo / FIXTURE
    baseline_mode = stat.S_IMODE(fixture.stat().st_mode)

    _rewrite(fixture, "rename_over")
    fixture.chmod(baseline_mode & ~0o040 & ~0o004)
    with pytest.raises(journals.MutationJournalError, match="Git-invisible mode"):
        journal.assert_repository_metadata_unchanged()
    assert "mode" in _changed_fields(_guard_message(journal), FIXTURE)
    assert journal.restore()
    assert stat.S_IMODE(fixture.stat().st_mode) == baseline_mode


def test_recorded_rewrite_with_an_xattr_is_refused(tmp_path: Path) -> None:
    if not _xattrs_supported(tmp_path):
        pytest.skip("filesystem has no user xattrs")
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "xattr", recorded=(FIXTURE,))
    fixture = repo / FIXTURE

    _rewrite(fixture, "rename_over")
    os.setxattr(fixture, "user.crucible_test", b"rogue")
    message = _guard_message(journal)
    assert f"'{FIXTURE}': " in message and "xattrs" in message
    assert journal.restore()
    assert "user.crucible_test" not in os.listxattr(fixture)


def test_recorded_hard_link_is_refused(tmp_path: Path) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "hardlink", recorded=(FIXTURE,))
    fixture = repo / FIXTURE
    alias = tmp_path / "fixture-alias"

    _rewrite(fixture, "rename_over")
    os.link(fixture, alias)
    with pytest.raises(journals.MutationJournalError, match="link count"):
        journal.assert_repository_metadata_unchanged()
    assert "nlink" in _changed_fields(_guard_message(journal), FIXTURE)
    alias.unlink()
    assert journal.restore()


@pytest.mark.parametrize("change", ["symlink", "deleted"])
def test_recorded_file_replaced_by_a_symlink_or_deleted_is_charged_as_today(
    tmp_path: Path, change: str,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "kind", recorded=(FIXTURE,))
    fixture = repo / FIXTURE
    baseline = fixture.read_bytes()

    if change == "symlink":
        (repo / "data" / "copy.txt").write_bytes(baseline)
        fixture.unlink()
        os.symlink("copy.txt", fixture)
    else:
        fixture.unlink()
    cwd = journal._bound_workspace_cwd()
    current = journals._tracked_path_metadata_for_path(cwd, FIXTURE)
    assert journal._recorded_rewrite_verdict(
        cwd,
        FIXTURE,
        journal._manifest["tracked_path_metadata"][FIXTURE],
        current,
        [journals.MAX_RECORDED_TRACKED_REWRITE_BYTES],
    ) == "refused"
    assert FIXTURE in journal.detected_scope_escapes()
    assert journal.restore()
    assert not fixture.is_symlink() and fixture.read_bytes() == baseline


def test_recorded_symlink_with_another_target_is_refused(tmp_path: Path) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "target", recorded=(LINK,))

    _rewrite(repo / LINK, "rename_over", b"other.txt")
    assert journal.detected_scope_escapes() == (LINK,)
    assert journal.restore()
    assert os.readlink(repo / LINK) == "fixture.txt"


def test_recorded_rewrites_beyond_the_per_look_budget_are_refused(
    tmp_path: Path, monkeypatch,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "budget", recorded=(FIXTURE, OTHER))
    fixture_size = (repo / FIXTURE).stat().st_size
    other_size = (repo / OTHER).stat().st_size
    monkeypatch.setattr(
        journals,
        "MAX_RECORDED_TRACKED_REWRITE_BYTES",
        fixture_size + other_size - 1,
    )

    _rewrite(repo / FIXTURE, "rename_over")
    _rewrite(repo / OTHER, "rename_over")
    message = _guard_message(journal)
    assert f"['{OTHER}']; changed fields: '{OTHER}': ctime_ns,inode,mtime_ns" in (
        message
    )
    assert journal.detected_scope_escapes() == (OTHER,)
    # Each look starts with a fresh budget: within it both are accepted.
    monkeypatch.setattr(
        journals,
        "MAX_RECORDED_TRACKED_REWRITE_BYTES",
        fixture_size + other_size,
    )
    journal.assert_repository_metadata_unchanged()
    journal.assert_repository_metadata_unchanged()
    assert journal.detected_scope_escapes() == ()
    assert journal.restore()


def test_filtered_and_attribute_policy_paths_are_never_accepted(
    tmp_path: Path,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    (repo / ".gitattributes").write_text("*.md linguist-documentation\n")
    _git(repo, "add", ".gitattributes")
    _git(repo, "commit", "-qm", "attributes")
    (repo / "data" / ".gitattributes").write_text(
        "fixture.txt filter=untrusted-smudge\n"
    )
    journal = _begin(
        repo, corpus, "filtered", recorded=(".gitattributes", FIXTURE),
    )
    assert journal._manifest["external_filter_paths"] == [FIXTURE]
    assert any(
        record.get("path") == ".gitattributes"
        for record in journal._manifest["attribute_policy"]
    )

    for relative in (".gitattributes", FIXTURE):
        _rewrite(repo / relative, "rename_over")
    cwd = journal._bound_workspace_cwd()
    for relative in (".gitattributes", FIXTURE):
        assert journal._recorded_rewrite_verdict(
            cwd,
            relative,
            journal._manifest["tracked_path_metadata"][relative],
            journals._tracked_path_metadata_for_path(cwd, relative),
            [journals.MAX_RECORDED_TRACKED_REWRITE_BYTES],
        ) == "refused"
    with pytest.raises(journals.MutationJournalError) as raised:
        journal._assert_tracked_path_metadata_unchanged()
    assert f"['.gitattributes', '{FIXTURE}']" in str(raised.value)
    assert journal.restore()


def test_recorded_text_auto_file_is_judged_by_content(
    tmp_path: Path, monkeypatch,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    (repo / ".gitattributes").write_text("* text=auto\n")
    (repo / "data" / "crlf.txt").write_bytes(b"one\ntwo\n")
    _git(repo, "add", ".gitattributes", "data/crlf.txt")
    _git(repo, "commit", "-qm", "text attributes")
    crlf = repo / "data" / "crlf.txt"
    crlf.write_bytes(b"one\r\ntwo\r\n")
    journal = _begin(
        repo, corpus, "text_auto", recorded=("data/crlf.txt", FIXTURE),
    )
    assert FIXTURE in journal._manifest["transforming_paths"]

    _rewrite(repo / FIXTURE, "rename_over")
    _rewrite(crlf, "rename_over")
    journal.assert_repository_metadata_unchanged()
    assert journal.detected_scope_escapes() == ()

    _same_size_poison(repo / FIXTURE, monkeypatch)
    with pytest.raises(journals.MutationJournalError) as raised:
        journal._assert_tracked_path_metadata_unchanged()
    assert str(raised.value).endswith(
        f"'{FIXTURE}': ctime_ns,inode,mtime_ns,content"
    )
    # Restore compares the live status with the baseline's, which lists the
    # CRLF file; Git must answer for real again.
    monkeypatch.undo()
    assert journal.restore()
    assert crlf.read_bytes() == b"one\r\ntwo\r\n"


def test_recorded_path_changed_after_an_accepted_look_is_refused_at_the_next_look(
    tmp_path: Path, monkeypatch,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "again", recorded=(FIXTURE,))

    _rewrite(repo / FIXTURE, "rename_over")
    journal.assert_repository_metadata_unchanged()
    assert journal.detected_scope_escapes() == ()
    _same_size_poison(repo / FIXTURE, monkeypatch)
    message = _guard_message(journal)
    assert message.endswith(f"'{FIXTURE}': ctime_ns,inode,mtime_ns,content")
    assert journal.detected_scope_escapes() == (FIXTURE,)
    monkeypatch.undo()
    assert journal.restore()


def test_live_bytes_are_rehashed_at_every_look_and_only_the_baseline_digest_is_cached(
    tmp_path: Path, monkeypatch,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    reads: list[int | None] = []
    baselines: list[str] = []
    real_state = journals._current_postimage_state
    real_baseline = journals.WorkspaceMutationJournal._tracked_regular_baseline_sha256

    def spy_state(root_fd, relative, budget, **kwargs):
        if relative == FIXTURE:
            reads.append(kwargs.get("max_file_bytes"))
        return real_state(root_fd, relative, budget, **kwargs)

    def spy_baseline(self, cwd, relative):
        baselines.append(relative)
        return real_baseline(self, cwd, relative)

    monkeypatch.setattr(
        journals.WorkspaceMutationJournal,
        "_tracked_regular_baseline_sha256",
        spy_baseline,
    )
    journal = _begin(repo, corpus, "rehash", recorded=(FIXTURE,))
    # The baseline digest is taken once, when the journal begins.
    assert baselines == [FIXTURE]
    monkeypatch.setattr(journals, "_current_postimage_state", spy_state)
    _rewrite(repo / FIXTURE, "rename_over")
    for _look in range(3):
        journal._assert_tracked_path_metadata_unchanged()
    size = (repo / FIXTURE).stat().st_size
    assert reads == [size, size, size]
    assert baselines == [FIXTURE]
    assert journal.restore()


def test_journal_whose_baseline_holds_other_bytes_refuses_the_clean_bytes(
    tmp_path: Path,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    fixture = repo / FIXTURE
    clean = fixture.read_bytes()
    fixture.write_bytes(b"#" * len(clean))
    journal = _begin(repo, corpus, "dirty_baseline", recorded=(FIXTURE,))

    _rewrite(fixture, "rename_over", clean)
    message = _guard_message(journal)
    assert message.endswith(f"'{FIXTURE}': ctime_ns,inode,mtime_ns,content")
    assert journal.restore()
    assert fixture.read_bytes() == b"#" * len(clean)


def test_child_takes_the_parent_record_and_ignores_an_explicit_one(
    tmp_path: Path,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    parent = _begin(repo, corpus, "parent", recorded=(FIXTURE,))
    child = _begin(
        repo, corpus, "child", recorded=("b.py", FIXTURE), sequence=2,
        parent=parent,
    )
    plain = _begin(repo, corpus, "plain", sequence=3, parent=child)
    for journal in (child, plain):
        assert journal._recorded_tracked_rewrite_set() == frozenset({FIXTURE})
        assert journal._manifest["recorded_tracked_rewrites"] == [FIXTURE]

    _rewrite(repo / FIXTURE, "rename_over")
    _rewrite(repo / "b.py", "rename_over")
    for journal in (parent, child, plain):
        message = _guard_message(journal)
        assert "['b.py']; changed fields: 'b.py': ctime_ns,inode,mtime_ns" in (
            message
        )
    assert plain.restore()
    assert child.restore()
    assert parent.restore()

    # A parent without a record gives its child none, whatever it asks for.
    bare = _begin(repo, corpus, "bare", sequence=4)
    widening = _begin(
        repo, corpus, "widening", recorded=(FIXTURE,), sequence=5, parent=bare,
    )
    assert widening._recorded_tracked_rewrite_set() == frozenset()
    assert "recorded_tracked_rewrites" not in widening._manifest
    _rewrite(repo / FIXTURE, "rename_over")
    with pytest.raises(journals.MutationJournalError, match="Git-invisible mode"):
        widening.assert_repository_metadata_unchanged()
    assert widening.restore()
    assert bare.restore()


def test_journal_on_another_checkout_does_not_inherit_the_record(
    tmp_path: Path,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    _add_clean_submodule(repo, tmp_path)
    journal = _begin(repo, corpus, "nested_guard", recorded=(FIXTURE,))
    nested = journal._nested_journals()
    assert nested
    for guard in nested:
        assert "recorded_tracked_rewrites" not in guard._manifest
        assert guard._recorded_tracked_rewrite_set() == frozenset()
    assert journal.restore()

    for below_gitlink in (("vendor/nested",), ("vendor/nested/nested.txt",)):
        with pytest.raises(
            journals.MutationJournalError,
            match="recorded tracked rewrites are malformed",
        ):
            _begin(repo, corpus, "below_gitlink", recorded=below_gitlink)


def test_record_is_validated_at_begin(tmp_path: Path) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    malformed = (
        ("./a.py",),
        ("data//fixture.txt",),
        ("../a.py",),
        ("/a.py",),
        (".git/config",),
        ("data/.GIT/x",),
        ("a\x01.py",),
        ("b.py", "a.py"),
        ("a.py", "a.py"),
        ("",),
        "a.py",
        tuple(f"p{index:03d}" for index in range(257)),
        ("a" * 8193, "b" * 8193),
    )
    for sequence, record in enumerate(malformed, start=1):
        with pytest.raises(
            journals.MutationJournalError,
            match="recorded tracked rewrites are malformed",
        ):
            _begin(repo, corpus, "malformed", recorded=record, sequence=sequence)
    # The limits themselves are accepted, as is a path that is not tracked.
    at_limit = tuple(f"p{index:03d}" for index in range(256))
    journal = _begin(repo, corpus, "limit", recorded=at_limit, sequence=99)
    assert len(journal._recorded_tracked_rewrite_set()) == 256
    assert journal.restore()


def test_empty_record_writes_no_manifest_key_and_reads_no_file(
    tmp_path: Path, monkeypatch,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "empty")
    manifest = json.loads((journal.journal_dir / "manifest.json").read_text())
    assert "recorded_tracked_rewrites" not in manifest
    assert "recorded_tracked_rewrites" not in journal._manifest

    def never(*_args, **_kwargs):
        raise AssertionError("an empty record must not judge any path")

    bounded: list[object] = []
    real_state = journals._current_postimage_state

    def spy_state(root_fd, relative, budget, **kwargs):
        bounded.append(kwargs.get("max_file_bytes"))
        return real_state(root_fd, relative, budget, **kwargs)

    monkeypatch.setattr(
        journals.WorkspaceMutationJournal, "_recorded_rewrite_verdict", never,
    )
    monkeypatch.setattr(journals, "_current_postimage_state", spy_state)
    _rewrite(repo / FIXTURE, "rename_over")
    message = _guard_message(journal)
    assert message.endswith(f"'{FIXTURE}': ctime_ns,inode,mtime_ns")
    assert journal.detected_scope_escapes() == (FIXTURE,)
    assert journal._accepted_recorded_tracked_rewrites(repo, {FIXTURE}) == (
        frozenset()
    )
    assert all(limit is None for limit in bounded)
    assert journal.restore()


def test_reloaded_journal_applies_the_manifest_record(tmp_path: Path) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "reload", recorded=(FIXTURE,))
    copy = tmp_path / "reloaded"
    shutil.copytree(journal.journal_dir, copy)
    loaded = journals.WorkspaceMutationJournal.load(copy)
    assert loaded._recorded_tracked_rewrite_set() == frozenset({FIXTURE})

    _rewrite(repo / FIXTURE, "rename_over")
    loaded._assert_tracked_path_metadata_unchanged()
    _rewrite(repo / "b.py", "rename_over")
    with pytest.raises(journals.MutationJournalError, match="'b.py'"):
        loaded._assert_tracked_path_metadata_unchanged()
    assert journal.restore()


def test_record_is_fixed_at_construction_and_ignores_manifest_reloads(
    tmp_path: Path,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "fixed", recorded=(FIXTURE,))
    # As a writer-epoch reload would, replace the manifest with a copy whose
    # record names one more path.
    original = journal._manifest
    reloaded = json.loads(json.dumps(original))
    reloaded["recorded_tracked_rewrites"] = [FIXTURE, OTHER]
    journal._manifest = reloaded

    _rewrite(repo / FIXTURE, "rename_over")
    _rewrite(repo / OTHER, "rename_over")
    with pytest.raises(journals.MutationJournalError) as raised:
        journal._assert_tracked_path_metadata_unchanged()
    assert f"['{OTHER}']; changed fields:" in str(raised.value)
    assert journal._recorded_tracked_rewrite_set() == frozenset({FIXTURE})
    journal._manifest = original

    copy = tmp_path / "malformed"
    shutil.copytree(journal.journal_dir, copy)
    manifest = json.loads((copy / "manifest.json").read_text())
    manifest["recorded_tracked_rewrites"] = ["../outside"]
    (copy / "manifest.json").write_text(json.dumps(manifest))
    loaded = journals.WorkspaceMutationJournal.load(copy)
    for look in (
        loaded._assert_tracked_path_metadata_unchanged,
        loaded._recorded_tracked_rewrite_set,
    ):
        with pytest.raises(
            journals.MutationJournalError,
            match="recorded tracked rewrites are malformed",
        ):
            look()
    assert journal.restore()


@pytest.mark.parametrize("relative", [FIXTURE, LINK])
def test_non_full_restore_rebinds_a_recorded_rewrite_by_content_and_verifies(
    tmp_path: Path, relative: str,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "non_full", recorded=(relative,))
    path = repo / relative
    _rewrite(path, "rename_over")
    rewritten = path.lstat()

    assert journal.restore(full=False)
    after = path.lstat()
    # Rebound by content, not re-materialized.
    assert (after.st_dev, after.st_ino) == (rewritten.st_dev, rewritten.st_ino)
    if relative == LINK:
        assert os.readlink(path) == "fixture.txt"
    else:
        assert path.read_bytes() == b"fixture baseline\n"


def test_full_restore_rematerializes_a_recorded_path_with_other_bytes(
    tmp_path: Path,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "full", recorded=(FIXTURE,))
    _rewrite(repo / FIXTURE, "rename_over", b"other bytes entirely\n")

    assert journal.restore()
    assert (repo / FIXTURE).read_bytes() == b"fixture baseline\n"


@pytest.mark.parametrize("relative", [FIXTURE, LINK])
def test_selective_restore_after_an_accepted_rewrite_rebinds_it(
    tmp_path: Path, relative: str,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "selective", recorded=(relative,))
    path = repo / relative
    _rewrite(path, "rename_over")
    rewritten = path.lstat()
    (repo / "b.py").write_text("# role escape\n")
    assert journal.detected_scope_escapes() == ("b.py",)

    journal.restore_paths_from_snapshot(("b.py",))
    after = path.lstat()
    assert (after.st_dev, after.st_ino) == (rewritten.st_dev, rewritten.st_ino)
    assert relative in journal._recorded_baseline_observations
    assert (repo / "b.py").read_text() == "# baseline b.py\n"
    journal.assert_repository_metadata_unchanged()
    assert journal.detected_scope_escapes() == ()
    assert journal.restore()


def test_selective_restore_keeps_an_in_scope_edit_of_a_recorded_path(
    tmp_path: Path,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(
        repo, corpus, "in_scope", scope=("a.py", FIXTURE), recorded=(FIXTURE,),
    )
    fixture = repo / FIXTURE
    fixture.write_bytes(b"authorized slice edit\n")
    (repo / "b.py").write_text("# role escape\n")

    journal.restore_paths_from_snapshot(("b.py",))
    assert fixture.read_bytes() == b"authorized slice edit\n"
    assert FIXTURE not in journal._recorded_baseline_observations
    journal.assert_repository_metadata_unchanged()

    # A replacement inode with other bytes of the same size is never rebound.
    _rewrite(fixture, "rename_over", b"another edit 17b\n")
    (repo / "b.py").write_text("# second role escape\n")
    with pytest.raises(
        journals.MutationJournalError,
        match="rebound tracked path differs from its exact baseline",
    ):
        journal.restore_paths_from_snapshot(("b.py",))
    assert journal.restore()
    assert fixture.read_bytes() == b"fixture baseline\n"


def test_selective_restore_refuses_an_in_scope_recorded_symlink_retargeted(
    tmp_path: Path,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(
        repo, corpus, "in_scope_link", scope=("a.py", LINK), recorded=(LINK,),
    )

    # A retarget always makes a new inode, so it is never rebound.
    _rewrite(repo / LINK, "rename_over", b"other.txt")
    (repo / "b.py").write_text("# role escape\n")
    with pytest.raises(
        journals.MutationJournalError,
        match="tracked symlink metadata is unsupported or changed",
    ):
        journal.restore_paths_from_snapshot(("b.py",))
    assert LINK not in journal._recorded_baseline_observations
    assert journal.restore()
    assert os.readlink(repo / LINK) == "fixture.txt"


def test_selective_restore_never_rebinds_a_recorded_file_with_other_bytes(
    tmp_path: Path,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "other_bytes", recorded=(FIXTURE,))
    fixture = repo / FIXTURE
    baseline = fixture.read_bytes()

    _rewrite(fixture, "rename_over", b"!" * len(baseline))
    (repo / "b.py").write_text("# role escape\n")
    with pytest.raises(
        journals.MutationJournalError,
        match="rebound tracked path differs from its exact baseline",
    ):
        journal.restore_paths_from_snapshot(("b.py",))
    assert FIXTURE not in journal._recorded_baseline_observations
    assert journal.restore()
    assert fixture.read_bytes() == baseline


def test_hashed_node_must_be_the_judged_lstat_record(
    tmp_path: Path, monkeypatch,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "bound_node", recorded=(FIXTURE,))
    _rewrite(repo / FIXTURE, "rename_over")
    cwd = journal._bound_workspace_cwd()
    reference = journal._manifest["tracked_path_metadata"][FIXTURE]
    current = journals._tracked_path_metadata_for_path(cwd, FIXTURE)

    def verdict(record) -> str:
        return journal._recorded_rewrite_verdict(
            cwd,
            FIXTURE,
            reference,
            record,
            [journals.MAX_RECORDED_TRACKED_REWRITE_BYTES],
        )

    assert verdict(current) == "accepted"
    # The stat filter ignores inode and times; the live node read with the
    # bytes must still be the one that record describes.
    for key in ("inode", "mtime_ns", "ctime_ns"):
        assert verdict({**current, key: current[key] + 1}) == "content"

    real_state = journals._current_postimage_state

    def state_with_xattr(root_fd, relative, budget, **kwargs):
        state = real_state(root_fd, relative, budget, **kwargs)
        return {**state, "xattrs": {"user.late": "00"}}

    monkeypatch.setattr(journals, "_current_postimage_state", state_with_xattr)
    assert verdict(current) == "content"
    monkeypatch.undo()
    assert journal.restore()


def test_baseline_digest_is_taken_at_begin_and_never_from_a_later_object_store(
    tmp_path: Path, monkeypatch,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    fixture = repo / FIXTURE
    baseline = fixture.read_bytes()
    journal = _begin(repo, corpus, "primed", recorded=(FIXTURE,))
    assert journal._recorded_rewrite_baseline_digests == {
        FIXTURE: hashlib.sha256(baseline).hexdigest(),
    }
    copy = tmp_path / "loaded"
    shutil.copytree(journal.journal_dir, copy)
    loaded = journals.WorkspaceMutationJournal.load(copy)
    assert loaded._recorded_rewrite_baseline_digests == {}

    # What a rewritten Git object store would answer for the fixture: a
    # tree naming a blob of other bytes of the same size.
    poison = b"!" * len(baseline)
    answers: list[str] = []

    def tampered_baseline(self, _cwd, relative):
        answers.append(relative)
        return hashlib.sha256(poison).hexdigest()

    monkeypatch.setattr(
        journals.WorkspaceMutationJournal,
        "_tracked_regular_baseline_sha256",
        tampered_baseline,
    )
    _rewrite(fixture, "rename_over", poison)
    cwd = journal._bound_workspace_cwd()
    reference = journal._manifest["tracked_path_metadata"][FIXTURE]
    current = journals._tracked_path_metadata_for_path(cwd, FIXTURE)
    assert journal._recorded_rewrite_verdict(
        cwd,
        FIXTURE,
        reference,
        current,
        [journals.MAX_RECORDED_TRACKED_REWRITE_BYTES],
    ) == "content"
    assert answers == []
    # A loaded journal took no digest at its begin: it reads afresh at every
    # look and keeps nothing, so no answer outlives the look that read it.
    for _look in range(2):
        loaded._recorded_rewrite_verdict(
            cwd,
            FIXTURE,
            reference,
            current,
            [journals.MAX_RECORDED_TRACKED_REWRITE_BYTES],
        )
    assert answers == [FIXTURE, FIXTURE]
    assert loaded._recorded_rewrite_baseline_digests == {}
    monkeypatch.undo()
    assert journal.restore()
    assert fixture.read_bytes() == baseline


class _PrimingInterrupted(BaseException):
    """Stands for a cancellation delivered while the baseline is hashed."""


@pytest.mark.parametrize("error_type", [_PrimingInterrupted, ValueError])
def test_failure_while_priming_leaves_no_live_journal_behind(
    tmp_path: Path, monkeypatch, error_type,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    fixture = repo / FIXTURE
    baseline = fixture.read_bytes()
    raised = error_type("interrupted while priming")
    with journals._LIVE_TRANSACTIONS_LOCK:
        live_before = set(journals._LIVE_TRANSACTIONS)
        objects_before = set(journals._LIVE_JOURNAL_OBJECTS)

    original = journals.WorkspaceMutationJournal._tracked_regular_baseline_sha256
    calls: list[str] = []

    def interrupted(self, cwd, relative):
        # Only the primer's read is interrupted; the cleanup's own restore
        # reads the baseline normally.
        calls.append(relative)
        if len(calls) == 1:
            raise raised
        return original(self, cwd, relative)

    monkeypatch.setattr(
        journals.WorkspaceMutationJournal,
        "_tracked_regular_baseline_sha256",
        interrupted,
    )
    with pytest.raises(error_type) as caught:
        _begin(repo, corpus, "interrupted", recorded=(FIXTURE,))
    assert caught.value is raised
    assert calls[:1] == [FIXTURE]
    monkeypatch.undo()

    with journals._LIVE_TRANSACTIONS_LOCK:
        assert set(journals._LIVE_TRANSACTIONS) == live_before
        assert set(journals._LIVE_JOURNAL_OBJECTS) == objects_before
    journal_root = corpus.spec_dir / "runs" / "interrupted" / "mutations"
    for manifest_path in journal_root.rglob("manifest.json"):
        manifest = json.loads(manifest_path.read_text())
        assert not Path(manifest["registry_marker"]).exists()
    assert fixture.read_bytes() == baseline
    # Nothing holds the checkout: the next journal begins and restores.
    journal = _begin(repo, corpus, "after", recorded=(FIXTURE,))
    assert journal.restore()


@pytest.mark.parametrize("relative", [FIXTURE, LINK])
def test_selective_restore_then_a_later_recorded_rewrite_is_accepted(
    tmp_path: Path, relative: str,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "marker", recorded=(relative,))
    (repo / "b.py").write_text("# role escape\n")
    journal.restore_paths_from_snapshot(("b.py",))
    assert relative in journal._restored_tracked_metadata_observations
    assert relative in journal._recorded_baseline_observations

    _rewrite(repo / relative, "rename_over")
    journal.assert_repository_metadata_unchanged()
    assert journal.detected_scope_escapes() == ()
    assert journal.restore()


def test_postimage_observation_is_never_used_for_acceptance(
    tmp_path: Path,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    parent = _begin(repo, corpus, "postimage_parent", recorded=("a.py",))
    child = _begin(
        repo, corpus, "postimage_child", scope=("b.py",), sequence=2,
        parent=parent,
    )
    assert child._recorded_tracked_rewrite_set() == frozenset({"a.py"})
    baseline = (repo / "a.py").read_bytes()
    # The parent's accepted postimage has the baseline's size, so only the
    # missing marker can refuse what follows.
    replacement = b"# parent edit a\n"
    assert len(replacement) == len(baseline)
    _rewrite(repo / "a.py", "rename_over", replacement)
    handoff = child.capture_active_parent_postimage_handoff(("a.py",))

    assert child.restore(full=False, active_parent_postimage_handoff=handoff)
    assert "a.py" in child._restored_tracked_metadata_observations
    assert "a.py" not in child._recorded_baseline_observations
    # The observation holds the parent's bytes, not this journal's baseline:
    # a gate that silently puts the child's baseline bytes back over it is
    # charged, although Git cannot see a change from HEAD.
    _rewrite(repo / "a.py", "rename_over", baseline)
    with pytest.raises(journals.MutationJournalError) as raised:
        child._assert_tracked_path_metadata_unchanged()
    assert "inode" in _changed_fields(str(raised.value), "a.py")
    cwd = child._bound_workspace_cwd()
    assert child._accepted_recorded_tracked_rewrites(cwd, {"a.py"}) == (
        frozenset()
    )
    assert parent.restore(full=True)
    assert (repo / "a.py").read_text() == "# baseline a.py\n"


def test_ancestor_accepts_a_recorded_rewrite_after_its_child_commits(
    tmp_path: Path,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    parent = _begin(repo, corpus, "ancestor", recorded=(FIXTURE,))
    child = _begin(repo, corpus, "gate", sequence=2, parent=parent)

    _rewrite(repo / FIXTURE, "rename_over")
    child.assert_repository_metadata_unchanged()
    child.commit()
    parent.assert_repository_metadata_unchanged()
    assert parent.detected_scope_escapes() == ()
    parent.commit()
    assert (repo / FIXTURE).read_bytes() == b"fixture baseline\n"


def test_guard_message_names_fields_but_never_values(tmp_path: Path) -> None:
    if not _xattrs_supported(tmp_path):
        pytest.skip("filesystem has no user xattrs")
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "fields", recorded=(FIXTURE,))
    secret = b"distinctive-xattr-value"

    os.setxattr(repo / "b.py", "user.crucible_test", secret)
    message = _guard_message(journal)
    assert message == (
        f"slice fields {_PREFIX}['b.py']; changed fields: 'b.py': "
        "ctime_ns,xattrs"
    )
    assert secret.hex() not in message and "crucible_test" not in message
    assert journal.restore()


def test_same_content_tracked_rewrites_lists_only_identical_rewrites(
    tmp_path: Path, monkeypatch,
) -> None:
    repo, corpus = _setup_fixtures(tmp_path)
    journal = _begin(repo, corpus, "listing")
    fixture_size = (repo / FIXTURE).stat().st_size
    other_size = (repo / OTHER).stat().st_size

    _rewrite(repo / FIXTURE, "rename_over")
    _rewrite(repo / LINK, "recreate")
    # Other bytes of the same size, and a mode change: never listed.
    (repo / OTHER).write_bytes(b"!" * other_size)
    (repo / "b.py").chmod(0o600)
    assert journal.same_content_tracked_rewrites() == (
        (FIXTURE, LINK),
        fixture_size,
        2,
    )

    # Over the byte limit every stat-eligible path comes back unhashed with
    # its total, so the binding refuses the record instead of hashing it.
    monkeypatch.setattr(journals, "MAX_RECORDED_TRACKED_REWRITE_BYTES", 1)
    assert journal.same_content_tracked_rewrites() == (
        (FIXTURE, LINK, OTHER),
        fixture_size + other_size,
        1,
    )
    monkeypatch.undo()
    assert journal.restore()
    assert (repo / OTHER).read_bytes() == b"other baseline\n"


def test_gate_rewritten_paths_evidence_and_metadata_parser_are_exact_and_bounded(
) -> None:
    evidence = journals.gate_rewritten_paths_evidence(
        [FIXTURE, "a.py", FIXTURE], file_bytes=10,
    )
    assert evidence == {
        "schema_version": journals.GATE_REWRITTEN_PATHS_SCHEMA,
        "paths": ["a.py", FIXTURE],
    }
    metadata = {journals.GATE_REWRITTEN_PATHS_KEY: evidence, "other": 1}
    assert journals.recorded_tracked_rewrites_from_metadata(metadata) == (
        "a.py",
        FIXTURE,
    )
    limit = journals.MAX_RECORDED_TRACKED_REWRITE_BYTES
    assert journals.gate_rewritten_paths_evidence(["a.py"], file_bytes=limit)
    for paths, file_bytes in (
        ([], 0),
        ("a.py", 0),
        (["a.py"], limit + 1),
        (["a.py"], -1),
        (["a.py"], True),
        (["a.py"], 1.0),
        ([f"p{index:03d}" for index in range(257)], 0),
        (["a" * 16_385], 0),
        (["\udcff"], 0),
        (["../a.py"], 0),
        ([".git/config"], 0),
        (["a\x7f.py"], 0),
        (["a.py", 1], 0),
    ):
        assert journals.gate_rewritten_paths_evidence(
            paths, file_bytes=file_bytes,
        ) is None

    for unbound in (None, [], {}, {"other": 1}):
        assert journals.recorded_tracked_rewrites_from_metadata(unbound) == ()
    schema = journals.GATE_REWRITTEN_PATHS_SCHEMA
    for raw in (
        None,
        [],
        {"paths": ["a.py"]},
        {"schema_version": schema, "paths": ["a.py"], "extra": 1},
        {"schema_version": "other", "paths": ["a.py"]},
        {"schema_version": schema, "paths": []},
        {"schema_version": schema, "paths": ["b.py", "a.py"]},
        {"schema_version": schema, "paths": "a.py"},
    ):
        with pytest.raises(ValueError):
            journals.recorded_tracked_rewrites_from_metadata(
                {journals.GATE_REWRITTEN_PATHS_KEY: raw},
            )
