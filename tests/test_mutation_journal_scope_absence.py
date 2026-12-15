# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A recorded absence beneath a recursive directory scope root.

A journal may be begun with a directory scope and, beside it, an explicit
path beneath that directory that does not exist yet (a file a phase may
create).  The directory is a recursive root; the explicit path is captured as
an entry of kind ``missing`` inside the directory's subtree.  Rollback
restores the directory as one root and rebuilds it from its captured entries
only, so the absent path is simply not reinstalled.

The absence is accepted only where no other captured listing says the path
existed: it is not a captured directory, it has no tracked record other than
an absence, and it has no raw Git-object binding.  Every other shape is still
refused before anything is removed.
"""

from __future__ import annotations

import hashlib
import logging
import os
import stat
from pathlib import Path

import pytest

from crucible.workflows import _mutation_journal as journals
from .test_workflows_tier_mutation_transaction import _git, _setup


ROOT = "specs"
BASE = "specs/base.txt"
PROBE = "specs/probe_case.txt"
BASE_BYTES = b"# baseline spec text\n"
_ABSENCE = "workspace snapshot absence is inconsistent"
_PARENT = "workspace snapshot parent is not a directory"


def _repo(tmp_path: Path):
    repo, corpus = _setup(tmp_path)
    (repo / ROOT).mkdir()
    (repo / BASE).write_bytes(BASE_BYTES)
    _git(repo, "add", ROOT)
    _git(repo, "commit", "-qm", "specs")
    return repo, corpus


def _begin(repo: Path, corpus, name: str, *, scope=(ROOT, PROBE),
           sequence: int = 1, parent=None):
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
    )


def _tree(repo: Path) -> dict[str, tuple[object, ...]]:
    image: dict[str, tuple[object, ...]] = {}
    for path in sorted(repo.rglob("*")):
        relative = path.relative_to(repo).as_posix()
        if relative == ".git" or relative.startswith(".git/"):
            continue
        metadata = path.lstat()
        mode = stat.S_IMODE(metadata.st_mode)
        if path.is_symlink():
            image[relative] = ("symlink", mode, os.readlink(path))
        elif path.is_dir():
            image[relative] = ("directory", mode)
        else:
            image[relative] = ("file", mode, path.read_bytes())
    return image


def _identity(path: Path) -> tuple[int, int]:
    metadata = path.lstat()
    return metadata.st_dev, metadata.st_ino


def _assert_stop_shape(journal) -> None:
    assert ROOT in journal._manifest["recursive_scope"]
    assert journal._manifest["entries"][ROOT]["kind"] == "directory"
    assert journal._manifest["entries"][PROBE] == {"kind": "missing"}


def _refused(journal, caplog, text: str) -> None:
    caplog.set_level(logging.INFO, logger=journals.__name__)
    caplog.clear()
    assert not journal.restore(full=True)
    assert journal.active
    assert any(
        text in record.getMessage() or text in str(record.exc_info)
        for record in caplog.records
    )


# -- accepted: the absence is the snapshot -----------------------------------


def test_absent_path_beneath_directory_scope_full_rollback_restores_snapshot(
    tmp_path: Path,
) -> None:
    repo, corpus = _repo(tmp_path)
    before = _tree(repo)
    journal = _begin(repo, corpus, "absent_full")
    _assert_stop_shape(journal)
    (repo / PROBE).write_bytes(b"# created after begin\n")
    (repo / BASE).write_bytes(b"# edited after begin\n")

    assert journal.restore(full=True)
    assert not journal.active
    assert not (repo / PROBE).exists()
    assert _tree(repo) == before


def test_absent_path_beneath_directory_scope_never_written_rolls_back(
    tmp_path: Path,
) -> None:
    repo, corpus = _repo(tmp_path)
    before = _tree(repo)
    journal = _begin(repo, corpus, "absent_untouched")
    _assert_stop_shape(journal)

    assert journal.restore(full=True)
    assert not journal.active
    assert _tree(repo) == before


def test_absent_path_beneath_directory_scope_scoped_rollback_restores(
    tmp_path: Path,
) -> None:
    repo, corpus = _repo(tmp_path)
    before = _tree(repo)
    journal = _begin(repo, corpus, "absent_scoped")
    _assert_stop_shape(journal)
    (repo / PROBE).write_bytes(b"# created after begin\n")

    assert journal.restore(full=False)
    assert not journal.active
    assert _tree(repo) == before


def test_present_path_beneath_directory_scope_rollback_unchanged(
    tmp_path: Path,
) -> None:
    repo, corpus = _repo(tmp_path)
    (repo / PROBE).write_bytes(b"# present at begin\n")
    before = _tree(repo)
    journal = _begin(repo, corpus, "present")
    assert journal._manifest["entries"][PROBE]["kind"] == "file"
    (repo / PROBE).write_bytes(b"# edited after begin\n")

    assert journal.restore(full=True)
    assert _tree(repo) == before


def test_settle_keeps_file_created_at_absent_path(tmp_path: Path) -> None:
    repo, corpus = _repo(tmp_path)
    journal = _begin(repo, corpus, "settle")
    _assert_stop_shape(journal)
    (repo / PROBE).write_bytes(b"# kept by the settle\n")

    journal.commit()
    assert not journal.active
    assert (repo / PROBE).read_bytes() == b"# kept by the settle\n"
    assert (repo / BASE).read_bytes() == BASE_BYTES


def test_nested_child_with_absent_path_rolls_back_then_parent_rolls_back(
    tmp_path: Path,
) -> None:
    repo, corpus = _repo(tmp_path)
    before = _tree(repo)
    parent = _begin(repo, corpus, "outer")
    child = _begin(repo, corpus, "inner", sequence=2, parent=parent)
    _assert_stop_shape(child)
    (repo / PROBE).write_bytes(b"# written by the child phase\n")

    assert child.restore(full=True)
    assert not child.active
    assert not (repo / PROBE).exists()
    assert parent.restore(full=True)
    assert not parent.active
    assert _tree(repo) == before


def test_nested_child_with_absent_path_rolls_back_then_parent_commits(
    tmp_path: Path,
) -> None:
    repo, corpus = _repo(tmp_path)
    parent = _begin(repo, corpus, "outer")
    (repo / BASE).write_bytes(b"# parent edit before the child\n")
    child = _begin(repo, corpus, "inner", sequence=2, parent=parent)
    _assert_stop_shape(child)
    child_snapshot = _tree(repo)
    (repo / PROBE).write_bytes(b"# written by the child phase\n")

    assert child.restore(full=True)
    assert _tree(repo) == child_snapshot
    parent.commit()
    assert parent.state == "committed"
    assert _tree(repo) == child_snapshot


def test_selective_restore_of_directory_root_with_absent_path(
    tmp_path: Path,
) -> None:
    repo, corpus = _repo(tmp_path)
    journal = _begin(repo, corpus, "selective")
    _assert_stop_shape(journal)
    (repo / PROBE).write_bytes(b"# leftover beneath the root\n")
    (repo / BASE).write_bytes(b"# edited after begin\n")

    journal.restore_paths_from_snapshot((ROOT,))
    assert journal.active
    assert not (repo / PROBE).exists()
    assert (repo / BASE).read_bytes() == BASE_BYTES
    assert journal.restore(full=True)


def test_baseline_deleted_tracked_file_beneath_directory_scope_rolls_back(
    tmp_path: Path,
) -> None:
    repo, corpus = _repo(tmp_path)
    gone = repo / ROOT / "gone.txt"
    gone.write_bytes(b"# tracked, deleted before begin\n")
    _git(repo, "add", ROOT)
    _git(repo, "commit", "-qm", "tracked file")
    gone.unlink()
    status_before = _git(repo, "status", "--porcelain")
    before = _tree(repo)
    journal = _begin(repo, corpus, "deleted", scope=(ROOT,))
    assert journal._manifest["entries"]["specs/gone.txt"]["kind"] == "missing"
    (repo / BASE).write_bytes(b"# edited after begin\n")

    assert journal.restore(full=True)
    assert not journal.active
    assert not gone.exists()
    assert _tree(repo) == before
    assert _git(repo, "status", "--porcelain") == status_before


# -- unchanged shapes ---------------------------------------------------------


def test_absent_path_beside_non_recursive_root_unchanged(
    tmp_path: Path,
) -> None:
    repo, corpus = _repo(tmp_path)
    before = _tree(repo)
    journal = _begin(repo, corpus, "files_only", scope=(BASE, PROBE))
    assert not journal._manifest["recursive_scope"]
    assert journal._manifest["entries"][PROBE] == {"kind": "missing"}
    (repo / PROBE).write_bytes(b"# created after begin\n")

    assert journal.restore(full=True)
    assert _tree(repo) == before


def test_authority_unchanged_for_path_beneath_directory_scope(
    tmp_path: Path,
) -> None:
    repo, corpus = _repo(tmp_path)
    journal = _begin(repo, corpus, "authority")
    assert list(journal._manifest["scope"]) == [ROOT, PROBE]
    (repo / PROBE).write_bytes(b"# created after begin\n")
    (repo / "stray.txt").write_bytes(b"# outside every root\n")

    assert journal.locally_changed_paths((PROBE,)) == (PROBE,)
    assert journal.detected_scope_escapes() == ("stray.txt",)
    with pytest.raises(journals.MutationJournalError):
        journal.locally_changed_paths(("stray.txt",))
    assert journal.restore(full=True)
    assert not (repo / PROBE).exists()
    assert not (repo / "stray.txt").exists()


# -- refused: another captured record contradicts the absence ----------------


def test_absence_listed_as_captured_directory_is_refused(
    tmp_path: Path, caplog,
) -> None:
    repo, corpus = _repo(tmp_path)
    journal = _begin(repo, corpus, "forged_directory")
    _assert_stop_shape(journal)
    journal._manifest["directory_modes"][PROBE] = 0o755
    journal._manifest["directory_xattrs"][PROBE] = {}
    journal._manifest["directory_identities"][PROBE] = {
        "device": 0,
        "inode": 0,
    }
    journal._write()
    (repo / PROBE).write_bytes(b"# created after begin\n")
    base_identity = _identity(repo / BASE)

    _refused(journal, caplog, _ABSENCE)
    assert (repo / PROBE).exists()
    assert _identity(repo / BASE) == base_identity


def test_absence_with_tracked_present_record_is_refused(
    tmp_path: Path, caplog,
) -> None:
    repo, corpus = _repo(tmp_path)
    journal = _begin(repo, corpus, "forged_tracked")
    _assert_stop_shape(journal)
    tracked = journal._manifest["tracked_path_metadata"]
    tracked[PROBE] = dict(tracked[BASE])
    assert tracked[PROBE]["kind"] == "file"
    journal._write()
    base_identity = _identity(repo / BASE)

    _refused(journal, caplog, _ABSENCE)
    assert _identity(repo / BASE) == base_identity


def test_absence_beneath_file_entry_is_refused(tmp_path: Path, caplog) -> None:
    repo, corpus = _repo(tmp_path)
    journal = _begin(repo, corpus, "forged_parent", scope=(ROOT,))
    nested = f"{BASE}/inner.txt"
    journal._manifest["entries"][nested] = {"kind": "missing"}
    journal._write()
    base_identity = _identity(repo / BASE)

    _refused(journal, caplog, _PARENT)
    assert _identity(repo / BASE) == base_identity


def test_entry_beneath_absence_is_refused(tmp_path: Path, caplog) -> None:
    repo, corpus = _repo(tmp_path)
    journal = _begin(repo, corpus, "forged_beneath")
    _assert_stop_shape(journal)
    journal._manifest["entries"][f"{PROBE}/inner.txt"] = dict(
        journal._manifest["entries"][BASE]
    )
    journal._write()
    base_identity = _identity(repo / BASE)

    _refused(journal, caplog, _PARENT)
    assert _identity(repo / BASE) == base_identity


def test_absent_root_with_children_is_refused(tmp_path: Path, caplog) -> None:
    repo, corpus = _repo(tmp_path)
    journal = _begin(repo, corpus, "forged_root", scope=(ROOT,))
    journal._manifest["entries"][ROOT] = {"kind": "missing"}
    journal._write()
    base_identity = _identity(repo / BASE)

    _refused(journal, caplog, _ABSENCE)
    assert _identity(repo / BASE) == base_identity


def _forge_raw_binding(repo: Path, journal) -> None:
    data = (repo / BASE).read_bytes()
    oid = _git(repo, "hash-object", BASE).decode().strip()
    journal._manifest.setdefault("raw_object_restore", {})[PROBE] = {
        "oid": oid,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
        "mode": 0o644,
        "nlink": 1,
        "xattrs": {},
    }
    journal._write()


def test_absence_with_raw_object_binding_is_refused_by_full_rollback(
    tmp_path: Path, caplog,
) -> None:
    repo, corpus = _repo(tmp_path)
    journal = _begin(repo, corpus, "forged_raw_full")
    _assert_stop_shape(journal)
    _forge_raw_binding(repo, journal)
    (repo / PROBE).write_bytes(b"# created after begin\n")
    base_identity = _identity(repo / BASE)

    _refused(journal, caplog, _ABSENCE)
    assert (repo / PROBE).exists()
    assert _identity(repo / BASE) == base_identity


def test_absence_with_raw_object_binding_is_refused_by_selective_restore(
    tmp_path: Path,
) -> None:
    repo, corpus = _repo(tmp_path)
    journal = _begin(repo, corpus, "forged_raw_selective")
    _assert_stop_shape(journal)
    _forge_raw_binding(repo, journal)
    (repo / PROBE).write_bytes(b"# created after begin\n")
    base_identity = _identity(repo / BASE)

    with pytest.raises(journals.MutationJournalError, match=_ABSENCE):
        journal.restore_paths_from_snapshot((ROOT,))
    assert journal.active
    assert (repo / PROBE).exists()
    assert _identity(repo / BASE) == base_identity


def test_absent_path_with_absent_parent_still_refused(
    tmp_path: Path, caplog,
) -> None:
    repo, corpus = _repo(tmp_path)
    deeper = "specs/new/probe_case.txt"
    journal = _begin(repo, corpus, "absent_parent", scope=(ROOT, deeper))
    assert journal._manifest["entries"][deeper] == {"kind": "missing"}
    assert "specs/new" not in journal._manifest["entries"]
    base_identity = _identity(repo / BASE)

    _refused(journal, caplog, _PARENT)
    assert _identity(repo / BASE) == base_identity
