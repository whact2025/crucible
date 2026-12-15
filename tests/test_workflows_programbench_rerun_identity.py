# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""A rerun's authoring checkout never takes a workspace identity that a
mutation record of the task Corpus names.

The mutation journal's pre-root admission matches a workspace by its root's
(device, inode) alone. A killed attempt's journal stays armed in the
per-task Corpus, and a memory-backed lease can hand the rerun's fresh
checkout the same pair, so the rerun would be refused. These tests bind the
track's reader to the journal's own admission inventory with real journals,
and pin the bounded create-and-check loop that avoids those identities.
"""

from __future__ import annotations

import os
import shutil
import stat
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from assay.corpus.store import Corpus

from crucible.workflows import _mutation_journal as journals
from crucible.workflows import _programbench_task as task_mod

from .test_mutation_journal_writer_epoch_integration import (
    _arm_family,
    _quiesce_family,
)
from .test_workflows_tier_mutation_transaction import (
    _init_repo,
    _simulate_process_death,
    _spec,
)

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not hasattr(os, "O_PATH"),
    reason="workspace root identities and the journal's admission need POSIX descriptors",
)


def _key(path: Path) -> tuple[int, int]:
    listed = os.lstat(path)
    return listed.st_dev, listed.st_ino


def _corpus(path: Path, base: str) -> Corpus:
    path.mkdir(parents=True)
    corpus = Corpus(path)
    corpus.put_spec(_spec(base))
    return corpus


def _begin(corpus: Corpus, repo: Path, run_id: str) -> Any:
    return journals.WorkspaceMutationJournal.begin(
        cwd=repo,
        journal_root=corpus.spec_dir / "runs" / run_id / "mutations",
        slice_id=run_id,
        scope=("a.py",),
        sequence=1,
        spec=corpus.latest_spec(),
    )


def _abandoned_armed_journal(corpus: Corpus, repo: Path, run_id: str) -> Any:
    """A journal armed by a writer that then died: its durable record stays
    armed and nothing in this process owns it any more."""

    journal = _begin(corpus, repo, run_id)
    _arm_family(journal, identifier=run_id)
    _simulate_process_death(journal)
    return journal


def _terminal_receipt_only(corpus: Corpus, repo: Path, run_id: str) -> Any:
    """A settled journal whose terminal clean-up got as far as its receipt
    and removed the journal directory: only the receipt names the root."""

    journal = _begin(corpus, repo, run_id)
    lease = _arm_family(journal, identifier=run_id)
    _quiesce_family(lease)
    journal._manifest["state"] = "rolled_back"
    journal._write()
    journal._persist_writer_epoch_terminal_proof()
    flags = (
        os.O_RDONLY
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    parent_fd = os.open(journal.journal_dir.parent, flags)
    journal_fd = os.open(journal.journal_dir, flags)
    try:
        receipt, _preexisting = journals._ensure_terminal_cleanup_receipt(
            journal,
            parent_fd,
            journal.journal_dir.parent,
            journal.journal_dir.name,
            journal_fd,
            os.fstat(journal_fd),
        )
    finally:
        os.close(journal_fd)
        os.close(parent_fd)
    tombstone = journal.journal_dir.parent / receipt.tombstone_name
    journal.journal_dir.rename(tombstone)
    shutil.rmtree(tombstone)
    journals._unregister_live(journal.transaction_id)
    return receipt


def _representative(corpus: Corpus, workspace: Path) -> object:
    return journals._recovery_admission_inventory(corpus, workspace)[4]


# ---------- the reader is bound to the admission's own inventory ----------


def test_the_reader_returns_exactly_the_root_keys_the_admission_matches(tmp_path: Path) -> None:
    killed = tmp_path / "killed"
    killed.mkdir()
    base = _init_repo(killed)
    settled = tmp_path / "settled"
    shutil.copytree(killed, settled, symlinks=True)
    corpus = _corpus(tmp_path / "corpus", base)
    _abandoned_armed_journal(corpus, killed, "killed-attempt")
    receipt = _terminal_receipt_only(corpus, settled, "settled-attempt")

    receipts: list[Any] = []
    discovered = journals.discover_mutation_journals(corpus, _terminal_receipts=receipts)
    # The fixture is what it claims: one journal and one receipt, of
    # different transactions.
    assert len(discovered) == 1 and len(receipts) == 1
    assert receipts[0].transaction_id == receipt.transaction_id

    keys = task_mod.recorded_workspace_root_keys(corpus.spec_dir)

    assert keys == frozenset({_key(killed), _key(settled)})
    # Every key the reader returns makes the admission pick a representative
    # (and so refuse while its epoch is armed), and a fresh directory whose
    # key is not among them picks none: a change of the journal's record
    # layout cannot silently empty the set.
    assert _representative(corpus, killed) is not None
    assert _representative(corpus, settled) is not None
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    assert _key(fresh) not in keys
    assert _representative(corpus, fresh) is None


def test_a_rerun_on_an_existing_workspace_named_by_an_armed_journal_is_still_refused(
    tmp_path: Path,
) -> None:
    leased = tmp_path / "leased"
    authoring = leased / "authoring"
    authoring.mkdir(parents=True)
    base = _init_repo(authoring)
    corpus = _corpus(tmp_path / "corpus", base)
    _abandoned_armed_journal(corpus, authoring, "interrupted")
    before = _key(authoring)
    keys = task_mod.recorded_workspace_root_keys(corpus.spec_dir)
    assert before in keys

    # The loop only ever makes new directories: it never sets aside, and so
    # never hides, a workspace that still exists.
    with pytest.raises(FileExistsError):
        task_mod._fresh_authoring_directory(leased, keys)
    assert _key(authoring) == before
    assert sorted(os.listdir(leased)) == ["authoring"]
    # The journal's own admission still refuses that workspace.
    with pytest.raises(journals.MutationJournalError, match="writer epoch"):
        with journals.recovery_workspace_mutation_lock(corpus, authoring):
            pass


class _FirstLookIsTheKilledCheckout:
    """``os`` for the loop, except that the first ``lstat`` of the authoring
    directory reports the killed checkout's identity: what a memory-backed
    lease does when it hands a rerun the identity of a checkout it freed."""

    def __init__(self, authoring: Path, killed: tuple[int, int]) -> None:
        self.authoring = authoring
        self.killed = killed
        self.looked = False

    def __getattr__(self, name: str) -> Any:
        return getattr(os, name)

    def lstat(self, path: Any) -> Any:
        listed = os.lstat(path)
        if self.looked or Path(path) != self.authoring:
            return listed
        self.looked = True
        from types import SimpleNamespace

        return SimpleNamespace(st_dev=self.killed[0], st_ino=self.killed[1], st_mode=listed.st_mode)


def test_a_reused_identity_of_a_killed_checkout_is_set_aside_and_the_admission_passes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The live resume case meets this collision only when the rerun's lease
    # gets the killed lease's device again; here it is made to happen, and
    # the real reader, the loop and the journal's own admission meet on it.
    killed = tmp_path / "killed"
    killed.mkdir()
    base = _init_repo(killed)
    corpus = _corpus(tmp_path / "corpus", base)
    _abandoned_armed_journal(corpus, killed, "killed-attempt")
    keys = task_mod.recorded_workspace_root_keys(corpus.spec_dir)
    assert keys == frozenset({_key(killed)})
    leased = tmp_path / "leased"
    leased.mkdir()
    authoring = leased / "authoring"
    monkeypatch.setattr(task_mod, "os", _FirstLookIsTheKilledCheckout(authoring, _key(killed)))

    listed, avoided = task_mod._fresh_authoring_directory(leased, keys)

    monkeypatch.undo()
    assert avoided == [_key(killed)]
    assert (listed.st_dev, listed.st_ino) == _key(authoring)
    assert _key(authoring) not in keys
    assert os.path.isdir(leased / (task_mod.AUTHORING_SET_ASIDE_PREFIX + "1"))
    # The rerun's checkout is admitted; the killed checkout's journal still
    # refuses its own workspace.
    assert _representative(corpus, authoring) is None
    assert _representative(corpus, killed) is not None


# ---------- the reader ----------


def test_no_task_corpus_gives_no_keys_and_creates_nothing(tmp_path: Path) -> None:
    missing = tmp_path / "instances" / "dryrun" / "key" / "corpus"

    assert task_mod.recorded_workspace_root_keys(missing) == frozenset()
    assert not os.path.lexists(tmp_path / "instances")


def test_an_existing_task_corpus_gains_no_entry_from_the_reader(tmp_path: Path) -> None:
    corpus = _corpus(tmp_path / "corpus", "a" * 40)
    before = sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*"))

    assert task_mod.recorded_workspace_root_keys(corpus.spec_dir) == frozenset()
    assert sorted(str(path.relative_to(tmp_path)) for path in tmp_path.rglob("*")) == before


def test_a_task_corpus_that_is_a_link_is_refused(tmp_path: Path) -> None:
    real = tmp_path / "real"
    real.mkdir()
    link = tmp_path / "corpus"
    link.symlink_to(real)

    with pytest.raises(task_mod.ProgramBenchTaskError):
        task_mod.recorded_workspace_root_keys(link)


@pytest.mark.parametrize("lock", [None, {"root_device": "1", "root_inode": 2}, {"root_device": 1}])
def test_a_record_without_a_readable_root_identity_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, lock: Any
) -> None:
    corpus = _corpus(tmp_path / "corpus", "a" * 40)

    class _Journal:
        _manifest = {"authority_lock": lock}

    monkeypatch.setattr(
        journals, "discover_mutation_journals", lambda *_args, **_kwargs: (_Journal(),)
    )
    with pytest.raises(task_mod.ProgramBenchTaskError):
        task_mod.recorded_workspace_root_keys(corpus.spec_dir)


# ---------- the create-and-check loop ----------


class _FirstKeyCollides:
    """A recorded-key set whose first lookup collides: the identity the
    first new directory gets is taken to be named by a dead journal."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.hit: list[tuple[int, int]] = []

    def __contains__(self, key: object) -> bool:
        if not self.hit:
            self.hit.append(cast(tuple[int, int], key))
            return True
        return key in self.hit

    def __len__(self) -> int:
        return self.size


class _AlwaysCollides:
    def __init__(self, size: int) -> None:
        self.size = size

    def __contains__(self, key: object) -> bool:
        return True

    def __len__(self) -> int:
        return self.size


def test_a_collision_sets_the_new_directory_aside_and_makes_another(tmp_path: Path) -> None:
    leased = tmp_path / "leased"
    leased.mkdir()
    stale = _FirstKeyCollides(size=3)

    listed, avoided = task_mod._fresh_authoring_directory(leased, cast(Any, stale))

    authoring = leased / "authoring"
    assert stat.S_ISDIR(os.lstat(authoring).st_mode)
    assert (listed.st_dev, listed.st_ino) == _key(authoring)
    assert _key(authoring) not in stale.hit
    assert avoided == stale.hit
    set_aside = leased / (task_mod.AUTHORING_SET_ASIDE_PREFIX + "1")
    assert _key(set_aside) == stale.hit[0]
    assert sorted(os.listdir(leased)) == sorted(["authoring", set_aside.name])
    assert os.listdir(authoring) == []


def test_no_recorded_key_makes_one_directory_and_sets_nothing_aside(tmp_path: Path) -> None:
    leased = tmp_path / "leased"
    leased.mkdir()

    listed, avoided = task_mod._fresh_authoring_directory(leased, frozenset())

    assert avoided == []
    assert os.listdir(leased) == ["authoring"]
    assert (listed.st_dev, listed.st_ino) == _key(leased / "authoring")


def test_a_loop_that_always_collides_stops_at_its_bound(tmp_path: Path) -> None:
    leased = tmp_path / "leased"
    leased.mkdir()

    with pytest.raises(task_mod.ProgramBenchTaskError):
        task_mod._fresh_authoring_directory(leased, cast(Any, _AlwaysCollides(size=3)))
    # The number of recorded keys plus two.
    assert len(os.listdir(leased)) == 5
    assert not os.path.lexists(leased / "authoring")


def test_the_loop_bound_has_a_hard_cap(tmp_path: Path) -> None:
    leased = tmp_path / "leased"
    leased.mkdir()

    with pytest.raises(task_mod.ProgramBenchTaskError):
        task_mod._fresh_authoring_directory(leased, cast(Any, _AlwaysCollides(size=10_000)))
    assert len(os.listdir(leased)) == 64


# ---------- population takes only the verified directory ----------


def _derived() -> Any:
    from types import SimpleNamespace

    return SimpleNamespace(image_id="sha256:" + "d" * 64, resolver=None)


def _no_population(*_args: Any, **_kwargs: Any) -> str:
    raise AssertionError("population must not start")


@pytest.mark.parametrize("shape", ["not_empty", "link", "other_key", "absent"])
def test_population_refuses_anything_but_the_verified_empty_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    monkeypatch.setattr(task_mod, "populate_workspace_from_image", _no_population)
    authoring = tmp_path / "authoring"
    other = tmp_path / "other"
    other.mkdir()
    if shape == "link":
        authoring.symlink_to(other)
        expected = _key(other)
    elif shape == "absent":
        expected = _key(other)
    else:
        authoring.mkdir()
        expected = _key(authoring)
        if shape == "not_empty":
            (authoring / "left").write_text("x")
        else:
            expected = _key(other)

    with pytest.raises(task_mod.ProgramBenchTaskError):
        task_mod._populate_authoring(_derived(), authoring, labels={"a": "b"}, expected_key=expected)


def test_population_fills_the_verified_empty_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[Path] = []

    def populate(image: str, workspace: Path, **_kwargs: Any) -> str:
        seen.append(workspace)
        (workspace / "README").write_text("docs\n")
        return "1" * 40

    monkeypatch.setattr(task_mod, "populate_workspace_from_image", populate)
    authoring = tmp_path / "authoring"
    authoring.mkdir()

    commit = task_mod._populate_authoring(
        _derived(), authoring, labels={"a": "b"}, expected_key=_key(authoring)
    )

    assert commit == "1" * 40 and seen == [authoring]
