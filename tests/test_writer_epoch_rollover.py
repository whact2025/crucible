# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Strict writer-generation rollover and retired-member proof tests."""

from __future__ import annotations

import copy
from typing import cast

import pytest

from .test_writer_epoch import (
    _Storage,
    _arm,
    _owner_boundary,
    _scheduler_receipt,
)
from .test_mutation_journal_writer_epoch_integration import (
    _begin_family,
    _unregister,
)


class _ProofStorage(_Storage):
    def __init__(self, transaction_id: str, parent_transaction_id: str | None):
        super().__init__(transaction_id, parent_transaction_id)
        self.proofs: tuple[object, ...] = ()

    def read_writer_epoch_terminal_proofs(self) -> tuple[object, ...]:
        return copy.deepcopy(self.proofs)


def _quiesce(lease):
    from crucible.workflows._writer_epoch import quiesce_writer_epoch_family

    quiesce_writer_epoch_family(lease, _scheduler_receipt(lease))


def _terminal_proof(root, retired, lease):
    from crucible.workflows._writer_epoch import (
        build_writer_epoch_terminal_proof,
    )

    proof = build_writer_epoch_terminal_proof(
        transaction_id=retired.transaction_id,
        parent_transaction_id=retired.parent_transaction_id,
        terminal_state="committed",
        epoch_record=retired.record,
        family=tuple(
            (member.transaction_id, member.parent_transaction_id)
            for member in lease.members
        ),
        terminal_manifest={
            "transaction_id": retired.transaction_id,
            "state": "committed",
            "writer_epoch": retired.record,
        },
    )
    root.proofs = (*root.proofs, proof.to_record())
    return proof


def _prior_generation():
    root = _ProofStorage("root", None)
    retired = _ProofStorage("retired", "root")
    lease = _arm((root, retired))
    _quiesce(lease)
    _terminal_proof(root, retired, lease)
    retired.active = False
    return root, retired, lease


def _rollover(root, *members):
    from crucible.workflows._writer_epoch import arm_writer_epoch_family

    owner, boundary = _owner_boundary()
    return arm_writer_epoch_family(
        (root, *members),
        owner=owner,
        boundary=boundary,
    )


def test_strict_rollover_accepts_exact_retirement_and_pristine_child() -> None:
    root, _retired, prior = _prior_generation()
    added = _ProofStorage("added", "root")

    lease = _rollover(root, added)

    assert prior.generation == 1
    assert lease.generation == 2
    assert lease.member_ids == ("root", "added")
    assert root.record == added.record == lease.armed_record()


def test_rollover_added_member_must_be_pristine_generation_zero() -> None:
    from crucible.workflows._writer_epoch import WriterEpochBlockedError

    root, _retired, _prior = _prior_generation()
    foreign = _ProofStorage("foreign", None)
    foreign_lease = _arm((foreign,))
    _quiesce(foreign_lease)
    added = _ProofStorage("added", "root")
    added.record = copy.deepcopy(foreign.record)

    with pytest.raises(WriterEpochBlockedError, match="pristine generation zero"):
        _rollover(root, added)


@pytest.mark.parametrize("field", ("parent_transaction_id", "family_digest"))
def test_rollover_rejects_tampered_removed_member_proof(field: str) -> None:
    from crucible.workflows._writer_epoch import WriterEpochBlockedError

    root, _retired, _prior = _prior_generation()
    proof = copy.deepcopy(root.proofs[0])
    assert isinstance(proof, dict)
    proof[field] = "wrong-parent" if field == "parent_transaction_id" else (
        "sha256:" + ("f" * 64)
    )
    root.proofs = (proof,)
    added = _ProofStorage("added", "root")

    with pytest.raises(WriterEpochBlockedError, match="proof"):
        _rollover(root, added)


def test_rollover_rejects_reparented_retained_member() -> None:
    from crucible.workflows._writer_epoch import WriterEpochBlockedError

    root = _ProofStorage("root", None)
    retained = _ProofStorage("retained", "root")
    retired = _ProofStorage("retired", "root")
    prior = _arm((root, retained, retired))
    _quiesce(prior)
    _terminal_proof(root, retired, prior)
    retired.active = False
    bridge = _ProofStorage("bridge", "root")
    retained.parent_transaction_id = "bridge"

    with pytest.raises(WriterEpochBlockedError, match="retained.*differs"):
        _rollover(root, bridge, retained)


def test_proof_for_retained_member_does_not_authorize_removed_member() -> None:
    from crucible.workflows._writer_epoch import (
        WriterEpochBlockedError,
        build_writer_epoch_terminal_proof,
    )

    root = _ProofStorage("root", None)
    retained = _ProofStorage("retained", "root")
    retired = _ProofStorage("retired", "root")
    prior = _arm((root, retained, retired))
    _quiesce(prior)
    wrong = build_writer_epoch_terminal_proof(
        transaction_id=retained.transaction_id,
        parent_transaction_id=retained.parent_transaction_id,
        terminal_state="committed",
        epoch_record=retained.record,
        family=tuple(
            (member.transaction_id, member.parent_transaction_id)
            for member in prior.members
        ),
        terminal_manifest={"state": "committed", "member": "retained"},
    )
    root.proofs = (wrong.to_record(),)
    retired.active = False

    with pytest.raises(WriterEpochBlockedError, match="lacks.*proof"):
        _rollover(root, retained)


def test_stale_prior_generation_proof_cannot_authorize_next_retirement() -> None:
    from crucible.workflows._writer_epoch import WriterEpochBlockedError

    root, _retired, _prior = _prior_generation()
    generation_two_child = _ProofStorage("generation-two-child", "root")
    generation_two = _rollover(root, generation_two_child)
    _quiesce(generation_two)
    generation_two_child.active = False
    generation_three_child = _ProofStorage("generation-three-child", "root")

    with pytest.raises(WriterEpochBlockedError, match="lacks.*proof"):
        _rollover(root, generation_three_child)


def test_root_first_rollover_interruption_remains_blocking_and_retryable() -> None:
    from crucible.workflows._writer_epoch import (
        WriterEpochArmError,
        WriterEpochBlockedError,
        require_writer_epoch_quiescence,
    )

    root, _retired, _prior = _prior_generation()
    added = _ProofStorage("added", "root")
    root.fail_after_state = "armed"

    with pytest.raises(WriterEpochArmError) as raised:
        _rollover(root, added)
    assert root.record["state"] == "armed"
    assert added.record["state"] == "never_armed"
    with pytest.raises(WriterEpochBlockedError):
        require_writer_epoch_quiescence((root, added))

    lease = raised.value.retry_arm()
    assert root.record == added.record == lease.armed_record()


def test_journal_cleanup_enforces_children_first_root_last(tmp_path) -> None:
    _repo, _corpus, root, child = _begin_family(
        tmp_path,
        run_id="root-last-cleanup",
    )
    root_dir = root.journal_dir
    child_dir = child.journal_dir
    try:
        for journal in (child, root):
            journal._manifest["state"] = "rolled_back"
            journal._write()

        assert root.retry_cleanup() is False
        assert root_dir.is_dir()
        assert child_dir.is_dir()

        assert child.retry_cleanup() is True
        assert not child_dir.exists()
        assert root_dir.is_dir()
        assert root._manifest["writer_epoch_terminal_proofs"].get(
            child.transaction_id
        )

        assert root.retry_cleanup() is True
        assert not root_dir.exists()
    finally:
        _unregister(root, child)


def test_journal_reuses_root_for_new_child_after_proved_retirement(
    tmp_path,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    _repo, corpus, root, retired = _begin_family(
        tmp_path,
        run_id="journal-rollover",
    )
    replacement = None
    try:
        first = _arm((root, retired))
        _quiesce(first)
        retired._manifest["state"] = "rolled_back"
        retired._write()
        assert retired.retry_cleanup() is True

        replacement = journals.WorkspaceMutationJournal.begin(
            cwd=root._manifest["cwd"],
            journal_root=root.journal_dir / "nested_mutations",
            slice_id="journal-rollover-replacement",
            scope=("a.py",),
            sequence=3,
            spec=corpus.latest_spec(),
            parent_transaction_id=root.transaction_id,
        )
        family = journals.live_writer_epoch_family(root)
        assert tuple(member.transaction_id for member in family) == (
            root.transaction_id,
            replacement.transaction_id,
        )

        second = _arm(family)
        assert second.generation == first.generation + 1
        assert root.read_writer_epoch_record() == (
            replacement.read_writer_epoch_record()
        )
        _quiesce(second)
    finally:
        _unregister(root, retired, *(() if replacement is None else (replacement,)))


def test_generation_zero_root_rejects_unproved_family_shrink(tmp_path) -> None:
    from crucible.workflows import _mutation_journal as journals
    from crucible.workflows._writer_epoch import WriterEpochBlockedError

    _repo, _corpus, root, child = _begin_family(
        tmp_path,
        run_id="generation-zero-unproved-shrink",
    )
    try:
        journals._unregister_live(child.transaction_id)

        with pytest.raises(
            WriterEpochBlockedError,
            match="generation-zero.*exact terminal proof",
        ):
            _arm((root,))
    finally:
        _unregister(root, child)


def test_generation_zero_root_accepts_exact_proved_family_shrink(
    tmp_path,
) -> None:
    _repo, _corpus, root, child = _begin_family(
        tmp_path,
        run_id="generation-zero-proved-shrink",
    )
    try:
        child._manifest["state"] = "rolled_back"
        child._write()
        assert child.retry_cleanup() is True

        lease = _arm((root,))

        assert lease.generation == 1
        assert lease.member_ids == (root.transaction_id,)
    finally:
        _unregister(root, child)


def test_generation_zero_projection_race_blocks_inside_root_cas(
    tmp_path,
    monkeypatch,
) -> None:
    from crucible.workflows._writer_epoch import WriterEpochArmError

    _repo, _corpus, root, _child = _begin_family(
        tmp_path,
        run_id="generation-zero-projection-race",
    )
    try:
        original = root.validate_writer_epoch_prearm_family

        def race_projection(expected_epoch, replacement_family):
            original(expected_epoch, replacement_family)
            root._manifest["writer_epoch_family"].append("racing-child")
            root._manifest["writer_epoch_family_parents"][
                "racing-child"
            ] = root.transaction_id
            root._write()

        monkeypatch.setattr(
            root,
            "validate_writer_epoch_prearm_family",
            race_projection,
        )

        with pytest.raises(
            WriterEpochArmError,
            match="generation-zero.*exact terminal proof",
        ):
            _arm((root, _child))
        assert root.read_writer_epoch_record()["state"] == "never_armed"
    finally:
        _unregister(root, _child)


# --- Generation-zero proofs that meet a later join -------------------------
#
# A never-armed family keeps a durable projection of every member it has seen.
# A member that ends with an exact children-first terminal proof stays named in
# that projection until the first arm.  These tests use real journals in a
# temporary repository: a member ends with a proof, a sibling joins later, and
# the family must still arm and clean up.


def _begin_member(corpus, root, parent, *, sequence: int, slice_id: str):
    from crucible.workflows import _mutation_journal as journals

    return journals.WorkspaceMutationJournal.begin(
        cwd=root._manifest["cwd"],
        journal_root=parent.journal_dir / "nested_mutations",
        slice_id=slice_id,
        scope=("a.py",),
        sequence=sequence,
        spec=corpus.latest_spec(),
        parent_transaction_id=parent.transaction_id,
    )


def _begin_generation_zero_chain(tmp_path, run_id: str):
    repo, corpus, root, mid = _begin_family(tmp_path, run_id=run_id)
    grandchild = _begin_member(
        corpus,
        root,
        mid,
        sequence=3,
        slice_id=f"{run_id}-grandchild",
    )
    return repo, corpus, root, mid, grandchild


def _begin_sibling(corpus, root, mid, run_id: str, *, sequence: int = 4):
    return _begin_member(
        corpus,
        root,
        mid,
        sequence=sequence,
        slice_id=f"{run_id}-sibling-{sequence}",
    )


def _projection(journal) -> list[str]:
    return list(journal._manifest["writer_epoch_family"])


def _disk_projection(journal) -> list[str]:
    import json

    manifest = json.loads(
        (journal.journal_dir / "manifest.json").read_text(encoding="utf-8")
    )
    return list(manifest["writer_epoch_family"])


def _end_with_proof(root, member) -> None:
    """End one member through a real full rollback and its terminal cleanup."""

    member_dir = member.journal_dir
    assert member.restore() is True
    assert not member_dir.exists()
    proofs = root._manifest["writer_epoch_terminal_proofs"]
    assert member.transaction_id in proofs


def _clean_children_first(*members) -> None:
    for journal in members:
        journal_dir = journal.journal_dir
        journal._manifest["state"] = "rolled_back"
        journal._write()
        assert journal.retry_cleanup() is True
        assert not journal_dir.exists()


def test_generation_zero_proof_stays_exact_when_a_sibling_joins_before_arm(
    tmp_path,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-join-after-proof"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    sibling = None
    try:
        _end_with_proof(root, grandchild)
        proof = root._manifest["writer_epoch_terminal_proofs"][
            grandchild.transaction_id
        ]
        assert len(proof["family"]) == 3
        for journal in (root, mid):
            assert journal.read_writer_epoch_record()["state"] == "never_armed"

        sibling = _begin_sibling(corpus, root, mid, run_id)
        lease = _arm(journals.live_writer_epoch_family(sibling))

        expected = sorted(
            (root.transaction_id, mid.transaction_id, sibling.transaction_id)
        )
        assert lease.generation == 1
        assert set(lease.member_ids) == set(expected)
        assert lease.member_ids[0] == root.transaction_id
        assert _projection(root) == expected
        assert _disk_projection(root) == expected
        assert grandchild.transaction_id in root._manifest[
            "writer_epoch_terminal_proofs"
        ]

        _quiesce(lease)
        _clean_children_first(sibling, mid, root)
        assert not any(
            journal.transaction_id in journals._LIVE_JOURNAL_OBJECTS
            for journal in (root, mid, grandchild, sibling)
        )
    finally:
        _unregister(
            root,
            mid,
            grandchild,
            *(() if sibling is None else (sibling,)),
        )


def test_generation_zero_joiner_cleans_up_after_an_earlier_proof(
    tmp_path,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-join-restore"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    sibling = None
    try:
        _end_with_proof(root, grandchild)
        sibling = _begin_sibling(corpus, root, mid, run_id)
        sibling_dir = sibling.journal_dir

        assert sibling.restore() is True
        assert not sibling_dir.exists()

        _clean_children_first(mid, root)
        assert not any(
            journal.transaction_id in journals._LIVE_JOURNAL_OBJECTS
            for journal in (root, mid, grandchild, sibling)
        )
    finally:
        _unregister(
            root,
            mid,
            grandchild,
            *(() if sibling is None else (sibling,)),
        )


def _assert_still_projected(root, member) -> None:
    assert member.transaction_id in _projection(root)
    assert member.transaction_id in _disk_projection(root)


def _assert_arm_refused_for(members, member) -> None:
    from crucible.workflows._writer_epoch import WriterEpochBlockedError

    with pytest.raises(
        WriterEpochBlockedError,
        match=(
            "generation-zero family rollover lacks an exact terminal proof "
            f"for '{member.transaction_id}'"
        ),
    ):
        _arm(members)


def _vanish_without_proof(journal) -> None:
    """Simulate a member lost by a crash: no live owner, marker, or proof."""

    from crucible.workflows import _mutation_journal as journals

    journals._unregister_live(journal.transaction_id)
    marker = journal._registry_marker()
    assert marker is not None
    marker.unlink()


def _store_made_up_proof(root, member, family) -> None:
    from crucible.workflows._writer_epoch import (
        build_writer_epoch_terminal_proof,
        initial_writer_epoch_record,
    )

    proof = build_writer_epoch_terminal_proof(
        transaction_id=member.transaction_id,
        parent_transaction_id=member.parent_transaction_id,
        terminal_state="rolled_back",
        epoch_record=initial_writer_epoch_record(),
        family=_canonical(family),
        terminal_manifest={
            "transaction_id": member.transaction_id,
            "state": "rolled_back",
        },
    )
    root._store_writer_epoch_terminal_proof(proof.to_record())


def _chain_pairs(root, mid, *members) -> tuple[tuple[str, str | None], ...]:
    pairs: list[tuple[str, str | None]] = [
        (root.transaction_id, None),
        (mid.transaction_id, root.transaction_id),
    ]
    pairs.extend(
        (member.transaction_id, member.parent_transaction_id)
        for member in members
    )
    return tuple(pairs)


def test_generation_zero_join_keeps_member_unregistered_without_proof(
    tmp_path,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-join-no-proof"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    sibling = None
    try:
        journals._unregister_live(grandchild.transaction_id)
        with pytest.raises(
            journals.MutationJournalError,
            match="orphaned workspace mutation",
        ):
            _begin_sibling(corpus, root, mid, run_id, sequence=7)
        _vanish_without_proof(grandchild)
        sibling = _begin_sibling(corpus, root, mid, run_id)

        _assert_still_projected(root, grandchild)
        _assert_arm_refused_for((root, mid, sibling), grandchild)
    finally:
        _unregister(root, mid, *(() if sibling is None else (sibling,)))


def test_generation_zero_join_never_retires_a_registered_member(
    tmp_path,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-join-live-member"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    sibling = None
    try:
        sibling = _begin_sibling(corpus, root, mid, run_id)

        _assert_still_projected(root, grandchild)
        assert grandchild.transaction_id in {
            member.transaction_id
            for member in journals.live_writer_epoch_family(sibling)
        }
    finally:
        _unregister(
            root,
            mid,
            grandchild,
            *(() if sibling is None else (sibling,)),
        )


@pytest.mark.parametrize("shape", ("foreign_member", "foreign_root"))
def test_generation_zero_join_rejects_a_proof_of_another_family(
    tmp_path,
    shape: str,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-join-" + shape.replace("_", "-")
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    sibling = None
    try:
        _vanish_without_proof(grandchild)
        family: tuple[tuple[str, str | None], ...]
        if shape == "foreign_member":
            family = (
                *_chain_pairs(root, mid, grandchild),
                ("made-up-member", mid.transaction_id),
            )
        else:
            family = (
                ("made-up-root", None),
                (mid.transaction_id, "made-up-root"),
                (grandchild.transaction_id, mid.transaction_id),
            )
        _store_made_up_proof(root, grandchild, family)
        sibling = _begin_sibling(corpus, root, mid, run_id)

        _assert_still_projected(root, grandchild)
        _assert_arm_refused_for((root, mid, sibling), grandchild)
    finally:
        _unregister(root, mid, *(() if sibling is None else (sibling,)))


def test_generation_zero_join_tolerates_a_tampered_proof_and_arm_refuses(
    tmp_path,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-join-tampered"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    sibling = None
    try:
        _end_with_proof(root, grandchild)
        inventory = copy.deepcopy(root._manifest["writer_epoch_terminal_proofs"])
        tampered = inventory[grandchild.transaction_id]
        assert tampered["terminal_state"] == "rolled_back"
        tampered["terminal_state"] = "committed"
        root._manifest["writer_epoch_terminal_proofs"] = inventory
        root._write()

        sibling = _begin_sibling(corpus, root, mid, run_id)

        _assert_still_projected(root, grandchild)
        with pytest.raises(
            journals.MutationJournalError,
            match="terminal proof inventory is malformed",
        ):
            _arm(journals.live_writer_epoch_family(sibling))
    finally:
        _unregister(
            root,
            mid,
            grandchild,
            *(() if sibling is None else (sibling,)),
        )


def test_generation_zero_member_unregistered_after_the_join_is_refused(
    tmp_path,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-ended-after-join"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    sibling = None
    try:
        sibling = _begin_sibling(corpus, root, mid, run_id)
        _vanish_without_proof(grandchild)

        _assert_still_projected(root, grandchild)
        _assert_arm_refused_for((root, mid, sibling), grandchild)
    finally:
        _unregister(root, mid, *(() if sibling is None else (sibling,)))


def test_generation_zero_join_rejects_a_proof_exact_only_earlier(
    tmp_path,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-join-earlier-proof"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    other = sibling = None
    try:
        other = _begin_sibling(corpus, root, mid, run_id, sequence=5)
        _vanish_without_proof(grandchild)
        _store_made_up_proof(
            root,
            grandchild,
            _chain_pairs(root, mid, grandchild),
        )
        sibling = _begin_sibling(corpus, root, mid, run_id)

        _assert_still_projected(root, grandchild)
        _assert_arm_refused_for((root, mid, other, sibling), grandchild)
    finally:
        _unregister(
            root,
            mid,
            *(() if other is None else (other,)),
            *(() if sibling is None else (sibling,)),
        )


def test_generation_zero_join_keeps_member_whose_removal_failed(
    tmp_path,
    monkeypatch,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-join-removal-failed"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    sibling = None
    try:
        def refuse_removal(*_args, **_kwargs):
            raise journals.MutationJournalError("made-up removal failure")

        with monkeypatch.context() as patch:
            patch.setattr(
                journals,
                "_remove_terminal_journal_with_receipt",
                refuse_removal,
            )
            grandchild._manifest["state"] = "rolled_back"
            grandchild._write()
            assert grandchild.retry_cleanup() is False
        assert grandchild.transaction_id in root._manifest[
            "writer_epoch_terminal_proofs"
        ]
        assert grandchild.transaction_id in journals._LIVE_JOURNAL_OBJECTS

        sibling = _begin_sibling(corpus, root, mid, run_id)
        _assert_still_projected(root, grandchild)

        _clean_children_first(sibling)
        for journal in (mid, root):
            journal._manifest["state"] = "rolled_back"
            journal._write()
        assert root.retry_cleanup() is False
        assert root.journal_dir.is_dir()
        _assert_still_projected(root, grandchild)
    finally:
        _unregister(
            root,
            mid,
            grandchild,
            *(() if sibling is None else (sibling,)),
        )


def test_generation_zero_interrupted_retiring_join_converges_on_retry(
    tmp_path,
    monkeypatch,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-join-interrupted"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    other = None
    try:
        other = _begin_sibling(corpus, root, mid, run_id, sequence=5)
        _end_with_proof(root, grandchild)
        old_ids = {mid.transaction_id, other.transaction_id}
        original_write = journals.WorkspaceMutationJournal._write
        observed: dict[str, object] = {"raised": False}

        def write_once_failing(journal):
            if (
                not observed["raised"]
                and journal.transaction_id in old_ids
                and grandchild.transaction_id
                not in journal._manifest["writer_epoch_family"]
            ):
                observed["raised"] = True
                observed["root_on_disk"] = _disk_projection(root)
                raise OSError("made-up interrupted manifest write")
            return original_write(journal)

        with monkeypatch.context() as patch:
            patch.setattr(
                journals.WorkspaceMutationJournal,
                "_write",
                write_once_failing,
            )
            with pytest.raises(OSError, match="made-up interrupted"):
                _begin_sibling(corpus, root, mid, run_id)

        assert observed["raised"] is True
        assert grandchild.transaction_id in cast(
            list, observed["root_on_disk"]
        )
        expected = _projection(root)
        assert grandchild.transaction_id not in expected
        for journal in (root, mid, other):
            assert _projection(journal) == expected
            assert _disk_projection(journal) == expected

        lease = _arm(journals.live_writer_epoch_family(root))
        assert lease.generation == 1
        assert set(lease.member_ids) == {
            root.transaction_id,
            mid.transaction_id,
            other.transaction_id,
        }
        _quiesce(lease)
        _clean_children_first(other, mid, root)
    finally:
        _unregister(
            root,
            mid,
            grandchild,
            *(() if other is None else (other,)),
        )


def test_generation_zero_proof_built_before_join_stored_after_is_refused(
    tmp_path,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-proof-race"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    sibling = later = None
    try:
        early_family = _chain_pairs(root, mid, grandchild)
        assert sorted(pair[0] for pair in early_family) == _projection(
            grandchild
        )
        sibling = _begin_sibling(corpus, root, mid, run_id)
        _store_made_up_proof(root, grandchild, early_family)
        _vanish_without_proof(grandchild)
        later = _begin_sibling(corpus, root, mid, run_id, sequence=6)

        _assert_still_projected(root, grandchild)
        _assert_arm_refused_for((root, mid, sibling, later), grandchild)
    finally:
        _unregister(
            root,
            mid,
            *(() if sibling is None else (sibling,)),
            *(() if later is None else (later,)),
        )


def test_generation_zero_member_ended_after_join_still_arms_unchanged(
    tmp_path,
    monkeypatch,
) -> None:
    from crucible.workflows import _mutation_journal as journals
    from crucible.workflows import _writer_epoch as epochs

    run_id = "generation-zero-ordinary-shape"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    sibling = None
    calls: list[object] = []
    writes: list[str] = []
    try:
        original_helper = epochs._generation_zero_retirable_members
        original_write = journals.WorkspaceMutationJournal._write

        def spy_helper(**kwargs):
            calls.append(kwargs)
            return original_helper(**kwargs)

        def logged_write(journal):
            writes.append(journal.transaction_id)
            return original_write(journal)

        monkeypatch.setattr(
            epochs,
            "_generation_zero_retirable_members",
            spy_helper,
        )
        old_ids = {
            root.transaction_id,
            mid.transaction_id,
            grandchild.transaction_id,
        }
        with monkeypatch.context() as patch:
            patch.setattr(
                journals.WorkspaceMutationJournal,
                "_write",
                logged_write,
            )
            sibling = _begin_sibling(corpus, root, mid, run_id)
        assert [item for item in writes if item in old_ids] == sorted(old_ids)
        assert _projection(root) == sorted(
            (*old_ids, sibling.transaction_id)
        )

        _end_with_proof(root, grandchild)
        proof = root._manifest["writer_epoch_terminal_proofs"][
            grandchild.transaction_id
        ]
        assert len(proof["family"]) == 4

        lease = _arm(journals.live_writer_epoch_family(sibling))
        assert lease.generation == 1
        assert calls == []
        _quiesce(lease)
        _clean_children_first(sibling, mid, root)
    finally:
        _unregister(
            root,
            mid,
            grandchild,
            *(() if sibling is None else (sibling,)),
        )


def test_generation_zero_retiring_join_writes_the_root_last(
    tmp_path,
    monkeypatch,
) -> None:
    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-join-root-last"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    other = sibling = None
    writes: list[str] = []
    try:
        other = _begin_sibling(corpus, root, mid, run_id, sequence=5)
        _end_with_proof(root, grandchild)
        original_write = journals.WorkspaceMutationJournal._write

        def logged_write(journal):
            writes.append(journal.transaction_id)
            return original_write(journal)

        old_ids = {
            root.transaction_id,
            mid.transaction_id,
            other.transaction_id,
        }
        with monkeypatch.context() as patch:
            patch.setattr(
                journals.WorkspaceMutationJournal,
                "_write",
                logged_write,
            )
            sibling = _begin_sibling(corpus, root, mid, run_id)

        assert [item for item in writes if item in old_ids] == [
            *sorted((mid.transaction_id, other.transaction_id)),
            root.transaction_id,
        ]
        assert grandchild.transaction_id not in _disk_projection(root)
    finally:
        _unregister(
            root,
            mid,
            grandchild,
            *(() if other is None else (other,)),
            *(() if sibling is None else (sibling,)),
        )


def test_armed_family_join_never_consults_generation_zero_retirement(
    tmp_path,
    monkeypatch,
) -> None:
    from crucible.workflows import _mutation_journal as journals
    from crucible.workflows import _writer_epoch as epochs

    run_id = "armed-family-join-unchanged"
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    sibling = None
    calls: list[object] = []
    try:
        first = _arm((root, mid, grandchild))
        _quiesce(first)
        grandchild_dir = grandchild.journal_dir
        grandchild._manifest["state"] = "rolled_back"
        grandchild._write()
        assert grandchild.retry_cleanup() is True
        assert not grandchild_dir.exists()
        before = {
            journal.transaction_id: (
                copy.deepcopy(journal._manifest["writer_epoch"]),
                list(journal._manifest["writer_epoch_family"]),
                dict(journal._manifest["writer_epoch_family_parents"]),
            )
            for journal in (root, mid)
        }

        def spy_helper(**kwargs):
            calls.append(kwargs)
            return frozenset()

        monkeypatch.setattr(
            epochs,
            "_generation_zero_retirable_members",
            spy_helper,
        )
        sibling = _begin_sibling(corpus, root, mid, run_id)

        assert calls == []
        for journal in (root, mid):
            assert (
                journal._manifest["writer_epoch"],
                journal._manifest["writer_epoch_family"],
                journal._manifest["writer_epoch_family_parents"],
            ) == before[journal.transaction_id]
        second = _arm(journals.live_writer_epoch_family(sibling))
        assert second.generation == first.generation + 1
        _quiesce(second)
    finally:
        _unregister(
            root,
            mid,
            grandchild,
            *(() if sibling is None else (sibling,)),
        )


@pytest.mark.parametrize("doubt", ("unreadable", "disagreeing"))
def test_generation_zero_join_retires_nothing_on_doubt(
    tmp_path,
    monkeypatch,
    doubt: str,
) -> None:
    import json

    from crucible.workflows import _mutation_journal as journals

    run_id = "generation-zero-join-" + doubt
    _repo, corpus, root, mid, grandchild = _begin_generation_zero_chain(
        tmp_path,
        run_id,
    )
    sibling = None
    try:
        _end_with_proof(root, grandchild)
        with monkeypatch.context() as patch:
            if doubt == "unreadable":
                def unreadable(*_args, **_kwargs):
                    raise OSError("made-up unreadable manifest")

                patch.setattr(
                    journals,
                    "_load_mutation_journal_manifest_at",
                    unreadable,
                )
            else:
                manifest_path = root.journal_dir / "manifest.json"
                on_disk = json.loads(manifest_path.read_text(encoding="utf-8"))
                on_disk["writer_epoch_terminal_proofs"] = {}
                manifest_path.write_text(
                    json.dumps(on_disk, indent=2),
                    encoding="utf-8",
                )
            sibling = _begin_sibling(corpus, root, mid, run_id)

        _assert_still_projected(root, grandchild)
        _assert_arm_refused_for((root, mid, sibling), grandchild)
    finally:
        _unregister(
            root,
            mid,
            grandchild,
            *(() if sibling is None else (sibling,)),
        )


# --- Pure cases for the retirement helper ----------------------------------


def _canonical(pairs):
    parents = dict(pairs)
    depth: dict[str, int] = {}

    def depth_of(member: str) -> int:
        parent = parents[member]
        if member not in depth:
            depth[member] = 0 if parent is None else depth_of(parent) + 1
        return depth[member]

    return tuple(sorted(pairs, key=lambda pair: (depth_of(pair[0]), pair[0])))


def _pure_proof(member: str, family, *, terminal_state: str = "rolled_back"):
    from crucible.workflows._writer_epoch import (
        build_writer_epoch_terminal_proof,
        initial_writer_epoch_record,
    )

    family = _canonical(family)
    return build_writer_epoch_terminal_proof(
        transaction_id=member,
        parent_transaction_id=dict(family)[member],
        terminal_state=terminal_state,  # type: ignore[arg-type]
        epoch_record=initial_writer_epoch_record(),
        family=family,
        terminal_manifest={"transaction_id": member, "state": terminal_state},
    ).to_record()


def _retirable(family, absent, proofs, *, epoch_record=None):
    from crucible.workflows._writer_epoch import (
        _generation_zero_retirable_members,
        initial_writer_epoch_record,
    )

    return _generation_zero_retirable_members(
        epoch_record=(
            initial_writer_epoch_record() if epoch_record is None else epoch_record
        ),
        family=family,
        absent_ids=frozenset(absent),
        terminal_proofs=tuple(proofs) if isinstance(proofs, list) else proofs,
    )


def _transition_passes(family, removed, proofs) -> bool:
    from crucible.workflows._writer_epoch import (
        WriterEpochBlockedError,
        _validate_generation_zero_family_transition,
        initial_writer_epoch_record,
    )

    try:
        _validate_generation_zero_family_transition(
            epoch_record=initial_writer_epoch_record(),
            previous_family=family,
            replacement_family=tuple(
                pair for pair in family if pair[0] not in removed
            ),
            terminal_proofs=tuple(proofs),
        )
    except WriterEpochBlockedError:
        return False
    return True


_PURE_FAMILIES = (
    (("r", None), ("a", "r")),
    (("r", None), ("a", "r"), ("b", "a")),
    (("r", None), ("a", "r"), ("b", "r")),
    (("r", None), ("a", "r"), ("b", "a"), ("c", "a")),
    (("r", None), ("a", "r"), ("b", "a"), ("c", "b")),
    (("r", None), ("a", "r"), ("b", "r"), ("c", "b")),
)


def _pure_proof_sets(family):
    """Yield proof sets mixing exact, foreign, stale and missing proofs."""

    import itertools

    members = [member for member, parent in family if parent is not None]
    stale = dict(pair for pair in family if pair[0] != members[-1])
    for kinds in itertools.product(
        ("exact", "foreign", "stale", "missing"),
        repeat=len(members),
    ):
        proofs = []
        for member, kind in zip(members, kinds, strict=True):
            if kind == "exact":
                proofs.append(_pure_proof(member, family))
            elif kind == "foreign":
                proofs.append(
                    _pure_proof(member, (*family, ("made-up-foreign", "r")))
                )
            elif kind == "stale" and member in stale:
                proofs.append(_pure_proof(member, tuple(stale.items())))
        yield proofs


@pytest.mark.parametrize("family", _PURE_FAMILIES)
def test_retirable_members_match_the_first_arm_children_first(family) -> None:
    import itertools

    members = [member for member, parent in family if parent is not None]
    children = {
        member: {child for child, parent in family if parent == member}
        for member, _parent in family
    }
    seen_retired = seen_kept = False
    for proofs in _pure_proof_sets(family):
        for size in range(len(members) + 1):
            for absent in itertools.combinations(members, size):
                retired = _retirable(family, absent, proofs)
                assert retired <= set(absent)
                assert _transition_passes(family, retired, proofs)
                for member in retired:
                    assert children[member] <= retired
                for member in set(absent) - retired:
                    seen_kept = True
                    if children[member] <= retired:
                        assert not _transition_passes(
                            family,
                            retired | {member},
                            proofs,
                        )
                seen_retired = seen_retired or bool(retired)
    assert seen_retired and seen_kept


def test_retirable_members_keep_an_absent_parent_of_a_live_child() -> None:
    family = (("r", None), ("a", "r"), ("b", "a"))
    proofs = [_pure_proof("a", family), _pure_proof("b", family)]

    assert _retirable(family, {"a"}, proofs) == frozenset()
    assert _retirable(family, {"a", "b"}, proofs) == {"a", "b"}


def test_retirable_members_refuse_a_proof_naming_the_wrong_parent() -> None:
    family = (("r", None), ("a", "r"), ("b", "a"))
    elsewhere = (("r", None), ("a", "r"), ("b", "r"))

    assert _retirable(family, {"b"}, [_pure_proof("b", elsewhere)]) == (
        frozenset()
    )


def test_retirable_members_never_replay_an_earlier_projection() -> None:
    before = (("r", None), ("a", "r"), ("g", "a"))
    after_join = (("r", None), ("a", "r"), ("j", "r"))
    proofs = [_pure_proof("g", before), _pure_proof("a", before)]

    assert _retirable(before, {"g"}, proofs) == {"g"}
    assert _retirable(after_join, {"a"}, proofs) == frozenset()
    # A projection that grew without a retirement: proofs exact only for the
    # earlier, smaller projection authorise nothing, while proofs exact for
    # the grown projection retire both members.
    grown = (("r", None), ("a", "r"), ("j", "r"), ("g", "a"))
    assert _retirable(grown, {"a", "g"}, proofs) == frozenset()
    assert _retirable(
        grown,
        {"a", "g"},
        [_pure_proof("g", grown), _pure_proof("a", grown)],
    ) == {"a", "g"}


def test_retirable_members_never_retire_the_root() -> None:
    family = (("r", None), ("a", "r"))
    proofs = [_pure_proof("a", family)]

    assert _retirable(family, {"r", "a"}, proofs) == {"a"}


@pytest.mark.parametrize(
    "case",
    (
        "noncanonical_family",
        "two_roots",
        "duplicate_member",
        "armed_epoch",
        "malformed_epoch",
        "malformed_proof",
        "duplicate_proofs",
        "proofs_not_iterable",
    ),
)
def test_retirable_members_retire_nothing_on_any_doubt(case: str) -> None:
    from crucible.workflows._writer_epoch import initial_writer_epoch_record

    family: tuple[tuple[str, str | None], ...] = (
        ("r", None),
        ("a", "r"),
        ("b", "r"),
    )
    proofs: object = [_pure_proof("a", family), _pure_proof("b", family)]
    epoch_record: object = initial_writer_epoch_record()
    assert _retirable(family, {"a", "b"}, proofs) == {"a", "b"}

    exact = cast(list, proofs)
    if case == "noncanonical_family":
        family = (("r", None), ("b", "r"), ("a", "r"))
    elif case == "two_roots":
        family = (("r", None), ("a", None), ("b", "r"))
    elif case == "duplicate_member":
        family = (("r", None), ("a", "r"), ("a", "r"), ("b", "r"))
    elif case == "armed_epoch":
        epoch_record = {**initial_writer_epoch_record(), "generation": 1}
    elif case == "malformed_epoch":
        epoch_record = {"state": "never_armed"}
    elif case == "malformed_proof":
        tampered = copy.deepcopy(exact[0])
        tampered["terminal_state"] = "committed"
        proofs = [tampered, exact[1]]
    elif case == "duplicate_proofs":
        proofs = [exact[0], exact[0], exact[1]]
    else:
        proofs = None

    assert _retirable(
        family,
        {"a", "b"},
        proofs,
        epoch_record=epoch_record,
    ) == frozenset()
