# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

"""An admitted local handoff can publish once, including across processes."""

from hashlib import sha256
import multiprocessing
import os
from pathlib import Path

import pytest
from assay.corpus.store import Corpus

from crucible.workflows._handoff_requests import (
    RequestConflict, RequestUncertain, claim_request,
)

_REQUEST = "customer-42"
_INPUT = "sha256:" + "d" * 64
_OTHER = "sha256:" + "e" * 64
_RESULT = {"run_id": "handoff-1", "details": {"checks": ["passed"], "count": 1}}


@pytest.fixture
def root(tmp_path):
    return Corpus(tmp_path / "corpus").spec_dir


def _directory(root):
    return root / "handoff_requests" / sha256(_REQUEST.encode()).hexdigest()


def test_completed_request_has_one_immutable_result(root):
    with claim_request(root, _REQUEST, _INPUT) as claim:
        assert claim.result is None
        with claim_request(root, "x" * 96, _INPUT) as independent:
            independent.complete({})
        claim.complete(_RESULT)
        with pytest.raises(RequestUncertain):
            claim.complete({"replaced": True})
    with pytest.raises(RequestConflict), claim_request(root, _REQUEST, _OTHER):
        pytest.fail("conflicting request ran")
    with claim_request(root, _REQUEST, _INPUT) as replay:
        assert replay.result == _RESULT
        with pytest.raises(RequestUncertain):
            replay.complete(_RESULT)


@pytest.mark.parametrize("key", ["", "../a", "a/b", "_id", "z\n", "x" * 97, "Ã©", 1])
def test_invalid_key_or_fingerprint_is_refused_before_reservation(root, key):
    with pytest.raises(RequestConflict), claim_request(root, key, _INPUT):
        pytest.fail()
    with pytest.raises(RequestConflict), claim_request(root, _REQUEST, _INPUT.upper()):
        pytest.fail()
    assert not (root / "handoff_requests").exists()


def test_existing_corpus_required(root):
    alias = root.parent / "alias"
    alias.symlink_to(root, target_is_directory=True)
    for path in (root.parent / "missing", root.parent, alias):
        with pytest.raises(RequestUncertain), claim_request(path, _REQUEST, _INPUT):
            pytest.fail()
    assert not (root / "handoff_requests").exists()
    (root / "handoff_requests").symlink_to(root.parent, target_is_directory=True)
    with pytest.raises(RequestUncertain), claim_request(root, _REQUEST, _INPUT):
        pytest.fail()


@pytest.mark.parametrize("damage", ["delete", "duplicate", "edit", "short", "large", "hard", "symlink"])
@pytest.mark.parametrize("name", ["request.json", "result.json"])
def test_damaged_or_aliased_record_never_becomes_a_new_request(root, name, damage):
    with claim_request(root, _REQUEST, _INPUT) as claim:
        claim.complete(_RESULT)
    record = _directory(root) / name
    raw = record.read_bytes()
    if damage == "delete":
        record.unlink()
    elif damage == "duplicate":
        record.write_bytes(b'{"data":{},' + raw[1:])
    elif damage == "edit":
        record.write_bytes(raw.replace(_INPUT.encode(), _OTHER.encode()))
    elif damage == "short":
        record.write_bytes(raw[:10])
    elif damage == "large":
        record.write_bytes(b" " * 100_000)
    elif damage == "hard":
        os.link(record, root / "alias")
    else:
        record.rename(root / "real")
        record.symlink_to(root / "real")
    with pytest.raises(RequestUncertain), claim_request(root, _REQUEST, _INPUT):
        pytest.fail("a damaged request was reissued")


def test_detached_directory_is_refused(root):
    with claim_request(root, _REQUEST, _INPUT) as claim:
        directory = _directory(root)
        directory.rename(root / "detached")
        with pytest.raises(RequestUncertain):
            claim.complete(_RESULT)
    with pytest.raises(RequestUncertain), claim_request(root, _REQUEST, _INPUT):
        pytest.fail("a detached operation was reissued")


@pytest.mark.parametrize("damage", ["alias", "deleted", "truncated", "changed"])
def test_lost_or_damaged_lock_cannot_reissue_or_replay(root, damage):
    with claim_request(root, _REQUEST, _INPUT) as claim:
        claim.complete(_RESULT)
    lock = _directory(root).with_suffix(".lock")
    if damage == "alias":
        os.link(lock, root / "other")
    elif damage == "deleted":
        lock.unlink()
    elif damage == "truncated":
        lock.write_bytes(b"")
    else:
        lock.write_bytes(b"x" * 32)
    with pytest.raises(RequestUncertain), claim_request(root, _REQUEST, _INPUT):
        pytest.fail()


@pytest.mark.parametrize("invalid", [None, {"n": float("inf")}, {"v": "x" * 100_000}])
def test_invalid_result_cannot_discard_the_reservation(root, invalid):
    with pytest.raises(RequestUncertain), claim_request(root, _REQUEST, _INPUT) as claim:
        claim.complete(invalid)
    with pytest.raises(RequestUncertain), claim_request(root, _REQUEST, _INPUT):
        pytest.fail()
    with pytest.raises(RequestUncertain):
        claim.complete({})


def _submit(root: Path, barrier, results):
    barrier.wait(timeout=15)
    with claim_request(root, _REQUEST, _INPUT) as claim:
        fresh = claim.result is None
        if fresh:
            claim.complete(_RESULT)
        results.put((fresh, claim.result))


def test_independent_processes_share_one_operation(root):
    ctx = multiprocessing.get_context("spawn")
    output = ctx.Queue()
    barrier = ctx.Barrier(2)
    workers = [ctx.Process(target=_submit, args=(root, barrier, output)) for _ in range(2)]
    for worker in workers:
        worker.start()
    try:
        receipts = [output.get(timeout=25) for _ in workers]
        assert sorted(receipts) == [(False, _RESULT), (True, _RESULT)]
        for worker in workers:
            worker.join(timeout=10)
            assert worker.exitcode == 0
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.kill()
                worker.join()


def _crash(root: Path, delivered: bool):
    with claim_request(root, _REQUEST, _INPUT) as claim:
        if delivered:
            claim.complete(_RESULT)
        os._exit(37)


@pytest.mark.parametrize("delivered", [False, True])
def test_process_death_before_or_after_receipt(root, delivered):
    worker = multiprocessing.get_context("spawn").Process(target=_crash, args=(root, delivered))
    worker.start()
    worker.join(timeout=20)
    if worker.is_alive():
        worker.kill()
        worker.join()
    assert worker.exitcode == 37
    if delivered:
        with claim_request(root, _REQUEST, _INPUT) as replay:
            assert replay.result == _RESULT
    else:
        with pytest.raises(RequestUncertain), claim_request(root, _REQUEST, _INPUT):
            pytest.fail("an incomplete request was reissued")


def test_caller_errors_are_preserved_and_leave_an_unresolved_operation(root):
    with pytest.raises(OSError, match="caller"), claim_request(root, _REQUEST, _INPUT):
        raise OSError("caller failed")
    with pytest.raises(RequestUncertain), claim_request(root, _REQUEST, _INPUT):
        pytest.fail()
