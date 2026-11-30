# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Receipt admission and atomic publication, independent of retained-response parsing."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from threading import Barrier

import pytest
from assay import LifecycleEvent, ValidationRuleset, Verdict
from assay.canonical import hash_record
from assay.corpus.store import ConcurrentSpecError, Corpus
from assay.primitives.validate import validate

from crucible.workflows import recover_plan
from crucible.workflows._outcome import begin_run
from crucible.workflows._plan_budget_receipt import OriginalPlan, Receipt, original_plan
from crucible.workflows._plan_provenance import accepted_plan_contract_state
from crucible.workflows._run import exec_ctx_now
from .test_plan_provenance import _dag, _fingerprint, _spec


def _receipt():
    return Receipt(
        schema_version="crucible.plan-budget-recovery-authorization.v1", approved_by="test sponsor",
        mandate="sha256:" + "a" * 64, request_id="b" * 64, recovery_work_item="plan-recovery-1",
        source_run="20261130T120000Z_plan_12345678", reviewed_spec_sha256="a" * 64,
        terminal_spec_sha256="b" * 64, terminal_records_sha256="c" * 64, raw_candidate_sha256="d" * 64,
        canonical_candidate_sha256="e" * 64, tier_dag_sha256="f" * 64, product_commit="1" * 40,
        crucible_commit="2" * 40, assay_commit="3" * 40, requested_usd="5.0", accepted_actual_usd="5.430220",
        max_new_usd="0",
    )


@pytest.mark.parametrize(("key", "value"), [
    ("source_run", "../unrelated"), ("approved_by", ""), ("accepted_actual_usd", "NaN"),
    ("accepted_actual_usd", "5"), ("max_new_usd", "0.01"), ("requested_usd", 5),
    ("product_commit", "HEAD~1"), ("request_id", "wrong"), ("mandate", "forged"),
    ("unknown", "field"),
])
def test_receipt_checks_even_when_digest_matches(tmp_path, key, value):
    raw = json.dumps({**asdict(_receipt()), key: value}).encode()
    path = tmp_path / "consent.json"
    path.write_bytes(raw)
    with pytest.raises((ValueError, TypeError)):
        Receipt.load(path, sha256(raw).hexdigest())


def test_external_authorization_digest_is_required(tmp_path):
    path = tmp_path / "receipt.json"
    raw = json.dumps(asdict(_receipt())).encode()
    path.write_bytes(raw)
    with pytest.raises(ValueError, match="trusted receipt digest"):
        Receipt.load(path, "a" * 64)
    assert Receipt.load(path, sha256(raw).hexdigest()) == (raw, _receipt())
    path.write_bytes(raw.replace(b'"max_new_usd": "0"', b'"max_new_usd": "7", "max_new_usd":"0"'))
    with pytest.raises(ValueError, match="duplicate"):
        Receipt.load(path, sha256(path.read_bytes()).hexdigest())


def test_original_terminal_files_cannot_be_substituted(tmp_path):
    corpus = Corpus(tmp_path / "corpus")
    receipt = _receipt()
    source = corpus.spec_dir / "runs" / receipt.source_run
    source.mkdir(parents=True)
    names = ["outcome", "result", "run_manifest", "summary"]
    for name in names:
        (source / (name + ".json")).write_bytes(b"{}")
    hashes = {n + ".json": sha256(b"{}").hexdigest() for n in names}
    digest = sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    (source / "result.json").write_bytes(b'{"status":"accepted"}')
    with pytest.raises(ValueError, match="terminal record digest mismatch"):
        original_plan(corpus, replace(receipt, terminal_records_sha256=digest), tmp_path)


@pytest.fixture
def release(tmp_path):
    # The source/role verification has separate tests. Exercise native persistence
    # and the real build reader using a product-neutral fixture and no backend.
    corpus = Corpus(tmp_path / "corpus")
    source = _spec()
    corpus.put_spec(source)
    original_stop = LifecycleEvent(kind="plan_inconclusive", reason="test terminal budget hold",
                                  affected_versions=(1,), execution=exec_ctx_now("plan"))
    stop = corpus.put_record(original_stop, kind="lifecycle_events")
    validation = validate(source, ruleset=ValidationRuleset(name="fixture", rule_ids=()))
    critic = corpus.put_record(replace(validation, kind="critic", rubric="plan_critic"), kind="verdicts")
    judge = corpus.put_record(replace(validation, kind="judge", decision="inconclusive"), kind="verdicts")
    held = source.with_appended_refs(verdict_refs=(critic, judge), lifecycle_event_refs=(stop,))
    corpus.put_spec(held)
    original = OriginalPlan(source, held, _dag(), tmp_path, tmp_path, tmp_path, "unused")
    receipt = replace(_receipt(), terminal_spec_sha256=hash_record(held)[7:])
    fingerprint = _fingerprint(source)

    def prepare(consent=receipt):
        raw = json.dumps(asdict(consent)).encode()
        digest = sha256(raw).hexdigest()
        handle = corpus.open_run("recover_plan", idempotency_key=digest)
        return (corpus, original, consent, raw, "sha256:" + digest, handle,
                replace(validation, kind="judge"), validation, fingerprint)
    return prepare


def test_post_commit_interruption_resumes_without_releasing_another_plan(release, monkeypatch):
    args = release()
    corpus, original, receipt, _, auth_ref, handle = args[:6]
    old_record = corpus.get_spec_with_digest(original.terminal.version)
    begin_run(handle.run_dir, workflow="recover_plan", spec=original.terminal, provenance_root=None)
    child = recover_plan._publish(*args, guard=lambda: None)
    assert accepted_plan_contract_state(corpus, child, expected_fingerprint=args[-1]).status == "fresh"
    cold = Corpus(corpus.spec_dir)
    assert cold.get_spec_with_digest(original.terminal.version) == old_record
    resumed = recover_plan._publish(cold, *args[1:], guard=lambda: None)
    assert resumed == child == cold.latest_spec()
    summary = recover_plan._complete(handle, original, receipt, resumed, auth_ref)
    assert recover_plan._complete(handle, original, receipt, resumed, auth_ref) == summary
    assert summary["cost_usd"] == summary["provider_calls"] == 0
    assert summary["original_incurred_usd"] == receipt.accepted_actual_usd
    assert json.loads((handle.run_dir / "outcome.json").read_bytes())["terminal_class"] == "succeeded"

    guard_called = []
    def forbid_commit(*unused_args, **unused_kw):
        pytest.fail("a verified retry attempted to replace the committed plan")
    monkeypatch.setattr(corpus, "commit", forbid_commit)
    assert recover_plan._publish(*args, guard=lambda: guard_called.append(True)) == child
    assert guard_called == [True]
    (handle.run_dir / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="summary disagrees"):
        recover_plan._complete(handle, original, receipt, child, auth_ref)


def test_unrelated_next_version_blocks_publication(release):
    args = release()
    corpus, original = args[:2]
    corpus.commit_lifecycle_event(lambda version: LifecycleEvent(
        kind="test_other_writer", reason="concurrent change", affected_versions=(version,), execution=exec_ctx_now("test")))
    with pytest.raises(ValueError, match="consumed"):
        recover_plan._publish(*args, guard=lambda: None)
    assert corpus.latest_spec().tier_dag is None
    assert corpus.latest_spec().version == original.terminal.version + 1


@pytest.mark.parametrize("check_only", [True, False])
def test_superseded_successor_cannot_report_eligible_or_accepted(release, tmp_path, monkeypatch, check_only):
    args = release()
    corpus, original, receipt, raw, auth_ref, handle, judge, validation, fingerprint = args
    path = tmp_path / "authorization.json"
    path.write_bytes(raw)
    monkeypatch.setattr(recover_plan, "original_plan", lambda *a: original)
    monkeypatch.setattr(recover_plan, "_evaluate", lambda *a: (judge, validation, fingerprint))
    kwargs = dict(cwd=tmp_path, authorization=path, expected_sha256=auth_ref[7:])
    accepted = recover_plan.recover(corpus, **kwargs, check_only=False)
    assert accepted["decision"] == "accepted"
    financial_record = (handle.run_dir / "result.json").read_bytes()
    predecessor = corpus.latest_spec()
    refusal = LifecycleEvent(kind="plan_rejected", reason="a later plan was declined",
                             affected_versions=(predecessor.version + 1,), execution=exec_ctx_now("plan"))
    ref = corpus.put_record(refusal, kind="lifecycle_events")
    superseded = predecessor.with_appended_refs(tier_dag=None, lifecycle_event_refs=(ref,))
    corpus.put_spec(superseded)
    with pytest.raises(ValueError, match="superseded"):
        recover_plan.recover(corpus, **kwargs, check_only=check_only)
    assert corpus.latest_spec() == superseded
    assert corpus.latest_spec().tier_dag is None
    assert (handle.run_dir / "result.json").read_bytes() == financial_record


def test_publication_guard_failure_has_no_successor(release):
    args = release()
    def reject_source():
        raise ValueError("product changed")
    with pytest.raises(ValueError, match="product changed"):
        recover_plan._publish(*args, guard=reject_source)
    assert args[0].latest_spec() == args[1].terminal


def test_race_after_open_records_transferable_refusal(release, tmp_path, monkeypatch):
    args = release()
    corpus, original, _, raw, auth_ref, handle, judge, validation, fingerprint = args
    path = tmp_path / "authorization.json"
    path.write_bytes(raw)
    monkeypatch.setattr(recover_plan, "original_plan", lambda *a: original)
    monkeypatch.setattr(recover_plan, "_evaluate", lambda *a: (judge, validation, fingerprint))
    real_begin = recover_plan.begin_run
    def open_then_advance(*a, **kw):
        real_begin(*a, **kw)
        corpus.commit_lifecycle_event(lambda version: LifecycleEvent(
            kind="unrelated", reason="other writer", affected_versions=(version,), execution=exec_ctx_now("test")))
    monkeypatch.setattr(recover_plan, "begin_run", open_then_advance)
    kwargs = dict(cwd=tmp_path, authorization=path, expected_sha256=auth_ref[7:], check_only=False)
    with pytest.raises(ValueError, match="consumed"):
        recover_plan.recover(corpus, **kwargs)
    assert corpus.latest_spec().tier_dag is None
    result_path = handle.run_dir / "result.json"
    result = json.loads(result_path.read_bytes())
    assert result["status"] == "rejected" and result["cost_usd"] == 0
    assert json.loads((handle.run_dir / "outcome.json").read_bytes())["terminal_class"] == "permanent_failure"
    assert json.loads((handle.run_dir / "run_manifest.json").read_bytes())["state"] == "terminal"
    # Restart even during refusal settlement, after the summary but before
    # the immutable result. Use an isolated restored copy of that boundary.
    import shutil
    restored = tmp_path / "restored"
    shutil.copytree(corpus.spec_dir, restored)
    restored_run = restored / "runs" / handle.run_dir.name
    for filename in ("result.json", "outcome.json"):
        (restored_run / filename).unlink()
    with pytest.raises(ValueError, match="already ended in refusal"):
        recover_plan.recover(Corpus(restored), **kwargs)
    assert json.loads((restored_run / "result.json").read_bytes())["status"] == "rejected"
    assert json.loads((restored_run / "outcome.json").read_bytes())["cost_usd"] == 0


def test_competing_authorizations_release_one_successor(release):
    a = release()
    b = release(replace(a[2], recovery_work_item="competing-work"))
    barrier = Barrier(2)
    def attempt(args):
        barrier.wait()
        try:
            return recover_plan._publish(*args, guard=lambda: None)
        except (ValueError, ConcurrentSpecError):
            return None
    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(attempt, (a, b)))
    assert sum(item is not None for item in results) == 1
    winner = next(item for item in results if item is not None)
    assert a[0].latest_spec() == winner
    assert winner.version == a[1].terminal.version + 1
    assert a[0].get_record(winner.verdict_refs[-2], as_type=Verdict).cost_usd == 0
