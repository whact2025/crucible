# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Receipt admission and atomic publication, independent of retained-response parsing."""

import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from hashlib import sha256
from threading import Barrier

import pytest
from assay import LifecycleEvent, ValidationRuleset, Verdict
from assay.canonical import hash_record
from assay.corpus.store import ConcurrentSpecError, Corpus
from assay.primitives.plan import _serialize_tier_dag
from assay.primitives.validate import validate

from crucible.workflows import _plan_budget_receipt as budget_receipt
from crucible.workflows import plan, recover_plan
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


@pytest.mark.parametrize(("key", "value", "message"), [
    ("source_run", "../unrelated", "invalid native source run identifier"),
    ("approved_by", "", "nonempty bounded strings"),
    ("accepted_actual_usd", "NaN", "invalid accepted_actual_usd amount"),
    ("accepted_actual_usd", "5", "expected a paid overrun"),
    ("max_new_usd", "0.01", "expected a paid overrun"),
    ("requested_usd", 5, "nonempty bounded strings"),
    ("product_commit", "HEAD~1", "invalid product_commit"),
    ("request_id", "wrong", "invalid request_id"),
    ("mandate", "forged", "invalid mandate"),
    ("unknown", "field", "unexpected keyword argument"),
    # Only the accepted charge may restate a recorded float at full precision.
    ("accepted_actual_usd", "5.430220000000000001", "invalid accepted_actual_usd amount"),
    ("accepted_actual_usd", "05.4302200", "invalid accepted_actual_usd amount"),
    ("accepted_actual_usd", "+5.4302200", "invalid accepted_actual_usd amount"),
    ("accepted_actual_usd", "5.4302200e0", "invalid accepted_actual_usd amount"),
    ("accepted_actual_usd", " 5.4302200", "invalid accepted_actual_usd amount"),
    ("accepted_actual_usd", "5.", "invalid accepted_actual_usd amount"),
    ("requested_usd", "5.0000001", "invalid requested_usd amount"),
    ("max_new_usd", "0.0000000", "invalid max_new_usd amount"),
])
def test_receipt_checks_even_when_digest_matches(tmp_path, key, value, message):
    raw = json.dumps({**asdict(_receipt()), key: value}).encode()
    path = tmp_path / "consent.json"
    path.write_bytes(raw)
    with pytest.raises((ValueError, TypeError), match=message):
        Receipt.load(path, sha256(raw).hexdigest())


@pytest.mark.parametrize("amount", ["1.4027045", "3.3000000000000003", "5.43022000000000001"])
def test_receipt_states_a_recorded_charge_exactly(tmp_path, amount):
    raw = json.dumps({**asdict(_receipt()), "requested_usd": "1", "accepted_actual_usd": amount}).encode()
    path = tmp_path / "consent.json"
    path.write_bytes(raw)
    assert Receipt.load(path, sha256(raw).hexdigest())[1].accepted_actual_usd == amount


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

    def prepare(consent=receipt, open_run=True):
        raw = json.dumps(asdict(consent)).encode()
        digest = sha256(raw).hexdigest()
        handle = corpus.open_run("recover_plan", idempotency_key=digest) if open_run else None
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


# Two recorded float charges whose sum needs seven fractional digits.
_CHARGES = (0.26502675000000003, 1.13767775)
_RECORDED = math.fsum(_CHARGES)
_STOP_REASON = ("judge review exhausted the cumulative planning budget "
                "during review execution (backend_budget_exhausted)")


@pytest.fixture
def native(tmp_path, monkeypatch):
    """Write a complete native fixed-candidate Plan terminal and its receipt.

    Source checkouts have their own tests below; here the source check only
    records that it was reached.
    """
    reached = []
    monkeypatch.setattr(budget_receipt, "verify_source", lambda *args: reached.append(args))
    product = tmp_path / "product"
    product.mkdir()

    def build(*, records=lambda files: None, receipt_changes=(), stop_reason=_STOP_REASON, cost=_RECORDED):
        corpus = Corpus(tmp_path / "corpus")
        reviewed = _spec()
        corpus.put_spec(reviewed)
        submitted = json.loads(_serialize_tier_dag(_dag()))
        for tier in submitted["tiers"]:
            for item in tier["slices"]:
                item["directive"]["blast_radius"].setdefault("languages", [])
        raw = json.dumps(submitted, indent=1).encode()
        candidate = plan._decode_review_candidate(raw)
        transform = plan._compose_plan_candidate_transform(reviewed, None)
        if transform is not None:
            candidate = transform(candidate)
        raw_ref = corpus.put_artifact(raw, kind="plan_candidates")
        canonical_ref = corpus.put_artifact(_serialize_tier_dag(candidate), kind="plan_candidates")
        stop = LifecycleEvent(kind="plan_inconclusive", reason=stop_reason, affected_versions=(1,),
                              execution=exec_ctx_now("plan"))
        binding = plan._candidate_source_event_factory(
            base_spec=reviewed, raw_candidate_ref=raw_ref, canonical_candidate=candidate,
            canonical_candidate_ref=canonical_ref, decision="inconclusive", status="budget_exhausted",
        )(1)
        validation = validate(reviewed, ruleset=ValidationRuleset(name="fixture", rule_ids=()))
        verdicts = tuple(corpus.put_record(replace(validation, kind=kind), kind="verdicts")
                         for kind in ("critic", "judge"))
        terminal = reviewed.with_appended_refs(
            verdict_refs=verdicts,
            lifecycle_event_refs=tuple(corpus.put_record(e, kind="lifecycle_events") for e in (stop, binding)))
        corpus.put_spec(terminal)
        receipt = replace(
            _receipt(), reviewed_spec_sha256=hash_record(reviewed)[7:],
            terminal_spec_sha256=hash_record(terminal)[7:], raw_candidate_sha256=raw_ref[7:],
            canonical_candidate_sha256=canonical_ref[7:], tier_dag_sha256=hash_record(candidate)[7:],
            product_commit=reviewed.project_context.base_commit, requested_usd="1",
            accepted_actual_usd=str(cost),
        )
        run = receipt.source_run
        clean = {"dirty": False}
        complete = dict.fromkeys(
            ("cost_complete", "terminal_complete", "token_usage_complete", "trace_complete"), True)
        files = {
            "run_manifest": {
                "schema_version": "crucible.run-manifest.v1", "state": "terminal", "workflow": "plan",
                "run_id": run, "terminal_class": "budget_exhausted", "detail_status": "budget_exhausted",
                "provenance": {
                    "source": {
                        "crucible": {**clean, "commit": receipt.crucible_commit},
                        "assay": {**clean, "commit": receipt.assay_commit},
                        "workspace": {**clean, "commit": receipt.product_commit, "binding": "explicit",
                                      "identity_complete": True, "workspace_state_complete": True,
                                      "workspace_state_sha256": "recorded-state"},
                    },
                    "inputs": {"spec_version": 0, "spec": hash_record(reviewed), "spec_root": reviewed.root},
                },
            },
            "summary": {
                "status": "budget_exhausted", "decision": "inconclusive", "final_critic_decision": "pass",
                "final_judge_decision": "inconclusive", "planner_calls": 0, "critic_adjudications": 1,
                "judge_adjudications": 1, "candidate_source_mode": "operator_file", "tier_dag": None,
                "validate_attempts": [], "pricing_evidence_complete": True, "cost_usd_is_lower_bound": False,
                "execution_completeness": complete, "usage": {"cost_usd": cost}, "version": 1,
                "candidate_ref": canonical_ref, "canonical_candidate_ref": canonical_ref,
                "raw_candidate_ref": raw_ref, "raw_candidate_sha256": raw_ref,
                "canonical_tier_dag_digest": hash_record(candidate),
            },
            "result": {"status": "budget_exhausted", "error_kind": None, "cost_usd": cost},
            "outcome": {
                "schema_version": "crucible.workflow-outcome.v1", "workflow": "plan", "run_id": run,
                "terminal_class": "budget_exhausted", "detail_status": "budget_exhausted", "error_kind": None,
                "cost_usd": cost, "spec_version": 1, "refs": [raw_ref, canonical_ref],
            },
        }
        records(files)
        source = corpus.spec_dir / "runs" / run
        source.mkdir(parents=True)
        hashes = {}
        for name, value in files.items():
            data = json.dumps(value, indent=2, sort_keys=True).encode()
            (source / (name + ".json")).write_bytes(data)
            hashes[name + ".json"] = sha256(data).hexdigest()
        digest = sha256(json.dumps(hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        receipt = replace(receipt, terminal_records_sha256=digest, **dict(receipt_changes))
        return corpus, receipt, product, reached
    return build


def test_native_terminal_is_eligible_with_its_exact_recorded_charge(native):
    corpus, receipt, product, reached = native()
    assert receipt.accepted_actual_usd == "1.4027045"
    original = original_plan(corpus, receipt, product)
    assert original.terminal == corpus.latest_spec() and original.terminal.version == 1
    assert original.reviewed.version == 0 and original.product == product.resolve()
    assert hash_record(original.candidate) == "sha256:" + receipt.tier_dag_sha256
    assert reached == [(receipt, product.resolve(), "recorded-state")]


def test_float_sum_artifact_is_stated_exactly(native):
    corpus, receipt, product, _ = native(cost=math.fsum((1.1, 2.2)))
    assert receipt.accepted_actual_usd == "3.3000000000000003"
    assert original_plan(corpus, receipt, product).terminal.version == 1


def _set(name, *path_and_value):
    *path, key, value = path_and_value

    def change(files):
        target = files[name]
        for part in path:
            target = target[part]
        target[key] = value
    return change


@pytest.mark.parametrize(("records", "receipt_changes", "message"), [
    (_set("run_manifest", "terminal_class", "failed"), {}, "did not end at the budget gate"),
    (_set("outcome", "detail_status", "failed"), {}, "did not end at the budget gate"),
    (_set("result", "error_kind", "transport_error"), {}, "unexpected original terminal error"),
    (_set("summary", "planner_calls", 1), {}, "original review ineligible: planner_calls"),
    (_set("summary", "final_critic_decision", "fail"), {}, "ineligible: final_critic_decision"),
    (_set("summary", "candidate_source_mode", "generated"), {}, "ineligible: candidate_source_mode"),
    (_set("summary", "execution_completeness", "trace_complete", False), {}, "incomplete original execution"),
    (_set("result", "cost_usd", 1.4027046), {}, "original charge mismatch"),
    (_set("summary", "usage", "cost_usd", None), {}, "invalid original charge"),
    (_set("outcome", "cost_usd", "1.4027045"), {}, "invalid original charge"),
    (_set("result", "cost_usd", True), {}, "invalid original charge"),
    (lambda files: None, {"accepted_actual_usd": "1.402705"}, "original charge mismatch"),
    (_set("run_manifest", "provenance", "source", "workspace", "dirty", True), {},
     "missing original clean workspace revision"),
    (_set("run_manifest", "provenance", "source", "crucible", "commit", "4" * 40), {},
     "missing original clean crucible revision"),
    (lambda files: None, {"reviewed_spec_sha256": "9" * 64}, "reviewed goal or parent mismatch"),
    (lambda files: None, {"terminal_spec_sha256": "9" * 64}, "terminal Spec mismatch"),
    (_set("summary", "canonical_tier_dag_digest", "sha256:" + "9" * 64), {},
     "candidate differs after native policy projection"),
])
def test_ineligible_native_terminal_is_refused(native, records, receipt_changes, message):
    corpus, receipt, product, reached = native(records=records, receipt_changes=receipt_changes)
    with pytest.raises(ValueError, match=message):
        original_plan(corpus, receipt, product)
    assert reached == []


def test_other_original_stop_is_refused(native):
    corpus, receipt, product, _ = native(stop_reason="judge review stopped for another reason")
    with pytest.raises(ValueError, match="original fixed-candidate lifecycle mismatch"):
        original_plan(corpus, receipt, product)


def _commit_repository(root):
    root.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", "-c", "user.name=Crucible Test", "-c", "user.email=crucible@example.invalid",
             "-c", "commit.gpgsign=false", *args],
            cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    (root / "module.py").write_text("VALUE = 1\n")
    git("add", "module.py")
    git("commit", "-q", "-m", "initial")
    return git("rev-parse", "HEAD")


def test_source_product_must_be_clean_and_exact(tmp_path):
    product = tmp_path / "product"
    head = _commit_repository(product)
    product = product.resolve()
    with pytest.raises(ValueError, match="product revision differs"):
        budget_receipt.verify_source(replace(_receipt(), product_commit="0" * 40), product, "state")
    (product / "untracked.py").write_text("VALUE = 2\n")
    with pytest.raises(ValueError, match="product working tree is dirty"):
        budget_receipt.verify_source(replace(_receipt(), product_commit=head), product, "state")


@pytest.mark.parametrize(("changed", "refused"), [
    ("workflows/plan.py", True),
    ("README.md", True),
    ("rules/__init__.py\ndocs/workflows/recover_plan.md", True),
    ("workflows/recover_plan.py\nworkflows/_plan_budget_receipt.py\nworkflows/_retained_plan_review.py\n"
     "tests/test_recover_plan.py\ndocs/workflows/recover_plan.md", False),
])
def test_crucible_checkout_may_differ_only_in_recovery_files(tmp_path, monkeypatch, changed, refused):
    receipt = _receipt()
    product = tmp_path.resolve()

    def fake_git(root, *args):
        if args[:2] == ("rev-parse", "--show-toplevel"):
            return str(root)
        if args[:2] == ("rev-parse", "HEAD"):
            return receipt.product_commit if root == product else receipt.assay_commit
        return changed if args[0] == "diff" else ""
    monkeypatch.setattr(budget_receipt, "_git", fake_git)
    monkeypatch.setattr(budget_receipt, "workspace_state_digest", lambda root: "state")
    if refused:
        with pytest.raises(ValueError, match="historical Crucible runtime differs"):
            budget_receipt.verify_source(receipt, product, "state")
    else:
        budget_receipt.verify_source(receipt, product, "state")


def _source_files(corpus, receipt):
    source = corpus.spec_dir / "runs" / receipt.source_run
    return {name: (source / name).read_bytes()
            for name in ("run_manifest.json", "summary.json", "result.json", "outcome.json")}


def _authorize(tmp_path, receipt):
    raw = json.dumps(asdict(receipt)).encode()
    path = tmp_path / "authorization.json"
    path.write_bytes(raw)
    return path, sha256(raw).hexdigest()


@pytest.mark.parametrize("outcome", ["accepted", "refused"])
def test_original_run_records_are_unchanged_by_recovery(native, tmp_path, monkeypatch, outcome):
    corpus, receipt, product, _ = native()
    before = _source_files(corpus, receipt)
    original = original_plan(corpus, receipt, product)
    validation = validate(original.reviewed, ruleset=ValidationRuleset(name="fixture", rule_ids=()))
    review = (replace(validation, kind="judge"), validation, _fingerprint(original.reviewed))
    monkeypatch.setattr(recover_plan, "_evaluate", lambda *a: review)
    path, digest = _authorize(tmp_path, receipt)
    kwargs = dict(cwd=product, authorization=path, expected_sha256=digest, check_only=False)
    if outcome == "accepted":
        summary = recover_plan.recover(corpus, **kwargs)
        assert summary["status"] == "accepted" and summary["original_incurred_usd"] == "1.4027045"
    else:
        real_begin = recover_plan.begin_run

        def open_then_advance(*a, **kw):
            real_begin(*a, **kw)
            corpus.commit_lifecycle_event(lambda version: LifecycleEvent(
                kind="unrelated", reason="other writer", affected_versions=(version,),
                execution=exec_ctx_now("test")))
        monkeypatch.setattr(recover_plan, "begin_run", open_then_advance)
        with pytest.raises(ValueError, match="consumed"):
            recover_plan.recover(corpus, **kwargs)
    assert _source_files(corpus, receipt) == before


def test_non_numeric_recorded_charge_is_a_refusal_line(native, tmp_path, capsys):
    corpus, receipt, product, _ = native(records=_set("summary", "usage", "cost_usd", None))
    path, digest = _authorize(tmp_path, receipt)
    code = recover_plan.main(["--spec", str(corpus.spec_dir), "--cwd", str(product),
                              "--authorization", str(path), "--authorization-sha256", digest])
    assert code == 1
    assert json.loads(capsys.readouterr().err) == {"status": "recovery_refused",
                                                    "reason": "invalid original charge"}


def _recovery(release, tmp_path, monkeypatch):
    args = release(open_run=False)
    corpus, original, receipt, raw, auth_ref, _, judge, validation, fingerprint = args
    path = tmp_path / "authorization.json"
    path.write_bytes(raw)
    monkeypatch.setattr(recover_plan, "original_plan", lambda *a: original)
    monkeypatch.setattr(recover_plan, "_evaluate", lambda *a: (judge, validation, fingerprint))
    run_id = "idempotent_recover_plan_" + sha256(("recover_plan\0" + auth_ref[7:]).encode()).hexdigest()[:24]
    kwargs = dict(cwd=tmp_path, authorization=path, expected_sha256=auth_ref[7:])
    return corpus, original, kwargs, corpus.spec_dir / "runs" / run_id


def _tree(root):
    return {p.relative_to(root).as_posix(): (p.read_bytes() if p.is_file() else None)
            for p in sorted(root.rglob("*"))}


def test_check_only_writes_no_run_spec_artifact_or_record(release, tmp_path, monkeypatch):
    corpus, original, kwargs, run_dir = _recovery(release, tmp_path, monkeypatch)
    before = _tree(corpus.spec_dir)
    result = recover_plan.recover(corpus, **kwargs, check_only=True)
    assert result["status"] == "eligible" and result["cost_usd"] == 0
    assert _tree(corpus.spec_dir) == before
    assert not run_dir.exists() and corpus.latest_spec() == original.terminal


def test_repeated_authorization_returns_the_first_result(release, tmp_path, monkeypatch):
    corpus, original, kwargs, run_dir = _recovery(release, tmp_path, monkeypatch)
    first = recover_plan.recover(corpus, **kwargs, check_only=False)
    released = corpus.latest_spec()
    files = _tree(run_dir)
    cold = Corpus(corpus.spec_dir)
    assert recover_plan.recover(cold, **kwargs, check_only=False) == first
    assert cold.latest_spec() == released and released.version == original.terminal.version + 1
    assert _tree(run_dir) == files


def test_exit_codes(release, tmp_path, monkeypatch, capsys):
    corpus, _, kwargs, _ = _recovery(release, tmp_path, monkeypatch)
    argv = ["--spec", str(corpus.spec_dir), "--cwd", str(kwargs["cwd"]),
            "--authorization", str(kwargs["authorization"]), "--authorization-sha256"]
    with pytest.raises(SystemExit) as invalid:
        recover_plan.main(argv[:-1])
    assert invalid.value.code == 2
    assert capsys.readouterr().err.startswith("usage: crucible recover_plan")
    assert recover_plan.main([*argv, kwargs["expected_sha256"].upper()]) == 1
    assert json.loads(capsys.readouterr().err)["status"] == "recovery_refused"
    assert recover_plan.main([*argv, kwargs["expected_sha256"], "--check-only"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "eligible"
    assert recover_plan.main([*argv, kwargs["expected_sha256"]]) == 0
    accepted = json.loads(capsys.readouterr().out)
    assert accepted["status"] == "accepted" and accepted["cost_usd"] == 0


def test_transient_failure_before_publication_keeps_the_receipt(release, tmp_path, monkeypatch):
    corpus, original, kwargs, run_dir = _recovery(release, tmp_path, monkeypatch)
    real_put = corpus.put_artifact
    failures = [OSError(28, "No space left on device")]

    def put_artifact(*a, **kw):
        if failures:
            raise failures.pop()
        return real_put(*a, **kw)
    monkeypatch.setattr(corpus, "put_artifact", put_artifact)
    with pytest.raises(OSError, match="No space left"):
        recover_plan.recover(corpus, **kwargs, check_only=False)
    assert not (run_dir / "summary.json").exists() and not (run_dir / "result.json").exists()
    assert json.loads((run_dir / "run_manifest.json").read_bytes())["state"] == "running"
    assert corpus.latest_spec() == original.terminal
    assert recover_plan.recover(corpus, **kwargs, check_only=True)["status"] == "eligible"
    summary = recover_plan.recover(corpus, **kwargs, check_only=False)
    assert summary["status"] == "accepted" and summary["version"] == original.terminal.version + 1


def test_refusal_while_terminal_is_current_keeps_the_receipt(release, tmp_path, monkeypatch):
    corpus, original, kwargs, run_dir = _recovery(release, tmp_path, monkeypatch)
    answers = [replace(original, workspace_digest="changed"), original]
    monkeypatch.setattr(recover_plan, "original_plan", lambda *a: answers.pop() if answers else original)
    with pytest.raises(ValueError, match="original authority changed"):
        recover_plan.recover(corpus, **kwargs, check_only=False)
    assert not (run_dir / "summary.json").exists() and not (run_dir / "result.json").exists()
    assert corpus.latest_spec() == original.terminal
    summary = recover_plan.recover(corpus, **kwargs, check_only=False)
    assert summary["status"] == "accepted" and summary["version"] == original.terminal.version + 1


def test_lost_commit_race_records_a_refusal(release, tmp_path, monkeypatch):
    corpus, original, kwargs, run_dir = _recovery(release, tmp_path, monkeypatch)

    def lose(*a, **kw):
        _advance(corpus)
        raise ConcurrentSpecError("a competing write extended the terminal Spec")
    monkeypatch.setattr(recover_plan, "commit_staged_spec", lose)
    with pytest.raises(ConcurrentSpecError, match="competing write"):
        recover_plan.recover(corpus, **kwargs, check_only=False)
    assert corpus.latest_spec().version == original.terminal.version + 1
    result = json.loads((run_dir / "result.json").read_bytes())
    assert result["status"] == "rejected" and result["cost_usd"] == 0
    with pytest.raises(ValueError, match="already ended in refusal"):
        recover_plan.recover(corpus, **kwargs, check_only=False)


def test_spec_read_failure_at_the_terminal_version_keeps_the_receipt(release, tmp_path, monkeypatch):
    # Assay raises ConcurrentSpecError for failed Spec reads too, with no
    # competing writer; while the terminal version is current that spends nothing.
    corpus, original, kwargs, run_dir = _recovery(release, tmp_path, monkeypatch)
    real_commit = recover_plan.commit_staged_spec
    failures = [ConcurrentSpecError("spec manifest cannot be opened safely: v2.json (Too many open files)")]

    def fail_once(*a, **kw):
        if failures:
            raise failures.pop()
        return real_commit(*a, **kw)
    monkeypatch.setattr(recover_plan, "commit_staged_spec", fail_once)
    with pytest.raises(ConcurrentSpecError, match="cannot be opened safely"):
        recover_plan.recover(corpus, **kwargs, check_only=False)
    assert not (run_dir / "summary.json").exists() and not (run_dir / "result.json").exists()
    assert json.loads((run_dir / "run_manifest.json").read_bytes())["state"] == "running"
    assert corpus.latest_spec() == original.terminal
    assert recover_plan.recover(corpus, **kwargs, check_only=True)["status"] == "eligible"
    summary = recover_plan.recover(corpus, **kwargs, check_only=False)
    assert summary["status"] == "accepted" and summary["version"] == original.terminal.version + 1


class _Stopped(BaseException):
    """The process stops; nothing in the command handles it."""


def _stop_once(monkeypatch, name):
    real = getattr(recover_plan, name)

    def stop(*a, **kw):
        monkeypatch.setattr(recover_plan, name, real)
        raise _Stopped(name)
    monkeypatch.setattr(recover_plan, name, stop)


def _advance(corpus):
    corpus.commit_lifecycle_event(lambda version: LifecycleEvent(
        kind="test_later_writer", reason="a build on the released plan", affected_versions=(version,),
        execution=exec_ctx_now("test")))


@pytest.mark.parametrize("stop_in", ["finalize_run", "_settle_result", "_complete"])
def test_own_release_superseded_before_settlement_is_recorded_as_accepted(
        release, tmp_path, monkeypatch, stop_in):
    corpus, original, kwargs, run_dir = _recovery(release, tmp_path, monkeypatch)
    _stop_once(monkeypatch, stop_in)
    with pytest.raises(_Stopped):
        recover_plan.recover(corpus, **kwargs, check_only=False)
    assert (run_dir / "summary.json").exists() == (stop_in != "_complete")
    # Stopping in finalize_run leaves result.json without an outcome.
    assert (run_dir / "result.json").exists() == (stop_in == "finalize_run")
    assert not (run_dir / "outcome.json").exists()
    assert json.loads((run_dir / "run_manifest.json").read_bytes())["state"] == "running"
    released = corpus.latest_spec()
    assert released.version == original.terminal.version + 1
    _advance(corpus)
    for _ in range(2):
        with pytest.raises(ValueError, match="superseded"):
            recover_plan.recover(corpus, **kwargs, check_only=False)
        summary = json.loads((run_dir / "summary.json").read_bytes())
        assert summary["status"] == "accepted" and summary["version"] == released.version
        assert summary["accepted_spec_sha256"] == hash_record(released) and summary["cost_usd"] == 0
        result = json.loads((run_dir / "result.json").read_bytes())
        assert result["status"] == "accepted" and result["cost_usd"] == 0
        outcome = json.loads((run_dir / "outcome.json").read_bytes())
        assert (outcome["terminal_class"], outcome["cost_usd"], outcome["spec_version"]) == (
            "succeeded", 0, released.version)
        assert json.loads((run_dir / "run_manifest.json").read_bytes())["state"] == "terminal"
    with pytest.raises(ValueError, match="superseded"):
        recover_plan.recover(corpus, **kwargs, check_only=True)


def test_other_receipts_release_is_recorded_as_refusal(release, tmp_path, monkeypatch):
    corpus, original, kwargs, run_dir = _recovery(release, tmp_path, monkeypatch)
    calls = []

    def stop_in_guard(*a):
        calls.append(True)
        if len(calls) == 2:
            raise _Stopped("guard")
        return original
    monkeypatch.setattr(recover_plan, "original_plan", stop_in_guard)
    with pytest.raises(_Stopped):
        recover_plan.recover(corpus, **kwargs, check_only=False)
    assert json.loads((run_dir / "run_manifest.json").read_bytes())["state"] == "running"
    other = release(replace(_receipt(), terminal_spec_sha256=hash_record(original.terminal)[7:],
                            recovery_work_item="competing-work"))
    winner = recover_plan._publish(*other, guard=lambda: None)
    monkeypatch.setattr(recover_plan, "original_plan", lambda *a: original)
    with pytest.raises(ValueError, match="another receipt or run"):
        recover_plan.recover(corpus, **kwargs, check_only=False)
    summary = json.loads((run_dir / "summary.json").read_bytes())
    assert summary["status"] == "rejected" and summary["version"] == winner.version
    assert json.loads((run_dir / "outcome.json").read_bytes())["terminal_class"] == "permanent_failure"
    assert corpus.latest_spec() == winner


# The real evaluation, kept before any test replaces it.
real_evaluate = recover_plan._evaluate


def test_candidate_failing_a_deterministic_gate_is_not_published(release, tmp_path, monkeypatch):
    corpus, original, kwargs, run_dir = _recovery(release, tmp_path, monkeypatch)
    monkeypatch.setattr(recover_plan, "_evaluate", real_evaluate)
    validation = validate(original.reviewed, ruleset=ValidationRuleset(name="fixture", rule_ids=()))
    judge = replace(validation, kind="judge", decision="pass", cost_usd=0.0)
    monkeypatch.setattr(recover_plan, "verify_retained_reviews", lambda *a, **kw: judge)
    with pytest.raises(ValueError, match="candidate failed the pre-review gate"):
        recover_plan.recover(corpus, **kwargs, check_only=False)
    assert corpus.latest_spec() == original.terminal and not run_dir.exists()
