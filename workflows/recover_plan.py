# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Recover one complete retained fixed-candidate review after a post-call budget stop."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
from dataclasses import replace
from decimal import Decimal
from pathlib import Path

from assay import LifecycleEvent, RuleContext, ValidationRuleset, Verdict
from assay.canonical import hash_record
from assay.corpus.runs import RunResult
from assay.corpus.store import Corpus
from assay.primitives.validate import validate

from crucible import rubrics, rules

from ._atomic_persistence import commit_staged_spec
from ._outcome import TerminalClass, begin_run, finalize_run
from ._plan_budget_receipt import OriginalPlan, Receipt, exact_json, original_plan, require, sha256
from ._plan_provenance import accepted_plan_contract_state, bind_plan_contract, plan_contract_fingerprint
from ._plan_validation import build_pre_review_candidate_validator
from ._retained_plan_review import verify_retained_reviews
from ._run import exec_ctx_now


def _evaluate(corpus: Corpus, original: OriginalPlan, receipt: Receipt):
    critic_ref, judge_ref = original.terminal.verdict_refs[-2:]
    judge = verify_retained_reviews(
        corpus, base_spec=original.reviewed, candidate=original.candidate,
        critic_ref=critic_ref, judge_ref=judge_ref, product=original.product,
        source_run=original.source_run, requested_usd=Decimal(receipt.requested_usd),
        accepted_actual_usd=Decimal(receipt.accepted_actual_usd),
    )
    require(judge.decision == "pass" and judge.cost_usd == 0,
            "retained judge did not strictly accept the candidate at zero additional cost")
    preflight = build_pre_review_candidate_validator(spec=original.reviewed, project_root=original.product)
    require(not preflight(original.candidate), "candidate failed the pre-review gate")
    draft = original.terminal.with_appended_refs(tier_dag=original.candidate)
    validation = validate(draft, ruleset=ValidationRuleset(name="plan_gate", rule_ids=rules.available()),
                          ctx=RuleContext(workspace_root=original.workspace,
                                          submodule_path=original.reviewed.project_context.submodule_path))
    require(validation.passed, "candidate failed the final plan gate")
    fingerprint = plan_contract_fingerprint(
        original.reviewed, critic_rubric=rubrics.load("plan_critic"), judge_rubric=rubrics.load("plan_judge"),
        candidate_transform=None, cwd=original.product,
    )
    return judge, validation, fingerprint


def _reason(receipt: Receipt, auth_ref: str, run_id: str) -> str:
    return "retained plan review recovery: " + json.dumps({
        "authorization_ref": auth_ref, "mandate": receipt.mandate, "original_run": receipt.source_run,
        "recovery_run": run_id, "terminal_spec_sha256": receipt.terminal_spec_sha256,
    }, sort_keys=True, separators=(",", ":"))


def _fresh(corpus, child, fingerprint):
    state = accepted_plan_contract_state(corpus, child, expected_fingerprint=fingerprint)
    require(state.status == "fresh", f"accepted plan is unavailable to the build reader: {state.reason}")


def _current_version(latest, terminal):
    require(latest is not None and latest.version in (terminal.version, terminal.version + 1),
            "terminal Spec or its recovered plan has been superseded")


def _verified_child(corpus, original, child, reason, judge, validation, fingerprint, run_id):
    base = original.terminal
    appended_events = child.lifecycle_event_refs[len(base.lifecycle_event_refs):]
    appended_verdicts = child.verdict_refs[len(base.verdict_refs):]
    require(len(appended_events) == len(appended_verdicts) == 2 and
            base.with_appended_refs(tier_dag=original.candidate, lifecycle_event_refs=appended_events,
                                    verdict_refs=appended_verdicts) == child,
            "another operation already consumed the terminal Spec")
    event = corpus.get_record(appended_events[0], as_type=LifecycleEvent)
    require(event.kind == "planned" and event.reason == reason and event.affected_versions == (child.version,)
            and event.execution is not None and event.execution.recipe == "recover_plan"
            and event.execution.run_id == run_id, "existing plan belongs to another receipt or run")
    existing_judge, existing_validation = (corpus.get_record(ref, as_type=Verdict) for ref in appended_verdicts)
    require(replace(judge, execution=event.execution) == existing_judge
            and validation == existing_validation, "persisted recovery verdicts do not reproduce")
    _fresh(corpus, child, fingerprint)


def _current_release(corpus, current, original, reason):
    """A durable release still awaiting settlement must remain resumable."""
    base = original.terminal
    if current is None or current.version != base.version + 1 or current.parent != hash_record(base):
        return False
    added = current.lifecycle_event_refs[len(base.lifecycle_event_refs):]
    if not added:
        return False
    event = corpus.get_record(added[0], as_type=LifecycleEvent)
    return event.kind == "planned" and event.reason == reason


def _publish(corpus, original, receipt, raw, auth_ref, handle, judge, validation, fingerprint, guard):
    """The Corpus exact-base transaction is the only release of build authority."""
    base = original.terminal
    run_id = handle.run_dir.name
    reason = _reason(receipt, auth_ref, run_id)
    latest = corpus.latest_spec()
    _current_version(latest, base)
    if latest.version == base.version:
        require(hash_record(latest) == hash_record(base), "terminal Spec was replaced")
        stored_auth = corpus.put_artifact(raw, kind="plan_recovery_authorizations")
        require(stored_auth == auth_ref, "unexpected stored receipt digest")
        planned = LifecycleEvent(kind="planned", reason=reason, affected_versions=(base.version + 1,),
                                 execution=exec_ctx_now("recover_plan", run_id))
        judge = replace(judge, execution=planned.execution)
        verdict_refs = tuple(corpus.put_record(v, kind="verdicts") for v in (judge, validation))
        event_ref = corpus.put_record(planned, kind="lifecycle_events")
        draft = base.with_appended_refs(tier_dag=original.candidate, verdict_refs=verdict_refs,
                                        lifecycle_event_refs=(event_ref,))
        draft = bind_plan_contract(corpus, draft, fingerprint=fingerprint)
        _fresh(corpus, draft, fingerprint)
        child = commit_staged_spec(corpus, base=base, staged=draft, structural_fields=("tier_dag",),
                                   require_exact_base=True, publication_guard=guard)
    else:
        child, _ = corpus.get_spec_with_digest(base.version + 1)
        guard()
    _verified_child(corpus, original, child, reason, judge, validation, fingerprint, run_id)
    require(corpus.get_artifact_bounded(auth_ref, max_bytes=16384) == raw, "persisted authorization differs")
    return child


def _settle_result(handle, *, status, version):
    if handle.finalized:
        old_result = exact_json(handle.run_dir / "result.json")[1]
        elapsed = old_result["duration_s"]
        require(type(elapsed) in (int, float) and math.isfinite(elapsed) and elapsed >= 0,
                "invalid recorded recovery duration")
        handle.finalize(RunResult(status=status, cost_usd=0, duration_s=elapsed))
    else:
        handle.finalize_elapsed(RunResult(status=status, cost_usd=0))
    return finalize_run(handle.run_dir, spec_version=version)


def _refuse(handle, *, receipt, auth_ref, version, reason):
    """A lost release race is a completed zero-cost operation, eligible for transfer."""
    summary_file = handle.run_dir / "summary.json"
    if summary_file.exists():
        summary = exact_json(summary_file)[1]
        require(summary["status"] == "rejected" and summary["authorization_ref"] == auth_ref
                and summary["source_run"] == receipt.source_run and summary["cost_usd"] == 0,
                "conflicting recovery summary")
        version = summary["version"]
    else:
        handle.write_summary({"status": "rejected", "workflow": "recover_plan", "version": version,
                              "reason": reason, "source_run": receipt.source_run,
                              "authorization_ref": auth_ref, "cost_usd": 0, "provider_calls": 0})
    _settle_result(handle, status="rejected", version=version)


def _complete(handle, original, receipt, child, authorization_ref):
    summary = {
        "schema_version": "crucible.retained-plan-recovery.v1",
        "workflow": "recover_plan", "status": "accepted", "decision": "accepted", "version": child.version,
        "recovery_run": handle.run_dir.name, "source_run": receipt.source_run, "original_status": "budget_exhausted",
        "approved_by": receipt.approved_by, "mandate": receipt.mandate,
        "request_id": receipt.request_id, "recovery_work_item": receipt.recovery_work_item,
        "terminal_spec_sha256": receipt.terminal_spec_sha256, "accepted_spec_sha256": hash_record(child),
        "authorization_ref": authorization_ref, "original_requested_usd": receipt.requested_usd,
        "original_incurred_usd": receipt.accepted_actual_usd, "cost_usd": 0, "provider_calls": 0,
        "raw_candidate_ref": "sha256:" + receipt.raw_candidate_sha256,
        "canonical_candidate_ref": "sha256:" + receipt.canonical_candidate_sha256,
        "tier_dag_digest": hash_record(child.tier_dag), "original_verdict_refs": list(original.terminal.verdict_refs[-2:]),
        "recovered_judge_ref": child.verdict_refs[-2], "validation_ref": child.verdict_refs[-1],
        "planned_event_ref": child.lifecycle_event_refs[-2], "contract_event_ref": child.lifecycle_event_refs[-1],
    }
    summary_file = handle.run_dir / "summary.json"
    if summary_file.exists() or handle.finalized:
        require(exact_json(summary_file)[1] == summary, "existing recovery summary disagrees")
    else:
        handle.write_summary(summary)
    outcome = _settle_result(handle, status="accepted", version=child.version)
    require(outcome.terminal_class == TerminalClass.SUCCEEDED and outcome.cost_usd == 0 and outcome.spec_version == child.version,
            "could not settle the zero-cost recovery outcome")
    return summary


def recover(corpus: Corpus, *, cwd: Path, authorization: Path, expected_sha256: str, check_only: bool):
    raw, receipt = Receipt.load(authorization, expected_sha256)
    original = original_plan(corpus, receipt, cwd)
    judge, validation, fingerprint = _evaluate(corpus, original, receipt)
    auth_ref = "sha256:" + expected_sha256
    def guard():
        require(Receipt.load(authorization, expected_sha256)[0] == raw, "receipt changed")
        require(original_plan(corpus, receipt, cwd) == original, "original authority changed")
    # A historical successor is evidence of a past release. Only a current
    # successor may authorize positive reporting or completion of a run.
    # Assay exposes creation through open_run but no read-only lookup by key.
    # Follow its idempotent run naming to distinguish an interrupted operation
    # requiring truthful settlement from a fresh stale request requiring no writes.
    run_id = "idempotent_recover_plan_" + sha256(("recover_plan\0" + expected_sha256).encode())[:24]
    run_path = corpus.spec_dir / "runs" / run_id
    if check_only or not run_path.exists():
        with corpus.locked_spec_authority() as latest:
            _current_version(latest, original.terminal)
            if latest.version > original.terminal.version:
                _verified_child(corpus, original, latest, _reason(receipt, auth_ref, run_id), judge,
                                validation, fingerprint, run_id)
                require(corpus.get_artifact_bounded(auth_ref, max_bytes=16384) == raw,
                        "persisted authorization differs")
            if check_only:
                summary_path = run_path / "summary.json"
                if summary_path.exists():
                    require(exact_json(summary_path)[1].get("status") != "rejected",
                            "this recovery operation already ended in refusal")
                return {"status": "eligible", "source_run": receipt.source_run, "authorization_ref": auth_ref,
                        "original_incurred_usd": receipt.accepted_actual_usd, "cost_usd": 0, "provider_calls": 0}
    handle = corpus.open_run("recover_plan", idempotency_key=expected_sha256)
    require(handle.run_dir.name == run_id, "runtime idempotency identity differs")
    # Serialize a single receipt's run files across workers and through restarts.
    # Other receipts compete for the same exact Spec predecessor via Corpus.commit.
    fd = os.open(handle.run_dir, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        manifest_path = handle.run_dir / "run_manifest.json"
        if manifest_path.exists():
            manifest = exact_json(manifest_path)[1]
            require(manifest["workflow"] == "recover_plan" and manifest["run_id"] == handle.run_dir.name
                    and manifest["provenance"]["inputs"]["spec"] == hash_record(original.terminal)
                    and manifest["state"] in ("running", "terminal"), "foreign recovery run manifest")
        else:
            require(not handle.finalized and not (handle.run_dir / "summary.json").exists(),
                    "recovery manifest missing from existing run")
            begin_run(handle.run_dir, workflow="recover_plan", spec=original.terminal,
                      provenance_root=original.product)
        summary_file = handle.run_dir / "summary.json"
        if summary_file.exists() and exact_json(summary_file)[1].get("status") == "rejected":
            _refuse(handle, receipt=receipt, auth_ref=auth_ref, version=None, reason=None)
            raise ValueError("this recovery operation already ended in refusal")
        try:
            child = _publish(corpus, original, receipt, raw, auth_ref, handle, judge, validation, fingerprint, guard)
            # A competing writer can commit between exact-parent publication and
            # run settlement. These file-only writes must observe the same child.
            with corpus.locked_spec_authority() as current:
                require(current == child, "recovered plan was superseded before settlement")
                return _complete(handle, original, receipt, child, auth_ref)
        except (ValueError, RuntimeError, KeyError, OSError, subprocess.SubprocessError) as exc:
            # A transient failure settles nothing: the same receipt resumes the run.
            if not isinstance(exc, (OSError, subprocess.SubprocessError)):
                with corpus.locked_spec_authority() as current:
                    _settle_failure(corpus, handle, original, receipt, auth_ref, current, exc,
                                    judge, validation, fingerprint)
            raise
    finally:
        os.close(fd)


def _own_past_release(corpus, original, reason, judge, validation, fingerprint, run_id):
    """Return the version after the original terminal if this run released it."""
    child, _ = corpus.get_spec_with_digest(original.terminal.version + 1)
    if not _current_release(corpus, child, original, reason):
        return None
    try:
        _verified_child(corpus, original, child, reason, judge, validation, fingerprint, run_id)
    except ValueError:
        return None
    return child


def _settle_failure(corpus, handle, original, receipt, auth_ref, current, exc, judge, validation, fingerprint):
    """Record an outcome only once the run's result can no longer change."""
    run_id = handle.run_dir.name
    reason = _reason(receipt, auth_ref, run_id)
    # result.json alone does not settle a run: the outcome and the terminal
    # manifest are written after it, so finish them when they are missing.
    if ((handle.run_dir / "outcome.json").exists()
            and exact_json(handle.run_dir / "run_manifest.json")[1].get("state") == "terminal"):
        return
    if _current_release(corpus, current, original, reason):
        return
    if current is None or current.version <= original.terminal.version:
        # The original terminal version is still current, so a retry can
        # publish. Assay also raises ConcurrentSpecError for failed Spec reads,
        # so no error type alone may spend the receipt.
        return
    # The Spec has moved on. If the next version is this run's own verified
    # release, the run was accepted for that version; otherwise it lost.
    child = _own_past_release(corpus, original, reason, judge, validation, fingerprint, run_id)
    if child is not None:
        _complete(handle, original, receipt, child, auth_ref)
        return
    _refuse(handle, receipt=receipt, auth_ref=auth_ref, version=current.version, reason=str(exc))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="crucible recover_plan", description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--cwd", type=Path, required=True, help="Clean, exact reviewed product workspace")
    parser.add_argument("--authorization", type=Path, required=True, help="Sponsor-bound single-run receipt")
    parser.add_argument("--authorization-sha256", required=True, help="Digest from trusted recovery dispatch")
    parser.add_argument("--check-only", action="store_true", help="Verify eligibility without publishing")
    args = parser.parse_args(argv)
    try:
        require(args.spec.is_dir(), "Spec directory does not exist")
        result = recover(Corpus(args.spec), cwd=args.cwd, authorization=args.authorization,
                         expected_sha256=args.authorization_sha256, check_only=args.check_only)
    except (ValueError, TypeError, KeyError, IndexError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        print(json.dumps({"status": "recovery_refused", "reason": str(exc)}), file=sys.stderr)
        return 1
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
