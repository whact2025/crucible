# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Authenticate one receipt and the immutable original fixed-candidate plan run."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from dataclasses import dataclass, replace
from decimal import Decimal
from pathlib import Path

import assay
from assay.canonical import hash_record
from assay.corpus.store import Corpus
from assay.primitives.plan import _serialize_tier_dag
from assay.types.artifacts import LifecycleEvent
from assay.types.spec import Spec
from assay import TierDAG

from crucible.common.authority_io import read_exact_regular

from . import plan
from ._mutation_journal import _git_argv, _reject_git_redirect_env, _sanitized_git_env
from ._outcome import workspace_state_digest


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def exact_json(path: Path, *, maximum: int = 1048576) -> tuple[bytes, dict]:
    raw, _ = read_exact_regular(path.absolute(), maximum=maximum, allow_empty=False)
    value = json.loads(raw, object_pairs_hook=plan._strict_json_object)
    require(type(value) is dict, f"expected JSON object in {path.name}")
    return raw, value


@dataclass(frozen=True)
class Receipt:
    schema_version: str
    approved_by: str
    mandate: str
    request_id: str
    recovery_work_item: str
    source_run: str
    reviewed_spec_sha256: str
    terminal_spec_sha256: str
    terminal_records_sha256: str
    raw_candidate_sha256: str
    canonical_candidate_sha256: str
    tier_dag_sha256: str
    product_commit: str
    crucible_commit: str
    assay_commit: str
    requested_usd: str
    accepted_actual_usd: str
    max_new_usd: str

    @classmethod
    def load(cls, path: Path, expected: str) -> tuple[bytes, Receipt]:
        raw, data = exact_json(path, maximum=16384)
        require(sha256(raw) == expected, "authorization differs from trusted receipt digest")
        receipt = cls(**data)
        require(all(type(v) is str and 0 < len(v) <= 256 for v in data.values()),
                "receipt fields must be nonempty bounded strings")
        require(receipt.schema_version == "crucible.plan-budget-recovery-authorization.v1",
                "unsupported authorization")
        for key, value in data.items():
            if key.endswith("_sha256") or key == "request_id":
                require(re.fullmatch("[0-9a-f]{64}", value), f"invalid {key}")
            if key.endswith("_commit"):
                require(re.fullmatch("[0-9a-f]{40}", value), f"invalid {key}")
            if key.endswith("_usd"):
                # The accepted charge restates the recorded float total exactly as
                # Python writes it, which can need up to 17 fractional digits.
                digits = 17 if key == "accepted_actual_usd" else 6
                require(re.fullmatch(r"(0|[1-9][0-9]{0,8})(\.[0-9]{1,%d})?" % digits, value),
                        f"invalid {key} amount")
        require(re.fullmatch("sha256:[0-9a-f]{64}", receipt.mandate), "invalid mandate")
        require(re.fullmatch("[0-9]{8}T[0-9]{6}Z_plan_[0-9a-f]{8}", receipt.source_run),
                "invalid native source run identifier")
        require(Decimal(receipt.accepted_actual_usd) > Decimal(receipt.requested_usd) > 0
                and Decimal(receipt.max_new_usd) == 0, "expected a paid overrun and zero new spend")
        return raw, receipt


@dataclass(frozen=True)
class OriginalPlan:
    reviewed: Spec
    terminal: Spec
    candidate: TierDAG
    product: Path
    workspace: Path
    source_run: Path
    workspace_digest: str


def _git(root: Path, *args: str) -> str:
    _reject_git_redirect_env()
    return subprocess.run(_git_argv(*args), cwd=root, env=_sanitized_git_env(),
                          capture_output=True, text=True, check=True, timeout=30).stdout.strip()


def verify_source(receipt: Receipt, product: Path, state_digest: str) -> None:
    """Use only installed trusted code, requiring historical review semantics and a clean product."""
    crucible = Path(__file__).resolve().parents[1]
    assay_root = Path(assay.__file__).resolve().parents[2]
    for name, root, commit in (("product", product, receipt.product_commit),
                               ("Assay", assay_root, receipt.assay_commit),
                               ("Crucible", crucible, receipt.crucible_commit)):
        require(Path(_git(root, "rev-parse", "--show-toplevel")).resolve() == root,
                f"expected an independent {name} source checkout")
        require(not _git(root, "status", "--porcelain=v1", "--untracked-files=all"),
                f"{name} working tree is dirty")
        if name != "Crucible":
            require(_git(root, "rev-parse", "HEAD") == commit, f"{name} revision differs")
        else:
            _git(root, "merge-base", "--is-ancestor", commit, "HEAD")
            # The checked-out trusted recovery implementation may be newer. All other
            # executable production files, registered rules, rubrics and locks must match.
            different = _git(root, "diff", "--name-only", "--no-renames", commit, "HEAD")
            additions = {"workflows/recover_plan.py", "workflows/_plan_budget_receipt.py",
                         "workflows/_retained_plan_review.py"}
            require(all(p in additions or p.startswith(("tests/", "docs/"))
                        for p in different.splitlines()), "historical Crucible runtime differs")
    require(workspace_state_digest(product) == state_digest, "historical product state differs")


def original_plan(corpus: Corpus, receipt: Receipt, cwd: Path) -> OriginalPlan:
    source = corpus.spec_dir / "runs" / receipt.source_run
    names = ("run_manifest", "summary", "result", "outcome")
    records = {name: exact_json(source / (name + ".json")) for name in names}
    file_hashes = {name + ".json": sha256(raw) for name, (raw, _) in records.items()}
    joined = json.dumps(file_hashes, sort_keys=True, separators=(",", ":")).encode()
    require(sha256(joined) == receipt.terminal_records_sha256, "terminal record digest mismatch")
    manifest, summary, result, outcome = (records[k][1] for k in names)
    require(manifest["schema_version"] == "crucible.run-manifest.v1" and manifest["state"] == "terminal"
            and outcome["schema_version"] == "crucible.workflow-outcome.v1", "invalid native terminal")
    for record in (manifest, outcome):
        require(record["workflow"] == "plan" and record["run_id"] == receipt.source_run
                and record["terminal_class"] == record["detail_status"] == "budget_exhausted",
                "original plan did not end at the budget gate")
    require(result["status"] == summary["status"] == "budget_exhausted"
            and result["error_kind"] is None and outcome["error_kind"] is None,
            "unexpected original terminal error")
    for key, value in {
        "decision": "inconclusive", "final_critic_decision": "pass",
        "final_judge_decision": "inconclusive", "planner_calls": 0, "critic_adjudications": 1,
        "judge_adjudications": 1, "candidate_source_mode": "operator_file", "tier_dag": None,
        "validate_attempts": [], "pricing_evidence_complete": True, "cost_usd_is_lower_bound": False,
    }.items():
        require(type(summary[key]) is type(value) and summary[key] == value,
                f"original review ineligible: {key}")
    require(summary["execution_completeness"] == dict.fromkeys(
        ("cost_complete", "terminal_complete", "token_usage_complete", "trace_complete"), True),
        "incomplete original execution")
    for cost in (summary["usage"]["cost_usd"], result["cost_usd"], outcome["cost_usd"]):
        # Only a finite JSON number is a recorded charge; anything else is refused
        # before the exact decimal comparison.
        require(type(cost) in (int, float) and math.isfinite(cost), "invalid original charge")
        require(Decimal(str(cost)) == Decimal(receipt.accepted_actual_usd), "original charge mismatch")

    provenance = manifest["provenance"]
    for role, commit in (("crucible", receipt.crucible_commit), ("assay", receipt.assay_commit),
                         ("workspace", receipt.product_commit)):
        info = provenance["source"][role]
        require(info["commit"] == commit and info["dirty"] is False,
                f"missing original clean {role} revision")
    workspace_info = provenance["source"]["workspace"]
    require(workspace_info["binding"] == "explicit" and workspace_info["identity_complete"] is True
            and workspace_info["workspace_state_complete"] is True, "incomplete product source")
    inputs = provenance["inputs"]
    reviewed, reviewed_ref = corpus.get_spec_with_digest(inputs["spec_version"])
    terminal, terminal_ref = corpus.get_spec_with_digest(reviewed.version + 1)
    require(reviewed_ref == inputs["spec"] == "sha256:" + receipt.reviewed_spec_sha256
            and reviewed_ref == hash_record(reviewed) == terminal.parent
            and inputs["spec_root"] == reviewed.root and reviewed.tier_dag is None,
            "reviewed goal or parent mismatch")
    require(terminal_ref == hash_record(terminal) == "sha256:" + receipt.terminal_spec_sha256
            and terminal.version == summary["version"] == outcome["spec_version"], "terminal Spec mismatch")
    require(reviewed.project_context.base_commit == receipt.product_commit, "goal product differs")
    new_verdicts = terminal.verdict_refs[len(reviewed.verdict_refs):]
    new_events = terminal.lifecycle_event_refs[len(reviewed.lifecycle_event_refs):]
    require(len(new_verdicts) == len(new_events) == 2 and reviewed.with_appended_refs(
        verdict_refs=new_verdicts, lifecycle_event_refs=new_events) == terminal,
        "terminal Spec contains unrelated changes")
    raw_ref = "sha256:" + receipt.raw_candidate_sha256
    canonical_ref = "sha256:" + receipt.canonical_candidate_sha256
    require(summary["candidate_ref"] == summary["canonical_candidate_ref"] == canonical_ref
            and summary["raw_candidate_ref"] == summary["raw_candidate_sha256"] == raw_ref
            and set(outcome["refs"]) == {raw_ref, canonical_ref}, "candidate references differ")
    def candidate_bytes(ref):
        return corpus.get_artifact_bounded(ref, max_bytes=plan._MAX_REVIEW_CANDIDATE_BYTES)
    candidate = plan._decode_review_candidate(candidate_bytes(raw_ref))
    transform = plan._compose_plan_candidate_transform(reviewed, None)
    if transform is not None:
        candidate = transform(candidate)
    require(_serialize_tier_dag(candidate) == candidate_bytes(canonical_ref)
            and hash_record(candidate) == summary["canonical_tier_dag_digest"] == "sha256:" + receipt.tier_dag_sha256,
            "candidate differs after native policy projection")
    original_stop, binding = (corpus.get_record(ref, as_type=LifecycleEvent) for ref in new_events)
    expected_binding = plan._candidate_source_event_factory(
        base_spec=reviewed, raw_candidate_ref=raw_ref, canonical_candidate=candidate,
        canonical_candidate_ref=canonical_ref, decision="inconclusive", status="budget_exhausted",
    )(terminal.version)
    require(binding == replace(expected_binding, execution=binding.execution)
            and original_stop.kind == "plan_inconclusive"
            and original_stop.affected_versions == (terminal.version,)
            and original_stop.reason == "judge review exhausted the cumulative planning budget "
                                        "during review execution (backend_budget_exhausted)",
            "original fixed-candidate lifecycle mismatch")
    workspace, product = plan._resolve_project_root(cwd, reviewed.project_context.submodule_path)
    verify_source(receipt, product, workspace_info["workspace_state_sha256"])
    return OriginalPlan(reviewed, terminal, candidate, product, workspace, source,
                        workspace_info["workspace_state_sha256"])
