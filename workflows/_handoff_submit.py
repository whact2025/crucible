# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Single-flight, strict local submission. Call from a dedicated client process."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sys

from assay import Implementation
from assay.corpus.store import Corpus
from assay.primitives.implement import capture_workspace_delta

from crucible.common.authority_io import _open_exact_directory, read_exact_regular_at

from . import _outcome
from ._args import add_spec_arg
from ._directive_table import authored_pair
from ._handoff_receipt import HandoffReceipt, read_handoff
from ._handoff_requests import RequestConflict, RequestUncertain, claim_request
from ._handoff_scope import require_strict_scope
from ._mutation_journal import workspace_mutation_lock


def _ref(*parts: str) -> str:
    return "sha256:" + sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def candidate_reference(base: str, patch: bytes) -> str:
    return _ref("crucible.candidate.v1", base, sha256(patch).hexdigest())


@dataclass(slots=True)
class Submission:
    fingerprint: str
    expected_spec_ref: str
    candidate_ref: str
    run_id: str | None = None

    def check_input(self, corpus: Corpus, spec, base: str, patch: bytes) -> None:
        if (
            spec.project_context.base_commit != base
            or candidate_reference(base, patch) != self.candidate_ref
            or corpus.get_spec_with_digest(spec.version)[1] != self.expected_spec_ref
            or corpus.latest_spec() != spec
        ):
            raise RequestConflict("The submitted Spec, checkout base or patch changed.")


def _unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise RequestUncertain("Ambiguous terminal evidence.")
    return result


def _terminal(corpus: Corpus, run_id: str, request: Submission, cwd: Path) -> tuple[dict, int, str]:
    """Bind the committed outcome and all three supporting records to this request."""
    if not isinstance(run_id, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", run_id):
        raise RequestUncertain("Invalid run identity.")
    fd = _open_exact_directory(corpus.spec_dir / "runs" / run_id)
    try:
        files = [
            read_exact_regular_at(fd, name, maximum=4 * 1024 * 1024)[0]
            for name in ("run_manifest.json", "result.json", "summary.json", "outcome.json")
        ]
    finally:
        os.close(fd)
    manifest, result, summary, raw = (
        json.loads(data, object_pairs_hook=_unique_fields) for data in files
    )
    outcome = _outcome.WorkflowOutcome.from_mapping(raw)
    ref, = outcome.implementation_refs
    row, = summary["targets"]
    parent, parent_ref = corpus.get_spec_with_digest(outcome.spec_version - 1)
    # The invoking client's ambient directory may differ on replay. Bind the
    # explicit target recorded at run start to the locked checkout instead.
    workspace = manifest["provenance"]["source"]["workspace"]
    current, _ = _outcome._target_workspace_provenance(cwd)
    if (
        workspace["binding"] != "explicit" or workspace["identity_complete"] is not True
        or workspace["workspace_state_complete"] is not True
        or workspace["root"] != str(cwd) or workspace["git_root"] != str(cwd)
        or workspace["commit"] != parent.project_context.base_commit
        or workspace != current
    ):
        raise RequestUncertain("The run does not confirm the submitted checkout.")
    inputs = manifest["provenance"]["inputs"]
    expected = _outcome._spec_input_identities(parent)
    duration = result["duration_s"]
    if (
        parent_ref != request.expected_spec_ref
        or any(inputs[key] != value for key, value in expected.items())
        or type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0
        or result["error_message"] is not None or outcome.error_message is not None
        or manifest["parent_run_dir"] is not None
        or summary["accounting_debt"] is not False or summary["accounting_debt_by_gate"]
        or summary["cost_usd_is_lower_bound"] is not False or summary["out_of_scope_changes"]
        or summary["candidate_landing_blockers"] or summary["verification_landing_blockers"]
        or summary["concurrent_structure_error"] is not None
    ):
        raise RequestUncertain("The run inputs or settlement are inconsistent.")
    if (
        manifest["schema_version"] != _outcome._MANIFEST_SCHEMA
        or manifest["state"] != "terminal"
        or manifest["workflow"] != "handoff" or outcome.workflow != "handoff"
        or manifest["run_id"] != run_id or outcome.run_id != run_id
        or manifest.get("parent_run_id") or outcome.parent_run_id
        or manifest.get("operation_id") or outcome.operation_id
        or manifest["completed_at"] != outcome.completed_at
        or manifest["terminal_class"] != "succeeded"
        or outcome.terminal_class is not _outcome.TerminalClass.SUCCEEDED
        or any(status != "complete" for status in (
            manifest["detail_status"], result["status"], summary["status"], outcome.detail_status,
        ))
        or result["error_kind"] is not None or outcome.error_kind is not None
        or outcome.cost_usd != 0 or result["cost_usd"] != 0 or summary["cost_usd"] != 0
        or summary["landed"] is not False or summary["strict_scope"] is not True
        or summary["gates"] or summary["request_ref"] != request.fingerprint
        or len(outcome.refs) != 2 or set(outcome.refs) != {ref, request.fingerprint}
        or summary["implementation_refs"] != [ref]
        or row["implementation_ref"] != ref or row["action"] != "recorded"
        or row["classification"] != "success"
        or summary["spec_version"] != outcome.spec_version
    ):
        raise RequestUncertain("A complete, bound handoff terminal is required.")
    return row, outcome.spec_version, _ref(*(sha256(data).hexdigest() for data in files))


def _confirm(root: Path, cwd: Path, slice_id: str, request: Submission, claim) -> HandoffReceipt:
    from .handoff import _mutation_journal_inventory

    corpus = Corpus(root)
    with workspace_mutation_lock(cwd) as authority:
        if _mutation_journal_inventory(corpus, cwd):
            raise RequestUncertain("Resolve retained workspace journals before submission.")
        run_id = claim.result["run_id"] if claim.result is not None else request.run_id
        row, version, terminal = _terminal(corpus, run_id, request, cwd)
        ref = row["implementation_ref"]
        receipt = read_handoff(spec_dir=root, slice_id=slice_id, implementation_ref=ref)
        spec, digest = corpus.get_spec_with_digest(version)
        if (
            row["slice"] != receipt.slice_id or row["tier"] != receipt.tier_id
            or row["verify"] != "success" or row["out_of_scope_changes"]
            or row["verification_evidence_ref"] != receipt.verification_evidence_ref
            or row["diff_ref"] != receipt.diff_ref
            or receipt.spec_version != version or receipt.spec_digest != digest
            or spec.parent != request.expected_spec_ref or receipt.verification != "passed"
        ):
            raise RequestUncertain("The current Spec does not confirm this request.")
        impl = corpus.get_record(ref, as_type=Implementation)
        note = json.loads(corpus.get_artifact_bounded(impl.transcript_ref, max_bytes=64 * 1024))
        if (
            note["request_ref"] != request.fingerprint or note["strict_scope"] is not True
            or note["slice"] != slice_id or note["tier"] != receipt.tier_id
            or note["mode"] != "handoff"
        ):
            raise RequestUncertain("This implementation belongs to a different request.")
        _, work = authored_pair(spec, slice_id)
        scope = tuple(work.directive.files_in_scope) + tuple(work.directive.creates_paths)
        live = capture_workspace_delta(cwd=str(cwd), path_scope=scope)
        require_strict_scope(authority.root, authority.root_descriptor, scope, live)
        if (
            row["files_modified"] != list(live[1]) or row["diff_bytes"] != len(live[0])
            or live[2] != impl.base_commit or tuple(impl.files_modified) != live[1]
            or candidate_reference(live[2], live[0]) != request.candidate_ref
            or "sha256:" + sha256(live[0]).hexdigest() != receipt.diff_ref
            or corpus.latest_spec() != spec
        ):
            raise RequestConflict("The submitted candidate is no longer current.")
        record = {"run_id": run_id, "terminal": terminal, "receipt": receipt.to_mapping()}
        if claim.result is None:
            claim.complete(record)
        elif claim.result != record:
            raise RequestUncertain("The original result no longer matches.")
        return receipt


def submit_handoff(
    *, spec_dir: Path, cwd: Path, slice_id: str, request_id: str,
    expected_spec_ref: str, candidate_ref: str,
) -> HandoffReceipt:
    """Submit one pinned strict patch in a host-authorized, dedicated local process.

    Reuse the original arguments on retry. A conflict or uncertain result
    requires inspection. Never automatically retry with a different ID.
    """
    from .handoff import _capture

    if (
        not all(isinstance(item, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", item)
                for item in (expected_spec_ref, candidate_ref))
        or not isinstance(slice_id, str) or not slice_id or not isinstance(request_id, str)
    ):
        raise RequestConflict("Use one slice and the exact references from a strict preview.")
    root, checkout = Path(spec_dir).absolute(), Path(cwd).absolute()
    if root != root.resolve() or checkout != checkout.resolve() or root.is_relative_to(checkout):
        raise RequestConflict("Use canonical paths and keep the Corpus outside the checkout.")
    fingerprint = _ref(
        "crucible.strict-submission.v1", request_id, str(root), str(checkout),
        slice_id, expected_spec_ref, candidate_ref,
    )
    request = Submission(fingerprint, expected_spec_ref, candidate_ref)
    with claim_request(root, request_id, fingerprint) as claim:
        try:
            if claim.result is None:
                code = _capture([
                    "--strict-scope", f"--spec={root}", f"--cwd={checkout}", f"--slice={slice_id}",
                ], request)
                if code:
                    raise RequestUncertain("Handoff did not complete. Inspect the retained run.")
            return _confirm(root, checkout, slice_id, request, claim)
        except (RequestConflict, RequestUncertain):
            raise
        except (Exception, SystemExit):
            # A failed dispatch, cleanup or publication can leave work attached.
            # Keep the reservation and avoid forwarding paths or raw gate output.
            raise RequestUncertain("Cannot confirm this handoff. Inspect the retained run.") from None


def submit_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="crucible handoff submit", allow_abbrev=False)
    add_spec_arg(parser)
    parser.add_argument("--cwd", required=True, type=Path, help="trusted Git checkout")
    parser.add_argument("--slice", required=True, help="one slice from the strict preview")
    parser.add_argument("--request-id", required=True, help="stable ID for this request and retries")
    parser.add_argument("--expected-spec-ref", required=True, help="preview target spec_ref")
    parser.add_argument("--candidate-ref", required=True, help="preview target candidate_ref")
    args = parser.parse_args(argv)
    try:
        result = submit_handoff(
            spec_dir=args.spec, cwd=args.cwd, slice_id=args.slice, request_id=args.request_id,
            expected_spec_ref=args.expected_spec_ref, candidate_ref=args.candidate_ref,
        )
    except (RequestConflict, RequestUncertain) as exc:
        print(str(exc), file=sys.stderr)
        return 1
    print(json.dumps(result.to_mapping(), sort_keys=True))
    return 0
