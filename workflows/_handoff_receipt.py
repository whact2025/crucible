# SPDX-FileCopyrightText: 2026 Syntonie
# SPDX-License-Identifier: LicenseRef-Proprietary

"""Inspect stored evidence for one direct, scoped handoff in a trusted Corpus."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys

from assay.corpus.store import ConcurrentSpecError, Corpus, _SUBDIRS

from . import _partition
from ._args import add_spec_arg
from ._directive_table import authored_pair
from ._gate_evidence import HANDOFF_VERIFICATION_ARTIFACT, load_verification_evidence
from ._reaper import _MAX_REAPER_DIFF_BYTES, _attached_implementation_history


class HandoffReceiptError(ValueError):
    """The requested direct handoff cannot be established from current records."""


@dataclass(frozen=True, slots=True)
class HandoffReceipt:
    """A projection of recorded evidence, with no authority over a live workspace."""

    spec_version: int
    spec_digest: str
    tier_id: str
    slice_id: str
    implementation_ref: str
    diff_ref: str
    verification_evidence_ref: str
    verification: str
    schema_version: str = field(default="crucible.handoff-receipt.v1", init=False)

    def to_mapping(self) -> dict[str, str | int]:
        return asdict(self)


def read_handoff(
    *, spec_dir: Path, slice_id: str, implementation_ref: str | None = None,
) -> HandoffReceipt:
    """Read the latest direct capture from an existing, host-authorized local store.

    Pin implementation_ref to the original summary to detect replacement.
    The caller controls access to the whole Corpus and its directory layout.
    """

    try:
        root = Path(spec_dir)
        # The Assay constructor initializes missing directories. Refuse an
        # incomplete layout before opening the caller's existing store.
        for path in (root, *(root / name for name in _SUBDIRS)):
            if path.is_symlink() or not path.is_dir():
                raise HandoffReceiptError("An existing complete Corpus is required.")
        corpus = Corpus(root)
        current = corpus.latest_spec()
        if current is None or current.tier_dag is None:
            raise HandoffReceiptError("No current plan is available.")
        spec, digest = corpus.get_spec_with_digest(current.version)
        tier, work = authored_pair(spec, slice_id)
        # A tolerant resume scan can skip a damaged newer record. An
        # inspection must never present the preceding pass in its place.
        _, history = _attached_implementation_history(corpus, spec)
        item = history[slice_id][-1]
        if implementation_ref is not None and item.ref != implementation_ref:
            raise HandoffReceiptError("This capture is no longer current.")

        impl = item.implementation
        execution = impl.execution
        recipe = execution.get("recipe") if isinstance(execution, dict) else execution.recipe
        if (
            recipe != "handoff"
            or impl.classification != "success"
            or not _partition._is_skip_worthy(impl.classification, work, impl)
            or impl.scope_escapes
            or not impl.files_modified
            or set(impl.artifacts or {}) != {"resume_identity", HANDOFF_VERIFICATION_ARTIFACT}
            or not _partition._identity_matches(corpus, spec, tier, work, impl)
        ):
            raise HandoffReceiptError("A current direct handoff with a scoped edit is required.")

        if not corpus.get_artifact_bounded(impl.diff_ref, max_bytes=_MAX_REAPER_DIFF_BYTES).strip():
            raise HandoffReceiptError("The recorded change is empty.")

        ref = str(impl.artifacts[HANDOFF_VERIFICATION_ARTIFACT])
        evidence = load_verification_evidence(corpus, ref)
        if (
            evidence.disposition not in {"passed", "waived", "unavailable"}
            or not _partition._verification_matches_handoff_authority(
                corpus, impl, spec=spec, tier_id=tier.tier_id, slice_id=slice_id,
                spec_execution_authority_hash=_partition.spec_execution_structure_hash(spec),
                require_gate=evidence.disposition == "passed",
            )
        ):
            raise HandoffReceiptError("Verification evidence is incomplete or inconsistent.")

        latest = corpus.latest_spec()
        if (
            latest is None or latest.version != spec.version
            or corpus.get_spec_with_digest(latest.version)[1] != digest
        ):
            raise HandoffReceiptError("The Spec changed during inspection.")
        return HandoffReceipt(
            spec_version=spec.version, spec_digest=str(digest), tier_id=tier.tier_id,
            slice_id=slice_id, implementation_ref=item.ref, diff_ref=str(impl.diff_ref),
            verification_evidence_ref=ref, verification=evidence.disposition,
        )
    except HandoffReceiptError:
        raise
    except (ConcurrentSpecError, OSError, LookupError, TypeError, ValueError, AttributeError):
        # Do not forward artifact paths, operator notes or decoder payloads.
        raise HandoffReceiptError("Handoff records are missing or unreadable.") from None


def inspect_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="crucible handoff inspect", allow_abbrev=False)
    add_spec_arg(parser)
    parser.add_argument("--slice", required=True, help="slice whose latest capture to inspect")
    parser.add_argument("--implementation-ref", help="require this exact current record")
    args = parser.parse_args(argv)
    try:
        receipt = read_handoff(
            spec_dir=args.spec, slice_id=args.slice, implementation_ref=args.implementation_ref,
        )
    except HandoffReceiptError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(json.dumps(receipt.to_mapping(), sort_keys=True))
    return 0 if receipt.verification == "passed" else 1
