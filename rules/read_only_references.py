# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Verify source evidence without adding its paths to mutation authority."""

from assay import Evidence, Finding, RuleContext, Spec

from crucible.common.read_only_sources import (
    SourceReferenceError,
    SourceReferenceProblem,
    capture_read_only_sources,
    collect_read_only_source_errors,
)


def _finding(problem: SourceReferenceProblem) -> Finding:
    # The suggested action names what this finding is about, so two findings
    # of one slice (or two candidate-wide ones) never read as one repeated
    # finding to a correction prompt, which merges repeats.
    if problem.slice_id is None:
        finding_id = "read_only_source_invalid"
        location = "tier_dag.read_only_references"
        excerpt = problem.message
        subject = f"The plan's read-only references: {problem.message}."
    else:
        finding_id = f"read_only_source_invalid__{problem.slice_id}__{problem.reference_id}"
        location = f"{problem.tier_id}.{problem.slice_id}.read_only_references"
        excerpt = f"{problem.path}: {problem.message}"
        subject = (
            f"Read-only reference '{problem.reference_id}' of slice "
            f"'{problem.slice_id}' cites '{problem.path}': {problem.message}."
        )
    return Finding(
        id=finding_id,
        severity="High",
        category="read_only_source_invalid",
        evidence=(Evidence(
            kind="source_reference_validation",
            location=location,
            excerpt=excerpt,
        ),),
        suggested_action=(
            f"{subject} Supply bounded existing source references with exact hashes "
            "and lines; keep their paths separate from the slice mutation scope."
        ),
        source="deterministic",
    )


def read_only_references(spec: Spec, ctx: RuleContext) -> tuple[Finding, ...]:
    """One finding per invalid declaration; candidate-wide errors once."""
    if spec.tier_dag is None:
        return ()
    problems = collect_read_only_source_errors(
        spec.tier_dag,
        workspace_root=ctx.workspace_root,
        submodule_path=ctx.submodule_path,
    )
    if not problems:
        # The fail-closed capture remains the final word for a clean result.
        try:
            capture_read_only_sources(
                spec.tier_dag,
                workspace_root=ctx.workspace_root,
                submodule_path=ctx.submodule_path,
            )
        except SourceReferenceError as exc:
            problems = (SourceReferenceProblem(str(exc)),)
    return tuple(_finding(problem) for problem in problems)
