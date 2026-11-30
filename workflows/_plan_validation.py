# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Shared deterministic validation for Planner candidates before paid review."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

from assay.primitives.validate import validate as assay_validate
from assay.types.findings import Finding
from assay.types.rule_context import RuleContext
from assay import ValidationRuleset

from crucible.rules import available as available_rules


def build_pre_review_candidate_validator(
    *,
    spec: Any,
    project_root: str | Path,
) -> Callable[[Any], tuple[Finding, ...]]:
    """Return the shared Critical/High executable-plan candidate gate.

    Historical Implementation refs are intentionally excluded. A Planner
    candidate describes the next executable DAG against ``project_root``;
    retained postimage reconciliation remains the owning workflow's later
    no-transport TOCTOU boundary.
    """

    root = Path(project_root).resolve()
    ruleset = ValidationRuleset(
        name="pre_review_candidate_gate",
        rule_ids=available_rules(),
    )
    rule_ctx = RuleContext(
        workspace_root=root,
        submodule_path=None,
    )

    def validate_candidate(candidate_dag: Any) -> tuple[Finding, ...]:
        candidate_spec = replace(
            spec,
            tier_dag=candidate_dag,
            implementation_refs=(),
        )
        verdict = assay_validate(
            candidate_spec,
            ruleset=ruleset,
            ctx=rule_ctx,
        )
        return tuple(
            finding
            for finding in verdict.findings
            if finding.severity in ("Critical", "High")
        )

    return validate_candidate


# The declared review-context field that carries recorded-only planner-draft
# notes (``_plan_draft_notes``) to a draft's Critic and Judge. The candidate
# validator above keeps only Critical/High findings; these Medium notes never
# pass through it and never block.
PLANNER_DRAFT_NOTES_FIELD = "planner_draft_notes"


def planner_draft_notes_context(notes: Iterable[Finding]) -> dict[str, str]:
    """The declared field for ``notes``, or no field when there are none."""

    rows = [
        {
            "id": note.id,
            "severity": note.severity,
            "category": note.category,
            "location": note.evidence[0].location if note.evidence else "",
            "ids": [evidence.excerpt for evidence in note.evidence],
        }
        for note in notes
    ]
    if not rows:
        return {}
    about = (
        "Recorded while this draft was produced and decoded; not a "
        "gate. planner_draft_lost_slice: a slice id the planner's "
        "natural-end draft held and its forced schema-bound reply "
        "does not. intent_names_absent_slice: an intent word "
        "shaped like this plan's slice ids, or a slice id of the "
        "planner's earlier draft, that is not a slice of this "
        "plan; a shape match is unconfirmed and may be an "
        "ordinary word, not a slice id. "
        "intent_names_undeclared_reference: an intent names a "
        "reference id its own slice does not declare."
    )
    if any(row["category"].startswith("planner_draft_correction") for row in rows):
        about += (
            " planner_draft_correction: this draft is the one guarded "
            "correction of a draft that deterministic checks rejected; "
            "planner_draft_correction_of names that first validation verdict, "
            "the pre-correction candidate and the correction's cost, each "
            "field note gives the field's value before and after the "
            "correction, and planner_draft_correction_finding names a "
            "finding the correction was sent."
        )
    return {
        PLANNER_DRAFT_NOTES_FIELD: json.dumps(
            {
                "schema": "crucible.planner-draft-notes.v1",
                "blocking": False,
                "about": about,
                "notes": rows,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
    }


def planner_draft_notes_rubric(rubric: Any, context: Mapping[str, str] | None) -> Any:
    """Show the declared field to a reviewer only when the context holds it.

    A review without notes keeps its rubric, and so its prompt, unchanged.
    """

    if rubric is None or not context or PLANNER_DRAFT_NOTES_FIELD not in context:
        return rubric
    return replace(
        rubric,
        user_template=rubric.user_template
        + (
            "\n\n## RECORDED PLANNER-DRAFT NOTES (NOT BLOCKING)\n"
            "{" + PLANNER_DRAFT_NOTES_FIELD + "}\n"
        ),
    )


def with_planner_draft_notes(
    provider: Callable[[Any], Mapping[str, str]],
    notes: Callable[[Any], Iterable[Finding]],
) -> Callable[[Any], dict[str, str]]:
    """Add the declared notes field to the context ``provider`` captures."""

    def provide(dag: Any) -> dict[str, str]:
        context = dict(provider(dag))
        context.update(planner_draft_notes_context(notes(dag)))
        return context

    return provide


__all__ = [
    "PLANNER_DRAFT_NOTES_FIELD",
    "build_pre_review_candidate_validator",
    "planner_draft_notes_context",
    "planner_draft_notes_rubric",
    "with_planner_draft_notes",
]
