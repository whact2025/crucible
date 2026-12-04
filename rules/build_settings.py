# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""``build_settings`` — a plan-recorded build setting must be admissible.

``TierDAG.build_settings`` names the compile-time build settings under which
the root intent requires new code to be built; every development gate then
runs once more per setting.  A setting is admitted only when it is one Go
build tag token (the gate's tag regex, at most 64 characters, not a word the
Go toolchain itself sets) that appears literally, as a whole token, in the
root intent; at most eight, each once.  Every refusal is High.

The development gate applies this rule again before it runs a setting, so a
plan accepted without the full rule set cannot carry an inadmissible one.
"""

from __future__ import annotations

import re

from assay import Evidence, Finding, Spec

from crucible.products.deepswe.dev_verify_overrides import (
    MAX_BUILD_SETTINGS,
    go_build_setting_refusal,
)

_SUGGESTED_ACTION = (
    "record only a single build-tag token that the root intent states "
    "verbatim as a build setting new code must be built under; use an empty "
    "array otherwise"
)


def _in_statement(tag: str, intent: str) -> bool:
    """Whether ``tag`` occurs in ``intent`` as a whole token.

    A token character or a dot joined to a token character on either side
    makes it part of a longer token; a sentence's closing dot does not.
    """

    pattern = (
        r"(?<![A-Za-z0-9_])(?<![A-Za-z0-9_]\.)"
        + re.escape(tag)
        + r"(?![A-Za-z0-9_]|\.[A-Za-z0-9_])"
    )
    return re.search(pattern, intent) is not None


def _finding(
    finding_id: str, category: str, index: int, tag: object, reason: str,
) -> Finding:
    return Finding(
        id=finding_id,
        severity="High",
        category=category,
        evidence=(
            Evidence(
                kind="plan_field",
                location=f"tier_dag.build_settings[{index}]",
                excerpt=str(tag),
            ),
        ),
        suggested_action=f"{reason}; {_SUGGESTED_ACTION}",
        source="deterministic",
    )


def build_settings(spec: Spec) -> tuple[Finding, ...]:
    dag = getattr(spec, "tier_dag", None)
    settings = tuple(getattr(dag, "build_settings", ()) or ())
    if not settings:
        return ()
    findings: list[Finding] = []
    if len(settings) > MAX_BUILD_SETTINGS:
        findings.append(_finding(
            "build_settings_count", "build_setting_count",
            MAX_BUILD_SETTINGS, len(settings),
            f"the plan records {len(settings)} build settings, more than "
            f"{MAX_BUILD_SETTINGS}",
        ))
    intent = getattr(spec, "intent", "")
    intent = intent if isinstance(intent, str) else ""
    seen: set[str] = set()
    for index, tag in enumerate(settings):
        refusal = go_build_setting_refusal(tag)
        if refusal is not None:
            findings.append(_finding(
                f"build_setting_invalid_{index}", "build_setting_invalid",
                index, tag, refusal,
            ))
            continue
        if tag in seen:
            findings.append(_finding(
                f"build_setting_duplicate_{index}", "build_setting_duplicate",
                index, tag, f"build setting {tag!r} is recorded twice",
            ))
            continue
        seen.add(tag)
        if not _in_statement(tag, intent):
            findings.append(_finding(
                f"build_setting_not_in_statement_{index}",
                "build_setting_not_in_statement",
                index, tag,
                f"build setting {tag!r} does not appear as a whole token in "
                "the root intent",
            ))
    return tuple(findings)
