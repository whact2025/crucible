# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""``build_settings_project`` — context-aware: recorded build settings need
a Go project.

A plan-recorded build setting is run by the development gate as a Go build
tag only.  When the plan records settings but the project root (the
workspace root, or its ``submodule_path``) holds neither ``go.mod`` nor
``go.work``, every gate would end unavailable; the plan is refused instead
(High).  Without a workspace root the rule does nothing.
"""

from __future__ import annotations

from pathlib import Path

from assay import Evidence, Finding, RuleContext, Spec


def build_settings_project(spec: Spec, ctx: RuleContext) -> tuple[Finding, ...]:
    dag = getattr(spec, "tier_dag", None)
    settings = tuple(getattr(dag, "build_settings", ()) or ())
    if not settings or ctx is None or ctx.workspace_root is None:
        return ()
    base = Path(ctx.workspace_root)
    if ctx.submodule_path:
        base = base / ctx.submodule_path
    if (base / "go.mod").is_file() or (base / "go.work").is_file():
        return ()
    return (
        Finding(
            id="build_setting_unsupported_project",
            severity="High",
            category="build_setting_unsupported_project",
            evidence=(
                Evidence(
                    kind="plan_field",
                    location="tier_dag.build_settings",
                    excerpt=", ".join(settings),
                ),
            ),
            suggested_action=(
                "build settings are run as Go build tags and need a Go "
                "module or workspace (go.mod or go.work) at the project "
                "root; use an empty build_settings array otherwise"
            ),
            source="deterministic",
        ),
    )
