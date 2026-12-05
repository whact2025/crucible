# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""Plan-recorded build settings: the two plan rules, the decoders and the
plan-contract components."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest

from assay import (
    BudgetConstraint,
    ImplementationDirective,
    ParityCriterion,
    ProjectContext,
    RuleContext,
    Slice,
    Spec,
    Tier,
    TierDAG,
)
from crucible import rules
from crucible.rules.build_settings import build_settings
from crucible.rules.build_settings_project import build_settings_project


def _spec(
    settings: tuple[str, ...] = (),
    *,
    intent: str = "Build the widget with the widgets tag.",
) -> Spec:
    directive = ImplementationDirective(
        slice_id="s",
        intent="Add the widget.",
        files_in_scope=("widget.go",),
        creates_paths=(),
        verify_mode="tests",
        blast_radius={"max_files": 1},
    )
    tier = Tier(
        tier_id="t0", depends_on=(),
        slices=(Slice(id="s", directive=directive),),
    )
    return Spec(
        version=0, parent=None, root=None, schema_version=1,
        project_context=ProjectContext(
            project="widget", repo_url="ssh://example.test/widget.git",
            base_commit="deadbeef", branch="main",
            submodule_path=None, runners={},
        ),
        execution=None,
        intent=intent,
        constraints=(BudgetConstraint(usd_limit=1.0),),
        done_criteria=(ParityCriterion(reference_commit="a", test_name="t"),),
        plan_policy=None,
        tier_dag=TierDAG(tiers=(tier,), build_settings=settings),
    )


def _categories(findings) -> list[str]:
    assert all(f.severity == "High" for f in findings)
    assert all(f.source == "deterministic" for f in findings)
    return [f.category for f in findings]


# --- the pure rule ------------------------------------------------------------


def test_plan_without_settings_has_no_finding():
    assert build_settings(_spec()) == ()
    assert build_settings(replace(_spec(), tier_dag=None)) == ()


@pytest.mark.parametrize(
    "intent",
    [
        "Build the widget with the widgets tag.",
        "The feature must only compile with -tags widgets.",
        "Use the build tag widgets",
        "Build tag: `widgets`, nothing else.",
        "It is enabled by the tag widgets.",
    ],
)
def test_setting_stated_as_a_whole_token_is_admitted(intent):
    assert build_settings(_spec(("widgets",), intent=intent)) == ()


@pytest.mark.parametrize(
    "intent",
    [
        "Build the widget.",
        "Build it with the widgetsx tag.",
        "Build it with the xwidgets tag.",
        "Build it with widgets.v2 enabled.",
        "Build it with v2.widgets enabled.",
    ],
)
def test_setting_absent_or_only_part_of_a_token_is_refused(intent):
    findings = build_settings(_spec(("widgets",), intent=intent))
    assert _categories(findings) == ["build_setting_not_in_statement"]
    assert findings[0].evidence[0].location == "tier_dag.build_settings[0]"


@pytest.mark.parametrize(
    "tag",
    ["a b", "-x", "a,b", ".x", "w" * 65, ""],
)
def test_setting_that_is_not_one_tag_token_is_refused(tag):
    findings = build_settings(_spec((tag,), intent=f"Use {tag} here."))
    assert _categories(findings) == ["build_setting_invalid"]


@pytest.mark.parametrize(
    ("tag", "admitted"),
    [
        ("", False),
        ("w", True),
        ("w" * 64, True),
        ("w" * 65, False),
        ("wid-gets", False),
        ("widgets\n", False),
        ("w" * 63 + "\n", False),
        ("w" * 64 + "\n", False),
    ],
)
def test_setting_length_and_character_boundaries(tag, admitted):
    """The rule alone decides admission, whatever the response schema sent."""

    findings = build_settings(_spec((tag,), intent=f"Use {tag} here."))
    assert _categories(findings) == ([] if admitted else ["build_setting_invalid"])


@pytest.mark.parametrize("tag", ["linux", "amd64", "ignore", "cgo", "go1.21"])
def test_toolchain_word_is_refused(tag):
    findings = build_settings(_spec((tag,), intent=f"Build with {tag} only."))
    assert _categories(findings) == ["build_setting_invalid"]


def test_duplicate_and_too_many_settings_are_refused():
    duplicate = build_settings(_spec(("widgets", "widgets")))
    assert _categories(duplicate) == ["build_setting_duplicate"]

    nine = tuple(f"t{index}" for index in range(9))
    findings = build_settings(_spec(nine, intent=" ".join(nine)))
    assert _categories(findings) == ["build_setting_count"]


# --- the context-aware rule ---------------------------------------------------


def test_settings_need_a_go_project_root(tmp_path):
    spec = _spec(("widgets",))
    ctx = RuleContext(workspace_root=tmp_path)
    assert _categories(build_settings_project(spec, ctx)) == [
        "build_setting_unsupported_project"
    ]
    (tmp_path / "go.mod").write_text("module example.test/widget\n")
    assert build_settings_project(spec, ctx) == ()
    assert build_settings_project(_spec(), RuleContext(workspace_root=None)) == ()
    assert build_settings_project(_spec(), ctx) == ()


def test_go_workspace_file_is_a_go_project_root(tmp_path):
    (tmp_path / "go.work").write_text("go 1.22\n")
    spec = _spec(("widgets",))
    assert build_settings_project(spec, RuleContext(workspace_root=tmp_path)) == ()


def test_both_rules_are_registered():
    assert "build_settings" in rules.available()
    assert "build_settings_project" in rules.context_aware()
    assert "build_settings" not in rules.context_aware()


def test_pre_review_validator_refuses_an_inadmissible_setting(tmp_path):
    from crucible.workflows._plan_validation import (
        build_pre_review_candidate_validator,
    )

    (tmp_path / "go.mod").write_text("module example.test/widget\n")
    (tmp_path / "widget.go").write_text("package widget\n")
    spec = _spec()
    validate = build_pre_review_candidate_validator(
        spec=spec, project_root=tmp_path,
    )
    admitted = replace(spec.tier_dag, build_settings=("widgets",))
    refused = replace(spec.tier_dag, build_settings=("gadgets",))

    assert not [
        f for f in validate(admitted) if f.category.startswith("build_setting")
    ]
    assert [f.category for f in validate(refused)
            if f.category.startswith("build_setting")] == [
        "build_setting_not_in_statement"
    ]


# --- the decoders -------------------------------------------------------------


def _candidate(**root) -> bytes:
    payload = {
        "tiers": [{
            "tier_id": "t0",
            "depends_on": [],
            "slices": [{
                "id": "s",
                "directive": {
                    "slice_id": "s",
                    "intent": "Add the widget.",
                    "requirement_refs": ["Build the widget"],
                    "read_only_references": [],
                    "files_in_scope": ["widget.go"],
                    "creates_paths": [],
                    "verify_mode": "tests",
                    "blast_radius": {"max_files": 1, "languages": []},
                },
            }],
        }],
        **root,
    }
    return json.dumps(payload).encode()


def test_strict_decoder_accepts_an_optional_settings_root_key():
    from crucible.workflows.plan import _decode_review_candidate

    assert _decode_review_candidate(_candidate()).build_settings == ()
    assert _decode_review_candidate(
        _candidate(build_settings=[])
    ).build_settings == ()
    assert _decode_review_candidate(
        _candidate(build_settings=["widgets"])
    ).build_settings == ("widgets",)
    with pytest.raises(ValueError):
        _decode_review_candidate(_candidate(extra=[]))
    with pytest.raises(ValueError):
        _decode_review_candidate(_candidate(build_settings="widgets"))
    with pytest.raises(ValueError):
        _decode_review_candidate(_candidate(build_settings=[""]))


def test_strict_decoder_round_trips_the_review_bytes_losslessly():
    from assay.canonical import hash_record
    from assay.primitives.plan import _serialize_tier_dag
    from crucible.workflows.plan import _decode_review_candidate

    dag = _decode_review_candidate(_candidate(build_settings=["widgets"]))
    again = _decode_review_candidate(_serialize_tier_dag(dag))
    assert hash_record(again) == hash_record(dag)
    without = _decode_review_candidate(_candidate(build_settings=[]))
    assert hash_record(without) == hash_record(
        _decode_review_candidate(_candidate())
    )


def test_diagnostic_decoder_keeps_the_settings():
    from assay.primitives.plan import _serialize_tier_dag
    from crucible.workflows.plan import (
        _decode_review_candidate,
        _diagnostic_candidate_dag,
    )

    dag = _decode_review_candidate(_candidate(build_settings=["widgets"]))
    assert _diagnostic_candidate_dag(_serialize_tier_dag(dag)) == dag
    plain = _decode_review_candidate(_candidate())
    assert _diagnostic_candidate_dag(_serialize_tier_dag(plain)) == plain


def test_swebench_normalization_keeps_the_settings():
    from crucible.products.swebench.plan_normalization import (
        normalize_swebench_plan,
    )

    dag = _spec(("widgets",)).tier_dag
    assert normalize_swebench_plan(dag).dag.build_settings == ("widgets",)


# --- plan-contract components ---------------------------------------------------


def test_plan_contract_binds_both_rule_files():
    from crucible.rubrics import load
    from crucible.workflows._plan_provenance import (
        plan_contract_component_digests,
    )

    components = plan_contract_component_digests(
        _spec(),
        critic_rubric=load("deepswe_plan_critic"),
        judge_rubric=load("plan_judge"),
        candidate_transform=None,
    )
    assert "planner.build_settings_rule" in components
    assert "planner.build_settings_project_rule" in components
