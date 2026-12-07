# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""The accepted plan's build settings reach every development gate.

The workflow alone injects ``plan_build_settings`` into the development
gate's runner parameters, and only when the accepted plan records settings;
no Spec overlay can supply or replace it, and a setting the root intent does
not state is refused at the gate on every path.
"""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
from assay import TierDAG

from crucible.common.runners.flaky_replay import (
    FLAKY_BASE_EVIDENCE_REQUEST_KEY,
    build_request,
)
from crucible.common.runners.parameters import (
    PLAN_BUILD_SETTINGS_KEY,
    PLAN_BUILD_SETTINGS_SCHEMA,
    WORKFLOW_CONTROL_KEYS,
    for_language,
    for_slice,
    validate_static,
)
from crucible.workflows import _build_verify

_RUNNER = "crucible.products.deepswe.runners.deepswe_dev_verify"


def _spec(
    *,
    settings: tuple[str, ...] | None = None,
    intent: str = "Build the widget with the widgets tag.",
    runner_parameters: dict | None = None,
):
    spec = SimpleNamespace(
        intent=intent,
        project_context=SimpleNamespace(
            runners={"dev_verify": _RUNNER},
            runner_parameters=runner_parameters or {},
        ),
        constraints=(),
    )
    if settings is not None:
        spec.tier_dag = TierDAG(tiers=(), build_settings=settings)
    return spec


def _payload(monkeypatch, spec, **kwargs) -> dict:
    captured: list[dict] = []

    def _runner(role, runner, payload, **_kwargs):
        captured.append(payload)
        return None

    monkeypatch.setattr(_build_verify, "_run_runner", _runner)
    _build_verify.dev_verify(
        spec,
        cwd="/workspace",
        extra_parameters={"deepswe_metadata": {"container_id": "c1"}},
        **kwargs,
    )
    [payload] = captured
    return payload


def test_plan_without_settings_leaves_the_gate_parameters_unchanged(
    monkeypatch,
):
    no_plan = _payload(monkeypatch, _spec())
    empty = _payload(monkeypatch, _spec(settings=()))

    assert PLAN_BUILD_SETTINGS_KEY not in no_plan["parameters"]
    assert empty == no_plan


def test_plan_with_settings_injects_the_exact_payload(monkeypatch):
    payload = _payload(monkeypatch, _spec(settings=("widgets",)))

    assert payload["parameters"][PLAN_BUILD_SETTINGS_KEY] == {
        "schema_version": PLAN_BUILD_SETTINGS_SCHEMA,
        "settings": ["widgets"],
    }


@pytest.mark.parametrize("trusted", [False, True])
def test_caller_cannot_supply_the_settings(monkeypatch, trusted):
    monkeypatch.setattr(
        _build_verify, "_run_runner", lambda *_a, **_k: None,
    )
    extra = {
        "deepswe_metadata": {"container_id": "c1"},
        PLAN_BUILD_SETTINGS_KEY: {
            "schema_version": PLAN_BUILD_SETTINGS_SCHEMA,
            "settings": ["widgets"],
        },
    }
    if trusted:
        extra = _build_verify.trusted_runner_overrides(extra)
    with pytest.raises(ValueError, match=PLAN_BUILD_SETTINGS_KEY):
        _build_verify.dev_verify(
            _spec(), cwd="/workspace", extra_parameters=extra,
        )


_OVERLAY = {
    "schema_version": PLAN_BUILD_SETTINGS_SCHEMA,
    "settings": ["other"],
}


@pytest.mark.parametrize(
    "runner_parameters",
    [
        pytest.param({PLAN_BUILD_SETTINGS_KEY: _OVERLAY}, id="top-level"),
        pytest.param({"per_slice": {"s1": {PLAN_BUILD_SETTINGS_KEY: _OVERLAY}}},
                     id="per-slice"),
        pytest.param({"per_language": {"go": {PLAN_BUILD_SETTINGS_KEY: _OVERLAY}}},
                     id="per-language"),
        pytest.param({"per_slice": {"s1": {"per_language": {
            "go": {PLAN_BUILD_SETTINGS_KEY: _OVERLAY}}}}},
                     id="per-slice-per-language"),
    ],
)
def test_no_spec_overlay_can_supply_or_replace_the_settings(
    monkeypatch, runner_parameters,
):
    assert PLAN_BUILD_SETTINGS_KEY in WORKFLOW_CONTROL_KEYS
    with pytest.raises(ValueError, match="workflow-owned"):
        validate_static(runner_parameters)
    with pytest.raises(ValueError, match="workflow-owned"):
        for_slice(runner_parameters, "s1")
    monkeypatch.setattr(
        _build_verify, "_run_runner", lambda *_a, **_k: None,
    )
    with pytest.raises(ValueError, match="workflow-owned"):
        _build_verify.dev_verify(
            _spec(settings=("widgets",), runner_parameters=runner_parameters),
            slice_id="s1",
            cwd="/workspace",
            extra_parameters={"deepswe_metadata": {"container_id": "c1"}},
        )


def test_runner_side_language_projection_refuses_the_settings_overlay():
    with pytest.raises(ValueError, match="workflow-owned"):
        for_language(
            {"per_language": {"go": {PLAN_BUILD_SETTINGS_KEY: _OVERLAY}}},
            "go",
        )


@pytest.mark.parametrize(
    ("settings", "intent"),
    [
        pytest.param(("widgets",), "Build the widget.", id="not-in-statement"),
        pytest.param(("widgets",), "Build with the widgetsx tag.",
                     id="substring"),
        pytest.param(("linux",), "Build it for linux only.", id="reserved"),
    ],
)
def test_gate_refuses_an_inadmissible_setting_on_every_path(
    monkeypatch, settings, intent,
):
    ran: list[object] = []
    monkeypatch.setattr(
        _build_verify, "_run_runner", lambda *a, **_k: ran.append(a),
    )
    with pytest.raises(ValueError, match="not admissible"):
        _build_verify.dev_verify(
            _spec(settings=settings, intent=intent),
            cwd="/workspace",
            extra_parameters={"deepswe_metadata": {"container_id": "c1"}},
        )
    assert ran == []


# --- every gate kind is handed the accepted plan --------------------------------


def _recording_gate(monkeypatch, module, specs: list[object]) -> None:
    installed = module._build_verify.build_and_verify

    def _record(*args, **kwargs):
        specs.append(args[0] if args else kwargs.get("spec"))
        return installed(*args, **kwargs)

    monkeypatch.setattr(module._build_verify, "build_and_verify", _record)


@pytest.mark.timeout(300)
def test_tier_final_and_shipping_gates_carry_the_plan_settings(
    tmp_path, monkeypatch,
):
    from tests import test_workflows_tier_final_binding as harness
    from crucible.workflows import tier as tier_workflow

    def _dag_with_settings(*, tiers, **_kwargs):
        return TierDAG(tiers=tiers, build_settings=("postimage",))

    # The harness Spec's intent states the token as a whole word.
    monkeypatch.setattr(harness, "TierDAG", _dag_with_settings)
    repo, corpus, tier, slice_ = harness._setup(tmp_path, verify_mode="tests")
    assert corpus.latest_spec().tier_dag.build_settings == ("postimage",)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: harness._UnusedBackend(),
    )
    harness._install_accepted_breach(monkeypatch, repo, corpus)
    gate_calls = harness._install_successful_final_gate(monkeypatch)
    specs: list[object] = []
    _recording_gate(monkeypatch, tier_workflow, specs)

    assert harness._run_tier(repo, corpus, tier, skip_build=False) == 0

    # The harness resumes its seeded slice: the final gate and the shipping
    # gate run.
    assert len(gate_calls) == 2
    assert len(specs) == len(gate_calls)
    for spec in specs:
        assert spec.tier_dag.build_settings == ("postimage",)


@pytest.mark.timeout(300)
def test_breach_pre_fix_and_post_fix_gates_carry_the_plan_settings(
    tmp_path, monkeypatch,
):
    from tests import test_workflows_breach as harness
    from crucible.workflows import breach as breach_mod
    from crucible.workflows._build_verify import BuildVerifyOutcome
    from crucible.workflows.breach import main

    def _dag_with_settings(*, tiers, **_kwargs):
        return TierDAG(tiers=tiers, build_settings=("staged",))

    # The harness's root issue states the token as a whole word.
    monkeypatch.setattr(harness, "TierDAG", _dag_with_settings)
    corpus, diff = harness._setup_authority_corpus(tmp_path)
    assert corpus.latest_spec().tier_dag.build_settings == ("staged",)
    authority_args, _ = harness._authority_cli(tmp_path)
    scripted = harness.ScriptedBackend([
        harness._breaker_with_attacks("race_a"),
        harness._authority_response({"race_a": "unsupported"}),
        harness._entailment_response({"race_a": "entailed"}),
        harness._implementation_response(),
        harness._implementation_response(),
        harness._judge_proceed(),
    ])
    harness._patch_backend(monkeypatch, scripted)
    outcomes = iter((
        BuildVerifyOutcome(
            "verify_failed", build=None,
            verify=harness._runner_result(
                "tests/test_breach.py::test_race_a FAILED", returncode=1,
            ),
        ),
        BuildVerifyOutcome(
            "success", build=None,
            verify=harness._runner_result(
                "tests/test_breach.py::test_race_a PASSED",
            ),
        ),
        BuildVerifyOutcome(
            "success", build=None, verify=harness._runner_result(),
        ),
    ))
    specs: list[object] = []

    def _gate(*args, **kwargs):
        specs.append(args[0] if args else kwargs.get("spec"))
        return next(outcomes)

    monkeypatch.setattr(
        breach_mod._build_verify,
        "build_and_verify",
        harness._contract_aware_build_verify_stub(_gate),
    )
    monkeypatch.chdir(tmp_path)

    assert main([
        "--spec", str(corpus.spec_dir),
        "--diff", str(diff),
        "--max-rounds", "1",
        *authority_args,
    ]) == 0

    # The pre-fix gate, the post-fix gate and the gate after the round.
    assert len(specs) >= 2
    for spec in specs:
        assert spec.tier_dag.build_settings == ("staged",)


def _assert_gate_injects(monkeypatch, spec, settings: tuple[str, ...]) -> None:
    """The Spec a gate was handed drives the injection of its settings."""

    assert spec.tier_dag.build_settings == settings
    view = SimpleNamespace(
        intent=spec.intent,
        constraints=spec.constraints,
        tier_dag=spec.tier_dag,
        project_context=SimpleNamespace(
            runners={"dev_verify": _RUNNER},
            runner_parameters={},
        ),
    )
    payload = _payload(monkeypatch, view)
    assert payload["parameters"][PLAN_BUILD_SETTINGS_KEY] == {
        "schema_version": PLAN_BUILD_SETTINGS_SCHEMA,
        "settings": list(settings),
    }


@pytest.mark.timeout(300)
def test_tier_slice_attempt_gate_carries_the_plan_settings(
    tmp_path, monkeypatch,
):
    from tests import test_workflows_tier_final_binding as harness
    from crucible.workflows import tier as tier_workflow
    from crucible.workflows._build_verify import (
        BuildVerifyOutcome,
        RunnerResult,
    )

    def _dag_with_settings(*, tiers, **_kwargs):
        return TierDAG(tiers=tiers, build_settings=("postimage",))

    monkeypatch.setattr(harness, "TierDAG", _dag_with_settings)
    # No seeded implementation: the slice is implemented and gated per
    # attempt before the final and shipping gates run.
    repo, corpus, tier, slice_ = harness._setup(
        tmp_path, verify_mode="tests", seed_initial=False,
    )
    backend = harness._WritePlanBackend(repo)
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: backend,
    )
    harness._install_accepted_breach(monkeypatch, repo, corpus)
    final_gate_calls = harness._install_successful_final_gate(monkeypatch)
    successful_gate = tier_workflow._build_verify.build_and_verify
    attempt_specs: list[object] = []
    later_specs: list[object] = []

    def _fail_the_attempt_then_pass(*args, **kwargs):
        spec = args[0] if args else kwargs.get("spec")
        if not attempt_specs:
            assert kwargs["slice_id"] == slice_.id
            attempt_specs.append(spec)
            return BuildVerifyOutcome(
                "verify_failed",
                build=None,
                verify=RunnerResult(
                    role="verify",
                    runner="tests.attempt_verify",
                    returncode=1,
                    values={"tests_failed": 1.0},
                    raw_output=b"one failing test",
                    stderr=b"verification failed",
                    duration_s=0.01,
                ),
            )
        later_specs.append(spec)
        return successful_gate(*args, **kwargs)

    monkeypatch.setattr(
        tier_workflow._build_verify,
        "build_and_verify",
        harness._contract_aware_build_verify_stub(_fail_the_attempt_then_pass),
    )

    assert harness._run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        extra_parameters={"swebench_metadata": {}},
        build_retries=0,
    ) == 0

    assert len(attempt_specs) == 1
    assert len(later_specs) == len(final_gate_calls) == 2
    for spec in (*attempt_specs, *later_specs):
        _assert_gate_injects(monkeypatch, spec, ("postimage",))


def test_tier_clean_final_gate_carries_the_plan_settings(
    tmp_path, monkeypatch,
):
    from tests import test_workflows_tier_final_binding as harness
    from crucible.common.policies import BreachPolicy
    from crucible.workflows import tier as tier_workflow

    def _dag_with_settings(*, tiers, **_kwargs):
        return TierDAG(tiers=tiers, build_settings=("postimage",))

    monkeypatch.setattr(harness, "TierDAG", _dag_with_settings)
    repo, corpus, tier, slice_ = harness._setup(
        tmp_path,
        verify_mode="tests",
        runners={"dev_verify": _RUNNER},
    )
    monkeypatch.setattr(
        "crucible.workflows._backends.resolve_for_role",
        lambda *args, **kwargs: harness._UnusedBackend(),
    )
    calls = harness._install_successful_final_gate(monkeypatch)
    specs: list[object] = []
    _recording_gate(monkeypatch, tier_workflow, specs)

    # Breach off inside a container: the cumulative clean-final gate is the
    # tier's one gate.
    assert harness._run_tier(
        repo,
        corpus,
        tier,
        skip_build=False,
        breach_policy=BreachPolicy(enabled=False),
        extra_parameters={
            "deepswe_metadata": {
                "container_id": "authoring-container",
                "language": "python",
            },
        },
    ) == 0

    assert [call["slice_id"] for call in calls] == [slice_.id]
    assert calls[0]["verification_directives"] == (slice_.directive,)
    assert len(specs) == 1
    _assert_gate_injects(monkeypatch, specs[0], ("postimage",))


def test_handoff_gate_carries_the_plan_settings(
    tmp_path, capsys, monkeypatch,
):
    from tests import test_workflows_handoff as harness
    from assay import Spec, Tier
    from assay.corpus.store import Corpus
    from crucible.workflows import handoff as handoff_mod

    repo = tmp_path / "repo"
    repo.mkdir()
    harness._init_repo(repo)
    corpus = Corpus(tmp_path / "corpus")
    base = Spec.from_yaml(harness.MINIMAL_YAML.replace(
        "Hand-completion test spec.",
        "Hand-completion test spec, built with the widgets tag.",
    ))
    corpus.put_spec(base)
    corpus.put_spec(base.with_tier_dag(TierDAG(
        tiers=(Tier(
            tier_id="t0",
            depends_on=(),
            slices=(harness._slice("verify-only", ()),),
        ),),
        build_settings=("widgets",),
    )))
    specs: list[object] = []

    def _gate(*args, **kwargs):
        specs.append(args[0] if args else kwargs.get("spec"))
        return harness._gate_outcome("success")

    monkeypatch.setattr(handoff_mod, "build_and_verify", _gate)

    assert harness.handoff_main([
        "--spec", str(tmp_path / "corpus"),
        "--slice", "verify-only",
        "--cwd", str(repo),
        "--allow-empty",
    ]) == 0
    capsys.readouterr()

    assert len(specs) == 1
    _assert_gate_injects(monkeypatch, specs[0], ("widgets",))


def test_settings_survive_a_plan_rewrite_that_replaces_tiers():
    dag = TierDAG(tiers=(), build_settings=("widgets",))
    assert dataclasses.replace(dag, tiers=()).build_settings == ("widgets",)


# --- the base evidence request is a workflow-owned control too ---------------

_EVIDENCE_REQUEST = build_request(("tests/test_widget.py::test_one",), (10,))


@pytest.mark.parametrize(
    "runner_parameters",
    [
        pytest.param({FLAKY_BASE_EVIDENCE_REQUEST_KEY: _EVIDENCE_REQUEST},
                     id="top-level"),
        pytest.param({"per_slice": {"s1": {
            FLAKY_BASE_EVIDENCE_REQUEST_KEY: _EVIDENCE_REQUEST}}},
                     id="per-slice"),
        pytest.param({"per_language": {"python": {
            FLAKY_BASE_EVIDENCE_REQUEST_KEY: _EVIDENCE_REQUEST}}},
                     id="per-language"),
        pytest.param({"per_slice": {"s1": {"per_language": {"python": {
            FLAKY_BASE_EVIDENCE_REQUEST_KEY: _EVIDENCE_REQUEST}}}}},
                     id="per-slice-per-language"),
    ],
)
def test_no_spec_overlay_can_carry_a_base_evidence_request(
    monkeypatch, runner_parameters,
):
    assert FLAKY_BASE_EVIDENCE_REQUEST_KEY in WORKFLOW_CONTROL_KEYS
    with pytest.raises(ValueError, match="workflow-owned"):
        validate_static(runner_parameters)
    with pytest.raises(ValueError, match="workflow-owned"):
        for_slice(runner_parameters, "s1")
    launched: list[object] = []
    monkeypatch.setattr(
        _build_verify, "_run_runner", lambda *a, **_k: launched.append(a),
    )
    for gate in (_build_verify.dev_verify,
                 _build_verify.dev_verify_flaky_base_evidence):
        kwargs = {
            "slice_id": "s1",
            "cwd": "/workspace",
            "extra_parameters": {"deepswe_metadata": {"container_id": "c1"}},
        }
        if gate is _build_verify.dev_verify_flaky_base_evidence:
            kwargs.update(
                log_dir=None, timeout=None, slice_directive=None,
                ids=("tests/test_widget.py::test_one",), budgets=(10,),
                writer_epoch_members=None,
            )
        with pytest.raises(ValueError, match="workflow-owned"):
            gate(_spec(runner_parameters=runner_parameters), **kwargs)
    assert launched == []


def test_runner_side_language_projection_refuses_the_evidence_request():
    with pytest.raises(ValueError, match="workflow-owned"):
        for_language(
            {"per_language": {"python": {
                FLAKY_BASE_EVIDENCE_REQUEST_KEY: _EVIDENCE_REQUEST}}},
            "python",
        )
