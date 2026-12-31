# SPDX-FileCopyrightText: 2026 Whact Inc.
# SPDX-License-Identifier: MIT

"""DeepSWE workflow worker — per-task cascade orchestration.

Drives the implement / breach / review loop against the
datacurve-ai/deep-swe corpus. For each filtered task, the worker
runs an isolated multi-workspace container model:

1. Populate independent candidate, baseline, replay, and grading workspaces
   from the same immutable image and base commit. Start clean-baseline and
   authoring containers without hidden mounts; the baseline is used only for
   differential public verification.
2. ``start_authoring_container`` — run with
   ``--network=none``, bind-mount host workspace at ``/app`` (so
   the implementer/defender's host-side edits flow into the
   in-container ``dev_verify`` gate) and host logs dir at ``/logs``.
   This container mounts NEITHER ``/tests`` NOR ``/solution`` — the
   hidden dataset tests and the gold solution are structurally
   absent during authoring.
3. ``synthesize_starter_spec(inst)`` → Spec, persist to per-task
   Corpus.
4. ``run_architect(extra_parameters={"deepswe_metadata": {...}},
   checkpoint_hook=DeepSWEArchitectCheckpointHook(...),
   breach_policy=DEEPSWE_BREACH_POLICY,
   review_policy=DEEPSWE_REVIEW_POLICY)``. Runner metadata lets tier slice +
   breach rounds select the
   ``dev_verify`` gate (per-round adversarial tests run inside the
   authoring container) and drop all host SDK builtins so the
   agents work exclusively through the container-bash MCP tool. The separate
   product-owned checkpoint hook records bounded mutation settlement without
   exposing DeepSWE semantics to Architect.
5. After Tier restores pipeline-owned breach artifacts, capture the complete
   content-addressed repository patch and replay its exact bytes onto the
   proof-only checkout populated from the immutable task image.
6. Publish the byte-exact captured candidate as ``/logs/artifacts/model.patch``,
   then ``start_verifier_container`` (+ ``/tests:ro``, still NO
   ``/solution``) against the separate fresh grading checkout. The dataset
   grader applies ``model.patch`` there exactly once before running
   ``deepswe_verifier`` ONCE for the authoritative reward (v1.0
   ``reward.txt`` or v1.1 ``reward.json``). The retained ``model.patch`` must
   still byte-match the captured candidate after the verifier stops. This is
   the only place the hidden tests run.
7. Prove every container stopped before trusting its outputs, then tear down
   all workspaces and mounts.

The workflow supports serial cascade mode (``--implement``) plus ``--list``
and ``--dry-run`` validation modes. ``--implement --single-call`` is the
single-call comparison: step 4 is replaced by ONE implementer invocation
(no planning, review, breach or retry) whose candidate steps 5-7 capture,
replay and grade unchanged, in a separate per-task Corpus root.
``--implement --kept-suite-retry DIR`` starts each task from the candidate a
single-call run kept for it, plays the visible development suite on it once
in a separate checkout, and makes at most one further implementer invocation
when that play shows new or worsened failures; steps 5-7 are again
unchanged.

The per-task Corpus is stable across attempts, but every attempt gets a
fresh workspace populated from the image. Existing lineage therefore forces
``restart=True`` so landed slices are replayed rather than incorrectly
skipped against a clean checkout.

"""

from __future__ import annotations

import argparse
import dataclasses
import fcntl
import hashlib
import json
import logging
import math
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

from assay import (
    LifecycleEvent,
    Measurement,
    Spec,
    UsageCostBounds,
    UsageCostBoundSegment,
    UsagePricingEvidence,
    UsagePricingSegment,
)
from assay.corpus.runs import RunResult
from assay.corpus.store import Corpus
from assay.types.spec import ProjectContext

from crucible.backends.config import (
    bind_routing_snapshot,
    load_routing,
    routing_feature_fingerprint,
    routing_fingerprint,
    routing_source_fingerprint,
)
from crucible.backends.cost_bounds import (
    CALL_WALL_BOUND_POLICY,
    EXACT_COST_BOUND_POLICY,
    SERVER_ERROR_BOUND_POLICY,
)
from crucible.backends.openai_compat import OUTPUT_LIMIT_CUT_BOUND
from crucible.backends.pricing import load_pricing, pricing_for_model
from crucible.common.cost import CostAccumulator, PRICING_EVIDENCE_SCHEMA
from crucible.common.benchmark_runtime import (
    ImmutableImageError,
    TaskLeaseBusy,
    canonical_fingerprint,
    file_digest,
    file_set_fingerprint,
    image_verification_policy_identity,
    managed_container_labels,
    managed_container_name,
    task_execution_lease,
    verify_immutable_image,
)
from crucible.common.docker_workflow_settlement import (
    DockerSettlementRegistrationClient,
)
from crucible.common.storage_quota import (
    DirectoryGrowthQuota,
    StorageQuotaExceeded,
)
from crucible.products.deepswe.dataset import (
    DeepSWEInstance,
    DeepSWEInstanceError,
    DeepSWETestsTreeIdentity,
    filter_instances,
    fingerprint_task_tests_tree,
    load_dataset,
    load_snapshot_test_inventory,
    load_task_test_inventory,
    snapshot_task_tests_tree,
)
from crucible.products.deepswe.dev_verify_overrides import (
    resolve_dev_verify_command,
)
from crucible.products.deepswe.instance_container import (
    InstanceContainerSetupError,
    RustToolchainUnavailable,
    _rust_build_output_directory,
    capture_model_patch_from_container,
    check_disk_headroom,
    docker_available,
    is_full_commit_id,
    populate_workspace_from_image,
    pull_image,
    reconcile_orphans,
    remove_rust_build_output_directory,
    start_authoring_container,
    start_patch_render_container,
    start_verifier_container,
    stop_instance_container_strict,
    teardown_instance_container,
)
from crucible.products.deepswe.mutation_settlement import (
    DEEPSWE_CHECKPOINT_EXTENSION_KEY,
    DEEPSWE_CHECKPOINT_EXTENSION_SCHEMA,
    DEEPSWE_MUTATION_SETTLEMENT_SCHEMA,
    DeepSWEArchitectCheckpointHook,
)
from crucible.workflows._deepswe_baseline_preflight import (
    CLEAN_LISTING_PLACEMENT_FIELDS,
    CLEAN_LISTING_STOP_REASONS,
    CLEAN_LISTING_SUMMARY_KEY,
    ENTRY_REPLAY_SUMMARY_KEY,
    GATE_NAMES_ABSENT_PATH,
    GATE_SETTING_PATHS_SUMMARY_KEY,
    DevelopmentPreflightRestorationReceipt,
    build_development_preflight_parameters,
    judge_gate_setting_paths,
    run_development_verifier_preflight,
)
from crucible.products.deepswe.spec_synthesis import (
    DEEPSWE_BREACH_POLICY,
    DEEPSWE_COMPACT_PLAN_MAX_BUDGET_USD,
    DEEPSWE_REVIEW_POLICY,
    resolve_deepswe_breach_policy,
    resolve_deepswe_plan_policy,
    synthesize_starter_spec,
    uses_deepswe_compact_plan_policy,
)
# DeepSWE shares SWE-bench's issue-fixing implementer contract (run
# tests, iterate, write-early), extended with an API-contract fidelity
# clause (DeepSWE instructions state the exact public API the hidden
# verifier asserts; the cascade's slice paraphrases must not override it).
# Opts out of assay's don't-run-tests default.
from crucible.products.deepswe.prompts import DEEPSWE_SYSTEM_PROMPT
from crucible.products.deepswe.pristine_verifier import (
    CandidateApplyReport,
    CandidateApplyStatus,
    CandidateCaptureStatus,
    DeepSWECandidate,
    PristineReplayReport,
    PristineReplayStatus,
    VerifierPatchReport,
    VerifierPatchStatus,
    candidate_from_image_patch,
    encode_candidate_envelope,
    prepare_candidate_replay,
    prove_image_replay,
    validate_candidate,
    verify_hidden_model_patch,
)
from crucible.products.deepswe.patch_limits import (
    configured_patch_byte_limit,
    validate_patch_byte_limit,
)
from crucible.products.deepswe.secure_artifacts import (
    RewardCounts,
    RewardTestInventory,
    read_reward_artifact,
)
from crucible.workflows._args import (
    add_backend_limit_args,
    nonnegative_budget_arg,
    positive_budget_arg,
    positive_int_arg,
    validate_backend_limit_args,
)
from crucible.workflows import _outcome
from crucible.workflows import _kept_suite
from crucible.workflows._backend_recipe import backend_recipe_identity
from crucible.workflows._development_budget import (
    DevelopmentBudgetPolicy,
    RoleAllocation,
)
from crucible.workflows._diagnostic_cost import (
    request_bound_excess_usd,
    request_bound_summary_covered,
    server_error_excess_usd,
)
from crucible.workflows._plan_competition import (
    DEFAULT_PLANNER_COUNT,
    planner_count_arg,
    validate_competition_admission,
)
from crucible.workflows._benchmark_planning import (
    BENCHMARK_PLANNING_BUDGET_SHARE,
    BenchmarkPlanningPolicy,
    benchmark_planning_identity,
    planning_recipe_identity,
)
from crucible.workflows._run import (
    exec_ctx_now,
    open_run_with_capture,
    read_assay_version,
    write_atomic_bytes,
)

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


def load_e12_arm_set_for_deepswe():
    """Load DeepSWE's exact, registry-derived E12 A/B/C route checkpoint."""

    from ._abc_evaluation import load_e12_arm_set

    return load_e12_arm_set(
        Path(__file__).resolve().parents[1]
        / "products"
        / "deepswe"
        / "e12_arms.yaml"
    )

_EMPTY_PATCH_SHA256 = hashlib.sha256(b"").hexdigest()
DEFAULT_PLANNER_TOOL_CALL_LIMIT = 32
DEFAULT_PLANNER_TOOL_RESULT_BYTES = 262_144
DEFAULT_PLANNER_TOOL_CALL_TRANCHES = (24, 4, 4)
_PLANNER_SEMANTIC_CANDIDATE_LIMIT = (
    resolve_deepswe_plan_policy(DEEPSWE_COMPACT_PLAN_MAX_BUDGET_USD).max_critique_rounds
    + 1
)
_PLANNER_CONDITIONAL_REPAIR_LIMIT = 2
_PLANNER_PHYSICAL_CALL_LIMIT = (
    _PLANNER_SEMANTIC_CANDIDATE_LIMIT
    + _PLANNER_CONDITIONAL_REPAIR_LIMIT
)
_KIMI_PLANNER_RESPONSE_MAX_TOKENS = 16_384
_PLANNER_CUMULATIVE_OUTPUT_TOKENS = (
    _KIMI_PLANNER_RESPONSE_MAX_TOKENS * _PLANNER_PHYSICAL_CALL_LIMIT
)
_REVIEW_SEMANTIC_CANDIDATE_LIMIT = _PLANNER_SEMANTIC_CANDIDATE_LIMIT
_REVIEW_RESPONSE_ATTEMPTS_PER_CANDIDATE = 3
_REVIEW_PHYSICAL_CALL_LIMIT = (
    _REVIEW_SEMANTIC_CANDIDATE_LIMIT
    * _REVIEW_RESPONSE_ATTEMPTS_PER_CANDIDATE
)
_KIMI_REVIEW_RESPONSE_MAX_TOKENS = 32_768
_REVIEW_CUMULATIVE_OUTPUT_TOKENS = (
    _KIMI_REVIEW_RESPONSE_MAX_TOKENS * _REVIEW_PHYSICAL_CALL_LIMIT
)


# Calls, cumulative output tokens and wall seconds of the cascade implementer
# role. The single-call mode reuses the token and wall caps for its one call.
_IMPLEMENTER_ROLE_LIMITS = (12, 160_000, 10_800.0)

# Development calls one plan unit can schedule. The ledger is shared by every
# tier of a task, so above the compact bound each role's ceiling is this
# allowance times the plan policy's largest tier (or slice) count. A gating
# review runs the first pass, its feedback retries, and one tier.py
# review-conflict reconciliation or pre-breach fallback pass (never both); the
# advisory review runs only in the first pass and the retries.
_GATING_REVIEW_PASSES_PER_TIER = 1 + DEEPSWE_REVIEW_POLICY.retry_budget + 1
_ADVISORY_REVIEW_PASSES_PER_TIER = 1 + DEEPSWE_REVIEW_POLICY.retry_budget
# breach.py's round loop: one Breaker review per round; three Judge-backend
# reviews (attack authority, attack entailment, final Judge); and on the
# Defender route the Test Author's first call, missing-file completion, repair
# and missing-node completion, then the production Defender and its one
# recovery shared by the empty and no-progress paths.
_BREACH_BREAKER_REVIEWS_PER_ROUND = 1
_BREACH_JUDGE_REVIEWS_PER_ROUND = 3
_BREACH_DEFENDER_CALLS_PER_ROUND = 6

# ``--single-call``: one implementer invocation per task, captured, replayed
# and graded by the cascade's own code.
SINGLE_CALL_MODE = "single_call"
SINGLE_CALL_SLICE_ID = "single-call"
# Architect's default ``implementer_read_call_limit``; DeepSWE does not
# override it for the cascade implementer.
SINGLE_CALL_READ_CALL_LIMIT = 96
SINGLE_CALL_INSTANCE_ROOT = "single_call_instances"
CASCADE_INSTANCE_ROOT = "instances"
SINGLE_CALL_WRITE_SCOPE_RULE = "top_level_tracked_roots.v2"
# The single call's rule at the consecutive-read limit and the one bridge that
# applies it. Every other backend keeps the stop at that limit. v2: a reply of
# the write-only turn cut at the output limit gets the one bounded write-only
# recovery request.
SINGLE_CALL_READ_LIMIT_WRITE_TURN = {
    "rule": "one_write_only_turn_at_read_limit.v2",
    "bridge": "openai_compat",
}
# The cascade's rule at the same limit and the one bridge that applies it:
# each slice's first implementer call gets the same write-only turn, once,
# only when it has made no accepted write. Every other cascade call except
# the review-feedback retry (below), and every other backend, keeps the stop
# at that limit.
CASCADE_FIRST_CALL_READ_LIMIT_WRITE_TURN = {
    "rule": "one_write_only_turn_at_read_limit_first_call_no_write.v1",
    "bridge": "openai_compat",
}
# The cascade's rule at the same limit for its review-feedback retry calls
# and the one bridge that applies it: each such call gets the same
# write-only turn, once, only when it has made no accepted write in that
# call. The build-feedback retry and every other retry or recovery call keep
# the stop at that limit.
CASCADE_REVIEW_RETRY_READ_LIMIT_WRITE_TURN = {
    "rule": "one_write_only_turn_at_read_limit_review_retry_no_write.v1",
    "bridge": "openai_compat",
}
SINGLE_CALL_SETTLEMENT_SCHEMA = "crucible.deepswe.single-call-settlement.v1"
_SINGLE_CALL_ATTESTATION_TIER_ID = "__deepswe_single_call__"
_SINGLE_CALL_FAILURE_PHASE = "single_call"
_SINGLE_CALL_LIFECYCLE_KEYS = (
    "execution_mode",
    "single_call_operation_id",
    "single_call_classification",
    "single_call_terminal_class",
)
# ``--kept-suite-retry``: each task starts from a kept single-call candidate,
# plays the visible development suite once in a separate checkout, and makes
# at most one further implementer invocation.
KEPT_SUITE_MODE = "kept_suite"
KEPT_SUITE_INSTANCE_ROOT = "kept_suite_instances"
_KEPT_SUITE_FAILURE_PHASE = "kept_suite"
_KEPT_SUITE_RECORD_FAILURE_PHASE = "kept_suite_record"
_KEPT_SUITE_SEED_TIER_ID = "__deepswe_kept_suite_seed__"
_KEPT_SUITE_PLAY_TIER_ID = "__deepswe_kept_suite_play__"
_KEPT_SUITE_RETRY_TIER_ID = "__deepswe_kept_suite_retry__"
KEPT_SUITE_PLAY_DIR = "kept-suite-play"
# The runner values the play's verdict reads; only these are recorded.
_KEPT_SUITE_PLAY_VALUE_KEYS = (
    "dev_verify_baseline_attempted",
    "dev_verify_baseline_passed",
    "dev_verify_baseline_unavailable",
    "dev_verify_infrastructure_unavailable",
    "dev_verify_source_unusable",
    "dev_verify_candidate_incomparable",
    "dev_verify_preexisting_failures",
    "dev_verify_new_failures",
    "dev_verify_worsened_failures",
)


def _execution_mode(args: argparse.Namespace) -> str | None:
    """Return the execution mode word; ``None`` for the cascade."""

    if getattr(args, "kept_suite_retry", None) is not None:
        return KEPT_SUITE_MODE
    return SINGLE_CALL_MODE if getattr(args, "single_call", False) else None


def _planner_output_limit_continuation(args: argparse.Namespace) -> bool:
    """Whether ``--planner-output-limit-continuation on`` was given."""

    return getattr(args, "planner_output_limit_continuation", "off") == "on"


def _planner_source_limit_closing_reply(args: argparse.Namespace) -> bool:
    """Whether ``--planner-source-limit-closing-reply on`` was given."""

    return getattr(args, "planner_source_limit_closing_reply", "off") == "on"


def _instance_root_name(args: argparse.Namespace) -> str:
    """Return the per-task Corpus parent directory of the execution mode."""

    if _execution_mode(args) == KEPT_SUITE_MODE:
        return KEPT_SUITE_INSTANCE_ROOT
    return (
        SINGLE_CALL_INSTANCE_ROOT
        if _execution_mode(args) == SINGLE_CALL_MODE
        else CASCADE_INSTANCE_ROOT
    )


def _single_call_development_budget_policy(
    task_budget_usd: float,
) -> DevelopmentBudgetPolicy:
    """Freeze the one-role, one-call authority of the single-call mode."""

    budget = float(task_budget_usd)
    if not math.isfinite(budget) or budget <= 0:
        raise ValueError("single-call budget policy needs a positive budget")
    _calls, output_tokens, wall_seconds = _IMPLEMENTER_ROLE_LIMITS
    return DevelopmentBudgetPolicy(
        task_budget_usd=budget,
        planning_review_cap_usd=0.0,
        implementation_verifier_reserve_usd=budget * 0.9,
        contingency_usd=budget * 0.1,
        roles=(
            RoleAllocation(
                role="implementer",
                group="implementation_verifier",
                max_calls=1,
                max_output_tokens=output_tokens,
                max_wall_seconds=wall_seconds,
                max_cost_usd=budget,
            ),
        ),
        release_unused_planning_authority=False,
    )


def _deepswe_development_role_limits(
    task_budget_usd: float,
) -> dict[str, tuple[int, int, float]]:
    """Return each development role's task-wide calls, tokens and wall."""

    compact = {
        "implementer": _IMPLEMENTER_ROLE_LIMITS,
        "impl_breaker": (10, 96_000, 7_200.0),
        "breach_defender": (10, 128_000, 10_800.0),
        "breach_judge": (10, 96_000, 7_200.0),
        "diff_scope": (3, 32_000, 1_800.0),
        "tier_completeness": (3, 32_000, 1_800.0),
        "api_contract_fidelity": (3, 32_000, 1_800.0),
        "review_conflict_authority": (3, 32_000, 1_800.0),
    }
    if uses_deepswe_compact_plan_policy(task_budget_usd):
        return compact
    # The figures above are kept as each unit's floor. The plan is not known
    # before planning, so each call ceiling covers what the largest plan the
    # policy accepts can schedule, and tokens and wall scale by the same unit
    # count; the USD caps and protected tails stay the binding authority.
    plan_policy = resolve_deepswe_plan_policy(task_budget_usd)
    tiers = plan_policy.max_total_tiers
    rounds = DEEPSWE_BREACH_POLICY.max_rounds
    per_unit = {
        "implementer": (
            _IMPLEMENTER_ROLE_LIMITS[0], plan_policy.max_total_slices,
        ),
        "impl_breaker": (_BREACH_BREAKER_REVIEWS_PER_ROUND * rounds, tiers),
        "breach_defender": (_BREACH_DEFENDER_CALLS_PER_ROUND * rounds, tiers),
        "breach_judge": (_BREACH_JUDGE_REVIEWS_PER_ROUND * rounds, tiers),
        "diff_scope": (_GATING_REVIEW_PASSES_PER_TIER, tiers),
        "tier_completeness": (_GATING_REVIEW_PASSES_PER_TIER, tiers),
        "api_contract_fidelity": (_ADVISORY_REVIEW_PASSES_PER_TIER, tiers),
        "review_conflict_authority": (compact["review_conflict_authority"][0], tiers),
    }
    review_roles = {*DEEPSWE_REVIEW_POLICY.rubrics, "review_conflict_authority"}
    limits: dict[str, tuple[int, int, float]] = {}
    for role, (calls_now, tokens_now, wall_now) in compact.items():
        unit_calls, units = per_unit[role]
        calls = max(unit_calls, calls_now) * units
        tokens = tokens_now * units
        if role in review_roles:
            # Like the planning reviews: a full-size response on every call
            # must not exhaust tokens before calls.
            tokens = max(tokens, calls * _KIMI_REVIEW_RESPONSE_MAX_TOKENS)
        limits[role] = (calls, tokens, wall_now * units)
    return limits


def _configured_planner_response_max_tokens(
    args: argparse.Namespace,
) -> int | None:
    """Return the planner route's stated per-reply output limit, if any.

    OpenAI-compatible routes state it as ``extra.max_tokens``; Kimi and
    DeepSeek routes as ``extra.max_response_tokens``.
    """

    extra = load_routing(
        config_path=args.backend_config, spec_dir=args.spec,
    ).for_role("architect_planner").extra
    for key in ("max_tokens", "max_response_tokens"):
        value = extra.get(key)
        if type(value) is int and value > 0:
            return value
    return None


def _deepswe_development_budget_policy(
    task_budget_usd: float,
    *,
    planner_count: int = DEFAULT_PLANNER_COUNT,
    planner_response_max_tokens: int | None = None,
    planner_output_limit_continuation: bool = False,
) -> DevelopmentBudgetPolicy:
    """Freeze DeepSWE's shared 40/50/10 role authority for one task.

    ``planner_response_max_tokens`` is the planner route's configured
    per-reply output limit; a limit above 16,384 raises only the planner's
    cumulative output allowance to that limit times its calls.

    ``planner_output_limit_continuation`` (the planner drafts run inside the
    output-limit continuation) sets the planner's cumulative output
    allowance to its calls times its per-reply limit times one plus the
    continuation's bound of consecutive cut replies: room for every planner
    call to end in that many cut replies and its forced closing reply. It
    also multiplies the whole planner role's wall-second allowance by one
    plus that bound. Cut replies separated by a tool call are bounded only by
    the turn limit and ordinary tool-loop output is not derived, so a later
    planner call can still be refused on its output or wall-second
    allowance.
    """

    validate_competition_admission(planner_count, task_budget_usd)
    planner_calls = (
        _PLANNER_PHYSICAL_CALL_LIMIT if planner_count == 1 else 3 * planner_count + 1
    )
    planner_reply_tokens = max(
        _KIMI_PLANNER_RESPONSE_MAX_TOKENS, planner_response_max_tokens or 0,
    )
    planner_output_tokens = max(
        _PLANNER_CUMULATIVE_OUTPUT_TOKENS,
        planner_calls * planner_reply_tokens,
    )
    planner_wall_seconds = 3_600.0
    if planner_output_limit_continuation:
        # Each call may end in up to the bound of cut replies plus its one
        # forced closing reply, each at the per-reply limit; the role's wall
        # allowance scales by the same factor.
        planner_output_tokens = (
            planner_calls * planner_reply_tokens * (1 + OUTPUT_LIMIT_CUT_BOUND)
        )
        planner_wall_seconds = 3_600.0 * (1 + OUTPUT_LIMIT_CUT_BOUND)
    critic_calls = (
        _REVIEW_PHYSICAL_CALL_LIMIT
        if planner_count == 1
        else max(_REVIEW_PHYSICAL_CALL_LIMIT, (3 * planner_count + 2) * 5)
    )
    judge_calls = (
        _REVIEW_PHYSICAL_CALL_LIMIT
        if planner_count == 1
        else max(_REVIEW_PHYSICAL_CALL_LIMIT, (3 * planner_count + 2) * 6 + 4)
    )
    planning_roles = {
        # Independent drafts make one generation call each and may get one
        # guarded correction; a synthesis correction adds one, and a revision
        # of each sent-back draft or of the merged plan adds at most n more.
        # Explicit single-track runs retain their bounded semantic/correction
        # loop. The dollar
        # authority remains shared across the complete task; with more than
        # one planner each draft has its own source ledger.
        "architect_planner": (
            planner_calls,
            planner_output_tokens,
            planner_wall_seconds,
        ),
        # Each draft and optional synthesis, and up to n revised candidates,
        # receives independent review.
        # Comparison is a separate Judge call. Every review owns the same
        # two bounded response repairs. Physical ceilings additionally cover
        # output-length and GLM target-ledger/decision repairs: five Critic
        # attempts, six Judge attempts, and four comparison attempts. Preserve
        # previously declared output and wall authority while the USD cap remains
        # authoritative; private reasoning is billable output on Kimi.
        "architect_critic": (
            critic_calls,
            max(
                _REVIEW_CUMULATIVE_OUTPUT_TOKENS,
                critic_calls * _KIMI_REVIEW_RESPONSE_MAX_TOKENS,
            ),
            3_600.0 if planner_count > 1 else 1_800.0,
        ),
        "architect_judge": (
            judge_calls,
            max(
                _REVIEW_CUMULATIVE_OUTPUT_TOKENS,
                judge_calls * _KIMI_REVIEW_RESPONSE_MAX_TOKENS,
            ),
            3_600.0 if planner_count > 1 else 1_800.0,
        ),
    }
    development_roles = _deepswe_development_role_limits(task_budget_usd)
    planning_cap = float(task_budget_usd) * BENCHMARK_PLANNING_BUDGET_SHARE
    development_reserve = float(task_budget_usd) * 0.50
    contingency = float(task_budget_usd) * 0.10
    development_authority = development_reserve + contingency
    # Preserve the full contingency tail across implementation and breach.
    # Compact tasks reserve a shared Test Author / production Defender tranche
    # so an exact repair dispatch remains reachable after attack authoring.
    # Larger tasks retain the established terminal-review allocation; they do
    # not need the final-only nested-budget closure policy to create capacity.
    # These are protected minimums, not reviewer micro-ceilings: an owner may
    # borrow otherwise-uncommitted implementation/verifier authority while
    # every sibling's outstanding minimum remains unavailable.
    mandatory_tail_minimums = (
        {
            "impl_breaker": float(task_budget_usd) * 0.05,
            "breach_defender": float(task_budget_usd) * 0.03,
            "diff_scope": float(task_budget_usd) * 0.01,
            "tier_completeness": float(task_budget_usd) * 0.01,
        }
        if uses_deepswe_compact_plan_policy(task_budget_usd)
        else {
            "impl_breaker": float(task_budget_usd) * 0.05,
            "diff_scope": float(task_budget_usd) * 0.025,
            "tier_completeness": float(task_budget_usd) * 0.025,
        }
    )
    allocations = tuple(
        RoleAllocation(
            role=role,
            group="planning_review",
            max_calls=limits[0],
            max_output_tokens=limits[1],
            max_wall_seconds=limits[2],
            max_cost_usd=planning_cap,
        )
        for role, limits in sorted(planning_roles.items())
    ) + tuple(
        RoleAllocation(
            role=role,
            group="implementation_verifier",
            max_calls=limits[0],
            max_output_tokens=limits[1],
            max_wall_seconds=limits[2],
            # Implementer is the only development role that may need the
            # planning authority released after implementation admission.
            # The ledger's active group cap and outstanding protected tails
            # remain the tighter per-call authority; this role ceiling merely
            # avoids stranding an otherwise valid one-way transfer.
            max_cost_usd=(
                float(task_budget_usd)
                if role == "implementer"
                else development_authority
            ),
            protected_tail_usd=mandatory_tail_minimums.get(role, 0.0),
        )
        for role, limits in sorted(development_roles.items())
    )
    return DevelopmentBudgetPolicy(
        task_budget_usd=float(task_budget_usd),
        planning_review_cap_usd=planning_cap,
        implementation_verifier_reserve_usd=development_reserve,
        contingency_usd=contingency,
        roles=allocations,
        release_unused_planning_authority=True,
    )


def _deepswe_planning_envelope(
    task_budget_usd: float | None,
    *,
    planner_count: int = DEFAULT_PLANNER_COUNT,
) -> dict[str, Any]:
    """Return the complete budget-derived planning policy identity."""

    compact = uses_deepswe_compact_plan_policy(task_budget_usd)
    policy = resolve_deepswe_plan_policy(task_budget_usd)
    return {
        **benchmark_planning_identity(
            planner_count,
            planning_budget_share=(
                None
                if planner_count == 1 and task_budget_usd is None
                else BENCHMARK_PLANNING_BUDGET_SHARE
            ),
        ),
        "class": (
            "compact_one_tier_one_slice"
            if compact else "standard_feature_decomposition"
        ),
        "compact_max_budget_usd": DEEPSWE_COMPACT_PLAN_MAX_BUDGET_USD,
        "critic_rubric": "plan_critic" if compact else "deepswe_plan_critic",
        "max_total_tiers": policy.max_total_tiers,
        "max_total_slices": policy.max_total_slices,
    }


class _HiddenOraclePersistenceError(RuntimeError):
    """A one-shot verifier result could not reach durable authority."""


class DeepSWEVerifierStatus(StrEnum):
    """Typed infrastructure/domain state for the one-shot hidden verifier."""

    NOT_RUN = "not_run"
    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    # A grade whose verifier command exited with code 1; see
    # ``_nonzero_exit_grade`` for the conditions that admit it.
    RESOLVED_NONZERO_EXIT = "resolved_nonzero_exit"
    UNRESOLVED_NONZERO_EXIT = "unresolved_nonzero_exit"
    TIMEOUT = "timeout"
    COMMAND_FAILED = "command_failed"
    REWARD_MISSING = "reward_missing"
    REWARD_INVALID = "reward_invalid"
    REWARD_MISMATCH = "reward_mismatch"
    PATCH_MISSING = "patch_missing"
    PATCH_MISMATCH = "patch_mismatch"
    PATCH_UNREADABLE = "patch_unreadable"


def _patch_byte_limit_arg(raw: str) -> int:
    try:
        return validate_patch_byte_limit(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def _validate_single_call_args(
    p: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    """Refuse cascade-only knobs and force breach off for ``--single-call``.

    An explicit value equal to a parser default is inert and accepted.
    """

    if not args.implement:
        p.error("--single-call requires --implement")
    budget = args.budget_usd_per_instance
    if budget is None or not budget > 0:
        p.error("--single-call requires a positive --budget-usd-per-instance")
    if args.planner_count != DEFAULT_PLANNER_COUNT:
        p.error("--single-call does not accept --planner-count")
    if args.planner_tool_call_limit != DEFAULT_PLANNER_TOOL_CALL_LIMIT:
        p.error("--single-call does not accept --planner-tool-call-limit")
    if args.planner_tool_result_bytes != DEFAULT_PLANNER_TOOL_RESULT_BYTES:
        p.error("--single-call does not accept --planner-tool-result-bytes")
    if args.replan:
        p.error("--single-call does not accept --replan")
    if _planner_output_limit_continuation(args):
        p.error("--single-call does not accept --planner-output-limit-continuation")
    if _planner_source_limit_closing_reply(args):
        p.error("--single-call does not accept --planner-source-limit-closing-reply")
    if args.diagnostic_cost_policy is not None:
        p.error("--single-call does not accept --diagnostic-cost-policy")
    if args.lifecycle_out is None:
        # The lifecycle row is what keeps a settled ungraded attempt from
        # being called again on resume.
        p.error("--single-call requires --lifecycle-out")
    args.no_include_breach = True


def _validate_kept_suite_args(
    p: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    """Refuse cascade-only knobs and force breach off for ``--kept-suite-retry``.

    An explicit value equal to a parser default is inert and accepted.
    """

    if not args.implement:
        p.error("--kept-suite-retry requires --implement")
    if args.single_call:
        p.error("--kept-suite-retry does not accept --single-call")
    budget = args.budget_usd_per_instance
    if budget is None or not budget > 0:
        p.error("--kept-suite-retry requires a positive --budget-usd-per-instance")
    if args.planner_count != DEFAULT_PLANNER_COUNT:
        p.error("--kept-suite-retry does not accept --planner-count")
    if args.planner_tool_call_limit != DEFAULT_PLANNER_TOOL_CALL_LIMIT:
        p.error("--kept-suite-retry does not accept --planner-tool-call-limit")
    if args.planner_tool_result_bytes != DEFAULT_PLANNER_TOOL_RESULT_BYTES:
        p.error("--kept-suite-retry does not accept --planner-tool-result-bytes")
    if args.replan:
        p.error("--kept-suite-retry does not accept --replan")
    if _planner_output_limit_continuation(args):
        p.error(
            "--kept-suite-retry does not accept --planner-output-limit-continuation"
        )
    if args.diagnostic_cost_policy is not None:
        p.error("--kept-suite-retry does not accept --diagnostic-cost-policy")
    if args.lifecycle_out is None:
        # The lifecycle row is what keeps a settled ungraded retry from being
        # made again on resume.
        p.error("--kept-suite-retry requires --lifecycle-out")
    args.no_include_breach = True


def _validate_kept_suite_dir(
    p: argparse.ArgumentParser,
    args: argparse.Namespace,
) -> None:
    """Refuse a kept-record folder that is absent or overlaps the run's roots.

    Runs on resolved paths. The record folder must not lie inside, equal or
    contain the ``--spec`` root or the dataset folder (whose task folders
    hold material a model must never see). No message prints a path.
    """

    kept = Path(args.kept_suite_retry)
    if not kept.is_dir():
        p.error("--kept-suite-retry requires an existing directory")
    dataset = Path(args.dataset)
    dataset_root = dataset if dataset.is_dir() else dataset.parent
    for other in (Path(args.spec), dataset_root):
        if kept == other or kept.is_relative_to(other) or other.is_relative_to(kept):
            p.error("--kept-suite-retry must not overlap --spec or --dataset")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="crucible-workflow-deepswe")
    p.add_argument(
        "--spec", required=True, type=Path,
        help="Corpus-shaped spec directory. Per-task Corpora land "
             "under <spec>/instances/<task_id>/corpus/; run artifacts "
             "(summary.json) land under <spec>/runs/<ts>_deepswe_*/.",
    )
    p.add_argument(
        "--dataset", required=True, type=Path,
        help="Path to the deep-swe clone's tasks/manifest.json. Fetch "
             "out-of-band: `git clone "
             "https://github.com/datacurve-ai/deep-swe.git`.",
    )
    # Filters.
    p.add_argument(
        "--task-id", action="append", default=[],
        help="Whitelist by task_id; repeatable. Empty (default) = "
             "no task-id filter.",
    )
    p.add_argument(
        "--repo", action="append", default=[],
        help="Whitelist by repo (owner/name short form, e.g. "
             "``abs-lang/abs``); repeatable.",
    )
    p.add_argument(
        "--language", action="append", default=[],
        help="Whitelist by language (typescript / python / go / rust / "
             "javascript); case-insensitive; repeatable.",
    )
    p.add_argument(
        "--category", action="append", default=[],
        help="Whitelist by category (feature_request / bugfix / "
             "enhancement); repeatable.",
    )
    p.add_argument(
        "--limit", type=int, default=None,
        help="Cap the post-filter task count (default: no cap).",
    )
    # Mode flags (mutually exclusive).
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--list", action="store_true", dest="list_only",
        help="Print the filtered task list (task_id\\trepo\\tlanguage"
             "\\tcategory) and exit. No cascade work.",
    )
    mode.add_argument(
        "--dry-run", action="store_true",
        help="Print the per-task plan (one line per task) without "
             "running any cascade work. Useful for validating filters "
             "+ counts before kicking a sweep.",
    )
    mode.add_argument(
        "--implement", action="store_true",
        help="Run the cascade per task (plan → tier → breach → review "
             "→ verify) in a serial task loop.",
    )
    # --single-call and --kept-suite-retry (below) are the alternative
    # executions; both are captured and graded by the cascade's own code.
    p.add_argument(
        "--single-call", action="store_true", dest="single_call",
        help="With --implement: attempt each task with ONE implementer "
             "invocation (no planning, critic, judge, breach, tier review, "
             "visible-test feedback or retry) and capture, replay and grade "
             "it with the cascade's own code. Requires a positive "
             "--budget-usd-per-instance and --lifecycle-out. Use a --spec "
             "root and --lifecycle-out file of its own.",
    )
    p.add_argument(
        "--kept-suite-retry", type=Path, default=None, dest="kept_suite_retry",
        metavar="DIR",
        help="With --implement: start each task from the candidate a "
             "--single-call run kept for it (read from DIR/<task_id>/), "
             "play the visible development suite on it once in a separate "
             "checkout and container, and make at most ONE further "
             "implementer invocation, only when that play shows new or "
             "worsened failures; the result is captured, replayed and "
             "graded with the cascade's own code. Requires a positive "
             "--budget-usd-per-instance and --lifecycle-out; refuses "
             "--single-call and the planner options. Use a --spec root and "
             "--lifecycle-out file of its own.",
    )
    # Cascade knobs.
    p.add_argument(
        "--backend-config", type=Path, default=None,
        help="Path to a backend routing YAML overriding discovery.",
    )
    p.add_argument(
        "--budget-usd", type=nonnegative_budget_arg, default=None,
        help="Aggregate USD budget across the whole sweep. Workers "
             "halt the next task launch when cumulative cost reaches "
             "this floor.",
    )
    p.add_argument(
        "--budget-usd-per-instance", type=positive_budget_arg, default=None,
        help="Per-task USD cap applied independently to each cascade.",
    )
    p.add_argument(
        "--max-turns", type=positive_int_arg, default=90,
        help="Turn limit of every planner and implementer invocation, "
             "including the one --single-call invocation and the one "
             "--kept-suite-retry invocation (default 90). "
             "Default 90 gives the planner headroom to finish "
             "investigating and emit a TierDAG before the cap.",
    )
    p.add_argument(
        "--planner-count", type=planner_count_arg, default=DEFAULT_PLANNER_COUNT,
        help="Independent plans per task (default: 3), sharing that task's "
             "planning and total USD authority. Use 1 explicitly for the "
             "single-track refinement or diagnostic-cost mode.",
    )
    add_backend_limit_args(p)
    p.add_argument(
        "--planner-tool-call-limit",
        type=positive_int_arg,
        default=DEFAULT_PLANNER_TOOL_CALL_LIMIT,
        help="Hard per-planner ceiling on planner source-tool dispatches "
             f"(default: {DEFAULT_PLANNER_TOOL_CALL_LIMIT}).",
    )
    p.add_argument(
        "--planner-tool-result-bytes",
        type=positive_int_arg,
        default=DEFAULT_PLANNER_TOOL_RESULT_BYTES,
        help="Hard per-planner cumulative UTF-8 ceiling on successful planner "
             "source-tool payload bytes; workflow control/error annotations "
             f"are excluded (default: {DEFAULT_PLANNER_TOOL_RESULT_BYTES}). "
             "With more than one planner, each draft's ceiling is clamped "
             "so it plus the 16 KiB tool-control allowance fits the draft's "
             "262,144-byte context (245,760).",
    )
    p.add_argument(
        "--max-patch-bytes",
        type=_patch_byte_limit_arg,
        default=configured_patch_byte_limit(),
        help="Absolute candidate/model.patch byte cap (default: 64 MiB; "
             "bounded above by 512 MiB).",
    )
    p.add_argument(
        "--no-include-breach", action="store_true",
        help="Disable the breach loop for this run. Default ON via "
             "DEEPSWE_BREACH_POLICY.enabled=True.",
    )
    p.add_argument(
        "--go-test-file-deps", choices=("on", "off"), default="on",
        help="Check that every Go test file the cascade adds builds without "
             "the other added test files (benchmark product only; "
             "default: on).",
    )
    p.add_argument(
        "--planner-output-limit-continuation", choices=("on", "off"),
        default="off",
        help="on: each independent planner draft call goes on after a reply "
             "cut at its output limit without a tool call, up to the "
             "adapter's bound of consecutive cut replies, and the planner "
             "role's cumulative output and wall-second allowances are "
             "derived from that bound; requires "
             "--planner-count 2 or more; bound in the task checkpoint "
             "(default: off).",
    )
    p.add_argument(
        "--planner-source-limit-closing-reply", choices=("on", "off"),
        default="off",
        help="on: an independent planner draft whose source tool call is "
             "denied at its source tool-call limit gets one closing reply "
             "without tools on an adapter that gives it, kept only when the "
             "strict plan decode accepts it; requires "
             "--planner-output-limit-continuation on; no allowance moves; "
             "bound in the task checkpoint (default: off).",
    )
    p.add_argument(
        "--replan", action="store_true",
        help="Regenerate each task's plan. Accepted plans are otherwise "
             "reused only when their saved execution and planning policy "
             "match this run. Completed task checkpoints still require --rerun.",
    )
    p.add_argument(
        "--rerun", action="store_true",
        help="Re-execute every selected task even when its canonical "
             "checkpoint is reusable.",
    )
    p.add_argument(
        "--rerun-status", action="append", default=[], choices=(
            "candidate_failed", "cascade_error", "pristine_replay_failed",
            "resolved", "setup_failed", "storage_quota_exceeded",
            "toolchain_unavailable",
            "unresolved", "verification_failed", "verification_incomplete",
        ),
        help="Re-execute checkpoints with this status; repeatable. "
             "Pre-oracle infrastructure statuses retry by default; hidden "
             "oracle statuses require this flag or --rerun.",
    )
    p.add_argument(
        "--lifecycle-out", type=Path, default=None,
        help="If set, checkpoint one durable lifecycle record per task "
             "(`{task_id, ext_id, status, rc, wall_seconds, ...}`) "
             "in JSONL format. Repeated runs repair a torn tail, skip "
             "already-recorded task identities, and never add duplicate "
             "rows. This is a LIFECYCLE report, not a "
             "leaderboard predictions JSONL — model.patch capture "
             "from /logs/artifacts/model.patch is a separate "
             "concern not exposed by this flag.",
    )
    # Disk-headroom override.
    p.add_argument(
        "--skip-disk-check", action="store_true",
        help="Skip the free-disk floor check. Equivalent to setting "
             "CRUCIBLE_DEEPSWE_SKIP_DISK_CHECK=1.",
    )
    args = p.parse_args(argv)
    validate_backend_limit_args(p, args)
    if args.kept_suite_retry is not None:
        _validate_kept_suite_args(p, args)
    if args.single_call:
        _validate_single_call_args(p, args)
    if args.diagnostic_cost_policy is not None and args.planner_count != 1:
        p.error("diagnostic cost policy requires explicit --planner-count 1")
    if _planner_output_limit_continuation(args) and args.planner_count < 2:
        p.error(
            "--planner-output-limit-continuation on requires --planner-count "
            "2 or more"
        )
    if (
        _planner_source_limit_closing_reply(args)
        and not _planner_output_limit_continuation(args)
    ):
        p.error(
            "--planner-source-limit-closing-reply on requires "
            "--planner-output-limit-continuation on"
        )
    if args.implement and args.planner_count > 1:
        assigned = _resolve_child_budget(
            aggregate_budget=args.budget_usd,
            spent_usd=0.0,
            per_instance_budget=args.budget_usd_per_instance,
        )
        # A zero aggregate sweep cap is an intentional no-launch terminal.
        # Every competition actually admitted still needs positive authority.
        if assigned != 0.0:
            try:
                validate_competition_admission(args.planner_count, assigned)
            except ValueError as exc:
                p.error(str(exc))
    if args.diagnostic_cost_policy is not None and (args.rerun or args.rerun_status):
        p.error("diagnostic upper-bound pilot requires a fresh task, not a rerun")
    # Establish trusted path roots once. Downstream secure dirfd/openat reads
    # reject relative roots rather than re-resolving attacker-controlled paths.
    for field in (
        "spec", "dataset", "backend_config", "lifecycle_out", "kept_suite_retry",
    ):
        value = getattr(args, field, None)
        if value is not None:
            setattr(args, field, Path(value).expanduser().resolve())
    if args.kept_suite_retry is not None:
        _validate_kept_suite_dir(p, args)
    return args


def _load_and_filter(args: argparse.Namespace) -> tuple[DeepSWEInstance, ...]:
    """Load the dataset + apply CLI filters. Returns the filtered
    tuple. Raises on dataset-load failure; explicit filter
    mismatches return an empty tuple (caller handles)."""
    instances = load_dataset(args.dataset)
    return filter_instances(
        instances,
        task_ids=args.task_id or None,
        repos=args.repo or None,
        languages=args.language or None,
        categories=args.category or None,
        limit=args.limit,
    )


def _open_or_create_corpus(spec_dir: Path) -> Corpus:
    """Open the workspace-level Corpus, materializing a minimal
    Spec if none exists (so per-task chains have a valid version=0
    to anchor onto). Mirrors the swebench worker's behavior.

    Uses ``Corpus.put_spec`` (not ``put_record``) because the
    cascade reads ``latest_spec`` via the versions/ index, not by
    listing the artifacts/specs/ dir. ``put_spec`` writes BOTH
    the content-hashed artifact AND the versions/v<N>_<hash>.json
    pointer; ``put_record(spec, kind='specs')`` only writes the
    former and leaves the cascade saying "no spec manifest found
    under .../versions".
    """
    spec_dir.mkdir(parents=True, exist_ok=True)
    corpus = Corpus(spec_dir)
    if corpus.latest_spec() is None:
        synthetic = Spec(
            version=0, parent=None, root=None, schema_version=1,
            project_context=ProjectContext(
                project="deepswe", repo_url="https://deep-swe/",
                base_commit="0" * 40,
                branch=None, submodule_path=None, runners={},
            ),
            execution=None,
            intent="DeepSWE workflow root spec (auto-synthesized).",
            constraints=(),
            done_criteria=(),
            plan_policy=None,
        )
        corpus.put_spec(synthetic)
    return corpus


def _list_mode(filtered: tuple[DeepSWEInstance, ...]) -> int:
    for inst in filtered:
        print(f"{inst.task_id}\t{inst.repo}\t{inst.language}\t{inst.category}")
    return 0


def _dry_run_mode(filtered: tuple[DeepSWEInstance, ...]) -> int:
    """Per-task plan summary: task_id, image, base_commit, language,
    category, instruction byte size. No actual cascade work — useful
    for filter validation before a sweep."""
    print(f"# DeepSWE dry-run plan: {len(filtered)} tasks")
    for inst in filtered:
        print(
            f"{inst.task_id}\t{inst.docker_image}\t"
            f"{inst.base_commit_hash[:12]}\t{inst.language}\t"
            f"{inst.category}\t"
            f"instruction={len(inst.instruction)}B"
        )
    return 0


def _resolve_child_budget(
    per_instance_budget: float | None,
    aggregate_budget: float | None,
    spent_usd: float,
) -> float | None:
    """Return the tighter per-task cap after prior aggregate spend."""

    remaining = (
        None
        if aggregate_budget is None
        else max(0.0, aggregate_budget - spent_usd)
    )
    if per_instance_budget is None:
        return remaining
    if remaining is None:
        return per_instance_budget
    return min(per_instance_budget, remaining)


def _build_run_architect_kwargs(
    *,
    args: argparse.Namespace,
    inst: DeepSWEInstance,
    instance_spec_dir: Path,
    container_id: str,
    instance_log_dir: Path,
    host_workspace: Path,
    baseline_container_id: str | None = None,
    restart: bool = False,
    budget_usd: float | None = None,
    execution_fingerprint: str | None = None,
) -> dict[str, Any]:
    """Compose the kwargs run_architect needs for one DeepSWE task.

    deepswe_metadata is plumbed through ``extra_parameters`` so:

    - ``deepswe_dev_verify`` (the per-round breach gate) can read the
      task's ``language`` to pick the project-native test command and
      docker-exec into the authoring container.
    - ``deepswe_verifier`` (the final dataset gate) can docker-exec
      into the verifier container and read the v1.0 ``reward.txt`` or v1.1
      ``reward.json`` artifact from the right host logs dir.

    Mutation settlement is deliberately not conveyed through that opaque
    runner mapping. ``checkpoint_hook`` is a typed product-owned adapter, so
    Architect never inspects DeepSWE metadata or proof semantics.

    ``cwd`` is set to ``host_workspace`` (NOT ``instance_spec_dir``):
    the host workspace is the ``/app``-mirrored git repo, so
    ``assay.implement``'s ``git diff`` capture sees the implementer's
    actual edits and the planner's read-only source tools (rooted at
    ``repo_root = cwd``) inspect the code rather than the Corpus folder.
    ``spec`` stays the Corpus dir so ``latest_spec`` resolves.
    This mirrors SWE-bench, which passes ``spec=instance_corpus_dir``
    + ``cwd=str(workspace)`` as two distinct dirs.
    """
    if baseline_container_id is not None:
        # The ordinary cascade and the standalone quality launcher share this
        # exact closed projection.  Keep the legacy no-baseline helper shape
        # below for tests and callers that do not run differential verification.
        deepswe_metadata = build_development_preflight_parameters(
            instance=inst,
            candidate_container_id=container_id,
            baseline_container_id=baseline_container_id,
            logs_dir=instance_log_dir,
            max_patch_bytes=args.max_patch_bytes,
        )["deepswe_metadata"]
    else:
        deepswe_metadata = {
            "container_id": container_id,
            "logs_dir": str(instance_log_dir),
            # Dispatch key for deepswe_dev_verify's per-language test
            # command. Threaded here because the DeepSWE starter spec
            # carries no LanguagesConstraint, so _build_verify's
            # languages-injection path never fires.
            "language": inst.language,
            # Carry the task_id + ext_id for traceability in lifecycle
            # events and Measurement raw payloads.
            "task_id": inst.task_id,
            "ext_id": inst.ext_id,
            # Bounds every Tier/Architect settlement capture before persistence.
            "max_patch_bytes": args.max_patch_bytes,
        }
        # Preserve the pre-existing no-baseline helper contract.
        dev_verify_command = resolve_dev_verify_command(
            task_id=inst.task_id, repo=inst.repo,
        )
        if dev_verify_command:
            deepswe_metadata["dev_verify_command"] = dev_verify_command
    breach_policy = resolve_deepswe_breach_policy(
        enabled=not args.no_include_breach,
    )
    effective_task_budget = (
        args.budget_usd_per_instance
        if budget_usd is None
        else budget_usd
    )
    planning_envelope = _deepswe_planning_envelope(
        effective_task_budget, planner_count=args.planner_count,
    )
    return dict(
        spec=instance_spec_dir,
        cwd=str(host_workspace),
        backend_config=args.backend_config,
        budget_usd=effective_task_budget,
        backend_limit_mode=args.backend_limit_mode,
        backend_limit_deadline_seconds=(
            args.backend_limit_deadline_seconds
        ),
        diagnostic_cost_policy=getattr(args, "diagnostic_cost_policy", None),
        development_budget_policy=(
            _deepswe_development_budget_policy(
                effective_task_budget, planner_count=args.planner_count,
                planner_response_max_tokens=(
                    _configured_planner_response_max_tokens(args)
                ),
                planner_output_limit_continuation=(
                    _planner_output_limit_continuation(args)
                ),
            )
            if effective_task_budget is not None
            and effective_task_budget > 0
            else None
        ),
        max_turns=args.max_turns,
        planner_count=args.planner_count,
        planning_policy=BenchmarkPlanningPolicy(
            planner_count=args.planner_count,
            planning_budget_share=planning_envelope["planning_budget_share"],
            execution_fingerprint=execution_fingerprint,
        ),
        planner_tool_call_limit=args.planner_tool_call_limit,
        planner_tool_result_bytes=args.planner_tool_result_bytes,
        planner_tool_call_tranches=(
            (args.planner_tool_call_limit,)
            if args.planner_count > 1
            else (
                DEFAULT_PLANNER_TOOL_CALL_TRANCHES
                if args.planner_tool_call_limit
                == sum(DEFAULT_PLANNER_TOOL_CALL_TRANCHES)
                else None
            )
        ),
        include_review=True,
        # The ordinary feature-work critic enforces decomposed increments.
        # Under the explicitly compact task envelope, the persisted
        # PlanPolicy instead requires one complete tier/slice, so use the
        # generic Critic: asking the feature critic to split the only allowed
        # slice would make the policy internally contradictory.
        critic_rubric=str(planning_envelope["critic_rubric"]),
        # Benchmark planning must ground proposed paths and symbols in the
        # task checkout. Architect attaches only build_source_tools under its
        # read_only capability; SDK-native/write tools remain unavailable.
        enable_source_tools=True,
        replan=args.replan,
        # The host workspace is populated fresh from the image on every
        # attempt. Existing Corpus implementations belong to an earlier
        # workspace and therefore must be replayed, never resume-skipped.
        restart=restart,
        # This capability is intentionally programmatic-only. The worker has
        # just repopulated the bind-mounted workspace from the immutable image,
        # so old later-tier Corpus records are audit lineage, not live bytes.
        fresh_lineage=restart,
        breach_policy=breach_policy,
        review_policy=DEEPSWE_REVIEW_POLICY,
        breach_issue_text=inst.instruction,
        extra_parameters={"deepswe_metadata": deepswe_metadata},
        # Architect observes only generic checkpoint coordinates. DeepSWE owns
        # mutation-journal semantics, patch bounds, and the stronger clean
        # zero-tier proof through this opaque product hook.
        checkpoint_hook=DeepSWEArchitectCheckpointHook(
            task_id=inst.task_id,
            ext_id=inst.ext_id,
            expected_base_commit=inst.base_commit_hash,
            max_patch_bytes=args.max_patch_bytes,
        ),
        impl_system_prompt=DEEPSWE_SYSTEM_PROMPT,
        # The authoring container bind-mounts a SINGLE host workspace at
        # /app for the whole instance, so every landed slice's writes
        # (plus breach-round mutations) persist on disk across tiers
        # within a run. Tell the cascade not to re-apply dependency diffs
        # between tiers — the workspace already is the accumulated state;
        # re-applying double-applies and hard-fails (the tier-handoff bug
        # the adaptix pilot surfaced 2026-06-13).
        #
        # Within this invocation the bind-mounted workspace persists across
        # tiers. Across invocations ``restart=True`` replays all slices into
        # the newly populated workspace (see above).
        persistent_workspace=True,
        # Each slice's first implementer call runs to the implementer's wall
        # per plan unit; every other call keeps the per-call wall.
        implementer_main_call_wall_seconds=_IMPLEMENTER_ROLE_LIMITS[2],
        # Each slice's first implementer call gets the one write-only turn at
        # the read limit when it has made no accepted write
        # (CASCADE_FIRST_CALL_READ_LIMIT_WRITE_TURN).
        implementer_first_call_read_limit_write_turn=True,
        # Each review-feedback retry call gets the same turn when it has made
        # no accepted write in that call
        # (CASCADE_REVIEW_RETRY_READ_LIMIT_WRITE_TURN).
        implementer_retry_read_limit_write_turn=True,
        # Passed only when on, so Architect is called exactly as before.
        **(
            {"planner_output_limit_continuation": True}
            if _planner_output_limit_continuation(args)
            else {}
        ),
        **(
            {"planner_source_limit_closing_reply": True}
            if _planner_source_limit_closing_reply(args)
            else {}
        ),
    )


def _run_dev_verify_preflight(
    *,
    spec: Spec,
    cwd: Path,
    baseline_cwd: Path,
    log_dir: Path,
    journal_root: Path,
    extra_parameters: dict[str, Any],
    restoration_callback: (
        Callable[[DevelopmentPreflightRestorationReceipt], None] | None
    ) = None,
    entry_replay_callback: Callable[[dict[str, Any]], None] | None = None,
    clean_listing_callback: Callable[[dict[str, Any]], None] | None = None,
):
    """Compatibility seam for the extracted provider-free preflight."""

    return run_development_verifier_preflight(
        spec=spec,
        candidate_workspace=cwd,
        baseline_workspace=baseline_cwd,
        log_dir=log_dir,
        journal_root=journal_root,
        extra_parameters=extra_parameters,
        restoration_callback=restoration_callback,
        entry_replay_callback=entry_replay_callback,
        clean_listing_callback=clean_listing_callback,
    )


def _gate_created_paths_summary(
    restorations: list[DevelopmentPreflightRestorationReceipt],
) -> tuple[tuple[str, ...], dict[str, object]]:
    """Return the candidate's gate-created paths and their summary entries.

    The summary lists at most as many paths as a gate run can be bound to
    and escapes a name that is not valid UTF-8, so it stays bounded and every
    JSON writer can encode it; ``gate_created_path_count`` is the full count.
    """

    from crucible.products.deepswe.runners import (  # noqa: PLC0415
        deepswe_dev_verify,
    )

    # The candidate checkout is the first workspace of a receipt.
    paths = (
        restorations[-1].workspaces[0].gate_created_paths
        if restorations
        else ()
    )
    return paths, {
        "gate_created_paths": [
            path.encode("utf-8", "backslashreplace").decode("utf-8")
            for path in paths[: deepswe_dev_verify.MAX_GATE_CREATED_PATHS]
        ],
        "gate_created_path_count": len(paths),
        "gate_created_paths_bound": False,
    }


def _gate_rewritten_paths_summary(
    restorations: list[DevelopmentPreflightRestorationReceipt],
) -> tuple[tuple[str, ...], int, dict[str, object]]:
    """Return the candidate's same-content rewrites, their bytes and summary.

    The summary is bounded and JSON-safe like the created-path summary and
    names paths only, never content; ``gate_rewritten_path_count`` is the
    full count.
    """

    from crucible.workflows import _mutation_journal  # noqa: PLC0415

    # The candidate checkout is the first workspace of a receipt.
    candidate = restorations[-1].workspaces[0] if restorations else None
    paths = candidate.gate_rewritten_paths if candidate is not None else ()
    file_bytes = (
        candidate.gate_rewritten_file_bytes if candidate is not None else 0
    )
    return paths, file_bytes, {
        "gate_rewritten_paths": [
            path.encode("utf-8", "backslashreplace").decode("utf-8")
            for path in paths[: _mutation_journal.MAX_RECORDED_TRACKED_REWRITES]
        ],
        "gate_rewritten_path_count": len(paths),
        "gate_rewritten_paths_bound": False,
    }


def _clean_infrastructure_provenance_from_runner(
    runner: Any,
) -> dict[str, object] | None:
    """Extract only bounded clean-probe evidence from trusted runner stdout."""

    from crucible.products.deepswe.runners import (  # noqa: PLC0415
        deepswe_dev_verify,
    )

    try:
        payload = json.loads(runner.raw_output.decode("utf-8"))
    except (
        AttributeError,
        RecursionError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ):
        return None
    raw = (
        payload.get(deepswe_dev_verify.CLEAN_INFRASTRUCTURE_PROVENANCE_KEY)
        if isinstance(payload, dict)
        else None
    )
    if not isinstance(raw, dict) or set(raw) != {
        "schema_version",
        "language",
        "command_sha256",
        "flags",
    }:
        return None
    flags = raw.get("flags")
    if (
        raw.get("schema_version")
        != deepswe_dev_verify.CLEAN_INFRASTRUCTURE_PROVENANCE_SCHEMA
        or not isinstance(raw.get("language"), str)
        or not isinstance(raw.get("command_sha256"), str)
        or re.fullmatch(r"[0-9a-f]{64}", raw["command_sha256"]) is None
        or not isinstance(flags, dict)
        or set(flags)
        != set(deepswe_dev_verify.PROVENANCE_INFRASTRUCTURE_FLAGS)
        or any(type(value) is not bool for value in flags.values())
    ):
        return None
    return {
        "schema_version": raw["schema_version"],
        "language": raw["language"],
        "command_sha256": raw["command_sha256"],
        "flags": dict(flags),
    }


_RUNNER_OUTCOME_MARKER = "\n[crucible dev-verify outcome]\nparser="


def _clean_parser_kind_from_runner(runner: Any) -> str | None:
    """Return the suite parser the trusted clean preflight runner recorded.

    The runner appends its outcome trailer after the bounded project output,
    so the last marker is the runner's own.
    """

    try:
        payload = json.loads(runner.raw_output.decode("utf-8"))
    except (
        AttributeError,
        RecursionError,
        UnicodeDecodeError,
        json.JSONDecodeError,
    ):
        return None
    raw_output = payload.get("raw_output") if isinstance(payload, dict) else None
    if not isinstance(raw_output, str):
        return None
    start = raw_output.rfind(_RUNNER_OUTCOME_MARKER)
    if start < 0:
        return None
    parser_kind = raw_output[start + len(_RUNNER_OUTCOME_MARKER):].split(
        "\n", 1
    )[0]
    if re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", parser_kind) is None:
        return None
    return parser_kind


_VERIFIER_OBSERVABILITY_FIELDS = (
    "command_returncode",
    "baseline_test_returncode",
    "new_test_returncode",
    "diagnostics_persisted",
    "verifier_stdout_bytes",
    "verifier_stderr_bytes",
    "verifier_stdout_truncated",
    "verifier_stderr_truncated",
)

_VERIFIER_BOOLEAN_KPI_FIELDS = frozenset({
    "diagnostics_persisted",
    "verifier_stdout_truncated",
    "verifier_stderr_truncated",
})


def _optional_kpi_bool(value: Any) -> bool | None:
    if value in (0, 0.0, False):
        return False
    if value in (1, 1.0, True):
        return True
    return None


def _run_dataset_verify(
    inst: DeepSWEInstance,
    *,
    container_id: str,
    instance_log_dir: Path,
) -> dict[str, Any]:
    """Run the authoritative dataset gate ONCE against a verifier container.

    The returned verdict retains the legacy ``verify_returncode`` and ``rc``
    fields while also carrying bounded command diagnostics and explicit
    baseline/new-test return codes from the runner.

    This is the only place the hidden ``/tests/test.sh`` runs. It is
    invoked AFTER the cascade — the cascade itself uses the
    ``dev_verify`` gate against the authoring container (no
    ``/tests``), so the dataset verdict here is independent of any
    per-round adversarial tests the Defender authored.

    Drives ``deepswe_verifier.main`` directly via in-memory stdio
    rather than the runner subprocess plumbing: the worker already
    holds the live verifier ``container_id`` + ``logs_dir``, so the
    BenchConfig is trivial to construct and we avoid re-resolving
    runners.
    """
    import io  # noqa: PLC0415

    from crucible.products.deepswe.runners import (  # noqa: PLC0415
        deepswe_verifier,
    )

    bench_config = json.dumps({
        "parameters": {
            "role": "verify",
            "deepswe_metadata": {
                "container_id": container_id,
                "logs_dir": str(instance_log_dir),
                "defer_reward_read": True,
            },
        },
    })
    out = io.StringIO()
    rc = deepswe_verifier.main(io.StringIO(bench_config), out)
    values: dict[str, Any] = {}
    try:
        payload = json.loads(out.getvalue() or "{}")
        values = payload.get("values", {}) if isinstance(payload, dict) else {}
    except json.JSONDecodeError:
        values = {}
    command_returncode = values.get("command_returncode")
    legacy_returncode = values.get("verify_returncode")
    if command_returncode is None:
        command_returncode = legacy_returncode
    if legacy_returncode is None:
        legacy_returncode = command_returncode
    verdict: dict[str, Any] = {
        "rc": int(rc),
        "reward": None,
        "resolved": None,
        "command_returncode": command_returncode,
        "verify_returncode": legacy_returncode,
        "reward_pending": bool(values.get("reward_pending")),
        "reward_valid": False,
        "reward_state": "pending_stop_validation",
    }
    for field in _VERIFIER_OBSERVABILITY_FIELDS:
        if field == "command_returncode":
            continue
        value = values.get(field)
        if field in _VERIFIER_BOOLEAN_KPI_FIELDS:
            value = _optional_kpi_bool(value)
        verdict[field] = value
    verdict["verifier_status"] = _dataset_verifier_status(verdict).value
    return verdict


def _dataset_verifier_status(
    verdict: dict[str, Any],
) -> DeepSWEVerifierStatus:
    """Classify hidden verifier domain and infrastructure separately."""

    command_returncode = verdict.get("command_returncode")
    if command_returncode is None:
        command_returncode = verdict.get("verify_returncode")
    try:
        ended_at_limit = float(command_returncode) == 124
    except (TypeError, ValueError, OverflowError):
        ended_at_limit = False
    if ended_at_limit:
        # A command stopped at its time limit is a time-out whatever state
        # its reward artifact was left in; the reward fields keep that state.
        # Only the exact code 124: a fractional code is never rounded to it.
        return DeepSWEVerifierStatus.TIMEOUT
    reward_state = verdict.get("reward_state")
    if reward_state == "missing":
        return DeepSWEVerifierStatus.REWARD_MISSING
    if reward_state == "mismatch":
        return DeepSWEVerifierStatus.REWARD_MISMATCH
    if reward_state in {"invalid", "unreadable"}:
        return DeepSWEVerifierStatus.REWARD_INVALID
    try:
        command_rc = int(float(command_returncode))
    except (TypeError, ValueError):
        return DeepSWEVerifierStatus.COMMAND_FAILED
    if command_rc == 124:
        return DeepSWEVerifierStatus.TIMEOUT
    if command_rc != 0:
        if float(command_returncode) != command_rc:
            # A fractional code is not an exit code; never round it to one.
            return DeepSWEVerifierStatus.COMMAND_FAILED
        return _nonzero_exit_grade(verdict, command_rc)
    reward_valid = verdict.get(
        "reward_valid",
        verdict.get("reward") in (0, 0.0, 1, 1.0),
    )
    if (
        reward_valid
        and verdict.get("reward") == 1.0
        and verdict.get("resolved") == 1.0
        and int(verdict.get("rc", 1)) == 0
    ):
        return DeepSWEVerifierStatus.RESOLVED
    if (
        reward_valid
        and verdict.get("reward") == 0.0
        and verdict.get("resolved") == 0.0
    ):
        return DeepSWEVerifierStatus.UNRESOLVED
    return DeepSWEVerifierStatus.COMMAND_FAILED


def _nonzero_exit_grade(
    verdict: dict[str, Any],
    command_rc: int,
) -> DeepSWEVerifierStatus:
    """Classify a verifier command that exited non-zero, not by timeout.

    Such a run is a grade only when every one of these holds: the command
    exited with exactly 1 and the runner reports the same code; the reward is
    a valid ``reward.json`` bound to the whitelist, so it carries counts; the
    grader applied the candidate patch; the reward agrees with ``resolved``
    and with the reward its counts earn; and the workflow proved no reward
    artifact existed before it started the verifier. The grade keeps its own
    verifier status so the non-zero exit stays visible. Every other non-zero
    exit is ``command_failed``.
    """

    failed = DeepSWEVerifierStatus.COMMAND_FAILED
    if command_rc != 1:
        return failed
    try:
        runner_rc = int(verdict.get("rc"))
    except (TypeError, ValueError):
        return failed
    if runner_rc != command_rc:
        return failed
    if (
        verdict.get("reward_state") != "valid"
        or verdict.get("reward_valid") is not True
        or verdict.get("reward_absent_before_invocation") is not True
    ):
        return failed
    reward_counts = verdict.get("reward_counts")
    if reward_counts is None:
        return failed
    try:
        counts = RewardCounts.from_payload(reward_counts)
    except (TypeError, ValueError):
        return failed
    if counts.apply_failed:
        return failed
    reward = verdict.get("reward")
    if (
        reward not in (0.0, 1.0)
        or verdict.get("resolved") != reward
        or counts.earned_reward != reward
    ):
        return failed
    if reward == 1.0:
        return DeepSWEVerifierStatus.RESOLVED_NONZERO_EXIT
    return DeepSWEVerifierStatus.UNRESOLVED_NONZERO_EXIT


def _validate_stopped_verifier_reward(
    verdict: dict[str, Any],
    *,
    instance_log_dir: Path,
    test_inventory: RewardTestInventory | None,
    reward_absent_before_invocation: bool = False,
) -> dict[str, Any]:
    """Re-read reward evidence after strict verifier quiescence.

    The runner deliberately does not open the reward path. The workflow trusts
    only this descriptor-relative, bounded read after Docker has proven the
    verifier stopped, and derives both reward KPIs from that exact token.

    ``test_inventory`` is the whitelist the private tests snapshot declares,
    or ``None`` when it declares none. The artifact must be the kind that
    snapshot's grader writes: a ``reward.json`` whose totals are the whitelist
    sizes when one is declared, a count-less ``reward.txt`` token otherwise.
    Any other artifact is a ``mismatch`` and carries no reward.

    ``reward_absent_before_invocation`` is true only when the workflow removed
    any earlier reward artifact and proved none existed before it started the
    verifier. It is stored on the verdict as a bool; a non-zero verifier exit
    can be a grade only with it.
    """

    validated = dict(verdict)
    reward_read = read_reward_artifact(
        instance_log_dir,
        inventory=test_inventory,
    )
    reward_state = reward_read.state
    reward_error = reward_read.error
    if reward_state == "valid" and (
        (reward_read.counts is None) != (test_inventory is None)
    ):
        reward_state = "mismatch"
        reward_error = (
            "reward.json cannot be bound to a tests/config.json whitelist"
            if test_inventory is None
            else "reward.txt cannot grade a task whose tests declare a whitelist"
        )
    reward_valid = reward_state == "valid"
    validated["raw_reward"] = reward_read.token if reward_valid else ""
    validated["reward_pending"] = False
    validated["reward"] = reward_read.reward if reward_valid else None
    validated["resolved"] = reward_read.reward if reward_valid else None
    validated["reward_counts"] = (
        reward_read.counts.to_payload()
        if reward_valid and reward_read.counts is not None
        else None
    )
    # The reader's reasons name contract fields only, never file content.
    validated["reward_error"] = (
        None if reward_valid else (reward_error or reward_state)[:500]
    )
    validated["reward_state"] = reward_state
    validated["reward_valid"] = reward_valid
    # Only the workflow's own pre-invocation removal and absence proof sets
    # this; a reward it cannot prove fresh is never a grade of a non-zero exit.
    validated["reward_absent_before_invocation"] = (
        reward_absent_before_invocation is True
    )
    validated["verifier_status"] = _dataset_verifier_status(validated).value
    return validated


def _dataset_verdict_status(verdict: dict[str, Any]) -> str:
    """Map the hidden verifier result to the authoritative task status."""
    verifier_status = _dataset_verifier_status(verdict)
    if verifier_status in {
        DeepSWEVerifierStatus.RESOLVED,
        DeepSWEVerifierStatus.RESOLVED_NONZERO_EXIT,
    }:
        return "resolved"
    if verifier_status in {
        DeepSWEVerifierStatus.UNRESOLVED,
        DeepSWEVerifierStatus.UNRESOLVED_NONZERO_EXIT,
    }:
        return "unresolved"
    return "verification_failed"


_NONZERO_EXIT_GRADE_STATUSES = frozenset({
    DeepSWEVerifierStatus.RESOLVED_NONZERO_EXIT.value,
    DeepSWEVerifierStatus.UNRESOLVED_NONZERO_EXIT.value,
})


def _remove_stale_reward_artifacts(instance_log_dir: Path) -> None:
    """Remove and prove absent any reward artifact before the verifier runs.

    A grade of a verifier that exits non-zero needs proof that its reward was
    written during this invocation. Raises before the invocation marker when
    an artifact cannot be removed, so the one-shot verifier is not consumed.
    """

    verifier_dir = instance_log_dir / "verifier"
    for name in ("reward.txt", "reward.json"):
        path = verifier_dir / name
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            raise RuntimeError(
                f"hidden verifier reward artifact {name} could not be removed"
            ) from exc
        try:
            os.lstat(path)
        except FileNotFoundError:
            continue
        except OSError as exc:
            raise RuntimeError(
                f"hidden verifier reward artifact {name} absence is unproven"
            ) from exc
        raise RuntimeError(
            f"hidden verifier reward artifact {name} is still present"
        )


def _persist_candidate_blob(corpus: Corpus, candidate: DeepSWECandidate) -> str:
    validate_candidate(candidate)
    stored = str(corpus.put_artifact(
        candidate.patch,
        kind="diffs",
        name_hint="deepswe_candidate.diff",
    ))
    if stored != candidate.diff_ref:
        raise ValueError(
            "DeepSWE candidate artifact store returned unexpected digest"
        )
    return stored


def _candidate_measurement(
    corpus: Corpus,
    inst: DeepSWEInstance,
    candidate: DeepSWECandidate,
    *,
    checkpoint: dict[str, Any],
    run_dir: Path,
    pristine_replay: PristineReplayReport | None,
    verifier_patch: VerifierPatchReport | None,
) -> Measurement:
    _persist_candidate_blob(corpus, candidate)
    raw_ref = corpus.put_artifact(
        encode_candidate_envelope(
            candidate,
            task_id=inst.task_id,
            ext_id=inst.ext_id,
            checkpoint=checkpoint,
            pristine_replay=pristine_replay,
            verifier_patch=verifier_patch,
        ),
        kind="bench_raw",
        name_hint=f"deepswe_{inst.task_id}_candidate.json",
    )
    return Measurement(
        bench_id=f"deepswe/{inst.task_id}/candidate",
        commit=inst.base_commit_hash,
        config_hash=f"{run_dir.name}:{inst.ext_id}:candidate",
        values={
            "capture_ok": (
                0.0
                if candidate.status == CandidateCaptureStatus.FAILED else 1.0
            ),
            "patch_bytes": float(candidate.diff_bytes),
            "raw_diff_bytes": float(candidate.raw_diff_bytes),
        },
        raw_output_ref=raw_ref,
        execution=exec_ctx_now("deepswe_candidate", run_id=run_dir.name),
    )


def _persist_candidate_only_outcome(
    corpus: Corpus,
    inst: DeepSWEInstance,
    candidate: DeepSWECandidate,
    *,
    status: str,
    run_dir: Path,
    checkpoint_record: dict[str, Any],
    pristine_replay: PristineReplayReport | None = None,
) -> dict[str, Any]:
    """Publish salvaged bytes without claiming a hidden-oracle verdict."""

    checkpoint = _validate_lifecycle_record(
        dict(checkpoint_record), line_number=1,
    )
    if (
        checkpoint["task_id"] != inst.task_id
        or checkpoint["ext_id"] != inst.ext_id
        or checkpoint["status"] != status
    ):
        raise ValueError("candidate checkpoint identity/status does not match task")
    measurement = _candidate_measurement(
        corpus,
        inst,
        candidate,
        checkpoint=checkpoint,
        run_dir=run_dir,
        pristine_replay=pristine_replay,
        verifier_patch=None,
    )
    execution = exec_ctx_now("deepswe_candidate", run_id=run_dir.name)
    committed = corpus.commit(
        measurements=(measurement,),
        lifecycle_event_factory=lambda committed_version: LifecycleEvent(
            kind="abandoned",
            reason=(
                "DeepSWE candidate retained without hidden evaluation "
                f"status={status} capture={candidate.status.value}"
            ),
            affected_versions=(committed_version,),
            execution=execution,
        ),
    )
    return {
        "candidate_measurement_ref": str(committed.refs.measurement_refs[0]),
        "candidate_lifecycle_ref": str(
            committed.refs.lifecycle_event_refs[0]
        ),
        "instance_spec_version": committed.spec.version,
    }


def _persist_hidden_invocation_marker(
    corpus: Corpus,
    inst: DeepSWEInstance,
    candidate: DeepSWECandidate,
    *,
    run_dir: Path,
    checkpoint_record: dict[str, Any],
    pristine_replay: PristineReplayReport,
    tests_snapshot: DeepSWETestsTreeIdentity,
) -> dict[str, Any]:
    """Durably consume one-shot oracle authority before invoking it.

    The candidate Measurement and invocation marker share one Corpus commit.
    A crash at any later point can therefore distinguish "safe to invoke"
    from "oracle may already have run" without trusting lifecycle JSONL.
    """

    validate_candidate(candidate)
    if (
        pristine_replay.status != PristineReplayStatus.PASSED
        or pristine_replay.candidate_sha256 != candidate.sha256
        or pristine_replay.observed_sha256 != candidate.sha256
    ):
        raise ValueError(
            "hidden invocation marker requires an exact pristine replay"
        )
    checkpoint = _validate_lifecycle_record(
        dict(checkpoint_record),
        line_number=1,
    )
    if (
        checkpoint["task_id"] != inst.task_id
        or checkpoint["ext_id"] != inst.ext_id
        or checkpoint["status"] != "verification_incomplete"
    ):
        raise ValueError("hidden invocation checkpoint identity/status mismatch")
    snapshot_payload = tests_snapshot.to_payload()
    if (
        checkpoint.get("tests_snapshot") != snapshot_payload
        or checkpoint.get("tests_source_identity") != snapshot_payload
    ):
        raise ValueError(
            "hidden invocation checkpoint is not bound to tests snapshot"
        )
    candidate_measurement = _candidate_measurement(
        corpus,
        inst,
        candidate,
        checkpoint=checkpoint,
        run_dir=run_dir,
        pristine_replay=pristine_replay,
        verifier_patch=None,
    )
    raw_ref = corpus.put_artifact(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "deepswe_hidden_invocation",
                "state": "started",
                "task_id": inst.task_id,
                "ext_id": inst.ext_id,
                "candidate": candidate.to_payload(),
                "pristine_replay": pristine_replay.to_payload(),
                "tests_snapshot": snapshot_payload,
                "checkpoint": checkpoint,
            },
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        ).encode("utf-8"),
        kind="bench_raw",
        name_hint=f"deepswe_{inst.task_id}_hidden_invocation.json",
    )
    execution = exec_ctx_now(
        "deepswe_hidden_invocation",
        run_id=run_dir.name,
    )
    invocation_measurement = Measurement(
        bench_id=f"deepswe/{inst.task_id}/hidden_invocation",
        commit=inst.base_commit_hash,
        config_hash=f"{run_dir.name}:{inst.ext_id}:hidden_invocation",
        values={
            "invocation_committed": 1.0,
            "patch_bytes": float(candidate.diff_bytes),
            "tests_bytes": float(tests_snapshot.total_bytes),
        },
        raw_output_ref=raw_ref,
        execution=execution,
    )
    committed = corpus.commit(
        measurements=(candidate_measurement, invocation_measurement),
        lifecycle_event_factory=lambda committed_version: LifecycleEvent(
            kind="abandoned",
            reason=(
                "DeepSWE hidden verifier invocation authority consumed; "
                "final verdict pending"
            ),
            affected_versions=(committed_version,),
            execution=execution,
        ),
    )
    return {
        "candidate_measurement_ref": str(committed.refs.measurement_refs[0]),
        "hidden_invocation_measurement_ref": str(
            committed.refs.measurement_refs[1]
        ),
        "hidden_invocation_lifecycle_ref": str(
            committed.refs.lifecycle_event_refs[0]
        ),
        "instance_spec_version": committed.spec.version,
    }


def _persist_dataset_outcome(
    corpus: Corpus,
    inst: DeepSWEInstance,
    verdict: dict[str, Any],
    *,
    status: str,
    run_dir: Path,
    checkpoint_record: dict[str, Any],
    candidate: DeepSWECandidate,
    pristine_replay: PristineReplayReport,
    verifier_patch: VerifierPatchReport,
) -> dict[str, Any]:
    """Attach the hidden verifier oracle result to the task lineage.

    The raw verifier payload, its ``Measurement``, and the terminal lifecycle
    share one Spec visibility point. ``unresolved`` and malformed / failed
    verifier results deliberately publish ``abandoned`` so an earlier
    cascade-level ``landed`` event cannot masquerade as benchmark success.
    """

    validate_candidate(candidate)
    candidate_bound = (
        candidate.status != CandidateCaptureStatus.FAILED
        and pristine_replay.status == PristineReplayStatus.PASSED
        and pristine_replay.candidate_sha256 == candidate.sha256
        and pristine_replay.observed_sha256 == candidate.sha256
        and verifier_patch.status == VerifierPatchStatus.MATCHED
        and verifier_patch.candidate_sha256 == candidate.sha256
        and verifier_patch.observed_sha256 == candidate.sha256
        and verifier_patch.observed_bytes == candidate.diff_bytes
    )
    if status in {"resolved", "unresolved"} and not candidate_bound:
        raise ValueError(
            "hidden verifier outcome is not bound to an exact pristine candidate"
        )

    checkpoint = _validate_lifecycle_record(
        dict(checkpoint_record),
        line_number=1,
    )
    if (
        checkpoint["task_id"] != inst.task_id
        or checkpoint["ext_id"] != inst.ext_id
        or checkpoint["status"] != status
    ):
        raise ValueError(
            "hidden verifier checkpoint identity/status does not match task"
        )
    raw_ref = corpus.put_artifact(
        json.dumps(
            {
                "schema_version": 3,
                "kind": "deepswe_hidden_verifier",
                "task_id": inst.task_id,
                "ext_id": inst.ext_id,
                "status": status,
                "verifier": verdict,
                "candidate": candidate.to_payload(),
                "pristine_replay": pristine_replay.to_payload(),
                "verifier_patch": verifier_patch.to_payload(),
                "tests_snapshot": checkpoint.get("tests_snapshot"),
                # This is the resume authority if the process dies after the
                # Corpus commit but before lifecycle.jsonl publication.
                "checkpoint": checkpoint,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ).encode("utf-8"),
        kind="bench_raw",
        name_hint=f"deepswe_{inst.task_id}_hidden_verifier.json",
    )
    reward_valid = verdict.get(
        "reward_valid",
        verdict.get("reward") in (0, 0.0, 1, 1.0),
    )
    values: dict[str, float] = {
        "reward_valid": 1.0 if reward_valid else 0.0,
    }
    for key in (
        "rc",
        "reward",
        "resolved",
        "verify_returncode",
        *_VERIFIER_OBSERVABILITY_FIELDS,
    ):
        try:
            values[key] = float(verdict[key])
        except (KeyError, TypeError, ValueError):
            # The raw artifact preserves absent/malformed values exactly.
            pass
    reward_counts = verdict.get("reward_counts")
    if reward_counts is not None:
        # Present only beside a valid v1.1 reward; the same exact payload is
        # in the raw artifact and in the checkpoint committed with it.
        values.update(
            {
                name: float(count)
                for name, count in RewardCounts.from_payload(
                    reward_counts
                ).to_payload().items()
            }
        )

    execution = exec_ctx_now(
        "deepswe_hidden_verifier",
        run_id=run_dir.name,
    )
    measurement = Measurement(
        bench_id=f"deepswe/{inst.task_id}/hidden_verifier",
        commit=inst.base_commit_hash,
        config_hash=f"{run_dir.name}:{inst.ext_id}",
        values=values,
        raw_output_ref=raw_ref,
        execution=execution,
    )
    candidate_measurement = _candidate_measurement(
        corpus,
        inst,
        candidate,
        checkpoint=checkpoint,
        run_dir=run_dir,
        pristine_replay=pristine_replay,
        verifier_patch=verifier_patch,
    )
    diagnostic = checkpoint.get("diagnostic_only") is True
    if diagnostic:
        values.update({"diagnostic_only": 1.0, "rankable": 0.0, "promotable": 0.0})
        # Measurement freezes its values at construction; persist the same
        # restriction beside the real oracle reward, not only in a report.
        measurement = dataclasses.replace(measurement, values=values)
    elif (
        checkpoint.get("cost_bound_policy") == SERVER_ERROR_BOUND_POLICY
        or checkpoint.get("call_wall_bound_policy") == CALL_WALL_BOUND_POLICY
    ):
        # A graded task whose cost is a range is not rankable.
        values["rankable"] = 0.0
        measurement = dataclasses.replace(measurement, values=values)
    lifecycle_kind = (
        "diagnostic_completed" if diagnostic and status == "resolved"
        else "landed" if status == "resolved" else "abandoned"
    )
    committed = corpus.commit(
        # Candidate evidence and the one-shot hidden oracle become visible in
        # one Spec version. A crash cannot leave a resumable reward detached
        # from the exact bytes the verifier graded.
        measurements=(candidate_measurement, measurement),
        lifecycle_event_factory=lambda committed_version: LifecycleEvent(
            kind=lifecycle_kind,
            reason=(
                "authoritative DeepSWE hidden verifier "
                f"status={status} reward={verdict.get('reward')} "
                f"resolved={verdict.get('resolved')}"
            ),
            affected_versions=(committed_version,),
            execution=execution,
        ),
    )
    candidate_measurement_ref = committed.refs.measurement_refs[0]
    measurement_ref = committed.refs.measurement_refs[1]
    lifecycle_ref = committed.refs.lifecycle_event_refs[0]
    return {
        "hidden_verifier_measurement_ref": str(measurement_ref),
        "candidate_measurement_ref": str(candidate_measurement_ref),
        "hidden_verifier_lifecycle_ref": str(lifecycle_ref),
        "instance_spec_version": committed.spec.version,
    }


class _CostShim:
    """Minimal duck-typed ``usage`` for ``CostAccumulator.record`` — carries
    a precomputed cost (and optional tokens) with no backend object."""

    __slots__ = (
        "cost_usd", "input_tokens", "output_tokens",
        "cache_creation_tokens", "cache_read_tokens",
    )

    def __init__(
        self,
        cost_usd: float,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_creation_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> None:
        self.cost_usd = cost_usd
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cache_creation_tokens = cache_creation_tokens
        self.cache_read_tokens = cache_read_tokens


def _architect_operation_id(task_id: str) -> str:
    """Return a path-safe, stable saga operation id for one task."""

    identity = canonical_fingerprint({
        "workflow": "deepswe",
        "task_id": task_id,
    })
    return f"architect-{identity.removeprefix('sha256:')}"


def _single_call_operation_id(task_id: str) -> str:
    """Return the saga operation id of one task's single implementer call."""

    identity = canonical_fingerprint({
        "workflow": "deepswe",
        "execution_mode": SINGLE_CALL_MODE,
        "task_id": task_id,
    })
    return f"single-call-{identity.removeprefix('sha256:')}"


SINGLE_CALL_STARTED_MARKER = "single_call_started.json"
SINGLE_CALL_STARTED_SCHEMA = "crucible.deepswe.single-call-started.v1"


def _single_call_started_marker_path(task_root: Path) -> Path:
    """Return the durable "call started" marker of one single-call task.

    ``task_root`` is ``<spec>/single_call_instances/<task_id>``, the parent
    of the task's Corpus.
    """

    return task_root / SINGLE_CALL_STARTED_MARKER


def _persist_single_call_started_marker(
    task_root: Path,
    *,
    inst: DeepSWEInstance,
    operation_id: str,
) -> None:
    """Durably record that the one invocation is about to start.

    Written and fsynced before the call, so an interruption at any later
    point leaves evidence that a resume cannot call again unasked.
    """

    payload = {
        "schema_version": SINGLE_CALL_STARTED_SCHEMA,
        "task_id": inst.task_id,
        "ext_id": inst.ext_id,
        "single_call_operation_id": operation_id,
    }
    write_atomic_bytes(
        _single_call_started_marker_path(task_root),
        (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8"),
    )


def _consume_single_call_started_marker(
    task_root: Path,
    *,
    inst: DeepSWEInstance,
    rerun_authorized: bool,
) -> None:
    """Refuse to start a task whose earlier call left no settled record.

    Called under the task lease after the lifecycle row and the hidden-oracle
    checkpoint declined to settle the task. A marker then means an earlier
    run started the one invocation and was interrupted before recording it;
    only an explicit re-run may attempt the task again, and it consumes the
    marker so that a setup stop before its own call stays re-runnable.
    """

    marker = _single_call_started_marker_path(task_root)
    if not os.path.lexists(marker):
        return
    if not rerun_authorized:
        raise _LifecycleIdentityConflict(
            f"single-call task {inst.task_id!r} started its one invocation "
            "in an earlier run that recorded no result; to attempt this task "
            f"alone again, run with --task-id {inst.task_id} --rerun"
        )
    marker.unlink()
    _fsync_directory(task_root)


def _kept_suite_retry_marker_path(task_root: Path) -> Path:
    """Return the durable "retry started" marker of one kept-suite task.

    ``task_root`` is ``<spec>/kept_suite_instances/<task_id>``, the parent of
    the task's Corpus.
    """

    return task_root / _kept_suite.RETRY_STARTED_MARKER


def _persist_kept_suite_retry_marker(
    task_root: Path,
    *,
    inst: DeepSWEInstance,
    operation_id: str,
    kept_candidate_sha256: str,
) -> None:
    """Durably record that the one further invocation is about to start.

    Written after every refusal and immediately before the call, never
    earlier, so a row that never reached the call leaves no marker.
    """

    payload = _kept_suite.retry_started_payload(
        task_id=inst.task_id,
        ext_id=inst.ext_id,
        operation_id=operation_id,
        kept_candidate_sha256=kept_candidate_sha256,
    )
    write_atomic_bytes(
        _kept_suite_retry_marker_path(task_root),
        (json.dumps(payload, sort_keys=True) + "\n").encode("utf-8"),
    )


def _consume_kept_suite_retry_marker(
    task_root: Path,
    *,
    inst: DeepSWEInstance,
    rerun_authorized: bool,
) -> None:
    """Refuse to start a task whose earlier further call left no settled record.

    The kept-suite twin of the single-call marker consumption: only an
    explicit re-run may attempt the task again, and it consumes the marker.
    """

    marker = _kept_suite_retry_marker_path(task_root)
    if not os.path.lexists(marker):
        return
    if not rerun_authorized:
        raise _LifecycleIdentityConflict(
            f"kept-suite task {inst.task_id!r} started its one further "
            "invocation in an earlier run that recorded no result; to attempt "
            f"this task alone again, run with --task-id {inst.task_id} --rerun"
        )
    marker.unlink()
    _fsync_directory(task_root)


def _architect_run_cost(
    parent_run_dir: Path | str,
    operation_id: str,
    *,
    workflow: str = "architect",
) -> tuple[dict[str, Any] | None, _outcome.WorkflowOutcome | None, Path | None]:
    """Return cost data and identity for the saga-bound Architect child.

    ``run_architect`` keeps its ``CostAccumulator`` private and returns only
    an rc, persisting the rollup to its own run ``summary.json``. The deepswe
    worker reads it back so per-task spend feeds the sweep accumulator (and
    the ``--budget-usd`` halt) instead of recording $0. The parent saga is the
    sole child identity authority; unrelated, concurrent, or partial run
    folders are never candidates.
    """

    try:
        outcome = _outcome.child_outcome(parent_run_dir, operation_id)
        run_dir = _outcome.child_run_dir(parent_run_dir, operation_id)
    except ValueError:
        return None, None, None
    if outcome.workflow != workflow:
        return None, None, None
    try:
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, outcome, run_dir
    cost_source = summary
    if not isinstance(cost_source.get("costs"), dict):
        partial = summary.get("partial_summary")
        if isinstance(partial, dict):
            cost_source = partial
    costs = cost_source.get("costs")
    return (
        costs if isinstance(costs, dict) else None,
        outcome,
        run_dir,
    )


def _architect_run_summary(run_dir: Path | None) -> dict[str, Any] | None:
    """Return the Architect's semantic summary, including exception partials."""

    if run_dir is None:
        return None
    try:
        raw = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    partial = raw.get("partial_summary")
    if isinstance(partial, dict) and not isinstance(raw.get("tier_results"), list):
        return partial
    return raw


def _architect_outcome_fields(
    architect_summary: dict[str, Any],
) -> dict[str, Any]:
    """Report what the Architect run recorded about its tiers.

    The planned tier count, and for every entry of the walk's tier results,
    in order (a tier skipped as already landed included), its recorded status
    and its ``phase_3_breach`` status and reason. Missing or malformed
    evidence stays ``None``; nothing is derived.
    """

    tier_count = architect_summary.get("tier_count")
    if isinstance(tier_count, bool) or not isinstance(tier_count, int):
        tier_count = None
    tiers: list[dict[str, Any]] | None = None
    tier_results = architect_summary.get("tier_results")
    if isinstance(tier_results, list):
        tiers = []
        for result in tier_results:
            if not isinstance(result, dict):
                result = {}
            run_dir = result.get("run_dir")
            tier_summary = (
                _architect_run_summary(Path(run_dir))
                if isinstance(run_dir, str) and run_dir else None
            )
            breach = (tier_summary or {}).get("phase_3_breach")
            if not isinstance(breach, dict):
                breach = {}
            tiers.append({
                key: value if isinstance(value, str) and value else None
                for key, value in (
                    ("tier_id", result.get("tier_id")),
                    ("status", result.get("status")),
                    ("phase_3_breach_status", breach.get("status")),
                    ("phase_3_breach_reason", breach.get("reason")),
                )
            })
    fields: dict[str, Any] = {
        "architect_tier_count": tier_count,
        "architect_tiers": tiers,
    }
    # Admitted attacks accepted unobserved (typed SAFETY skip): carried only
    # when the Architect run counts any.
    unobserved = architect_summary.get("admitted_not_observed_count")
    if (
        isinstance(unobserved, int)
        and not isinstance(unobserved, bool)
        and unobserved > 0
        and architect_summary.get("adversarial_observation")
        == "partially_observed"
    ):
        fields["admitted_not_observed_count"] = unobserved
        fields["adversarial_observation"] = "partially_observed"
    # Failed attacks deferred to a later tier: carried only when the
    # Architect run records any.
    deferrals = architect_summary.get("attack_deferrals")
    if isinstance(deferrals, list) and deferrals:
        fields["attack_deferrals_count"] = len(deferrals)
        fields["attack_deferrals_unobserved"] = sum(
            1 for item in deferrals
            if not isinstance(item, dict) or item.get("status") != "observed"
        )
    # The adversarial phase's transport re-asks: carried only when a tier's
    # breach rounds record one.
    fields.update(_breach_transport_reask_fields(tier_results))
    fields.update(_unattacked_tier_fields(architect_summary, tiers))
    fields.update(_safety_exempt_not_attacked_fields(architect_summary))
    return fields


def _safety_exempt_not_attacked_fields(
    architect_summary: dict[str, Any],
) -> dict[str, Any]:
    """Carry the count and severities of admitted attacks skipped for safety
    in tiers marked not attacked under that cause.

    Both or neither: a count above zero and severities, each a count above
    zero, that sum to it. Anything else carries nothing.
    """

    count = architect_summary.get("safety_exempt_not_attacked_count")
    severities = architect_summary.get("safety_exempt_not_attacked_severities")
    if (
        isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
        or not _valid_safety_exempt_severities(severities, count)
    ):
        return {}
    return {
        "safety_exempt_not_attacked_count": count,
        "safety_exempt_not_attacked_severities": dict(severities),
    }


def _valid_safety_exempt_severities(value: object, count: int) -> bool:
    return (
        isinstance(value, dict)
        and bool(value)
        and all(
            isinstance(key, str)
            and key
            and isinstance(item, int)
            and not isinstance(item, bool)
            and item > 0
            for key, item in value.items()
        )
        and sum(value.values()) == count
    )


def _unattacked_tier_fields(
    architect_summary: dict[str, Any],
    tiers: list[dict[str, Any]] | None,
) -> dict[str, Any]:
    """Name the tiers that completed without an attack phase.

    Written only when the Architect run names any. ``mixed`` coverage needs
    at least one tier whose attack phase recorded a ruling; otherwise the
    coverage is ``none``. A malformed record writes only a flag that keeps
    the row from reading as passed.
    """

    if (
        "unattacked_tiers" not in architect_summary
        and "unattacked_tier_count" not in architect_summary
    ):
        return {}
    names = architect_summary.get("unattacked_tiers")
    count = architect_summary.get("unattacked_tier_count")
    if (
        not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count != len(names)
    ):
        return {"unattacked_tiers_malformed": True}
    ruled = any(
        tier.get("phase_3_breach_status") in _BREACH_RULING_STATUSES
        for tier in tiers or ()
    )
    return {
        "unattacked_tiers": list(names),
        "unattacked_tier_count": count,
        "attack_phase_coverage": "mixed" if ruled else "none",
    }


# Breach statuses of an attack phase that reached a ruling on its tier.
_BREACH_RULING_STATUSES = frozenset({"no_attacks", "proceed"})


def _breach_transport_reask_fields(tier_results: object) -> dict[str, Any]:
    """Collect each tier's recorded breach transport re-ask, in order.

    Read from ``phase_3_breach.rounds[].transport_reask`` of every tier
    summary. Empty when no tier recorded one, so such a task gains no key.
    """

    if not isinstance(tier_results, list):
        return {}
    reasks: list[dict[str, Any]] = []
    for result in tier_results:
        if not isinstance(result, dict):
            continue
        run_dir = result.get("run_dir")
        tier_summary = (
            _architect_run_summary(Path(run_dir))
            if isinstance(run_dir, str) and run_dir else None
        )
        breach = (tier_summary or {}).get("phase_3_breach")
        rounds = breach.get("rounds") if isinstance(breach, dict) else None
        if not isinstance(rounds, list):
            continue
        for round_ in rounds:
            record = (
                round_.get("transport_reask")
                if isinstance(round_, dict) else None
            )
            if not isinstance(record, dict):
                continue
            reasks.append({
                "tier_id": result.get("tier_id"),
                "round": record.get("round"),
                "role": record.get("role"),
                "cause": record.get("cause"),
                "failed_implementation_ref": record.get(
                    "failed_implementation_ref"
                ),
                "reask_transport_failed": record.get(
                    "reask_transport_failed"
                ),
                "reask_completed": record.get("reask_completed"),
            })
    if not reasks:
        return {}
    return {
        "breach_transport_reask_count": len(reasks),
        "breach_transport_reasks": reasks,
    }


_TIER_SETTLEMENT_SCHEMA = "crucible.tier-mutation-settlement.v1"


def _validate_tier_mutation_settlement(
    value: Any,
    *,
    inst: DeepSWEInstance,
    host_workspace: Path,
    tier_id: str,
    operation_id: str,
    tier_run_dir: Path | None,
    max_patch_bytes: int,
) -> dict[str, Any]:
    """Validate one positive, content-bound Tier settlement attestation."""

    if not isinstance(value, dict):
        raise ValueError("Tier mutation settlement attestation is missing")
    attestation = dict(value)
    digest = attestation.pop("attestation_sha256", None)
    if (
        digest != canonical_fingerprint(attestation)
        or attestation.get("schema_version") != _TIER_SETTLEMENT_SCHEMA
        or attestation.get("settled") is not True
        or attestation.get("tier_id") != tier_id
        or attestation.get("operation_id") != operation_id
        or attestation.get("task_id") != inst.task_id
        or attestation.get("ext_id") != inst.ext_id
        or Path(str(attestation.get("workspace", ""))).resolve()
        != host_workspace.resolve()
        or attestation.get("base_commit") != inst.base_commit_hash
        or attestation.get("max_patch_bytes") != max_patch_bytes
        or attestation.get("remaining_journal_manifests") != []
        or attestation.get("registry_clear") is not True
    ):
        raise ValueError("Tier mutation settlement identity/proof is invalid")
    recovery = attestation.get("journal_recovery")
    if not isinstance(recovery, dict) or recovery.get("failures") != []:
        raise ValueError("Tier mutation settlement recovery is incomplete")
    patch_sha = attestation.get("workspace_patch_sha256")
    patch_bytes = attestation.get("workspace_patch_bytes")
    files_modified = attestation.get("workspace_files_modified")
    if (
        not isinstance(patch_sha, str)
        or len(patch_sha) != 64
        or any(char not in "0123456789abcdef" for char in patch_sha)
        or isinstance(patch_bytes, bool)
        or not isinstance(patch_bytes, int)
        or patch_bytes < 0
        or not isinstance(files_modified, list)
        or not all(isinstance(path, str) for path in files_modified)
        or not isinstance(attestation.get("spec_version"), int)
        or not isinstance(attestation.get("spec_hash"), str)
    ):
        raise ValueError("Tier mutation settlement workspace binding is invalid")
    artifacts = attestation.get("tier_run_artifacts")
    if tier_run_dir is None:
        if attestation.get("tier_run_id") is not None or artifacts != {}:
            raise ValueError("final mutation settlement has unexpected child run")
    else:
        run_dir = tier_run_dir.resolve()
        if (
            attestation.get("tier_run_id") != run_dir.name
            or not isinstance(artifacts, dict)
        ):
            raise ValueError("Tier mutation settlement child identity is invalid")
        expected_artifacts = {
            name: file_digest(run_dir / name)
            for name in ("summary.json", "result.json", "outcome.json")
        }
        if artifacts != expected_artifacts:
            raise ValueError("Tier mutation settlement child artifacts changed")
    return value


def _require_architect_mutation_settlement(
    architect_run_dir: Path | None,
    *,
    inst: DeepSWEInstance,
    host_workspace: Path,
    max_patch_bytes: int,
) -> dict[str, Any]:
    """Require complete settlement proofs from the saga-bound Architect run."""

    if architect_run_dir is None:
        raise ValueError("saga-bound Architect run directory is unavailable")
    try:
        raw = json.loads(
            (architect_run_dir / "summary.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise ValueError("Architect settlement summary is unreadable") from exc
    if not isinstance(raw, dict):
        raise ValueError("Architect settlement summary is not an object")
    summary = raw
    if not isinstance(summary.get("tier_results"), list):
        partial = summary.get("partial_summary")
        if isinstance(partial, dict):
            summary = partial
    tier_results = summary.get("tier_results")
    tiers_executed = summary.get("tiers_executed")
    if (
        not isinstance(tier_results, list)
        or isinstance(tiers_executed, bool)
        or not isinstance(tiers_executed, int)
        or tiers_executed < 0
        or tiers_executed != len(tier_results)
    ):
        raise ValueError("Architect tier settlement inventory is incomplete")
    # The namespace is an authoritative contract advertisement whether it is
    # attached to the terminal exception envelope or to its selected partial
    # summary.  Never let a malformed outer new-format record downgrade into
    # otherwise-valid legacy fields nested in ``partial_summary``.
    extension_present = (
        "checkpoint_extensions" in raw
        or "checkpoint_extensions" in summary
    )
    if extension_present:
        extensions = summary.get("checkpoint_extensions")
        if not isinstance(extensions, dict):
            raise ValueError(
                "Architect checkpoint extension namespace is invalid"
            )
        extension = extensions.get(DEEPSWE_CHECKPOINT_EXTENSION_KEY)
        if (
            not isinstance(extension, dict)
            or extension.get("schema_version")
            != DEEPSWE_CHECKPOINT_EXTENSION_SCHEMA
        ):
            raise ValueError(
                "Architect summary lacks the required DeepSWE checkpoint proof"
            )
        aggregate = extension.get("mutation_settlement")
        aggregate_count = (
            extension.get("mutation_settlement", {}).get("tiers_executed")
            if isinstance(extension.get("mutation_settlement"), dict)
            else None
        )
        if (
            not isinstance(aggregate, dict)
            or aggregate.get("schema_version")
            != DEEPSWE_MUTATION_SETTLEMENT_SCHEMA
            or isinstance(aggregate_count, bool)
            or not isinstance(aggregate_count, int)
            or aggregate_count != tiers_executed
            or not isinstance(aggregate.get("tier_attestations"), list)
            or len(aggregate["tier_attestations"]) != tiers_executed
        ):
            raise ValueError(
                "DeepSWE Architect checkpoint settlement is incomplete"
            )
        tier_attestations = aggregate["tier_attestations"]
        final_attestation = aggregate.get("final_attestation")
    else:
        # Backward-read only. Once Architect advertises the generic extension
        # namespace, malformed or missing DeepSWE data must never downgrade to
        # legacy scattered fields.
        tier_attestations = [
            result.get("mutation_journal_settlement")
            if isinstance(result, dict) else None
            for result in tier_results
        ]
        final_attestation = summary.get("mutation_journal_settlement")

    validated: list[dict[str, Any]] = []
    for index, (result, attestation) in enumerate(
        zip(tier_results, tier_attestations, strict=True)
    ):
        if not isinstance(result, dict):
            raise ValueError("Architect tier settlement entry is invalid")
        tier_id = result.get("tier_id")
        operation_id = result.get("operation_id")
        run_dir_raw = result.get("run_dir")
        if (
            not isinstance(tier_id, str)
            or operation_id != f"tier-{index}"
            or not isinstance(run_dir_raw, str)
        ):
            raise ValueError("Architect tier settlement provenance is invalid")
        validated.append(_validate_tier_mutation_settlement(
            attestation,
            inst=inst,
            host_workspace=host_workspace,
            tier_id=tier_id,
            operation_id=operation_id,
            tier_run_dir=Path(run_dir_raw),
            max_patch_bytes=max_patch_bytes,
        ))
    final = _validate_tier_mutation_settlement(
        final_attestation,
        inst=inst,
        host_workspace=host_workspace,
        tier_id="__architect_final__",
        operation_id="architect-final",
        tier_run_dir=None,
        max_patch_bytes=max_patch_bytes,
    )
    if not validated and (
        final.get("workspace_patch_sha256") != _EMPTY_PATCH_SHA256
        or final.get("workspace_patch_bytes") != 0
        or final.get("workspace_files_modified") != []
    ):
        raise ValueError(
            "zero-tier Architect settlement does not prove a clean workspace"
        )
    return {
        "schema_version": "crucible.deepswe.mutation-settlement.v1",
        "tiers_executed": len(validated),
        "tier_attestations": validated,
        "final_attestation": final,
    }


def _establish_capture_mutation_settlement(
    corpus: Corpus,
    architect_run_dir: Path | None,
    *,
    inst: DeepSWEInstance,
    host_workspace: Path,
    max_patch_bytes: int,
    authoring_settlement: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Re-audit journals after quiescence and bind authoring to capture.

    The cascade binds Architect's recorded settlement. ``--single-call``
    passes ``authoring_settlement`` instead: its own final attestation taken
    right after the one implementer invocation.
    """

    if authoring_settlement is None:
        architect_settlement = _require_architect_mutation_settlement(
            architect_run_dir,
            inst=inst,
            host_workspace=host_workspace,
            max_patch_bytes=max_patch_bytes,
        )
        changed_message = "workspace changed after Architect journal settlement"
    else:
        if not isinstance(authoring_settlement.get("final_attestation"), dict):
            raise ValueError(
                "single-call journal settlement is unproven: "
                + str(authoring_settlement.get("final_attestation_error"))
            )
        architect_settlement = authoring_settlement
        changed_message = (
            "workspace changed after single-call journal settlement"
        )
    from crucible.workflows.tier import (  # noqa: PLC0415
        attest_mutation_journal_settlement,
    )

    capture_attestation = attest_mutation_journal_settlement(
        corpus=corpus,
        cwd=host_workspace,
        tier_id="__deepswe_capture__",
        operation_id="deepswe-capture",
        task_id=inst.task_id,
        ext_id=inst.ext_id,
        expected_base_commit=inst.base_commit_hash,
        max_patch_bytes=max_patch_bytes,
    )
    capture_attestation = _validate_tier_mutation_settlement(
        capture_attestation,
        inst=inst,
        host_workspace=host_workspace,
        tier_id="__deepswe_capture__",
        operation_id="deepswe-capture",
        tier_run_dir=None,
        max_patch_bytes=max_patch_bytes,
    )
    architect_final = architect_settlement["final_attestation"]
    if (
        architect_final["workspace_patch_sha256"]
        != capture_attestation["workspace_patch_sha256"]
        or architect_final["workspace_patch_bytes"]
        != capture_attestation["workspace_patch_bytes"]
        or architect_final["workspace_files_modified"]
        != capture_attestation["workspace_files_modified"]
        or architect_final["spec_version"]
        != capture_attestation["spec_version"]
        or architect_final["spec_hash"] != capture_attestation["spec_hash"]
    ):
        raise ValueError(changed_message)
    return {
        **architect_settlement,
        "capture_attestation": capture_attestation,
    }


_PRICING_USAGE_FIELDS = {
    "input_tokens", "output_tokens", "cache_creation_tokens",
    "cache_read_tokens", "cost_usd",
}


def _pricing_summary_int(value: Any, *, field: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"Architect pricing {field} must be a non-negative int")
    return value


def _pricing_summary_cost(value: Any, *, field: str) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"Architect pricing {field} must be numeric")
    amount = float(value)
    if not math.isfinite(amount) or amount < 0.0:
        raise ValueError(
            f"Architect pricing {field} must be finite and non-negative"
        )
    return amount


def _pricing_evidence_from_summary(
    value: Any, *, field: str,
) -> UsagePricingEvidence:
    if (
        type(value) is not dict
        or set(value) != {"segments", "complete"}
        or type(value["segments"]) is not list
        or type(value["complete"]) is not bool
    ):
        raise ValueError(f"Architect pricing {field} is invalid")
    segments: list[UsagePricingSegment] = []
    for index, raw in enumerate(value["segments"]):
        name = f"{field}.segments[{index}]"
        if type(raw) is not dict or set(raw) != _PRICING_USAGE_FIELDS:
            raise ValueError(f"Architect pricing {name} is invalid")
        segments.append(UsagePricingSegment(
            input_tokens=_pricing_summary_int(
                raw["input_tokens"], field=f"{name}.input_tokens",
            ),
            output_tokens=_pricing_summary_int(
                raw["output_tokens"], field=f"{name}.output_tokens",
            ),
            cache_creation_tokens=_pricing_summary_int(
                raw["cache_creation_tokens"],
                field=f"{name}.cache_creation_tokens",
            ),
            cache_read_tokens=_pricing_summary_int(
                raw["cache_read_tokens"],
                field=f"{name}.cache_read_tokens",
            ),
            cost_usd=_pricing_summary_cost(
                raw["cost_usd"], field=f"{name}.cost_usd",
            ),
        ))
    return UsagePricingEvidence(
        segments=tuple(segments), complete=value["complete"],
    )


def _architect_pricing_calls(
    arch_costs: dict[str, Any],
) -> tuple[
    list[tuple[str, str, str | None, _CostShim, UsagePricingEvidence]],
    bool,
]:
    """Decode the physical-call ledger before mutating the parent total."""

    if arch_costs.get("pricing_evidence_schema") != PRICING_EVIDENCE_SCHEMA:
        raise ValueError("Architect pricing evidence schema is invalid")
    raw_calls = arch_costs.get("pricing_evidence_by_call")
    if type(raw_calls) is not list:
        raise ValueError("Architect pricing_evidence_by_call is invalid")
    calls: list[
        tuple[str, str, str | None, _CostShim, UsagePricingEvidence]
    ] = []
    for index, raw in enumerate(raw_calls):
        name = f"pricing_evidence_by_call[{index}]"
        if type(raw) is not dict or set(raw) != {
            "role", "backend", "model", "usage", "pricing_evidence",
        }:
            raise ValueError(f"Architect pricing {name} is invalid")
        role, backend, model = raw["role"], raw["backend"], raw["model"]
        if (
            type(role) is not str or not role
            or type(backend) is not str or not backend
            or (
                model is not None
                and (type(model) is not str or not model)
            )
        ):
            raise ValueError(f"Architect pricing {name} identity is invalid")
        usage_raw = raw["usage"]
        if (
            type(usage_raw) is not dict
            or set(usage_raw) != _PRICING_USAGE_FIELDS
        ):
            raise ValueError(f"Architect pricing {name}.usage is invalid")
        usage = _CostShim(
            _pricing_summary_cost(
                usage_raw["cost_usd"], field=f"{name}.usage.cost_usd",
            ),
            _pricing_summary_int(
                usage_raw["input_tokens"], field=f"{name}.usage.input_tokens",
            ),
            _pricing_summary_int(
                usage_raw["output_tokens"],
                field=f"{name}.usage.output_tokens",
            ),
            _pricing_summary_int(
                usage_raw["cache_creation_tokens"],
                field=f"{name}.usage.cache_creation_tokens",
            ),
            _pricing_summary_int(
                usage_raw["cache_read_tokens"],
                field=f"{name}.usage.cache_read_tokens",
            ),
        )
        if (
            usage.cache_creation_tokens + usage.cache_read_tokens
            > usage.input_tokens
        ):
            raise ValueError(f"Architect pricing {name} cache usage is invalid")
        evidence = _pricing_evidence_from_summary(
            raw["pricing_evidence"], field=f"{name}.pricing_evidence",
        )
        if evidence.complete and not evidence.reconciles(usage):
            raise ValueError(
                f"Architect pricing {name} complete evidence does not reconcile"
            )
        calls.append((role, backend, model, usage, evidence))

    totals = (
        ("input_tokens", "total_input_tokens"),
        ("output_tokens", "total_output_tokens"),
        ("cache_creation_tokens", "total_cache_creation_tokens"),
        ("cache_read_tokens", "total_cache_read_tokens"),
    )
    if any(
        sum(getattr(call[3], usage_field) for call in calls)
        != _pricing_summary_int(
            arch_costs.get(summary_field), field=summary_field,
        )
        for usage_field, summary_field in totals
    ) or not math.isclose(
        math.fsum(call[3].cost_usd for call in calls),
        _pricing_summary_cost(arch_costs.get("total_usd"), field="total_usd"),
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise ValueError(
            "Architect pricing call ledger does not reconcile aggregate usage"
        )
    aggregate = _pricing_evidence_from_summary(
        arch_costs.get("pricing_evidence"), field="pricing_evidence",
    )
    segments = tuple(
        segment for call in calls for segment in call[4].segments
    )
    if aggregate.segments != segments:
        raise ValueError(
            "Architect aggregate pricing segments do not match call order"
        )
    calls_complete = all(
        evidence.complete and evidence.reconciles(usage)
        for _, _, _, usage, evidence in calls
    )
    if aggregate.complete and not calls_complete:
        raise ValueError(
            "Architect aggregate pricing completeness does not reconcile calls"
        )
    pricing_rollup_incomplete = arch_costs.get(
        "pricing_rollup_incomplete"
    )
    if (
        type(pricing_rollup_incomplete) is not bool
        or pricing_rollup_incomplete is aggregate.complete
        or type(arch_costs.get("rollup_incomplete")) is not bool
        or (
            pricing_rollup_incomplete
            and arch_costs["rollup_incomplete"] is not True
        )
    ):
        raise ValueError(
            "Architect pricing completeness flags do not reconcile evidence"
        )

    expected_by_role: dict[str, dict[str, Any]] = {}
    expected_by_backend: dict[str, list[float]] = {}
    expected_by_model: dict[str, list[float]] = {}
    for role, backend, model, usage, _evidence in calls:
        slot = expected_by_role.setdefault(role, {
            "costs": [],
            "input_tokens": 0,
            "output_tokens": 0,
            "cache_creation_tokens": 0,
            "cache_read_tokens": 0,
            "calls": 0,
            "backends": set(),
            "models": set(),
        })
        slot["costs"].append(usage.cost_usd)
        slot["input_tokens"] += usage.input_tokens
        slot["output_tokens"] += usage.output_tokens
        slot["cache_creation_tokens"] += usage.cache_creation_tokens
        slot["cache_read_tokens"] += usage.cache_read_tokens
        slot["calls"] += 1
        slot["backends"].add(backend)
        if model is not None:
            slot["models"].add(model)
        expected_by_backend.setdefault(backend, []).append(usage.cost_usd)
        if model is not None:
            expected_by_model.setdefault(model, []).append(usage.cost_usd)

    raw_by_role = arch_costs.get("by_role")
    if type(raw_by_role) is not dict or set(raw_by_role) != set(expected_by_role):
        raise ValueError("Architect pricing by_role projection is invalid")
    for role, expected in expected_by_role.items():
        raw_slot = raw_by_role[role]
        cache_present = bool(
            expected["cache_creation_tokens"]
            or expected["cache_read_tokens"]
        )
        expected_fields = {
            "cost_usd", "input_tokens", "output_tokens", "calls",
            "backends", "models",
        }
        if cache_present:
            expected_fields.update({
                "cache_creation_tokens", "cache_read_tokens",
            })
        if type(raw_slot) is not dict or set(raw_slot) != expected_fields:
            raise ValueError(
                f"Architect pricing by_role[{role!r}] projection is invalid"
            )
        for field in ("input_tokens", "output_tokens", "calls"):
            if _pricing_summary_int(
                raw_slot[field], field=f"by_role[{role!r}].{field}",
            ) != expected[field]:
                raise ValueError(
                    f"Architect pricing by_role[{role!r}] projection "
                    "does not reconcile"
                )
        if cache_present:
            for field in ("cache_creation_tokens", "cache_read_tokens"):
                if _pricing_summary_int(
                    raw_slot[field], field=f"by_role[{role!r}].{field}",
                ) != expected[field]:
                    raise ValueError(
                        f"Architect pricing by_role[{role!r}] projection "
                        "does not reconcile"
                    )
        if not math.isclose(
            _pricing_summary_cost(
                raw_slot["cost_usd"],
                field=f"by_role[{role!r}].cost_usd",
            ),
            math.fsum(expected["costs"]),
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"Architect pricing by_role[{role!r}] projection "
                "does not reconcile"
            )
        if (
            raw_slot["backends"] != sorted(expected["backends"])
            or raw_slot["models"] != sorted(expected["models"])
        ):
            raise ValueError(
                f"Architect pricing by_role[{role!r}] routes do not reconcile"
            )

    for field, expected in (
        ("by_backend", expected_by_backend),
        ("by_model", expected_by_model),
    ):
        raw_projection = arch_costs.get(field)
        if (
            type(raw_projection) is not dict
            or set(raw_projection) != set(expected)
        ):
            raise ValueError(f"Architect pricing {field} projection is invalid")
        for key, costs in expected.items():
            if not math.isclose(
                _pricing_summary_cost(
                    raw_projection[key], field=f"{field}[{key!r}]",
                ),
                math.fsum(costs),
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                raise ValueError(
                    f"Architect pricing {field} projection does not reconcile"
                )
    # Any incomplete child aggregate makes the parent ledger incomplete. This
    # includes both an unavailable corpus ref with exact retained calls and an
    # individual provider call whose physical pricing evidence is incomplete.
    return calls, not aggregate.complete


def _cost_summary_has_pricing_extension(costs: dict[str, Any]) -> bool:
    return any(field in costs for field in (
        "pricing_evidence_schema",
        "total_cache_creation_tokens", "total_cache_read_tokens",
        "pricing_evidence", "pricing_evidence_by_call",
    ))


def _implement_child_costs(costs: dict[str, Any]) -> dict[str, Any]:
    """Return an implement child's cost record in the reconciled shape.

    ``run_implement`` writes ``CostAccumulator.to_dict()``. It carries the
    aggregate ``pricing_evidence.complete`` but not Architect's derived
    ``pricing_rollup_incomplete``, which ``_architect_pricing_calls``
    requires. Derive that flag from the child's own evidence, and mark the
    copy's rollup incomplete whenever the evidence is incomplete, so an
    incomplete child record never reads as a complete cost. A record that
    has no pricing extension, already carries the flag, or lacks a boolean
    completeness to derive it from is returned unchanged for the shared
    reconciliation to judge.
    """

    if (
        not _cost_summary_has_pricing_extension(costs)
        or "pricing_rollup_incomplete" in costs
    ):
        return costs
    evidence = costs.get("pricing_evidence")
    complete = evidence.get("complete") if type(evidence) is dict else None
    rollup_incomplete = costs.get("rollup_incomplete")
    if type(complete) is not bool or type(rollup_incomplete) is not bool:
        return costs
    unloaded_refs = costs.get("unloaded_refs", 0)
    # CostAccumulator never reports complete evidence beside an incomplete
    # rollup, unloaded refs, or accounting debt; deriving the flag from all
    # of them makes such a contradiction fail the reconciliation instead of
    # passing it.
    pricing_rollup_incomplete = (
        not complete
        or rollup_incomplete
        or type(unloaded_refs) is not int
        or unloaded_refs != 0
        or costs.get("accounting_debt", False) is not False
    )
    return {
        **costs,
        "pricing_rollup_incomplete": pricing_rollup_incomplete,
        "rollup_incomplete": pricing_rollup_incomplete,
    }


def _implement_child_declares_accounting_debt(run_dir: Path | None) -> bool:
    """Return whether an implement child's summary declares accounting debt.

    A failing ``run_implement`` records its debt beside ``costs`` (status
    ``incomplete_accounting``, ``cost_usd_is_lower_bound``, cleanup-pending
    flags, ``accounting_debt_by_gate``) while the embedded cost record itself
    can still read complete. Read those terminal markers with Architect's own
    child-accounting vocabulary, from the top level and from an exception
    ``partial_summary``. An unreadable or malformed summary counts as debt.
    """

    from crucible.workflows.architect import (  # noqa: PLC0415
        _CHILD_ACCOUNTING_INCOMPLETE_STATUSES,
        _CHILD_TERMINAL_ACCOUNTING_FLAGS,
    )

    if run_dir is None:
        return True
    try:
        raw = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True
    if not isinstance(raw, dict):
        return True
    layers = [raw]
    if "partial_summary" in raw:
        partial = raw["partial_summary"]
        if not isinstance(partial, dict):
            return True
        layers.append(partial)
    for layer in layers:
        if "status" in layer and (
            not isinstance(layer["status"], str)
            or layer["status"] in _CHILD_ACCOUNTING_INCOMPLETE_STATUSES
        ):
            return True
        for field_name in _CHILD_TERMINAL_ACCOUNTING_FLAGS:
            if field_name in layer and layer[field_name] is not False:
                return True
        if layer.get("accounting_evidence", "complete") != "complete":
            return True
        for field_name in ("accounting_debt_by_gate", "accounting_debt_by_role"):
            if field_name in layer and layer[field_name] != {}:
                return True
    return False


def _server_error_call_bounds(
    costs: dict[str, Any],
) -> dict[int, UsageCostBounds] | None:
    """Per-call request bounds of a child cost summary.

    ``None`` unless ``request_bound_summary_covered`` recomputes that every
    incomplete call of the summary is a recovered server error or an
    implementer's call-wall bound with its bound; report labels grant
    nothing. A summary without call-wall entries gives exactly its
    server-error entries.
    """

    if request_bound_summary_covered(costs) is None:
        return None
    return {
        entry["call_index"]: UsageCostBounds.from_record(entry["cost_bounds"])
        for key in ("server_error_bounds_by_call", "call_wall_bounds_by_call")
        for entry in costs.get(key, ())
    }


def _server_error_row_fields(
    costs: dict[str, Any], cost_usd: float,
) -> dict[str, Any] | None:
    """The cost range of a task whose only gaps are request bounds.

    ``cost_usd`` stays the observed spend (the lower bound); the row adds the
    upper bound, the count of lost attempts of recovered server errors and
    the count of requests an implementer call's wall left unanswered, and is
    not rankable. A summary without call-wall entries gives exactly the
    server-error fields.
    """

    bounds = request_bound_summary_covered(costs)
    if bounds is None:
        return None
    lost = sum(
        1 for segment in bounds.segments
        if segment.policy == SERVER_ERROR_BOUND_POLICY
    )
    unanswered = sum(
        1 for segment in bounds.segments
        if segment.policy == CALL_WALL_BOUND_POLICY
    )
    if not unanswered:
        return {
            "cost_bound_policy": SERVER_ERROR_BOUND_POLICY,
            "cost_upper_bound_usd": cost_usd + server_error_excess_usd(bounds),
            "server_error_lost_attempts": lost,
            "rankable": False,
        }
    return {
        **({
            "cost_bound_policy": SERVER_ERROR_BOUND_POLICY,
            "server_error_lost_attempts": lost,
        } if lost else {}),
        "cost_upper_bound_usd": cost_usd + request_bound_excess_usd(bounds),
        "call_wall_bound_policy": CALL_WALL_BOUND_POLICY,
        "call_wall_unanswered_requests": unanswered,
        "rankable": False,
    }


def _rollup_architect_cost(
    cost: CostAccumulator, arch_costs: dict[str, Any], *, task_id: str
) -> float:
    """Replay an Architect run's physical calls or its legacy role totals."""

    if _cost_summary_has_pricing_extension(arch_costs):
        calls, force_incomplete = _architect_pricing_calls(arch_costs)
        total = _pricing_summary_cost(
            arch_costs.get("total_usd"), field="total_usd",
        )
        # A summary whose every incomplete call is a recovered server error
        # replays those calls with their bounds instead of an unloaded ref;
        # an accumulator that does not admit them books them as debt.
        call_bounds = (
            _server_error_call_bounds(arch_costs) if force_incomplete else None
        )
        for index, (role, backend, model, usage, evidence) in enumerate(calls):
            bounds = None if call_bounds is None else call_bounds.get(index)
            cost.record(
                role=role,
                usage=usage,
                backend_name=backend,
                model=model,
                pricing_evidence=evidence,
                **({} if bounds is None else {"cost_bounds": bounds}),
            )
        if force_incomplete and call_bounds is None:
            cost.note_unloaded_ref()
        return total

    total = _pricing_summary_cost(
        arch_costs.get("total_usd"), field="total_usd",
    )

    by_role = arch_costs.get("by_role") or {}
    attributed = 0.0
    attributed_usage = {
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_tokens": 0,
        "cache_read_tokens": 0,
    }
    if by_role:
        for role, slot in by_role.items():
            backends = slot.get("backends") or ["aggregate"]
            models = slot.get("models") or [None]
            usage = _CostShim(
                float(slot.get("cost_usd", 0.0) or 0.0),
                int(slot.get("input_tokens", 0) or 0),
                int(slot.get("output_tokens", 0) or 0),
                int(slot.get("cache_creation_tokens", 0) or 0),
                int(slot.get("cache_read_tokens", 0) or 0),
            )
            cost.record(
                role=role,
                usage=usage,
                backend_name=backends[0],
                model=models[0],
            )
            attributed += usage.cost_usd
            for field in attributed_usage:
                attributed_usage[field] += getattr(usage, field)
    else:
        cost.record(
            role=f"deepswe:{task_id}",
            usage=_CostShim(
                total,
                int(arch_costs.get("total_input_tokens", 0) or 0),
                int(arch_costs.get("total_output_tokens", 0) or 0),
                int(arch_costs.get("total_cache_creation_tokens", 0) or 0),
                int(arch_costs.get("total_cache_read_tokens", 0) or 0),
            ),
            backend_name="aggregate",
            model=None,
        )
        return total

    remainder = total - attributed
    remainder_usage = {
        field: (
            int(arch_costs.get(f"total_{field}", 0) or 0) - value
            if f"total_{field}" in arch_costs else 0
        )
        for field, value in attributed_usage.items()
    }
    if remainder < -1e-6 or any(value < 0 for value in remainder_usage.values()):
        raise ValueError("Architect aggregate usage is below role attribution")
    remainder = max(0.0, remainder)
    if remainder > 1e-9 or any(remainder_usage.values()):
        cost.record(
            role=f"deepswe:{task_id}:unattributed",
            usage=_CostShim(
                remainder,
                remainder_usage["input_tokens"],
                remainder_usage["output_tokens"],
                remainder_usage["cache_creation_tokens"],
                remainder_usage["cache_read_tokens"],
            ),
            backend_name="architect",
            model=None,
        )
    return total


def _prepare_task_corpus(
    corpus: Corpus,
    starter: Spec,
    *,
    task_id: str,
) -> bool:
    """Initialize a task Corpus or validate its stable lineage.

    Returns whether a prior lineage exists. Task ids are stable directory
    keys, so silently accepting changed repository/instruction content would
    reuse an unrelated plan. Fail closed and require a new spec root.
    """
    latest = corpus.latest_spec()
    if latest is None:
        corpus.put_spec(starter)
        return False
    expected = starter.project_context
    actual = latest.project_context
    if not (
        actual.project == expected.project
        and actual.repo_url == expected.repo_url
        and actual.base_commit == expected.base_commit
        and latest.intent == starter.intent
        and latest.plan_policy == starter.plan_policy
    ):
        raise ValueError(
            f"DeepSWE task {task_id!r} conflicts with existing Corpus "
            "lineage; use a new spec root for changed task content or "
            "planning-envelope policy"
        )
    return True


def _finish_storage_quota(
    quota: DirectoryGrowthQuota,
    summary: dict[str, Any],
    *,
    kill_if_already_exceeded=None,
) -> None:
    """Stop a quota monitor and retain its peak even when it raises."""

    if quota.exceeded and kill_if_already_exceeded is not None:
        # The monitor may trip during a container transition when no active id
        # is available to its one-shot callback. Kill the newly active sandbox
        # before surfacing the authoritative quota error.
        kill_if_already_exceeded()
    try:
        quota.__exit__(None, None, None)
    finally:
        summary["storage_peak_growth_bytes"] = quota.peak_growth_bytes


def _append_secondary_failure(
    summary: dict[str, Any],
    *,
    phase: str,
    kind: str,
    error: str,
) -> None:
    """Retain a later failure without replacing the initiating cause."""

    entry = {
        "phase": phase,
        "kind": kind,
        "error": error[:2000],
    }
    failures = summary.setdefault("secondary_failures", [])
    if entry not in failures:
        failures.append(entry)


def _preserve_architect_primary(
    summary: dict[str, Any],
    *,
    phase: str,
    kind: str,
    error: str,
) -> bool:
    """Record post-Architect infrastructure fallout as secondary.

    This applies only before hidden-verifier authority is consumed. Once the
    oracle starts, its one-shot terminal state remains the control-flow
    authority even when an earlier Architect attempt also failed.
    """

    architect_phase = summary.get("architect_failure_phase")
    architect_kind = summary.get("architect_failure_kind")
    rc = summary.get("rc")
    if (
        not isinstance(architect_phase, str)
        or not architect_phase
        or not isinstance(architect_kind, str)
        or not architect_kind
        or isinstance(rc, bool)
        or not isinstance(rc, int)
        or rc == 0
        or summary.get("hidden_invocation_measurement_ref") is not None
    ):
        return False
    summary["status"] = "candidate_failed"
    summary["failure_phase"] = architect_phase
    summary["failure_kind"] = architect_kind
    _append_secondary_failure(
        summary,
        phase=phase,
        kind=kind,
        error=error,
    )
    return True


def _single_call_write_roots(
    workspace: Path,
    base_commit: str,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the tracked top-level entries at ``base_commit`` as write roots.

    Untracked image content (build or dependency trees) never becomes write
    or journal scope. A name the tool path rules refuse, such as VCS
    metadata, is returned in the second tuple instead. So is a submodule
    (gitlink), which the mutation journal refuses as a nested repository; a
    tracked directory that contains one is replaced by its own tracked
    entries under the same rule.
    """

    from crucible.products.deepswe.git_safety import (  # noqa: PLC0415
        git_argv,
        sanitized_git_env,
    )
    from crucible.tools._paths import _normalized_relative  # noqa: PLC0415

    result = subprocess.run(
        git_argv("ls-tree", "-r", "-t", "-z", base_commit),
        cwd=str(workspace),
        capture_output=True,
        env=sanitized_git_env(),
        timeout=120,
        check=False,
    )
    if result.returncode != 0:
        raise InstanceContainerSetupError(
            "deepswe: cannot list tracked top-level entries for the "
            "single-call write scope: "
            + result.stderr.decode("utf-8", "replace")[-1000:]
        )
    children: dict[str, list[tuple[str, bytes]]] = {}
    gitlinks: list[str] = []
    for raw in result.stdout.split(b"\0"):
        if not raw:
            continue
        # Each entry is "<mode> <type> <object>\t<path>".
        header, separator, raw_path = raw.partition(b"\t")
        if not separator:
            raise InstanceContainerSetupError(
                "deepswe: unexpected git ls-tree entry while listing the "
                "single-call write scope"
            )
        path = raw_path.decode("utf-8", "surrogateescape")
        mode = header.split(b" ", 1)[0]
        parent = path.rpartition("/")[0]
        children.setdefault(parent, []).append((path, mode))
        if mode == b"160000":
            gitlinks.append(path)
    kept: set[str] = set()
    dropped: set[str] = set()
    pending = [""]
    while pending:
        for path, mode in children.get(pending.pop(), ()):
            if mode == b"160000" or _normalized_relative(path) != path:
                dropped.add(path)
            elif mode == b"040000" and any(
                link.startswith(path + "/") for link in gitlinks
            ):
                pending.append(path)
            else:
                kept.add(path)
    return tuple(sorted(kept)), tuple(sorted(dropped))


def _single_call_directive(spec: Spec, roots: tuple[str, ...]) -> Any:
    """Build the plan-less directive of the one implementer invocation."""

    from assay.types.dag import ImplementationDirective  # noqa: PLC0415

    return ImplementationDirective(
        slice_id=SINGLE_CALL_SLICE_ID,
        intent=spec.intent,
        files_in_scope=tuple(roots),
        creates_paths=(),
        verify_mode="tests",
        blast_radius={},
    )


def _single_call_implement_args(
    args: argparse.Namespace,
    *,
    instance_spec_dir: Path,
    budget_usd: float,
) -> argparse.Namespace:
    """Project the sweep options the implement workflow and its pool read."""

    return argparse.Namespace(
        spec=instance_spec_dir,
        slice_id=SINGLE_CALL_SLICE_ID,
        backend_config=args.backend_config,
        max_turns=args.max_turns,
        budget_usd=budget_usd,
        backend_limit_mode=getattr(args, "backend_limit_mode", None),
        backend_limit_deadline_seconds=getattr(
            args, "backend_limit_deadline_seconds", None,
        ),
        diagnostic_cost_policy=None,
        # A reply cut at the output limit costs one turn of the one call
        # instead of ending it (bounded inside max_turns by the backend).
        output_limit_continuation=True,
        # The first denial at the consecutive-read limit gives the one call
        # one write-only turn instead of ending it; the OpenAI-compatible
        # bridge's rule (see SINGLE_CALL_READ_LIMIT_WRITE_TURN).
        read_limit_write_turn=True,
    )


def _run_single_call_authoring(
    *,
    inst: DeepSWEInstance,
    args: argparse.Namespace,
    run_dir: Path,
    cost: CostAccumulator,
    summary: dict[str, Any],
    instance_corpus: Corpus,
    instance_spec_dir: Path,
    host_workspace: Path,
    authoring_id: str,
    task_budget_usd: float,
) -> tuple[int, Exception | None, dict[str, Any]] | None:
    """Run the ONE implementer invocation of ``--single-call``.

    ``inst`` carries the full base commit. Returns ``None`` after recording
    a setup refusal before any provider construction, otherwise
    ``(rc, error, settlement)`` where ``settlement`` holds the final journal
    attestation taken right after the call (``None`` when unproven).
    """

    from crucible.workflows import implement as implement_workflow  # noqa: PLC0415
    from crucible.workflows._development_budget import (  # noqa: PLC0415
        DevelopmentBudgetLedger,
    )
    from crucible.workflows.tier import (  # noqa: PLC0415
        attest_mutation_journal_settlement,
    )

    roots, dropped = _single_call_write_roots(
        host_workspace, inst.base_commit_hash,
    )
    summary["single_call_write_roots"] = list(roots)
    summary["single_call_write_roots_dropped"] = list(dropped)
    if not roots:
        summary.update({
            "rc": 2,
            "authoring_status": "failed",
            "status": "setup_failed",
            "failure_phase": _SINGLE_CALL_FAILURE_PHASE,
            "failure_kind": "single_call_write_scope_empty",
            "error": (
                "the base commit tracks no top-level entry the write tools "
                "accept; the single call has no write scope"
            ),
        })
        return None
    spec = instance_corpus.latest_spec()
    if spec is None:
        raise RuntimeError("single-call task Corpus has no Spec")
    directive = _single_call_directive(spec, roots)
    ledger = DevelopmentBudgetLedger(
        _single_call_development_budget_policy(task_budget_usd)
    )
    impl_args = _single_call_implement_args(
        args, instance_spec_dir=instance_spec_dir, budget_usd=task_budget_usd,
    )
    operation_id = _single_call_operation_id(inst.task_id)
    try:
        _persist_single_call_started_marker(
            instance_spec_dir.parent, inst=inst, operation_id=operation_id,
        )
    except OSError as exc:
        summary.update({
            "rc": 2,
            "authoring_status": "failed",
            "status": "setup_failed",
            "failure_phase": _SINGLE_CALL_FAILURE_PHASE,
            "failure_kind": "single_call_start_marker_unwritable",
            "error": (
                "cannot durably record the start of the single call; it was "
                f"not made: {type(exc).__name__}: {exc}"
            )[:2000],
        })
        return None
    summary["single_call_operation_id"] = operation_id
    error: Exception | None = None
    try:
        with _outcome.child_operation(
            run_dir,
            operation_id=operation_id,
            workflow="implement",
        ):
            rc = implement_workflow.run_implement(
                impl_args,
                cwd=host_workspace,
                directive=directive,
                system_prompt=DEEPSWE_SYSTEM_PROMPT,
                development_budget_ledger=ledger,
                container_id=authoring_id,
                container_workdir="/app",
                read_call_limit=SINGLE_CALL_READ_CALL_LIMIT,
            )
    except Exception as exc:  # noqa: BLE001 - account before returning
        error = exc
        rc = 3
        logger.warning(
            "deepswe: task %s single call raised %s: %s; recovering its run "
            "cost before halting",
            inst.task_id, type(exc).__name__, exc,
        )

    settlement: dict[str, Any] = {
        "schema_version": SINGLE_CALL_SETTLEMENT_SCHEMA,
        "final_attestation": None,
    }
    try:
        final = attest_mutation_journal_settlement(
            corpus=instance_corpus,
            cwd=host_workspace,
            tier_id=_SINGLE_CALL_ATTESTATION_TIER_ID,
            operation_id=operation_id,
            task_id=inst.task_id,
            ext_id=inst.ext_id,
            expected_base_commit=inst.base_commit_hash,
            max_patch_bytes=args.max_patch_bytes,
        )
        settlement["final_attestation"] = _validate_tier_mutation_settlement(
            final,
            inst=inst,
            host_workspace=host_workspace,
            tier_id=_SINGLE_CALL_ATTESTATION_TIER_ID,
            operation_id=operation_id,
            tier_run_dir=None,
            max_patch_bytes=args.max_patch_bytes,
        )
    except Exception as exc:  # noqa: BLE001 - the capture gate fails closed
        settlement["final_attestation_error"] = (
            f"{type(exc).__name__}: {exc}"
        )[:2000]

    summary["rc"] = int(rc)
    summary["authoring_status"] = (
        "error" if error is not None else "passed" if rc == 0 else "failed"
    )
    summary["status"] = (
        "cascade_error" if error is not None else "verification_pending"
    )
    if error is not None:
        summary["error"] = f"{type(error).__name__}: {error}"[:500]

    # The implement child keeps its cost rollup in its own run summary; read
    # it back through the saga binding exactly as the cascade reads Architect.
    child_run_dir: Path | None = None
    try:
        call_costs, typed_child, child_run_dir = _architect_run_cost(
            run_dir, operation_id, workflow="implement",
        )
        if typed_child is not None:
            summary["single_call_run_id"] = typed_child.run_id
            summary["single_call_terminal_class"] = (
                typed_child.terminal_class.value
            )
        if child_run_dir is not None:
            summary["single_call_run_dir"] = str(child_run_dir)
        if call_costs is not None:
            call_costs = _implement_child_costs(call_costs)
            summary["cost_usd"] = _rollup_architect_cost(
                cost, call_costs, task_id=inst.task_id,
            )
            server_error_fields = _server_error_row_fields(
                call_costs, summary["cost_usd"],
            )
            summary["cost_incomplete"] = bool(
                call_costs.get("rollup_incomplete", False)
            ) and server_error_fields is None
            if server_error_fields is not None:
                summary.update(server_error_fields)
            # Debt the child declares beside its cost record makes the
            # recorded dollars a lower bound for the task and the sweep.
            if _implement_child_declares_accounting_debt(child_run_dir):
                summary["cost_incomplete"] = True
                cost.note_unloaded_ref()
            if _cost_summary_has_pricing_extension(call_costs):
                summary["single_call_costs"] = call_costs
        else:
            logger.warning(
                "deepswe: task %s - no single-call cost summary found; "
                "aggregate budget is no longer trustworthy", inst.task_id,
            )
            summary["cost_incomplete"] = True
    except Exception as exc:  # noqa: BLE001 - cost reporting must not fail the task
        logger.warning(
            "deepswe: task %s single-call cost rollup failed (%s); aggregate "
            "budget is no longer trustworthy",
            inst.task_id, exc,
        )
        summary["cost_incomplete"] = True
    child_summary = _architect_run_summary(child_run_dir)
    if child_summary is not None:
        classification = child_summary.get("classification")
        if isinstance(classification, str) and classification:
            summary["single_call_classification"] = classification
    summary["development_budget"] = ledger.to_summary()
    if rc != 0 or error is not None:
        summary["failure_phase"] = _SINGLE_CALL_FAILURE_PHASE
        summary["failure_kind"] = (
            type(error).__name__
            if error is not None
            else summary.get("single_call_classification")
            or "single_call_failed"
        )
    return int(rc), error, settlement


_KEPT_RECORD_ERRORS = {
    "kept_record_unreadable": (
        "the kept record or its patch could not be read; no container was "
        "started"
    ),
    "kept_record_incomplete": (
        "the kept record lacks {missing} required field(s); no container was "
        "started"
    ),
    "kept_record_invalid": (
        "the kept record is not a valid kept single-call record; no container "
        "was started"
    ),
    "kept_record_mismatch": "the kept record does not match this task: {field}",
}


def _record_kept_record_failure(
    summary: dict[str, Any],
    error: _kept_suite.KeptRecordError,
) -> None:
    """Record a refused kept record: a fixed sentence, counts and one word."""

    summary.update({
        "rc": 2,
        "authoring_status": "failed",
        "status": "setup_failed",
        "failure_phase": _KEPT_SUITE_RECORD_FAILURE_PHASE,
        "failure_kind": error.end,
        "kept_suite_end": error.end,
        "kept_suite_calls_new": 0,
        "error": _KEPT_RECORD_ERRORS[error.end].format(
            missing=int(error.missing), field=error.field,
        ),
    })


def _kept_suite_play_paths(
    *,
    workspace_root: Path,
    task_log_root: Path,
    task_run_dir: Path,
) -> tuple[Path, Path, Path]:
    """(play checkout, play container /logs, play runner log folder)."""

    return (
        workspace_root / KEPT_SUITE_PLAY_DIR,
        task_log_root / KEPT_SUITE_PLAY_DIR,
        task_run_dir / KEPT_SUITE_PLAY_DIR,
    )


def _kept_suite_registration(
    summary: dict[str, Any],
    key: str,
    register_container: Callable[[str], None] | None,
) -> Callable[[str], None]:
    """A registration callback that writes each registered container id
    into ``summary[key]`` first, then calls ``register_container`` when it
    is not None. The last registration of a start is its container (a
    module-cache probe registers earlier), so a container that fails its
    readiness proof after it started is still known to the cleanup."""

    def _register(reference: str) -> None:
        summary[key] = reference
        if register_container is not None:
            register_container(reference)

    return _register


def _apply_kept_candidate(
    workspace: Path,
    candidate: DeepSWECandidate,
    *,
    expected_base_commit: str,
    max_bytes: int,
) -> CandidateApplyReport:
    """Apply the kept candidate's bytes to one clean checkout (host Git)."""

    return prepare_candidate_replay(
        workspace,
        candidate,
        expected_base_commit=expected_base_commit,
        max_bytes=max_bytes,
    )


def _run_kept_suite_play(
    spec: Any,
    *,
    cwd: Path,
    log_dir: Path,
    parameters: dict[str, Any],
) -> Any:
    """Play the visible development suite once on the play checkout.

    Returns the gate's ``BuildVerifyOutcome``; the gate module is imported
    here, lazily, as the other development plays of this workflow do.
    """

    from crucible.workflows import _build_verify  # noqa: PLC0415

    return _build_verify.build_and_verify(
        spec,
        slice_id=_kept_suite.PLAY_SLICE_ID,
        cwd=str(cwd),
        log_dir=log_dir,
        extra_parameters=dict(parameters),
        gate="dev_verify",
    )


def _kept_suite_harness_end(
    summary: dict[str, Any],
    end: str,
    *,
    status: str,
    failure_phase: str = _KEPT_SUITE_FAILURE_PHASE,
    error: str | None = None,
) -> None:
    """Record an end after which the row is never graded."""

    summary.update({
        "rc": 2,
        "status": status,
        "failure_phase": failure_phase,
        "failure_kind": end,
        "kept_suite_end": end,
    })
    if error is not None:
        summary["error"] = error[:500]


def _attest_kept_suite_checkout(
    *,
    inst: DeepSWEInstance,
    args: argparse.Namespace,
    instance_corpus: Corpus,
    host_workspace: Path,
    tier_id: str,
    operation_id: str,
) -> dict[str, Any]:
    """Attest the graded checkout; raise when the attestation is unproven."""

    from crucible.workflows.tier import (  # noqa: PLC0415
        attest_mutation_journal_settlement,
    )

    attestation = attest_mutation_journal_settlement(
        corpus=instance_corpus,
        cwd=host_workspace,
        tier_id=tier_id,
        operation_id=operation_id,
        task_id=inst.task_id,
        ext_id=inst.ext_id,
        expected_base_commit=inst.base_commit_hash,
        max_patch_bytes=args.max_patch_bytes,
    )
    return _validate_tier_mutation_settlement(
        attestation,
        inst=inst,
        host_workspace=host_workspace,
        tier_id=tier_id,
        operation_id=operation_id,
        tier_run_dir=None,
        max_patch_bytes=args.max_patch_bytes,
    )


def _record_kept_suite_retry_cost(
    *,
    inst: DeepSWEInstance,
    run_dir: Path,
    cost: CostAccumulator,
    summary: dict[str, Any],
    operation_id: str,
) -> None:
    """Read the further call's cost back under keys of its own.

    ``cost_usd`` holds the further call's dollars only; the kept call's
    figures stay under their own keys.
    """

    child_run_dir: Path | None = None
    try:
        call_costs, typed_child, child_run_dir = _architect_run_cost(
            run_dir, operation_id, workflow="implement",
        )
        if typed_child is not None:
            summary["kept_suite_retry_run_id"] = typed_child.run_id
            summary["kept_suite_retry_terminal_class"] = (
                typed_child.terminal_class.value
            )
        if child_run_dir is not None:
            summary["kept_suite_retry_run_dir"] = str(child_run_dir)
        if call_costs is not None:
            call_costs = _implement_child_costs(call_costs)
            summary["cost_usd"] = _rollup_architect_cost(
                cost, call_costs, task_id=inst.task_id,
            )
            server_error_fields = _server_error_row_fields(
                call_costs, summary["cost_usd"],
            )
            summary["cost_incomplete"] = bool(
                call_costs.get("rollup_incomplete", False)
            ) and server_error_fields is None
            if server_error_fields is not None:
                summary.update(server_error_fields)
            if _implement_child_declares_accounting_debt(child_run_dir):
                summary["cost_incomplete"] = True
                cost.note_unloaded_ref()
            if _cost_summary_has_pricing_extension(call_costs):
                summary["kept_suite_retry_costs"] = call_costs
        else:
            logger.warning(
                "deepswe: task %s - no kept-suite retry cost summary found; "
                "aggregate budget is no longer trustworthy", inst.task_id,
            )
            summary["cost_incomplete"] = True
    except Exception as exc:  # noqa: BLE001 - cost reporting must not fail the task
        logger.warning(
            "deepswe: task %s kept-suite retry cost rollup failed (%s); "
            "aggregate budget is no longer trustworthy",
            inst.task_id, exc,
        )
        summary["cost_incomplete"] = True
    child_summary = _architect_run_summary(child_run_dir)
    if child_summary is not None:
        classification = child_summary.get("classification")
        if isinstance(classification, str) and classification:
            summary["kept_suite_retry_classification"] = classification


def _run_kept_suite_row(
    *,
    inst: DeepSWEInstance,
    args: argparse.Namespace,
    run_dir: Path,
    cost: CostAccumulator,
    summary: dict[str, Any],
    record: _kept_suite.KeptRecord,
    instance_corpus: Corpus,
    instance_spec_dir: Path,
    host_workspace: Path,
    play_root: Path,
    play_log_dir: Path,
    play_run_log: Path,
    authoring_id: str,
    base_commit: str,
    container_scope: str,
    settlement_labels: Callable[..., dict[str, str]],
    register_container: Callable[[str], None] | None,
    gate_parameters: dict[str, Any],
    guard_undecided: bool,
    quota_exceeded: Callable[[], bool],
) -> tuple[int, Exception | None, dict[str, Any]] | None:
    """Run the kept steps of ``--kept-suite-retry`` for one task.

    ``inst`` carries the full base commit. Seeds the graded checkout from
    the kept candidate, plays the visible development suite once in the
    separate play checkout, and makes at most one further implementer
    invocation. Returns ``None`` after recording an end after which the row
    is never graded, otherwise ``(rc, error, settlement)``; the settlement's
    ``final_attestation`` is what the capture gate compares.
    """

    from crucible.workflows import implement as implement_workflow  # noqa: PLC0415
    from crucible.workflows._development_budget import (  # noqa: PLC0415
        DevelopmentBudgetLedger,
    )

    # 1. The kept call's facts, under keys of their own.
    summary.update({
        "kept_suite_record_sha256": record.record_sha256,
        "kept_suite_source_summary_sha256": record.source_summary_sha256,
        "kept_suite_sweep_summary_sha256": record.sweep_summary_sha256,
        "kept_suite_kept_candidate_sha256": record.candidate_sha256,
        "kept_suite_kept_cost_usd": record.cost_usd,
        "kept_suite_kept_cost_upper_bound_usd": record.cost_upper_bound_usd,
        "kept_suite_kept_cost_incomplete": record.cost_incomplete,
        "kept_suite_kept_policy": dict(record.single_call_policy),
        "kept_suite_implementer_route_sha256": canonical_fingerprint(
            _effective_deepswe_backend_pricing_identity(args=args)["roles"][
                "implementer"
            ]
        ),
        "kept_suite_calls_new": 0,
        "kept_suite_retry_operation_id": None,
        "kept_suite_verdict": None,
        "kept_suite_end": None,
        "cost_incomplete": False,
    })

    # 2. Seed the graded checkout and prove it renders as the kept patch.
    seed_started = time.monotonic()
    seed_record: dict[str, Any] = {
        "apply_status": None,
        "render_matched": False,
        "replay_status": None,
        "seconds": 0.0,
    }

    def _seed_unproven(error: str) -> None:
        seed_record["seconds"] = time.monotonic() - seed_started
        summary["kept_suite_seed"] = dict(seed_record)
        _kept_suite_harness_end(
            summary, "kept_seed_unproven", status="setup_failed", error=error,
        )
        summary["authoring_status"] = "failed"

    try:
        kept_candidate = candidate_from_image_patch(
            record.patch,
            files_modified=(),
            raw_diff_bytes=len(record.patch),
            max_bytes=args.max_patch_bytes,
        )
        seed_apply = _apply_kept_candidate(
            host_workspace,
            kept_candidate,
            expected_base_commit=base_commit,
            max_bytes=args.max_patch_bytes,
        )
    except Exception as exc:  # noqa: BLE001 - typed harness end
        _seed_unproven(f"{type(exc).__name__}: {exc}")
        return None
    seed_record["apply_status"] = seed_apply.status.value
    if seed_apply.status != CandidateApplyStatus.APPLIED:
        _seed_unproven("the kept candidate did not apply to the graded checkout")
        return None
    try:
        seed_render_id = start_patch_render_container(
            inst,
            host_workspace=host_workspace,
            container_name=managed_container_name(
                prefix="deepswe",
                scope=container_scope,
                task_id=inst.task_id,
                phase="kept-seed-render",
            ),
            labels=settlement_labels(phase="kept-seed-patch-render"),
            register_container=_kept_suite_registration(
                summary, "kept_suite_seed_render_container_id",
                register_container,
            ),
        )
        summary["kept_suite_seed_render_container_id"] = seed_render_id
        summary["render_container_ids"].append(seed_render_id)
        try:
            rendered = capture_model_patch_from_container(
                seed_render_id,
                base_commit=base_commit,
                max_bytes=args.max_patch_bytes,
            )
        finally:
            stop_instance_container_strict(seed_render_id)
            summary["kept_suite_seed_render_container_id"] = None
    except Exception as exc:  # noqa: BLE001 - typed harness end
        _seed_unproven(f"{type(exc).__name__}: {exc}")
        return None
    seed_record["render_matched"] = rendered == record.patch
    if not seed_record["render_matched"]:
        _seed_unproven("the seeded checkout does not render as the kept patch")
        return None
    try:
        seed_replay = prove_image_replay(
            kept_candidate,
            seed_apply,
            rendered,
            expected_base_commit=base_commit,
            max_bytes=args.max_patch_bytes,
        )
    except Exception as exc:  # noqa: BLE001 - typed harness end
        _seed_unproven(f"{type(exc).__name__}: {exc}")
        return None
    seed_record["replay_status"] = seed_replay.status.value
    if seed_replay.status != PristineReplayStatus.PASSED:
        _seed_unproven("the seeded checkout's replay proof did not pass")
        return None
    try:
        seed_attestation = _attest_kept_suite_checkout(
            inst=inst,
            args=args,
            instance_corpus=instance_corpus,
            host_workspace=host_workspace,
            tier_id=_KEPT_SUITE_SEED_TIER_ID,
            operation_id="kept-suite-seed",
        )
    except Exception as exc:  # noqa: BLE001 - typed harness end
        _seed_unproven(f"{type(exc).__name__}: {exc}")
        return None
    seed_record["seconds"] = time.monotonic() - seed_started
    summary["kept_suite_seed"] = dict(seed_record)

    # 3. The play: once, in the separate checkout and its own container.
    play_started = time.monotonic()
    outcome: Any = None
    play_raised = False
    try:
        play_apply = _apply_kept_candidate(
            play_root,
            kept_candidate,
            expected_base_commit=base_commit,
            max_bytes=args.max_patch_bytes,
        )
        if play_apply.status != CandidateApplyStatus.APPLIED:
            raise InstanceContainerSetupError(
                "the kept candidate did not apply to the play checkout"
            )
        play_id = start_authoring_container(
            inst,
            host_logs_dir=play_log_dir,
            host_workspace=play_root,
            container_name=managed_container_name(
                prefix="deepswe",
                scope=container_scope,
                task_id=inst.task_id,
                phase="kept-suite-play",
            ),
            labels=settlement_labels(phase="kept-suite-play"),
            register_container=_kept_suite_registration(
                summary, "kept_suite_play_container_id", register_container,
            ),
        )
        summary["kept_suite_play_container_id"] = play_id
        play_parameters = {
            **gate_parameters,
            "deepswe_metadata": {
                **gate_parameters["deepswe_metadata"],
                "container_id": play_id,
                "logs_dir": str(play_log_dir),
            },
        }
        outcome = _run_kept_suite_play(
            instance_corpus.latest_spec(),
            cwd=play_root,
            log_dir=play_run_log,
            parameters=play_parameters,
        )
    except Exception as exc:  # noqa: BLE001 - the play's verdict is play_error
        play_raised = True
        outcome = None
        logger.warning(
            "deepswe: task %s kept-suite play raised %s: %s",
            inst.task_id, type(exc).__name__, exc,
        )
    play = _kept_suite.suite_play_from_outcome(
        outcome, raised=play_raised, seconds=time.monotonic() - play_started,
    )
    verdict = _kept_suite.suite_verdict(play)
    summary["kept_suite_verdict"] = verdict
    summary["kept_suite_play"] = {
        "verdict": verdict,
        "classification": play.classification,
        "returncode": play.returncode,
        "values": {
            key: play.values[key]
            for key in _KEPT_SUITE_PLAY_VALUE_KEYS
            if key in play.values
        },
        "seconds": play.seconds,
    }

    # 4. Play cleanup, before any further step and any model call.
    try:
        play_container = summary.get("kept_suite_play_container_id")
        if play_container is not None:
            stop_instance_container_strict(play_container)
            summary["kept_suite_play_container_id"] = None
        remove_rust_build_output_directory(play_root)
        _kept_suite.remove_play_checkout(play_root)
    except Exception as exc:  # noqa: BLE001 - typed harness end
        summary["cleanup_errors"].append(
            f"kept-suite play: {type(exc).__name__}: {exc}"[:500]
        )
        _kept_suite_harness_end(
            summary, "suite_cleanup_failed", status="candidate_failed",
        )
        return None
    if quota_exceeded():
        _kept_suite_harness_end(
            summary,
            "suite_storage_exceeded",
            status="storage_quota_exceeded",
            failure_phase="storage_quota",
        )
        return None

    # 5. The graded checkout is still the seed.
    try:
        play_attestation = _attest_kept_suite_checkout(
            inst=inst,
            args=args,
            instance_corpus=instance_corpus,
            host_workspace=host_workspace,
            tier_id=_KEPT_SUITE_PLAY_TIER_ID,
            operation_id="kept-suite-play",
        )
    except Exception as exc:  # noqa: BLE001 - typed harness end
        _kept_suite_harness_end(
            summary,
            "seed_changed_unexpectedly",
            status="candidate_failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        return None
    if not _kept_suite.workspace_equal(seed_attestation, play_attestation):
        _kept_suite_harness_end(
            summary, "seed_changed_unexpectedly", status="candidate_failed",
        )
        return None

    # 6. Failing ids: read from this play only, filtered on the checkout.
    read_ids = (
        _kept_suite.read_failing_ids(play.raw_output)
        if verdict == "regressed"
        else ()
    )
    admitted = _kept_suite.admissible_failing_ids(read_ids, host_workspace)
    summary["kept_suite_failing_ids_read"] = len(read_ids)
    summary["kept_suite_failing_ids_admitted"] = len(admitted)
    summary["kept_suite_failing_ids_dropped"] = len(read_ids) - len(admitted)

    # 7. Write roots of the one further call. A scope that cannot be read
    # admits no call; the row is still graded as the kept candidate.
    try:
        roots, dropped = _single_call_write_roots(
            host_workspace, inst.base_commit_hash,
        )
    except Exception as exc:  # noqa: BLE001 - no scope admits no retry
        roots, dropped = (), ()
        _append_secondary_failure(
            summary,
            phase=_KEPT_SUITE_FAILURE_PHASE,
            kind="write_scope_unreadable",
            error=f"{type(exc).__name__}: {exc}",
        )
    summary["kept_suite_write_roots"] = list(roots)
    summary["kept_suite_write_roots_dropped"] = list(dropped)

    # 8. Admission.
    remaining = _kept_suite.remaining_budget(record)
    summary["kept_suite_remaining_budget_usd"] = remaining
    kept_settlement = _kept_suite.settlement_payload(
        seed_attestation=seed_attestation,
        play_attestation=play_attestation,
        verdict=verdict,
        final_attestation=play_attestation,
    )

    def _graded_as_kept(end: str) -> tuple[int, None, dict[str, Any]]:
        summary.update({
            "kept_suite_end": end,
            "rc": 0,
            "authoring_status": "kept_candidate",
            "status": "verification_pending",
        })
        return 0, None, kept_settlement

    refusal = _kept_suite.retry_admission(
        verdict=verdict,
        guard_undecided=guard_undecided,
        kept_cost_incomplete=record.cost_incomplete,
        remaining_budget_usd=remaining,
        admissible_ids=len(admitted),
        write_roots=len(roots),
    )
    if refusal is not None:
        return _graded_as_kept(refusal)

    # 9. The retry: the single call's call with one new intent.
    spec = instance_corpus.latest_spec()
    if spec is None:
        raise RuntimeError("kept-suite task Corpus has no Spec")
    directive = dataclasses.replace(
        _single_call_directive(spec, roots),
        intent=_kept_suite.retry_intent(spec.intent, admitted),
    )
    ledger = DevelopmentBudgetLedger(
        _single_call_development_budget_policy(remaining)
    )
    impl_args = _single_call_implement_args(
        args, instance_spec_dir=instance_spec_dir, budget_usd=remaining,
    )
    operation_id = _kept_suite.retry_operation_id(
        inst.task_id, record.candidate_sha256,
    )

    # 10. Storage, then the marker, then the call; nothing earlier writes it.
    if quota_exceeded():
        _kept_suite_harness_end(
            summary,
            "suite_storage_exceeded",
            status="storage_quota_exceeded",
            failure_phase="storage_quota",
        )
        return None
    try:
        _persist_kept_suite_retry_marker(
            instance_spec_dir.parent,
            inst=inst,
            operation_id=operation_id,
            kept_candidate_sha256=record.candidate_sha256,
        )
    except OSError:
        # The write may have failed after the file was placed; no call is
        # made, so a marker left here would claim a call that never started.
        try:
            _kept_suite_retry_marker_path(instance_spec_dir.parent).unlink(
                missing_ok=True,
            )
        except OSError as exc:
            _append_secondary_failure(
                summary,
                phase=_KEPT_SUITE_FAILURE_PHASE,
                kind="retry_marker_unremoved",
                error=f"{type(exc).__name__}: {exc}",
            )
        return _graded_as_kept("retry_refused_marker_unwritable")
    summary["kept_suite_retry_operation_id"] = operation_id
    summary["kept_suite_calls_new"] = 1
    error: Exception | None = None
    try:
        with _outcome.child_operation(
            run_dir,
            operation_id=operation_id,
            workflow="implement",
        ):
            rc = implement_workflow.run_implement(
                impl_args,
                cwd=host_workspace,
                directive=directive,
                system_prompt=DEEPSWE_SYSTEM_PROMPT,
                development_budget_ledger=ledger,
                container_id=authoring_id,
                container_workdir="/app",
                read_call_limit=SINGLE_CALL_READ_CALL_LIMIT,
            )
    except Exception as exc:  # noqa: BLE001 - account before returning
        error = exc
        rc = 3
        logger.warning(
            "deepswe: task %s kept-suite retry raised %s: %s; recovering its "
            "run cost before halting",
            inst.task_id, type(exc).__name__, exc,
        )

    # 11. The checkout after the call.
    retry_attestation: dict[str, Any] | None
    try:
        retry_attestation = _attest_kept_suite_checkout(
            inst=inst,
            args=args,
            instance_corpus=instance_corpus,
            host_workspace=host_workspace,
            tier_id=_KEPT_SUITE_RETRY_TIER_ID,
            operation_id=operation_id,
        )
    except Exception as exc:  # noqa: BLE001 - the end records it unproven
        retry_attestation = None
        _append_secondary_failure(
            summary,
            phase=_KEPT_SUITE_FAILURE_PHASE,
            kind="retry_attestation_unproven",
            error=f"{type(exc).__name__}: {exc}",
        )

    # 12. The further call's cost, under its own keys.
    _record_kept_suite_retry_cost(
        inst=inst,
        run_dir=run_dir,
        cost=cost,
        summary=summary,
        operation_id=operation_id,
    )
    summary["development_budget"] = ledger.to_summary()

    # 13. The end.
    end = _kept_suite.retry_end(
        raised=error is not None,
        rc=int(rc),
        attested=retry_attestation is not None,
        changed=(
            retry_attestation is not None
            and not _kept_suite.workspace_equal(
                seed_attestation, retry_attestation,
            )
        ),
    )
    summary["kept_suite_end"] = end
    summary["rc"] = int(rc)
    summary["authoring_status"] = (
        "error" if error is not None else "passed" if rc == 0 else "failed"
    )
    summary["status"] = "cascade_error" if error is not None else "verification_pending"
    if error is not None:
        summary["error"] = f"{type(error).__name__}: {error}"[:500]
    if rc != 0 or error is not None:
        summary["failure_phase"] = _KEPT_SUITE_FAILURE_PHASE
        summary["failure_kind"] = (
            type(error).__name__
            if error is not None
            else summary.get("kept_suite_retry_classification")
            or "kept_suite_retry_failed"
        )
    if end in _kept_suite.HARNESS_ENDS or retry_attestation is None:
        summary["status"] = "candidate_failed"
        if summary.get("failure_phase") is None:
            summary["failure_phase"] = _KEPT_SUITE_FAILURE_PHASE
            summary["failure_kind"] = end
        return None
    return int(rc), error, _kept_suite.settlement_payload(
        seed_attestation=seed_attestation,
        play_attestation=play_attestation,
        verdict=verdict,
        final_attestation=retry_attestation,
    )


def _run_task_cascade(
    inst: DeepSWEInstance,
    *,
    args: argparse.Namespace,
    run_dir: Path,
    cost: CostAccumulator,
    child_budget_usd: float | None = None,
) -> dict[str, Any]:
    """Run one DeepSWE task end-to-end with isolated execution capabilities.
    Returns a per-task summary dict for the run-level summary.json.

    Container lifecycle:

    1. AUTHORING container (``/app`` + ``/logs``, no ``/tests``, no
       ``/solution``) — the cascade body (Implementer, Defender,
       per-round ``dev_verify``) runs against this. Hidden tests are
       structurally absent.
    2. BASELINE container — runs the same public verification command against
       an independently populated clean checkout so pre-existing failures are
       distinguished from candidate regressions.
    3. SOURCE RENDER container — after authoring is stopped, renders the
       candidate with image Git from the authoring checkout, with no hidden
       mounts and a streaming byte cap.
    4. VERIFIER replay checkout — independently populated, receives those
       exact bytes, and is rendered again by a fresh no-tests image container.
       Only byte identity between the two image renderings issues replay proof.
    5. GRADING checkout — independently populated from the same immutable
       image and base commit, but never receives the candidate on the host.
    6. VERIFIER container (``/app`` + ``/logs`` + private ``/tests:ro``
       snapshot) — starts against the fresh grading checkout so the dataset
       grader applies ``model.patch`` exactly once. Run exactly once for the
       dataset reward and prove its retained patch equals the candidate.

    Failures inside this function are caught + logged + reported
    in the returned dict; they do NOT propagate to the worker loop
    (so one task's failure can't block the rest of the sweep).
    """
    run_dir = Path(run_dir).expanduser().resolve()
    # Lazy import — run_architect pulls a lot of optional surface.
    from crucible.workflows.architect import run_architect  # noqa: PLC0415

    instance_spec_dir = (
        run_dir.parent.parent / _instance_root_name(args) / inst.task_id
        / "corpus"
    )
    task_run_dir = run_dir / "instances" / inst.task_id
    task_log_root = task_run_dir / "logs"
    authoring_log_dir = task_log_root / "authoring"
    baseline_log_dir = task_log_root / "baseline"
    # This directory is never mounted into a model-accessible container.
    # Stale authoring output therefore cannot preseed reward.txt/model.patch.
    instance_log_dir = task_log_root / "hidden-verifier"
    private_root = task_run_dir / "private"
    workspace_root = run_dir / "workspaces" / inst.task_id
    authoring_log_dir.mkdir(parents=True, exist_ok=True)
    baseline_log_dir.mkdir(parents=True, exist_ok=True)
    instance_log_dir.mkdir(parents=True, exist_ok=True)
    private_root.mkdir(parents=True, exist_ok=True)
    workspace_root.mkdir(parents=True, exist_ok=True)
    instance_spec_dir.mkdir(parents=True, exist_ok=True)

    assigned_task_budget = (
        args.budget_usd_per_instance
        if child_budget_usd is None else child_budget_usd
    )
    planning_envelope = _deepswe_planning_envelope(
        assigned_task_budget, planner_count=args.planner_count,
    )
    summary: dict[str, Any] = {
        "task_id": inst.task_id,
        "ext_id": inst.ext_id,
        "repo": inst.repo,
        "language": inst.language,
        "category": inst.category,
        "status": "pending",
        "container_id": None,
        "baseline_container_id": None,
        "verifier_container_id": None,
        "render_container_id": None,
        "render_container_ids": [],
        "rc": None,
        "reward": None,
        "resolved": None,
        "reward_counts": None,
        "reward_error": None,
        "verification_rc": None,
        "verify_returncode": None,
        "command_returncode": None,
        "baseline_test_returncode": None,
        "new_test_returncode": None,
        "diagnostics_persisted": None,
        "verifier_stdout_bytes": None,
        "verifier_stderr_bytes": None,
        "verifier_stdout_truncated": None,
        "verifier_stderr_truncated": None,
        "hidden_verifier_measurement_ref": None,
        "hidden_verifier_lifecycle_ref": None,
        "hidden_invocation_measurement_ref": None,
        "hidden_invocation_lifecycle_ref": None,
        "candidate_measurement_ref": None,
        "instance_spec_version": None,
        "cost_usd": 0.0,
        "budget_usd": assigned_task_budget,
        "planning_envelope": planning_envelope,
        "breach_artifacts_purged": [],
        "mutation_journal_settlement": None,
        "authoring_status": "pending",
        "candidate_capture_status": CandidateCaptureStatus.FAILED.value,
        "candidate": None,
        "pristine_replay": None,
        "render_replay": None,
        "verifier_status": DeepSWEVerifierStatus.NOT_RUN.value,
        "verifier_patch_preload": None,
        "verifier_patch": None,
        "failure_phase": None,
        "failure_kind": None,
        "architect_detail_status": None,
        "architect_decision": None,
        "architect_terminal_class": None,
        "architect_failure_phase": None,
        "architect_failure_kind": None,
        "architect_tiers_executed": None,
        "dev_verify_preflight": None,
        "zero_tier_settlement_proven": False,
        "secondary_failures": [],
        "cost_incomplete": False,
        "cleanup_status": "pending",
        "cleanup_errors": [],
        "storage_limit_bytes": inst.storage_mb * 1024 * 1024,
        "storage_peak_growth_bytes": 0,
        "wall_seconds": 0.0,
        "image_digest": inst.docker_image,
        "base_commit": None,
        "max_patch_bytes": args.max_patch_bytes,
        "tests_snapshot": None,
        "tests_source_identity": None,
        "test_inventory": None,
    }

    started = time.monotonic()
    single_call_mode = _execution_mode(args) == SINGLE_CALL_MODE
    if single_call_mode:
        summary["execution_mode"] = SINGLE_CALL_MODE
    kept_suite_mode = _execution_mode(args) == KEPT_SUITE_MODE
    if kept_suite_mode:
        summary.update({
            "execution_mode": KEPT_SUITE_MODE,
            "kept_suite_end": None,
            "kept_suite_verdict": None,
            "kept_suite_calls_new": 0,
            "kept_suite_retry_operation_id": None,
            "kept_suite_seed_render_container_id": None,
            "kept_suite_play_container_id": None,
        })
    kept_record: _kept_suite.KeptRecord | None = None
    kept_play_root: Path | None = None
    kept_play_log_dir: Path | None = None
    kept_play_run_log: Path | None = None
    if getattr(args, "diagnostic_cost_policy", None) is not None:
        summary.update({
            "diagnostic_cost_policy": args.diagnostic_cost_policy,
            "diagnostic_only": True,
            "rankable": False,
            "promotable": False,
        })
    authoring_id: str | None = None
    baseline_id: str | None = None
    render_id: str | None = None
    verifier_id: str | None = None
    active_container_id: str | None = None
    storage_quota: DirectoryGrowthQuota | None = None
    candidate: DeepSWECandidate | None = None
    pristine_replay: PristineReplayReport | None = None
    verifier_patch: VerifierPatchReport | None = None
    tests_identity: DeepSWETestsTreeIdentity | None = None
    try:
        if kept_suite_mode:
            # The kept record is judged before any container starts.
            try:
                kept_record = _kept_suite.load_kept_record(
                    args.kept_suite_retry,
                    inst.task_id,
                    max_patch_bytes=args.max_patch_bytes,
                )
                _kept_suite.check_record_before_containers(
                    kept_record,
                    budget_usd=summary["budget_usd"],
                    max_turns=args.max_turns,
                    read_call_limit=SINGLE_CALL_READ_CALL_LIMIT,
                    development_budget_digest=(
                        _single_call_development_budget_policy(
                            args.budget_usd_per_instance,
                        ).digest
                    ),
                )
            except _kept_suite.KeptRecordError as exc:
                _record_kept_record_failure(summary, exc)
                return summary
            summary["kept_suite_read_limit_write_turn_differs"] = (
                kept_record.single_call_policy.get("read_limit_write_turn")
                != dict(SINGLE_CALL_READ_LIMIT_WRITE_TURN)
            )
        validate_competition_admission(args.planner_count, assigned_task_budget)
        immutable_image = pull_image(inst.docker_image)
        inst = dataclasses.replace(inst, docker_image=immutable_image)
        summary["image_digest"] = immutable_image
        if kept_record is not None:
            try:
                _kept_suite.check_record_observed(
                    kept_record, field="image_digest", observed=immutable_image,
                )
            except _kept_suite.KeptRecordError as exc:
                _record_kept_record_failure(summary, exc)
                return summary
        tests_identity = fingerprint_task_tests_tree(args.dataset, inst.task_id)
        summary["tests_source_identity"] = tests_identity.to_payload()
        if kept_record is not None:
            try:
                _kept_suite.check_record_observed(
                    kept_record,
                    field="tests_source",
                    observed=tests_identity.to_payload(),
                )
            except _kept_suite.KeptRecordError as exc:
                _record_kept_record_failure(summary, exc)
                return summary
        # Fail fast, before any container or provider spend, on a whitelist
        # the grade could never be bound to. The live tree is not authority:
        # the inventory that binds the reward is read from the private
        # snapshot immediately before the hidden verifier.
        load_task_test_inventory(args.dataset, inst.task_id)

        # Workspaces are deliberately outside the directory bind-mounted at
        # /logs. Otherwise the model can reach sibling baseline/pristine
        # checkouts (including writable .git metadata) through /logs and
        # bypass the authoring container's /app/.git protection.
        # The workspace MUST be populated from the image's baked
        # /app before the bind-mount masks it — without this, the
        # implementer (and the verifier's
        # ``git reset --soft $PIER_MODEL_BASE_COMMIT``) start
        # against an empty directory and reward=0 uniformly.
        host_workspace = workspace_root / "candidate"
        host_workspace.mkdir(parents=True, exist_ok=True)
        container_scope = str(Path(args.spec).resolve())
        docker_settlement = DockerSettlementRegistrationClient.from_environment(
            required=False,
        )

        def _settlement_labels(*, phase: str) -> dict[str, str]:
            labels = managed_container_labels(
                scope=container_scope,
                task_id=inst.task_id,
                phase=phase,
            )
            if docker_settlement is None:
                return labels
            return docker_settlement.labels_for(labels)

        register_container: Callable[[str], None] | None = None
        if docker_settlement is not None:

            def _register_settlement_container(reference: str) -> None:
                docker_settlement.register_container(reference)

            register_container = _register_settlement_container
        # The dataset pins a few tasks by an abbreviated base commit. The
        # first population resolves the pin, once, to the full object id of
        # the image checkout. From here the two roles stay apart:
        # ``inst.base_commit_hash`` remains the dataset pin and the task
        # identity of checkpoints and Measurements, while ``base_commit`` /
        # ``checkout_inst`` carry the full id to every comparison with Git.
        base_commit = populate_workspace_from_image(
            inst.docker_image,
            host_workspace,
            base_commit=inst.base_commit_hash,
            labels=_settlement_labels(phase="workspace-population"),
            register_container=register_container,
        )
        if not is_full_commit_id(base_commit):
            raise InstanceContainerSetupError(
                "deepswe: workspace population did not resolve a full base "
                f"commit id for task {inst.task_id!r}"
            )
        checkout_inst = dataclasses.replace(inst, base_commit_hash=base_commit)
        summary["base_commit"] = base_commit
        if kept_record is not None:
            try:
                _kept_suite.check_record_observed(
                    kept_record, field="base_commit", observed=base_commit,
                )
            except _kept_suite.KeptRecordError as exc:
                _record_kept_record_failure(summary, exc)
                return summary
        # Per-task Corpus + starter Spec persistence. Existing lineage is
        # retained for audit, while ``restart`` below guarantees its landed
        # slices are replayed into this run's fresh workspace. The Spec's
        # project context carries the full id that Tier compares with HEAD.
        instance_corpus = Corpus(instance_spec_dir)
        had_lineage = _prepare_task_corpus(
            instance_corpus,
            synthesize_starter_spec(
                checkout_inst,
                task_budget_usd=summary["budget_usd"],
            ),
            task_id=inst.task_id,
        )
        baseline_workspace = workspace_root / "baseline"
        baseline_workspace.mkdir(parents=True, exist_ok=True)
        populate_workspace_from_image(
            inst.docker_image,
            baseline_workspace,
            base_commit=base_commit,
            labels=_settlement_labels(phase="baseline-workspace-population"),
            register_container=register_container,
        )
        verifier_workspace = workspace_root / "verifier"
        verifier_workspace.mkdir(parents=True, exist_ok=True)
        populate_workspace_from_image(
            inst.docker_image,
            verifier_workspace,
            base_commit=base_commit,
            labels=_settlement_labels(phase="verifier-workspace-population"),
            register_container=register_container,
        )
        grading_workspace = workspace_root / "grading"
        grading_workspace.mkdir(parents=True, exist_ok=True)
        populate_workspace_from_image(
            inst.docker_image,
            grading_workspace,
            base_commit=base_commit,
            labels=_settlement_labels(phase="grading-workspace-population"),
            register_container=register_container,
        )
        if kept_suite_mode:
            # The play checkout lies outside every mount of the authoring and
            # baseline containers and every folder of graded or hidden
            # material. It is populated before the storage quota is entered,
            # so its size is part of the quota's baseline.
            play_root, play_log_dir, play_run_log = _kept_suite_play_paths(
                workspace_root=workspace_root,
                task_log_root=task_log_root,
                task_run_dir=task_run_dir,
            )
            protected_paths = (
                host_workspace,
                host_workspace / ".git",
                _rust_build_output_directory(host_workspace),
                authoring_log_dir,
                baseline_workspace,
                _rust_build_output_directory(baseline_workspace),
                baseline_log_dir,
                verifier_workspace,
                grading_workspace,
                instance_log_dir,
                private_root,
                instance_spec_dir,
            )
            if not _kept_suite.play_paths_outside_mounts(
                (
                    play_root,
                    play_log_dir,
                    play_run_log,
                    _rust_build_output_directory(play_root),
                ),
                protected_paths,
            ):
                summary.update({
                    "rc": 2,
                    "authoring_status": "failed",
                    "status": "setup_failed",
                    "failure_phase": _KEPT_SUITE_FAILURE_PHASE,
                    "failure_kind": "suite_play_misplaced",
                    "kept_suite_end": "suite_play_misplaced",
                    "error": (
                        "the suite play checkout would overlap a mounted or "
                        "graded folder; no play was started"
                    ),
                })
                return summary
            # Bound only once the placement is proven: the cleanup removes
            # this folder and never a folder the check refused.
            kept_play_root = play_root
            kept_play_log_dir = play_log_dir
            kept_play_run_log = play_run_log
            kept_play_root.mkdir(parents=True, exist_ok=True)
            kept_play_log_dir.mkdir(parents=True, exist_ok=True)
            populate_workspace_from_image(
                inst.docker_image,
                kept_play_root,
                base_commit=base_commit,
                labels=_settlement_labels(phase="kept-suite-play-population"),
                register_container=register_container,
            )
        summary["checkpoint_fingerprint"] = _deepswe_checkpoint_fingerprint(
            inst,
            args=args,
            child_budget_usd=summary["budget_usd"],
            tests_identity=tests_identity,
            # A kept-suite row binds the bytes it loaded, not a second read.
            kept_record_digests=(
                None
                if kept_record is None
                else {
                    "record_sha256": f"sha256:{kept_record.record_sha256}",
                    "patch_sha256": f"sha256:{kept_record.candidate_sha256}",
                }
            ),
        )

        def _kill_active_container() -> None:
            for container_id in {
                candidate_id
                for candidate_id in (
                    active_container_id,
                    baseline_id,
                    render_id,
                    summary.get("kept_suite_seed_render_container_id"),
                    summary.get("kept_suite_play_container_id"),
                )
                if candidate_id is not None
            }:
                subprocess.run(
                    ["docker", "kill", container_id],
                    cwd=str(host_workspace),
                    capture_output=True,
                    text=True,
                    check=False,
                )

        # ``storage_mb`` is a growth allowance over the image-populated
        # workspace baseline. Monitor every writable bind mount across the
        # complete authoring + verifier lifetime; Docker writable-layer
        # storage flags do not cover those mounts.
        entering_quota = DirectoryGrowthQuota(
            (
                workspace_root,
                task_log_root,
                private_root,
            ),
            limit_bytes=inst.storage_mb * 1024 * 1024,
            on_exceeded=_kill_active_container,
            require_kernel=True,
        )
        try:
            entering_quota.__enter__()
        except BaseException:
            # Bind for cleanup only what entry left to settle: an issued
            # kernel lease. Without one there is nothing to release, and
            # exiting an un-entered quota would replace the entry's own
            # error with a cleanup error.
            if entering_quota.kernel_lease is not None:
                storage_quota = entering_quota
            raise
        storage_quota = entering_quota

        # Phase A — AUTHORING container. No /tests, no /solution:
        # the cascade's dev_verify gate runs the Defender's
        # adversarial tests (discovered from the /app worktree),
        # never the hidden dataset suite.
        baseline_id = start_authoring_container(
            inst,
            host_logs_dir=baseline_log_dir,
            host_workspace=baseline_workspace,
            container_name=managed_container_name(
                prefix="deepswe",
                scope=container_scope,
                task_id=inst.task_id,
                phase="baseline",
            ),
            labels=_settlement_labels(phase="baseline"),
            register_container=register_container,
        )
        summary["baseline_container_id"] = baseline_id
        authoring_id = start_authoring_container(
            inst,
            host_logs_dir=authoring_log_dir,
            host_workspace=host_workspace,
            container_name=managed_container_name(
                prefix="deepswe",
                scope=container_scope,
                task_id=inst.task_id,
                phase="author",
            ),
            labels=_settlement_labels(phase="authoring"),
            register_container=register_container,
        )
        summary["container_id"] = authoring_id
        active_container_id = authoring_id
        if storage_quota.exceeded:
            exceeded_quota = storage_quota
            storage_quota = None
            _finish_storage_quota(
                exceeded_quota,
                summary,
                kill_if_already_exceeded=_kill_active_container,
            )

        kwargs = _build_run_architect_kwargs(
            args=args, inst=checkout_inst,
            instance_spec_dir=instance_spec_dir,
            container_id=authoring_id,
            baseline_container_id=baseline_id,
            instance_log_dir=authoring_log_dir,
            host_workspace=host_workspace,
            restart=had_lineage,
            budget_usd=child_budget_usd,
            execution_fingerprint=summary["checkpoint_fingerprint"],
        )
        # The gate settings fixed before any model call may name only paths
        # the unchanged checkout holds.  Only counts are recorded, and only
        # when a path is absent or the guard could not decide; a path judged
        # absent stops the task before the first check's first play.
        gate_paths = judge_gate_setting_paths(
            kwargs["extra_parameters"],
            task_id=checkout_inst.task_id,
            repo=checkout_inst.repo,
            language=checkout_inst.language,
            workspace=host_workspace,
        )
        if gate_paths is not None:
            summary[GATE_SETTING_PATHS_SUMMARY_KEY] = gate_paths
            if gate_paths["state"] == "refused":
                summary.update({
                    "rc": 2,
                    "cascade_status": "failed",
                    "authoring_status": "failed",
                    "status": "setup_failed",
                    "failure_phase": "dev_verify_preflight",
                    "failure_kind": GATE_NAMES_ABSENT_PATH,
                    "error": (
                        "the task's gate settings name "
                        f"{gate_paths['paths_absent']} path(s) absent from "
                        "the unchanged checkout "
                        f"({gate_paths['paths_read']} read); refused before "
                        "provider invocation"
                    ),
                })
                logger.warning(
                    "deepswe: task %s gate settings name %d path(s) absent "
                    "from the unchanged checkout (%d read); skipping Architect",
                    inst.task_id,
                    gate_paths["paths_absent"],
                    gate_paths["paths_read"],
                )
                return summary
            logger.warning(
                "deepswe: task %s gate settings undecided (reason=%s, %d read, "
                "%d unjudged); the first check runs",
                inst.task_id,
                gate_paths["reason"],
                gate_paths["paths_read"],
                gate_paths["paths_unjudged"],
            )
        preflight_log_dir = task_run_dir / "dev-verify-preflight"
        preflight_restorations: list[DevelopmentPreflightRestorationReceipt] = []
        # The entry check's re-play record: summary only, never a parameter.
        entry_replays: list[dict[str, Any]] = []
        # The clean check's listing of collected test files: only where an
        # attack file can be placed (the adversarial phase on, not one call).
        clean_listings: list[dict[str, Any]] = []
        preflight = _run_dev_verify_preflight(
            spec=instance_corpus.latest_spec(),
            cwd=host_workspace,
            baseline_cwd=baseline_workspace,
            log_dir=preflight_log_dir,
            journal_root=(
                instance_spec_dir
                / "runs"
                / f"{run_dir.name}-dev-verify-preflight"
                / "final_gate_mutations"
            ),
            extra_parameters=kwargs["extra_parameters"],
            restoration_callback=preflight_restorations.append,
            entry_replay_callback=entry_replays.append,
            clean_listing_callback=(
                clean_listings.append
                if kwargs["breach_policy"].enabled and not single_call_mode
                else None
            ),
        )
        preflight_runner = preflight.dev_verify
        clean_infrastructure_provenance = (
            _clean_infrastructure_provenance_from_runner(preflight_runner)
            if preflight_runner is not None
            else None
        )
        gate_created_paths, gate_created_summary = _gate_created_paths_summary(
            preflight_restorations
        )
        (
            gate_rewritten_paths,
            gate_rewritten_file_bytes,
            gate_rewritten_summary,
        ) = _gate_rewritten_paths_summary(preflight_restorations)
        summary["dev_verify_preflight"] = {
            "classification": preflight.classification,
            "returncode": (
                preflight_runner.returncode
                if preflight_runner is not None else None
            ),
            "values": (
                dict(preflight_runner.values)
                if preflight_runner is not None else {}
            ),
            "log_dir": str(preflight_log_dir),
            "workspace_restored": True,
            "clean_infrastructure_provenance_bound": (
                clean_infrastructure_provenance is not None
            ),
            **gate_created_summary,
            # Without a record the summary keeps its earlier fields exactly.
            **(gate_rewritten_summary if gate_rewritten_paths else {}),
            **(
                {ENTRY_REPLAY_SUMMARY_KEY: entry_replays[-1]}
                if entry_replays
                else {}
            ),
        }
        if clean_listings:
            summary["dev_verify_preflight"][CLEAN_LISTING_SUMMARY_KEY] = (
                clean_listings[-1]
            )
        if (
            not preflight.classification.startswith("success")
            or preflight_runner is None
        ):
            returncode = (
                preflight_runner.returncode
                if preflight_runner is not None
                and preflight_runner.returncode != 0
                else 2
            )
            summary.update({
                "rc": int(returncode),
                "cascade_status": "failed",
                "authoring_status": "failed",
                "status": "setup_failed",
                "failure_phase": "dev_verify_preflight",
                "failure_kind": preflight.classification,
                "error": (
                    "clean development-verifier preflight failed before "
                    "provider invocation: "
                    f"classification={preflight.classification}, "
                    f"returncode={returncode}"
                ),
            })
            logger.warning(
                "deepswe: task %s development-verifier preflight failed "
                "(classification=%s, returncode=%s); skipping Architect",
                inst.task_id,
                preflight.classification,
                returncode,
            )
            return summary
        if clean_infrastructure_provenance is not None:
            from crucible.products.deepswe.runners import (  # noqa: PLC0415
                deepswe_dev_verify,
            )

            architect_parameters = dict(kwargs["extra_parameters"])
            architect_metadata = dict(
                architect_parameters["deepswe_metadata"]
            )
            architect_metadata[
                deepswe_dev_verify.CLEAN_INFRASTRUCTURE_PROVENANCE_KEY
            ] = clean_infrastructure_provenance
            architect_parameters["deepswe_metadata"] = architect_metadata
            kwargs["extra_parameters"] = architect_parameters
        if gate_created_paths:
            from crucible.products.deepswe.runners import (  # noqa: PLC0415
                deepswe_dev_verify,
            )

            # Bound, every later gate run removes these paths again when its
            # own commands created them.  A record that cannot be bound
            # exactly stays listed in the summary, unbound, and stops the
            # task here as a preflight failure: before the Architect
            # operation id is recorded and before any provider invocation.
            gate_created_evidence = (
                deepswe_dev_verify.gate_created_paths_evidence(
                    gate_created_paths
                )
            )
            if gate_created_evidence is None:
                summary.update({
                    "rc": 2,
                    "cascade_status": "failed",
                    "authoring_status": "failed",
                    "status": "setup_failed",
                    "failure_phase": "dev_verify_preflight",
                    "failure_kind": "gate_created_paths_unbindable",
                    "error": (
                        "clean development-verifier preflight recorded "
                        f"{len(gate_created_paths)} gate-created path(s) "
                        "that cannot be bound exactly before provider "
                        "invocation; a bound record holds at most "
                        f"{deepswe_dev_verify.MAX_GATE_CREATED_PATHS} paths "
                        "and "
                        f"{deepswe_dev_verify.MAX_GATE_CREATED_PATH_BYTES} "
                        "bytes of canonical UTF-8 names"
                    ),
                })
                logger.warning(
                    "deepswe: task %s development-verifier preflight "
                    "recorded %d gate-created path(s) that cannot be bound "
                    "exactly; skipping Architect",
                    inst.task_id,
                    len(gate_created_paths),
                )
                return summary
            architect_parameters = dict(kwargs["extra_parameters"])
            architect_metadata = dict(
                architect_parameters["deepswe_metadata"]
            )
            architect_metadata[
                deepswe_dev_verify.GATE_CREATED_PATHS_KEY
            ] = gate_created_evidence
            architect_parameters["deepswe_metadata"] = architect_metadata
            kwargs["extra_parameters"] = architect_parameters
            summary["dev_verify_preflight"]["gate_created_paths_bound"] = True
        if gate_rewritten_paths:
            from crucible.workflows import _mutation_journal  # noqa: PLC0415

            # Bound, every journal a later tier begins on this checkout for
            # its slices, gates, retries and Breach accepts a rewrite of
            # exactly these tracked paths whose kind, link count, mode, xattrs
            # and content still equal its own baseline; guards on other
            # checkouts and the writer-frontier landing journals hold no
            # record.  A record that
            # cannot be bound exactly stops the task here, like the
            # created-path record: before the Architect operation id is
            # recorded and before any provider invocation.
            gate_rewritten_evidence = (
                _mutation_journal.gate_rewritten_paths_evidence(
                    gate_rewritten_paths,
                    file_bytes=gate_rewritten_file_bytes,
                )
            )
            if gate_rewritten_evidence is None:
                summary.update({
                    "rc": 2,
                    "cascade_status": "failed",
                    "authoring_status": "failed",
                    "status": "setup_failed",
                    "failure_phase": "dev_verify_preflight",
                    "failure_kind": "gate_rewritten_paths_unbindable",
                    "error": (
                        "clean development-verifier preflight recorded "
                        f"{len(gate_rewritten_paths)} tracked path(s) its gate "
                        "run rewrote with unchanged metadata (and, within the "
                        "limits, identical content) that cannot be "
                        "bound exactly before provider invocation; a bound "
                        "record holds at most "
                        f"{_mutation_journal.MAX_RECORDED_TRACKED_REWRITES} "
                        "paths, "
                        f"{_mutation_journal.MAX_RECORDED_TRACKED_REWRITE_NAME_BYTES} "
                        "bytes of canonical UTF-8 names and "
                        f"{_mutation_journal.MAX_RECORDED_TRACKED_REWRITE_BYTES} "
                        "bytes of file content"
                    ),
                })
                logger.warning(
                    "deepswe: task %s development-verifier preflight "
                    "listed %d rewritten tracked path(s) that cannot "
                    "be bound exactly; skipping Architect",
                    inst.task_id,
                    len(gate_rewritten_paths),
                )
                return summary
            architect_parameters = dict(kwargs["extra_parameters"])
            architect_metadata = dict(
                architect_parameters["deepswe_metadata"]
            )
            architect_metadata[
                _mutation_journal.GATE_REWRITTEN_PATHS_KEY
            ] = gate_rewritten_evidence
            architect_parameters["deepswe_metadata"] = architect_metadata
            kwargs["extra_parameters"] = architect_parameters
            summary["dev_verify_preflight"]["gate_rewritten_paths_bound"] = True
        from crucible.workflows import breach as breach_workflow  # noqa: PLC0415

        clean_parser_kind = _clean_parser_kind_from_runner(preflight_runner)
        if clean_parser_kind is not None:
            # Bound like the evidence above: only what the runner recorded.
            architect_parameters = dict(kwargs["extra_parameters"])
            architect_metadata = dict(architect_parameters["deepswe_metadata"])
            architect_metadata[breach_workflow.DEEPSWE_CLEAN_PARSER_KIND_KEY] = (
                clean_parser_kind
            )
            architect_parameters["deepswe_metadata"] = architect_metadata
            kwargs["extra_parameters"] = architect_parameters
        if clean_listings:
            listed = clean_listings[-1]
            if (
                listed["state"] == "absent"
                and listed["absent_reason"] in CLEAN_LISTING_STOP_REASONS
            ):
                # The listing ran in the authoring container: one that could
                # not leave the container and checkout proven usable stops the
                # task here, before any provider invocation.
                summary.update({
                    "rc": 2,
                    "cascade_status": "failed",
                    "authoring_status": "failed",
                    "status": "setup_failed",
                    "failure_phase": "dev_verify_preflight",
                    "failure_kind": "dev_verify_unavailable",
                    "error": (
                        "the clean check's listing of collected test files "
                        "could not leave the authoring container and checkout "
                        "proven usable before provider invocation: "
                        f"{listed['absent_reason']}, "
                        f"returncode={listed['returncode']}"
                    )[:2000],
                })
                logger.warning(
                    "deepswe: task %s clean listing of test files unavailable "
                    "(%s); skipping Architect",
                    inst.task_id,
                    listed["absent_reason"],
                )
                return summary
            if listed["state"] == "listed":
                from crucible.workflows import _build_verify  # noqa: PLC0415

                projection = {
                    field: listed[field] for field in CLEAN_LISTING_PLACEMENT_FIELDS
                }
                listing_key = _build_verify.CLEAN_LISTED_TEST_FILES_KEY
                if breach_workflow.clean_listed_test_paths(
                    {listing_key: projection}
                )[1] == "recorded":
                    architect_parameters = dict(kwargs["extra_parameters"])
                    architect_metadata = dict(
                        architect_parameters["deepswe_metadata"]
                    )
                    architect_metadata[listing_key] = projection
                    architect_parameters["deepswe_metadata"] = architect_metadata
                    kwargs["extra_parameters"] = architect_parameters
        if getattr(args, "go_test_file_deps", "on") == "off":
            # Only the product setting writes the key; with the default the
            # metadata, and every gate's payload, stay as they were.
            from crucible.products.deepswe.runners import (  # noqa: PLC0415
                deepswe_dev_verify,
            )

            architect_parameters = dict(kwargs["extra_parameters"])
            architect_metadata = dict(architect_parameters["deepswe_metadata"])
            architect_metadata[
                deepswe_dev_verify.GO_TEST_FILE_DEPS_SETTING_KEY
            ] = "off"
            architect_parameters["deepswe_metadata"] = architect_metadata
            kwargs["extra_parameters"] = architect_parameters
        if kwargs["breach_policy"].enabled:
            # The tier's admission, asked with the inputs Architect will pass
            # to it: a task the adversarial phase would refuse at tier entry
            # stops here, before any provider invocation.
            from crucible.workflows import tier as tier_workflow  # noqa: PLC0415

            try:
                tier_workflow.validate_breach_admission_for_parameters(
                    instance_corpus.latest_spec(),
                    kwargs["extra_parameters"],
                    cwd=kwargs["cwd"],
                )
                # Placement of a lib0 attack file runs here only (not at
                # the tier's admission sites): a clean base with no single
                # place is refused before any provider call.
                try:
                    breach_workflow.validate_lib0_breach_placement(
                        tier_workflow._tier_breach_language(
                            instance_corpus.latest_spec(), None,
                            kwargs["extra_parameters"],
                        ),
                        kwargs["extra_parameters"]["deepswe_metadata"],
                    )
                except (OSError, RuntimeError) as exc:
                    # A placement exec could not run (not started, no Docker
                    # client, or one of the exec supervisor's own verdicts):
                    # nothing about the task was judged.
                    summary.update({
                        "rc": 2,
                        "cascade_status": "failed",
                        "authoring_status": "failed",
                        "status": "setup_failed",
                        "failure_phase": "breach_admission",
                        "failure_kind": "dev_verify_unavailable",
                        "error": (
                            "lib0 attack file cannot be placed from the clean "
                            "base before provider invocation: "
                            f"{type(exc).__name__}: {exc}"
                        )[:2000],
                    })
                    logger.warning(
                        "deepswe: task %s lib0 placement unavailable (%s); "
                        "skipping Architect",
                        inst.task_id,
                        exc,
                    )
                    return summary
            except ValueError as exc:
                summary.update({
                    "rc": 2,
                    "cascade_status": "failed",
                    "authoring_status": "failed",
                    "status": "setup_failed",
                    "failure_phase": "breach_admission",
                    "failure_kind": "unsafe_breach_runner_parameters",
                    "error": (
                        "breach admission refused the task before provider "
                        f"invocation: {exc}"
                    )[:2000],
                })
                logger.warning(
                    "deepswe: task %s refused by breach admission (%s); "
                    "skipping Architect",
                    inst.task_id,
                    exc,
                )
                return summary
        single_call_settlement: dict[str, Any] | None = None
        child_run_dir: Path | None = None
        architect_error: Exception | None = None
        if single_call_mode:
            single_call = _run_single_call_authoring(
                inst=checkout_inst,
                args=args,
                run_dir=run_dir,
                cost=cost,
                summary=summary,
                instance_corpus=instance_corpus,
                instance_spec_dir=instance_spec_dir,
                host_workspace=host_workspace,
                authoring_id=authoring_id,
                task_budget_usd=summary["budget_usd"],
            )
            if single_call is None:
                return summary
            rc, architect_error, single_call_settlement = single_call
        elif kept_suite_mode:
            if (
                kept_record is None
                or kept_play_root is None
                or kept_play_log_dir is None
                or kept_play_run_log is None
            ):
                raise RuntimeError("kept-suite row reached its steps unprepared")
            kept = _run_kept_suite_row(
                inst=checkout_inst,
                args=args,
                run_dir=run_dir,
                cost=cost,
                summary=summary,
                record=kept_record,
                instance_corpus=instance_corpus,
                instance_spec_dir=instance_spec_dir,
                host_workspace=host_workspace,
                play_root=kept_play_root,
                play_log_dir=kept_play_log_dir,
                play_run_log=kept_play_run_log,
                authoring_id=authoring_id,
                base_commit=base_commit,
                container_scope=container_scope,
                settlement_labels=_settlement_labels,
                register_container=register_container,
                gate_parameters=kwargs["extra_parameters"],
                guard_undecided=GATE_SETTING_PATHS_SUMMARY_KEY in summary,
                quota_exceeded=lambda: (
                    storage_quota is not None and storage_quota.exceeded
                ),
            )
            if kept is None:
                return summary
            rc, architect_error, single_call_settlement = kept
        else:
            operation_id = _architect_operation_id(inst.task_id)
            summary["architect_operation_id"] = operation_id
            architect_error = None
            try:
                with _outcome.child_operation(
                    run_dir,
                    operation_id=operation_id,
                    workflow="architect",
                ):
                    rc = run_architect(**kwargs)
            except Exception as exc:  # noqa: BLE001 — account before returning
                architect_error = exc
                rc = 3
                logger.warning(
                    "deepswe: task %s architect raised %s: %s; "
                    "recovering its run cost before halting",
                    inst.task_id, type(exc).__name__, exc,
                )
            summary["rc"] = int(rc)
            summary["cascade_status"] = (
                "error" if architect_error is not None
                else "passed" if rc == 0 else "failed"
            )
            summary["authoring_status"] = summary["cascade_status"]
            summary["status"] = (
                "cascade_error"
                if architect_error is not None else "verification_pending"
            )
            if architect_error is not None:
                summary["error"] = (
                    f"{type(architect_error).__name__}: {architect_error}"
                )[:500]

            # run_architect returns only an rc and keeps its cost rollup in its own
            # run summary; read it back so this task's summary AND the sweep-level
            # accumulator (which drives the --budget-usd halt + cost_total_usd)
            # reflect real spend instead of $0. The hidden verifier may still
            # finish the current task, but an incomplete rollup halts the outer
            # sweep before another paid task starts.
            try:
                arch_costs, typed_child, child_run_dir = _architect_run_cost(
                    run_dir,
                    operation_id,
                )
                if typed_child is not None:
                    summary["architect_run_id"] = typed_child.run_id
                    summary["architect_detail_status"] = typed_child.detail_status
                    summary["architect_terminal_class"] = (
                        typed_child.terminal_class.value
                    )
                if child_run_dir is not None:
                    summary["architect_run_dir"] = str(child_run_dir)
                if arch_costs is not None:
                    summary["cost_usd"] = _rollup_architect_cost(
                        cost, arch_costs, task_id=inst.task_id
                    )
                    server_error_fields = _server_error_row_fields(
                        arch_costs, summary["cost_usd"],
                    )
                    summary["cost_incomplete"] = bool(
                        arch_costs.get("rollup_incomplete", False)
                    ) and server_error_fields is None
                    if server_error_fields is not None:
                        summary.update(server_error_fields)
                    if _cost_summary_has_pricing_extension(arch_costs):
                        # Retain validated physical calls so checkpoint resume
                        # does not collapse them back to dollars alone.
                        summary["architect_costs"] = arch_costs
                else:
                    logger.warning(
                        "deepswe: task %s — no architect cost summary found; "
                        "aggregate budget is no longer trustworthy", inst.task_id,
                    )
                    summary["cost_incomplete"] = True
            except Exception as e:  # noqa: BLE001 — cost reporting must not fail the task
                logger.warning(
                    "deepswe: task %s cost rollup failed (%s); aggregate budget "
                    "is no longer trustworthy",
                    inst.task_id, e,
                )
                summary["cost_incomplete"] = True

            architect_summary = _architect_run_summary(child_run_dir)
            if architect_summary is not None:
                summary.update(_architect_outcome_fields(architect_summary))
                # A run with an unattacked tier is never reported passed.
                if architect_error is None and (
                    "attack_phase_coverage" in summary
                    or summary.get("unattacked_tiers_malformed") is True
                ):
                    summary["cascade_status"] = (
                        "failed"
                        if summary.get("unattacked_tiers_malformed") is True
                        else "not_attacked"
                        if summary.get("attack_phase_coverage") == "none"
                        else "partly_attacked"
                    )
                    summary["authoring_status"] = summary["cascade_status"]
                development_budget = architect_summary.get(
                    "development_budget"
                )
                if isinstance(development_budget, dict):
                    summary["development_budget"] = development_budget
                    metrics = development_budget.get(
                        "autonomous_development_metrics"
                    )
                    if isinstance(metrics, dict):
                        summary["autonomous_development_metrics"] = metrics
                decision = architect_summary.get("decision")
                if isinstance(decision, str) and decision:
                    summary["architect_decision"] = decision
                reason = architect_summary.get("reason")
                if isinstance(reason, str) and reason:
                    summary["architect_reason"] = reason[:2000]
                tiers_executed = architect_summary.get("tiers_executed")
                if (
                    not isinstance(tiers_executed, bool)
                    and isinstance(tiers_executed, int)
                    and tiers_executed >= 0
                ):
                    summary["architect_tiers_executed"] = tiers_executed
                phase = architect_summary.get("failure_phase")
                kind = architect_summary.get("failure_kind")
                if isinstance(phase, str) and phase:
                    summary["architect_failure_phase"] = phase
                if isinstance(kind, str) and kind:
                    summary["architect_failure_kind"] = kind

            if rc != 0 or architect_error is not None:
                primary_phase = summary.get("architect_failure_phase") or "architect"
                primary_kind = (
                    summary.get("architect_failure_kind")
                    or summary.get("architect_detail_status")
                    or (
                        type(architect_error).__name__
                        if architect_error is not None else "architect_failed"
                    )
                )
                summary["failure_phase"] = primary_phase
                summary["failure_kind"] = primary_kind
                if summary.get("architect_reason"):
                    summary["error"] = summary["architect_reason"]

        # Candidate capture is a security transition, not final cleanup.
        # Both model-accessible containers must be proven stopped first; ids
        # are cleared only after Docker confirms each container is quiescent.
        stop_instance_container_strict(authoring_id)
        authoring_id = None
        active_container_id = baseline_id
        stop_instance_container_strict(baseline_id)
        baseline_id = None
        active_container_id = None
        # Nothing uses a Rust task's build directories after these stops;
        # they leave the storage quota before rendering and verification.
        # A failure here is retried and recorded by the final cleanup.
        for checkout in ("baseline", "candidate"):
            try:
                remove_rust_build_output_directory(workspace_root / checkout)
            except OSError as exc:
                logger.warning(
                    "deepswe: task %s %s build output not removed yet (%s)",
                    inst.task_id, checkout, exc,
                )

        try:
            summary["mutation_journal_settlement"] = (
                _establish_capture_mutation_settlement(
                    instance_corpus,
                    child_run_dir,
                    inst=checkout_inst,
                    host_workspace=host_workspace,
                    max_patch_bytes=args.max_patch_bytes,
                    authoring_settlement=single_call_settlement,
                )
            )
        except Exception as exc:  # noqa: BLE001 — fail closed before capture
            settlement_error = (
                "mutation journal settlement is unproven: "
                f"{type(exc).__name__}: {exc}"
            )
            summary["status"] = "candidate_failed"
            if summary.get("failure_phase") is not None:
                _append_secondary_failure(
                    summary,
                    phase="mutation_journal_settlement",
                    kind="mutation_journal_unsettled",
                    error=settlement_error,
                )
            else:
                summary["failure_phase"] = "mutation_journal_settlement"
                summary["failure_kind"] = "mutation_journal_unsettled"
                summary["error"] = settlement_error[:2000]
            # A zero-tier Architect failure produced no implementation to
            # capture. Do not manufacture an empty failed candidate or expose
            # the hidden verifier merely because settlement itself also failed.
            if rc != 0 and summary.get("architect_tiers_executed") == 0:
                return summary
            candidate = DeepSWECandidate.failed(settlement_error)
            summary["candidate_capture_status"] = candidate.status.value
            summary["candidate"] = candidate.to_payload()
            try:
                summary.update(_persist_candidate_only_outcome(
                    instance_corpus,
                    inst,
                    candidate,
                    status="candidate_failed",
                    run_dir=run_dir,
                    checkpoint_record=_lifecycle_record(summary),
                ))
            except Exception as persist_exc:
                raise _HiddenOraclePersistenceError(
                    "unsettled Tier journal evidence could not be committed "
                    f"for {inst.task_id}"
                ) from persist_exc
            return summary

        capture_attestation = summary["mutation_journal_settlement"][
            "capture_attestation"
        ]
        if not (single_call_mode or kept_suite_mode):
            settled_tiers = summary["mutation_journal_settlement"]["tiers_executed"]
            summary["architect_tiers_executed"] = settled_tiers
            summary["zero_tier_settlement_proven"] = settled_tiers == 0
            if rc != 0 and settled_tiers == 0:
                # Planning/validation ended before implementation. The final and
                # capture attestations prove the workspace stayed unchanged, but
                # an empty patch is not a candidate and must never consume hidden
                # verifier authority.
                summary["status"] = "candidate_failed"
                return summary
        # Image Git, not host Git, defines the bytes the hidden verifier will
        # emit. Render directly from the now-quiescent author workspace in a
        # no-tests container, with a streaming hard cap before persistence.
        render_id = start_patch_render_container(
            inst,
            host_workspace=host_workspace,
            container_name=managed_container_name(
                prefix="deepswe",
                scope=container_scope,
                task_id=inst.task_id,
                phase="source-render",
            ),
            labels=_settlement_labels(phase="source-patch-render"),
            register_container=register_container,
        )
        summary["render_container_id"] = render_id
        summary["render_container_ids"].append(render_id)
        active_container_id = render_id
        try:
            rendered_patch = capture_model_patch_from_container(
                render_id,
                base_commit=base_commit,
                max_bytes=args.max_patch_bytes,
            )
        finally:
            stop_instance_container_strict(render_id)
            render_id = None
            active_container_id = None
        candidate = candidate_from_image_patch(
            rendered_patch,
            files_modified=tuple(
                capture_attestation["workspace_files_modified"]
            ),
            raw_diff_bytes=int(capture_attestation["workspace_patch_bytes"]),
            max_bytes=args.max_patch_bytes,
        )
        summary["candidate_capture_status"] = candidate.status.value
        summary["candidate"] = candidate.to_payload()
        summary["candidate_diff_bytes"] = candidate.diff_bytes
        summary["raw_workspace_diff_bytes"] = candidate.raw_diff_bytes

        if architect_error is not None:
            summary["failure_phase"] = "authoring"
            summary["failure_kind"] = type(architect_error).__name__
            # Authoring failure is diagnostic, not a submission veto. Preserve
            # and grade any nonempty exact candidate the workspace contains.

        if rc != 0 and candidate.status == CandidateCaptureStatus.EMPTY:
            # A failed authoring cascade produced no submission bytes. Retain
            # the exact empty capture as retryable diagnostic evidence, but do
            # not consume replay or one-shot hidden-verifier authority. A
            # deliberate empty candidate from a successful cascade remains a
            # valid benchmark submission.
            summary["status"] = "candidate_failed"
            try:
                summary.update(_persist_candidate_only_outcome(
                    instance_corpus,
                    inst,
                    candidate,
                    status="candidate_failed",
                    run_dir=run_dir,
                    checkpoint_record=_lifecycle_record(summary),
                ))
            except Exception as exc:
                raise _HiddenOraclePersistenceError(
                    "empty failed-authoring candidate evidence could not be "
                    f"committed for {inst.task_id}"
                ) from exc
            return summary

        # Host Git applies B but cannot prove B: equivalent worktrees can have
        # host/image serialization drift. A fresh image container must render
        # C from this exact checkout, and only C == B issues proof.
        apply_report = prepare_candidate_replay(
            verifier_workspace,
            candidate,
            expected_base_commit=base_commit,
            max_bytes=args.max_patch_bytes,
        )
        summary["candidate_apply"] = apply_report.to_payload()
        if apply_report.status != CandidateApplyStatus.APPLIED:
            pristine_replay = prove_image_replay(
                candidate,
                apply_report,
                b"",
                expected_base_commit=base_commit,
                max_bytes=args.max_patch_bytes,
            )
        else:
            render_id = start_patch_render_container(
                inst,
                host_workspace=verifier_workspace,
                container_name=managed_container_name(
                    prefix="deepswe",
                    scope=container_scope,
                    task_id=inst.task_id,
                    phase="proof-render",
                ),
                labels=_settlement_labels(phase="proof-patch-render"),
                register_container=register_container,
            )
            summary["render_container_id"] = render_id
            summary["render_container_ids"].append(render_id)
            active_container_id = render_id
            try:
                replayed_render = capture_model_patch_from_container(
                    render_id,
                    base_commit=base_commit,
                    max_bytes=args.max_patch_bytes,
                )
            finally:
                stop_instance_container_strict(render_id)
                render_id = None
                active_container_id = None
            pristine_replay = prove_image_replay(
                candidate,
                apply_report,
                replayed_render,
                expected_base_commit=base_commit,
                max_bytes=args.max_patch_bytes,
            )
        summary["pristine_replay"] = pristine_replay.to_payload()
        summary["render_replay"] = pristine_replay.to_payload()
        if pristine_replay.status != PristineReplayStatus.PASSED:
            summary["status"] = "pristine_replay_failed"
            summary["failure_phase"] = "image_replay_proof"
            summary["failure_kind"] = pristine_replay.status.value
            summary["error"] = pristine_replay.error
            try:
                summary.update(_persist_candidate_only_outcome(
                    instance_corpus,
                    inst,
                    candidate,
                    status="pristine_replay_failed",
                    run_dir=run_dir,
                    checkpoint_record=_lifecycle_record(summary),
                    pristine_replay=pristine_replay,
                ))
            except Exception as exc:
                raise _HiddenOraclePersistenceError(
                    "DeepSWE image replay failure evidence could not be "
                    f"committed for {inst.task_id}"
                ) from exc
            return summary

        if storage_quota.exceeded:
            exceeded_quota = storage_quota
            storage_quota = None
            _finish_storage_quota(exceeded_quota, summary)

        # Snapshot only after exact replay proof. The live dataset tree is
        # never mounted; the private copy is quota-covered and read-only.
        if tests_identity is None:
            raise RuntimeError("hidden tests identity was not established")
        tests_snapshot = snapshot_task_tests_tree(
            args.dataset,
            inst.task_id,
            (private_root / "tests-snapshots").resolve(),
            expected_identity=tests_identity,
        )
        if tests_snapshot.sha256 != tests_identity.sha256:
            raise RuntimeError("hidden tests snapshot identity mismatch")
        summary["tests_snapshot"] = tests_snapshot.to_payload()
        # The whitelist sizes come from the exact private bytes the verifier
        # mounts, so the reward's totals are bound to the snapshot digest.
        # Read before the invocation marker: a malformed whitelist must not
        # consume the one-shot verifier.
        test_inventory = load_snapshot_test_inventory(tests_snapshot)
        summary["test_inventory"] = (
            None if test_inventory is None else test_inventory.to_payload()
        )
        host_tests_dir = tests_snapshot.root
        verifier_patch_path = instance_log_dir / "artifacts" / "model.patch"
        verifier_patch_path.unlink(missing_ok=True)
        # DeepSWE v1.1 consumes the submitted patch from /logs/artifacts
        # during ``grader.py prepare``. Publish only the already captured and
        # pristine-replay-proven candidate, then prove the exact bytes before
        # granting the one-shot hidden mount. The post-stop proof below is
        # retained so a verifier cannot replace the submitted artifact.
        write_atomic_bytes(verifier_patch_path, candidate.patch)
        verifier_patch_preload = verify_hidden_model_patch(
            verifier_patch_path,
            candidate,
        )
        summary["verifier_patch_preload"] = verifier_patch_preload.to_payload()
        if verifier_patch_preload.status != VerifierPatchStatus.MATCHED:
            raise RuntimeError(
                "hidden verifier candidate patch preload is not exact"
            )
        # A reward artifact left from before this invocation must never be
        # read as its grade. Refuse before the marker if it cannot be removed.
        _remove_stale_reward_artifacts(instance_log_dir)
        # Consume one-shot authority durably before any process receives the
        # private /tests mount. Even image startup must not precede this marker.
        invocation_summary = {
            **summary,
            "status": "verification_incomplete",
            "verifier_status": DeepSWEVerifierStatus.NOT_RUN.value,
            "failure_phase": "hidden_verifier",
            "failure_kind": "hidden_invocation_incomplete",
        }
        try:
            summary.update(_persist_hidden_invocation_marker(
                instance_corpus,
                inst,
                candidate,
                run_dir=run_dir,
                checkpoint_record=_lifecycle_record(invocation_summary),
                pristine_replay=pristine_replay,
                tests_snapshot=tests_snapshot,
            ))
        except Exception as exc:
            raise _HiddenOraclePersistenceError(
                "hidden verifier invocation marker could not be committed "
                f"for {inst.task_id}"
            ) from exc
        verifier_id = start_verifier_container(
            inst,
            host_logs_dir=instance_log_dir,
            host_workspace=grading_workspace,
            host_tests_dir=host_tests_dir,
            container_name=managed_container_name(
                prefix="deepswe",
                scope=container_scope,
                task_id=inst.task_id,
                phase="verify",
            ),
            labels=_settlement_labels(phase="verification"),
            register_container=register_container,
        )
        summary["verifier_container_id"] = verifier_id
        active_container_id = verifier_id
        if storage_quota.exceeded:
            exceeded_quota = storage_quota
            storage_quota = None
            _finish_storage_quota(
                exceeded_quota,
                summary,
                kill_if_already_exceeded=_kill_active_container,
            )
        verdict = _run_dataset_verify(
            inst, container_id=verifier_id,
            instance_log_dir=instance_log_dir,
        )
        stop_instance_container_strict(verifier_id)
        verifier_id = None
        active_container_id = None
        verdict = _validate_stopped_verifier_reward(
            verdict,
            instance_log_dir=instance_log_dir,
            test_inventory=test_inventory,
            reward_absent_before_invocation=True,
        )
        summary["reward"] = verdict["reward"]
        summary["resolved"] = verdict["resolved"]
        summary["reward_counts"] = verdict.get("reward_counts")
        summary["reward_error"] = verdict.get("reward_error")
        summary["verify_returncode"] = verdict.get("verify_returncode")
        for field in _VERIFIER_OBSERVABILITY_FIELDS:
            summary[field] = verdict.get(field)
        summary["verification_rc"] = verdict["rc"]
        summary["reward_valid"] = verdict.get("reward_valid")
        summary["reward_state"] = verdict.get("reward_state")
        summary["reward_absent_before_invocation"] = verdict.get(
            "reward_absent_before_invocation"
        )
        verifier_status = _dataset_verifier_status(verdict)
        verifier_patch = verify_hidden_model_patch(
            verifier_patch_path,
            candidate,
        )
        summary["verifier_patch"] = verifier_patch.to_payload()
        if verifier_patch.status == VerifierPatchStatus.MATCHED:
            summary["verifier_status"] = verifier_status.value
        else:
            verifier_status_by_patch = {
                VerifierPatchStatus.MISSING: DeepSWEVerifierStatus.PATCH_MISSING,
                VerifierPatchStatus.MISMATCH: DeepSWEVerifierStatus.PATCH_MISMATCH,
                VerifierPatchStatus.UNREADABLE: (
                    DeepSWEVerifierStatus.PATCH_UNREADABLE
                ),
            }
            summary["verifier_status"] = verifier_status_by_patch[
                verifier_patch.status
            ].value
            summary["failure_phase"] = "hidden_verifier_artifact"
            summary["failure_kind"] = summary["verifier_status"]
            summary["error"] = verifier_patch.error
        # Close the quota before publishing an authoritative hidden-verifier
        # outcome. Its final synchronous sample closes the race between the
        # monitor's last poll and verifier completion.
        completed_quota = storage_quota
        storage_quota = None
        _finish_storage_quota(
            completed_quota,
            summary,
            kill_if_already_exceeded=_kill_active_container,
        )
        # The hidden dataset verifier is the benchmark oracle. Cascade rc
        # remains diagnostic, but cannot turn a reward-0 patch into success
        # or reject a reward-1 patch.
        status = (
            _dataset_verdict_status(verdict)
            if verifier_patch.status == VerifierPatchStatus.MATCHED
            else "verification_failed"
        )
        summary["status"] = status
        if status == "verification_failed" and summary["failure_kind"] is None:
            summary["failure_phase"] = "hidden_verifier"
            summary["failure_kind"] = verifier_status.value
        try:
            summary.update(_persist_dataset_outcome(
                instance_corpus,
                inst,
                verdict,
                status=status,
                run_dir=run_dir,
                checkpoint_record=_lifecycle_record(summary),
                candidate=candidate,
                pristine_replay=pristine_replay,
                verifier_patch=verifier_patch,
            ))
        except Exception as exc:
            raise _HiddenOraclePersistenceError(
                "authoritative hidden verifier result could not be committed "
                f"for {inst.task_id}"
            ) from exc
    except _HiddenOraclePersistenceError:
        # The verifier is one-shot. Never degrade a failed durable publication
        # into a retryable cascade status that can silently invoke it again.
        raise
    except StorageQuotaExceeded as e:
        logger.warning(
            "deepswe: task %s exceeded writable storage quota: %s",
            inst.task_id, e,
        )
        if not _preserve_architect_primary(
            summary,
            phase="storage_quota",
            kind=type(e).__name__,
            error=str(e),
        ):
            summary["status"] = (
                "verification_incomplete"
                if summary.get("hidden_invocation_measurement_ref")
                else "storage_quota_exceeded"
            )
            summary["failure_phase"] = "storage_quota"
            summary["failure_kind"] = type(e).__name__
            summary["error"] = str(e)[:500]
    except RustToolchainUnavailable as e:
        logger.warning(
            "deepswe: task %s Rust toolchain is unavailable: %s",
            inst.task_id,
            e,
        )
        hidden_authority_consumed = bool(
            summary.get("hidden_invocation_measurement_ref")
        )
        if hidden_authority_consumed:
            # Invocation authority is consumed before /tests is mounted. A
            # verifier-container bootstrap failure remains one-shot even
            # though no dataset command was reached.
            summary["status"] = "verification_incomplete"
            summary["failure_phase"] = "hidden_verifier"
        else:
            summary["status"] = "toolchain_unavailable"
            summary["failure_phase"] = "container_setup"
        summary["failure_kind"] = "toolchain_unavailable"
        summary["error"] = str(e)[:500]
    except InstanceContainerSetupError as e:
        logger.warning(
            "deepswe: task %s container setup/teardown failed: %s",
            inst.task_id, e,
        )
        if not _preserve_architect_primary(
            summary,
            phase="container_setup",
            kind=type(e).__name__,
            error=str(e),
        ):
            hidden_authority_consumed = bool(
                summary.get("hidden_invocation_measurement_ref")
            )
            summary["status"] = (
                "verification_incomplete"
                if hidden_authority_consumed
                else "setup_failed"
            )
            summary["failure_phase"] = (
                "hidden_verifier"
                if hidden_authority_consumed else "container_setup"
            )
            summary["failure_kind"] = type(e).__name__
            summary["error"] = str(e)[:500]
    except Exception as e:  # noqa: BLE001 — sweep must not abort
        logger.warning(
            "deepswe: task %s cascade raised %s: %s",
            inst.task_id, type(e).__name__, e,
        )
        hidden_authority_consumed = bool(
            summary.get("hidden_invocation_measurement_ref")
        )
        summary["status"] = (
            "verification_incomplete"
            if hidden_authority_consumed
            else "cascade_error"
        )
        summary["failure_phase"] = (
            "hidden_verifier"
            if hidden_authority_consumed
            else summary.get("failure_phase") or "workflow"
        )
        summary["failure_kind"] = summary.get("failure_kind") or type(e).__name__
        summary["error"] = f"{type(e).__name__}: {e}"[:500]
    finally:
        if storage_quota is not None:
            incomplete_quota = storage_quota
            storage_quota = None
            try:
                _finish_storage_quota(
                    incomplete_quota,
                    summary,
                    kill_if_already_exceeded=_kill_active_container,
                )
            except StorageQuotaExceeded as exc:
                logger.warning(
                    "deepswe: task %s exceeded writable storage quota: %s",
                    inst.task_id, exc,
                )
                if not _preserve_architect_primary(
                    summary,
                    phase="storage_quota",
                    kind=type(exc).__name__,
                    error=str(exc),
                ):
                    summary["status"] = (
                        "verification_incomplete"
                        if summary.get("hidden_invocation_measurement_ref")
                        else "storage_quota_exceeded"
                    )
                    summary["failure_phase"] = "storage_quota"
                    summary["failure_kind"] = type(exc).__name__
                    summary["error"] = str(exc)[:500]
        wall = time.monotonic() - started
        summary["wall_seconds"] = wall
        # Stop whichever containers are still up (idempotent,
        # image=None so neither call reclaims the image), then
        # reclaim the per-task image once at the end — covers every
        # path including a raise before Phase B tore the authoring
        # container down.
        cleanup_calls = []
        if authoring_id:
            cleanup_calls.append((authoring_id, None, "authoring"))
        if baseline_id:
            cleanup_calls.append((baseline_id, None, "baseline"))
        if render_id:
            cleanup_calls.append((render_id, None, "render"))
        if verifier_id:
            cleanup_calls.append((verifier_id, None, "verifier"))
        for kept_key, kept_label in (
            ("kept_suite_seed_render_container_id", "kept-seed-render"),
            ("kept_suite_play_container_id", "kept-suite-play"),
        ):
            if summary.get(kept_key):
                cleanup_calls.append((summary[kept_key], None, kept_label))
        if summary["container_id"]:
            cleanup_calls.append((None, inst.docker_image, "image"))
        for container_id, image, label in cleanup_calls:
            try:
                teardown_instance_container(container_id, image=image)
            except Exception as exc:  # noqa: BLE001 — preserve outer summary
                message = f"{label}: {type(exc).__name__}: {exc}"[:500]
                summary["cleanup_errors"].append(message)
                logger.error(
                    "deepswe: task %s cleanup failed (%s)",
                    inst.task_id, message,
                )
        # A Rust task's baseline and authoring containers built into these.
        for checkout in ("baseline", "candidate"):
            try:
                remove_rust_build_output_directory(workspace_root / checkout)
            except OSError as exc:
                message = f"{checkout} build output: {exc}"[:500]
                summary["cleanup_errors"].append(message)
                logger.error(
                    "deepswe: task %s cleanup failed (%s)",
                    inst.task_id, message,
                )
        if kept_play_root is not None:
            # The play checkout, removed again as a second line after its
            # own removal in the row (a no-op when that removal succeeded).
            for kept_remove in (
                remove_rust_build_output_directory,
                _kept_suite.remove_play_checkout,
            ):
                try:
                    kept_remove(kept_play_root)
                except OSError as exc:
                    message = f"kept-suite play: {exc}"[:500]
                    summary["cleanup_errors"].append(message)
                    logger.error(
                        "deepswe: task %s cleanup failed (%s)",
                        inst.task_id, message,
                    )
        if summary["cleanup_errors"]:
            _preserve_architect_primary(
                summary,
                phase="cleanup",
                kind="cleanup_failed",
                error="; ".join(summary["cleanup_errors"]),
            )
        summary["cleanup_status"] = (
            "failed" if summary["cleanup_errors"] else "complete"
        )

    # Every caught task terminal must carry an exact process-style return
    # code. Failures before Architect assigns ``rc`` (including verifier
    # preflight settlement failures) otherwise publish a valid lifecycle row
    # with ``rc: null`` that the frozen cohort authority cannot classify as a
    # known failure.
    if type(summary.get("rc")) is not int:
        summary["rc"] = 3

    return summary


def _emit_summary(
    *,
    handle,
    args: argparse.Namespace,
    task_summaries: list[dict[str, Any]],
    cost: CostAccumulator,
    status: str,
    halt_reason: str | None,
    tasks_selected: int,
    tasks_not_started: int,
) -> Path:
    """Publish the outer run summary transactionally. Returns its path.

    ``tasks_selected`` is the size of the filtered selection and
    ``tasks_not_started`` the number of its tasks that were never handed to
    execution. The roll-up keeps apart what a single ``tasks_failed`` number
    cannot: a task graded 0 (``tasks_unresolved``), a task this run executed
    or resumed without a valid grade (``tasks_ungraded``), a task another
    process holds (``tasks_lease_busy``), a task that was handed to execution
    but ended without a task summary (``tasks_unrecorded``), and a task the
    run never reached (``tasks_not_started``).
    """
    total_cost = cost.total_cost_usd
    cost_summary = cost.to_dict()
    cost_incomplete = any(
        bool(summary.get("cost_incomplete"))
        for summary in task_summaries
    )
    tasks_by_status: dict[str, int] = {}
    for summary in task_summaries:
        task_status = str(summary["status"])
        tasks_by_status[task_status] = tasks_by_status.get(task_status, 0) + 1
    tasks_unresolved = tasks_by_status.get("unresolved", 0)
    tasks_graded = tasks_by_status.get("resolved", 0) + tasks_unresolved
    tasks_lease_busy = tasks_by_status.get("task_lease_busy", 0)
    counted = [
        RewardCounts.from_payload(summary["reward_counts"])
        for summary in task_summaries
        if summary["status"] in _GRADED_TASK_STATUSES
        and summary.get("reward_counts") is not None
    ]
    # Grades whose verifier command exited with code 1. They count in the
    # headline like any grade; this list keeps each one visible with its
    # exit code. Resumed rows carry both fields in their lifecycle record.
    graded_nonzero_exit = [
        {
            "task_id": s.get("task_id"),
            "status": s.get("status"),
            "verifier_status": s.get("verifier_status"),
            "command_returncode": s.get("command_returncode"),
        }
        for s in task_summaries
        if s["status"] in _GRADED_TASK_STATUSES
        and s.get("verifier_status") in _NONZERO_EXIT_GRADE_STATUSES
    ]
    include_breach = not args.no_include_breach
    setup_refusals = [
        {
            "task_id": s.get("task_id"),
            "status": s.get("status"),
            "failure_phase": s.get("failure_phase"),
            "failure_kind": s.get("failure_kind"),
        }
        for s in task_summaries
        if _is_typed_setup_refusal(s)
    ]
    payload = {
        "workflow": "deepswe",
        "status": status,
        "halt_reason": halt_reason,
        "spec_dir": str(args.spec),
        "dataset": str(args.dataset),
        "tasks_selected": tasks_selected,
        "tasks_not_started": tasks_not_started,
        "tasks_unrecorded": (
            tasks_selected - len(task_summaries) - tasks_not_started
        ),
        "tasks_total": len(task_summaries),
        "tasks_ok": sum(
            1 for s in task_summaries if s["status"] == "resolved"
        ),
        "tasks_failed": sum(
            1 for s in task_summaries
            if s["status"] != "resolved"
        ),
        # Dataset-gate roll-up: how many tasks the hidden verifier
        # graded reward==1. This is the authoritative resolved count
        # (independent of the cascade rc, which reflects the
        # dev_verify gate against the Defender's per-round tests).
        "tasks_resolved": sum(
            1 for s in task_summaries if s.get("status") == "resolved"
        ),
        "tasks_cleanup_failed": sum(
            1 for s in task_summaries if s.get("cleanup_status") == "failed"
        ),
        "tasks_graded": tasks_graded,
        "tasks_graded_nonzero_exit": len(graded_nonzero_exit),
        "graded_nonzero_exit": graded_nonzero_exit,
        "tasks_unresolved": tasks_unresolved,
        "tasks_ungraded": (
            len(task_summaries) - tasks_graded - tasks_lease_busy
        ),
        "tasks_lease_busy": tasks_lease_busy,
        # Results a plain re-run does not reuse. This is the lifecycle
        # status policy, not a claim that the failure was transient.
        "tasks_rerun_by_default": sum(
            1
            for s in task_summaries
            if s["status"] in _LIFECYCLE_TERMINAL_STATUSES
            and _task_status_policy(s) == "retryable"
        ),
        "tasks_by_status": dict(sorted(tasks_by_status.items())),
        "include_breach": include_breach,
        # The headline is tasks_resolved over this denominator. Every task
        # in it that is not resolved counts as not resolved, the pre-oracle
        # failures listed below included. Lease-busy, unrecorded and
        # not-started tasks are counted by their own fields, not listed. No
        # rate is computed here.
        "headline_denominator": tasks_selected - len(setup_refusals),
        "tasks_setup_refused": len(setup_refusals),
        "setup_refusals": setup_refusals,
        # Entry checks whose one-sided red on unchanged code was re-played
        # and tolerated, among the task summaries this run holds.
        "tasks_entry_check_tolerated": sum(
            1
            for s in task_summaries
            if isinstance(s.get("dev_verify_preflight"), dict)
            and isinstance(
                s["dev_verify_preflight"].get(ENTRY_REPLAY_SUMMARY_KEY),
                dict,
            )
            and s["dev_verify_preflight"][ENTRY_REPLAY_SUMMARY_KEY].get(
                "status"
            )
            == "tolerated"
        ),
        "pre_oracle_failures": [
            {
                "task_id": s.get("task_id"),
                "status": s.get("status"),
                "failure_phase": s.get("failure_phase"),
                "failure_kind": s.get("failure_kind"),
                "architect_detail_status": s.get("architect_detail_status"),
            }
            for s in task_summaries
            if s["status"] not in _GRADED_TASK_STATUSES
            and s["status"] not in _HIDDEN_VERIFIER_FAILURE_STATUSES
            and s["status"] != "task_lease_busy"
            and not _is_typed_setup_refusal(s)
        ],
        "graded_by_architect_outcome": _graded_by_architect_outcome(
            task_summaries, include_breach=include_breach,
        ),
        # Per-test counts summed over graded tasks that report them. A task
        # graded from a count-less v1.0 token is graded but not counted.
        "reward_counts": {
            "tasks_counted": len(counted),
            "tasks_apply_failed": sum(
                1 for counts in counted if counts.apply_failed
            ),
            "f2p_passed": sum(counts.f2p_passed for counts in counted),
            "f2p_total": sum(counts.f2p_total for counts in counted),
            "p2p_passed": sum(counts.p2p_passed for counts in counted),
            "p2p_total": sum(counts.p2p_total for counts in counted),
        },
        "cost_total_usd": total_cost,
        "planner_count": args.planner_count,
        "budget_usd": args.budget_usd,
        "budget_remaining_usd": (
            None
            if args.budget_usd is None
            else 0.0
            if cost_incomplete
            else max(0.0, args.budget_usd - cost.budget_cost_usd)
        ),
        "cost_incomplete": cost_incomplete,
        "tasks": task_summaries,
    }
    if _cost_summary_has_pricing_extension(cost_summary):
        # Provider-free/legacy runs retain their exact historical shape.
        payload["costs"] = cost_summary
    # Tasks whose adversarial phase accepted admitted attacks unobserved
    # (typed SAFETY skip); absent when every task was fully observed.
    partially_observed = [
        s["admitted_not_observed_count"]
        for s in task_summaries
        if isinstance(s.get("admitted_not_observed_count"), int)
        and not isinstance(s.get("admitted_not_observed_count"), bool)
        and s["admitted_not_observed_count"] > 0
    ]
    if partially_observed:
        payload["tasks_partially_observed"] = len(partially_observed)
        payload["admitted_not_observed_total"] = sum(partially_observed)
    # Tasks with a tier completed without an attack phase; absent when every
    # task's tiers were attacked. ``tasks_resolved`` stays the verifier's
    # count over every graded task.
    unattacked = [
        s for s in task_summaries
        if isinstance(s.get("unattacked_tier_count"), int)
        and not isinstance(s.get("unattacked_tier_count"), bool)
        and s["unattacked_tier_count"] > 0
    ]
    if unattacked:
        payload["tasks_not_attacked"] = sum(
            1 for s in unattacked if s.get("attack_phase_coverage") == "none"
        )
        payload["tasks_partly_attacked"] = sum(
            1 for s in unattacked if s.get("attack_phase_coverage") == "mixed"
        )
        payload["tasks_resolved_not_attacked"] = sum(
            1 for s in unattacked if s.get("status") == "resolved"
        )
        payload["tasks_resolved_attacked"] = sum(
            1 for s in task_summaries
            if s.get("status") == "resolved"
            and "unattacked_tiers" not in s
            and s.get("unattacked_tiers_malformed") is not True
        )
    # Tasks with a tier marked not attacked because every admitted attack of
    # its round was skipped for safety; absent when no task has one.
    safety_exempt = [
        s["safety_exempt_not_attacked_count"]
        for s in task_summaries
        if isinstance(s.get("safety_exempt_not_attacked_count"), int)
        and not isinstance(s.get("safety_exempt_not_attacked_count"), bool)
        and s["safety_exempt_not_attacked_count"] > 0
    ]
    if safety_exempt:
        payload["tasks_not_attacked_safety_exempt"] = len(safety_exempt)
        payload["safety_exempt_not_attacked_total"] = sum(safety_exempt)
    server_error_bound = cost_summary.get("server_error_cost_bound")
    if isinstance(server_error_bound, dict):
        # The headline range: observed spend, its upper bound and the count
        # of lost attempts booked at their bound.
        payload["cost_upper_bound_usd"] = server_error_bound["cost_upper_usd"]
        payload["server_error_lost_attempts"] = server_error_bound["lost_attempts"]
    call_wall_bound = cost_summary.get("call_wall_cost_bound")
    if isinstance(call_wall_bound, dict):
        # Requests an implementer call's wall left unanswered, booked at their
        # bound; the upper end counts every bound of the sweep.
        payload["cost_upper_bound_usd"] = call_wall_bound["cost_upper_usd"]
        payload["call_wall_unanswered_requests"] = (
            call_wall_bound["unanswered_requests"]
        )
    if getattr(args, "diagnostic_cost_policy", None) is not None:
        payload.update({
            "diagnostic_cost_policy": args.diagnostic_cost_policy,
            "diagnostic_only": True,
            "rankable": False,
            "promotable": False,
        })
    if _execution_mode(args) == SINGLE_CALL_MODE:
        # The single-call comparison has no planner and no Architect outcome;
        # report its own policy and classification table instead.
        payload.pop("planner_count")
        payload.pop("graded_by_architect_outcome")
        payload.update({
            "execution_mode": SINGLE_CALL_MODE,
            "single_call_policy": _single_call_policy_summary(args),
            "graded_by_single_call_classification": (
                _graded_by_single_call_classification(task_summaries)
            ),
        })
    elif _execution_mode(args) == KEPT_SUITE_MODE:
        # The kept-suite retry has no planner and no Architect outcome; its
        # one further call holds the single call's authority.
        payload.pop("planner_count")
        payload.pop("graded_by_architect_outcome")
        payload.update({
            "execution_mode": KEPT_SUITE_MODE,
            "single_call_policy": _single_call_policy_summary(args),
            "kept_suite_policy": {
                "max_retry_calls": _kept_suite.MAX_RETRY_CALLS,
                "failing_ids_max_count": 20,
                "failing_id_max_chars": 300,
                "retry_block_digest": _kept_suite.retry_block_digest(),
                "failing_ids_schema": _kept_suite.FAILING_IDS_SCHEMA,
            },
            "graded_by_kept_suite_end": (
                _graded_by_kept_suite_end(task_summaries)
            ),
            # The kept calls' own figures; the totals above hold the
            # further calls only.
            "kept_suite_kept_cost_total_usd": float(sum(
                (
                    s["kept_suite_kept_cost_usd"]
                    for s in task_summaries
                    if isinstance(s.get("kept_suite_kept_cost_usd"), (int, float))
                    and not isinstance(s.get("kept_suite_kept_cost_usd"), bool)
                ),
                0.0,
            )),
            "kept_suite_kept_cost_incomplete_tasks": sum(
                1
                for s in task_summaries
                if s.get("kept_suite_kept_cost_incomplete") is True
            ),
        })
    else:
        payload["cascade_policy"] = {
            "read_limit_write_turn": dict(
                CASCADE_FIRST_CALL_READ_LIMIT_WRITE_TURN
            ),
            "retry_read_limit_write_turn": dict(
                CASCADE_REVIEW_RETRY_READ_LIMIT_WRITE_TURN
            ),
        }
    handle.write_summary(payload)
    return handle.run_dir / "summary.json"


def _single_call_policy_summary(args: argparse.Namespace) -> dict[str, Any]:
    """Describe the one-call authority of a ``--single-call`` sweep."""

    budget = args.budget_usd_per_instance
    return {
        "role": "implementer",
        "max_calls": 1,
        "max_turns": args.max_turns,
        "read_call_limit": SINGLE_CALL_READ_CALL_LIMIT,
        "read_limit_write_turn": dict(SINGLE_CALL_READ_LIMIT_WRITE_TURN),
        "development_budget_digest": (
            _single_call_development_budget_policy(budget).digest
            if budget is not None and budget > 0
            else None
        ),
    }


def _graded_by_single_call_classification(
    task_summaries: list[dict[str, Any]],
) -> dict[str, int]:
    """Count graded tasks by the single call's recorded classification."""

    counts: dict[str, int] = {}
    for summary in task_summaries:
        if summary.get("status") not in _GRADED_TASK_STATUSES:
            continue
        classification = summary.get("single_call_classification")
        key = (
            classification
            if isinstance(classification, str) and classification
            else "unknown"
        )
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def _graded_by_kept_suite_end(
    task_summaries: list[dict[str, Any]],
) -> dict[str, int]:
    """Count graded tasks by the kept-suite end each recorded."""

    counts: dict[str, int] = {}
    for summary in task_summaries:
        if summary.get("status") not in _GRADED_TASK_STATUSES:
            continue
        end = summary.get("kept_suite_end")
        key = end if isinstance(end, str) and end else "unknown"
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


# Rows of the graded-task table, keyed on the Architect detail status a task
# recorded (``complete`` is every tier accepted); any other status, or none,
# goes to ``other_or_unknown``.
_ARCHITECT_OUTCOME_ROWS = (
    "complete",
    "inconclusive_tier_failure",
    "retryable_tier_failure",
    "cancelled",
    "budget_exhausted",
    "budget_accounting_incomplete",
    "partial_stopped",
    "partial_failed",
)
_ARCHITECT_OUTCOME_OTHER_ROW = "other_or_unknown"
# The hidden verifier's invocation was recorded; these are not failures
# before it, even where the verifier container never started.
_HIDDEN_VERIFIER_FAILURE_STATUSES = frozenset({
    "verification_failed",
    "verification_incomplete",
})


# Typed refusals of a task before Architect starts: the breach admission
# refuses its runner parameters, its preflight gate record cannot be bound,
# or its gate settings name a path absent from the unchanged checkout.
# A gate or toolchain that could not run or failed is not a refusal.
_TYPED_SETUP_REFUSALS = frozenset({
    ("breach_admission", "unsafe_breach_runner_parameters"),
    ("dev_verify_preflight", "gate_created_paths_unbindable"),
    ("dev_verify_preflight", "gate_rewritten_paths_unbindable"),
    ("dev_verify_preflight", GATE_NAMES_ABSENT_PATH),
})


def _is_typed_setup_refusal(summary: dict[str, Any]) -> bool:
    """A typed refusal of the task raised before Architect started."""

    return (
        summary.get("status") == "setup_failed"
        and summary.get("architect_operation_id") is None
        and summary.get("single_call_operation_id") is None
        and summary.get("kept_suite_retry_operation_id") is None
        and summary.get("architect_terminal_class") is None
        and (summary.get("failure_phase"), summary.get("failure_kind"))
        in _TYPED_SETUP_REFUSALS
    )


def _graded_by_architect_outcome(
    task_summaries: list[dict[str, Any]],
    *,
    include_breach: bool,
) -> dict[str, Any]:
    """Count graded tasks by what the cascade's own stages recorded.

    Each row holds resolved and unresolved counts, tiers executed against
    tiers planned (over tasks that recorded both), and two breach
    breakdowns by recorded tier status, then ``phase_3_breach`` status (and
    reason), else ``unknown``: one of each task's last executed tier, which
    sums to the row, and one of every executed tier recorded. Rows carry the
    recorded words and sum to ``tasks_graded``; a row reused from a
    checkpoint is recounted from what its record carries.
    """

    def _row() -> dict[str, Any]:
        return {
            "include_breach": include_breach,
            "resolved": 0,
            "unresolved": 0,
            "tiers_executed": 0,
            "tiers_planned": 0,
            "tasks_without_tier_counts": 0,
            "last_tier_breach_reasons": {},
            "tier_breach_reasons": {},
        }

    rows = {name: _row() for name in _ARCHITECT_OUTCOME_ROWS}
    other = _row()
    other["recorded_statuses"] = {}
    rows[_ARCHITECT_OUTCOME_OTHER_ROW] = other
    for summary in task_summaries:
        if summary["status"] not in _GRADED_TASK_STATUSES:
            continue
        detail = summary.get("architect_detail_status")
        if detail in _ARCHITECT_OUTCOME_ROWS:
            row = rows[detail]
        else:
            row = other
            word = detail if isinstance(detail, str) and detail else "unknown"
            other["recorded_statuses"][word] = (
                other["recorded_statuses"].get(word, 0) + 1
            )
        row[summary["status"]] += 1
        executed = summary.get("architect_tiers_executed")
        planned = summary.get("architect_tier_count")
        if all(
            not isinstance(value, bool) and isinstance(value, int)
            for value in (executed, planned)
        ):
            row["tiers_executed"] += executed
            row["tiers_planned"] += planned
        else:
            row["tasks_without_tier_counts"] += 1
        tiers = summary.get("architect_tiers")
        if not isinstance(tiers, list):
            tiers = []
        tiers = [tier if isinstance(tier, dict) else {} for tier in tiers]
        for tier in tiers:
            _count_tier_breach(row["tier_breach_reasons"], tier)
        _count_tier_breach(
            row["last_tier_breach_reasons"], tiers[-1] if tiers else {}
        )
    return {"include_breach": include_breach, "rows": rows}


def _count_tier_breach(
    reasons: dict[str, dict[str, int]],
    tier: dict[str, Any],
) -> None:
    """Count one tier under its recorded status and breach status word.

    The ``phase_3_breach`` status keys the count, with the recorded reason
    after a slash when there is one; a missing word is ``unknown``.
    """

    tier_status = tier.get("status")
    if not isinstance(tier_status, str) or not tier_status:
        tier_status = "unknown"
    breach_status = tier.get("phase_3_breach_status")
    if not isinstance(breach_status, str) or not breach_status:
        breach_status = "unknown"
    reason = tier.get("phase_3_breach_reason")
    key = (
        f"{breach_status}/{reason}"
        if isinstance(reason, str) and reason else breach_status
    )
    by_status = reasons.setdefault(tier_status, {})
    by_status[key] = by_status.get(key, 0) + 1


def _all_task_failures_are_retryable(
    task_summaries: list[dict[str, Any]],
) -> bool:
    """Preserve a retryable Architect terminal at the aggregate boundary.

    Hidden-verifier outcomes are one-shot and use their existing reusable
    policy.  This narrow projection applies only to pre-oracle task failures
    whose exact Architect outcome is retryable and whose accounting and
    cleanup are complete.  It changes no task execution or replay authority.
    """

    failed = [
        summary
        for summary in task_summaries
        if summary.get("status") != "resolved"
    ]
    return bool(failed) and all(
        summary.get("status") in _LIFECYCLE_RETRYABLE_STATUSES
        and summary.get("architect_terminal_class")
        == _outcome.TerminalClass.RETRYABLE_FAILURE.value
        and "hidden_invocation_measurement_ref" in summary
        and summary["hidden_invocation_measurement_ref"] is None
        and summary.get("cost_incomplete") is False
        and summary.get("cleanup_status") == "complete"
        for summary in failed
    )


_LIFECYCLE_SCHEMA = "crucible.deepswe.lifecycle.v5"
_LIFECYCLE_TERMINAL_STATUSES = frozenset({
    "candidate_failed",
    "cascade_error",
    "pristine_replay_failed",
    "resolved",
    "setup_failed",
    "storage_quota_exceeded",
    "toolchain_unavailable",
    "unresolved",
    "verification_failed",
    "verification_incomplete",
})
_LIFECYCLE_REUSABLE_STATUSES = frozenset({
    "resolved",
    "unresolved",
    # Once the hidden oracle starts it is one-shot. Failed/final-incomplete
    # invocations therefore require explicit rerun authority too.
    "verification_failed",
    "verification_incomplete",
})
_LIFECYCLE_RETRYABLE_STATUSES = (
    _LIFECYCLE_TERMINAL_STATUSES - _LIFECYCLE_REUSABLE_STATUSES
)
# Stops raised before Architect is started: no model was invoked and no work
# exists to judge.
_UNJUDGED_SETUP_STATUSES = frozenset({"setup_failed", "toolchain_unavailable"})


def _task_failure_is_unjudged(summary: dict[str, Any]) -> bool:
    """A settled pre-oracle task failure in which nothing judged the work.

    Either Architect was never started (a setup stop), or its exact typed
    outcome is not a ruling: inconclusive, retryable or cancelled. The
    accounting and cleanup terms are those of the retryable projection, so a
    task with an incomplete cost rollup never qualifies.
    """

    if not (
        "hidden_invocation_measurement_ref" in summary
        and summary["hidden_invocation_measurement_ref"] is None
        and summary.get("cost_incomplete") is False
        and summary.get("cleanup_status") == "complete"
    ):
        return False
    architect_class = summary.get("architect_terminal_class")
    if architect_class is None:
        # ``architect_operation_id`` is recorded immediately before Architect
        # starts. A started Architect without a typed outcome proves nothing.
        return (
            summary.get("architect_operation_id") is None
            and summary.get("single_call_operation_id") is None
            and summary.get("kept_suite_retry_operation_id") is None
            and summary.get("status") in _UNJUDGED_SETUP_STATUSES
        )
    return (
        summary.get("status") in _LIFECYCLE_RETRYABLE_STATUSES
        and architect_class
        in {item.value for item in _outcome.UNJUDGED_TERMINAL_CLASSES}
    )


def _all_task_failures_are_unjudged(
    task_summaries: list[dict[str, Any]],
) -> bool:
    """Keep a run in which no failed task was judged out of ``tasks_failed``.

    This is a label for the aggregate run only. Like the retryable
    projection it changes no task execution, replay or rerun authority, and
    it is not a claim that a later attempt would succeed.
    """

    failed = [
        summary
        for summary in task_summaries
        if summary.get("status") != "resolved"
    ]
    return bool(failed) and all(
        _task_failure_is_unjudged(summary) for summary in failed
    )


# The hidden verifier produced a valid binary reward for the exact candidate.
_GRADED_TASK_STATUSES = frozenset({"resolved", "unresolved"})


def _effective_deepswe_backend_pricing_identity(
    *,
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Bind every model route and price that DeepSWE may consume."""

    routing = load_routing(
        config_path=args.backend_config,
        spec_dir=args.spec,
    )
    pricing = load_pricing(spec_dir=args.spec)
    roles = {
        "architect_planner",
        "architect_critic",
        "architect_judge",
        "implementer",
        "breach_defender",
        "review_conflict_authority",
        DEEPSWE_BREACH_POLICY.breaker_rubric,
        DEEPSWE_BREACH_POLICY.judge_rubric,
        *DEEPSWE_REVIEW_POLICY.rubrics,
    }
    effective: dict[str, Any] = {}
    for role in sorted(roles):
        config = routing.for_role(role)
        model = config.model
        if model is None:
            raise ValueError(f"DeepSWE role {role!r} has no priced model")
        price = pricing_for_model(model, pricing=pricing)
        effective[role] = {
            "route": {
                "backend": config.backend,
                "model": model,
                "effort": config.effort,
                "base_url": config.base_url,
                "api_key_configured": config.api_key is not None,
                "extra": config.extra,
            },
            "pricing": dataclasses.asdict(price),
        }
    return {
        "routing_fingerprint": routing_fingerprint(routing),
        "routing_source_sha256": routing.source_sha256,
        "roles": effective,
    }


def _deepswe_checkpoint_fingerprint(
    inst: DeepSWEInstance,
    *,
    args: argparse.Namespace,
    child_budget_usd: float | None,
    tests_identity: DeepSWETestsTreeIdentity | None = None,
    kept_record_digests: dict[str, str | None] | None = None,
) -> str:
    """Bind a lifecycle record to every input that can affect its result.

    ``kept_record_digests`` are the digests of the kept record and patch
    bytes a kept-suite row already loaded; without them the files are read.
    """

    crucible_root = Path(__file__).resolve().parents[1]
    product_root = crucible_root / "products" / "deepswe"
    workflow_root = crucible_root / "workflows"
    tool_root = crucible_root / "tools"
    common_runner_root = crucible_root / "common" / "runners"
    assay_root = crucible_root.parent / "assay"
    backend_pricing = _effective_deepswe_backend_pricing_identity(args=args)
    single_call = _execution_mode(args) == SINGLE_CALL_MODE
    kept_suite = _execution_mode(args) == KEPT_SUITE_MODE
    # The kept-suite retry is the single call's call: the same one-call
    # authority and block, plus keys of its own.
    one_call = single_call or kept_suite
    development_budget_policy = (
        (
            _single_call_development_budget_policy(child_budget_usd)
            if one_call
            else _deepswe_development_budget_policy(
                child_budget_usd, planner_count=args.planner_count,
                planner_response_max_tokens=(
                    _configured_planner_response_max_tokens(args)
                ),
                planner_output_limit_continuation=(
                    _planner_output_limit_continuation(args)
                ),
            )
        )
        if child_budget_usd is not None and child_budget_usd > 0
        else None
    )
    planner_tool_call_tranches = (
        (args.planner_tool_call_limit,)
        if args.planner_count > 1
        else (
            DEFAULT_PLANNER_TOOL_CALL_TRANCHES
            if args.planner_tool_call_limit
            == sum(DEFAULT_PLANNER_TOOL_CALL_TRANCHES)
            else None
        )
    )
    if tests_identity is None:
        tests_identity = fingerprint_task_tests_tree(args.dataset, inst.task_id)
    return canonical_fingerprint({
        "schema": "crucible.deepswe.checkpoint.v5",
        # Includes instruction, hidden verifier inputs, resource policy, base
        # commit, and the immutable image digest.  Only the hash is persisted.
        "task": dataclasses.asdict(inst),
        "execution": {
            "max_turns": args.max_turns,
            "max_patch_bytes": args.max_patch_bytes,
            "child_budget_usd": child_budget_usd,
            **({"diagnostic_cost_policy": args.diagnostic_cost_policy}
               if getattr(args, "diagnostic_cost_policy", None) is not None else {}),
            **({
                "execution_mode": _execution_mode(args),
                "implementer_read_call_limit": SINGLE_CALL_READ_CALL_LIMIT,
                "single_call_write_scope_rule": SINGLE_CALL_WRITE_SCOPE_RULE,
                # A row made before or without the read-limit write turn is
                # not resumed under it.
                "single_call_read_limit_write_turn": dict(
                    SINGLE_CALL_READ_LIMIT_WRITE_TURN
                ),
                # A resume recomputes child_budget_usd from the row itself,
                # so bind the requested ceiling too: changing it halts.
                "budget_usd_per_instance": args.budget_usd_per_instance,
            } if one_call else {}),
            **({
                "kept_suite": {
                    "record": (
                        dict(kept_record_digests)
                        if kept_record_digests is not None
                        else _kept_suite.record_digests(
                            args.kept_suite_retry, inst.task_id,
                        )
                    ),
                    "retry_block": _kept_suite.retry_block_digest(),
                    "failing_ids_schema": _kept_suite.FAILING_IDS_SCHEMA,
                    "max_retry_calls": _kept_suite.MAX_RETRY_CALLS,
                    "play_slice_id": _kept_suite.PLAY_SLICE_ID,
                },
            } if kept_suite else {}),
            "planning_envelope": _deepswe_planning_envelope(
                child_budget_usd, planner_count=args.planner_count,
            ),
            "include_breach": not args.no_include_breach,
            **({"go_test_file_deps": "off"}
               if getattr(args, "go_test_file_deps", "on") == "off" else {}),
            # Bound only when on: a row made without the setting keeps its
            # identity, and a row made with it is never taken for one without.
            **({"planner_output_limit_continuation": "on"}
               if _planner_output_limit_continuation(args) else {}),
            **({"planner_source_limit_closing_reply": "on"}
               if _planner_source_limit_closing_reply(args) else {}),
            "replan": args.replan,
            "planner_source_tool_budget": {
                "call_limit": args.planner_tool_call_limit,
                "result_bytes": args.planner_tool_result_bytes,
                "call_tranches": planner_tool_call_tranches,
            },
            "development_budget_policy": (
                {
                    "schema_version": development_budget_policy.schema_version,
                    "digest": development_budget_policy.digest,
                }
                if development_budget_policy is not None
                else None
            ),
            "backend_pricing": backend_pricing,
            "image_verification_policy": (
                image_verification_policy_identity()
            ),
            "hidden_tests": tests_identity.to_payload(),
        },
        "recipe": {
            "workflow": file_digest(Path(__file__)),
            **({
                "single_call_workflow": file_digest(
                    workflow_root / "implement.py"
                ),
            } if one_call else {}),
            **({
                "kept_suite_workflow": file_digest(workflow_root / "_kept_suite.py"),
                "kept_suite_failing_ids": file_digest(
                    common_runner_root / "repair_progress.py"
                ),
            } if kept_suite else {}),
            "architect_workflow": file_digest(workflow_root / "architect.py"),
            "planning_contract": planning_recipe_identity(
                crucible_root, digest_file=file_digest,
            ),
            "tier_workflow": file_digest(workflow_root / "tier.py"),
            "breach_workflow": file_digest(workflow_root / "breach.py"),
            "attack_deferral": file_digest(
                workflow_root / "_attack_deferral.py"
            ),
            "review_workflow": file_digest(workflow_root / "_review.py"),
            "analysis_handoff": file_digest(
                workflow_root / "_analysis_handoff.py"
            ),
            "mutation_journal": file_digest(
                workflow_root / "_mutation_journal.py"
            ),
            "development_verifier_preflight": file_digest(
                workflow_root / "_deepswe_baseline_preflight.py"
            ),
            "build_verify": file_digest(workflow_root / "_build_verify.py"),
            "backend_pool": file_digest(workflow_root / "_backends.py"),
            "development_budget": file_digest(
                workflow_root / "_development_budget.py"
            ),
            "pre_review_plan_validation": file_digest(
                workflow_root / "_plan_validation.py"
            ),
            "planner_tool_budget": file_digest(
                tool_root / "_dispatch_budget.py"
            ),
            # Source navigation is part of the planning recipe. Bind both its
            # handlers and the support that defines tool schemas, read-only
            # classification, workspace context, and path containment.
            "planner_source_tools": {
                name: file_digest(tool_root / name)
                for name in (
                    "source/__init__.py",
                    "source/handlers.py",
                    "_builder.py",
                    "_context.py",
                    "_paths.py",
                )
            },
            "prompt": file_digest(product_root / "prompts.py"),
            "spec_synthesis": file_digest(product_root / "spec_synthesis.py"),
            "dev_verify": file_digest(product_root / "dev_verify_overrides.py"),
            "dev_verify_runner": file_digest(
                product_root / "runners" / "deepswe_dev_verify.py"
            ),
            "dev_verify_outcome": file_digest(
                product_root / "runners" / "dev_verify_outcome.py"
            ),
            # Exact per-attack observations are part of the acceptance
            # recipe. Bind both the target-environment pytest observer and
            # the host-side validator that decides which metadata is trusted.
            "pytest_observation_protocol": {
                name: file_digest(common_runner_root / name)
                for name in ("pytest_observer.py", "observations.py")
            },
            # The code that decides an attack's named items are absent.
            "absent_code_protocol": file_digest(
                common_runner_root / "absent_code.py"
            ),
            # The shipping gate's flaky replay: the base evidence protocol
            # and the decision module that holds the replay's switch.
            "flaky_replay_protocol": file_digest(
                common_runner_root / "flaky_replay.py"
            ),
            "flaky_gate_replay": file_digest(
                workflow_root / "_flaky_gate_replay.py"
            ),
            # The project-suite command and its shared failure budget affect
            # both repair feedback and clean-base comparison.  They are
            # intentionally separate from the exact one-node observation
            # protocol above.
            "python_dev_verify_protocol": {
                name: file_digest(common_runner_root / name)
                for name in ("pytest_policy.py", "lang/python.py")
            },
            "hidden_verifier_runner": file_digest(
                product_root / "runners" / "deepswe_verifier.py"
            ),
            # Whether a verifier result is a grade is decided by the reward
            # reader and by the whitelist rule of the dataset loader.
            "reward_artifact_reader": file_digest(
                product_root / "secure_artifacts.py"
            ),
            "dataset_loader": file_digest(product_root / "dataset.py"),
            "instance_container": file_digest(
                product_root / "instance_container.py"
            ),
            "git_safety": file_digest(product_root / "git_safety.py"),
            "rust_toolchain": file_digest(
                product_root / "rust_toolchain.py"
            ),
            "mutation_settlement": file_digest(
                product_root / "mutation_settlement.py"
            ),
            "pristine_verifier": file_digest(
                product_root / "pristine_verifier.py"
            ),
            "rubrics": file_set_fingerprint(
                crucible_root / "rubrics", "*.yaml",
            ),
            "rubric_loader": file_digest(
                crucible_root / "rubrics" / "__init__.py"
            ),
            "backend_runtime": backend_recipe_identity(
                crucible_root,
                digest_file=file_digest,
            ),
            "assay": {
                "version": read_assay_version(),
                "source": (
                    file_set_fingerprint(
                        assay_root / "src" / "assay",
                        "**/*.py",
                    )
                    if (assay_root / "src" / "assay").is_dir()
                    else None
                ),
                "pyproject": file_digest(assay_root / "pyproject.toml")
                if (assay_root / "pyproject.toml").is_file() else None,
            },
            "build_identity": {
                "python_version": file_digest(
                    crucible_root / ".python-version"
                ),
                "pyproject": file_digest(crucible_root / "pyproject.toml"),
                "uv_lock": file_digest(crucible_root / "uv.lock"),
            },
        },
    })


def _is_proven_permanent_preimplementation_terminal(
    value: dict[str, Any],
) -> bool:
    """Return whether a zero-tier Architect terminal is safe to cache.

    Hidden-oracle terminals have their own reusable policy and Corpus-backed
    authority. This narrower predicate is only for a deterministic Architect
    planning/validation veto that produced no candidate and completed every
    proof, accounting, and cleanup obligation.
    """

    rc = value.get("rc")
    tiers_executed = value.get("architect_tiers_executed")
    architect_phase = value.get("architect_failure_phase")
    architect_kind = value.get("architect_failure_kind")
    return bool(
        value.get("status") == "candidate_failed"
        and not isinstance(rc, bool)
        and isinstance(rc, int)
        and rc != 0
        and value.get("authoring_status") == "failed"
        and value.get("architect_terminal_class") == "permanent_failure"
        and value.get("single_call_operation_id") is None
        and isinstance(value.get("architect_detail_status"), str)
        and bool(value.get("architect_detail_status"))
        and tiers_executed == 0
        and not isinstance(tiers_executed, bool)
        and architect_phase in {
            "architect_planning",
            "architect_validation",
        }
        and isinstance(architect_kind, str)
        and bool(architect_kind)
        and value.get("failure_phase") == architect_phase
        and value.get("failure_kind") == architect_kind
        and value.get("zero_tier_settlement_proven") is True
        and value.get("candidate") is None
        and value.get("candidate_capture_status")
        == CandidateCaptureStatus.FAILED.value
        and value.get("pristine_replay") is None
        and value.get("verifier_status") == DeepSWEVerifierStatus.NOT_RUN.value
        and value.get("verifier_patch") is None
        and value.get("tests_snapshot") is None
        and value.get("reward") is None
        and value.get("resolved") is None
        and value.get("cost_incomplete") is False
        and value.get("cleanup_status") == "complete"
        and value.get("cleanup_errors") == []
        and value.get("secondary_failures") == []
    )


def _single_call_attempt_recorded(value: dict[str, Any]) -> bool:
    """Return whether a single-call row may already hold its one invocation.

    The operation id is recorded immediately before the invocation starts,
    and a row whose accounting was not settled (for example an escaped
    exception) cannot prove that no invocation started. Only a settled row
    without an operation id proves the call was never made.
    """

    return value.get("execution_mode") == SINGLE_CALL_MODE and (
        value.get("single_call_operation_id") is not None
        or value.get("cost_incomplete") is not False
    )


def _is_settled_single_call_terminal(value: dict[str, Any]) -> bool:
    """Return whether a non-graded single-call terminal is kept on resume.

    One call means one attempt: once the invocation was made and its cost
    settled, a plain re-run reuses the failure instead of calling again.
    Only ``--rerun`` or ``--rerun-status`` authorizes another invocation.
    """

    operation_id = value.get("single_call_operation_id")
    return bool(
        value.get("execution_mode") == SINGLE_CALL_MODE
        and isinstance(operation_id, str)
        and operation_id.startswith("single-call-")
        and value.get("status") in _LIFECYCLE_RETRYABLE_STATUSES
        and value.get("cost_incomplete") is False
        and value.get("diagnostic_cost_policy") is None
    )


def _kept_suite_retry_recorded(value: dict[str, Any]) -> bool:
    """Whether a kept-suite row may hold its one further invocation.

    The retry's operation id is recorded immediately before the call, and a
    row whose accounting was not settled cannot prove that no call started.
    """

    return value.get("execution_mode") == KEPT_SUITE_MODE and (
        value.get("kept_suite_retry_operation_id") is not None
        or value.get("cost_incomplete") is not False
    )


def _is_settled_kept_suite_terminal(value: dict[str, Any]) -> bool:
    """Whether a non-graded kept-suite terminal with a made retry is kept.

    Once the further invocation was made and its cost settled, a plain
    re-run reuses the failure instead of calling again.
    """

    operation_id = value.get("kept_suite_retry_operation_id")
    return bool(
        value.get("execution_mode") == KEPT_SUITE_MODE
        and isinstance(operation_id, str)
        and operation_id.startswith(_kept_suite.RETRY_OPERATION_PREFIX)
        and value.get("status") in _LIFECYCLE_RETRYABLE_STATUSES
        and value.get("cost_incomplete") is False
        and value.get("diagnostic_cost_policy") is None
    )


def _task_status_policy(summary: dict[str, Any]) -> str:
    """Classify what a later run may do with one task result.

    ``reusable`` and a proven ``permanent`` terminal are kept; ``retryable``
    carries no reuse authority, so a plain re-run executes the task again.
    A settled single-call terminal is ``permanent``: its one call was made.
    """

    if summary.get("diagnostic_cost_policy") is not None:
        return "diagnostic_only"
    if summary["status"] in _LIFECYCLE_REUSABLE_STATUSES:
        return "reusable"
    if _is_proven_permanent_preimplementation_terminal(summary):
        return "permanent"
    if _is_settled_single_call_terminal(summary):
        return "permanent"
    if _is_settled_kept_suite_terminal(summary):
        return "permanent"
    return "retryable"


def _checkpoint_is_reusable(
    record: dict[str, Any], *, args: argparse.Namespace,
) -> bool:
    status = record["status"]
    if record.get("diagnostic_cost_policy") is not None or record.get("diagnostic_only") is True:
        return False
    if record.get("cost_incomplete") or args.rerun or status in set(args.rerun_status):
        return False
    policy = record.get("status_policy")
    if policy == "permanent":
        return (
            _is_proven_permanent_preimplementation_terminal(record)
            or _is_settled_single_call_terminal(record)
            or _is_settled_kept_suite_terminal(record)
        )
    return policy == "reusable"


def _restore_checkpoint_cost(
    cost: CostAccumulator, record: dict[str, Any], *, task_id: str,
) -> None:
    """Replay durable checkpoint spend into the resumed sweep ledger."""

    amount = float(record.get("cost_usd", 0.0) or 0.0)
    architect_costs = record.get("architect_costs")
    if architect_costs is not None:
        if type(architect_costs) is not dict:
            raise ValueError("checkpoint Architect cost summary is invalid")
        restored = _rollup_architect_cost(
            cost, architect_costs, task_id=task_id,
        )
        if not math.isclose(restored, amount, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(
                "checkpoint Architect cost summary does not match cost_usd"
            )
        return
    if record.get("cost_bound_policy") == SERVER_ERROR_BOUND_POLICY:
        # A row without a call ledger keeps its range: the observed spend is
        # exact and the rest is restored at its bound, one segment per lost
        # attempt, so the resumed sweep debits the same worst case.
        excess = max(0.0, float(record["cost_upper_bound_usd"]) - amount)
        lost = record["server_error_lost_attempts"]
        cost.record(
            role=f"deepswe_resume:{task_id}",
            usage=_CostShim(amount),
            backend_name="checkpoint",
            model="checkpoint",
            pricing_evidence=UsagePricingEvidence(
                segments=(UsagePricingSegment(0, 0, 0, 0, amount),),
                complete=False,
            ),
            cost_bounds=UsageCostBounds(
                segments=(
                    UsageCostBoundSegment(
                        0, 0, 0, 0, amount, amount, EXACT_COST_BOUND_POLICY,
                    ),
                    *(
                        UsageCostBoundSegment(
                            0, 0, 0, 0, 0.0, excess if index == 0 else 0.0,
                            SERVER_ERROR_BOUND_POLICY,
                        )
                        for index in range(lost)
                    ),
                ),
                coverage_complete=True,
            ),
        )
        return
    cost.record(
        role=f"deepswe_resume:{task_id}",
        usage=_CostShim(amount),
        backend_name="checkpoint",
        model="checkpoint",
    )


def _lifecycle_record(summary: dict[str, Any]) -> dict[str, Any]:
    """Project one task summary into the durable lifecycle contract."""

    record = {
        "schema_version": _LIFECYCLE_SCHEMA,
        "task_id": summary["task_id"],
        "ext_id": summary["ext_id"],
        "repo": summary.get("repo"),
        "language": summary.get("language"),
        "category": summary.get("category"),
        "status": summary["status"],
        "rc": summary.get("rc"),
        "reward": summary.get("reward"),
        "resolved": summary.get("resolved"),
        "reward_counts": summary.get("reward_counts"),
        "verification_rc": summary.get("verification_rc"),
        "verify_returncode": summary.get("verify_returncode"),
        **{
            field: summary.get(field)
            for field in _VERIFIER_OBSERVABILITY_FIELDS
        },
        "cleanup_status": summary.get("cleanup_status"),
        "cleanup_errors": summary.get("cleanup_errors", []),
        "wall_seconds": summary.get("wall_seconds"),
        "cost_usd": summary.get("cost_usd", 0.0),
        "cost_incomplete": bool(summary.get("cost_incomplete", False)),
        "assigned_budget_usd": summary.get("budget_usd"),
        "checkpoint_fingerprint": summary["checkpoint_fingerprint"],
        "image_digest": summary.get("image_digest"),
        "authoring_status": summary.get("authoring_status"),
        "candidate_capture_status": summary.get("candidate_capture_status"),
        "candidate": summary.get("candidate"),
        "pristine_replay": summary.get("pristine_replay"),
        "verifier_status": summary.get("verifier_status"),
        "verifier_patch": summary.get("verifier_patch"),
        "tests_source_identity": summary.get("tests_source_identity"),
        "tests_snapshot": summary.get("tests_snapshot"),
        "failure_phase": summary.get("failure_phase"),
        "failure_kind": summary.get("failure_kind"),
        "architect_detail_status": summary.get("architect_detail_status"),
        "architect_decision": summary.get("architect_decision"),
        "architect_terminal_class": summary.get("architect_terminal_class"),
        "architect_failure_phase": summary.get("architect_failure_phase"),
        "architect_failure_kind": summary.get("architect_failure_kind"),
        "architect_tiers_executed": summary.get("architect_tiers_executed"),
        "zero_tier_settlement_proven": (
            summary.get("zero_tier_settlement_proven") is True
        ),
        "secondary_failures": summary.get("secondary_failures", []),
        "status_policy": _task_status_policy(summary),
    }
    architect_costs = summary.get("architect_costs")
    if summary.get("diagnostic_cost_policy") is not None:
        record.update({
            "diagnostic_cost_policy": summary["diagnostic_cost_policy"],
            "diagnostic_only": True,
            "rankable": False,
            "promotable": False,
        })
    if summary.get("cost_bound_policy") is not None:
        record.update({
            field: summary.get(field) for field in _SERVER_ERROR_ROW_FIELDS
        })
    if summary.get("call_wall_bound_policy") is not None:
        record.update({
            field: summary.get(field) for field in _CALL_WALL_ROW_FIELDS
        })
    if summary.get("execution_mode") == KEPT_SUITE_MODE:
        record.update({
            field: summary.get(field) for field in _kept_suite.LIFECYCLE_KEYS
        })
    elif summary.get("execution_mode") is not None:
        record.update({
            field: summary.get(field) for field in _SINGLE_CALL_LIFECYCLE_KEYS
        })
    if (
        type(architect_costs) is dict
        and _cost_summary_has_pricing_extension(architect_costs)
    ):
        record["architect_costs"] = architect_costs
    # Admitted attacks accepted unobserved: copied only when present, so a
    # fully observed task's row is unchanged.
    for field in _ADMITTED_NOT_OBSERVED_LIFECYCLE_KEYS:
        if field in summary:
            record[field] = summary[field]
    for field in _ATTACK_DEFERRAL_LIFECYCLE_KEYS:
        if field in summary:
            record[field] = summary[field]
    # The adversarial phase's transport re-asks: copied only when present,
    # so a task without one keeps its row unchanged.
    for field in _TRANSPORT_REASK_LIFECYCLE_KEYS:
        if field in summary:
            record[field] = summary[field]
    # Tiers completed without an attack phase: copied only when present.
    for field in _NOT_ATTACKED_LIFECYCLE_KEYS:
        if field in summary:
            record[field] = summary[field]
    # Admitted attacks of such tiers skipped for safety: copied only when
    # present, so every other row is unchanged.
    for field in _SAFETY_EXEMPT_NOT_ATTACKED_LIFECYCLE_KEYS:
        if field in summary:
            record[field] = summary[field]
    return record


_SAFETY_EXEMPT_NOT_ATTACKED_LIFECYCLE_KEYS = (
    "safety_exempt_not_attacked_count",
    "safety_exempt_not_attacked_severities",
)


def _validate_safety_exempt_not_attacked_fields(
    value: dict[str, Any], *, line_number: int,
) -> None:
    """Both keys or neither, only beside the three not-attacked keys."""

    present = [
        field for field in _SAFETY_EXEMPT_NOT_ATTACKED_LIFECYCLE_KEYS
        if field in value
    ]
    if not present:
        return
    count = value.get("safety_exempt_not_attacked_count")
    if (
        len(present) != len(_SAFETY_EXEMPT_NOT_ATTACKED_LIFECYCLE_KEYS)
        or not all(field in value for field in _NOT_ATTACKED_LIFECYCLE_KEYS)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
        or not _valid_safety_exempt_severities(
            value.get("safety_exempt_not_attacked_severities"), count,
        )
    ):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has invalid safety-exempt "
            "not-attacked fields"
        )


_NOT_ATTACKED_LIFECYCLE_KEYS = (
    "unattacked_tiers",
    "unattacked_tier_count",
    "attack_phase_coverage",
)


def _validate_not_attacked_fields(
    value: dict[str, Any], *, line_number: int,
) -> None:
    """All three keys or none; never with a passed or failed authoring."""

    present = [
        field for field in _NOT_ATTACKED_LIFECYCLE_KEYS if field in value
    ]
    if not present:
        return
    names = value.get("unattacked_tiers")
    count = value.get("unattacked_tier_count")
    if (
        len(present) != len(_NOT_ATTACKED_LIFECYCLE_KEYS)
        or not isinstance(names, list)
        or not names
        or not all(isinstance(name, str) and name for name in names)
        or len(set(names)) != len(names)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count != len(names)
        or value.get("attack_phase_coverage") not in {"none", "mixed"}
        or value.get("authoring_status")
        not in {"not_attacked", "partly_attacked", "error"}
    ):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has invalid not-attacked "
            "tier fields"
        )


_ATTACK_DEFERRAL_LIFECYCLE_KEYS = (
    "attack_deferrals_count",
    "attack_deferrals_unobserved",
)


def _validate_attack_deferral_fields(
    value: dict[str, Any], *, line_number: int,
) -> None:
    """Both keys or neither; a positive count bounding the unobserved."""

    present = [
        field for field in _ATTACK_DEFERRAL_LIFECYCLE_KEYS if field in value
    ]
    if not present:
        return
    count = value.get("attack_deferrals_count")
    unobserved = value.get("attack_deferrals_unobserved")
    if (
        len(present) != len(_ATTACK_DEFERRAL_LIFECYCLE_KEYS)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or isinstance(unobserved, bool)
        or not isinstance(unobserved, int)
        or count <= 0
        or not 0 <= unobserved <= count
    ):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has invalid attack deferral "
            "fields"
        )


_ADMITTED_NOT_OBSERVED_LIFECYCLE_KEYS = (
    "admitted_not_observed_count",
    "adversarial_observation",
)


def _validate_admitted_not_observed_fields(
    value: dict[str, Any], *, line_number: int,
) -> None:
    """Both keys or neither; a count above zero and ``partially_observed``."""

    present = [
        field for field in _ADMITTED_NOT_OBSERVED_LIFECYCLE_KEYS
        if field in value
    ]
    if not present:
        return
    count = value.get("admitted_not_observed_count")
    if (
        len(present) != len(_ADMITTED_NOT_OBSERVED_LIFECYCLE_KEYS)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
        or value.get("adversarial_observation") != "partially_observed"
    ):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has invalid admitted, not "
            "observed fields"
        )


_TRANSPORT_REASK_LIFECYCLE_KEYS = (
    "breach_transport_reask_count",
    "breach_transport_reasks",
)


def _validate_transport_reask_fields(
    value: dict[str, Any], *, line_number: int,
) -> None:
    """Both keys or neither; a count above zero equal to the record count."""

    present = [
        field for field in _TRANSPORT_REASK_LIFECYCLE_KEYS if field in value
    ]
    if not present:
        return
    count = value.get("breach_transport_reask_count")
    reasks = value.get("breach_transport_reasks")
    if (
        len(present) != len(_TRANSPORT_REASK_LIFECYCLE_KEYS)
        or isinstance(count, bool)
        or not isinstance(count, int)
        or count <= 0
        or not isinstance(reasks, list)
        or len(reasks) != count
        or not all(isinstance(item, dict) for item in reasks)
    ):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has invalid breach transport "
            "re-ask fields"
        )


_SERVER_ERROR_ROW_FIELDS = (
    "cost_bound_policy",
    "cost_upper_bound_usd",
    "server_error_lost_attempts",
    "rankable",
)
# A row whose cost range also holds requests an implementer call's wall left
# unanswered (none of these is a key of the not-attacked row fields).
_CALL_WALL_ROW_FIELDS = (
    "call_wall_bound_policy",
    "call_wall_unanswered_requests",
    "cost_upper_bound_usd",
    "rankable",
)


def _validate_server_error_row(value: dict[str, Any], *, line_number: int) -> None:
    """A graded row whose cost is a range of recovered server errors.

    Its marks are exact: the one bound policy, at least one lost attempt, an
    upper bound not below the observed cost, ``rankable`` false, complete
    cost accounting otherwise, and no diagnostic mark beside them. With an
    Architect cost summary the range is recomputed from it.
    """

    lost = value.get("server_error_lost_attempts")
    upper = value.get("cost_upper_bound_usd")
    cost_usd = value.get("cost_usd")
    valid = (
        value.get("cost_bound_policy") == SERVER_ERROR_BOUND_POLICY
        and type(lost) is int
        and lost >= 1
        and type(upper) in (int, float)
        and math.isfinite(upper)
        and type(cost_usd) in (int, float)
        and math.isfinite(cost_usd)
        and upper >= cost_usd
        and value.get("rankable") is False
        and value.get("cost_incomplete") is False
        and not {"diagnostic_cost_policy", "diagnostic_only", "promotable"}.intersection(value)
        and value.get("status_policy") != "diagnostic_only"
    )
    architect_costs = value.get("architect_costs")
    if valid and type(architect_costs) is dict:
        try:
            fields = _server_error_row_fields(architect_costs, cost_usd)
        except (TypeError, ValueError, KeyError):
            fields = None
        valid = (
            fields is not None
            and fields["server_error_lost_attempts"] == lost
            and math.isclose(
                fields["cost_upper_bound_usd"], upper, rel_tol=1e-12, abs_tol=1e-12,
            )
        )
    if not valid:
        raise ValueError(
            f"lifecycle JSONL line {line_number} has a missing or "
            "contradictory server-error cost range"
        )


def _validate_call_wall_row(value: dict[str, Any], *, line_number: int) -> None:
    """A graded row whose cost range holds call-wall bounds.

    Its marks are exact: the call-wall policy with at least one unanswered
    request, the server-error marks only as a pair with at least one lost
    attempt, an upper bound not below the observed cost, ``rankable`` false,
    complete cost accounting otherwise, no diagnostic mark beside them, and
    the Architect cost summary the range is recomputed from.
    """

    unanswered = value.get("call_wall_unanswered_requests")
    upper = value.get("cost_upper_bound_usd")
    cost_usd = value.get("cost_usd")
    lost = value.get("server_error_lost_attempts")
    valid = (
        value.get("call_wall_bound_policy") == CALL_WALL_BOUND_POLICY
        and type(unanswered) is int
        and unanswered >= 1
        and (
            not {"cost_bound_policy", "server_error_lost_attempts"}.intersection(value)
            or (
                value.get("cost_bound_policy") == SERVER_ERROR_BOUND_POLICY
                and type(lost) is int
                and lost >= 1
            )
        )
        and type(upper) in (int, float)
        and math.isfinite(upper)
        and type(cost_usd) in (int, float)
        and math.isfinite(cost_usd)
        and upper >= cost_usd
        and value.get("rankable") is False
        and value.get("cost_incomplete") is False
        and not {"diagnostic_cost_policy", "diagnostic_only", "promotable"}.intersection(value)
        and value.get("status_policy") != "diagnostic_only"
        and type(value.get("architect_costs")) is dict
    )
    if valid:
        try:
            fields = _server_error_row_fields(value["architect_costs"], cost_usd)
        except (TypeError, ValueError, KeyError):
            fields = None
        valid = (
            fields is not None
            and fields.get("call_wall_unanswered_requests") == unanswered
            and fields.get("server_error_lost_attempts") == lost
            and math.isclose(
                fields["cost_upper_bound_usd"], upper, rel_tol=1e-12, abs_tol=1e-12,
            )
        )
    if not valid:
        raise ValueError(
            f"lifecycle JSONL line {line_number} has a missing or "
            "contradictory call-wall cost range"
        )


def _validate_kept_suite_lifecycle_fields(
    value: dict[str, Any],
    *,
    line_number: int,
) -> None:
    """Refuse a kept-suite row whose execution identity is contradictory.

    Beside a typed end, a row may carry no end: a stop in the shared set-up
    (no call, no operation id), an exception that left the kept steps (with
    or without the recorded call), or an escaped exception whose call count
    is unknown and whose cost is therefore incomplete. A typed end names a
    made call exactly when the row carries the further call's operation id.
    The kept cost's incomplete flag and the write-turn difference flag are
    None or a bool; the implementer route digest is None or a string.
    """

    operation_id = value.get("kept_suite_retry_operation_id")
    end = value.get("kept_suite_end")
    verdict = value.get("kept_suite_verdict")
    calls = value.get("kept_suite_calls_new")
    calls_valid = calls is None or (
        type(calls) is int and calls in (0, 1)
    )
    kept_cost_incomplete = value.get("kept_suite_kept_cost_incomplete")
    route_digest = value.get("kept_suite_implementer_route_sha256")
    write_turn_differs = value.get("kept_suite_read_limit_write_turn_differs")
    if (
        any(
            field in value
            for field in (
                "single_call_operation_id",
                "single_call_classification",
                "single_call_terminal_class",
            )
        )
        or value.get("architect_operation_id") is not None
        or value.get("architect_terminal_class") is not None
        or "architect_costs" in value
        or (
            operation_id is not None
            and (
                not isinstance(operation_id, str)
                or not operation_id.startswith(_kept_suite.RETRY_OPERATION_PREFIX)
            )
        )
        or (end is not None and end not in _kept_suite.ENDS)
        or (verdict is not None and verdict not in _kept_suite.VERDICTS)
        or not calls_valid
        or (calls == 1 and operation_id is None)
        or (operation_id is not None and calls != 1)
        or (
            calls is None
            and (operation_id is not None or value.get("cost_incomplete") is not True)
        )
        or (
            end is not None
            and (end in _kept_suite.RETRY_MADE_ENDS) != (operation_id is not None)
        )
        or (
            kept_cost_incomplete is not None
            and not isinstance(kept_cost_incomplete, bool)
        )
        or (route_digest is not None and not isinstance(route_digest, str))
        or (
            write_turn_differs is not None
            and not isinstance(write_turn_differs, bool)
        )
    ):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has contradictory "
            "kept-suite execution identity"
        )


def _validate_lifecycle_record(
    value: Any,
    *,
    line_number: int,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(
            f"lifecycle JSONL line {line_number} must be an object"
        )
    value = dict(value)
    legacy_schema = value.get("schema_version")
    if legacy_schema == "crucible.deepswe.lifecycle.v2":
        # Strict legacy normalization. V2 predates exact candidate evidence and
        # assigned-budget persistence; those fields are explicitly unknown,
        # never synthesized. The expanded checkpoint recipe will still veto
        # stale reuse unless the operator requests a rerun.
        value.setdefault("assigned_budget_usd", None)
        for field in (
            "authoring_status",
            "candidate_capture_status",
            "candidate",
            "pristine_replay",
            "verifier_status",
            "verifier_patch",
            "tests_source_identity",
            "tests_snapshot",
            "failure_phase",
            "failure_kind",
        ):
            value.setdefault(field, None)
    elif legacy_schema not in {
        "crucible.deepswe.lifecycle.v3",
        "crucible.deepswe.lifecycle.v4",
        _LIFECYCLE_SCHEMA,
    }:
        raise ValueError(
            f"lifecycle JSONL line {line_number} has unsupported schema"
        )
    value["schema_version"] = _LIFECYCLE_SCHEMA
    # V4 adds Architect terminal provenance and a permanent policy for
    # deterministic planning vetoes. Older rows remain readable and retain
    # their prior reusable/retryable behavior when this provenance is absent.
    for field in (
        "architect_detail_status",
        "architect_decision",
        "architect_terminal_class",
        "architect_failure_phase",
        "architect_failure_kind",
        "architect_tiers_executed",
    ):
        value.setdefault(field, None)
    for field in (
        "verification_rc",
        "verify_returncode",
        *_VERIFIER_OBSERVABILITY_FIELDS,
    ):
        value.setdefault(field, None)
    value.setdefault("zero_tier_settlement_proven", False)
    value.setdefault("secondary_failures", [])
    # V5 adds the per-test counts of a v1.1 reward. Older rows carry none;
    # the counts are explicitly unknown, never derived from the reward.
    value.setdefault("reward_counts", None)
    for field in (
        "task_id", "ext_id", "status", "checkpoint_fingerprint",
    ):
        if not isinstance(value.get(field), str) or not value[field]:
            raise ValueError(
                f"lifecycle JSONL line {line_number} requires non-empty "
                f"string {field!r}"
            )
    if value["status"] not in _LIFECYCLE_TERMINAL_STATUSES:
        raise ValueError(
            f"lifecycle JSONL line {line_number} has non-terminal status "
            f"{value['status']!r}"
        )
    status_policy = value.get("status_policy")
    if status_policy not in {"reusable", "retryable", "permanent", "diagnostic_only"}:
        raise ValueError(
            f"lifecycle JSONL line {line_number} has invalid status_policy"
        )
    diagnostic_fields = {"diagnostic_cost_policy", "diagnostic_only", "rankable", "promotable"}
    if set(_CALL_WALL_ROW_FIELDS[:2]).intersection(value):
        _validate_call_wall_row(value, line_number=line_number)
    elif set(_SERVER_ERROR_ROW_FIELDS[:-1]).intersection(value):
        _validate_server_error_row(value, line_number=line_number)
    elif diagnostic_fields.intersection(value) or status_policy == "diagnostic_only":
        from ._diagnostic_cost import DIAGNOSTIC_COST_POLICY

        if (
            value.get("diagnostic_cost_policy") != DIAGNOSTIC_COST_POLICY
            or value.get("diagnostic_only") is not True
            or value.get("rankable") is not False
            or value.get("promotable") is not False
            or status_policy != "diagnostic_only"
        ):
            raise ValueError("diagnostic lifecycle authority is missing or contradictory")
    if value.get("execution_mode") == KEPT_SUITE_MODE:
        _validate_kept_suite_lifecycle_fields(value, line_number=line_number)
    elif set(_SINGLE_CALL_LIFECYCLE_KEYS).intersection(value):
        operation_id = value.get("single_call_operation_id")
        if (
            value.get("execution_mode") != SINGLE_CALL_MODE
            or (
                operation_id is not None
                and (
                    not isinstance(operation_id, str)
                    or not operation_id.startswith("single-call-")
                )
            )
            or value.get("architect_operation_id") is not None
            or value.get("architect_terminal_class") is not None
            or "architect_costs" in value
        ):
            raise ValueError(
                f"lifecycle JSONL line {line_number} has contradictory "
                "single-call execution identity"
            )
    if value.get("execution_mode") != KEPT_SUITE_MODE and set(
        _kept_suite.LIFECYCLE_KEYS[1:]
    ).intersection(value):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has contradictory "
            "kept-suite execution identity"
        )
    if (
        status_policy == "reusable"
        and value["status"] not in _LIFECYCLE_REUSABLE_STATUSES
    ):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has inconsistent reusable policy"
        )
    tiers_executed = value.get("architect_tiers_executed")
    if tiers_executed is not None and (
        isinstance(tiers_executed, bool)
        or not isinstance(tiers_executed, int)
        or tiers_executed < 0
    ):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has invalid Architect tier count"
        )
    if not isinstance(value.get("zero_tier_settlement_proven"), bool):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has invalid zero-tier proof state"
        )
    _validate_admitted_not_observed_fields(value, line_number=line_number)
    _validate_attack_deferral_fields(value, line_number=line_number)
    _validate_transport_reask_fields(value, line_number=line_number)
    _validate_not_attacked_fields(value, line_number=line_number)
    _validate_safety_exempt_not_attacked_fields(value, line_number=line_number)
    secondary_failures = value.get("secondary_failures")
    if (
        not isinstance(secondary_failures, list)
        or not all(
            isinstance(item, dict)
            and isinstance(item.get("phase"), str)
            and bool(item.get("phase"))
            and isinstance(item.get("kind"), str)
            and bool(item.get("kind"))
            and isinstance(item.get("error"), str)
            for item in secondary_failures
        )
    ):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has invalid secondary failures"
        )
    if status_policy == "permanent" and not (
        _is_proven_permanent_preimplementation_terminal(value)
        or _is_settled_single_call_terminal(value)
        or _is_settled_kept_suite_terminal(value)
    ):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has unproven permanent policy"
        )
    if value["reward_counts"] is not None:
        try:
            reward_counts = RewardCounts.from_payload(value["reward_counts"])
        except ValueError as exc:
            raise ValueError(
                f"lifecycle JSONL line {line_number} has invalid reward_counts"
            ) from exc
        # Counts exist only beside the binary reward they earn.
        reward = value.get("reward")
        if (
            type(reward) not in (int, float)
            or reward != reward_counts.earned_reward
        ):
            raise ValueError(
                f"lifecycle JSONL line {line_number} reward_counts contradict "
                "its reward"
            )
    try:
        cost_usd = float(value.get("cost_usd"))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"lifecycle JSONL line {line_number} has invalid cost_usd"
        ) from exc
    if cost_usd < 0.0 or not math.isfinite(cost_usd):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has invalid cost_usd"
        )
    architect_costs = value.get("architect_costs")
    if architect_costs is not None:
        if (
            type(architect_costs) is not dict
            or not _cost_summary_has_pricing_extension(architect_costs)
        ):
            raise ValueError(
                f"lifecycle JSONL line {line_number} has invalid Architect "
                "cost summary"
            )
        try:
            replayed_cost = _rollup_architect_cost(
                CostAccumulator(), architect_costs,
                task_id=str(value.get("task_id", "")),
            )
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"lifecycle JSONL line {line_number} has invalid Architect "
                "cost summary"
            ) from exc
        if not math.isclose(
            replayed_cost, cost_usd, rel_tol=1e-12, abs_tol=1e-12,
        ):
            raise ValueError(
                f"lifecycle JSONL line {line_number} Architect costs do not "
                "match cost_usd"
            )
    if not isinstance(value.get("cost_incomplete"), bool):
        raise ValueError(
            f"lifecycle JSONL line {line_number} has invalid cost_incomplete"
        )
    assigned_budget = value.get("assigned_budget_usd")
    if assigned_budget is not None:
        try:
            assigned_budget = float(assigned_budget)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"lifecycle JSONL line {line_number} has invalid "
                "assigned_budget_usd"
            ) from exc
        if assigned_budget <= 0.0 or not math.isfinite(assigned_budget):
            raise ValueError(
                f"lifecycle JSONL line {line_number} has invalid "
                "assigned_budget_usd"
            )
        value["assigned_budget_usd"] = assigned_budget
    return value


def _canonical_lifecycle_bytes(
    records: dict[str, dict[str, Any]],
) -> bytes:
    return b"".join(
        (
            json.dumps(record, ensure_ascii=False, sort_keys=True)
            + "\n"
        ).encode("utf-8")
        for record in records.values()
    )


def _fsync_directory(path: Path) -> None:
    """Best-effort durability barrier for a newly created checkpoint."""

    try:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        # Not every filesystem supports directory fsync.
        pass


def _read_lifecycle_unlocked(
    out_path: Path,
) -> tuple[dict[str, dict[str, Any]], bool]:
    """Read a checkpoint, ignoring only a torn final append.

    Corruption in a newline-terminated record is never skipped. Duplicate
    task ids are collapsed to their last record and reported via the repair
    flag so the caller can publish one canonical line per task.
    """

    if not out_path.exists():
        return {}, False
    payload = out_path.read_bytes()
    repair_needed = bool(payload and not payload.endswith(b"\n"))
    if repair_needed:
        boundary = payload.rfind(b"\n")
        payload = payload[:boundary + 1] if boundary >= 0 else b""

    records: dict[str, dict[str, Any]] = {}
    for line_number, raw_line in enumerate(payload.splitlines(), 1):
        if not raw_line.strip():
            raise ValueError(
                f"lifecycle JSONL line {line_number} is empty"
            )
        try:
            decoded = json.loads(raw_line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(
                f"lifecycle JSONL line {line_number} is invalid: {exc}"
            ) from exc
        record = _validate_lifecycle_record(
            decoded,
            line_number=line_number,
        )
        task_id = record["task_id"]
        prior = records.get(task_id)
        if prior is not None:
            if prior["ext_id"] != record["ext_id"]:
                raise ValueError(
                    f"lifecycle task {task_id!r} has conflicting ext_id values"
                )
            repair_needed = True
        records[task_id] = record
    return records, repair_needed


@contextmanager
def _lifecycle_lock(out_path: Path) -> Iterator[None]:
    """Serialize readers, appenders, and repair replacements by sidecar."""

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = out_path.with_name(f".{out_path.name}.lock")
    fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _load_lifecycle_jsonl(out_path: Path) -> dict[str, dict[str, Any]]:
    """Load and repair the durable checkpoint under its writer lock."""

    with _lifecycle_lock(out_path):
        records, repair_needed = _read_lifecycle_unlocked(out_path)
        if repair_needed:
            write_atomic_bytes(
                out_path,
                _canonical_lifecycle_bytes(records),
            )
        return records


def _append_lifecycle_record(
    *,
    out_path: Path,
    summary: dict[str, Any],
) -> bool:
    """Durably upsert one task checkpoint.

    New tasks use ``O_APPEND`` under an advisory sidecar lock and are fsynced
    before returning. A prior duplicate is either a no-op (identical record)
    or replaced through one atomic canonical rewrite. A torn final write is
    truncated during the same locked transaction.

    Returns ``True`` when the file changed.
    """

    record = _validate_lifecycle_record(
        _lifecycle_record(summary),
        line_number=1,
    )
    with _lifecycle_lock(out_path):
        records, repair_needed = _read_lifecycle_unlocked(out_path)
        prior = records.get(record["task_id"])
        if prior is not None:
            if prior["ext_id"] != record["ext_id"]:
                raise ValueError(
                    f"lifecycle task {record['task_id']!r} has conflicting "
                    "ext_id values"
                )
            if prior == record and not repair_needed:
                return False
            records[record["task_id"]] = record
            write_atomic_bytes(
                out_path,
                _canonical_lifecycle_bytes(records),
            )
            return True

        if repair_needed:
            write_atomic_bytes(
                out_path,
                _canonical_lifecycle_bytes(records),
            )

        line = (
            json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        ).encode("utf-8")
        fd = os.open(
            out_path,
            os.O_WRONLY | os.O_CREAT | os.O_APPEND,
            0o600,
        )
        try:
            remaining = memoryview(line)
            while remaining:
                written = os.write(fd, remaining)
                if written <= 0:
                    raise OSError("DeepSWE lifecycle append made no progress")
                remaining = remaining[written:]
            os.fsync(fd)
        finally:
            os.close(fd)
        _fsync_directory(out_path.parent)
        return True


def _emit_lifecycle_jsonl(
    *,
    out_path: Path,
    task_summaries: list[dict[str, Any]],
) -> None:
    """Durably upsert lifecycle records with one canonical row per task.

    This is a lifecycle checkpoint, not a leaderboard predictions file. Each
    task is published as soon as it completes so process death cannot erase
    the completed prefix; a later invocation resumes from these records.
    """

    for summary in task_summaries:
        _append_lifecycle_record(out_path=out_path, summary=summary)


_TaskExecutionLeaseBusy = TaskLeaseBusy


class _LifecycleIdentityConflict(ValueError):
    """A checkpoint task id resolves to a different dataset identity."""


class _LifecycleCheckpointError(RuntimeError):
    """A lifecycle checkpoint could not be read or durably published."""


def _load_candidate_measurement_evidence(
    corpus: Corpus,
    measurement: Measurement,
    inst: DeepSWEInstance,
) -> tuple[dict[str, Any], DeepSWECandidate, dict[str, Any]]:
    """Load and validate one candidate Measurement without inventing proof."""

    expected_bench = f"deepswe/{inst.task_id}/candidate"
    if (
        measurement.bench_id != expected_bench
        or measurement.commit != inst.base_commit_hash
    ):
        raise _LifecycleCheckpointError(
            f"candidate measurement identity invalid for {inst.task_id}"
        )
    try:
        payload = json.loads(
            corpus.get_artifact(measurement.raw_output_ref).decode("utf-8")
        )
        if (
            not isinstance(payload, dict)
            or payload.get("schema_version") != 1
            or payload.get("kind") != "deepswe_candidate"
            or payload.get("task_id") != inst.task_id
            or payload.get("ext_id") != inst.ext_id
        ):
            raise ValueError("candidate envelope identity/schema invalid")
        candidate_payload = payload["candidate"]
        candidate_blob = corpus.get_artifact(candidate_payload["diff_ref"])
        candidate = DeepSWECandidate.from_payload(
            candidate_payload,
            patch=candidate_blob,
        )
        checkpoint = _validate_lifecycle_record(
            payload.get("checkpoint"),
            line_number=1,
        )
        if (
            checkpoint["task_id"] != inst.task_id
            or checkpoint["ext_id"] != inst.ext_id
        ):
            raise ValueError("candidate checkpoint identity mismatch")
    except _LifecycleCheckpointError:
        raise
    except Exception as exc:
        raise _LifecycleCheckpointError(
            f"candidate measurement evidence invalid for {inst.task_id}: {exc}"
        ) from exc
    return payload, candidate, checkpoint


def _load_hidden_oracle_checkpoint(
    spec_root: Path,
    inst: DeepSWEInstance,
    *,
    instance_root: str = CASCADE_INSTANCE_ROOT,
) -> dict[str, Any] | None:
    """Recover the hidden-oracle checkpoint of one execution mode.

    ``instance_root`` selects the per-task Corpus parent of the mode. An
    embedded lifecycle record of the other execution mode is refused even
    there, so one mode's one-shot authority never becomes the other's.
    """

    if instance_root not in {
        CASCADE_INSTANCE_ROOT, SINGLE_CALL_INSTANCE_ROOT, KEPT_SUITE_INSTANCE_ROOT,
    }:
        raise ValueError(f"unknown DeepSWE instance root {instance_root!r}")
    checkpoint = _read_hidden_oracle_checkpoint(
        spec_root, inst, instance_root=instance_root,
    )
    if checkpoint is None:
        return None
    requested_mode = (
        SINGLE_CALL_MODE
        if instance_root == SINGLE_CALL_INSTANCE_ROOT
        else KEPT_SUITE_MODE
        if instance_root == KEPT_SUITE_INSTANCE_ROOT
        else None
    )
    if checkpoint.get("execution_mode") != requested_mode:
        raise _LifecycleCheckpointError(
            "hidden-oracle checkpoint belongs to another execution mode for "
            f"{inst.task_id}"
        )
    return checkpoint


def _read_hidden_oracle_checkpoint(
    spec_root: Path,
    inst: DeepSWEInstance,
    *,
    instance_root: str,
) -> dict[str, Any] | None:
    """Recover the checkpoint atomically committed with hidden evidence.

    The per-task Corpus is the authority for the crash window between the
    one-shot verifier commit and lifecycle JSONL publication. Once a matching
    hidden measurement is visible, malformed or missing checkpoint metadata
    fails closed instead of re-running the oracle.
    """

    corpus_dir = Path(spec_root) / instance_root / inst.task_id / "corpus"
    if not corpus_dir.is_dir():
        return None
    try:
        corpus = Corpus(corpus_dir)
        latest = corpus.latest_spec()
    except Exception as exc:
        raise _LifecycleCheckpointError(
            f"cannot read hidden-oracle Corpus for {inst.task_id}: {exc}"
        ) from exc
    if latest is None:
        return None

    hidden_bench_id = f"deepswe/{inst.task_id}/hidden_verifier"
    invocation_bench_id = f"deepswe/{inst.task_id}/hidden_invocation"
    candidate_bench_id = f"deepswe/{inst.task_id}/candidate"
    refs = latest.measurement_refs
    for index in range(len(refs) - 1, -1, -1):
        ref = refs[index]
        try:
            measurement = corpus.get_measurement(ref)
        except Exception as exc:
            raise _LifecycleCheckpointError(
                f"cannot read hidden-oracle measurement for {inst.task_id}: {exc}"
            ) from exc
        if measurement is None or measurement.bench_id not in {
            hidden_bench_id,
            invocation_bench_id,
            candidate_bench_id,
        }:
            continue
        if measurement.bench_id == candidate_bench_id:
            # A newer candidate-only terminal supersedes every older oracle.
            # This is the durable marker produced when a rerun captured a
            # candidate but failed before authoritative hidden verification.
            candidate_payload, _candidate, _checkpoint = (
                _load_candidate_measurement_evidence(corpus, measurement, inst)
            )
            if candidate_payload.get("verifier_patch") is None:
                return None
            raise _LifecycleCheckpointError(
                "candidate claims verifier evidence without its atomically "
                f"paired hidden measurement for {inst.task_id}"
            )

        if measurement.bench_id == invocation_bench_id:
            try:
                payload = json.loads(
                    corpus.get_artifact(measurement.raw_output_ref).decode(
                        "utf-8"
                    )
                )
                if (
                    measurement.commit != inst.base_commit_hash
                    or not isinstance(payload, dict)
                    or payload.get("schema_version") != 1
                    or payload.get("kind") != "deepswe_hidden_invocation"
                    or payload.get("state") != "started"
                    or payload.get("task_id") != inst.task_id
                    or payload.get("ext_id") != inst.ext_id
                ):
                    raise ValueError("hidden invocation identity/schema invalid")
                if index == 0:
                    raise ValueError("hidden invocation has no paired candidate")
                paired_measurement = corpus.get_measurement(refs[index - 1])
                if (
                    paired_measurement is None
                    or paired_measurement.bench_id != candidate_bench_id
                ):
                    raise ValueError(
                        "hidden invocation is not adjacent to its candidate"
                    )
                (
                    candidate_envelope,
                    candidate,
                    paired_checkpoint,
                ) = _load_candidate_measurement_evidence(
                    corpus,
                    paired_measurement,
                    inst,
                )
                checkpoint = _validate_lifecycle_record(
                    payload.get("checkpoint"),
                    line_number=1,
                )
                pristine_payload = payload.get("pristine_replay")
                tests_snapshot_payload = payload.get("tests_snapshot")
                evidence_valid = (
                    checkpoint == paired_checkpoint
                    and checkpoint["status"] == "verification_incomplete"
                    and candidate_envelope.get("candidate")
                    == payload.get("candidate")
                    and candidate_envelope.get("checkpoint")
                    == payload.get("checkpoint")
                    and candidate_envelope.get("pristine_replay")
                    == pristine_payload
                    and candidate_envelope.get("verifier_patch") is None
                    and tests_snapshot_payload
                    == checkpoint.get("tests_snapshot")
                    == checkpoint.get("tests_source_identity")
                    and isinstance(tests_snapshot_payload, dict)
                    and tests_snapshot_payload.get("schema")
                    == "crucible.deepswe.tests-tree.v1"
                    and isinstance(pristine_payload, dict)
                    and pristine_payload.get("schema")
                    == "crucible.deepswe.pristine-replay.v1"
                    and pristine_payload.get("status")
                    == PristineReplayStatus.PASSED.value
                    and pristine_payload.get("candidate_sha256")
                    == candidate.sha256
                    and pristine_payload.get("observed_sha256")
                    == candidate.sha256
                )
                if not evidence_valid:
                    raise ValueError(
                        "hidden invocation is not bound to candidate bytes"
                    )
            except Exception as exc:
                raise _LifecycleCheckpointError(
                    f"hidden invocation evidence invalid for {inst.task_id}: "
                    f"{exc}"
                ) from exc
            return {
                **checkpoint,
                "candidate": candidate.to_payload(),
                "pristine_replay": pristine_payload,
                "verifier_patch": None,
                "hidden_invocation_state": "started",
            }

        try:
            payload = json.loads(
                corpus.get_artifact(measurement.raw_output_ref).decode("utf-8")
            )
        except Exception as exc:
            raise _LifecycleCheckpointError(
                f"cannot read hidden-oracle checkpoint for {inst.task_id}: {exc}"
            ) from exc
        if (
            not isinstance(payload, dict)
            or payload.get("kind") != "deepswe_hidden_verifier"
            or payload.get("task_id") != inst.task_id
            or payload.get("ext_id") != inst.ext_id
        ):
            raise _LifecycleCheckpointError(
                f"hidden-oracle checkpoint identity/schema invalid for {inst.task_id}"
            )
        # Legacy schema-v2 results predate paired candidate evidence. They are
        # deliberately non-reusable rather than fatal: --rerun and upgraded
        # workers can supersede them, but no reward is silently trusted.
        if payload.get("schema_version") == 2:
            return None
        if payload.get("schema_version") != 3:
            raise _LifecycleCheckpointError(
                f"hidden-oracle checkpoint identity/schema invalid for {inst.task_id}"
            )
        if index == 0:
            raise _LifecycleCheckpointError(
                f"hidden oracle has no paired candidate for {inst.task_id}"
            )
        try:
            candidate_measurement = corpus.get_measurement(refs[index - 1])
        except Exception as exc:
            raise _LifecycleCheckpointError(
                f"cannot read paired candidate for {inst.task_id}: {exc}"
            ) from exc
        if (
            candidate_measurement is None
            or candidate_measurement.bench_id != candidate_bench_id
        ):
            raise _LifecycleCheckpointError(
                f"hidden oracle is not adjacent to its candidate for {inst.task_id}"
            )
        (
            candidate_envelope,
            paired_candidate,
            paired_checkpoint,
        ) = _load_candidate_measurement_evidence(
            corpus,
            candidate_measurement,
            inst,
        )
        try:
            checkpoint = _validate_lifecycle_record(
                payload.get("checkpoint"),
                line_number=1,
            )
        except (TypeError, ValueError) as exc:
            raise _LifecycleCheckpointError(
                f"hidden-oracle checkpoint invalid for {inst.task_id}: {exc}"
            ) from exc
        if (
            checkpoint["task_id"] != inst.task_id
            or checkpoint["ext_id"] != inst.ext_id
            or checkpoint["status"] != payload.get("status")
        ):
            raise _LifecycleCheckpointError(
                f"hidden-oracle checkpoint content mismatch for {inst.task_id}"
            )
        try:
            candidate_payload = payload["candidate"]
            candidate_ref = candidate_payload["diff_ref"]
            candidate_blob = corpus.get_artifact(candidate_ref)
            candidate = DeepSWECandidate.from_payload(
                candidate_payload,
                patch=candidate_blob,
            )
            pristine_payload = payload["pristine_replay"]
            verifier_patch_payload = payload["verifier_patch"]
            candidate_bound = (
                isinstance(pristine_payload, dict)
                and pristine_payload.get("schema")
                == "crucible.deepswe.pristine-replay.v1"
                and pristine_payload.get("status")
                == PristineReplayStatus.PASSED.value
                and pristine_payload.get("candidate_sha256")
                == candidate.sha256
                and pristine_payload.get("observed_sha256")
                == candidate.sha256
                and isinstance(verifier_patch_payload, dict)
                and verifier_patch_payload.get("schema")
                == "crucible.deepswe.verifier-patch.v1"
                and verifier_patch_payload.get("status")
                == VerifierPatchStatus.MATCHED.value
                and verifier_patch_payload.get("candidate_sha256")
                == candidate.sha256
                and verifier_patch_payload.get("observed_sha256")
                == candidate.sha256
                and verifier_patch_payload.get("observed_bytes")
                == candidate.diff_bytes
            )
            evidence_malformed = (
                not isinstance(pristine_payload, dict)
                or not isinstance(verifier_patch_payload, dict)
                or pristine_payload.get("schema")
                != "crucible.deepswe.pristine-replay.v1"
                or verifier_patch_payload.get("schema")
                != "crucible.deepswe.verifier-patch.v1"
                or verifier_patch_payload.get("candidate_sha256")
                != candidate.sha256
                or pristine_payload.get("candidate_sha256")
                != candidate.sha256
            )
            paired_evidence_mismatch = (
                candidate.to_payload() != paired_candidate.to_payload()
                or candidate.patch != paired_candidate.patch
                or checkpoint != paired_checkpoint
                or candidate_envelope.get("candidate") != candidate_payload
                or candidate_envelope.get("checkpoint")
                != payload.get("checkpoint")
                or candidate_envelope.get("pristine_replay")
                != pristine_payload
                or candidate_envelope.get("verifier_patch")
                != verifier_patch_payload
            )
            if evidence_malformed or paired_evidence_mismatch or (
                checkpoint["status"] in {"resolved", "unresolved"}
                and not candidate_bound
            ):
                raise ValueError(
                    "hidden verifier is not bound to paired candidate bytes"
                )
        except Exception as exc:
            raise _LifecycleCheckpointError(
                "hidden-oracle candidate evidence invalid for "
                f"{inst.task_id}: {exc}"
            ) from exc
        checkpoint = {
            **checkpoint,
            "candidate": candidate.to_payload(),
            "pristine_replay": pristine_payload,
            "verifier_patch": verifier_patch_payload,
        }
        return checkpoint
    return None


@contextmanager
def _task_execution_lease(spec_dir: Path, task_id: str) -> Iterator[Path]:
    """Acquire one nonblocking cross-process lease for ``task_id``.

    The hashed filename prevents task ids from escaping the private lease
    directory. ``flock`` is released automatically on process death.
    """

    with task_execution_lease(
        spec_dir,
        namespace="deepswe",
        task_id=task_id,
    ) as lease_path:
        yield lease_path


def _execute_task_with_checkpoint(
    inst: DeepSWEInstance,
    *,
    args: argparse.Namespace,
    run_dir: Path,
    cost: CostAccumulator,
    child_budget_usd: float | None,
    handle,
    index: int,
) -> tuple[dict[str, Any], bool]:
    """Execute one task while holding its lease through checkpoint fsync.

    Returns ``(summary, resumed)``. The checkpoint is re-read only after the
    lease is acquired, closing the load-before-lock race between workers.
    """

    with _task_execution_lease(args.spec, inst.task_id):
        oracle_checkpoint = _load_hidden_oracle_checkpoint(
            args.spec, inst, instance_root=_instance_root_name(args),
        )
        if oracle_checkpoint is not None and (
            getattr(args, "diagnostic_cost_policy", None) is not None
            or oracle_checkpoint.get("diagnostic_only") is True
        ):
            raise _LifecycleCheckpointError("diagnostic upper-bound pilot cannot reuse prior oracle authority")
        current: dict[str, Any] | None = None
        if args.lifecycle_out is not None:
            try:
                current = _load_lifecycle_jsonl(args.lifecycle_out).get(
                    inst.task_id
                )
            except (OSError, ValueError) as exc:
                raise _LifecycleCheckpointError(str(exc)) from exc
            if current is not None:
                if current.get("execution_mode") != _execution_mode(args):
                    raise _LifecycleCheckpointError(
                        "lifecycle row belongs to another execution mode; "
                        "use a separate --lifecycle-out"
                    )
                if (
                    getattr(args, "diagnostic_cost_policy", None) is not None
                    or current.get("diagnostic_only") is True
                ):
                    raise _LifecycleCheckpointError("diagnostic upper-bound pilot cannot resume a prior task")
                if current["ext_id"] != inst.ext_id:
                    raise _LifecycleIdentityConflict(
                        f"checkpoint task {inst.task_id!r} ext_id="
                        f"{current['ext_id']!r} conflicts with dataset "
                        f"ext_id={inst.ext_id!r}"
                    )
                prior_inst = dataclasses.replace(
                    inst,
                    docker_image=(current.get("image_digest") or inst.docker_image),
                )
                prior_fingerprint = _deepswe_checkpoint_fingerprint(
                    prior_inst,
                    args=args,
                    child_budget_usd=current.get(
                        "assigned_budget_usd", child_budget_usd
                    ),
                )
                explicitly_rerun_current = (
                    args.rerun
                    or current["status"] in set(args.rerun_status)
                )
                if current["checkpoint_fingerprint"] != prior_fingerprint:
                    # Hidden-oracle results are one-shot and require explicit
                    # replacement authority when their recipe identity drifts.
                    # A permanent pre-implementation planning terminal has no
                    # oracle/candidate authority; a changed recipe may safely
                    # run it again, while an identical recipe is reused below.
                    if (
                        current["status"] in _LIFECYCLE_REUSABLE_STATUSES
                        and not explicitly_rerun_current
                    ):
                        raise _LifecycleIdentityConflict(
                            f"checkpoint task {inst.task_id!r} fingerprint "
                            "does not match dataset/policy/runtime inputs; "
                            "pass --rerun to replace it"
                        )
                elif _checkpoint_is_reusable(current, args=args):
                    oracle_bound_status = current["status"] in {
                        "verification_failed",
                        "verification_incomplete",
                    }
                    # A settled single-call terminal never reached the
                    # oracle, so only reusable rows need oracle backing.
                    candidate_needs_oracle = (
                        current.get("candidate") is not None
                        and current["status"] in _LIFECYCLE_REUSABLE_STATUSES
                    )
                    if (oracle_bound_status or candidate_needs_oracle) and (
                        oracle_checkpoint is None
                        or oracle_checkpoint.get("checkpoint_fingerprint")
                        != current["checkpoint_fingerprint"]
                        or oracle_checkpoint.get("status") != current["status"]
                        or oracle_checkpoint.get("candidate")
                        != current.get("candidate")
                    ):
                        raise _LifecycleCheckpointError(
                            "lifecycle candidate is not backed by matching "
                            f"atomic hidden-oracle evidence for {inst.task_id}"
                        )
                    try:
                        verify_immutable_image(str(current.get("image_digest") or ""))
                    except ImmutableImageError as exc:
                        raise _LifecycleIdentityConflict(
                            "saved DeepSWE image no longer passes the current "
                            f"verification policy: {exc}"
                        ) from exc
                    _restore_checkpoint_cost(cost, current, task_id=inst.task_id)
                    return {**current, "resumed": True}, True
                if (
                    _single_call_attempt_recorded(current)
                    and not explicitly_rerun_current
                    and current["status"] not in _LIFECYCLE_REUSABLE_STATUSES
                ):
                    raise _LifecycleIdentityConflict(
                        f"single-call task {inst.task_id!r} may already have "
                        "made its one invocation and cannot be reused as "
                        "recorded; to attempt this task alone again, run "
                        f"with --task-id {inst.task_id} --rerun (--rerun-status "
                        f"{current['status']} re-runs every row of that status)"
                    )
                if (
                    _kept_suite_retry_recorded(current)
                    and not explicitly_rerun_current
                    and current["status"] not in _LIFECYCLE_REUSABLE_STATUSES
                ):
                    raise _LifecycleIdentityConflict(
                        f"kept-suite task {inst.task_id!r} may already have "
                        "made its one further invocation and cannot be reused "
                        "as recorded; to attempt this task alone again, run "
                        f"with --task-id {inst.task_id} --rerun (--rerun-status "
                        f"{current['status']} re-runs every row of that status)"
                    )

        if oracle_checkpoint is not None:
            oracle_inst = dataclasses.replace(
                inst,
                docker_image=(
                    oracle_checkpoint.get("image_digest") or inst.docker_image
                ),
            )
            oracle_fingerprint = _deepswe_checkpoint_fingerprint(
                oracle_inst,
                args=args,
                child_budget_usd=oracle_checkpoint.get(
                    "assigned_budget_usd", child_budget_usd
                ),
            )
            explicitly_rerun = (
                args.rerun
                or oracle_checkpoint["status"] in set(args.rerun_status)
            )
            # Corpus oracle checkpoints exist only after candidate/hidden
            # publication. Permanent zero-tier planning terminals deliberately
            # publish neither and are handled by the lifecycle policy above.
            oracle_is_authoritative = (
                oracle_checkpoint["status"] in _LIFECYCLE_REUSABLE_STATUSES
                and not explicitly_rerun
            )
            if (
                oracle_is_authoritative
                and oracle_checkpoint["checkpoint_fingerprint"]
                != oracle_fingerprint
            ):
                raise _LifecycleIdentityConflict(
                    f"hidden-oracle checkpoint task {inst.task_id!r} "
                    "does not match dataset/policy/runtime inputs; pass "
                    "--rerun to replace it"
                )
            if oracle_is_authoritative:
                try:
                    verify_immutable_image(
                        str(oracle_checkpoint.get("image_digest") or "")
                    )
                except ImmutableImageError as exc:
                    raise _LifecycleIdentityConflict(
                        "saved DeepSWE hidden-oracle image no longer passes "
                        f"the current verification policy: {exc}"
                    ) from exc
                if args.lifecycle_out is not None:
                    try:
                        _append_lifecycle_record(
                            out_path=args.lifecycle_out,
                            summary=oracle_checkpoint,
                        )
                    except (OSError, ValueError, KeyError, TypeError) as exc:
                        raise _LifecycleCheckpointError(str(exc)) from exc
                _restore_checkpoint_cost(
                    cost,
                    oracle_checkpoint,
                    task_id=inst.task_id,
                )
                return {**oracle_checkpoint, "resumed": True}, True

        if _execution_mode(args) == SINGLE_CALL_MODE:
            _consume_single_call_started_marker(
                args.spec / SINGLE_CALL_INSTANCE_ROOT / inst.task_id,
                inst=inst,
                rerun_authorized=bool(
                    args.rerun
                    or (
                        current is not None
                        and current["status"] in set(args.rerun_status)
                    )
                    or (
                        oracle_checkpoint is not None
                        and oracle_checkpoint["status"]
                        in set(args.rerun_status)
                    )
                ),
            )
        elif _execution_mode(args) == KEPT_SUITE_MODE:
            _consume_kept_suite_retry_marker(
                args.spec / KEPT_SUITE_INSTANCE_ROOT / inst.task_id,
                inst=inst,
                rerun_authorized=bool(
                    args.rerun
                    or (
                        current is not None
                        and current["status"] in set(args.rerun_status)
                    )
                    or (
                        oracle_checkpoint is not None
                        and oracle_checkpoint["status"]
                        in set(args.rerun_status)
                    )
                ),
            )

        handle.write_event({
            "phase": "task_start",
            "task_id": inst.task_id,
            "index": index,
            "budget_usd": child_budget_usd,
        })
        try:
            task_summary = _run_task_cascade(
                inst,
                args=args,
                run_dir=run_dir,
                cost=cost,
                child_budget_usd=child_budget_usd,
            )
        except _HiddenOraclePersistenceError as exc:
            raise _LifecycleCheckpointError(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 — preserve outer terminal
            logger.exception(
                "deepswe: task %s escaped its failure boundary: %s",
                inst.task_id, exc,
            )
            task_summary = {
                "task_id": inst.task_id,
                "ext_id": inst.ext_id,
                "repo": inst.repo,
                "language": inst.language,
                "category": inst.category,
                "status": "cascade_error",
                "error": f"{type(exc).__name__}: {exc}"[:500],
                "cost_usd": 0.0,
                "cost_incomplete": True,
                "budget_usd": child_budget_usd,
            }
            if _execution_mode(args) is not None:
                task_summary["execution_mode"] = _execution_mode(args)
        immutable_image = str(task_summary.get("image_digest") or inst.docker_image)
        runtime_inst = dataclasses.replace(inst, docker_image=immutable_image)
        checkpoint_fingerprint = task_summary.get("checkpoint_fingerprint")
        if not isinstance(checkpoint_fingerprint, str):
            checkpoint_fingerprint = _deepswe_checkpoint_fingerprint(
                runtime_inst,
                args=args,
                child_budget_usd=child_budget_usd,
            )
        task_summary["checkpoint_fingerprint"] = checkpoint_fingerprint
        task_summary["image_digest"] = immutable_image
        if args.lifecycle_out is not None:
            try:
                _append_lifecycle_record(
                    out_path=args.lifecycle_out,
                    summary=task_summary,
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise _LifecycleCheckpointError(str(exc)) from exc
        return task_summary, False


def _implement_serial(
    filtered: tuple[DeepSWEInstance, ...],
    *,
    args: argparse.Namespace,
    handle=None,
    corpus: Corpus | None = None,
) -> int:
    """Serial per-task cascade loop. Per-task failures are recorded
    + skipped; the loop runs to completion across all filtered tasks
    so one bad task doesn't abort the sweep."""
    if handle is None:
        routing_snapshot = load_routing(
            config_path=args.backend_config,
            spec_dir=args.spec,
        )
        corpus = corpus or _open_or_create_corpus(args.spec)
        with open_run_with_capture(
            corpus,
            "deepswe",
            provenance_root=None,
        ) as opened:
            _outcome.record_provenance_inputs(
                opened.run_dir,
                backend_routing=routing_fingerprint(routing_snapshot),
                backend_features=routing_feature_fingerprint(
                    routing_snapshot,
                ),
                backend_routing_source_sha256=(
                    routing_source_fingerprint(routing_snapshot)
                ),
            )
            with bind_routing_snapshot(routing_snapshot):
                return _implement_serial(
                    filtered,
                    args=args,
                    handle=opened,
                    corpus=corpus,
                )

    run_dir = handle.run_dir
    # Recovered server-error bounds and implementer call-wall bounds reach
    # this ledger only from a child cost summary whose every incomplete call
    # ``request_bound_summary_covered`` explains (its producer, the cascade's
    # accumulator, admitted the call-wall bound only under the cascade's
    # ledger), or a validated checkpoint row; the budget checks below use the
    # worst case.
    cost = CostAccumulator(server_error_admission=True, call_wall_admission=True)
    task_summaries: list[dict[str, Any]] = []
    halt_reason: str | None = None
    completed: dict[str, dict[str, Any]] = {}
    if args.lifecycle_out is not None:
        try:
            completed = _load_lifecycle_jsonl(args.lifecycle_out)
            requested_mode = _execution_mode(args)
            foreign_rows = sum(
                1
                for row in completed.values()
                if row.get("execution_mode") != requested_mode
            )
            if foreign_rows:
                raise ValueError(
                    f"lifecycle file holds {foreign_rows} row(s) of another "
                    "execution mode; use a separate --lifecycle-out"
                )
        except (OSError, ValueError) as exc:
            logger.error("deepswe: lifecycle checkpoint is invalid: %s", exc)
            status = "lifecycle_output_invalid"
            handle.write_event({
                "phase": "terminal",
                "status": status,
                "halt_reason": status,
                "error": str(exc)[:2000],
            })
            _emit_summary(
                handle=handle,
                args=args,
                task_summaries=[],
                cost=cost,
                status=status,
                halt_reason=status,
                tasks_selected=len(filtered),
                tasks_not_started=len(filtered),
            )
            handle.finalize(RunResult(
                status=status,
                duration_s=handle.elapsed_s,
                error_kind=type(exc).__name__,
                error_message=str(exc)[:2000],
            ))
            return 1

    # Tasks handed to execution. A handed task normally ends with a task
    # summary; a lifecycle conflict, checkpoint failure, or lease error ends
    # it without one, possibly after its cascade and hidden verifier ran.
    tasks_handed = 0
    for i, inst in enumerate(filtered, 1):
        logger.info(
            "deepswe: [%d/%d] task=%s repo=%s lang=%s",
            i, len(filtered), inst.task_id, inst.repo, inst.language,
        )
        if args.budget_usd is not None and cost.budget_cost_usd >= args.budget_usd:
            logger.warning(
                "deepswe: aggregate budget $%.2f reached at task %d/%d — "
                "halting before remaining %d tasks",
                args.budget_usd, i - 1, len(filtered),
                len(filtered) - i + 1,
            )
            halt_reason = "aggregate_budget_reached"
            handle.write_event({
                "phase": "halt",
                "reason": halt_reason,
                "spent_usd": cost.total_cost_usd,
                "budget_usd": args.budget_usd,
            })
            break
        child_budget = _resolve_child_budget(
            args.budget_usd_per_instance,
            args.budget_usd,
            cost.budget_cost_usd,
        )
        tasks_handed += 1
        try:
            task_summary, resumed_after_lease = _execute_task_with_checkpoint(
                inst,
                args=args,
                run_dir=run_dir,
                cost=cost,
                child_budget_usd=child_budget,
                handle=handle,
                index=i,
            )
        except _TaskExecutionLeaseBusy as exc:
            halt_reason = "task_lease_busy"
            task_summary = {
                "task_id": inst.task_id,
                "ext_id": inst.ext_id,
                "repo": inst.repo,
                "language": inst.language,
                "category": inst.category,
                "status": halt_reason,
                "error": str(exc)[:500],
                "cost_usd": 0.0,
                "cost_incomplete": False,
                "budget_usd": child_budget,
                "cleanup_status": "not_run",
            }
            task_summaries.append(task_summary)
            handle.write_event({
                "phase": "halt",
                "reason": halt_reason,
                "task_id": inst.task_id,
                "error": str(exc)[:2000],
            })
            logger.warning("deepswe: %s", exc)
            break
        except _LifecycleIdentityConflict as exc:
            halt_reason = "lifecycle_identity_conflict"
            handle.write_event({
                "phase": "halt",
                "reason": halt_reason,
                "task_id": inst.task_id,
                "error": str(exc)[:2000],
            })
            logger.error("deepswe: %s", exc)
            break
        except _LifecycleCheckpointError as exc:
            halt_reason = "lifecycle_output_failed"
            handle.write_event({
                "phase": "halt",
                "reason": halt_reason,
                "task_id": inst.task_id,
                "error": str(exc)[:2000],
            })
            logger.error(
                "deepswe: lifecycle checkpoint failed for task %s: %s",
                inst.task_id, exc,
            )
            break
        except OSError as exc:
            halt_reason = "task_lease_error"
            handle.write_event({
                "phase": "halt",
                "reason": halt_reason,
                "task_id": inst.task_id,
                "error": str(exc)[:2000],
            })
            logger.error(
                "deepswe: task lease failed for task %s: %s",
                inst.task_id, exc,
            )
            break

        task_summaries.append(task_summary)
        if resumed_after_lease:
            completed[inst.task_id] = task_summary
            handle.write_event({
                "phase": "task_resumed",
                "task_id": inst.task_id,
                "index": i,
                "status": task_summary["status"],
            })
            logger.info(
                "deepswe: task %s completed by the prior lease owner as %s — "
                "skipping",
                inst.task_id, task_summary["status"],
            )
            if task_summary.get("cost_incomplete"):
                logger.error(
                    "deepswe: resumed task %s has incomplete durable cost "
                    "accounting; preserving its oracle result but halting",
                    inst.task_id,
                )
                halt_reason = "cost_incomplete"
                break
            if (
                args.budget_usd is not None
                and cost.budget_cost_usd > args.budget_usd
            ):
                halt_reason = "aggregate_budget_exceeded"
                handle.write_event({
                    "phase": "halt",
                    "reason": halt_reason,
                    "task_id": inst.task_id,
                    "spent_usd": cost.total_cost_usd,
                    "budget_usd": args.budget_usd,
                })
                logger.error(
                    "deepswe: restored task %s pushes durable aggregate spend "
                    "over budget ($%.4f > $%.4f)",
                    inst.task_id,
                    cost.total_cost_usd,
                    args.budget_usd,
                )
                break
            if (
                args.budget_usd is not None
                and cost.budget_cost_usd >= args.budget_usd
                and i < len(filtered)
            ):
                halt_reason = "aggregate_budget_reached"
                handle.write_event({
                    "phase": "halt",
                    "reason": halt_reason,
                    "task_id": inst.task_id,
                    "spent_usd": cost.total_cost_usd,
                    "budget_usd": args.budget_usd,
                })
                break
            continue
        handle.write_event({
            "phase": "task_complete",
            "task_id": inst.task_id,
            "status": task_summary.get("status"),
            "cost_usd": task_summary.get("cost_usd", 0.0),
            "cost_incomplete": bool(task_summary.get("cost_incomplete")),
        })
        if task_summary.get("cost_incomplete"):
            logger.error(
                "deepswe: halting after task %s because its cost rollup is "
                "incomplete; continuing could exceed the aggregate budget",
                inst.task_id,
            )
            halt_reason = "cost_incomplete"
            break
        if (
            args.budget_usd is not None
            and cost.budget_cost_usd > args.budget_usd
        ):
            logger.error(
                "deepswe: task %s overshot aggregate budget "
                "($%.4f > $%.4f); finalizing non-successfully",
                inst.task_id, cost.total_cost_usd, args.budget_usd,
            )
            halt_reason = "aggregate_budget_exceeded"
            break

    failed_tasks = any(
        summary.get("status") != "resolved"
        for summary in task_summaries
    )
    cleanup_failed = any(
        summary.get("cleanup_status") == "failed"
        for summary in task_summaries
    )
    if halt_reason in {
        "lifecycle_identity_conflict",
        "lifecycle_output_failed",
        "task_lease_busy",
        "task_lease_error",
    }:
        status = halt_reason
    elif halt_reason == "cost_incomplete":
        status = "cost_incomplete"
    elif halt_reason is not None:
        status = "budget_exhausted"
    elif failed_tasks:
        if _all_task_failures_are_retryable(task_summaries):
            status = "retryable_tasks_failed"
        elif _all_task_failures_are_unjudged(task_summaries):
            status = "inconclusive_tasks_failed"
        else:
            status = "tasks_failed"
    elif cleanup_failed:
        status = "cleanup_failed"
    else:
        status = "deepswe_complete"
    rc = 1 if (halt_reason is not None or failed_tasks or cleanup_failed) else 0
    if getattr(args, "diagnostic_cost_policy", None) is not None:
        if status == "deepswe_complete":
            status = "diagnostic_completed"
        rc = 1

    handle.write_event({
        "phase": "terminal",
        "status": status,
        "halt_reason": halt_reason,
        "tasks_completed": len(task_summaries),
        "cost_usd": cost.total_cost_usd,
    })
    summary_path = _emit_summary(
        handle=handle,
        args=args,
        task_summaries=task_summaries,
        cost=cost,
        status=status,
        halt_reason=halt_reason,
        tasks_selected=len(filtered),
        tasks_not_started=len(filtered) - tasks_handed,
    )
    logger.info("deepswe: summary written to %s", summary_path)
    handle.finalize(RunResult(
        status=status,
        duration_s=handle.elapsed_s,
        cost_usd=cost.total_cost_usd,
    ))
    return rc


def _finalize_empty_run(
    handle,
    *,
    args: argparse.Namespace,
    status: str,
    rc: int,
    tasks_selected: int,
    error: Exception | str | None = None,
) -> int:
    """Publish summary, event, and result for an early implement terminal.

    ``tasks_selected`` is the filtered selection when the terminal is reached
    after filtering, and 0 when no selection exists yet. None of its tasks
    was started.
    """

    error_text = None if error is None else str(error)[:2000]
    _emit_summary(
        handle=handle,
        args=args,
        task_summaries=[],
        cost=CostAccumulator(),
        status=status,
        halt_reason=status,
        tasks_selected=tasks_selected,
        tasks_not_started=tasks_selected,
    )
    handle.write_event({
        "phase": "terminal",
        "status": status,
        "error": error_text,
    })
    handle.finalize(RunResult(
        status=status,
        duration_s=handle.elapsed_s,
        error_kind=(
            type(error).__name__
            if isinstance(error, Exception) else None
        ),
        error_message=error_text,
    ))
    return rc


def _run_implement_mode(args: argparse.Namespace) -> int:
    """Run the full implement mode inside one transactional RunHandle."""

    corpus = _open_or_create_corpus(args.spec)
    with open_run_with_capture(
        corpus,
        "deepswe",
        provenance_root=None,
    ) as handle:
        try:
            filtered = _load_and_filter(args)
        except FileNotFoundError as exc:
            logger.error("deepswe: dataset path missing: %s", exc)
            return _finalize_empty_run(
                handle,
                args=args,
                status="dataset_missing",
                rc=2,
                tasks_selected=0,
                error=exc,
            )
        except DeepSWEInstanceError as exc:
            logger.error("deepswe: dataset validation failed: %s", exc)
            return _finalize_empty_run(
                handle,
                args=args,
                status="dataset_invalid",
                rc=1,
                tasks_selected=0,
                error=exc,
            )

        if getattr(args, "diagnostic_cost_policy", None) is not None and len(filtered) != 1:
            return _finalize_empty_run(
                handle, args=args, status="diagnostic_task_shape_unsupported",
                rc=2, tasks_selected=len(filtered),
                error="diagnostic upper-bound pilot requires exactly one fresh task",
            )

        explicit_filters = bool(
            args.task_id or args.repo or args.language
            or args.category or args.limit
        )
        if not filtered and explicit_filters:
            message = (
                "no tasks matched filters "
                f"(task_id={args.task_id}, repo={args.repo}, "
                f"language={args.language}, category={args.category}, "
                f"limit={args.limit})"
            )
            logger.error("deepswe: %s", message)
            return _finalize_empty_run(
                handle,
                args=args,
                status="no_tasks_matched",
                rc=1,
                tasks_selected=0,
                error=message,
            )
        if not filtered:
            logger.warning("deepswe: dataset %s contains zero tasks", args.dataset)
            return _finalize_empty_run(
                handle,
                args=args,
                status="no_work",
                rc=1,
                tasks_selected=0,
                error=f"dataset {args.dataset} contains zero tasks",
            )

        try:
            routing_snapshot = load_routing(
                config_path=args.backend_config,
                spec_dir=args.spec,
            )
            args.routing_fingerprint = routing_fingerprint(routing_snapshot)
            _outcome.record_provenance_inputs(
                handle.run_dir,
                backend_routing=args.routing_fingerprint,
                backend_features=routing_feature_fingerprint(
                    routing_snapshot,
                ),
                backend_routing_source_sha256=(
                    routing_source_fingerprint(routing_snapshot)
                ),
            )
        except (OSError, TypeError, ValueError) as exc:
            logger.error("deepswe: backend routing is invalid: %s", exc)
            return _finalize_empty_run(
                handle,
                args=args,
                status="setup_error",
                rc=2,
                tasks_selected=len(filtered),
                error=exc,
            )

        # --implement path: docker required + disk-headroom gated. These
        # handled terminals still publish summary.json + result.json.
        if not docker_available():
            logger.error(
                "deepswe: docker daemon not reachable. The cascade is "
                "docker-mode-only for now (no venv fallback). Bring up "
                "docker and retry."
            )
            return _finalize_empty_run(
                handle=handle,
                args=args,
                status="container_runtime_required",
                rc=2,
                tasks_selected=len(filtered),
                error="Docker is unavailable",
            )
        try:
            removed = reconcile_orphans(str(Path(args.spec).resolve()))
            if removed:
                logger.warning(
                    "deepswe: reconciled %d orphan container(s)", len(removed),
                )
            if not args.skip_disk_check:
                check_disk_headroom()
        except InstanceContainerSetupError as e:
            logger.error("deepswe: %s", e)
            return _finalize_empty_run(
                handle=handle,
                args=args,
                status="container_preflight_failed",
                rc=2,
                tasks_selected=len(filtered),
                error=e,
            )

        with bind_routing_snapshot(routing_snapshot):
            return _implement_serial(
                filtered,
                args=args,
                handle=handle,
                corpus=corpus,
            )


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    if args.implement:
        return _run_implement_mode(args)

    try:
        filtered = _load_and_filter(args)
    except FileNotFoundError as e:
        logger.error("deepswe: dataset path missing: %s", e)
        return 2
    except DeepSWEInstanceError as e:
        logger.error("deepswe: dataset validation failed: %s", e)
        return 1

    explicit_filters = bool(
        args.task_id or args.repo or args.language
        or args.category or args.limit
    )
    if not filtered:
        if explicit_filters:
            logger.error(
                "deepswe: no tasks matched filters (task_id=%s, repo=%s, "
                "language=%s, category=%s, limit=%s)",
                args.task_id, args.repo, args.language, args.category,
                args.limit,
            )
            return 1
        logger.warning(
            "deepswe: dataset %s contains zero tasks", args.dataset,
        )

    if args.list_only:
        return _list_mode(filtered)
    if args.dry_run:
        return _dry_run_mode(filtered)
    logger.error("deepswe: one of --list / --dry-run / --implement required.")
    return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
