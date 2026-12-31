<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# Crucible public API

Crucible exposes bounded workflows and explicit composition helpers for
solution building and its SWE-bench/DeepSWE adapters. Assay owns the shared
types and primitives. Private workflow helpers are implementation details.

## Inspect a direct handoff

Use the same trusted local Corpus as the [handoff command](workflows/handoff.md).
The caller must already have read access to the complete store and control
its directory layout. Keep that layout stable during inspection.

For a successful new capture of one slice, save the JSON summary outside
the checkout as `handoff.json`. Set the store path to the same directory
used for `--spec`. The reference comes from that capture’s target row.

```python
import json
from pathlib import Path
from crucible.workflows.handoff import read_handoff

summary = json.loads(Path("handoff.json").read_text(encoding="utf-8"))
recorded_target, = summary["targets"]
receipt = read_handoff(
    spec_dir=Path("corpus"),
    slice_id=recorded_target["slice"],
    implementation_ref=recorded_target["implementation_ref"],
)
print(json.dumps(receipt.to_mapping(), sort_keys=True))
```

`HandoffReceipt.to_mapping()` returns the same `crucible.handoff-receipt.v1`
object as `crucible handoff inspect`. Omit the pin to inspect the latest
attached implementation for that slice. The reader refuses a different
pin, a newer ineligible record or inconsistent evidence with
`HandoffReceiptError`. It never searches backwards for a passing record.
A failed attempt that stopped before attachment leaves the old record
current. Inspection does not examine the checkout.

Version 1 covers direct, nonempty handoffs with resume identity and
verification evidence. It excludes child gates, conditional absence and
authoring finalization. A `passed` receipt means the recorded requirement
passed, which may be a build alone. A `waived` or `unavailable` result
carries no successful verification. The CLI exits 0 for a pass, 1 for
either diagnostic outcome and 2 for a refused request. A receipt grants
no authority to land a patch.

## Submit a pinned handoff

Use `submit_handoff` from a dedicated, authorized local process. Save the
[strict preview](workflows/handoff.md#submit-a-pinned-handoff) JSON outside
the checkout as `preview.json`. Keep the same paths, slice, request ID and
preview for any retry, including a retry from the CLI.

```python
import json
import os
from pathlib import Path
from crucible.workflows.handoff import submit_handoff

target, = json.loads(Path("preview.json").read_text(encoding="utf-8"))["targets"]
receipt = submit_handoff(
    spec_dir=Path("/path/to/corpus"),
    cwd=Path("/path/to/repository"),
    slice_id=target["slice"],
    request_id=os.environ["REQUEST_ID"],
    expected_spec_ref=target["spec_ref"],
    candidate_ref=target["candidate_ref"],
)
print(json.dumps(receipt.to_mapping(), sort_keys=True))
```

Success returns a `HandoffReceipt` for the verified patch. The configured
requirement may be a build alone. The same module exports `RequestConflict`
for invalid or conflicting inputs and `RequestUncertain` when completion
cannot be established. Either requires inspection before another attempt.
An unresolved reservation blocks redispatch even after a process restart.

## Commands and reusable composition

`crucible <workflow> [args]` and `python -m crucible.workflows <workflow> [args]`
share the filesystem dispatcher. `crucible --list` lists commands. Each public
workflow exports `main(argv: list[str] | None) -> int`.

The public composition functions have different workspace contracts.

| Function | Workspace | Execution |
| --- | --- | --- |
| [`run_plan`](../workflows/plan.py) | `cwd` is optional. Supply the root used to construct the backend and source tools for source capture, path normalization and revalidation. | One generated or supplied candidate |
| [`run_tier`](../workflows/tier.py) | Requires `cwd`. Can use a detached worktree. | One tier with its configured gates |
| [`run_architect`](../workflows/architect.py) | Requires `cwd`. In worktree mode all dispatched tiers share one checkout. | Plan reuse or planning, validation and tier execution |

Use explicit roots for concurrent callers. Pass the same frozen routing,
budget, policy, parent operation and source identity through a composite
run. A worktree separates checkout changes. It does not isolate a process
from the host or force a restart.

`plan` CLI generation and `run_architect(planner_count=3, ...)` use
three concurrent independent complete proposals by default. Supply an explicit
positive finite total `budget_usd` when planning is needed. The budget covers
all draft calls, adversarial evaluations, comparison, draft corrections, any
synthesis review and any plan revision with its review.
`max_draft_corrections` (0 or 1, default 1) is the one guarded correction a
competing draft that fails only deterministic checks may get.
The internal competition helper also takes `max_plan_revisions` (0 or 1, default 1): one
revision of a plan the reviewers sent back, with a whole fresh review, when the
competition would otherwise end with no plan; `run_architect` passes the
default.
`planner_count=1` selects the single-track refinement loop. SWE-bench and
DeepSWE also default to three planners, with an explicit count of one available
for diagnostics. Reusing a current accepted DAG does not launch a competition.
Ordinary solution workflows also support exact digest reacceptance without
planning calls; typed benchmark policy does not admit that override.

Suite adapters pass a frozen `planning_policy` to `run_architect` while keeping
`budget_usd` equal to the whole task allowance. Competition receives at most
40% of that allowance, bounded further by remaining funds and any development
ledger. The whole task allowance and configured reserves remain unchanged.
Count, share, execution fingerprint, and planning recipe bind the accepted terminal
and DAG. A matching stamp permits normal model-free plan reuse. A mismatched
retained plan triggers fresh planning, and `replan=True` explicitly requests
a fresh plan. Completed checkpoint conflicts retain the suite's explicit
rerun rules.

Each active benchmark task can make three concurrent draft requests even when
task/cell scheduling concurrency is one. Planner source-call and result-byte
limits apply to each competing planner separately. A single-track override
does not establish evidence for the three-planner recipe.

The same holds outside the benchmarks. In any `run_architect` or
`crucible architect` run with more than one planner, `planner_tool_call_limit`
and `planner_tool_result_bytes` apply to each draft in its own ledger, so the
run can dispatch up to the planner count times each limit. Each draft's result
bytes are capped at 245,760 (its 262,144-byte context minus the 16 KiB
tool-control allowance); a smaller request is kept, the same cap applies to the
run's own (parent) ledger, and when a request was capped the configured
`planner_tool_budget` event records the request and `clamped_by`. With more
than one planner, that event's top-level counters describe the parent ledger,
which drafts do not use; the drafts' spend is in `planner_ledgers` and
`planner_ledger_sum`.

The injected-backend `run_plan` entrypoint remains a single-candidate primitive.
It can generate with `planner_backend` or adjudicate `candidate_dag` without a
Planner call. Competition orchestration stages alternatives and owns final
selection; only the publication owner advances the canonical Spec. A synthesized
candidate receives fresh Critic/Judge review and deterministic validation.

Use the [workflow index](workflows/README.md) for command references and
source-linked signatures. The runtime's typed return and terminal evidence
carry outcome authority; a generated summary alone does not.

## Read-only and isolated-writer fan-out

[orchestration.py](../orchestration.py) exports the supported fan-out facade:

- `OrchestrationPolicy`, `ReadOnlyChildRequest`, `ReadOnlyChildOutcome`,
  `ReadOnlyFanoutResult`, and `run_read_only_fanout` support bounded independent
  source-reading children. Every child owns a backend, context, ToolSet, source
  authority, and cancellation state. Results are joined before consumption.
- `WriterLanePolicy`, `WriterLaneRequest`, `WriterLaneOutcome`,
  `WriterFanoutResult`, `IntegrationGateResult`, and
  `run_isolated_writer_fanout` support independent mutation lanes and validated
  patch integration. The scheduler does not itself land the owning solution.
- Cleanup, isolation, scheduling, and integration-conflict exceptions preserve
  failure detail. A failed cleanup cannot be reported as successful isolation.

Architect's opt-in read-only orchestration and Tier's programmatic
`writer_frontier` use these contracts. Writer requests bind exact directive
scope and a clean base. Each lane uses an independent checkout and journal;
integration follows declared order. Incompatible breach/review/smoke/worktree
or skipped-verification combinations reject before mutation. Consult the
[Tier reference](workflows/tier.md) and current dataclass signatures before
constructing a writer request.

## Backend routing

[backends/config.py](../backends/config.py) provides `RoleConfig`,
`BackendRouting`, `DEFAULT_ROUTING`, `load_routing`, `resolve_for_role`, and
routing fingerprints. The closed routing schema is
`crucible.backend-routing.v1`. Discovery uses explicit path, environment path,
Spec-local file, workspace file, then defaults. Unknown roles and fields fail.
`bind_routing_snapshot` carries one resolved route through nested workflows.

[backends/roles.py](../backends/roles.py) defines role identities and capability
ceilings. [backends/capabilities.py](../backends/capabilities.py) distinguishes
text, read-only, and workspace-write authority.
[backends/features.py](../backends/features.py) validates a concrete route's
feature requirements and enforcement strength before transport. An explicit
diagnostic admission retains its limitations and cannot support promotion.

Adapters expose `attach_toolset` and typed invocation results. Codex supports
its configured app-server or isolated official-SDK transport. Claude uses its
Agent SDK or direct Messages transport according to the route. Dedicated DeepSeek and Kimi adapters use independently
locked workers. OpenAI-compatible routes cover explicit hosted or local
endpoints. Switching transports or SDKs changes provenance; it is never an
automatic fallback.

Suite [profile catalogs](../products/swebench/backend_profile_catalog.yaml)
record exact route identities. Use the corresponding
[DeepSWE catalog](../products/deepswe/backend_profile_catalog.yaml) for that
suite. The diagnostic DeepSeek construction template is bound by
[backend_config_bind_deepseek](workflows/backend_config_bind_deepseek.md).
Keep all credential values out of route receipts and run identities.

## Rubrics and rules

`crucible.rubrics.load(name)` loads prompts with their executable contract.
`available(include_dormant=False)`, `contract`, `lint_contracts`, and
`validate_verdict_contract` expose the inventory and validation boundary.
Direct YAML loading omits that shared boundary. Reviews emit
`assay.review.v2`; only a typed pass approves.

`crucible.rules.available()` lists deterministic rules. Pure rules accept a
Spec; context-aware rules also require an explicit `RuleContext`. Match rule
arity to registration and fail setup when required context is unavailable.

## Tools, runners, and policy

ToolSets carry explicit capability classification, dispatch accounting, and
scope. Compose source, write, and build tools through their factories
or [profiles](../tools/profiles.py). Backend-private MCP and function-calling
transports expose only attached tools. Directives own writable paths.

`common.runners` defines runner contexts and normalized build/test/verify
results. Configured runner modules use the Assay JSON subprocess contract.
A runner outside the `crucible.` namespace starts in Python safe-path mode,
and the empty and relative `PYTHONPATH` entries of its environment are
removed, because Python resolves them against the working directory. Neither
the launch nor such an entry adds the gated workspace (the working directory)
to the import path, so the module must be importable from the environment
(installed, or under an absolute `PYTHONPATH` entry). These import rules do not remove credentials or block network access.
Treat project commands and runner modules as trusted unless an external
execution boundary restricts them.
Deterministic workflow code owns gate execution, timeout, and settlement.
An optional Tier smoke benchmark requires an explicit runner and explicit
`metric_directions`; unknown metric direction is a configuration error.

[common/policies.py](../common/policies.py) provides typed breach/review policy.
Product policy instances live next to each suite's `spec_synthesis.py`.
The two product adapters own dataset semantics, isolated task execution,
candidate rules, verifiers, predictions/reward, and exact resume identities.

See [architecture](ARCHITECTURE.md) for durable authority and mutation safety.
