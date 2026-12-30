<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `architect` — Build a complete solution

Architect establishes or reuses an accepted plan, validates its authority,
and executes tiers in topological order through the shared Tier workflow.
Architect tracks its child workflows and cumulative spending. A budget
limits further dispatch. An adapter may report an overrun after a call.

```bash
uv run crucible architect --spec /path/to/corpus --cwd /path/to/repository \
  --planner-count 3 --include-breach --include-review --budget-usd 20
```

By default, Tier runs the build and verification required by each directive.
A build-only directive does not require a test run. Breach and review follow
the selected policy and options. Directly reused plans must retain
current source and plan-contract provenance. `--replan` authorizes replacement.
For ordinary solutions, `--reaccept-plan-digest` instead binds an exact retained
DAG and reruns current deterministic checks. These options are mutually exclusive.

Fresh general solution planning defaults to three independent concurrent
proposals, adversarial evaluation, and a hash-bound comparison. The comparison
may select an accepted whole plan or propose a full synthesis; a synthesis
requires fresh review and deterministic validation. See [Plan](plan.md) for
snapshot isolation, evidence, limits, reserved budget shares and the one
guarded correction a draft that fails only deterministic checks may get
(`--max-draft-corrections`, 0 or 1, default 1; single-track planning keeps its
own correction). When the reviewers sent every plan back, the planner route
revises a sent-back plan once and the revised plan gets a whole fresh review
(see [Plan](plan.md)); Architect has no option for it. All discarded
attempts and comparison calls consume the same Architect budget as subsequent
implementation. A positive finite budget is required when multiple planners
actually run; retained-plan reuse and ordinary solution exact reacceptance do
not launch planners.

`--planner-count 1` uses the bounded single-track loop. SWE-bench and DeepSWE
also default to three planners, sharing at most 40% of each task's unchanged
total budget for the complete planning competition. Their explicit count-one
override is available for diagnostics. Benchmark planning stamps bind the
accepted terminal, DAG, count, budget share, execution identity, and source
recipe. A matching stamp permits normal plan reuse without planning calls;
a mismatch requires fresh planning. Typed benchmark policy rejects exact digest
reacceptance, and `replan=True` requests a fresh benchmark plan.
A competition published under an admitted recovered server error (its report's
`server_error_publication` block names the policy, the counts and the worst
case) is stamped like a complete one only after the binder decodes every
stored call record again and finds each complete or covered by that exact
policy with its trace replayed against the price row, with the block's counts
and worst case equal to that recount; any other incomplete report is refused.
Planning applies the runner reference repair described in [Plan](plan.md) to
every candidate, single-track or competing: a requirement reference that only
lost whole backtick pairs or whole code-span double-quote pairs, at one unique
root span, is replaced by that span before the unchanged exact check. This is
Crucible runner policy; it replaces the one paid hinted correction a
single-track Planner received for such a slip, and lets such a competition
draft reach review. Each repair is a `plan_reference_repairs` artifact. The
Architect `summary.json` counts the repairs of every planning call of the run
(single-track, competition and validation repair re-plans, labelled
`validation_repair_<n>`; one such label can cover both the re-plan's reply and
its one correction) under `reference_repairs`, on every terminal the run
writes itself. A run that ends in an uncaught exception gets the generic failed
summary instead, without a top-level `reference_repairs`: the count is then
inside its `partial_summary` only when planning had already written a summary,
and otherwise only in the `plan_reference_repairs` artifacts and
`plan_competition.json`. A competition's `plan_competition.json` also counts
them per candidate. Where the markup-only repair gives none, a reference whose
quote characters alone were substituted is repaired to its one root span the
same way; such a repair is a `plan_quote_class_reference_repairs` artifact and
is counted apart, under `quote_class_reference_repairs` beside
`reference_repairs`, with the requirement-reference findings no rule mapped
on forced draft replies, corrections and revisions under
`unmapped_reference_findings` (see [Plan](plan.md)).

## Planner source limits

Enable `--enable-source-tools` and supply both `--planner-tool-call-limit`
and `--planner-tool-result-bytes` to enforce these limits and detect repeated
reads. Source tools alone do not enable the ledger.

With multiple planners, each draft gets a separate ledger. Three planners
can spend three times the per-draft allowance. Each draft and the parent
ledger use the smaller of the requested byte limit and 245,760 bytes,
leaving 16 KiB of the 262,144-byte context for tool control. The terminal
`planner_tool_budget` event reports the parent counters at the top level
and the draft counters in `planner_ledgers` and `planner_ledger_sum`.

A read counts as a repeat when its tool name, sorted JSON arguments and
full result match one of the previous four admitted reads. After four
consecutive repeats, any request in that window is denied before dispatch.
For one unchanged request, the fifth successful read reaches that threshold
and the sixth is denied. An exhausted byte allowance takes precedence over
the repeat warning. A new page can proceed within the remaining limits.
New evidence resets the streak and preserves all charges. Shared children
and corrections use the same ledger. Each ledger reports
`consecutive_repeated_reads` and `denied_repeated_reads`.

## Execution and resume

Programmatic `run_architect(..., cwd=...)` requires an explicit repository root.
Its separate opt-in read-only analysis fan-out joins reports into one planner
and therefore requires `planner_count=1`; it does not produce competing complete plans.
Diagnostic cost pilots likewise require explicit single-track planning.
The fan-out's discovery budgets cover all its children. Shared-checkout writes
remain serialized; separate
`worktree=True` invocations isolate concurrent solutions.

Stopping before the last tier with `--stop-after-tier` produces a partial
checkpoint. Reaching the last tier still allows completion. A failed child
stops the walk. A retryable terminal permits a fresh attempt after settlement.

Resume checks the attached implementation, matching scope and required
evidence. A no-change result can qualify only for a directive with no write
scope or a Handoff that explicitly allowed an empty result. An autonomous
attempt that made no changes to a writable slice remains incomplete.

## Options

`uv run crucible architect --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--backend-config` | Explicit closed routing YAML override; roles and discovery are defined by the workflow. |
| `--backend-limit-deadline-seconds` | Finite positive monotonic deadline for each provider invocation; pair with limit mode. |
| `--backend-limit-mode` | Explicit strict or diagnostic provider-limit admission; pair with the invocation deadline. |
| `--breach-tests` | Override the breach test file path (forwarded to run_tier when --include-breach). |
| `--budget-usd` | USD ceiling; consult this workflow’s per-call or cumulative budget semantics. |
| `--build-retries` | On a failed build or verification, let each tier re-invoke its implementer with failure feedback up to this many times. 0 disables retries. Forwarded unchanged to every run_tier dispatch. Default: 2. |
| `--build-timeout-s` | Per-slice build-phase subprocess timeout in seconds (forwarded to run_tier → _build_verify). Default matches DEFAULT_BUILD_TIMEOUT_S (60 min). Raise for large builds — e.g. --build-timeout-s 7200. |
| `--critic-rubric` | Critic rubric. See parser help for accepted values and defaults. |
| `--cwd` | Working directory for build/verify subprocesses (default: process cwd). Must be the target repo root. |
| `--diagnostic-cost-policy` | Explicit diagnostic-only conservative cost interval policy; results remain non-promotable. |
| `--enable-source-tools` | Attach path-confined build_source_tools(ctx) to the planner backend while leaving SDK-native built-ins disabled. Default: off (the planner sees only the spec + critic feedback). Enable when planning must ground files_in_scope, paths, and symbols in the checkout. Cost: additional planner-side read passes. |
| `--implementer-read-call-limit` | Maximum consecutive source-tool reads per implementer call without a successful write (default: 96). Forwarded to every tier; writes reset the counter. |
| `--include-breach` | Run the multi-round Breaker / Defender / Judge loop against each tier's union diff after build+verify. Overrides an authored spec policy; when no policy is authored, breach remains off. |
| `--include-review` | Run the per-tier rubric pass (diff_scope + spec_clarity + tier_completeness) after breach. Off by default; programmatic callers opt in when their cascade contract requires review. |
| `--judge-rubric` | Judge rubric. See parser help for accepted values and defaults. |
| `--max-breach-rounds` | Override max Breaker/Defender/Judge cycles per tier. |
| `--max-concurrent-slices` | Requested model concurrency. Mutations sharing one checkout are always staged serially under exclusive transactions; parallelism is only safe across distinct checkout roots. |
| `--max-draft-corrections` | With more than one planner: one guarded correction (1, the default) or none (0) for each draft that fails only deterministic checks. Single-track planning keeps its own one correction. |
| `--max-turns` | Maximum conversational turns in the scope reported by this command’s --help. |
| `--no-reap` | Skill-internal postmortem opt-out: skip exact mutation-journal recovery and lifecycle-ordered retained-state reconciliation at each tier's startup. Default behavior restores dead journals first, then atomically reconciles eligible retained failed state. Forward only when an operator must preserve the crashed intermediate state. |
| `--persistence-veto-threshold` | Override how many surviving rounds halt the tier. |
| `--planner-count` | Independent concurrent complete proposals, 1–8; default 3. One finite planning/build budget covers drafting, adversarial review, comparison, synthesis gates, plan revisions, and execution. Reuse and exact reacceptance make no draft calls. |
| `--planner-tool-call-limit` | Hard workflow-owned ceiling on planner source-tool dispatches, per planner: each competing draft has its own ledger. Must be paired with --planner-tool-result-bytes. |
| `--planner-tool-result-bytes` | Hard cumulative UTF-8 ceiling on successful planner tool payload bytes per planner (workflow control/error annotations excluded). With more than one planner, each draft's ceiling is clamped so it plus the 16 KiB tool-control allowance fits the draft's 262,144-byte context (245,760). Must be paired with --planner-tool-call-limit. |
| `--reaccept-plan-digest` | For ordinary solutions, explicitly reaccept the retained DAG only when its canonical digest exactly matches this value. No planning models are called; current deterministic validation and v3 provenance binding remain mandatory. Rejected with typed benchmark planning policy. |
| `--replan` | Force re-planning even when the spec already carries an accepted tier_dag. Reuse is allowed only when its root/planner/reviewer provenance fingerprint still matches; stale plans fail closed until --replan explicitly authorizes replacement. |
| `--replan-on-validate-fail` | Allow bounded repair of a reused plan after validation fails. Fresh plans and exact reacceptance cannot enter this repair path. |
| `--restart` | Disable automatic reuse of landed tiers and prior slice implementations. Plan replacement is a separate decision. |
| `--skip-build-verify` | Skip the build+verify subprocess wrapping per slice. By default, every assay.implement result is fed to _build_verify.build_and_verify(...) and the Implementation.classification is overwritten with the richer outcome (success / build_failed / verify_failed / partial / runner_missing). |
| `--skip-validate` | Skip generic rules where permitted. Read-only source identity checks still apply. New multi-planner competitions and exact reacceptance reject this flag. |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |
| `--stop-after-tier` | Stop after the given tier index (0-based, topo order). |
| `--verify-timeout-s` | Per-slice verify-phase subprocess timeout in seconds (forwarded to run_tier → _build_verify). Default matches DEFAULT_VERIFY_TIMEOUT_S (60 min). Raise for large test suites — e.g. --verify-timeout-s 14400. |
| `--worktree` | Start a fresh Git worktree from HEAD for tier execution. All tiers share it. Cleanup can fail or retain a worktree with an active mutation journal. |

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. Normal Corpus runs retain manifest, saga, summary, result, and outcome
files; events, traces, and domain artifacts are conditional. Source:
[workflows/architect.py](../../workflows/architect.py).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | All tiers completed, or a requested `--stop-after-tier` checkpoint produced explicit `partial_stopped` status. |
| `1` | A tier, orchestration or checkpoint failed, the budget ran out, accounting blocked completion, a required attack remained unobserved (`pending_attack_unobserved`) or a required attack phase was missing (`tiers_not_attacked`). |
| `2` | Setup failed, a retained plan was stale, planning was rejected or inconclusive without budget exhaustion, or pre-implementation validation failed for a non-budget reason. |

An exit-1 summary may report `retryable_tier_failure` when every failed child
Tier supplied an immutable `retryable_failure` terminal. This is retry
classification only: Architect has already stopped and has not promoted a
partial topological result.

In the same way an exit-1 summary reports `cancelled` when every failed child
Tier was cancelled, and `inconclusive_tier_failure` when every failed child
Tier ended without a ruling on its work (an inconclusive, retryable, or
cancelled terminal, for example `slice_inconclusive`, `breach_inconclusive`,
or `review_inconclusive`). One judged, contract-error, or untyped Tier keeps
`partial_failed`; incomplete accounting and budget exhaustion are reported
first. Neither status continues the walk, retries a Tier, or promotes a
partial result.

When the breach policy requires attack authority, Architect gives every
tier the attack deferral ledger `<spec>/attack_deferrals/ledger.v1.json`
(see [tier.md](tier.md) and [breach.md](breach.md)); the file exists only once
a tier defers an attack. Before each dispatch Architect drops the records the
tier itself raised earlier, resets records it had observed to `pending`, and
passes it the pending records owed to it under the current TierDAG digest.
A tier that does not land resets the records it had observed to `pending`
(`destination_not_landed`). A skipped (already landed) destination of a
pending record marks it `unobserved`; records under another TierDAG digest
become `unobserved` (`tier_dag_changed`); two owed records with one attack id
both become `unobserved`; `--restart` empties the ledger. An unreadable
ledger dispatches no tier. While any record is not `observed`, a walk that
would otherwise complete ends `pending_attack_unobserved` (exit `1`); a tier
failure keeps its own status. The summary lists `attack_deferrals` (ids,
tiers, status, reason kinds and the bound requirements by sha256) only when
there are any.

A tier whose summary records `attack_phase: not_attacked` (its attack phase
had no ruling only because the Breaker reply and its re-ask were cut at the
output limit with no visible text; see [tier.md](tier.md)) gets
`attack_phase: not_attacked` in its tier result whatever its own outcome. The
run summary then lists `unattacked_tiers` (tier ids in walk order) and
`unattacked_tier_count`, the exit code is `1` (also under
`--stop-after-tier`), and a walk that would otherwise complete ends
`tiers_not_attacked` (class `permanent_failure`), never `complete`; every
status listed above keeps precedence. Such a run is never a pass and is its
own class of result, never pooled with attacked runs. A run without such a
tier writes none of these keys. A tier skipped as already landed on a resumed
walk carries no child summary, so its mark is not read. A tier marked because
every admitted attack of its round was skipped for safety (cause
`all_admitted_safety_exempt`) also gets `not_attacked_cause` and, read from
the summary that carried the mark, `safety_exempt_not_attacked_count` and
`safety_exempt_not_attacked_severities` in its tier result; the run summary
then adds their totals and `unattacked_tier_causes` (tier id to cause, for
every unattacked tier). A run without such a tier writes none of these keys.

A call whose only accounting gap is a recovered server error, booked at its
pre-send upper bound when a development budget ledger replays the call (see
the [benchmark guide](../BENCHMARKS.md)), does not end the walk as incomplete
accounting: its worst case is charged against the remaining budget and the walk
goes on. The summary keeps raw `accounting_debt` true beside a
`server_error_cost_bound` block with the range and the count of lost attempts.
A tier's implementer call ended by its wall with one request in flight, whose
call-wall bound the run's development budget ledger admitted (only the
cascade's ledger admits it, and planning never does), is explained the same
way and reported apart, in a `call_wall_cost_bound` block whose upper end
counts every admitted bound, with the count of unanswered requests.
The run-wide record rollup skips verdicts that made no model call (deterministic
validation verdicts with no backend, tokens, cost or pricing evidence), so they
are neither attributed nor taken for an unexplained gap.

A validation-repair re-plan that nobody ruled on keeps its own typed status
under exit `2` (for example `planner_infrastructure_failure` when the Planner
backend was lost) instead of `replan_validate_failed`. Planning reports the
same status when no Planner backend returned a reply: by the end of the round
budget with one planner, when no independent draft came back with several. It
reports `critic_`/`judge_infrastructure_failure` or
`critic_`/`judge_protocol_failure` when a draft reviewer or the comparison
reviewer gave no verdict while a candidate had no ruling against it (also when
that draft was left out of the comparison and the comparison over the other
drafts, and any revision, produced no plan); `outcome.json` files these as
`inconclusive`. When such a call stopped on its budget instead, the status is
`budget_exhausted` under exit `1`. A draft whose Critic or Judge gave no
ruling is left out of the comparison and the others are compared, so a plan
can be published beside it on its own complete reviews.
`plan_competition_inconclusive` under exit `2` is kept when a ruling ended the
run (the comparison selected nothing and every left-out draft had a ruling
against it, or every candidate was refused, after any revision) and when
the records do not prove that a lost call ended it, for example when every
planner stopped on its turn limit or a content rejection, or a draft's
deterministic gate could not run. A planner that stopped on its budget does
not change this while every draft that came back was refused: that run stays
under exit `2`. A lost call that reported incomplete usage stays an accounting
terminal at every planner count; the [plan reference](plan.md) lists the cases
that still differ from one planner.
