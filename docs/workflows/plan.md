<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `plan` — Derive and adjudicate an executable plan

Plan derives independent proposals from one promoted goal, evaluates their
complete DAGs through deterministic checks and separate Critic/Judge sessions,
and compares their evidence before publishing one executable DAG.

```bash
uv run crucible plan --spec /path/to/corpus --cwd /path/to/context-root \
  --planner-count 3 --enable-source-tools --budget-usd 10
```

When `project_context.submodule_path` is set, `--cwd` is the outer context root;
source tools and validators compose the declared submodule once. Scope paths in
every model-authored plan (a single-track Planner reply, each independent
draft, a proposed synthesis) are canonicalized against that resolved project
root, never the process working directory; the scope paths of a
`--review-candidate` file are not rewritten. Source access
is explicit and read-only. Planner source-call and payload-byte ceilings are
workflow-owned; under Architect each competing planner has its own ledger.

The default is three concurrent planners. Each receives the same goal and a
separate backend, tools, conversation, and debug directory. Source tools read
one frozen copy of the project's tracked and nonignored untracked files;
Corpus state, sibling proposals, instructions, secrets, and control files are
excluded by the existing source policy. Snapshot capture preserves current
source bytes and modes, including local edits, with limits of two MiB per
file, 128 MiB total, and 20,000 files. Read-only citations must match admitted
snapshot bytes and are independently checked against the original project.

Each draft receives one fixed-candidate adjudication. A malformed draft,
including one with a scope path that is empty after canonicalization, or a
deterministically invalid draft stays diagnostic; valid siblings can continue.
The separate comparison reviewer can choose an accepted candidate by exact
id/digest, abstain, or propose a full synthesis. A synthesis must pass fresh
Critic, Judge, and deterministic gates. The source Spec is unchanged; only the
publication owner advances it after checking the original source identity
under the Corpus lock. A source or concurrent Spec change blocks publication.

Parallel planning requires a positive finite total budget. It reserves 30%
for all concurrent drafts, 30% for all candidate reviews, 10% for comparison,
and 30% for fresh synthesis review. Unused shares are not additional spending
authority. Failed and discarded attempts count toward the same total. Provider
limits can be post-hoc: these are disjoint workflow allowances, not a provider
hard-stop guarantee. An overrun, missing pricing, or incomplete execution
evidence stops later calls and approval. Cancellation closes and joins leases
before a terminal is published. The configured route/model/effort is preserved.

A competition that ends without a plan reports why.
`plan_competition_inconclusive` is kept when a ruling ended the run: the
comparison reviewer selected nothing, or every draft that came back was
refused by the decoder, a deterministic gate, or its own reviewers. A Critic
`reject` is such a refusal even when that draft's Judge gave no verdict. The
status is also kept when the records do not prove that a lost call ended the
run, for example when every planner stopped on its turn limit or a content
rejection, or a draft's deterministic gate could not run. Otherwise the status
is the one single-track planning reports for the lost call:
`planner_infrastructure_failure` or `planner_protocol_failure` when no planner
returned a draft; `critic_infrastructure_failure`, `critic_protocol_failure`,
`judge_infrastructure_failure` or `judge_protocol_failure` when a draft
reviewer or the comparison reviewer gave no verdict while a draft had no
ruling against it; `budget_exhausted` when such a call stopped on its budget
instead; and `cancelled` when a cancel request arrived before the comparison
or before the review of a proposed synthesis. A lost draft is not retried, and
no plan is published in any of these cases.

These statuses name a lost call only when its backend reported complete usage
and pricing evidence. A lost call with incomplete usage, which the
OpenAI-compatible adapter returns for a connection or HTTP error, stays the
accounting terminal `budget_accounting_incomplete`, as it stays
`incomplete_accounting` with one planner.

The status is not always the one single-track planning reports for the same
events. A run in which every planner stopped on its turn limit or a content
rejection keeps `plan_competition_inconclusive`, where one planner ends on
`hard_fail_max_turns` or `hard_fail_content_rejected`. Lost planner calls
beside such a stop are named by the lost call, where one planner ends on that
stop. Lost planner calls beside a refused draft keep
`plan_competition_inconclusive`, where one planner reports whichever came
last. A planner that stopped on its budget beside drafts that were all refused
keeps `plan_competition_inconclusive` too, where one planner reports
`budget_exhausted`. A Critic `reject` followed by a lost Judge is a refusal
here and the lost Judge with one planner.

`--planner-count 1` selects the bounded single-track refinement loop and
permits zero or one pre-review deterministic correction. Planner conversations,
cooperative planner control, and diagnostic validation overrides require this
mode. The low-level injected-backend `run_plan` API remains single-candidate;
workflow orchestration owns concurrency. Explicit
`--review-candidate` mode parses one fixed candidate and runs Critic/Judge
without acquiring a Planner backend. A changed fixed candidate needs a new
explicit input. Required source references and exact citation identities remain
mandatory even when generic validation is deliberately skipped.

An accepted result commits the DAG, review/validation refs, and plan-contract
provenance together. Rejection, inconclusive coverage, validation veto, stale
source identity, or failed final TOCTOU checks cannot leave an executable
candidate. Review response repair is separate from semantic plan rounds.

Runner reference repair is Crucible policy, not an Assay rule. Every
candidate (a single-track Planner reply, each independent draft, a proposed
synthesis, a `--review-candidate` file) passes through it after any caller
transform and the language projection, before the deterministic gates. A
requirement reference that fails the exact source check, but is one root span
(intent, constraint or done criterion) with only whole backtick pairs or whole
double-quote pairs inside single-backtick code spans dropped, is replaced by
that span. The match must be unique across all root sources and must not reach
markup the parser does not interpret; a backslash, a changed word or letter
case, an addition, or a dropped quote outside a code span is never repaired.
Assay's exact check then runs unchanged on the result, so a reference that is
still not an excerpt fails as before. A candidate with nothing to repair is
unchanged and records nothing. Within Assay's `plan` a replacement hint still
does not make a reference valid; Assay offers the span and leaves applying it
to the consumer, and Crucible applies it for every run. Outside the benchmarks
this changes plain `plan` and `architect` runs: where a single-track Planner
was sent one paid hinted correction for such a slip, the reference is now
repaired and recorded without a correction call, and a fixed candidate or
competition draft with such a slip now reaches review instead of ending before
it.

## Options

`uv run crucible plan --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--backend-config` | Explicit closed routing YAML override; roles and discovery are defined by the workflow. |
| `--budget-usd` | USD ceiling; consult this workflow’s per-call or cumulative budget semantics. |
| `--critic-rubric` | Name of a bundled rubric (under crucible/rubrics/). |
| `--cwd` | Workspace root containing the Spec's optional project_context.submodule_path. Planner backends and source tools run from the resolved project root. Default: process cwd. |
| `--enable-planner-control` | Enable the run-scoped heartbeat and cooperative pause/steer/cancel checkpoint before each planner provider call. Off by default. |
| `--enable-source-tools` | Attach build_source_tools(ctx) — read_source / grep_symbol / find_callers — as an in-memory MCP server so the planner can ground its tier_dag against verified repo paths through a confined read-only MCP surface. Off by default to preserve the minimal no-tools planning shape. |
| `--judge-rubric` | Required independent judge rubric name (default: plan_judge). |
| `--max-turns` | Maximum conversational turns in the scope reported by this command’s --help. |
| `--max-validate-replan-attempts` | Allow 0 or 1 Planner-only deterministic correction in single-track mode (default: 1). Parallel drafts and fixed candidates use 0. Correction does not repeat the full Critic/Judge cycle. |
| `--no-validate-gate` | Skip generic deterministic candidate validation and TOCTOU rules, never read-only source identity checks. Default: validate each candidate before paid Critic/Judge review, then recheck once before publication. |
| `--planner-count` | Independent complete proposals, 1–8; default 3. Parallel generation requires a finite shared total budget. Fixed-candidate review defaults to 1 and rejects larger values. |
| `--planner-recovery-actor` | Auditable operator identity attached to a not-started recovery resolution. |
| `--planner-recovery-evidence` | SHA-256 digest of external evidence proving the exact pending operation was not accepted by the provider. |
| `--planner-recovery-operation` | Exact pending sha256 operation digest to resolve as not started. Requires the evidence and actor flags. |
| `--planner-session-id` | Enable an opt-in durable workflow-bound planner conversation under this explicit session name. The selected route must declare workflow_bound continuity. --max-turns and --budget-usd become cumulative ceilings for this planner session as well as their ordinary workflow limits. |
| `--planner-session-state-dir` | Durable planner-session store. Requires --planner-session-id. Default: <spec>/.crucible/planner-sessions. |
| `--replace-plan-digest` | With --review-candidate only, replace this exact existing sha256 TierDAG after independent adjudication. Rejection retains the old DAG; publication requires the exact reviewed base Spec. |
| `--review-candidate` | Review this explicit TierDAG JSON without acquiring or invoking plan_planner. The fixed candidate receives one deterministic gate and one independent Critic/Judge adjudication; a non-pass requires a new invocation with corrected bytes. |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. Normal Corpus runs retain manifest, saga, summary, result, and outcome
files; events, traces, and domain artifacts are conditional. A competition also
retains `plan_competition.json`, content-addressed physical call receipts and
prompts, every candidate and review, the comparison packet/decision, synthesis
gates, source identity, policy, and implementation digests. A draft's `raw_ref`
and the comparison response keep the model's text as written; candidate
artifacts, digests, reviews, the comparison packet, and the published DAG hold
the plan that was judged, with canonical scope paths. Losing drafts never
become canonical Spec versions. Each repaired candidate leaves one
`plan_reference_repairs` artifact: the candidate label, every substitution
(tier, slice and reference position, original, span, source id, offsets), the
candidate as it entered the repair (after any caller transform, the language
projection and, in a competition, canonical scope paths; recorded under
`raw_candidate_ref` as a `plan_candidates` artifact with its digest), and the
digest of the repaired candidate. A draft's text as the model wrote it is its
row's `raw_ref`. The label is for reading only (a call without one numbers its
candidates from `candidate_1`; an Architect validation repair re-plan labels
both its reply and its one correction `validation_repair_<n>`); the record's
ref identifies it. Every slipped reference counts, also one whose repair
duplicates another reference of the same slice; that duplicate is not removed
and stays in the published plan. `summary.json` counts the substitutions
under `reference_repairs`, also on a failure terminal;
`plan_competition.json` counts them per candidate
row (zero for a draft that was not reviewed, and for one whose review raised:
its repair is then only in `reference_repair_count` and the run summary), for
a synthesis, and in `reference_repair_count`. Source:
[workflows/plan.py](../../workflows/plan.py).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | `PlanOutcome.decision="accepted"`; the enabled validation gate passed and an executable DAG was persisted. |
| `1` | The accepted candidate failed the final deterministic TOCTOU recheck. |
| `2` | `PlanOutcome.decision="rejected"` or a handled setup failure. |
| `3` | `PlanOutcome.decision="inconclusive"`, including budget/round exhaustion, missing DAG, incomplete review coverage, or a Planner backend that returned no reply (`planner_infrastructure_failure`): by the end of the round budget with one planner, or when no independent draft came back with several. |
