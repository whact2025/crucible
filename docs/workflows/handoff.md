<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `handoff` — Record interactive implementation

Handoff captures work completed outside the autonomous pipeline against an
accepted slice, tier, or Spec. Preview exactly what will be captured:

```bash
uv run crucible handoff --spec /path/to/corpus --slice slice-id \
  --cwd /path/to/repository --dry-run
```

Then execute the authorized capture with build/verify and any requested gates:

```bash
uv run crucible handoff --spec /path/to/corpus --slice slice-id \
  --cwd /path/to/repository --with-breach --with-review
```

The captured diff is directive-scoped. Verification is enabled by default.
`--operator` and `--note` attribute the work. `--land` records landing only when
all targets satisfy required verification and any requested gates. Empty captures
fail unless `--allow-empty` explicitly permits a no-change record. Chained gate
budgets apply independently to each child, so account for their total before
execution.

`--skip-verify` allows diagnostic capture. Combining it with `--land` keeps the
records and blocks landing, even for previously recorded targets. After a
successful capture, this combination exits 1 and lists the affected slices in
`verification_landing_blockers`. Rerun with `--land` and omit `--skip-verify`
to verify the candidate and request landing.

The summary reports each Implementation and its `diff_ref`; subsequent Breach
or Review can consume that exact artifact. Failed targets remain pending.
Scope capture, journal recovery, and cleanup must complete before publication.
A working-tree delta Git cannot capture ends the run as `setup_error` before
anything is recorded for that target. The out-of-scope report captures the
whole tree, so an uncapturable entry outside the slice scope also stops the
run. Targets recorded earlier in the same run keep their records; follow-on
gates and landing do not run. The `--land` re-check differs: a recorded
candidate Git can no longer capture blocks landing (exit 1), and its target
row names the capture error. A scoped capture that lists a directory (an
untracked nested repository) fails the target, because the diff cannot carry
its content.

## Check one slice in a trusted checkout

By default, Handoff reports unrelated edits and omits them from the captured
patch. Use `--strict-scope` to reject them before running project checks.

```bash
uv run crucible handoff --spec /path/to/corpus --slice slice-id \
  --cwd /path/to/repository --strict-scope
```

The nonempty patch must cover every Git-visible change, including staged,
unstaged and nonignored untracked paths and both ends of a rename. Changed
symlinks, hard links and submodules are unsupported. Handoff runs fresh
build and verification checks even for a previously recorded patch, then
checks the full change again before attaching the Implementation. A scope
refusal or missing runner exits 1. The summary includes `strict_scope` and
lists any paths outside the directive in `out_of_scope_changes`.

Use `--dry-run` to preview scope without running the checks. Strict capture
requires a single ordinary slice with a write scope. It excludes empty
captures, conditional absence, authoring finalization, skipped verification,
child gates and landing. Project commands run in the checkout. Use trusted
projects only. Ignored untracked files remain outside this check.

## Options

`uv run crucible handoff --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--all` | hand-complete every pending slice in the spec |
| `--allow-empty` | record an empty-diff target as soft_fail_no_changes instead of failing |
| `--backend-config` | Explicit closed routing YAML override; roles and discovery are defined by the workflow. |
| `--budget-usd` | USD ceiling; consult this workflow’s per-call or cumulative budget semantics. |
| `--conditional-absence-decision-slice` | accepted dependency slice that owns the selector artifact |
| `--conditional-absence-equals` | expected selector value encoded as a JSON scalar |
| `--conditional-absence-json-pointer` | strict RFC 6901 pointer selecting the deciding scalar |
| `--conditional-absence-selected-slice` | accepted sibling slice selected by the decision |
| `--conditional-absence-selector` | repository-relative JSON decision artifact proving this slice is unselected |
| `--cwd` | repo root the work was done in (default: process cwd) |
| `--dry-run` | preview the capture per slice; write nothing to the corpus |
| `--land` | stamp LifecycleEvent(kind='landed') when all targets pass verification and requested gates |
| `--note` | free-text completion note |
| `--operator` | who/what produced the work (recorded in the transcript note) |
| `--redo` | re-record slices that already have a completed Implementation |
| `--review-rubric` | rubric for --with-review (default: diff_scope) |
| `--skip-verify` | skip the build/verify gate (record capture only) |
| `--slice` | hand-complete one slice id |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |
| `--strict-scope` | require one slice to cover the full Git-visible change and run fresh checks |
| `--tier` | hand-complete every slice in one tier id |
| `--with-breach` | after recording, run the breach gate (Breaker→Defender→Judge) on each recorded diff — LLM-backed; uses --budget-usd/--backend-config |
| `--with-review` | after recording, run the review gate on each recorded diff — LLM-backed; rubric via --review-rubric |

## Inspect a recorded handoff

A second local client can retrieve the latest direct capture for a slice.
Use the `implementation_ref` from its summary to require the same record.

```bash
uv run crucible handoff inspect --spec /path/to/corpus --slice slice-id \
  --implementation-ref "$IMPLEMENTATION_REF"
```

This command reads an existing trusted Corpus. It starts no workflow and
does not examine the current workspace. The JSON receipt identifies the
Spec version and digest, tier, slice, implementation, patch and verification
evidence. Exit 0 means the recorded deterministic check passed. Exit 1
means verification was waived or unavailable. Neither outcome approves
landing. Exit 2 means the request is invalid or the evidence cannot be
established. A newer attached implementation supersedes an earlier pass.

A failed attempt that stopped before recording its result leaves the last
attached capture in place. A receipt covers only its recorded scoped patch.
It cannot establish that the latest attempt succeeded or that the rest of
the workspace is clean. Supply the reference from the successful capture
you intend to inspect.

Version 1 covers direct edits. Conditional absence, finalization, child
gates, tier records and empty changes need their full workflow evidence.

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. Normal Corpus runs retain manifest, saga, summary, result, and outcome
files; events, traces, and domain artifacts are conditional. Source:
[workflows/handoff.py](../../workflows/handoff.py).

## Exit codes

| rc | Meaning |
|----|---------|
| 0  | all targets recorded or reused and any requested landing succeeded, or a `--dry-run` preview succeeded |
| 1  | a target failed (empty diff without `--allow-empty`, a directory entry in the scoped capture, verification failure, or optional-gate/accounting failure) or landing was blocked by `--skip-verify`, missing evidence, or a changed candidate |
| 2  | missing Spec, unknown/missing target, Spec without a `tier_dag`, mutation-recovery setup failure, or a working-tree delta Git could not capture before recording |
