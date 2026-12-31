<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `handoff` — Record interactive implementation

Handoff records work completed outside the autonomous pipeline. Select
one `--slice`, one `--tier` or `--all` from the current Spec's tier plan.
Start with a preview in a trusted checkout.

```bash
uv run crucible handoff --spec /path/to/corpus --slice slice-id \
  --cwd /path/to/repository --dry-run
```

A preview creates a run and saves its summary and result. It checks for
retained mutation journals and refuses to proceed when recovery is required.
It skips recovery, verification, child gates, Implementation attachment and
landing. Inspect `targets` and `out_of_scope_changes`. An actual capture reads
the workspace again and may recover journals first.

To record the edit and run the configured deterministic checks, omit
`--dry-run`. Use `--operator` and `--note` for attribution.

```bash
uv run crucible handoff --spec /path/to/corpus --slice slice-id \
  --cwd /path/to/repository
```

## Read the result

A successful capture can still lack verification. Check the target's
`action`, `verify` and evidence references alongside the overall `status`.

- A newly recorded target includes `implementation_ref` and `diff_ref`.
  An eligible prior result can produce a `skipped` row with only a reason
  and target IDs. Use `--redo` to request fresh capture.
- A missing runner fails an explicit `tests` or `bench` request, strict
  capture or Spec-bound authoring finalization. An ordinary `build_only`
  capture can still record `runner_missing` with unavailable evidence.
- An empty patch requires `--allow-empty`. A verification-only slice takes no
  ambient changes and still runs its configured check by default. A no-change
  record has classification `soft_fail_no_changes` after successful checks.
  A slice without a write scope cannot establish landing through Handoff.

## Child gates and landing

`--with-breach` and `--with-review` request model-backed child workflows.
Authorize their costs first. Each invocation gets the supplied
`--budget-usd` independently. `--skip-verify` waives deterministic checks
and still permits these child calls. Breach skips an empty patch.

For a new capture with child gates, `implementation_ref` identifies the
provisional record. A Breach repair can update `diff_ref` and add a
`post_breach_implementation_ref`. Check `terminal_implementation_ref`,
`gate_ledger_ref` and the gate decisions before reporting success. Missing
terminal evidence leaves the result unresolved.

`--land` requests a Corpus lifecycle event for the selected work. Check
`landed` in the summary. The command does not merge a Git branch. Landing
requires current candidate evidence, verification and any requested gates.
Even on reuse, `--skip-verify --land` blocks landing. After an otherwise
successful capture the command exits 1 and lists affected slices in
`verification_landing_blockers`. Resolve missing checks and rerun without
the waiver, including all gates required for the decision.

## Capture failures

An uncapturable scoped delta ends the run as `setup_error`. By default the
initial out-of-scope report also captures the whole tree, so an uncapturable
entry outside the scope can stop the run. Earlier attached records survive
a later capture error. A directory entry such as an untracked nested repository
fails the target. At landing, a changed or unreadable candidate blocks the
event. Check `candidate_landing_blockers` and the affected rows.

## Check one slice in a trusted checkout

Default capture scopes the patch to the directive. The report compares
changed names with the union of the selected scopes. Unrelated files can
still influence project checks. Use `--strict-scope` to reject unrelated
Git-visible changes before running those checks.

```bash
uv run crucible handoff --spec /path/to/corpus --slice slice-id \
  --cwd /path/to/repository --strict-scope
```

The nonempty patch against the checkout's current `HEAD` must account for
all changed paths, including staged, unstaged and nonignored untracked
paths and both ends of a rename. Changed symlinks, hard links and submodules
are unsupported. Strict capture runs the directive's checks afresh, then
rechecks the full change before attachment. A scope mismatch or missing
runner exits 1. The final summary includes `strict_scope`. Check the target
reason as well as `out_of_scope_changes` for the cause.

For explicit `verify_mode: tests`, strict capture requires the verification
runner to report a positive `tests_passed` count or, if omitted, a
`tests_run` total exceeding skipped and ignored cases combined. Missing,
empty or skipped-only reports fail even on exit 0. These counts rely on
the trusted adapter. Ordinary captures still support custom checks that
return no counts.

Use `--dry-run` to preview scope without running the checks. Strict capture
requires a single ordinary slice with a write scope. It excludes empty
captures, conditional absence, authoring finalization, skipped verification,
child gates and landing. Project commands run in the checkout. Use trusted
projects only. Ignored untracked files remain outside this check.

## Submit a pinned handoff

Use a dedicated local process, a trusted checkout and an existing writable
Corpus outside it. Use canonical paths. Preview the exact slice first.

```bash
uv run crucible handoff --spec /path/to/corpus --cwd /path/to/repository \
  --slice parser --strict-scope --dry-run
```

After a successful preview, save `targets[0].spec_ref` as `SPEC_REF` and
`targets[0].candidate_ref` as `CANDIDATE_REF`. The first pins the Spec revision,
the second the Git base and patch. If either is absent, stop. A base mismatch
can return exit 0 with `submission_blocked`. Save a unique `REQUEST_ID` and
the original arguments outside the checkout before submitting.

```bash
uv run crucible handoff submit --spec /path/to/corpus --cwd /path/to/repository \
  --slice parser --request-id "${REQUEST_ID:?}" \
  --expected-spec-ref "${SPEC_REF:?}" --candidate-ref "${CANDIDATE_REF:?}"
```

The ID is local to the Corpus and must match `[A-Za-z0-9][A-Za-z0-9_-]{0,95}`.
Submission reserves it before running strict checks. Exit 0 prints a verified
receipt without landing. If the reply is lost, resend the **same arguments**.
A completed request rechecks the retained records, current Spec and live patch
without rerunning project checks. Exit 1 means conflict or uncertainty. An
Implementation may already be attached. Inspect the run and preserve
`handoff_requests/`. Never retry automatically with a new ID.

## Options

Use `uv run crucible handoff --help` for capture syntax and
`uv run crucible handoff inspect --help` for receipt lookup.

| Option | Purpose |
|---|---|
| `--all` | select every slice in the current plan, subject to reuse |
| `--allow-empty` | record an empty-diff target as soft_fail_no_changes instead of failing |
| `--backend-config` | Forward the routing YAML override to child gates. |
| `--budget-usd` | Budget in USD per child invocation. |
| `--conditional-absence-decision-slice` | accepted dependency slice that owns the selector artifact |
| `--conditional-absence-equals` | expected selector value encoded as a JSON scalar |
| `--conditional-absence-json-pointer` | strict RFC 6901 pointer selecting the deciding scalar |
| `--conditional-absence-selected-slice` | accepted sibling slice selected by the decision |
| `--conditional-absence-selector` | repository-relative JSON decision artifact proving this slice is unselected |
| `--cwd` | repo root the work was done in (default: process cwd) |
| `--dry-run` | preview scope and retain run evidence without attaching an Implementation |
| `--land` | stamp LifecycleEvent(kind='landed') when all targets pass verification and requested gates |
| `--note` | free-text completion note |
| `--operator` | who/what produced the work (recorded in the transcript note) |
| `--redo` | re-record slices that already have a completed Implementation |
| `--review-rubric` | rubric for --with-review (default: diff_scope) |
| `--skip-verify` | waive deterministic checks and block landing |
| `--slice` | hand-complete one slice id |
| `--spec` | Corpus directory containing the current Spec |
| `--strict-scope` | require one slice to cover the full Git-visible change and run fresh checks |
| `--tier` | hand-complete every slice in one tier id |
| `--with-breach` | request model-backed Breach on newly recorded nonempty patches |
| `--with-review` | request model-backed Review using the selected rubric |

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

## Capture exit codes

| rc | Meaning |
|----|---------|
| 0  | all targets recorded or reused and any requested landing succeeded, or a `--dry-run` preview succeeded |
| 1  | a target failed (empty diff without `--allow-empty`, a directory entry in the scoped capture, verification failure, or optional-gate/accounting failure) or landing was blocked by `--skip-verify`, missing evidence, or a changed candidate |
| 2  | missing Spec, unknown/missing target, Spec without a `tier_dag`, mutation-recovery setup failure, or a working-tree delta Git could not capture before recording |
