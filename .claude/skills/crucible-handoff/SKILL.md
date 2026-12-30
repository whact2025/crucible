---
name: crucible-handoff
description: Capture work completed manually or by an interactive external agent as scoped Implementation records, with optional verification, breach, review, and landed lifecycle evidence.
allowed-tools: Read, Bash, Glob, Grep, Edit, Write
---
<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->


# /crucible-handoff

Use Handoff to record work already present in a trusted checkout. It
captures changes in the selected directive scopes and records operator
attribution. Verification, paid gates and landing have separate outcomes.

## Preflight

Locate the physical skill folder and `CRUCIBLE_DIR` through
[the shared preflight](../_shared/preflight.md), then use
`REQUESTED_STAGE=build`.

1. Confirm the current Spec has an executable TierDAG.
2. Resolve `$TARGET_DIR`, inspect Git status and identify unrelated edits.
3. Show the selected directives, including intent, allowed paths, mutation
   regions, requirement references and verification mode.
4. Select exactly one `--slice`, `--tier` or `--all`. Omitting the
   selector is a usage error. The examples use the selected `$SLICE_ID`.

## Produce the work

Use manual edits or assist in this interactive session. Inspect the resulting
changes. If the operator instead authorizes a model-backed implementation
and sets a per-call `$IMPLEMENT_BUDGET_USD`, run from the target checkout.

```bash
(
  cd "$TARGET_DIR" || exit 1
  uv run --project "$CRUCIBLE_DIR" crucible implement \
    --spec "$SPEC_DIR" --slice "$SLICE_ID" --budget-usd "$IMPLEMENT_BUDGET_USD"
)
```

Implement already records an attempt. Check its result before deciding
whether another capture is needed.

## Preview first

```bash
uv run --project "$CRUCIBLE_DIR" crucible handoff \
  --spec "$SPEC_DIR" --slice "$SLICE_ID" --cwd "$TARGET_DIR" --dry-run
```

The preview saves run evidence. It checks for retained mutation journals
and refuses to recover them. It runs no verification or child gates, attaches
no Implementation and records no landing. Inspect the reported files, diff
size, target actions and `out_of_scope_changes`. Resolve unexpected changes
before recording, since unrelated files can still affect project commands.

For one ordinary slice with a write scope, add `--strict-scope` to both
preview and capture to require a nonempty patch covering all Git-visible
changes. This mode runs fresh checks at capture and rechecks scope before
attachment. It excludes empty captures, conditional absence, authoring
finalization, verification waivers, child gates and landing. Ignored untracked
files remain outside the scope check.

## Record

```bash
uv run --project "$CRUCIBLE_DIR" crucible handoff \
  --spec "$SPEC_DIR" --slice "$SLICE_ID" --cwd "$TARGET_DIR" \
  --operator "$OPERATOR" --note "$NOTE"
```

Use non-sensitive attribution and notes. Handoff retains them in the
transcript. The capture itself uses no model. Read the target's `action`
and `verify` fields before reporting the outcome.

- A matching prior result can be reused if its evidence satisfies the
  request. Use `--redo` for a fresh record.
- Empty changes require an explicit `--allow-empty`. A verification-only
  slice can still run its checks without capturing unrelated changes.
- Missing runners fail explicit `tests` or `bench` requests, strict captures
  and authoring finalization. An ordinary `build_only` capture can record
  unavailable verification.
- `--skip-verify` waives deterministic checks and blocks landing. Explicitly
  requested model-backed gates can still run.

For a recorded direct edit with no child gates or finalization, set
`$IMPLEMENTATION_REF` from the returned target and check the stored result.

```bash
uv run --project "$CRUCIBLE_DIR" crucible handoff inspect \
  --spec "$SPEC_DIR" --slice "$SLICE_ID" --implementation-ref "$IMPLEMENTATION_REF"
```

Inspection exits 0 for a recorded pass, 1 for waived or unavailable
verification and 2 for an invalid request or unusable evidence. It checks
the latest attached implementation. A failed attempt may have left an
older record current. Inspection grants no landing approval.

## Chain gates and land

For an authorized capture with both model-backed gates and a request to
record a landed lifecycle event, set `$CHILD_BUDGET_USD` within the approved
total. Each child invocation receives that budget independently. Allow for
each gate on each selected slice. A supplied `--backend-config` is forwarded
to the children.

```bash
uv run --project "$CRUCIBLE_DIR" crucible handoff \
  --spec "$SPEC_DIR" --slice "$SLICE_ID" --cwd "$TARGET_DIR" \
  --operator "$OPERATOR" --note "$NOTE" \
  --with-breach --with-review --review-rubric diff_scope \
  --budget-usd "$CHILD_BUDGET_USD" --land
```

A new gated capture starts with `pending_gates`. Breach skips an empty
diff. A repair can change the patch before Review. Report provisional,
post-Breach and terminal references when present, the gate ledger and
actual child costs or unresolved accounting. A separate manual review
does not supply the handoff gate ledger. Include the required gate options
on a later landing request.

## Result and failure handling

- Capture exit 0 can mean a successful preview, reuse or recorded work.
  Verify the evidence and check `landed` before claiming landing.
- Exit 1 includes failed targets, gate failures, unresolved accounting
  and blocked landing. A diagnostic record may still exist.
- Exit 2 indicates usage or setup failure. Check stderr and any saved run
  summary. Earlier targets can already have attached records.

Report the Spec version, affected paths, run locations, verification
status and blockers. If the Spec or candidate changed, reload the current
state and repeat the preview before attempting another capture.
