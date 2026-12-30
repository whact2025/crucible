<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `journal_recover` — Recover one exact retained mutation

Journal Recovery checks or applies a narrowly authorized retained transaction.
It uses the exact run, transaction, diff, stash, source-root, and accepted
mutation identities supplied by the operator. It never infers broader authority
from a crashed process or a similar-looking checkout.

Start without `--apply`. Both check and apply require the exact run and
transaction, a diff reference, at least one removed linked worktree path,
the appended stash tip and an operator reason. This command cannot recover
an arbitrary failed run. Add `--apply` to the same request only when the
operator has authorized the recovery.

Missing/malformed writer settlement, changed source or Git topology, unsafe
aliases, mismatched postimages, unauthorized additions, and ineligible journal
state fail closed. Recovery preserves an audit record and reports exact removed
paths, peer transactions, accepted tips/objects, and expected diff identity.
It updates the selected target journal and run audit rather than opening a new
workflow envelope. An interrupted valid recovery remains checkable/resumable;
a successful recovery is not solution completion.

## Options

`uv run crucible journal_recover --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--accept-ancestor-change-ref` | transaction-bound Corpus manifest for one exact preserved ancestor change |
| `--accept-appended-stash-tip` | Required Git object ID for the appended stash tip, 40 or 64 hexadecimal digits. |
| `--accept-removed-linked-worktree` | Exact path of a removed guard-only linked worktree. Supply at least once. |
| `--apply` | perform recovery; without this flag the workflow is check-only |
| `--cwd` | outer workspace root; the latest Spec submodule_path is resolved exactly once beneath this directory |
| `--expected-diff-ref` | Required diff reference in the form `sha256:` followed by 64 hexadecimal digits. |
| `--reason` | Required operator reason, 1 to 4,096 characters after trimming. |
| `--run-id` | Required identifier of the run that owns the journal. |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |
| `--transaction-id` | Required mutation transaction identifier, 32 hexadecimal digits. |

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. This command follows its explicit check/apply or materialization contract
rather than creating the normal Corpus run envelope. Source:
[workflows/journal_recover.py](../../workflows/journal_recover.py).

## Output and exit codes

A successful request writes one JSON report to stdout. It identifies the
request, source root, removed paths and peer transactions, stash tips,
accepted object additions, expected diff and any accepted ancestor change.
An initial check returns `ready` with a null `audit_path`. During recovery
the report can name an intermediate stage. Require `recovered` to claim that
the authorized repair finished. Handled recovery errors return a JSON error
on stdout. Invalid command syntax produces a usage error on stderr.

| Code | Meaning |
|---|---|
| `0` | The exact request is ready/checkable, an interrupted stage is still valid, or apply completed recovery. |
| `2` | Missing Spec, escaping source root, malformed authority, unknown or ineligible journal, state mismatch, unsafe alias/topology, or recovery verification failure. No broader recovery is attempted. |
