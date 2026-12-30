<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `reconcile` — Reconcile durable solution state

Reconcile recovers eligible dead runs and settled mutation journals, checks
complete implementation/gate evidence against the current accepted plan,
validates deterministic rules, and can atomically land the evidenced result.
It makes no model calls.

```bash
uv run crucible reconcile --spec /path/to/corpus --cwd /path/to/repository \
  --dry-run
```

**Even a dry run can change the checkout and Corpus.** Before deciding
eligibility, Reconcile settles eligible stale runs, recovers eligible
mutation journals and records its own run. `--dry-run` suppresses publication
of a new validation verdict and landing event. Without it, an incomplete
result can still attach a validation verdict to a new Spec version.

Reconcile checks the latest attached implementations, the recorded bytes
for each change, required verification evidence, deterministic rules and the
current Spec. Waived, unavailable or stale checks cannot establish a pass.
A Tier verification manifest also requires its matching landed lifecycle
event. Reconcile makes no new model calls and does not rerun the project's
build or tests to supply missing evidence.

Automatic recovery cannot manufacture writer quiescence. Transactions requiring
specific external authority remain retained for [Journal Recovery](journal_recover.md).

## Options

`uv run crucible reconcile --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--cwd` | Git workspace associated with mutation journals (default: cwd) |
| `--dry-run` | Run recovery and report eligibility without publishing a new verdict or landing event. |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. Normal Corpus runs retain manifest, saga, summary, result, and outcome
files; events, traces, and domain artifacts are conditional. Source:
[workflows/reconcile.py](../../workflows/reconcile.py).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | `landed`, `no_work`, or an eligible `dry_run_complete`. |
| `1` | Missing plan or completion evidence, invalid postimages, blocking rule findings, ineligible dry run or a Spec change during publication. |
| `2` | Setup failed, including a missing, changed or unreadable Spec at snapshot capture, an invalid source root or failed journal recovery. |
