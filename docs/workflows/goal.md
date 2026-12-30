<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `goal` — Refine a solution goal

Goal runs bounded Red, Blue, deterministic validation, and Judge rounds over
the promoted Spec intent, constraints, and done criteria.

```bash
uv run crucible goal --spec /path/to/corpus --max-rounds 3 --budget-usd 5
```

Blue can revise only the intent, constraints and done criteria. A revision
must pass deterministic validation and receive a Judge pass before it can
replace the goal. An inconclusive Red review stops the round before Blue.
When the Judge requests revision, a valid draft can inform the next round.

The terminal commit attaches review and validation records even if the
goal is unchanged. `final_goal.yaml` contains the approved goal or, if none
was approved, the original goal. Check the terminal decision before using
that file as evidence of approval. Generated revisions do not become source
evidence. Planning requires a promoted Spec and can run without Goal.

## Options

`uv run crucible goal --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--backend-config` | Explicit closed routing YAML override; roles and discovery are defined by the workflow. |
| `--budget-usd` | Optional cumulative budget across all roles and rounds. |
| `--max-rounds` | Maximum rounds of refinement. Defaults to 3. |
| `--max-turns` | Maximum turns per review invocation. Defaults to 10. |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. Normal Corpus runs retain manifest, saga, summary, result, and outcome
files; events, traces, and domain artifacts are conditional. Source:
[workflows/goal.py](../../workflows/goal.py).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Validation passed and the final Judge verdict approved the revision. |
| `1` | Judge issued `revise`, including when the round limit was exhausted before `pass`. |
| `2` | Judge issued `reject`, or the Spec was missing before the debate. |
| `3` | Inconclusive result, including a Red or Judge abstention, failed validation despite a Judge pass, incomplete accounting or budget exhaustion. |
