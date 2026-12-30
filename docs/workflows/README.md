<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# Workflow reference

The 15 workflows support solution design, implementation, adversarial review,
benchmark execution, explicit route preparation, and recovery. Each command is
one module exporting `main(argv) -> int`; the filesystem dispatcher is the
inventory authority.

```bash
uv run crucible --list
uv run crucible <workflow> --help
```

```mermaid
flowchart LR
    goal -. promoted spec .-> plan
    plan -. accepted plan .-> architect
    architect --> tier
    tier --> implement
    tier -. enabled .-> breach
    tier -. enabled .-> review
    handoff -. requested .-> breach
    handoff -. requested .-> review
    handoff -. recorded direct edit .-> Inspect[handoff inspect]
    swebench -. cascade .-> architect
    deepswe -. cascade .-> architect
    plan -. deterministic checks .-> validate
    plan -. retained budget-stopped review .-> recover_plan
    tier -. recovery .-> reconcile
    tier -. exact recovery .-> journal_recover
    backend_config_bind_deepseek -. bound diagnostic route .-> swebench
    backend_config_bind_deepseek -. bound diagnostic route .-> deepswe
```

| Workflow | Purpose |
|---|---|
| [architect](architect.md) | Build a complete solution. |
| [backend_config_bind_deepseek](backend_config_bind_deepseek.md) | Bind a DeepSeek diagnostic route. |
| [breach](breach.md) | Adversarially challenge a candidate. |
| [deepswe](deepswe.md) | Run DeepSWE. |
| [goal](goal.md) | Refine a solution goal. |
| [handoff](handoff.md) | Capture an existing edit or inspect a recorded direct handoff. |
| [implement](implement.md) | Record one implementation attempt. |
| [journal_recover](journal_recover.md) | Recover one exact retained mutation. |
| [plan](plan.md) | Derive and adjudicate an executable plan. |
| [reconcile](reconcile.md) | Reconcile durable solution state. |
| [recover_plan](recover_plan.md) | Verify an authorized, already-paid plan review and publish its linked decision. |
| [review](review.md) | Review an explicit artifact. |
| [swebench](swebench.md) | Run SWE-bench Verified. |
| [tier](tier.md) | Execute and gate one tier. |
| [validate](validate.md) | Validate an accepted or candidate Spec. |

The arrows show available paths. Selecting one command does not run
every downstream command. `handoff inspect` is a subcommand with its
own help and exit codes. A worktree isolates checkout edits only.
Check the recovery notes before previewing reconciliation.

The built-in model route is Codex `gpt-6-astra` with `max` reasoning. An explicit
closed routing file replaces or overrides it. Routes freeze across nested
cascades. Enforcing routes reject unsupported features before transport.
An explicit diagnostic route can retain a rejected feature profile with a
warning. Its results cannot be promoted.

Implement, Tier, Breach, and Architect end as `setup_error` (exit `2`) before
any model call when a role that writes routes to Codex, Claude, DeepSeek, or
Kimi and the source root holds a directory, or a link to one, named like that
root. For a Spec whose paths are relative to that root, run Tier or Architect
with `--worktree`, or give the checkout directory another name. For a Spec
planned from the directory above that root (it writes `<name>/<path>` for
`<path>` in the root), use neither: both read `<name>/<path>` as a path below
`<name>/`, and a write creates files there. Such a Spec runs only after it is
planned again relative to the root.

Most commands consume a promoted Corpus through `--spec`. Route binding runs
before the Corpus exists. Journal Recovery acts on an exact retained journal.
Normal run envelopes bind manifests, sagas, summaries, immutable results, and
typed terminal outcomes. A process exit is workflow-specific: benchmark
aggregate scheduling, child implementation, and hidden verification are
separate results.

See [architecture](../ARCHITECTURE.md), [public API](../PUBLIC_API.md),
[shared lifecycle](../../.claude/skills/_shared/lifecycle.md), and
[test guide](../../tests/TEST_BASELINE.md).
