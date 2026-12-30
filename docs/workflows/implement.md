<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `implement` — Record one implementation attempt

The CLI requests one model-backed implementation attempt for a slice in
the current Spec's tier plan. Its tools use the directive's scope. The
attempt can leave a record even when its edits are rolled back.
A file the write tools replace keeps its mode. A file they create gets the
mode a checkout gives a non-executable file: `0o666` masked by the process
umask. The mutation journal treats `0o644` and `0o664`, the two modes a
checkout gives a non-executable file under umask `022` or `002`, as the same
reviewable mode.

Use an authorized provider route and a trusted target checkout.

```bash
(
  cd /path/to/target-repository || exit 1
  uv run --project /path/to/crucible crucible implement \
    --spec /path/to/corpus --slice slice-id --budget-usd 5
)
```

The CLI uses the process working directory and accepts no `--cwd`.
The Python `run_implement` entry point also accepts an explicit workspace
and a directive whose slice ID matches the request.

On a normal return, the workflow keeps edits only for a success
classification after checking the invocation, accounting and mutation
evidence. Other classifications request restoration. If settlement or
cleanup fails, resolve retained recovery state before retrying. An attached
Implementation alone cannot prove that edits remain in the checkout.

Use [Tier](tier.md) or [Architect](architect.md) when the work also needs
smoke, build, verification, Breach or Review. Check which gates the
selected policy enables. Implement alone does not run that sequence or
record a landed lifecycle event.

## Options

`uv run crucible implement --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--backend-config` | Explicit closed routing YAML override; roles and discovery are defined by the workflow. |
| `--budget-usd` | USD ceiling for this implementer call. |
| `--max-turns` | Turn limit for this call. The default is 50. |
| `--slice` | Slice ID to implement (must exist in the spec's tier_dag). |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |

## Evidence

For a returned attempt, inspect `classification`, `implementation_ref`,
`diff_ref`, `transcript_ref`, `files_modified` and `costs` in the retained
summary alongside the typed outcome. Setup errors and interrupted attempts
can have different evidence. See [workflows/implement.py](../../workflows/implement.py).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | The final attempt classification starts with `success`. |
| `1` | The attempt returned a non-success classification, including an empty required edit or incomplete evidence. |
| `2` | Missing Spec, missing/unknown slice, or mutation-journal recovery setup failure. |
