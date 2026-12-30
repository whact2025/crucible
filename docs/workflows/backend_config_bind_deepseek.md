<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `backend_config_bind_deepseek` — Bind a DeepSeek diagnostic route

This provider-free command materializes an exact worker-bound routing input
from a checked-in DeepSeek construction template. It does not read credentials,
construct a paid adapter, create a benchmark Corpus, or qualify the route.

```bash
set -e
uv sync --project backends/deepseek_worker --frozen --reinstall --link-mode copy
run_inputs="$(mktemp -d)"
run_inputs="$(cd "$run_inputs" && pwd -P)"
uv run crucible backend_config_bind_deepseek \
  --template products/swebench/backends_deepseek_diagnostic.yaml \
  --output "$run_inputs/backends_deepseek_bound.yaml" > "$run_inputs/receipt.json"
```

Use an existing directory whose absolute path contains no symlinks and
choose a new filename. The command checks the installed worker once, pins its
runtime fingerprint into every route and creates the YAML exclusively. It
prints a JSON receipt to standard output. The shell redirection above saves
that receipt. Check for exit code zero before using the file.

Supply the YAML to the suite with `--backend-config` and provide credentials
only at authorized dispatch. The resulting route remains diagnostic and
non-promotable. The [DeepSeek adapter](../../backends/deepseek.py) estimates
cost using configured peak rates. Check actual charges with the provider.

## Options

`uv run crucible backend_config_bind_deepseek --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--output` | new absolute run-local routing path (never overwritten) |
| `--template` | unbound DeepSeek-only diagnostic routing template |

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. This command follows its explicit check/apply or materialization contract
rather than creating the normal Corpus run envelope. Source:
[workflows/backend_config_bind_deepseek.py](../../workflows/backend_config_bind_deepseek.py).

## Exit codes

`0` means the command created the routing file and printed its receipt.
Handled binding failures return `2` with a JSON error on standard error.
Argument parsing errors use argparse’s status. A redirected receipt file can
exist even when binding fails.
