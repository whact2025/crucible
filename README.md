<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# Crucible

Crucible is a development harness for repository changes. It can plan work
from a specification, implement the plan, or check a patch you already
have. It records the candidate and the outcome of each configured check in
an [Assay](https://github.com/whact2025/assay) store called a Corpus.

| What you have | Where to start | What to look for |
| --- | --- | --- |
| An idea | [Design a solution](#describe-a-solution) | A promoted specification and a plan that passed the required checks |
| An accepted plan | [Architect](docs/workflows/architect.md) | The completed tiers, gates run or skipped, and any unfinished work |
| A manual or agent edit | [Handoff](docs/workflows/handoff.md) | The exact patch and its recorded verification result |
| A benchmark task | [SWE-bench Verified or DeepSWE](docs/BENCHMARKS.md) | The suite verifier’s result for that candidate |

A successful command can mean a preview or a partial checkpoint. Check the
workflow’s terminal result before claiming completion. Recording a change
does not publish a Git commit or deploy anything.

## Install

### Development checkout

Use Python 3.12 or newer and [uv](https://docs.astral.sh/uv/). Keep Crucible
and Assay as siblings because the development dependency is an editable path:

```bash
git clone https://github.com/whact2025/assay.git assay
git clone https://github.com/whact2025/crucible.git crucible
cd crucible
uv sync --extra codex-app-server
bash .claude/skills/_shared/bin/install.sh
```

The built-in route uses the `codex` backend, model `gpt-6-astra`, and `max`
reasoning, over the legacy app-server transport. That transport's library,
`codex-app-server-sdk`, is in the optional extra `codex-app-server`, which a
plain `uv sync` omits. Include the extra on subsequent syncs to keep it
installed. Binding the route without the library raises a configuration
error that names the extra.
The library's package metadata states the GNU Affero General Public License
v3 (see [LICENSING.md](LICENSING.md)). The built-in route also requires the
system Codex CLI and an authenticated session. Other routes have their own
requirements. For example, Claude session authentication requires its CLI
and the approved organization, while direct Messages calls use API credentials.

The optional skill installer makes four operator skills available in Codex and
Claude Code across your projects. It links to this checkout, so keep the
checkout available. Start a new agent session if the skills do not appear.
On Windows, run the setup in WSL; the examples below use Bash.
Exact SDK versions and runtime dependencies live in
[pyproject.toml](pyproject.toml) and [uv.lock](uv.lock).

### Offline installation from reviewed wheels

On Linux, use Python 3.12, uv and a trusted standalone copy of
[install_wheel_bundle.py](scripts/install_wheel_bundle.py). No source checkout
is needed. Obtain the SHA-256 digest of `SHA256SUMS` independently from the
release reviewer. Computing it from the received bundle would also trust a
replacement Assay wheel and its matching manifest.

```bash
python3 -I -S install_wheel_bundle.py --bundle /path/to/wheels \
  --manifest-sha256 "$REVIEWED_MANIFEST_SHA256" --venv ./runtime
./runtime/bin/python -I -m crucible handoff --help
```

The reviewer prepares a flat directory with one compatible wheel per
distribution, including the reviewed Crucible and Assay builds and every
locked runtime dependency. Use the Claude SDK built from the locked source
distribution. Run `sha256sum -- *.whl > SHA256SUMS` there and record the
manifest digest separately. The Crucible wheel metadata includes both the
[MIT](LICENSE) and [Syntonie](LICENSES/LicenseRef-Proprietary.txt) licenses.

The installer checks a private copy of every listed wheel before creating
the environment. It ignores unlisted wheels. The reviewer must check the
versions against the lock. The installer disables indexes and source builds, checks
dependencies, verifies both module paths and runs the handoff help command.
Save the JSON report and uv log for installation evidence. Use a new target
on each attempt and discard any failed environment.

## Check an existing edit

Run `source .venv/bin/activate` for development or `source runtime/bin/activate`
for the offline installation. Use a trusted checkout and a Corpus containing
the matching slice.
A slice is one unit of work in a plan. Set `CORPUS`, `CHECKOUT` and
`SLICE` to the store directory, repository root and slice ID.
Keep captured output outside the checkout.

```bash
crucible handoff --spec "$CORPUS" --cwd "$CHECKOUT" --slice "$SLICE" \
  --strict-scope --dry-run
```

A preview keeps run records. Remove `--dry-run` to run the configured
checks and record a nonempty patch. Strict scope compares Git-visible
changes against one slice before checking and again before recording.
Ignored untracked files remain outside that comparison. Project commands
run with local access. A worktree alone does not sandbox them.

After a successful direct capture, use the target’s `implementation_ref`
to retrieve the [stored result](docs/PUBLIC_API.md#inspect-a-direct-handoff)
without rerunning any checks.

```bash
crucible handoff inspect --spec "$CORPUS" --slice "$SLICE" \
  --implementation-ref "$IMPLEMENTATION_REF"
```

A receipt describes the attached patch. It cannot establish that the current
checkout still matches, that tests ran for a build-only directive, or that
the change is approved for landing.

## Describe a solution

Open the folder where you want to work and describe the outcome to your agent.
You can start with existing code or an empty folder. You do not need to write
code, YAML, or a spec template to create a specification and plan.

For an existing project:

> Use crucible-design to inspect this folder and create a spec and accepted
> plan for adding CSV export. Preserve existing behavior and cover empty
> results and Unicode. Handle the spec files for me. Use the configured route
> with a $10 budget for the design work.

For a new project:

> Use crucible-design to start a new Python command-line project in this
> empty folder. It should track local tasks, support adding and completing
> tasks, and retain them between runs. Create the spec and accepted plan for
> me. Use the configured route with a $10 budget for the design work.

The [design skill](.claude/skills/crucible-design/SKILL.md) turns your
description into goals, constraints, observable completion criteria, and
build/test configuration. It inspects existing code when present, creates and
promotes the spec, and runs the requested goal and planning stages. In an empty
folder it establishes the local project baseline and plans the files to create.
It asks about consequential missing choices; you can leave routine decisions
to the agent. It presents the goal and waits for your explicit approval before
planning. Planning does not implement the application.

The approval step belongs to the interactive design skill. Direct commands
do not prompt for that approval. By default, new planning starts three
independent proposals within one shared budget. Deterministic validation,
review and comparison determine whether any proposal can be accepted.
A synthesized plan needs fresh validation and review. The competition can
end without an accepted plan.

When you want the plan executed:

> Use crucible-build to implement the accepted plan, run its checks, and
> complete adversarial review. Use the configured route with a $20 cumulative
> budget.

The [build skill](.claude/skills/crucible-build/SKILL.md) can request
breach and review alongside implementation and build checks. Bare
`architect` leaves review off and follows the authored breach policy,
with breach off when no policy is set. Direct `tier` defaults to review
and breach unless disabled by the relevant flags or policy. Report which
checks actually ran and whether cost is exact, estimated or incomplete.
You can ask `crucible-status` for the current state or use
`crucible-handoff` to record work
you completed interactively.

The skills manage a solution's saved records under
`.crucible/specs/<target>/<solution>/`: the authored spec, accepted plan,
implementation attempts, verification, and review evidence. The
[shared lifecycle](.claude/skills/_shared/lifecycle.md) explains how those
records establish completion. Model-backed design and build work uses the
configured route and consumes its authorized budget.

## Run a benchmark

Benchmark execution requires Linux, Docker, the selected dataset, sufficient
local disk, and the suite's runtime prerequisites. Listing tasks and inspecting
saved evidence do not require paid model calls. Hidden test inputs stay outside
model-visible authoring contexts.

The [benchmark operator guide](docs/BENCHMARKS.md) covers immutable images,
kernel quotas, one-task dry-runs, bounded execution, evidence, and resume.

Select tasks before starting an implementation run:

```bash
uv run crucible swebench --spec /absolute/path/to/swebench-corpus \
  --dataset /absolute/path/to/verified.json --limit 1 --list

uv run crucible deepswe --spec /absolute/path/to/deepswe-corpus \
  --dataset /absolute/path/to/manifest.json --limit 1 --list
```

To execute the selected task, ask your agent:

> Run this SWE-bench instance through Crucible using the selected dataset and
> configured route. Keep the total task budget at $20, use the default three
> independent planners, and report the candidate, verification and cost limits.

In the usual cascade, new planning defaults to three planners within one total
task budget. Planning, adversarial evaluation, comparison, and synthesis share
an allowance of at most 40% of that budget; each planner does not receive its
own task budget. Each active task can issue three concurrent draft requests.
An explicit `--planner-count 1` selects a single planning track for diagnostics.
Changing the planning recipe requires fresh planning and matching completion
evidence; old single-track results retain their original identity.

Implementation requires a positive finite task allowance for competing plans.
Set aggregate and per-instance limits deliberately, and bind an explicit route
with `--backend-config` when needed. Execution can start paid model calls,
build containers, and run the suite's evaluator; consult the suite reference:

- [SWE-bench](docs/workflows/swebench.md): instance isolation, source-only
  predictions, pristine visible verification, official evaluation, and resume.
- [DeepSWE](docs/workflows/deepswe.md): task selection, public development
  checks, isolated hidden verification, and binary reward reporting.

DeepSWE also supports a single-call comparison and retry of a retained
candidate. These paths bypass normal planning. For SWE-bench, distinguish
a prediction from an official evaluation result.

Backend profiles and convergence inventories live under
[products/swebench](products/swebench/) and
[products/deepswe](products/deepswe/). A checked-in profile describes an exact
route; diagnostic profiles do not confer promotion or launch authority.

The [workflow reference](docs/workflows/README.md) covers all 15 commands.
The [architecture](docs/ARCHITECTURE.md) explains authority and isolation;
the [public API](docs/PUBLIC_API.md) covers programmatic composition and
read-only or isolated-writer fan-out.

## Configure a route

Routing uses the closed `crucible.backend-routing.v1` schema. Discovery checks
explicit `--backend-config`, `CRUCIBLE_BACKEND_CONFIG`, Spec-local routing,
workspace routing, then the built-in default, in that order. A file named by
the CLI or the environment must exist. The resolved route is frozen across
a benchmark cascade.

```yaml
schema_version: crucible.backend-routing.v1
default:
  backend: codex
  model: gpt-6-astra
  effort: max
  feature_admission: enforce
roles: {}
```

A route's `extra` block carries adapter settings, and each backend accepts
only its own fields. The `local` and `openai_compat` routes accept:

| Field | Value |
|---|---|
| `reasoning_effort` | Non-empty string sent as `reasoning_effort` on every call. |
| `max_tokens` | Positive integer output-token cap. |
| `expected_served_model` | Exact model id the response must report; any other id is refused. |
| `timeout_seconds` | Finite positive wall for one call. |
| `provider_schema_omit_keywords` | Non-empty list of JSON Schema keywords left out of the response schema sent to the provider. |

`provider_schema_omit_keywords` is for a provider whose constrained decoder
refuses a schema keyword (for example one that answers HTTP 400 because its
decoder would ignore `uniqueItems`). Only validation keywords may be named:
`uniqueItems`, `minItems`, `maxItems`, `minLength`, `maxLength`, `pattern`,
`format`, `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`,
`multipleOf`, `minProperties`, and `maxProperties`. Any other name, a structural
keyword such as `type`, `properties`, `required`, `items`, `enum`, or `$ref`
included, is refused when the routing file is loaded or linted. The keywords
can be removed wherever doing so preserves every valid answer. The adapter
keeps the predicates of `not`, `if`, and upper-bounded `contains` intact,
including definitions they reference. It preserves multi-branch `oneOf`
predicates unless their declared JSON types are disjoint. It follows
document-local JSON Pointers. For other reference forms, unresolved targets
or nested resource IDs with references, it sends the original schema.
Property names and literal values stay intact. The caller keeps its original
schema. Its hand-written reply checks enforce only some constraints.
`uniqueItems` is checked for the review string lists and for a plan slice's
`blast_radius.languages`, while other keywords such as `minLength` or
`pattern` may go unchecked. Each request sent with a reduced schema, retries
included, records a `limit` trace event named
`provider_response_schema_omitted_keywords:` followed by the keywords removed,
so one call can carry the event more than once. The setting is part of the
routing fingerprint. A route without it sends the schema exactly as before.

This example shows the configuration format. The exact model ID below
requires a reviewed pricing entry in `.crucible/pricing.yaml` before the
adapter can be constructed. The built-in `deepseek-flash` entry covers
only that exact ID. Routing validation alone does not check the price.

```yaml
schema_version: crucible.backend-routing.v1
default:
  backend: openai_compat
  model: deepseek-ai/DeepSeek-V4.1-Flash
  base_url: ${OPENAI_COMPAT_BASE_URL}
  api_key: ${OPENAI_COMPAT_API_KEY}
  extra:
    provider_schema_omit_keywords: [uniqueItems]
roles: {}
```

Keep secrets in the runtime environment. Routing files can reference
`${VARIABLE}` values; credentials do not belong in committed configuration or
run provenance. Adapter, model, endpoint, runtime, prompt, policy, ToolSet, and
session identities remain explicit. Enforcing routes reject unsupported features
before transport. Explicit diagnostic admission can retain a rejected feature
profile with a warning. Such results cannot be promoted. Crucible never
substitutes another provider or model.

Backend-private MCP transports expose scoped tools to individual model
invocations. Tool authority comes from the current directive and role; ambient
user/project tools and settings cannot expand it.

## Validate changes

```bash
uv run python -m pytest -q
uv run ruff check .
git diff --check
```

Live Docker and model tests require explicit execution. Start with focused
tests for the changed behavior. See [the test guide](tests/TEST_BASELINE.md)
and [documentation guide](docs/README.md) for the current contracts.
