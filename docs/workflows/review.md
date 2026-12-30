<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `review` — Review an explicit artifact

Review evaluates a file or a retained artifact against the latest Spec.
The [rubric manifest](../../rubrics/_manifest.yaml) must list
`workflows/review.py` as a consumer and require no tools. The current choices
are `diff_scope`, `spec_clarity` and `tier_completeness`. The rubric name
also selects the backend role.

For `diff_scope`, use a Spec with a tier DAG. Replace `slice-id` with the
ID of the slice whose directive governs the patch.

```bash
uv run crucible review --spec /path/to/corpus --rubric diff_scope \
  --artifact /path/to/candidate.patch --slice-id slice-id --budget-usd 3
```

A file always needs `--slice-id` for `diff_scope`. With `--artifact-hash`,
review can infer the slice from a unique attached implementation. If the same
patch belongs to several slices, name a matching one explicitly.

The rubric manifest governs context, evidence sources, completeness, criteria,
finding severity, decisions, and target closure. Invalid contracts or truncated
required evidence cannot produce approval. Bounded response repair fixes only
the closed response protocol; it does not invent an extra semantic review round.
With a positive response retry budget, a reply on the OpenAI-compatible
backend that was cut at the output limit (`finish_reason=length`) is asked
again once, in its own slot, while budget remains; the cut text is never parsed
or accepted as a ruling. This holds for a review of any family on any model:
the re-ask asks for one complete replacement object.
A re-ask that is cut again ends as the same typed backend error; outside the
planning family its terminal reason in the call telemetry is
`output_length_exhausted`, and a planning-family review keeps `backend_error`.
Extending the re-ask to every model of the planning family moved the
plan-review runtime identity, so a plan kept from before that change is planned
again once.
A Python caller of the internal review adapter may lower that one re-ask
per call with `output_length_retry_budget`
(an integer from 0 to the shared slot; the default is the slot); with 0 a cut
ends at once (`output_length_exhausted`, or `backend_error` for a
planning-family review) and the form repairs are unchanged.
The tier's extra request after a gating review cut twice uses 0.
When a reply is refused on an evidence slot and a retry may still follow, the
retry's repair envelope keeps the routed `validation_error` unchanged and also
names, in `other_failing_evidence_slots`, every other evidence slot the same
parser refused, with Assay's own reason (at most 16 entries and 8 KiB; past
that, `other_failing_evidence_slots_not_listed` says how many it leaves out).
No text of the refused reply is echoed. A review that takes no retry keeps its
terminal verdict and retry manifest as before, also when a budget or accounting
stop ends it before the retry; the census Assay stored for it then stays in the
Corpus unreferenced.

The result is a persisted typed Verdict and terminal run evidence. Its
`decision` controls flow; the derived `passed` field is only a convenience.
See [rubric contracts](../../rubrics/README.md) for prompt authoring and linting.

## Options

`uv run crucible review --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--artifact` | Path to a file whose contents will be reviewed. |
| `--artifact-hash` | `sha256:<hex>` corpus key for an existing artifact. |
| `--backend-config` | Explicit closed routing YAML override; roles and discovery are defined by the workflow. |
| `--backend-limit-deadline-seconds` | Finite positive monotonic deadline for each provider invocation; pair with limit mode. |
| `--backend-limit-mode` | Explicit strict or diagnostic provider-limit admission; pair with the invocation deadline. |
| `--budget-usd` | Optional positive USD allowance. The adapter receives the limit and the workflow checks the returned cost. An overrun makes the verdict inconclusive. |
| `--diagnostic-cost-policy` | Explicit diagnostic-only conservative cost interval policy; results remain non-promotable. |
| `--response-retry-budget` | Allow zero to eight response repairs after the first attempt. Defaults to zero. |
| `--rubric` | Select a tool-free rubric admitted for this command. |
| `--slice-id` | Slice whose directive scopes a diff_scope review. Required for path artifacts; hash artifacts may resolve it from an attached Implementation. |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. Normal Corpus runs retain manifest, saga, summary, result, and outcome
files; events, traces, and domain artifacts are conditional. Source:
[workflows/review.py](../../workflows/review.py).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | `Verdict.decision == "pass"`. |
| `1` | `Verdict.decision == "revise"`; pre-review rubric/artifact/config errors that raise `SystemExit` or another uncaught setup exception also terminate nonzero without a Verdict. |
| `2` | `Verdict.decision == "reject"`, or the Spec is missing. |
| `3` | `Verdict.decision == "inconclusive"`, including incomplete coverage or budget exhaustion. |

`passed` remains serialized as a derived convenience field, but it is not the
workflow control contract; the typed `decision` determines status and exit.
