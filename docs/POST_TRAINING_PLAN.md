<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# Post-training plan for an open-weight arm

## Status

This is a research proposal. The eight historical runs below motivated the
experiment. They do not measure any benefit from post-training. The phases
describe work to undertake, including a proposed exporter and LoRA adapter.
The current harness can invoke a served model through an OpenAI-compatible
endpoint. This plan provides no training command or trained checkpoint.

The experiment requires six decisions from the maintainer.

1. The adapter's base model, and the model that generates stage-two data. This
   plan defaults to the same model for both; any other generator makes stage
   two distillation (training on another model's output).
2. The reported benchmark, which fixes the task sources banned from training,
   including whether SWE-bench Verified repositories are banned when DeepSWE
   is the reported benchmark.
3. Who reviews licences and terms, and where each outcome is recorded.
4. The spend cap, and the number of task-runs expected before the next change
   of base model or tool contract (the break-even test uses it).
5. Whether the harness's model-specific recoveries stay on for both arms.
6. Whether the adapter or any exported data is ever published.

## Why

Seven benchmark runs of one task on one open-weight model, served through the
OpenAI-compatible backend ([`backends/openai_compat.py`](../backends/openai_compat.py)),
gave these aggregate facts:

- None resolved the task. The recorded stops were: a plan selector reply of
  the wrong shape; review and build replies cut at the per-reply output limit
  because most output tokens were hidden reasoning; per-role output-token
  budgets used up within a few calls.
- In the furthest of the seven the implementer's tool loop made 91 requests;
  23 edits were refused because the replacement was identical to the matched
  text and 12 because the text to replace was not found. That loop used about
  85 percent of the run's input tokens.
- At low reasoning effort, tool-less tier reviewers answered in about six
  seconds with 130 to 212 output tokens for about 20,000 input tokens. Whether
  they still review carefully is not known.
- The team changed recovery behavior, reply limits and effort settings after
  failures. In the [review adapter](../workflows/_review.py), some repairs
  depend on exact model IDs. The retry for a reply cut at its output limit
  can apply to any model on `openai_compat` when retries and budget permit.

An eighth run, with low reasoning effort also set on the two writing roles,
completed the whole cascade without the edit loop. The hidden verifier graded
it unresolved, with 22 of 24 new-feature tests and all existing tests passing.
One run does not show that the loop is gone. It does show that a settings
change can move what this plan would train, which is why Phase 1 comes before
any training.

The harness may contribute to the edit loop. In the OpenAI-compatible loop,
when write tools are present, the implementation phase offers only those
tools after the first third of the turn allowance. While an edit remains
unresolved this phase requires a tool call. A not-found message can still say to
re-read the file, which the model can no longer do. A model forced to write
with nothing new to write may repeat or guess. Phase 1 tests this first.

This plan trains one habit of one role: clean edits by the implementer. The
other failures occurred in other roles, which an implementer adapter cannot
fix, so the end-to-end metric may not move even when the habit improves.
Eight runs of one task are an anecdote, not an estimate of a rate.

## Goal, non-goals and success

Goal: more held-out tasks resolved per task-run and per dollar by the
open-weight arm, with the same harness, routing and budgets as its base arm.

Non-goals: a better benchmark score by any route other than a better model;
training any role other than the implementer before the implementer result is
known; full-parameter fine-tuning; replacing closed-model arms; changing gates,
budgets or rubrics to suit the tuned model.

Each row compares the tuned arm with a base arm run at the same time on the
same Crucible commit, hardware and server. Thresholds and tests are written
down before any tuned model is evaluated.

| Quantity | Role | Success condition |
|---|---|---|
| Slice success rate on fixed accepted plans | Primary, implementer only | Higher, interval of the difference above zero |
| Refused edit calls per edit-tool call (`write_source`, `apply_patch`, `delete_source`) | Primary, implementer only | Lower |
| Implementer output tokens per slice, and the edit-tool mix | Guard | Not higher |
| Resolve rate on tasks with an independent verifier | End to end | Not lower |
| Resolved tasks per dollar on those tasks | End to end | Reported; a null result here does not falsify the habit |
| Gate pass rates (build, verify, breach, tier review) | Guard | Not lower |

A slice on a fixed accepted plan means: the same plan and slice are given to
both arms through the implement workflow, so other roles cannot stop the run.
An independent verifier is a hidden verifier or tests the agent never saw.
Where an arm resolves nothing, ratios per resolved task are reported as
undefined, never as zero cost. Dollars for both arms come from one formula
fixed in Phase 0: GPU-hour price times measured GPU-hours, over tokens served.

Break-even: with one-time cost D (data, training, evaluation) and a saving s
per task-run (assumed before Phase 5, measured after Phase 7), the work pays
back after D / s task-runs; if that exceeds decision 4's count, it stops.

## Phases

### Phase 0: held-out set, counters and reviews

Apply the repository exclusions and split in “Data rules”. For each source,
count tasks, repositories and independently verifiable tasks on both sides
of the split. Count refusals from results for all three edit tools. Record
the price formula above, the margins for later stop rules and the Rule 6
outcome for every downloaded base model.

The proposed stage-two minimum of 300 examples is provisional. SWE-Gym
reports gains from 491 trajectories with full-parameter fine-tuning in
another harness. That result does not establish a threshold for this trial.

Entry: decisions 1 to 4. Exit test: the count table shows at least 100
held-out tasks with an independent verifier, or states the detectable effect
for the real size (see "Measurement"). Stop rule: if fewer than 50 remain, the
maintainer names another source or the plan stops.

### Phase 1: harness probes without training

Run each probe on a fixed sample of about 20 slices or tasks with the
current model.

1. Test changes to the edit tools. Check presence before identity. If the
   target is missing, return nearby lines and keep `read_source` available
   or return the current region. Stop forcing tool calls after a fixed
   number of consecutive refusals. Name only tools available on that turn.
2. Check whether the serving host enforces the strict JSON schema sent
   through `response_format`.
3. Vary reasoning effort and `max_tokens` by role.

The current refusal messages appear in
[`tools/write/handlers.py`](../tools/write/handlers.py) and
[`tools/_isolated_mutation_host.py`](../tools/_isolated_mutation_host.py).
The loop marks a source edit unresolved when its allowed edit tool returns
a result beginning with “error”, ignoring case and leading whitespace.

Entry: Phase 0 exit. Exit test: refusals per edit-tool call fall on the probe
sample without a rise in output tokens. Stop rule: if the probes bring the
primary quantities to the success level, the plan pauses for the maintainer.

### Phase 2: baseline

Run, with the Phase 1 changes merged: the current model and the candidate base
on the held-out set, several runs per task, plus the fixed-plan slice set.
Records today: the run folder ([`workflows/_run.py`](../workflows/_run.py)),
`TerminalClass` ([`workflows/_outcome.py`](../workflows/_outcome.py)), tier
statuses ([`workflows/tier.py`](../workflows/tier.py)), the `Implementation`
record and the DeepSWE summary
([`workflows/deepswe.py`](../workflows/deepswe.py)).

Entry: Phase 1 exit; decision 5 made. Exit test: every quantity with an
interval, and the full-gate yield (share of tasks with all gates and the
independent verifier passed). Stop rules: if the candidate base resolves fewer
tasks per task-run than the current model by a margin fixed in Phase 0, the
effort returns to choosing a base. If the minimum stage-two count divided by
the yield, times C (the mean cost of one task-run), exceeds the cap, stop.

### Phase 3: full-fidelity recording

Develop an opt-in export because current records are lossy. Transcripts in the
pinned Assay dependency are lists of `{role, content}`. The OpenAI-compatible
loop leaves out the system prompt, flattens tool calls to
`[tool_call] name(args)`, drops `tool_call_id`, reasoning and nudge messages,
and keeps no request parameters or per-turn tool list. The debug dumps from
[`backends/_sdk_debug.py`](../backends/_sdk_debug.py) are truncated and
diagnostic-only.

The proposed export would store each unredacted request body with its run,
slice and Spec identities. Restrict access, set a retention period and keep
this material outside run folders and published Corpora. Never publish it.
An independent HTTP recorder would keep a digest of each canonical request
body, excluding transport fields such as `timeout`.

Example unit: one example per tool-list segment of an invocation (the
investigation turns with all tools, then the write-only turns), each rendered
with the tool list it was served with, loss only on that segment's admitted
assistant turns. Transport retries keep only the answered request.

Entry: Phase 2 exit. Exit test: for sampled calls the export's canonical body
matches the recorder's digest, and rendering it through the server's pinned
chat template and tool parser gives the same token ids as the training
renderer. Stop rule: if either fails, stage two does not start.

### Phase 4: stage one

Run: evaluate published checkpoints as is. Open-SWE-Agent, described in the
Open-SWE-Traces paper as tuned from Qwen3-Coder-30B-A3B: as of 2026-12-01 its
model page returned an access error and the publisher's collection listed only
the dataset and paper. It is admitted only if its exact training subset is
published and passes rules 1 and 2; otherwise its contamination is unknown
and it is never used for the benchmark arm. The fallback base is
Qwen3-Coder-30B-A3B-Instruct; its model card states Apache-2.0 and a
non-thinking mode only. For a non-thinking base, reasoning is dropped from
training data and the routing sets no effort.

A self-trained stage one (this plan tuning a LoRA adapter on the fallback
from a filtered Open-SWE-Traces subset) is separate work with its own cost
row. It starts only after a pilot of about 5,000 trajectories shows a gain
inside Crucible.

Entry: rule 6 outcomes for the dataset revision, its generating models and the
source-repository licences of the subset. Exit test: non-inferiority to the
untuned base on slice success, margin fixed beforehand, after a 20-task pilot.
Stop rule: if the pilot or the test fails, stage one is dropped.

### Phase 5: stage-two data

Run: Crucible on the training pool with the export on, generated by the model
named in decision 1, under a routing file that names every role's model and
endpoint. Sources: DeepSWE-format tasks (the pinned corpus has 113)
minus banned repositories; SWE-bench instances through the `swebench` product,
subject to decision 2; later, tasks mined from merged pull requests with tests
held back from the agent. Plain Crucible specs without an independent verifier
are used for gate-behaviour evaluation, not training.

Admission unit: gate labels are per tier and per task, not per call, and build
retries re-invoke the implementer. So the admitted unit is the final accepted
implementer invocation of each slice whose diff equals the slice's share of
the accepted union diff; earlier attempts are excluded, and so are slices the
breach defender changed. Inside an admitted invocation, every assistant turn
whose edit call was refused, and every repeat of an earlier call, is masked
from the loss; masked counts go into provenance.

Entry: Phase 3 exit; a 20-task pilot measures full-gate yield; break-even
holds; the newest open-weight candidates, run untuned on that pilot, do not
already meet the success thresholds; a code reference shows the `swebench`
product keeps `patch` and `test_patch` out of agent context. Exit test: the
minimum count from Phase 0 with all rules passed. Stop rule: if the yield
cannot reach it within the cap, stop.

### Phase 6: train and serve

Train a LoRA adapter (small added weight matrices trained while the base
weights stay frozen) with a documented tool-calling trainer, for example TRL's
`SFTTrainer` with assistant-only loss, served by an OpenAI-compatible server
that loads adapters, for example vLLM or SGLang. Route only the `implementer`
role to that endpoint with `expected_served_model` set in the
[route configuration](../backends/config.py). Use the Phase 0 formula to
prepare a [pricing entry](../backends/pricing.py).

Entry: Phase 5 exit. Exit test: valid tool calls in the served format on a
held-out sample; if not, fix export or template first.

### Phase 7: held-out evaluation, then the benchmark arm

Run: first a 20-task pilot; stop if the tuned arm resolves fewer than the base
arm by a count fixed beforehand. Before the full run, evaluate the newest
open-weight candidates untuned on the pilot; if one meets the success
thresholds, stop and switch arms (the same check runs at Phase 5 entry). Then
tuned and base arms on the full held-out set with the same budgets and run
counts; only then the benchmark, as a separate arm. Stop rules: if the
interval for slice success includes zero, report a null result, with no runs
added after seeing results. Reviewer gaming: if the approval rate given
reaching review rises while the independent-verifier pass rate given approval
falls by more than a margin fixed beforehand, stop.

### Phase 8: other roles (later)

Other roles follow only after Phase 7 succeeds, each with its own baseline.
Verdicts keep rendered prompts; replies and repair rounds need the export.

## Data rules

Each rule is a check with a recorded result. Rule 6 gates every phase that
downloads, trains on or serves a source.

1. Repository ban: no task from a repository that supplies a benchmark task
   or a held-out task enters training. Identity is normalized (case, forks and
   renames resolved to the upstream, `repo` and repository URL compared), and
   a file-hash overlap check catches vendored copies. The check applies only
   to data this project filters; a base model's pretraining data is out of
   reach, and so is benchmark exposure of the models that generated
   trajectories. Open-SWE-Traces draws its tasks from two upstream sets,
   Scale-SWE and SWE-rebench-V2. The SWE-rebench-V2 card states that it
   excluded the original SWE-bench repositories but did not filter other
   benchmarks; no such statement was found for Scale-SWE.
2. Split by repository: training and evaluation repositories are disjoint. The
   SWE-bench paper draws its tasks from 12 repositories (Verified is a
   subset), so a split leaves large blocks on one side; the Phase 0 count
   table shows what remains.
3. No hidden tests and no reference solutions in any input. A check on the
   verifier side, after the run and never in the agent path, compares every
   prompt, tool result and file read in an example with DeepSWE's `solution/`
   and `tests/` files, SWE-bench `patch` and `test_patch`, and Open-SWE-Traces
   `reference_patch`; a match drops the example. The agent's own edits are not
   compared: a correct fix often resembles the gold patch. The checker's output
   carries no hidden content.
4. Screening, after export and before a training file: credential patterns,
   tokens in logs, and e-mail addresses or names outside licence and copyright
   headers already public in the source. A hit drops the record, never edits
   it. The reviewer of decision 3 approves the scanner; hit and drop counts per
   source go into provenance.
5. Provenance per example: dataset revision and split, task, repository and
   licence, the model id and endpoint of every role whose output appears in
   the example, adapter id, Crucible commit, routing digest, template and
   parser versions, gate outcomes, and masked-turn counts.
6. Review by a person, outcome recorded per source: the Open-SWE-Traces card
   at a pinned revision (it states CC BY 4.0 and that each user checks
   suitability) and the generating models and harnesses of that revision from
   its distribution table; the DeepSWE, SWE-bench and SWE-bench Verified terms
   for use as training tasks; each source repository's licence; model cards;
   and the terms of every model and endpoint whose output appears in an
   example as target or context, open or closed. Before any release under
   decision 6, the attribution and notice terms of every source in it. No
   exported example or adapter is committed to this repository.

## Measurement

Resolve rate counts only tasks with an independent verifier; gate-only tasks
are a separate figure. Also reported: tokens, requests per invocation, refused
edit calls per edit-tool call, output-contract failures, and budget events
from [`workflows/_development_budget.py`](../workflows/_development_budget.py).

Sample size, as an estimate. Model: independent outcomes with probability p;
two arms; two-sided 5 percent test; 80 percent power: n per arm is about
(1.96 + 0.84)^2 x (p0(1-p0) + p1(1-p1)) / (p1 - p0)^2. From 10 to 25 percent,
about 97; from 20 to 30 percent, about 290. Runs of one task are correlated,
so the independent count is nearer the number of tasks. At p near 0.3 the
smallest detectable difference is 2.8 x sqrt(0.42 / n): about 47 points with
15 tasks (the size of a small benchmark cohort) and about 18 points with 100.
This plan can detect only large effects
unless the held-out set grows. The primary test is paired by task (a McNemar
test on tasks where the arms differ): if 70 percent of those favour one arm,
about 47 such tasks are needed. These figures apply to rates only; resolved
tasks per dollar uses a task-clustered bootstrap with Phase 2 cost variance.

Reporting: the tuned model is its own arm (name, routing file, pricing entry,
adapter digest) beside its base arm; the benchmark is reported apart and never
chooses a checkpoint.

## Cost model

All figures are estimates. C is the mean cost of one task-run measured in
Phase 2; with self-hosted arms it comes from the Phase 0 formula.

| Driver | Rough range | Basis |
|---|---|---|
| Evaluation | 1,000 to 1,500 x C, plus pilots | about five measurements (two in Phase 2, stage one, two in Phase 7) of 100 tasks x 2 to 3 runs; pilots of 20 tasks each, the new-base check among them |
| Stage-two data | minimum count / measured yield x C | set from the Phase 5 pilot; at 300 accepted and 5 percent yield, 6,000 x C |
| Stage-two training | set from Phase 3 token counts | about two examples per invocation, each near the invocation's final context length; not an assumed figure |
| Stage-one training (only if self-trained) | about 1,100 to 4,500 GPU-hours | an assumed 55,000 resolved trajectories (an inference from the counts the paper and the card report, not a published figure) x an assumed 50,000 tokens x 3 epochs = 8.25e9 tokens; 6 FLOPs per active parameter at 3.3B active gives about 1.6e20 FLOPs; at an assumed 2e14 FLOP/s per GPU about 230 hours, times 5 to 20 for overhead. A 5,000-trajectory pilot is about a tenth |
| Serving | one GPU node for the evaluation window | one adapter on one base model |
| Human review | hours per source | licence, terms and screening reviews |

Which driver dominates is unknown until Phase 2 measures C. Every change of
base model or tool contract repeats data, training and evaluation.

## Objections and answers

- The open traces use other harnesses and a single agent. Conceded: they do
  not teach Crucible's tools, roles or contracts. The Open-SWE-Traces paper
  reports a consistent penalty when the evaluation harness differs from the
  training one, and the Composer 2 report describes training in the same
  harness as deployment. Hence stage two, and stage one may be dropped.
- Training on graders teaches the model to satisfy reviewers. Partly
  answered: training admission needs an independent verifier, resolve rate
  counts only verifier-backed tasks, and Phase 7 has a gaming stop. The
  Dockerless paper reports that unfiltered trajectories did not improve its
  base model while a verifier-filtered quarter did.
- A small benchmark cohort, for example 15 tasks, cannot detect a modest
  gain. Conceded, nor may 100 held-out tasks. A harness fix or a settings
  change may remove the loop: accepted as Phase 1.
- The tuned model is a different arm and must be redone when the base model
  or tool contracts change. Conceded; break-even and the new-base check
  decide whether that cost is worth paying.
- The evidence comes from a different model than the candidate base, and the
  only measured rate is 0 of 8. Conceded; Phase 2 baselines both and stops if
  the yield is too low to buy data within the cap.

## Open questions

Is the generating model's full-gate yield high enough to buy data? How are
tool-less reviewers checked for careful review at low effort? If a thinking
base is chosen, is hidden reasoning a target, dropped, or shortened?

## References

- Open-SWE-Traces dataset card: https://huggingface.co/datasets/nvidia/Open-SWE-Traces
- Open-SWE-Traces paper: https://arxiv.org/abs/2606.16038
- Qwen3-Coder-30B-A3B-Instruct model card: https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct
- SWE-rebench-V2 dataset card: https://huggingface.co/datasets/nebius/SWE-rebench-V2
- SWE-bench paper: https://arxiv.org/abs/2310.06770
- SWE-Gym paper: https://arxiv.org/abs/2412.21139
- Dockerless paper: https://arxiv.org/abs/2606.28436
- Composer 2 report: https://arxiv.org/abs/2603.24477
- TRL `SFTTrainer`: https://huggingface.co/docs/trl/sft_trainer
- vLLM LoRA adapters: https://docs.vllm.ai/en/latest/features/lora.html
- SGLang LoRA serving: https://docs.sglang.io/advanced_features/lora.html
