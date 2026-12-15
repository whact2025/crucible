<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `programbench` — Run ProgramBench

ProgramBench asks for a command-line program to be rebuilt from its
documentation and an execute-only reference executable: the submission is a
source tree whose `./compile.sh` produces `./executable` in `/workspace`. This
command probes the reference, authors a candidate with the solution cascade,
captures it once, replays its build independently, and hands each issued
attempt to an evaluator that runs on another host. It never runs the
evaluator and claims no result for the suite: grades exist only once their
counts lines are ingested and a report is written from the ledger.

```bash
uv run crucible programbench --spec /path/to/programbench-corpus \
  --tasks-root /path/to/programbench/tasks --selection /path/to/selection.json --list

uv run crucible programbench --spec /path/to/programbench-corpus \
  --tasks-root /path/to/programbench/tasks --selection /path/to/selection.json \
  --implement --arm B --task-id <task> --tests-revision <revision> \
  --budget-usd-per-task 20 --budget-usd 20 --lifecycle-out /path/to/lifecycle.jsonl \
  --exploration-safety /path/to/exploration-safety.json
```

## Modes

Exactly one mode flag is required.

| Mode | Required options | Effect |
|---|---|---|
| `--list` | `--spec`, `--tasks-root`, `--selection` | Prints the verified selection (development task first, then the scored tasks), one line per task. Opens no run. |
| `--dry-run` | `--spec`, `--tasks-root`, `--selection` | Prints the settings and the steps each selected task would take. No Docker, no model, no run. |
| `--implement` | `--spec`, `--tasks-root`, `--selection`, `--task-id`, `--arm`, `--tests-revision`, `--budget-usd-per-task`, `--lifecycle-out` | Runs the selected tasks serially under one run. |
| `--ingest` | `--spec`, `--line-file` | Binds one evaluator counts line to its attempt. |
| `--freeze {selection,cascade}` | `--spec`, `--settings-file`, `--selection`, `--tasks-root` | Records a frozen settings document in the evaluation ledger, creating the ledger first when it is absent. |
| `--report OUT` | `--spec`, `--arms` | Writes the paired suite report from the ledger to `OUT`. |

`--selection` names a selection record. The command recomputes the selection
from the task files under `--tasks-root` and refuses the run on any difference
in its identity, so a selection cannot drift between runs. `--task-id` limits
listing, dry run and implementation to the named selected tasks; an id that is
not selected is refused.

## Arms

`--arm` labels the run and decides how a task is authored.

- `B`: exploration rounds, then the Architect cascade with the configured
  planner count (`--planner-count`, default 3) and the turn limit
  `--max-turns`. The adversarial breach phase is off and is recorded as off.
- `C`: one implementer call per task. It requires `--single-call`, and
  `--single-call` is refused for every other arm. No exploration runs:
  `--exploration-rounds` is forced to 0 and any other value is refused.
- `dryrun`: authored like arm B, under its own arm label, so that a
  rehearsal run never shares ledger entries with a scored arm.

A reply cut at the reply limit (OpenAI-compatible backend). A call that asks
to go on pays one turn for a cut reply without a tool call; the third such
reply in a row and the last turn end it with the max-turns signal, and at
the budget cap it ends as budget exhausted. A call that does not ask ends
with the max-turns signal at the first such reply. Before either, an
implementer call whose latest write is not yet
accepted gets the adapter's write-only turns: in the first third of its
turns one such turn, and one more if that turn holds no tool call or its
write is rejected; after the first third, one for every reply without a tool
call, up to its last turn. Arm C's one call asks for its whole call. In arms
B and `dryrun` the rule is the tier workflow's own ([Tier](tier.md)): the
implementer's first call for a slice, its incomplete-terminal recovery call
and its build-feedback retries ask; every other implementer retry (scope,
empty diff, declared file, declared test, review feedback, conflict
reconciliation) and every planner, critic, judge, review and explorer call
does not. An empty-diff or declared-test retry that ends on that signal fails
the slice; a declared-file retry that ends so with the file still missing is
followed by that file's second attempt. Two exceptions come from the shared
code: a review whose verdict is only such a cut is asked once more as a
fresh call (a planning-family review only on an exact GLM-5.3 model id),
and a plan-competition planner draft keeps a forced answer that finished
after the cut and passes its check. The settings record the rule's name as
`cut_reply_rule`.

`--exploration-rounds` (0 to 6, default 6) bounds the explorer rounds per task.
Above 0 it requires `--exploration-safety`: a JSON file with schema
`crucible.programbench.exploration-safety.v1` that states for each task whether
the program starts commands named in its input. A task is explored only when
its entry says it does not; otherwise only the fixed seed probes run.

The explorer is called inside the command's own run, so with
`--backend-limit-mode` its provider-limit state belongs to the run, not to a
task: a limit that is revoked during one task's exploration also ends
exploration for the tasks that follow in the same run. The Architect and
single-call children each keep their own. Run one task per invocation where
that matters.

The explorer role returns probe descriptions as data. Workflow code checks
them against a closed schema and runs them; no model role executes anything,
and no command string comes from a model or from task metadata. The reference
executable runs only in reference-probe containers, and the candidate builds
only in containers that never hold the reference. Every route whose adapter
would take in project instruction files is refused before any task starts
(`programbench_routing_refused`).

## Task lifecycle

For each task, under a per-task lease so that two processes never run one
task:

1. A storage lease on an empty leased root.
2. Pull and pin the task image. With `--image-digests`, the resolved
   `repo@sha256:<hex>` reference must equal the file's entry for the task.
3. Derive a reference image that keeps the reference executable outside
   `/workspace`, and export a read-only pristine copy of the documentation
   tree.
4. Populate the authoring workspace without the reference executable and
   without top-level names the submission archive would refuse.
5. Write the per-task starter Spec into the task's own Corpus. No text a
   model reads names the task.
6. Run the seed probes, then the exploration rounds, each batch in a fresh
   reference-probe container, and materialise the observations for the
   authoring roles.
7. Author: the cascade with a differential probe gate (arms B and
   `dryrun`), or the single call (arm C).
8. Capture the candidate once, after the writer has settled, and build the
   deterministic submission archive.
9. Replay: build the archive in a fresh container of the task image without
   network, then run the integrity checks on what the build wrote.
10. Hold the task, or issue one evaluation attempt in the ledger and write
    its dispatch bundle.
11. Copy evidence out of the leased root, release, remove and retire the
    lease, and tear down every container and the derived image.

`--task-wall-seconds` (default 21600, at most 604800, seven days) is the
solver's wall clock for one task. It ends at the capture: a candidate captured
in time is replayed and, if not held, issued even when the replay ends later,
and the overrun is recorded. The overrun is measured when the task ends,
before its clean-up; the clean-up's own time is `cleanup_seconds`.

Every step checks the clock before it starts, and every step that takes a
timeout is cut to the time left. A role call in flight is not interrupted: it
runs to its own end, bounded by its wall cap cut to the time left when
authoring started. After the deadline no later tier starts (a tier
checkpoint stops the Architect's walk), and a gate run that ends after the
deadline without a judged verdict (a build cut, a failed build, a failed
probe) reports the deadline, so no implementer retry follows it. Some calls
can still start after the deadline, inside the tier that was running: after
a gate that passed in time, the reviewer (and one re-ask of a gating review
that doubts its coverage), a review-repair implementer call and the next
slice's implementer; and an implementer retry after an empty diff (at most
24 turns), which no gate precedes. Each of these except a final reviewer and
its re-ask then meets a gate that refuses at once. Independently of the task
deadline, the backend bounds one request of a role without tools (the
review, critic and judge roles): the larger of twice the longest served
request measured (243.1 s) and the request's output limit at 86.3 tokens per
second, rounded up to a minute, which is 540 s at output limits of 16384 and
32768 tokens. The bound applies only when it is shorter than the call's
remaining wall. A request that reaches it is not retried: the call ends as a
stop with reason `deadline` and limit `request_bound`, and its accounting is
marked incomplete. Once the deadline has expired, nothing is
issued and no hold is recorded: a seed batch or an explorer answer cut off by
it, an authoring call that failed after it, and an archive that raised after
it all end the task `task_deadline_expired` with the expiry recorded. The
capture and the archive still run as evidence after an authoring call that
ended after the deadline, and an explorer answer that returned after it is
recorded before the task ends.
`--budget-usd-per-task` caps exploration and authoring together;
`--budget-usd` is the aggregate, and no task starts once it is spent.

### Interrupts and termination signals

A Ctrl-C (SIGINT) ends the task in flight at the step it reached. A role
call in flight is not waited for. The task's clean-up then runs as at any
other ending: containers are torn down, evidence is copied out, the lease is
released and retired, and the derived image is removed. The task ends
`task_interrupted`. Its summary and its lifecycle row say so, and the row
charges the attempt's wall time. Once a model was called, the task's cost is
marked incomplete, because the call in flight was paid for an amount nothing
recorded. Nothing is issued or held for the task (when the interrupt lands
after the ledger was written, resume trusts the ledger). The interrupt then
ends the run: it is `cancelled`, `summary.json` keeps the rows of the tasks
that ran with `halt_reason` `interrupted`, `tasks_selected` and
`tasks_not_started`, and the run's `cost_usd` is the sum of those rows,
marked `cost_usd_is_lower_bound`. `accounting_debt` is true when a row's
cost is incomplete. The command exits by the interrupt.

SIGTERM and SIGHUP do the same while an implement run is open, but only
where their handler was the default when the run started. A run started
with a signal ignored (for example under `nohup`) keeps ignoring it.
`summary.json` names the signal in `signal` (`null` for a Ctrl-C). SIGKILL
cannot be handled: the attempt's row stays `running` and its containers,
derived image and lease stay until the next invocation.

During the clean-up, one more interrupt or termination signal is logged and
deferred, and the clean-up goes on. A second one abandons the clean-up.
A terminal's Ctrl-C or hangup goes to the whole foreground process group:
the command's own Docker clients run in a session of their own and do not
receive it. The stop of the authoring container goes through the shared
DeepSWE container code, whose client does receive it; a stop cut that way is
logged, and the labelled kill that follows still ends the container.
Whatever it did not reach is left to the next implement invocation of the
same `--spec`. Its preflight removes the containers and derived images of
attempts whose process is gone, then asks the quota helper to retire every
lease whose owner is gone. A task whose final row was not written is resumed
as a crashed attempt. An interrupt that arrives during the clean-up of a
task that ended on its own keeps that task's result and stops the run after
the clean-up.

A `task_interrupted` task reruns only with `--rerun-reason`, even when the
interrupt came before any model call. A rerun gets the whole per-task budget
again. The earlier attempt's spend stays recorded in its own run directory and
is not charged against the rerun.

## Storage

Implementation requires a kernel storage quota helper (see the
[benchmark operator guide](../BENCHMARKS.md)); without one a task ends
`storage_quota_unavailable` before anything is pulled. Each task's leased root
lies below the run directory, so place the `--spec` Corpus under the helper's
allowed root. `--storage-limit-mb` (default 8192 MiB) is the lease of one
task and covers the populated workspace, the probe and gate files, the
captured candidate and the replay; a task that passes it, or leaves it full
(where the kernel bounds the lease, a writer is refused before it can pass
the limit), ends `storage_quota_exceeded`. This takes precedence over every
status except `submitted` and `integrity_held`, `task_deadline_expired`
included; the expiry stays in the task's `deadline` record. On a host whose quota helper bounds a lease with a
memory file system, everything written under the leased root is charged to
the memory of the container that writes it, so raise `--memory-mb` by
`--storage-limit-mb`. `--cpus` and `--memory-mb` (defaults 8 and 16384 MiB)
apply to each task container. `--skip-disk-check` skips only the free-disk
floor checks, never the per-task lease.

## Dispatch and ingest

An issued attempt writes `tasks/<task key>/evidence/dispatch/` in the run
directory: `submission.tar.gz` (its sha256 is the attempt's archive hash),
`attempt.json`, `shim-argv.json` (the evaluator shim's arguments, with
placeholders for the archive, quarantine and evaluator-ledger paths that the
operator fills on the evaluating host) and `task-image.json` (the full pinned
image reference to pull there). Nothing in the bundle is secret. The evaluator
runs only where an operator starts the shim, against the tests revision given
by `--tests-revision`.

Ingest is a separate invocation: `--ingest --line-file F` reads the one counts
line the shim printed (at most 8192 bytes), binds it to its attempt by nonce,
task, arm, archive, image, versions and shim hash, records the evaluation in
the task's Corpus, and compares the evaluator's executable hash with the
replay's. When they differ, the pair is held for review and counts as 0 in the
report until it is resolved. A refused line ends `programbench_ingest_refused`.
The replay makes its one Git commit with the evaluator's text (branch, author,
committer, both dates and message). When both sides run Git as the same user
with the same environment and configuration, the commit id and time are the
same, so a build that writes them into the program no longer differs between
the two sides for that reason. The evaluator's other set-up differences (a
login shell and the image's default user for the seed, its network and init
process, no memory limit) are not repeated.

`--freeze` records the frozen selection or cascade settings before scored
attempts are issued. `--report OUT` writes the paired suite report for
`--arms`, with `--usage-file` for usage rows; held pairs count as 0 and are
flagged. The report is built from the ledger alone; the report run's outcome
in `summary.json` carries `pricing_identity` (`null`) and
`pricing_identity_unbound`, the reason no pricing identity is bound.

## Statuses

Task statuses (`summary.tasks[].status` and lifecycle rows):

| Status | Meaning | On resume |
|---|---|---|
| `submitted` | An attempt was issued and its bundle written. | Kept, never rerun. |
| `integrity_held` | The archive, replay or integrity checks refused the candidate; a hold is in the ledger. | Kept, never rerun. |
| `no_candidate` | The candidate has no `compile.sh`. | Kept. |
| `task_deadline_expired` | The wall clock ended the task before the capture completed. | Kept. |
| `budget_exhausted` | The per-task USD cap ended the task before authoring. | Kept. |
| `storage_quota_exceeded` | The storage lease tripped, or was full when the task closed. | Kept. |
| `cascade_error` | Authoring raised, a child outcome was unreadable, the capture settlement was unproven, or the ledger refused. | Rerun only with `--rerun-reason`. |
| `task_interrupted` | A Ctrl-C, or SIGTERM or SIGHUP where its handler was the default, ended the task; its clean-up ran. | Rerun only with `--rerun-reason`. |
| `setup_failed` | A step before any model call failed. | Rerun. |
| `storage_quota_unavailable` | No quota helper. | Rerun. |
| `task_lease_busy` | Another process holds the task's lease. | Rerun. |
| `cleanup_failed` | Teardown, release or retirement failed; the host needs attention. | The task result stands. |

The implement run ends `programbench_complete` only when every task is
`submitted`. Otherwise its status is the first that applies of
`cleanup_failed`, `tasks_failed` (a `cascade_error` or a `task_interrupted`),
`retryable_tasks_failed`, `aggregate_budget_reached` or
`aggregate_budget_exceeded`, `cost_incomplete`, and the task statuses
`task_deadline_expired`, `storage_quota_exceeded`, `budget_exhausted`,
`integrity_held` and `no_candidate`. A run that ends before any task starts is
`dataset_missing`, `dataset_invalid`, `no_tasks_matched`, `setup_error`,
`programbench_routing_refused`, `container_runtime_required` or
`container_preflight_failed`. An interrupted run is `cancelled`, and one
that another exception ends is `failed`. Both keep the task rows so far and
a lower-bound cost. The other modes end `programbench_ingested`,
`programbench_ingest_refused`, `programbench_freeze_recorded`,
`programbench_report_written` or `setup_error`.

`--lifecycle-out` holds one row per attempt and is read again on resume. A
resumed task is charged the wall time its earlier attempts used.
`--rerun-reason` is a recorded reason that lets a `cascade_error` or
`task_interrupted` task, an
attempt that ended without a final row (a killed process), or one whose
recorded identity drifted, run again. A killed attempt's mutation journal
stays in the task's Corpus for good, armed, as evidence of the crash. The
journal's recovery admission knows a workspace by its root's device and
inode alone, and a memory-backed lease can give a rerun's new checkout the
same pair again, so a rerun makes its authoring directory with an identity no
journal or clean-up receipt of the task Corpus names: a new directory whose
identity is named is set aside in the leased root (it goes with the lease)
and another is made. The tries are bounded (the number of recorded identities
plus two, at most 64), so a task killed more than about 62 times ends
`setup_failed` at the populate step; any record whose identity cannot be read
does too. Before any task starts, an implement
run collects what attempts of the same `--spec` whose process is gone left
behind: their containers and their derived images. It then asks the quota
helper to reconcile, which retires every lease on the host whose owner is
gone, whatever its `--spec`. A failure of any of these ends the run
`container_preflight_failed` before any task starts.

## Result files

- `result.json`: the run status, duration, cost and, on failure, the error
  kind and message.
- `summary.json`: `workflow`, `status`, `error` (the run's error message, or
  `null`), `mode`, `arm`, the frozen `settings` (deadline, breach off,
  planner count, turn limit, exploration rounds and share, exploration-safety
  hash, routing rule and fingerprint, storage limit, cpus, memory, budgets,
  driver and shim hashes, tests revision, selection identity, patch and
  gate-evidence byte caps, `pricing_identity` (`null`) and
  `pricing_identity_unbound`, the reason no pricing identity is bound),
  `halt_reason`, `cost_total_usd`, `cost_incomplete`, the top-level record ref
  lists (`observation_batch_refs`, `submission_archive_refs`,
  `integrity_report_refs`, `attempt_refs`) and one entry per task: status,
  image reference and digest, reference hashes, deadline, wall time, overrun
  and clean-up time, `authoring_identity` (how many workspace root identities
  the task Corpus records, how many new authoring directories were set aside
  because their identity was one of them, and those identities), exploration
  and gate rounds, cascade, capture, archive,
  replay and integrity results, attempt nonce or hold, storage settlement,
  cleanup, record errors (for example gate evidence that could not be copied
  out of the lease) and costs. A task's `cost_incomplete` is true when its
  total may miss spend: an authoring call that raised or was interrupted, an
  explorer call whose settlement raised, an interrupt after a model call, or
  a server error that a call recovered from. A call whose only lost attempts
  are server-error replies without usage (500, 502, 503, 504 or 529), each
  followed by a served retry of the same request, is no longer ended: it
  goes on at a bounded worst-case debit and can still produce a candidate,
  but the task is marked `cost_incomplete` and the run halts after it. Any
  other lost attempt (a 429, 408 or 409 reply, a connection or timeout
  error, a mixed chain, an unrecovered chain, a served retry above the
  bound, a request without a price row), a review reviewed in chunks, or the
  backend-limit mode still ends the call on accounting. Its
  `cost_usd` is then not one figure: the authoring part is the observed
  spend (a lower bound), the explorer part includes the worst-case debit (an
  upper bound), and the range of the authoring part is in the child
  summary's `server_error_cost_bound`, not in the task row.
  For ingest, freeze and report the summary carries the operation's outcome.
  When an interrupt or another exception ends an implement run, `summary.json`
  is the run's failure summary. It has the generic `status`, `workflow`,
  `cost_usd`, `error_kind` and `error_message`, the same task rows and
  record refs, `tasks_selected`, `tasks_not_started`,
  `cost_usd_is_lower_bound` (true), `accounting_debt` and `signal`.
- `outcome.json`: the typed terminal outcome classified from the run status,
  with the record refs from the summary.

## Options

`uv run crucible programbench --help` reports accepted values, defaults and
the mode each option belongs to.

| Option | Purpose |
|---|---|
| `--arm` | Arm label of the run: `B`, `C` or `dryrun`. |
| `--arms` | Arms the report compares (`--report`). |
| `--backend-config` | Explicit closed routing YAML overriding discovery. |
| `--backend-limit-deadline-seconds` | Finite positive monotonic deadline for each provider invocation; pair with limit mode. |
| `--backend-limit-mode` | Explicit strict or diagnostic provider-limit admission; pair with the invocation deadline. |
| `--budget-usd` | Aggregate USD budget of the run; no task starts once it is spent. |
| `--budget-usd-per-task` | USD cap of one task, exploration and authoring together. |
| `--cpus` | CPUs of each task container (default 8). |
| `--diagnostic-cost-policy` | Refused: ProgramBench runs admit no diagnostic cost interval. |
| `--dry-run` | Print the settings and planned steps per task; no Docker, no model. |
| `--exploration-rounds` | Explorer rounds per task, 0 to 6 (default 6; 0 with `--single-call`). |
| `--exploration-safety` | Exploration-safety file; required when `--exploration-rounds` is above 0. |
| `--freeze` | Record a frozen `selection` or `cascade` settings document in the ledger. |
| `--image-digests` | JSON object mapping each task id to its full `repo@sha256:<hex>` image reference. |
| `--implement` | Run the selected tasks serially under one run. |
| `--ingest` | Bind one evaluator counts line to its attempt. |
| `--lifecycle-out` | Lifecycle JSONL: one row per attempt, read again on resume. |
| `--line-file` | The evaluator counts line (`--ingest`). |
| `--list` | Print the verified selection and exit. |
| `--max-turns` | Turn limit of every planner and implementer invocation (default 90). |
| `--memory-mb` | Memory of each task container in MiB (default 16384); raise it by `--storage-limit-mb` where a memory file system bounds the lease. |
| `--planner-count` | Independent plans per task (default 3). |
| `--report` | Write the paired suite report from the ledger to the given path. |
| `--rerun-reason` | Recorded reason that lets a `cascade_error` or `task_interrupted` task, or a drifted one, run again. |
| `--selection` | Selection record; recomputed from `--tasks-root` and refused on any difference. |
| `--settings-file` | The settings document (`--freeze`). |
| `--single-call` | Author with one implementer call; required for arm C and refused otherwise. |
| `--skip-disk-check` | Skip the free-disk floor checks; the per-task lease still applies. |
| `--spec` | Workspace Corpus: the ledger, the per-task Corpora and the runs live below it. |
| `--storage-limit-mb` | Storage lease of one task in MiB (default 8192). |
| `--task-id` | A selected task to run or list; repeatable. |
| `--task-wall-seconds` | Wall-clock limit of one task in seconds (default 21600, at most 604800). |
| `--tasks-root` | Directory of the task files. |
| `--tests-revision` | Revision of the hidden tests the attempts are issued against. |
| `--usage-file` | Usage rows for the report. |

## Evidence

Read `outcome.json`, `result.json` and `summary.json`, the per-task Corpora
under `<spec>/programbench_instances/<arm>/`, and the ledger before claiming
anything. A submitted task is not a graded task, and a cascade's return code
or gate verdict is not a grade. Source:
[workflows/programbench.py](../../workflows/programbench.py).

## Exit status

| Code | Meaning |
|---|---|
| `0` | Listing or dry run succeeded; every implemented task was submitted and cleaned up; or ingest, freeze or report succeeded. |
| `1` | Any task not submitted, a budget or cost halt, an unknown task id, a missing or invalid dataset, setup error, a failed container preflight (`container_preflight_failed`), or a refused ingest, freeze or report. An interrupted run returns no code: the interrupt propagates after the clean-up. |
| `2` | Invalid CLI input, a selection refused by listing or dry run, a refused route, or no container runtime. |
