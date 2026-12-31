<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# Running the benchmark suites

SWE-bench Verified and DeepSWE use the same default solution-building cascade.
Each suite defines its own dataset, submission and verifier contracts. Only
DeepSWE offers the `--single-call` comparison and its `--kept-suite-retry`
follow-up. Both bypass planning. Start with one explicitly selected task and
inspect its evidence before increasing the cohort.

## Prepare the execution host

| Requirement | What must be ready |
|---|---|
| Linux development environment | A non-root account with nonzero uid/gid, Python 3.12+, uv, Git, the current Crucible checkout, and its sibling Assay dependency. Run `uv sync --extra codex-app-server` from Crucible; the extra installs `codex-app-server-sdk`, which the legacy app-server Codex route (the built-in route) needs and which is not installed by default. |
| Container runtime | A reachable Linux Docker daemon, registry access to the suite images, and permission to create, inspect, execute, and remove managed containers. |
| Runtime tools | The selected backend's authenticated CLI/session or environment credentials; independently locked workers when the selected route requires them. Contained test execution also needs `cc` and static-linking support to build its supervisor. |
| Dataset | A local SWE-bench Verified JSON/JSONL file, or the complete DeepSWE tree with `tasks/manifest.json` and its task files. The workflow does not fetch the dataset. |
| Capacity | CPU/memory appropriate to the selected images, space for images and checkouts, and a quota-capable filesystem for writable task data. The 10 GiB free-disk guard is a minimum admission check, not a capacity estimate. |
| Kernel storage quota | An operator-installed helper selected by `CRUCIBLE_QUOTA_HELPER`, with durable reservation/release/retirement support for every monitored path. Both suites require it for implementation; a polling-only quota is insufficient. |

The bundled [quota helper](../scripts/crucible_quota_helper.py) uses a dedicated
ext4 mount with the `project` feature and `prjquota` option. Its root-owned
configuration defines `allowed_root`, a ledger outside that root, and the
project/inode limits. Lease paths must be strict descendants on the same mount.
Installing or configuring that privileged service is an operator setup step;
setting the environment variable alone does not establish quota support.

Place the DeepSWE Corpus under the configured quota root: its task workspaces,
logs, and private verification state live below run directories. For SWE-bench,
put `--repo-cache-dir` there as well; isolated authoring checkouts are created
beneath its `_worktrees/`. Without a cache directory, SWE-bench uses the process
temporary directory, which must satisfy the same quota contract. Do not put
unrelated jobs inside a leased task directory.

Images are pulled and resolved to immutable repository digests before managed
containers start. An unavailable or unverifiable digest is a setup failure.
Authoring containers have no network, a read-only image root, explicit writable
mounts, non-root task execution, and resource limits. Image dependencies must
already support public development checks without network installation. Hidden
test material stays outside authoring containers and model tools.

DeepSWE task images are built for root, while their containers (authoring,
gate, rendering and hidden grading alike) run as the host's non-root uid. For
that uid, each container sets `USER` and `LOGNAME` to the fixed name `crucible`
and leaves out of the image's `PATH` the entries in or through `/root`, which
that uid cannot search; the staged Rust and Go tool folders stay. A container
that runs as root is started unchanged.

Choose a route from the [SWE-bench profile catalog](../products/swebench/backend_profile_catalog.yaml)
or [DeepSWE profile catalog](../products/deepswe/backend_profile_catalog.yaml).
Pass the selected route's YAML file to `--backend-config`. The catalog itself
is an index. The two implementation examples below select Codex with
`gpt-6-astra` and `chatgpt_session`. Leave `CODEX_HOME` unset for this profile.
Use the native Codex executable or its canonical launcher and an authorized
ChatGPT login in `~/.codex/auth.json`.

Install any worker required by your chosen route. A diagnostic profile remains
non-promotable even if it returns a patch. DeepSeek construction templates require
[provider-free binding](workflows/backend_config_bind_deepseek.md).

## Select and inspect one task

Run from the Crucible checkout. Substitute the local dataset paths and quota
root in these examples. `--list` invokes neither a model nor a hidden verifier.

```bash
uv run crucible swebench --spec /data/crucible-benchmarks/swebench-one \
  --dataset /datasets/verified.json --limit 1 --list

uv run crucible deepswe --spec /data/crucible-benchmarks/deepswe-one \
  --dataset /datasets/deep-swe/tasks/manifest.json --limit 1 --list
```

Copy the selected identity into the relevant variable, then dry-run that exact
selection:

```bash
SWEBENCH_INSTANCE_ID='<listed-instance-id>'
DEEPSWE_TASK_ID='<listed-task-id>'

uv run crucible swebench --spec /data/crucible-benchmarks/swebench-one \
  --dataset /datasets/verified.json --instance-id "$SWEBENCH_INSTANCE_ID" \
  --dry-run

uv run crucible deepswe --spec /data/crucible-benchmarks/deepswe-one \
  --dataset /datasets/deep-swe/tasks/manifest.json --task-id "$DEEPSWE_TASK_ID" \
  --dry-run
```

SWE-bench dry-run writes empty-patch predictions. DeepSWE dry-run prints its
task plan. Neither proves Docker, image, quota, runtime, model, or verifier
readiness, and neither is benchmark success.

## Run the authorized task with an explicit budget

These commands can incur model charges. Preflight, checkpoint reuse and
candidate eligibility determine whether the run calls a model or reaches
evaluation. Run only the suite and route authorized for the task. The example
USD limits give no assurance of completion.

```bash
uv run crucible swebench --spec /data/crucible-benchmarks/swebench-one \
  --dataset /datasets/verified.json --instance-id "$SWEBENCH_INSTANCE_ID" \
  --repo-cache-dir /data/crucible-benchmarks/swebench-cache \
  --backend-config products/swebench/backends_codex_astra.yaml \
  --budget-usd 20 --budget-usd-per-instance 20 --implement

uv run crucible deepswe --spec /data/crucible-benchmarks/deepswe-one \
  --dataset /datasets/deep-swe/tasks/manifest.json --task-id "$DEEPSWE_TASK_ID" \
  --backend-config products/deepswe/backends_codex_astra.yaml \
  --budget-usd 20 --budget-usd-per-instance 20 --implement
```

Aggregate and per-task budgets are separate. Enforcement strength depends on
the exact adapter; an indivisible provider response can overshoot a
post-response spending guard. Do not disable pristine verification, scope,
settlement, or quota requirements to get past a setup failure. DeepSWE's disk
override bypasses only free-disk admission, never its quota requirement.

A recovered server error on the OpenAI-compatible route is booked at a stated
worst case instead of stopping the run. This applies to every route of the
OpenAI-compatible backend, charged routes included. When a request gets a
retriable 408, 500, 502, 503, 504 or 529 reply that carries no usage, and the
adapter's own retry of that request is served, the lost attempt is booked at an
upper bound computed
before the send: the UTF-8 bytes of the request body plus an allowance of 8,192
tokens at the route's uncached input rate, plus the sent `max_tokens` at its
output rate. That worst case is debited from the task and aggregate budgets
before the run goes on; if it exceeds what is left, the run ends on budget.
Before this, any discarded attempt that may have been billed made the call's
accounting incomplete and stopped the run; that rule is changed for this case,
because such a reply to a stateless request whose output limit was sent has a
grounded upper bound, which other unknown attempts do not, save the one kind
of attempt lost with no HTTP status that is bounded below. A 408
request-timeout reply is bounded like a 504 gateway time-out: both are the
route's reply to a sent request. Every other unknown still stops the run on
accounting: a 409 reply, a connection or timeout error (save the call-wall
bound of a cascade implementer call and an attempt lost on the SDK's own send
failure whose retry is served, both below), a server-error or 408
reply that carries usage (that
usage is booked as reported), an unrecovered or mixed retry chain, a served
retry larger than the bound, and a missing price row or output limit. A 429
reply is not among them: the adapter waits it out and retries, and it is not
booked as a lost attempt. A
recovered server error inside a review whose sources are too large for one
prompt, so that they are reviewed in chunks, still stops that review on
accounting. Under `--backend-limit-mode` such a call still revokes. On a zero-rate route the
bound is 0 USD, so the count of lost attempts is the only signal.

The adapter waits on 429 replies from an allowance of its own for each
request: the wait the reply asks for, or 4 seconds doubling, at most 60
seconds a wait, 8 waits and 300 seconds in all, the same for every role and
route. When the allowance is spent, the 429 ends the call as a transport
error with status 429, which the workflows treat as any transport stop: the
step is restored, and the tier's one recovery call or the attack phase's one
re-ask of the Test Author may follow under their existing rules. Every reply
of that last request was a 429 read from the reply itself, a refusal before
service, so the request is booked as a zero (a `usage` event
`http_429_unserved:<number of 429 replies>`) and the call keeps the
accounting of its served requests: complete when each of them reported its
usage. This holds for the final-answer request that a turn limit forces as
well: when that request's allowance is spent with nothing else of the call
unknown, the call ends on its 429 transport error with complete accounting,
not on the turn limit, so a partial answer is never handed on as a complete
turn-limit result; when anything else is unknown, the turn-limit stop stays
incomplete as before. Before this change, such a call was booked as incomplete and stopped
the run on accounting; the waits themselves are unchanged, and only the end
of a call whose allowance is spent changed. A 429 beside any other unknown
in the same call (a connection, timeout or status-less error, a 408 or
server-error reply even when bounded, a 429 whose own reply does not report
429, a served reply without usage) keeps the call incomplete as before, and a
wall or stop reached during a 429 wait ends the call as any wall or stop
does. For each 429 reply, the call's `sdk_<seq>_openai_compat.json` record
keeps `result.rate_limit_replies`: the wait the reply asked for, as read and
before any cap (`null` when it named none), and the reply's rate-limit
headers (names starting `x-ratelimit-`, `x-rate-limit-`, `ratelimit` or
`retry-after`) whose name has no part naming an account, key, organization,
project, user, team, tenant, owner, customer, partition or id, and whose value
is a number, a duration, an HTTP date or a list of counter items; any other
header is left out. It is record only: nothing books, waits, retries or
decides on it, and a call without a 429 reply writes the same record as
before.

When the call's wall deadline ends an OpenAI-compatible tool-loop call while a
request is in flight and the client gives up on that request's timeout, the
request is recorded at an upper bound computed before it was sent: the
serialized request plus the same 8,192-token allowance, every input token at
the highest input-side rate of the route's price row (uncached, cache write or
cache read), plus the sent `max_tokens` at the output rate. The trace gets one
`usage` event `call_wall_bound:<input bound tokens>:<output limit tokens>`
right before the wall's `limit` `deadline` event, and the result's usage
carries the bound as its last cost-bound segment under the policy
`openai-compat-call-wall-unanswered-request-upper-bound-v1`, after one exact
segment for each served reply. The call still ends as a transport timeout
with its accounting incomplete: the bound is never made exact and never
counted as known usage. Nothing is
recorded when anything else of the call is unknown (the same rule as a spent
429 allowance above), when no reply of the call was served, when the call
already holds a retry or a server-error bound, when the wall falls during a
429 wait, a retry backoff or between requests, when a reply or an error
arrives after the wall, or for a single-shot request, a final-answer request,
a cancellation or a request's own time bound.

Policy change: when the wall falls between requests of such a call, with no
request in flight, at least one reply served, the last request served with
its usage and nothing else of the call unknown (the same rule), no bound is
recorded and the call is booked complete: its served replies are its whole
cost, its trace is unchanged, and it ends as a non-retriable transport
timeout, classed as the transport stop it is rather than as incomplete
evidence. This includes a wall that falls just after a final-answer or
re-ask reply was served. Before this change such a call stayed incomplete and
stopped the run on accounting. Any stop after a request was sent and before
its reply (a request in flight, its 429 wait or retry backoff, a final-answer
or re-ask request that faulted or was not yet sent), a wall before any reply,
a call holding a discarded attempt, a served reply without usage, a
server-error bound or a lost request, a single-shot request and the direct
tool loop stay incomplete as before.

Only a cascade implementer call admits that bound. The cascade's task budget
ledger replays the recorded bound against the call's trace and price row when
the call settles, and the tier's, the Architect's and the sweep's cost
accounts admit it only while that ledger does (its authority not revoked). An
admitted bound is debited from the task and aggregate budgets at its upper end
(the served replies plus the bound) and reported apart from the observed cost
and from recovered server-error bounds, as `call_wall_cost_bound` and
`call_wall_bounds_by_call` in the cost summary; the run goes on, and if the
bound exceeds what is left, the run ends on budget. That changes, for this
case, the rule above that a timeout error stops the run on accounting (an
attempt lost on the SDK's own send failure whose retry is served is the other
exception, below). Every other role, the single call (`--single-call`) and
planning keep the recorded bound as unknown usage and stop on accounting as
before; the bound is
neither complete nor admitted in the plan competition. A recorded bound that
does not replay at the ledger revokes the ledger and stops the run on
accounting as before; under `--backend-limit-mode` it does not replay, since
that mode adds its own trace event before the terminal. A call with nothing
recorded (every case listed above, a wall during a 429 wait among them) stays
incomplete and stops on accounting as before, save the wall between requests
booked complete above. After an admitted wall the existing transport policy
applies: a main implementer call gets the tier's one recovery call. A
build-feedback retry ended by an admitted wall keeps the step's gated prior
where the tier keeps a retry ended by a typed limit (a single-slice benchmark
tier; see the tier workflow); otherwise the whole step, its gated first
version included, is restored and the slice is a transport failure
(`all_slices_transport_failed`, or `incomplete_transport_failed` when another
step of the tier landed), as a build retry whose 429 allowance is spent
already ends.

Policy change, for the cascade: a tool-loop call whose wall falls between
requests with nothing unknown is booked complete (above), so the paths that
already exist for a transport stop with complete accounting take it where the
run stopped on accounting before: a main implementer call gets the tier's one
recovery call, a build-feedback retry keeps the gated prior where the tier
keeps a typed limit, a Test Author or Defender call is restored and takes its
one re-ask, and a planner call ends that planning attempt as a protocol
failure, never a draft. With `--single-call` the call still restores its
workspace and leaves no candidate; its `single_call_classification` reads
`hard_fail_transport` instead of `hard_fail_incomplete_evidence`, and its row
reads `cost_incomplete: false`.

When the call's wall deadline or a stop ends an OpenAI-compatible call while a
request raised, the call's `sdk_<seq>_openai_compat.json` record keeps
`result.stop_exception`: the caught exception's class, its cause's class, the
request phase (`connect`, `write`, `read`, `pool`, or `unknown` when the
exception and its causes hold none of the HTTP client's typed timeouts) and
whether a response had arrived (`null` when the code cannot tell; a read
timeout cannot). It is there to show where an unanswered request was when the
call ended, for example whether it ever connected. It is diagnostic only:
nothing books, decides or retries on it, the call still ends as a transport
timeout or a cancellation with its usage unknown, and the run stops on
accounting as before unless the call-wall bound of its in-flight request was
admitted (above). It does not show whether the provider generated or
billed anything. Every other call writes the same record as before.

A request sent without tools as one completion (the judging and review
roles; not a tool loop) is handed its own time bound when that is shorter than
what is left of the wall: the larger of twice the longest served request and
its output limit at the slowest measured speed of a reply of at least 4,096
tokens, rounded up to a full minute, from a count of 1,275 served single-shot
requests on 2026-12-06, none longer than 300 seconds (243.1 seconds and 86.3
tokens per second; 9 minutes for output limits up to 32,768 tokens, 13 for
65,536). When the client gives up at this bound the call ends exactly as at
the wall, with the same result and no retry, and `result.stop_exception.limit`
reads `request_bound` instead of `call_wall`.

When an OpenAI-compatible request ends on a transport error with no HTTP
status (a connection or timeout error) and the adapter retries it, in a
request without tools, a tool loop or a final-answer request, the call's
`sdk_<seq>_openai_compat.json` record keeps `result.retry_exceptions`: one
entry for each such retried error of the call, in order, holding only the
class name of the exception's cause, the request phase (`connect_or_pool`,
`write`, `read_or_protocol`, or `unknown` when neither the exception nor its
causes is one of the HTTP client's exception classes for those phases) and
whether a response had arrived (`false` after a connect or pool failure,
`null` when the code cannot tell). The phase is never read from an error's
text, and the entry holds no text of an error. It is there to show where a
lost attempt failed, for example whether it ever connected. It is record
only: nothing books, budgets, retries or decides on it, the lost attempt's
usage stays unknown, the call stays incomplete, and the run stops on
accounting as before, save for the one kind of lost attempt that the next
paragraph books at a bound without reading this record.
`result.stop_exception` stays present only when a
deadline or a stop ends the call. A 429 or server-error reply adds no entry,
and a call without such a retry writes the same record as before.

When an OpenAI-compatible call is served a reply, in a request without
tools, a tool loop or a final-answer request, the call's
`sdk_<seq>_openai_compat.json` record keeps `result.reply_reasoning_tokens`:
one entry for each served reply of the call, in request order, holding the
count the reply reported as `usage.completion_tokens_details.reasoning_tokens`,
or `null` when the reply reported no such count or a malformed one (a detail
that is not a mapping or an object with the field, or a count that is not a
non-negative integer). An absent count is never written as zero. It is there
to show whether a reply cut at its output limit spent that limit on
reasoning; a route whose replies carry no such detail records `null` for
every reply. It is record only: reading it never fails a call, and nothing
books, bounds, retries or decides on it. A call with no served reply writes
the same record as before.

Every later request of an OpenAI-compatible tool loop carries the model's
earlier tool-call turns back to the provider. Each call's arguments now go
back in a canonical form instead of the text the model wrote: the object the
arguments parse to, restricted to the top-level parameters the tool declares
(values kept whole at every depth), written as compact JSON in the model's
key order, with no NaN or infinity and with any lone surrogate written as an
escape. The whole object goes back for a tool name outside the turn's tools,
for a name the turn's tools list twice, and for a tool whose parameters have
no `properties` object, allow other properties (an `additionalProperties`
other than `false`), or declare parameters through `patternProperties`, a
combinator, a reference or a condition. A schema that does not name
`additionalProperties` is read as closed, because the tools ignore arguments
they do not declare; names under `required` count as declared. Arguments that
cannot be read as an object (invalid JSON, trailing text, a value that is not
an object, an object encoded twice) and an object with no canonical form (a
NaN or an infinity among the kept values) go back as an empty object. The
echo is computed once per call and repeated unchanged in every later request
of the conversation; ids, names, the turn's text and any reasoning field go
back as before. The tool itself is handed exactly what it was handed before,
for every form of arguments, so no tool call is decided differently; the
model's history now shows the call as it was read, so its later replies may
differ. Every request after a tool-call reply can differ from before in the
bytes of those arguments (white space, escapes, undeclared keys), on every
route. A request the provider refuses for its content is still not sent
again, and this change does not promise that such a request is accepted.
The call's `sdk_<seq>_openai_compat.json` record keeps
`result.tool_call_arguments`: one entry for each tool call the loop received,
in order, with the received text's length, whether it parses as strict JSON,
its top-level type, the counts of undeclared, non-identifier and duplicate
keys, whether it holds a lone surrogate, how it was echoed and whether the
echo differs from the received text. When a call ends on a provider's HTTP
error reply, `result.error` also keeps the error's type and code as short
tokens (`unfit` for a value that is not one) and the request field the reply
names, rebuilt from numbers and a closed list of words and never past a
call's own arguments. Neither keeps a key, a value or the text of an error
message beyond what the record already held; both are record only, and
nothing sends, books, retries or decides on them. A call with no tool call
and no error reply writes the same record as before.

One kind of request lost with no HTTP status is now booked at the same worst
case as a recovered server error instead of stopping the run: an attempt that
ended on the SDK's own send failure (its connection error, or the time-out
error derived from it) in a request without tools, a tool-loop round or a
final-answer request, when the adapter's own retry of that request is served
and fits the bound, and nothing else of the call is unknown. The client is
built with no retries of its own and the request does not stream, so the
lost attempt was one request that generated at most once, within the same
pre-send bound whether it failed before it was sent, while it was written or
while the reply was read. The trace gets one `usage` event
`transport_loss_bound:<input bound tokens>:<output limit tokens>` right
before the attempt's `retry` event, and the bound travels under the same
policy as a server error, so the run's summaries, its row and its range
count such an attempt among the lost attempts with no field to tell the two
kinds apart (the trace event and `result.retry_exceptions` do). The run is
graded, its cost is shown as a range, and it is not rankable. The record
above is unchanged and nothing reads it for this. Everything else still stops
the run on accounting: a second lost attempt of any kind in the same call
(429 waits are not lost attempts), a retry that is not served or does not
fit, a missing price row or output limit, a served reply without usage, a
built-in connection, timeout or operating-system error that is not the SDK's
send failure, a status-less error that escapes a tool loop, an empty-reply
retry, a stop at the wall or at a request's own bound, and any other
adapter (the OpenAI-compatible backend and the `local` backend, which builds
the same adapter, both get the bound). The bound assumes one dropped
connection hides at most one billed request and that routes on this adapter
do not bill cache writes. It rests on the adapter's client sending one request
per attempt, its own retries being off; the HTTP client it uses by default
follows redirects and honours proxy settings from the environment, so a proxy
or a redirect that sends a request again is outside what the code can see.
An attack phase that would otherwise be marked not attacked still halts when
its attack role lost such an attempt: the bound does not widen that mark.

Both cascades default to three independent complete plans per task. Drafts run
concurrently, then each proposal receives deterministic checks and adversarial
review. Comparison selects a plan or proposes a synthesis that must pass fresh
review and validation. All branches, including failed proposals, consume the
same task allowance.

Requirement references must be exact excerpts of the task text. As runner
policy, a reference in any draft, synthesis or single-track plan that copied a
task sentence word for word but lost only whole backtick pairs or whole
double-quote pairs inside code spans, and matches one place in the task text,
is replaced by that exact span before the check (see the
[plan reference](workflows/plan.md)). It costs no model call. Each replacement
is recorded as a `plan_reference_repairs` artifact and counted under
`reference_repairs` in the task's Architect `summary.json`, for any planner
count, on every terminal the run writes itself (an uncaught exception's generic
failed summary carries it only inside `partial_summary`, when planning had
written a summary first); a competition's `plan_competition.json` also counts
them per draft. Where that gives no repair, a reference that copied one task
span word for word with only its quote characters substituted (straight,
typographic or low-9 double quotes, single quotes or backticks standing in for
one another, no quote dropped) is replaced by that span in the same way,
recorded apart as a `plan_quote_class_reference_repairs` artifact and counted
apart under `quote_class_reference_repairs` in the summary and
`quote_class_repair_count` in `plan_competition.json`. Anything else that is
not an exact excerpt still ends that draft before review.

A route whose strict structured replies (a forced draft reply, a correction,
a revision) carry no escaped double quote loses double quotes in requirement
references: the reply substitutes another quote character or drops the quote.
The repair maps a substitution, never a dropped quote, and the exact check
after it is unchanged. Such unmapped losses are a difference of that kind of
route, not of the planner's reading of the task: the summary and
`plan_competition.json` count, under `unmapped_reference_findings`, the
requirement-reference findings left after the repair on forced draft replies,
corrections and revisions, so that they can be read per arm.

Each planner is told the deterministic rules that reject a draft before review
(see the [plan reference](workflows/plan.md)); the rules themselves are
unchanged. DeepSWE's capture guidance asks for each cited `.gitignore` to be
named in the slice intent by its `reference_id` only. Every invalid read-only
reference is reported with its slice, reference id and path, so finding ids
and counts in validation verdicts differ from earlier runs, and a scope finding
now names the offending path in its targets.

Competition receives at most 40% of the task budget for drafts, reviews,
comparison, draft corrections, synthesis gates and plan revisions combined.
For a $20 task, that is at most $8 across planning roles, further bounded by
remaining funds and the development ledger. The total task allowance stays
$20. A draft that fails only deterministic checks gets one guarded correction
call (see
[Plan](workflows/plan.md)), paid from a per-draft share of 2.5% of the
planning budget (1 USD per draft at a 100 USD task) taken from the
synthesis-review share; DeepSWE allows its planner role three calls per
draft and one more (a draft, its correction, its revision; the synthesis
correction). A synthesis that fails only deterministic checks gets the same one
correction, paid from what is left of the synthesis-review share; DeepSWE
reserves a planner call for it, and when the development ledger denies it
anyway, planning ends `budget_exhausted`. When the reviewers sent every plan
back, one plan revision and its fresh review (see [Plan](workflows/plan.md))
are paid from what the synthesis-review share has left after the comparison;
DeepSWE's Critic and Judge call ceilings cover the revised reviews, and with
more than one planner their wall-clock ceilings are 3,600 s.
DeepSWE also retains its 50%
implementation/verifier reserve and 10% contingency. Adapter-specific spending
and settlement limits still apply; the split is not a guarantee that an
indivisible provider response cannot overshoot.

Use `--planner-count 1` only for an explicitly selected single-track diagnostic.
DeepSWE diagnostic cost pilots require it; DeepSWE still retains its task
budget reserves. SWE-bench's single-track override uses its existing cumulative
task cap without the competition's 40% partition. Listing and dry-run stay
provider-free. Competing plans require a positive finite effective task cap;
the suites do not reduce the planner count silently when funds are insufficient.

Size provider concurrency for the configured planner count. With the default
count, one active task can issue three draft requests, so two SWE-bench workers
can issue six. DeepSWE runs tasks serially but allows concurrent drafts within
the active task.
Convergence limits on active cells do not limit those nested requests. Planner
source-call and result-byte ceilings apply per planner: each competing draft has
its own ledger, so a task can dispatch up to the planner count times each limit.

DeepSWE's `--planner-output-limit-continuation on` (off by default) lets each
competing planner draft go on after a reply cut at its output limit without a
tool call, up to the adapter's bound of three consecutive cut replies, instead
of ending the draft on its forced closing reply; the reply that reaches the
bound still ends it that way. It then raises the planner role's cumulative
output allowance, to its call ceiling times its per-reply limit times four
(655,360 for three planners at 16,384), and multiplies its wall-second
allowance by the same four, from 3,600 s to 14,400 s, and is bound in the
task checkpoint. No per-reply limit, call count, USD share, review or
pre-review check changes, and with the setting off nothing changes. The
wall-second allowance
is a sum of the planner calls' elapsed times, checked before each planner
call, and drafts run side by side, so the sum can grow faster than the
clock. A caller that puts its own time limit on a whole run should set it
above the planner role's summed allowance when the setting is on. That alone
does not make the planner role's refusal come first: a planner call already
running goes on to its end, and the reviews and the rest of the run take
time of their own. See [DeepSWE](workflows/deepswe.md).

DeepSWE's `--planner-source-limit-closing-reply on` (off by default; only
with `--planner-output-limit-continuation on`) gives a competing planner draft
whose source call is denied at its source tool-call limit, when the call's
budget and time allow it, one closing request without tools, on a route served
by the tool-loop adapter, instead of ending the draft at the denial. The denied
call and the rest of its reply are not dispatched; the reply is kept only when
the strict plan decode accepts it as written, with no re-ask. No allowance,
limit or figure changes, and with the setting off nothing changes. See
[DeepSWE](workflows/deepswe.md).

## Inspect evidence and resume deliberately

Read the top-level `summary.json`, `result.json`, and `outcome.json`, then the
per-task summaries and saga-bound child runs. Check captured candidate identity,
pristine replay, actual cost/completeness, verifier result, and cleanup status.

| Suite | Result to inspect |
|---|---|
| SWE-bench | Published `predictions.jsonl`, candidate eligibility, pristine visible verification, and each instance's official `eval_status`. A zero aggregate exit can include unresolved predictions. |
| DeepSWE | Each task's status, exact candidate/verifier binding, binary reward, verification completeness, and cleanup. Aggregate success requires every selected task to resolve. `--lifecycle-out` is an optional durable task report (required with `--single-call` and with `--kept-suite-retry`), not a predictions file. |

A DeepSWE task is resolved when the hidden verifier grades its candidate 1. A
grade whose verifier exited with code 1 counts the same way and is listed in
`graded_nonzero_exit` in `summary.json` with its exit code; report
`tasks_graded_nonzero_exit` beside the headline. A
resolved candidate may have been rejected by a tier, never judged by the
adversarial phase, or cut by budget; `graded_by_architect_outcome` in
`summary.json` counts graded tasks by the Architect outcome they recorded, with
the recorded breach status of the last and of every executed tier, and so says
which. A task reused from a checkpoint keeps its outcome row but has no tier
records there, so its tier counts and breach breakdown are unknown. Report
`tasks_resolved` over `headline_denominator` (selected tasks less typed setup
refusals) together with that table and `include_breach`; `tasks_ok` over
`tasks_total` is not that number. A breach-admission refusal exists only with
the adversarial phase on, so compare runs with the phase on and off over the
tasks both kept, or report both denominators. See the
[DeepSWE reference](workflows/deepswe.md).

A task whose only accounting gap is a recovered server error (see the budget
paragraph above) is graded and keeps `cost_incomplete: false`. Its task summary
and lifecycle row report the cost as a range: `cost_usd` (observed spend, the
lower bound), `cost_upper_bound_usd` and `server_error_lost_attempts`, with
`cost_bound_policy` naming the bound. Such a row is `rankable: false` and its
hidden-verifier measurement carries `rankable` 0; report both bounds and the
count beside the headline. `summary.json` reports the sweep's range the same way
beside `cost_total_usd`. Both arms, `--single-call` included, book it alike. On
resume such a row is reused like any graded row, and its upper bound is
restored into the aggregate budget.

A task whose accounting gaps include an admitted call-wall bound (see above)
is graded the same way, keeps `cost_incomplete: false`, and reports
`cost_upper_bound_usd` (observed spend plus every admitted bound),
`call_wall_bound_policy` and `call_wall_unanswered_requests`; the
server-error fields appear beside them only when such a bound is there too.
The row is `rankable: false`, its hidden-verifier measurement carries
`rankable` 0, and `summary.json` reports `call_wall_unanswered_requests` beside
the sweep's range. Such a row is valid only with its Architect cost summary,
from which the range is recomputed; on resume it is reused and its bound is
restored into the aggregate budget. The single call never books this bound.

### Single-call comparison (`--single-call`)

`--single-call` answers what the cascade adds over the bare model: each task is
attempted by one implementer invocation (one tool loop with the cascade
implementer's route, tools, system prompt, turn limit, read-call bound, reply
limit and per-task USD ceiling), then captured, replayed and graded by exactly
the cascade's code. This is not the "baseline" used elsewhere in this guide,
which means the clean pre-change checkout, container and preflight; that
preflight runs unchanged in both modes.

```bash
uv run crucible deepswe --spec /data/crucible-benchmarks/deepswe-single-call \
  --dataset /datasets/deep-swe/tasks/manifest.json --task-id "$DEEPSWE_TASK_ID" \
  --backend-config products/deepswe/backends_codex_astra.yaml \
  --budget-usd 20 --budget-usd-per-instance 20 --implement --single-call \
  --lifecycle-out /data/crucible-benchmarks/deepswe-single-call.lifecycle.jsonl
```

- Compare `tasks_resolved / headline_denominator` of a `--single-call` run with
  a cascade run using `--no-include-breach` (or over the tasks both runs kept),
  with the same dataset filter, `--backend-config`,
  `--budget-usd-per-instance`, `--max-turns` and deadline settings.
- Use a separate `--spec` root and `--lifecycle-out` file for each mode;
  Crucible refuses a lifecycle file or oracle checkpoint from the other mode,
  even with `--rerun`.
- One call means a turn, reply, budget, deadline or transport stop restores the
  workspace and leaves no candidate (`candidate_failed`, counted in the
  denominator). The per-task summaries and lifecycle rows show these endings in
  `single_call_classification`; `graded_by_single_call_classification` in
  `summary.json` counts graded tasks only.
- Policy change: on the OpenAI-compatible backend, the agent-session backend
  and the app-server transport, the single call's one model call is cut hard
  at the implementer role's wall of 10,800 seconds instead of the per-call
  wall (2,700 seconds, or the wall a route sets, when that is
  shorter). A single call is the whole task's one call, so a call
  that is still working is not ended by a bound sized for one cascade
  call. Inside the single call the per-call wall bounds each
  request instead (on the agent-session backend, each wait for the session's
  next message; on the app-server transport, a turn with no event ends at
  that transport's own shorter bound of one silent turn): a request that gets
  no answer within its bound ends the call and is not retried, and near the
  end of the wall a request gets the time left. On the app-server transport
  this is a change: a silent turn used to be retried and now ends the call. A
  request that ends with a retriable error is still retried within the retry
  budget, but its attempts share that bound, measured from its first send (on
  the session transports, from the last message or event received), so a
  request that gets no reply ends the call there, retried or not. A call
  given its own invocation policy (for example by `--backend-limit-mode`), a
  backend that does not read this rule, and a session transport with no
  bound of one silent turn keep the per-call wall.
- Policy change: this guide used to say that every cascade call keeps the
  per-call wall; that is no longer so. In the cascade, the first implementer
  call of each slice now runs to the same role wall, the implementer's 10,800
  seconds per plan unit, which the benchmark workflow passes to the tier
  explicitly. On the same backends and under the same exceptions as the
  single call, the rule inside it is the single call's: each request keeps
  the lesser of the per-call wall and what is left, so a request that gets no
  answer still ends the call at the per-call wall. Every other cascade call
  keeps the per-call wall: the slice's incomplete-terminal recovery, its
  edit-now, test-evidence, scope, declared-create and build-feedback retries,
  review retries, the review-conflict reconciliation, reviews, attack-phase
  roles, planners and plan reviews. The single call's way of finding its wall
  (a role allowed exactly one call) does not apply to the cascade, whose
  implementer is allowed many calls. The implementer's task-wide wall, output
  and USD allowances are unchanged and are still lockouts between calls: a
  long first call uses them, and once one is spent no further implementer call
  of the task starts (in the compact budget class, whose implementer wall
  allowance is 10,800 seconds, one first call that runs to the wall uses all
  of it). A first call ended at a request's bound rather than at the wall
  records no call-wall bound (the session backends record none at either
  stop), so the run's accounting stays incomplete and the slice's recovery and
  later paid calls of the tier do not start. The deadline settings to compare
  are therefore the role wall for the single call and for each cascade slice's
  first call, with the per-call wall bounding each request in both, and the
  per-call wall for every other cascade call.
- Policy change: in this mode, a reply cut at the reply limit without a
  tool call no longer ends the call on the OpenAI-compatible backend. It costs
  one turn, the call is told its reply was cut and goes on while turns and
  budget remain (also after the one write-only completion that follows a cut),
  and the third consecutive cut reply ends it as a turn stop, as before. In the
  cascade, the calls that write files go on the same way: the implementer's
  first call, its incomplete-terminal recovery call, its edit-now retry after
  an empty first call and its build-feedback retries, and the breach Test
  Author (with its bounded completion and repair
  turn) and Defender. Every other cascade call keeps ending at the first cut.
  An edit-now retry that ends on a limit is still discarded, as before.
  Each request's finish reason
  is in the call's `sdk_<seq>_openai_compat.json` record as
  `result.finish_reasons`. The same record keeps
  `result.output_limit_continuation_requests`, the number of times the call
  went on in the same conversation after such a cut reply, and
  `result.forced_write_continue_returns`, the number of times it returned to
  its normal loop after an accepted write in a write-only turn that followed a
  cut reply (the write-only completion after the cut, its one rejected-write
  recovery, or the recovery after a cut reply of the write-only turn at the
  read limit). A return from any other write-only turn is not counted, so the
  second count can be lower than the call's returns to its loop, never
  higher. Each key is written only when its count is not zero, so a call with
  no such cut writes the same record as before, and a missing key reads as
  zero only for a version that writes these keys. Both count over the whole
  call, across its attempts, and are record only: nothing books, bounds,
  retries or decides on them.
- Policy change: in this mode, on the OpenAI-compatible backend only, the first
  read denied at the limit of 96 consecutive reads without a successful write
  no longer ends the call. The rest of that reply runs with its reads refused
  and its writes dispatched under the normal checks; unless one of those
  writes succeeded, the next turn offers only the scoped write tools and
  requires a call. It must fit inside the turn limit and the budget. No write
  in that turn, or a write still refused after the one rejected-write
  recovery, ends the call as the denial did before (a turn stop). A reply of
  that turn cut at the output limit with no tool call is treated as a cut,
  not as a reply without a write: while turns and budget remain it gets the
  one write-only request with the fixed note that follows such a cut
  elsewhere in the call, with reads still refused. The call gets at most one
  such request, shared with the rejected-write recovery and with the
  write-only completion after a cut; if that request is cut again, writes
  nothing or only has writes refused, the call ends the same way. A reply of
  the turn that ends by itself without a tool call still ends the call at
  once. After a successful write the call goes on; a later read limit ends it
  as before. The call gets this turn once. `summary.json` names the rule and
  its backend in `single_call_policy.read_limit_write_turn`. Single calls on
  every other backend keep the stop at that limit.
- Policy change: this guide used to say that no cascade call gets this turn;
  that is no longer so. In the cascade, the first implementer call of each
  slice now gets the same write-only turn at the same limit, on the
  OpenAI-compatible backend only, with one more condition: only when that call
  has made no accepted write before the denial. The benchmark workflow turns
  it on for the tier explicitly, and `summary.json` names the rule and its
  backend in `cascade_policy.read_limit_write_turn`. The turn is given at most
  once per call, offers only the call's scoped write tools under the same
  write scope, and spends one of the call's own turns inside its turn limit,
  its wall and its budget; the limit stays 96. If the turn's reply writes
  nothing, the call ends as the denial did before, with the same class, and
  the slice's edit-now retry follows as before. If the call's wall, a request
  bound or a request that failed for good ends the call inside the turn before
  any write, the call keeps that ending's transport class and is admitted to
  the same edit-now retry, as the same call was without the turn. The retry's
  accounting check is unchanged: the retry is sent only when every call of the
  run is accounted for, exactly or within an admitted request bound. A wall
  reached between requests leaves the call accounted for; a request in flight
  at the wall is accounted for only when the run admits the call-wall bound; a
  request ended at its own request bound, and a failed request that no
  admitted bound covers, leave the call's accounting incomplete, and then no
  retry is sent and the slice keeps its own result. The retry keeps its own
  turn limit and its own per-call wall. No other ending of the turn is
  admitted: a call ended before the read limit, a turn that made an accepted
  write, a cancelled call, a call with incomplete diagnostic evidence, and a
  request refused for its content get no such retry. A reply of the turn that
  reports the implementer
  protocol's terminal BLOCKED does not stop that retry; the slice record keeps
  it as `reply_disposition`. If it writes and the call then ends
  by itself, its result goes through every gate as any first call's result does.
  If it writes and the call later ends on a limit (its turn limit, the read
  limit a second time, its wall, a request bound or the budget), the call
  keeps the limit class it has today and its files are restored to their state
  before the call, as for any first call that wrote and then ended on a limit,
  so those bytes reach no gate. Every other cascade call keeps the stop at the
  limit: the slice's incomplete-terminal recovery, its edit-now,
  test-evidence, scope, declared-create and build-feedback retries, the
  review-conflict reconciliation, reviews, attack-phase roles, planners and
  plan reviews (for review-feedback retries see the next item); so does every
  other backend. When the turn was
  given, the call's `sdk_<seq>_openai_compat.json` record keeps
  `result.read_limit_write_turn` (the turn of the denial, whether the
  write-only request went out, whether a tool-less reply of the turn was cut
  at the output limit and whether its one recovery was used, whether the
  rejected-write recovery was used, the counts of accepted and refused writes
  and of files written, and where the call went on), and the slice's record in
  the tier summary keeps
  `first_call_read_limit_write_turn` with the same fields, the call's stop
  reason and class and what the tier did next. The two paths' main calls now
  get the same turn at the same limit, except that the single call also gets
  it after an earlier accepted write in the call.
- Policy change: the cascade's review-feedback retry calls now get the same
  write-only turn at the same limit, on the OpenAI-compatible backend only,
  with the first call's condition: only when that retry call has made no
  accepted write in the call before the denial. The benchmark workflow turns
  it on for the tier explicitly (`implementer_retry_read_limit_write_turn`),
  and `summary.json` names the rule and its backend in
  `cascade_policy.retry_read_limit_write_turn`. Each such call gets its own
  turn at most once, offering only its scoped write tools, inside its own turn
  limit, its per-call wall and its budget; the limit stays 96 and no figure
  moves. If the turn's reply writes nothing, the call ends as the denial did
  before, with the same class, and the tier restores the retry and goes on
  with its review loop exactly as before; a reply of the turn that reports
  the terminal BLOCKED is not the call's report and is kept only as
  `reply_disposition` in the turn's record. If it writes, the call goes on,
  and its bytes meet the write scope, mutation validation, the retry build
  gate and every gating review as any retry's bytes do; a rejected write is
  restored as before. When the turn was given, the tier summary keeps
  `retry_read_limit_write_turns` (the turn's record, the call's stop reason,
  the slice, the retry kind `review_feedback` and the attempt). The
  build-feedback retry, every other retry and recovery call, and every other
  backend keep the stop at the limit.
- `--lifecycle-out` is required in this mode. Resuming does not repeat a call:
  a task whose one invocation was made and settled is kept as recorded,
  failures included. A row that cannot prove the call was never made, a call
  started before an interruption that recorded no result, or a changed
  `--budget-usd-per-instance` or `--max-turns` stops the resume with
  `lifecycle_identity_conflict`. To attempt that task alone again, run with
  `--task-id <task> --rerun`; `--rerun-status <status>` re-runs every row of
  that status. Either is then a second attempt; compare arms from sweeps that
  used neither.
- The shared system prompt mentions workflow-run tests and reinvocation, which
  do not occur in this mode; it is kept identical so the prompt is not a
  variable.
- The cascade's implementer calls carry one paragraph more, appended to each
  call's intent by Tier: existing tests keep their names, files and generated
  ids and order (see [tier.md](workflows/tier.md)). The single call does not
  get it, so the arms differ in that instruction.
- The cascade's build-feedback retries also carry one fixed sentence: files
  outside the slice's files in scope and files to create, a failing test's own
  file included, cannot be changed by that slice, so such a failure is fixed in in-scope source or left
  failing (see [tier.md](workflows/tier.md)). The single call has no such
  retry and does not get it. The `--kept-suite-retry` follow-up's one further
  call does not get it either.
- In a DeepSWE cascade tier with more than one slice, a later slice's gate
  also runs the declared test files of the tier's earlier slices that passed
  their own gate in this run, so a break of an earlier slice's file is fed
  back to the later slice's build-feedback retries instead of first showing
  at the final shipping play. That play is unchanged. A first pass of a tier
  of n slices with one test file each runs n(n-1)/2 more per-file plays, and
  each retry play of the k-th slice runs k-1 more (see
  [tier.md](workflows/tier.md)). The single call has no slice gates. In the
  cases listed there (see [tier.md](workflows/tier.md)) a broken earlier file
  can still end the later slice and halt the tier.
- When such a later slice's retries are spent with only a broken earlier file
  red but the runner cannot show it (for example, the repository's broad
  suite has failures that also fail on the clean base), the slice's own gate,
  unchanged, is played once more on the same bytes and its class is taken.
  This costs one further slice-gate play for that slice, only on that path; a
  last play with a new broad-suite failure or a failing own file is never
  played again (see [tier.md](workflows/tier.md)).
- A write the write tools refuse because the write-authorization check refuses
  its path now says why. The tool result keeps its start, `Error: cannot
  resolve write path for '<path>'`, and adds one fixed sentence, "The path is
  outside the write scope of this call.", then the call's write scope and
  exact write scope as JSON lists (an empty one as `[]`). The same sentence is
  given for a path outside the scope, a path missing from a non-empty exact
  scope, a denied path and a path that does not normalize; a scope entry at or
  under a denied path is not listed. A refusal for another reason (a symbolic
  or hard link, version-control metadata, a resolver error) keeps its text.
  This reaches every role that holds the write tools, the single call
  included, on the in-process tools and the isolated mutation host alike.
- The write scope is every tracked top-level entry, so the call cannot create a
  new top-level file. Submodules are left out; a directory that holds one is
  narrowed to its other tracked entries.
- The routing file must price every cascade role, so both arms use one file.
- A single-call sweep that runs to completion with failed or unresolved tasks
  ends `tasks_failed` (or `inconclusive_tasks_failed` when every failure is a
  setup stop before the call), never `retryable_tasks_failed`, because that
  status keys on the Architect terminal class. A halted sweep reports its halt
  status (for example `cost_incomplete`).

### Kept-candidate suite retry (`--kept-suite-retry`)

`--kept-suite-retry DIR` measures what one look at the repository's own
development tests adds to a single call. Each task starts from the candidate an
earlier `--single-call` run kept for it, read from `DIR/<task_id>/`
(`kept_record.json` and `candidate.patch`, both regular files, never links;
the record has a closed set of fields and is refused, before any container
starts, when it has any other field, lacks one, or disagrees with the task, the
budget, the turn limit or the single call's read bound and development budget,
and before any model call when it disagrees with the image, the tests source
or the base commit). `candidate.patch` must be the candidate the earlier run
captured from its authoring checkout, never a diff of a verifier or grading
checkout. DIR must not overlap the `--spec` root or the dataset folder. The
set-up, path guard and preflight run as in the other modes. The graded
checkout is seeded from the kept patch and must render byte for byte as that
patch. The visible development suite is then played once on the same
candidate in a separate checkout and container; the graded checkout is never
touched by it.

- When the play shows new or worsened failures against the unchanged
  repository, and the gate-settings path guard left no `undecided` record, the
  kept call's cost is complete, budget remains, at least one failing test id
  was kept by the id check below, and the write scope is not empty (a scope
  that cannot be read counts as empty), ONE further implementer invocation is
  made. It is this run's single call in every respect (system prompt, tools,
  turn limit, read bound, wall, container) except its intent, which adds one
  fixed paragraph and at most 20 failing test ids as untrusted data; no test
  output is given. When the kept call's read-limit write-turn rule differs
  from this run's, the row says so in
  `kept_suite_read_limit_write_turn_differs`. Its budget is the task budget
  minus the kept call's upper-bound cost. When the runner lists no failing ids
  of its own, the ids come from its complete failure set, so they may include
  tests that already failed on the unchanged repository. Each failing test id
  is judged on the graded checkout by the path guard's rule: an id that names
  a path absent from the repository is dropped, and so is one whose path the
  rule cannot read or judge (outside the checkout, escaping it, or holding a
  quote, glob, bracket or space); an id that names no path (no `/` before its
  first `::` and no code-file suffix, such as `mod::tests::name`) is kept. A
  name that starts with `-` or `@` or holds `:` is not read, and is kept when
  it has no `/` (dropped when it has one).
- Otherwise no call is made and the kept candidate is graded as it is. A
  candidate that does not build and a play whose development settings are
  unavailable never lead to a further call; nor does a play whose failing ids
  are all dropped (for example ids made of import paths that are not files of
  the repository).
- Every row that reached the play and did not end in a harness end is
  captured, replayed and graded once by the cascade's code. A further call
  that does not succeed must leave the checkout at the kept candidate (its
  own restore puts it back); when it does not, the row is not graded.
  `cost_usd` holds the further call's dollars only (0 when no call was made);
  the kept call's figures are in `kept_suite_kept_cost_usd` and
  `kept_suite_kept_cost_upper_bound_usd`. `kept_suite_calls_new` is 1 once the
  further invocation is admitted, even if it stops before any provider
  request.
- Each row records one end of a closed list in `kept_suite_end`, or no end
  when it stopped in the shared set-up or on an unexpected error. A record
  refusal, an unproven seed, a misplaced or uncleaned play checkout, the
  storage limit reached during the play or before the further call, a graded
  checkout changed by the play, a failed further call that left changes, or
  an unproven attestation after the further call is a harness end: no grade.
- The play checkout is a second full copy of the repository inside the task's
  storage allowance, which this mode does not raise; a large repository can end
  at the storage limit where a plain single call would not.
- The row records a digest of the implementer route this run used
  (`kept_suite_implementer_route_sha256`); comparing it with the earlier run's
  route is left to the reader of the rows.
- A marker next to the task Corpus is written just before the further call.
  A resume that finds it without a settled row, or finds an unsettled row
  that may hold the call (one with the call's operation id, or with
  incomplete accounting), stops with `lifecycle_identity_conflict` until
  `--task-id <task> --rerun` (or `--rerun-status <status>` for every row of
  that status). A rerun is a new attempt from the same kept candidate; it may
  make a further call again, and an earlier further call, finished or
  interrupted, is neither counted nor costed in the new row.
- Use a `--spec` root and `--lifecycle-out` file of its own; `summary.json`
  omits `planner_count` and `graded_by_architect_outcome` and adds
  `execution_mode`, `single_call_policy` (the further call's authority),
  `kept_suite_policy`, `graded_by_kept_suite_end`,
  `kept_suite_kept_cost_total_usd` (the sum of the tasks'
  `kept_suite_kept_cost_usd`) and `kept_suite_kept_cost_incomplete_tasks` (the
  number of tasks whose kept cost is incomplete). The totals of this mode's
  summary (`cost_total_usd`, `cost_upper_bound_usd`, `budget_remaining_usd`
  and `cost_incomplete`) cover the further calls only, and each row's
  `wall_seconds` is this run's time without the kept call's; the kept calls'
  dollars are in `kept_suite_kept_cost_total_usd`.

Repeat the same command against the same Corpus to resume. Preserve dataset,
route-source bytes, policies, recipe, image identity, and budget inputs;
checkpoint validation rejects changed authority. Planner count, planning budget
share, and planning source recipe are part of that identity. A completed
checkpoint conflict requires an explicit rerun selection or a separate
experiment Corpus; it does not automatically launch new hidden evaluation.
Once execution is authorized, a retained DAG with a mismatched benchmark
planning stamp is freshly planned; a matching stamp permits normal plan reuse
without planning calls. Benchmark policy rejects exact digest reacceptance.
DeepSWE's `--replan` explicitly requests fresh planning. Do not edit completion
markers or delete retained journals to force reuse.

Use `--rerun` only when deliberately re-executing selected tasks.
`--rerun-status` accepts suite-specific terminal classifications. Infrastructure
failures and hidden-oracle results have different reuse rules; consult the
suite reference before retrying. A retry can incur additional model and
evaluation cost.

After the one-task result is understood, broaden the explicit filters or limit.
SWE-bench exposes `--max-concurrent-instances`; DeepSWE executes tasks serially.
Keep separate output/Corpus roots for different route or convergence treatments,
including `--single-call`, `--kept-suite-retry` and cascade runs.
Current convergence plans bind three planners and the same per-task budget;
historical single-track receipts and qualification remain evidence only for
their original treatment.
See [SWE-bench](workflows/swebench.md) and [DeepSWE](workflows/deepswe.md) for all
parser options, artifacts, and exit mappings.
