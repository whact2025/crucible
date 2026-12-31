<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `tier` — Execute and gate one tier

Tier executes one tier from the Spec's plan under the selected scope,
verification and review policies. The example authorizes model calls against
a trusted checkout with a cumulative budget of USD 10.

```bash
uv run crucible tier --spec /path/to/corpus --tier tier-id \
  --cwd /path/to/repository --budget-usd 10
```

Startup recovers eligible journals and checks attached records against
the current plan. Without `--restart`, an eligible slice with sufficient
evidence can be reused. A matching capture that lacks required verification
can need another check. A success classification alone cannot establish
reuse. An ordinary slice that needs new work receives a scoped implementer.
A verification-only slice with no write scope can run checks without an
implementer edit.

Smoke checks, build and verification depend on the selected options and
directive. Eligible failures can trigger bounded implementer retries.
A retry's diagnostic lists first the failing test ids the gate runner parsed
(the DeepSWE runner's new and worsened failures against the clean base or,
when the runner gives none, the ids of a valid repair failure set; at most
20 ids of at most 300 characters), then the output tail, which gives up the
characters the ids take so a record's ids and tail together stay within 8,000
characters (the record's keys and JSON quoting come on top). When a play was
stopped at the gate's time limit (return code 124), one fixed note ahead of
the records says that the test suite did not finish within the time limit and
that the tail shows how far it got.
The union diff combines the selected slices' changes. An empty union fails
when a slice declares a write scope. An entirely verification-only tier may
have an empty diff. Check the verification evidence before interpreting a
nonempty diff as a tested candidate.

Breach and rubric review follow policy and explicit options. The optional
tier smoke benchmark runs outside container mode when the tier supplies
`smoke_bench_config` and the operator has not skipped it. Without a baseline,
the current measurement is informational. Comparison uses the declared
`metric_directions` for shared metrics. Missing or invalid direction metadata
for a compared metric ends the tier with `smoke_direction_config_error`.

A review policy with `predecessor_relative_review` (off by default; the
DeepSWE policy turns it on) shows the gating `diff_scope` and
`tier_completeness` reviews the tier's change relative to the accepted state
its dependency tiers left, whenever an accepted dependency wrote a path of
the tier's surface. That state is the last accepted dependency writer's
postimage from the workspace admission proof; it is never read from disk or
from stored dependency diffs, and a state that cannot be proven ends the tier
`setup_error` (`review_predecessor_state_unproven`) before paid work. The
review input then has two labelled sections: the tier's own change, where a
removed line is the tier deleting accepted content, and the base-relative
candidate as background. A view that does not reproduce the candidate ends
the tier `review_failed` (`review_diff_unavailable`). A rubric whose
two-section input would not fit one review prompt, counting each source at
its anchored frame size, is shown the tier's whole own change with the
background's diff text left out; in its place a program-written notice says
that only the cumulative background was left out, for size, and the union
digest stays printed under its heading. This replaces the earlier choice of
falling back to the base-relative union, so on this path the union is never
the reviewed text and a deletion of accepted content is always shown. When
the own change does not fit one prompt either, it goes to the chunked review
on its own, with the own-change heading stated in the rubric's request so
that every chunk carries it; when even the chunked review cannot take it
(more chunks than the review library's mapper limit), the tier ends
`review_failed` (`review_input_unreviewable`) before the review call. A
completeness review whose union text was left out is told so in its request,
after the artifact, in one call as in chunks; its rubric then does not treat
that omission alone as a reason for `inconclusive`, an incomplete own-change
section stays one, and an allocation absent from the own change remains a
`revise` finding. A notice's words inside the artifact grant nothing.
`phase_4_review_inputs` records what each rubric was shown
(`predecessor_relative`, `predecessor_relative_own_change` or
`predecessor_relative_own_change_chunked`). Candidate
identity, verification-evidence bindings, `api_contract_fidelity` and the
conflict authority's live checks stay on the base-relative candidate; the
review-conflict authority packet carries the same view beside it, checked
against the digest recorded at review time. The slice gate after a
review-feedback retry applies the accepted declared-test reference with the
cumulative verification directives, as the final gates do, whenever the tier
has such a reference (`phase_4_review_retry_gates`).

Policy change: the implementer's first call, its incomplete-terminal recovery
call, its edit-now retry after an empty first call and its build-feedback
retries go on after a reply cut at the output
limit on the OpenAI-compatible backend, as the DeepSWE single call does,
instead of ending at the first cut. Before a write the call keeps today's two
one-use forced-write recoveries, and a forced turn cut again after both ends
it; after a write, the third consecutive cut reply without a tool call ends it;
over the whole call the turn limit and the budget checks apply. Every limit
ends the call with the terminal it had before (the max-turns signal, or the
budget terminal), so its writes are restored and what followed that ending
before follows as before (after the first call, the recovery call; an edit-now
retry that ends on a limit is discarded); a file written in a forced turn
counts only when the call then ends
normally and passes the slice gates. Other implementer calls (scope,
declared-create, declared-test and review-feedback retries, and the review
conflict reconciliation) and every review call still end at the first cut.

Policy change: a caller may pass `run_tier(implementer_main_call_wall_seconds=...)`
(Architect passes it on to every tier; no command-line flag sets it). Each
slice's first implementer call then runs to that wall instead of the
adapter's per-call wall, under the same rule as the DeepSWE single call: each
request keeps the lesser of the per-call wall and what is left, so a request
that gets no answer still ends the call at the per-call wall, and an
Invocation with its own policy keeps that policy's wall. The incomplete-terminal
recovery, every retry, every review and the attack phase keep the per-call
wall. Without the argument every call is as before. The DeepSWE workflow
passes the implementer's wall per plan unit; see the
[benchmark guide](../BENCHMARKS.md).

Policy change: a caller may pass
`run_tier(implementer_first_call_read_limit_write_turn=True)` (Architect
passes it on to every tier; no command-line flag sets it). Each slice's first
implementer call then runs inside the OpenAI-compatible adapter's write-only
turn at the limit of consecutive reads, in its first-call form: a first call
that reaches `implementer_read_call_limit` consecutive reads with no accepted
write in the call gets one turn that offers only its scoped write tools, once,
inside its own turn limit, wall and budget. A turn whose reply writes nothing
ends the call as the limit does, and the edit-now retry follows as before. A
call that the wall, a request bound or a request that failed for good ends
inside the turn, before any write, keeps that transport class and is admitted
to the edit-now retry, as the same call is without the turn; the retry is still
sent only when the run's accounting is complete or covered by an admitted
request bound, which a request ended at its own request bound never is, and a
request in flight at the wall is only when the call-wall bound is admitted. The
retry keeps its own turn limit and per-call wall. A call ended before the read
limit, a turn that made an accepted write, a cancelled call, incomplete
diagnostic evidence and a request refused for its content get no such retry.
After a
write the call goes on, and its own ending decides as for any first call: an
ending by itself goes to every gate, a limit ending keeps its class and is
restored. The incomplete-terminal recovery, every retry (for the
review-feedback retry see the next paragraph), every review, the attack phase
and other adapters keep the stop at the limit. When the turn was
given, the call record keeps `result.read_limit_write_turn` and the slice's
summary record and phase-1 event keep `first_call_read_limit_write_turn`, with
the call's stop reason and class and `slice_went_on` (what the tier did next).
Without the argument every call is as before. The DeepSWE workflow turns it
on; see the [benchmark guide](../BENCHMARKS.md).

Policy change: a caller may also pass
`run_tier(implementer_retry_read_limit_write_turn=True)` (Architect passes it
on to every tier only when it is on; no command-line flag sets it). Each
review-feedback retry call then runs inside the same write-only turn at the
limit of consecutive reads, in its first-call form, with a record list of its
own: a retry call that reaches `implementer_read_call_limit` consecutive reads
with no accepted write in that call gets one turn that offers only its scoped
write tools, once, inside its own turn limit, per-call wall and budget. A turn
that writes nothing ends the call as the limit does, and every decision after
the call (the restore, the retry loop, the fallback and its eligibility) is as
for that ending; the turn's reply is not the call's report, and a terminal
BLOCKED reply is kept as `reply_disposition` in the turn's record only. After a
write the call goes on, and its bytes meet the write scope, mutation
validation, the retry build gate and every gating review as any retry's bytes
do; a rejected write is restored as before. When the turn was given, the tier
summary's list `retry_read_limit_write_turns` keeps the turn's record, the
call's stop reason, the slice, the retry kind (`review_feedback`) and the
attempt, and one phase-4 event carries the same record. The build-feedback
retry and every other retry and recovery call keep the stop at the limit.
Without the argument every call is as before. The benchmark workflow turns
it on; see the [benchmark guide](../BENCHMARKS.md).

Policy change: every implementer call (the first call and each of its
retries and recoveries, including the build-feedback and review-feedback
retries) gets one fixed paragraph appended to its intent: existing tests keep
their name or title, their file, and the generated ids and order of their
cases; new tests, and new entries in any list, table or mapping that existing
tests iterate, go after the existing ones; a changed expectation keeps the
test's name; an existing test is renamed, moved, deleted or converted into a
parametrized form only where the task requires it, and the implementer then
says so in its report. The declared-test recovery adds that extending a file
means appending after its existing tests without changing them. The plan
directive is unchanged, nothing checks the paragraph, and no gate, review or
plan rule decides differently. The DeepSWE single call does not run through
Tier and does not get the paragraph; its system prompt, shared with the
cascade's implementer, is unchanged.

Policy change: every build-feedback retry (including the one that follows a
retry that changed nothing) carries one fixed sentence in its trusted
directive text, ahead of the untrusted diagnostic: files outside the slice's
`files_in_scope` and `creates_paths`, a failing test's own file included when
it lies outside them, are refused or reverted and cannot be changed by this
slice, so a failure that can only be cleared there is fixed in the in-scope
source or left failing. It names no task, file or test, and test files in
either list stay writable. The write guard, the revert of out-of-scope writes, the retry limit
and every exit of the retry loop are unchanged. The first call, the other
retries and recoveries, and the DeepSWE single call do not get the sentence.

Policy change: the exact-bound declared-create completion is judged by its
obligation. When it ends on its turn limit after every declared create exists,
with a clear disposition, no write outside its exact path and complete
accounting, the slice keeps the class it had before the completion and goes on
to its gate; the slice record keeps the completion's real ending in
`declared_create_turn_limit_endings`. Any other ending of a completion of the
slice or a write outside its exact path (also by an earlier completion), or a
declared create still missing (`hard_fail_missing_create_paths`), fails the
slice as before, and a turn-limit ending of the main call is unchanged.

Policy change: a build-feedback retry that changed nothing in its scope
(`soft_fail_no_changes` or `hard_fail_empty_diff` from its own checkpoint) no
longer ends the retries while one is left. When the workspace is still the
candidate the gate last played on, and the checks that follow a gate play
(accounting debt, a zero remaining budget, a failure the model can act on)
still pass, the next retry runs at once, told that no change was made and the
gate still fails. No gate play runs between the two, the stored failure
signature does not move, and the progress extension is never granted on the
reused result. This happens once per slice: a second empty retry, a changed
workspace, a refused check or any other ending ends the retries as before.
The retry limit, turn limit, effort and write scope are unchanged, so the
implementer calls never exceed the limit. The summary's
`build_feedback_empty_retries` and the `build_feedback_empty_retry` event
name the empty retry and the extra call's attempt number; the extra call is
booked like every implementer call.

Policy change: in a single-slice benchmark tier, a build-feedback retry whose
prior version went through its gate, and is the exact, fully priced prior a
fully priced budget terminal of the retry already keeps, also keeps that prior
when the retry ends on a typed limit: its turn limit (`hard_fail_max_turns`,
stop `max_turns`), its limit of consecutive reads (stop
`tool_budget_exhausted`) or the call's cumulative time limit
(`hard_fail_transport`, stop `timeout`). The retry needs a clear completion
disposition and no scope escape; its accounting complete and exactly priced,
or, for the time limit only, its one gap the recorded and admitted bound of
the request left unanswered; no other gap in the tier's accounting; and, when
the run has a budget ledger, a ledger that is not revoked and has booked no
recovered server error and no lost request anywhere in the run. The retry's
own writes are restored and authorize nothing. The kept version keeps its red
gate class, is never reported passing and is set aside for the attack phase
as the budget terminal's prior is; the remaining retry is not run. The
summary's `build_retry_limit_terminal_restorations` (with `limit_cause`
`turn_limit`, `read_limit` or `call_wall`) and the
`build_retry_limit_terminal_restored` event name it, and its evidence record
carries the admitted bound, never as known usage. A bound larger than the
budget left still ends the tier on budget before the step is set aside. The
cause is read from the retry's record, not from its backend: a turn-limit or
read-limit ending with complete accounting is kept on any backend, a
time-limit ending only where the record has its terminal and complete
accounting or exactly the admitted bound. Every other ending (a spent
rate-limit allowance, any other transport stop, cancellation, content
rejection, a limit with any other gap), a run under the diagnostic cost
policy, a multi-step tier and a tier outside benchmark mode restore the whole
step as before.

Policy change: on the declared development gate (`dev_verify`) with the
declared verification checkpoint capability, the slice gate of a slice that
is not first in its tier also runs the declared test files of the tier's
earlier slices whose own slice gate ended in a success class in this run, in
plan order, ahead of the slice's own files; this holds for its first play
and for every play after a build-feedback retry. The surface comes from the
plan's directives only. The broad suite still runs once per play, and each
file is compared with the clean base exactly as the final shipping play
compares it. A failing earlier file makes the play a model-retriable
`dev_verify_failed` handled by the existing retry loop: the retry limit, the
progress extension, the write scope and the fixed out-of-scope sentence are
unchanged, and the untrusted diagnostic gains `earlier_slice_declared_files`
(the earlier slice's id and the file's run and fail counts, no path). When
the retries are spent (the retry limit is reached, a retry ends without a
usable attempt and no further retry is allowed, or the budget is at zero)
and the runner's complete failure set shows that the only red is earlier
slices' files (no failure in the broad suite, the slice's own declared files
passing, no other check red), the slice keeps the class its own files give
it, is kept and accepted, and its record carries
`earlier_declared_red_at_exhaustion`; the tier then goes on to its later
slices, the attack phase and the final shipping play, which is unchanged and
still refuses on such a file. Any other red at the end of the retries ends
the slice as before, except for the replay of the next paragraph. A red
earlier file can still end a later slice and halt the tier where, before
this change, that slice's gate passed: when an earlier file has no usable
clean base, when the declared-file plays cannot run at all, or when the
play's time limit runs out during the declared-file plays because the
earlier files ran first (the play is classed `dev_verify_unavailable`, which
halts at once with no retry, so the replay is never reached); when one
earlier file's own play ends in a runner
error (the play stays `dev_verify_failed`, the retries are spent on it, and
the record cannot read that file's result, so the replay is barred); when a
build-feedback retry's own change leaves another
check red (the slice's own declared files, the broad suite or the build)
when the retries end; when a retry ends on a terminal, a restoration or
accounting debt; and when the runner cannot show that the earlier files are
the only red and the last play fails a further bar of the replay (a Go
declared-file check or a build-setting run that counted a failure, a value
that marks something unavailable, or an earlier file whose result the record
cannot read). The slice summary's
`earlier_declared_plays` (per play: the earlier slices, per file its slice
id, a six-character path digest, its run, passed and failed counts, its
result and comparison word, and whether the earlier files set the class) and
`earlier_declared_retries` (per retry: the earlier slices its text named),
and the `slice_gate_earlier_declared_files` and
`slice_gate_earlier_declared_retry` events record it. Cost: in a tier whose
slices each declare one test file, a first pass runs n(n-1)/2 more per-file
plays for n slices, and each retry play of the k-th slice runs k-1 more; a
slice that has an authoring-finalization gate result does not reuse it.
After a slice kept with `earlier_declared_red_at_exhaustion`, each later
slice of the tier runs the same red file and can spend its build-feedback
retries on it. Nothing extra runs for the first slice, in a single-slice
tier, for a slice whose earlier slices did not pass their gate in this run
or were landed by an earlier run, for a slice with no implementer surface,
for a declared-test diagnostic play, on any other gate, or for a runner
without the capability; there the call and the records are as before.

Replay at the end of the retries: when the retries are spent, the last play
is `dev_verify_failed`, the runner cannot show that only earlier files are
red (for example, the broad suite has failures that also fail on the clean
base, so it passes only by comparison and the runner emits no complete
failure set), at least one earlier file failed, and the last play's broad
suite has no failure after its comparison with the clean base, ran tests and
is structurally valid, nothing is marked unavailable, no build,
build-setting run or Go declared-file check counted a failure, and every
failed declared file is an earlier slice's, the slice gate is played once
more: the unchanged slice gate with the slice's own directive only, on the
same bytes, with no implementer call, write or restore in between. Its class
is the slice's class. When it is green the slice is kept and accepted with
`earlier_declared_red_at_exhaustion`; when it is red the slice ends as a
slice whose gate is red at the end of its retries ends (restored, the tier
halted); `dev_verify_unavailable` is restored and halted as a slice no gate
judged. A last play whose broad suite has a failure after the comparison, or
whose own declared file failed, is never played again. The slice summary's
`earlier_declared_replay` and the `slice_gate_earlier_declared_replay` event
record the replay as a play marked `replay`, with the play it follows, its
class, the earlier slices that were red, its declared-file and broad-suite
counts and its runner wall time `duration_s`, by names and counts only; an
ordinary play has no `replay` key and is listed in `earlier_declared_plays`.
Cost: one further slice-gate play (one broad suite and the slice's own
declared files) for such a slice, only on that path, and no model call.

A review-feedback retry does not always re-implement every slice. It
re-implements, in declaration order, the writable slices whose
`files_in_scope` or `creates_paths` hold a path the gating findings name in
their targets or evidence locations; a path several slices hold selects them
all, and a slice whose write scope overlaps a selected slice's is selected
too. Every selected slice still receives every finding. When any finding
names no path, names a path outside every slice's scope, or cannot be read,
the retry re-implements every writable slice as before. A slice left out
keeps its bytes and its gate evidence, with no new play. So when the gate
rejects the only selected slice's repair and its journal restores it, the
union is the reviewed candidate again and the review-conflict authority
rules on the standing findings under its unchanged checks. The retry's
`review_retry` event lists `review_retry_selected_slices` only when the
retry left a slice out. The authority may dismiss a finding as a
verification conflict only when the finding comes from `tier_completeness`
and is not of a scope category; its rubric says so, and for every other
finding, every `diff_scope` finding included, it rules actionable or
inconclusive.

Policy change: when this tier's attack phase admitted attacks that its
post-fix gate observed passing, ended with exit 0 and the Judge's `proceed`
after a green post-fix gate in its last round, left no accounting debt in
the phase or the tier, and a path of the request's write scope
(`files_in_scope` and `creates_paths`) is named, as the same string, in that
accepting round's `defender_files_modified` list, the review-feedback
retry's request and the review-conflict reconciliation's request each end
with one fixed text. When the round's repair role ran, that list is
cumulative: it names every path of its scope that differs from `HEAD` in the
shared workspace after its turn, possibly by a change of an earlier tier, so
the text says nothing about which step changed which file. The text states
the number of admitted
attacks the post-fix gate observed passing, that the last round's post-fix
gate was green and its Judge passed, that if the review passes the tier is
accepted only after its final gate observes each of them passing, and the
program-placed attack test files a stat finds present in the working tree,
in the program's order (none listed when none is found). It holds no attack
specification, finding or model text; the list is not written into it and
only decides whether it is sent. The plan directive, the
retry and reconciliation directives, the journals begun with them, every
other implementer call and every gate, review, authority and restore
decision are unchanged; when any of these facts does not hold, both requests
are as before.

Before a gating `diff_scope` verdict reaches that retry, on the
predecessor-relative path, the program measures where the findings' cited
lines lie. Every diff line an evidence excerpt of the reviewed input touches
is a cited line; it lies outside the tier's change when it is a context or
added line of the input whose content the tier's own change neither adds nor
removes. When every finding of the verdict has at least one cited line and
all of them lie outside the tier's change, no implementer is sent to repair
them: the scope review is asked once more on the tier's own change (the
background left out), with the measure stated after the rubric's request,
and that fresh verdict decides through the usual branches. A finding with no
cited diff line, citing a removed line, citing a line the tier added or
removed, or whose excerpt cannot be found keeps the usual route. In a
verdict where such a finding stands beside findings whose cited lines all lie
outside the tier's change, the verdict still fails and the review-feedback
retry runs for the findings on the usual route only: the others are not sent
to the implementer, stay in the failed verdict, and are decided by the
tier's next review pass, a fresh scope review of the retried change; an event
records how many were withheld and their cited lines (counts only). Where no
further pass runs, the failed verdict stands. Nothing is passed by the
measure itself. The re-review happens at most once per tier run,
feedback retries included, only when the remaining budget and the role's
capacity are each at least the first verdict's cost, and it is neither the
review-feedback retry nor the coverage re-ask below. `phase_4_reviews` gains
a row with `review_rereview_reason` (`scope_citations_outside_tier_change`),
`review_rereview_measures` (counts only), `review_rereview_view` and
`review_rereview_artifact_chars`, and an event before the call records the
reason and the measures. The re-review is one more call of the review
role within its per-tier calls; a re-review that ends without a verdict ends
the tier `review_inconclusive`, as any gating review does.

A gating `diff_scope` or `tier_completeness` review that returns
`inconclusive` with no finding of any source, and whose only ground is
incomplete coverage, is asked once more when the program's own measures say
the artifact was delivered whole: every character was reviewed and is the
count the tier sent, the review was not split into chunks, the review library
elided nothing from any source, and the call carried exactly one payload per
source. The re-ask sends the same rubric, artifact and context, with those
measures stated after the rubric's request; it gives no instruction about
coverage or the decision. It is one logical review call made like any other,
with the same form repairs and output-limit re-ask, so at most
`1 + --response-retry-budget` provider attempts plus one output-limit re-ask.
Each gating rubric gets at most one re-ask per tier run, feedback retries
included, and only when the remaining budget and the role's remaining
development-budget capacity are each at least the first verdict's cost;
otherwise the tier ends as before. The re-ask's verdict then decides as any
review does: a pass continues, a `revise` enters the review-feedback retry
with its findings, and a second inconclusive ends `review_failed`. A re-ask
that is lost, whose form repairs run out, or that its own budget stops after
admission ends `review_inconclusive` like any review without a verdict. Two
residual risks remain. First, that end is an infrastructure failure, so the
tier does not get the pre-breach fallback that a ruled failure could still
reach, and the review pass stops before any later gating rubric runs. Second,
the re-ask uses one call of the gating role's per-tier allowance, which a
later review in the same run may then lack. `phase_4_reviews` gains a second
row for the rubric with `review_reask_reason`
(`coverage_claim_on_whole_artifact`), `review_reask_measures` and
`review_reask_call_attempts`; an event before the call records the reason and
the measures, and the re-ask's verdict is attached like any other. Fallback
and post-conflict re-reviews never re-ask.

A gating `diff_scope` or `tier_completeness` review whose reply and its one
output-limit re-ask were both cut at the output limit with no visible text
(call telemetry `output_length_exhausted`, visible sizes 0 and 0, one prompt)
is asked once more. This exists only on the OpenAI-compatible backend, the
only backend whose reviews have the output-limit re-ask. The extra request is
one review call with the same rubric, artifact and context as the call that
was cut (the first review, the coverage re-ask or the scope re-review), with
its normal form repairs and no output-limit re-ask of its own, so a further
cut ends `output_length_exhausted` and the tier fails closed
`review_inconclusive` as before. It is made once per gating rubric per tier
run, feedback retries included, and only after these checks, in order: no
accounting debt the review call would not repair past, no paid-work
terminal, a readable cost of the cut call, a remaining budget and a remaining
role capacity each at least that call's cost (two requests' worth). A refused
request leaves the tier to end as before and is listed in
`phase_4_review_cut_reask_refusals` (`spent`, `accounting_debt`,
`paid_work_terminal`, `cost_unreadable`, `budget` or `role_capacity`) with an
event. It is neither the coverage re-ask nor the scope re-review, and is
counted apart from both. The cut call's own row is kept as it was;
`phase_4_reviews` gains a row with `review_cut_reask_reason`
(`gating_reply_and_reask_cut_without_text`), `review_cut_reask_of`,
`review_cut_reask_prior_visible_chars`, `review_cut_reask_call_attempts`,
`review_request_slots` (`gating_cut_reask` for the first request,
`response_repair` for each repair) and `review_cut_reask_terminal_reason`;
an event before the call records the reason. A resumed tier is a new tier run
and has its own allowance; `review_inconclusive` is not retried within one
Architect run. Advisory reviews, planning reviews, the Breaker, the attack
authority, the entailment and final Judge calls, the review-conflict
authority and the fallback and post-conflict re-reviews keep their one
output-limit re-ask. Residuals: a cut tied to the prompt may repeat; the
request uses one call of the gating role's allowance; and an
`output_length_exhausted` row followed by a cut re-ask row is not by itself a
tier that failed closed.

Before final acceptance, Tier recaptures exact shipping bytes and checks their
plan binding, adversarial state, scope, and final gate evidence. Budget, model
transport, incomplete accounting, failed review, or unresolved writer settlement
cannot authorize a partial tier. A failed run restores only after exact
settlement and retains its typed terminal reason. A recovered server error
booked at its pre-send upper bound under a development budget ledger (see the
[benchmark guide](../BENCHMARKS.md)) is not incomplete accounting here: its
worst case counts against the budget and the tier goes on. Inside a review
whose sources are too large for one prompt, so that they are reviewed in
chunks, such an error still stops that review on accounting.

Programmatic `run_tier(..., cwd=...)` requires an explicit source root. Its
optional `writer_frontier` binds one exact directive per lane, independent
checkouts/journals/backends, deterministic integration order, and one owning
landing transaction. It rejects incompatible breach, review, smoke variants,
restart, wrapper worktree, and skipped verification before writing. A concurrency
count never authorizes simultaneous writes to a shared checkout. See the
[orchestration facade](../../orchestration.py).

A standalone `--worktree` invocation uses a detached checkout of the selected
repository's `HEAD`. The worktree shares Git metadata and the host environment.
Project commands still require a trusted environment. Check nested source
dependencies separately. Worktree creation does not initialize submodules.
A retained journal or cleanup failure may prevent worktree removal.

Workspace selection and resume are independent. `--restart` requests fresh
slice execution. Otherwise, the workflow checks prior records and reconstructs
eligible changes where needed. The old checkout's unsaved edits do not
automatically carry over.

## Building Python, Rust and C# products together

Use the canonical language ID `dotnet` for C# on modern .NET. The
following excerpt of a product Spec builds an SDK solution and verifies
one named C# test project on .NET 10, alongside Python and Rust. Merge
the fields into the product's existing project context and constraints.

```yaml
project_context:
  runners:
    build: crucible.common.runners.polyglot
    verify: crucible.common.runners.polyglot
  runner_parameters:
    per_language:
      python:
        project_subdir: simulation
      rust:
        project_subdir: motion
      dotnet:
        project_subdir: services
        project: Warehouse.sln
        test_project: Orders.Tests/Orders.Tests.csproj
        target_framework: net10.0
constraints:
  - kind: languages
    languages: [python, rust, dotnet]
```

Each path is relative to the selected checkout or, for the .NET project
files, its `project_subdir`. The build accepts an SDK project, `.sln` or
`.slnx` solution. Install the SDK selected by the repository's
`global.json`, the target framework or targeting pack and the project's
VSTest-compatible test adapter. Verification uses MSBuild 17.8 or later
to identify the selected test assembly. Python's bundled verifier uses
`uv run pytest` by default. Keep the Python product's source and its
`pyproject.toml` in Git, and commit `uv.lock` when the product uses a
locked environment. Rust uses Cargo. Provision these in the
environment that runs the workflow. [SDK selection](https://learn.microsoft.com/en-us/dotnet/core/tools/global-json)
· [VSTest](https://learn.microsoft.com/en-us/dotnet/core/tools/dotnet-test-vstest)
· [MSBuild property evaluation](https://learn.microsoft.com/en-us/visualstudio/msbuild/evaluate-items-and-properties)

For a slice that changes only the C# service, set the planned directive's
`blast_radius.languages` to `[dotnet]`. The dispatcher honors declared
order and stops on the first failure. Verify each test project and target
framework that the product claims, using a separate slice selection for
each. The .NET test runner expects the project's Debug output to be inside
the project directory and identifiable by the target framework. A fresh
VSTest TRX report must contain flat test-result rows identifying the
tests that executed against that assembly. Microsoft.Testing.Platform
and nested result formats require a separately qualified adapter. A
missing report, no tests, all tests skipped, a failing test, or a compiler
error leaves verification unsuccessful.

The ordinary build/verify gate requires a build runner. A slice requesting
`tests` or `bench` also needs a `verify` or `test` runner. With `build_only`
or `skip` on the directive, the ordinary gate runs the build and omits the
verify subprocess. The separate `dev_verify` gate uses its own runner.

For C++, verification uses CTest 3.21 or later and a
fresh JUnit report. Skipped and disabled cases count separately from passes;
at least one test must execute. A requested Cargo benchmark must execute its
harness. Compile-only, help, list-only and empty target selections cannot
satisfy that gate. Cargo’s artifact stream identifies the selected executable.
When an explicit message format omits this evidence, a compile-only check
confirms the selection without running the harness a second time.

For ordinary `tests` verification, the shared check considers four optional
numeric counts. Each must be a nonnegative whole number within the exact
integer limit of 9,007,199,254,740,991. Reported `tests_run` and `tests_passed`
must be positive. Passes cannot exceed runs. Reported `tests_failed` must
be zero. Positive `tests_skipped` with neither runs nor passes blocks the
gate. Required verification on resume applies the same rules to stored
counts.

A successful custom command can omit these counts. The shared check does
not establish which tests ran, or require passes and skips to account for
every run. Require adapter-specific reports for a particular test population.
Benchmarks and development gates have their own evidence requirements.

The bundled .NET runner does not attest benchmark performance or generate
exact per-finding C# assurance evidence. A tier or handoff requiring that
evidence must report the unsupported capability. Use a separate authorized
review of the C# artifact where the product accepts it. [Build and
review lifecycle](README.md)

## Options

`uv run crucible tier --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--backend-config` | Explicit closed routing YAML override; roles and discovery are defined by the workflow. |
| `--backend-limit-deadline-seconds` | Finite positive monotonic deadline for each provider invocation; pair with limit mode. |
| `--backend-limit-mode` | Explicit strict or diagnostic provider-limit admission; pair with the invocation deadline. |
| `--breach-tests` | Override the breach test file path (forwarded to workflows.breach). |
| `--budget-usd` | Cumulative USD budget for the tier invocation. |
| `--build-retries` | On a build_failed / verify_failed slice, re-invoke the implementer with the compiler/test error + its prior diff as feedback, up to this many times, before halting. Lets non-trivial edits self-correct strict (-Werror) build slips. 0 disables. Default: 2. |
| `--build-timeout-s` | Per-slice build subprocess timeout in seconds (default: 3600). Set 0 or a negative value to disable the cap. |
| `--cwd` | Repo root for build/verify and breach subprocesses (default: process cwd). |
| `--diagnostic-cost-policy` | Explicit diagnostic-only conservative cost interval policy; results remain non-promotable. |
| `--implementer-read-call-limit` | Maximum consecutive source-tool reads per implementer call without a successful write (default: 96). The workflow warns near the boundary and denies only further reads; a successful write resets the counter. |
| `--max-breach-rounds` | Override max Breaker/Defender/Judge cycles in Phase 3. |
| `--max-concurrent-slices` | Requested model concurrency. Mutations sharing one checkout are always staged serially under exclusive transactions; parallelism is only safe across distinct checkout roots. |
| `--max-turns` | Turn limit for each slice's implementer phase. The default is 50. |
| `--no-reap` | Skill-internal postmortem opt-out: skip exact mutation-journal recovery and lifecycle-ordered retained-state reconciliation at Tier startup. Default behavior restores dead journals first, then cleans only current-plan attached failure/scope evidence that cannot overlap newer or accepted bytes. Retained-state cleanup is atomic and publishes a CAS-bound settlement. Forward --no-reap only when an operator must preserve the crashed intermediate state. |
| `--persistence-veto-threshold` | Override the breach persistence veto threshold. |
| `--response-retry-budget` | Response retry budget. See parser help for accepted values and defaults. |
| `--restart` | Bypass slice reuse for the selected tier. Independent of worktree selection. |
| `--skip-breach` | Skip Phase 3 breach pass. |
| `--skip-build-verify` | Skip per-slice build and verification. Other enabled gates still apply. |
| `--skip-mutation-scope` | Skip the per-slice mutation_scope check that enforces source-level marker regions declared on directive.mutation_regions. Slices without mutation_regions are unaffected; this flag exists for debugging the enforcement layer itself on a tier whose markers may have drifted. |
| `--skip-review` | Skip Phase 4 rubric reviews. |
| `--skip-smoke-bench` | Skip the Phase 2.5 tier-level smoke bench. The smoke bench runs only when the tier carries a smoke_bench_config; this flag lets operators bypass even that when investigating a tier regression manually. |
| `--skip-smoke-check` | Skip the Phase 1.5 language-aware smoke check (cargo check / compileall + ruff F) that runs before per-slice build/verify. The smoke check is cheap (~seconds) and catches syntax-only diffs before they burn the full build (~minutes). Use only if the smoke check is itself problematic for a specific tier. |
| `--smoke-baseline-commit` | Pin the Phase 2.5 baseline lookup to a specific commit's measurement. Default None = use the latest stored measurement for the tier's smoke_bench_config.bench_id regardless of commit. |
| `--smoke-regression-threshold` | Halt when a shared metric worsens by more than this fraction of the absolute baseline. The default is 20%. Any worsening from zero exceeds a finite threshold. |
| `--smoke-timeout` | Per-slice smoke-check subprocess timeout in seconds (default: 120). Hard cap so a runaway cargo check on a misconfigured tree can't stall the tier. |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |
| `--tier` | Tier id (e.g. 't0', 't1') from spec.tier_dag. |
| `--verify-timeout-s` | Per-slice verification subprocess timeout in seconds (default: 3600). Set 0 or a negative value to disable the cap. |
| `--worktree` | Run in a temporary detached Git checkout. By default, the workflow uses the selected checkout directly. |

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. Normal Corpus runs retain manifest, saga, summary, result, and outcome
files; events, traces, and domain artifacts are conditional. Source:
[workflows/tier.py](../../workflows/tier.py).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Tier completed under the selected policy. Check which gates actually ran. |
| `1` | A required check failed or remained unresolved, the run stopped early, or a diagnostic-only run completed. |
| `2` | Setup/preflight failed, the tier id was absent, or Breach Judge issued `reject`. |
| `3` | A non-advisory review remained failing after its configured retry budget, or a gating reviewer returned no verdict. |

Read `status` and the phase records in `summary.json` with the typed outcome.
A completed tier can omit Breach or Review, skip per-slice verification,
or carry a `not_attacked` record under the policies described below.
When build/verify is skipped and Breach is disabled, a final gate can
record `success_skipped_by_policy` without running checks. A diagnostic
completion records `diagnostic_completed` and remains ineligible for
promotion or landing.

Exit 1 includes `slice_failed`, `slice_inconclusive`, `cancelled`,
`hard_fail_tool_mutation_indeterminate`, `incomplete_accounting`,
`budget_exhausted`, `empty_union_diff`, `smoke_regression`,
`smoke_bench_error`, `smoke_direction_config_error`, `breach_exception`,
`breach_failed`, `breach_inconclusive` and `final_binding_failed`.
`all_slices_transport_failed` and `incomplete_transport_failed` remain
non-successful and cannot authorize a partial tier, but `outcome.json`
classifies them as `retryable_failure`. This preserves the Slice transport
type for a fresh parent attempt after mutation and accounting settlement;
it does not continue Phase 2, breach, review, or promotion in the failed run.
An accepted breach whose final recapture, adversarial-state gate,
shipping-state gate, or plan binding cannot be proven against the original
plan terminates as `final_binding_failed`.

The shipping-state gate has a narrow replay for a repository test that fails
now and then, behind a workflow switch that is on
(`FLAKY_GATE_REPLAY_ENABLED` in `workflows/_flaky_gate_replay.py`). It acts at
the tier's shipping gate only: a slice's own gates, the tier's final gates and
the adversarial phase decide exactly as they do without it. Off remains a
supported state: the tier then never calls the replay decision, so it reads
neither the checkout nor the adversarial paths for it, and a red shipping play
fails the tier exactly as before. With the switch on, a red shipping play is
replayed only when it is a comparable
development-gate regression with one to three new failures, no worsened
failure and no other failed check; the final gate passed on the byte-identical
tier candidate with the same runner, merged parameters and test counts; the
workspace is unchanged; no restored non-plan adversarial test path exists; and
it can be excluded that the run changed, from the project base, the file that
holds a failing id's test. That changed-path rule answers this one question and
refuses the replay whenever the answer is "cannot be excluded": refusing costs
only a replay (the gate fails as before), passing wrongly would let a run's own
breakage through. It recognises a fixed table of id shapes
(`RECOGNISED_ID_SHAPES` in the module: a path with a source extension before
`::`, the Cargo integration-target, unit-test, doc-test and source-less
labels, a head without a source extension before `::` such as a Go import path
or a suite title, and an id without `::`); an id of any other shape (empty
parts, control characters, a path with `..`, punctuation only) is refused
beside any changed path. Every id is refused when a changed path is its file
or lies in the directory it names (a test tool's project name before the path
is ignored) and whenever any `_test.go` file changed. An id names a file only
when the file before `::` looks like a test file (a segment holding `test` or
`spec`); a head that names a product file, such as a suite title beginning with
`lib/config.js`, is treated as an id that names no file. An id that names a
file is also refused when a changed test-looking path has a file name occurring
in the id; a Cargo unit-test, doc-test or integration-target id also when a
Rust file under the first directory of its source path changed, and a Cargo id
that names no source path when any Rust file changed; an id of Cargo's
doc-test harness also when any changed path has no source extension, because a
doc-test can be included from a text document such as a README; an id that
names no file also when any changed path looks like a test file or a changed
file's name occurs in the id. This rule has named limits. A failing id that
names no file is not refused for a changed spec file whose path holds neither
`test` nor `spec` and whose name does not occur in the id. A title that itself
names another test-looking path is read as naming that file, so a changed test
file elsewhere whose name is not in the id does not refuse it. A changed
support file of a test is not refused unless one of the rules above catches it:
a Jest snapshot, a `conftest.py`, a suite's shared fixtures and helpers, a base
module from which a test inherits its body, a file that generates tests (a
build script, a fixture that generates cases), and a Rust module loaded through
a path attribute from outside the directory the Cargo rule covers. The file-name
rule matches parts of words, so it can refuse more than needed (a changed
`render.test.js` refuses an id holding `renders`; a one-letter name refuses
almost any id); that is over-strict, not unsafe. An untracked file under an
ignored path is not in the run's changed paths. A runner can name a file that
does not hold the test: Jest names the entry file it ran while the test is
declared in a module that file loads, node test can report a location in a
built bundle while the test's source is another file, pytest names the module
that collected a test defined in another one, and a Cargo harness names the
crate root or target file whose modules hold the tests. So every id that the
rules above let through and that names a file must also be verified from
content, whatever the file's extension: a test-looking file before `::`, a
Cargo integration target, a crate's unit tests and a doc-test. The tier hands
the rule one reader of its
checkout. The reader gives only the bytes of a named regular file under the
checkout's top level. It refuses a symbolic link anywhere on the path, a path
outside the checkout, a non-file and a file over the size bound. It never lists
a directory and never runs anything. The replay stays possible only when all of
the following hold. The named file exists, is not among the run's changed paths,
is at most 4 MiB and is UTF-8 text. The id has a leaf title, taken from how
the runner's parser builds the id: for a JavaScript or TypeScript file the last
part of the title path after Jest's ` › ` or else after ` > ` (node test, AVA,
Mocha); for a Python file the pytest function's name without its parameter
brackets (or the last element of a doctest's dotted name); for a Rust file, a
Cargo integration target or a crate's unit tests the last `::` segment of the
test path; for a doc-test the last `::` segment of its item. An id whose leaf
cannot be defined with certainty (a file of any other extension, a Rust test
printed with ` - should panic`, a doc-test without an item or of a generic
item, a pytest id cut inside its parameters) is refused
(`test_title_undefined`), never guessed. The leaf has at least four characters
and occurs literally in the named file. The leaf title
occurs literally in no file the run changed or added. A changed or added file
that cannot be read, is too large or is not text refuses the replay; a deleted
path holds nothing. At most 512 files and 32 MiB are read for one decision.
Anything else refuses the replay with a reason of its own (for example
`test_title_not_in_named_file` or `test_title_in_changed_file`), and the gate
fails as before. An id that names no file (a Go package, a suite or module
title, a Cargo harness without a source path) is not read. The content check
has named limits. A test whose title is in the unchanged named file can still
depend on a changed helper or on changed product code; the replay's base
evidence and green replay cover that case. A title that occurs as text in an
unrelated changed file refuses the replay, and so does a title written with
escapes, concatenation or a template, a test generated by a macro or inherited
from a base class, and a Cargo test declared in another module of its crate or
target (its name is not in the named file); all are over-strict, not unsafe.
The path and content rules carry three further over-strict refusals: a
changed file whose name holds a backslash is refused as outside the checkout
(`changed_file_outside_checkout`) although it is inside; a changed path whose
spelling with surrounding whitespace and slashes stripped equals the named
file (for example the named path with a trailing space) is refused as a
changed named file (`named_test_file_changed`) although the named file did not
change; and for ids that name no file a changed path of only whitespace is
skipped by the path rules.
An admitted red play is replayed as a series of pairs. A pair is one call of
the runner's base evidence mode, which plays the gate's suite exactly once on
the unchanged code for every replayed id, followed by one play of the whole
gate on the candidate, with the gate's own arguments. The series plays at
least 15 and at most 20 pairs per id and evidence record, and stops after the
first pair from the fifteenth on in which every replayed id has failed, on a
counted base play, by itself. A base failure of one id is evidence for that
id only; a failure of any other id, on the base or on the candidate, is never
evidence and never enters another id's counts. Before the first pair, every
replayed id must have at least 15 base plays left in the evidence record;
otherwise nothing is asked (`no_base_evidence`, `evidence_budget_used`).
Only the base failures of the decision's own pairs count: a base failure that
an earlier decision found is not evidence for a later one.

Every candidate play before the last must pass an exact validity test, or the
series stops and the red play stands (`not_tolerated`,
`candidate_play_invalid`, with the test's word). It must be one of two forms:
green (`success`, return code 0, clean base attempted and passed, no new
failure) or red (`dev_verify_failed`, return code 1, the red play's exact
runner values, at least one new failure). It must also be structurally valid
with a complete failure set, compared with the cached clean-base outcome
rather than a fresh base play (`baseline_differs`), free of plan build
settings and of any other failed check, free of worsened failures, with tests
run, neutral counts and preexisting failures equal to the red play's (and,
in the red form, failed plus errored equal to new plus preexisting), and with
the same parser kind in its diagnostic note as the red play's, both absent
included (`parser_differs`). Its new-failure id list is the one source of an
id's candidate failures: present when it has new failures, exactly as long as
its count of new failures (`ids_truncated`, which a play with more than 20 new
failures always gives, because the runner keeps 20), unique strings kept
exactly as the runner's bounding keeps them (`ids_invalid`), and no shortened
id (`id_shortened`). The run's own red play is not counted: it is the play that
selected the id.

The no-excess rule is evaluated once, at the end of the series: an id whose
candidate failures (over the candidate plays before the last) are at least 3
and at least its base failures plus 3 fails the decision closed
(`not_tolerated`, `candidate_excess`). The red play is tolerated only when every
replayed id has a base failure of its own in the series; the base calls equal
the candidate plays and number at least 15 (one more base call than candidate
plays is never tolerated: `pairs_unequal`); every base call is complete and
left the clean base clean, on one and the same clean base, with one parser
kind across its counted plays (equal to the red play's when its note carries
one); no flag is set; every earlier candidate play passed the validity test;
the last candidate play is `success` with zero new and worsened failures, the
same tests run and neutral counts, as a single replay play had to be, and in
addition was compared with the cached clean-base outcome; and the workspace,
scope, Git metadata and candidate are proven unchanged after every candidate
play. Anything else ends the tier exactly as before
(`shipping_build_verify_failed`).

The whole series runs inside a window of twice the gate's verify window (7,200
seconds at the default; twice the default when the verify window is
unbounded). A pair after the first starts only while twice the longest pair so
far plus 30 seconds remain. Each base call and each candidate play gets the
lesser of the verify window and the time left, so every candidate play of a
series is bounded even when the gate's own play is not. When the window ends
before the stopping rule is met, or a base call or candidate play runs out of
time, the decision is `replay_timeout` (`window_exhausted`): no evidence, the
red play stands. The window equals the longest a single replay could take
before, so a tier's longest replay stop is not made longer; its expected cost
is about 15 to 20 pairs of two plays where a single replay took up to eleven
plays. Each tier's shipping gate can admit its own series, so a run spends at
most one window per tier that admits one (three windows for three tiers). A
caller that bounds a whole run from outside can cut a run during a series: the
cut leaves the progress record up to the last finished pair and no gate
record, no stop note and no final status for that tier.

What a tolerated red means. At the shipping gate the tier's reviews and its
adversarial phase have already run, and the green last candidate play becomes
the tier's accepted outcome, checkpoint and bindings. No later play of that
tier plays the suite again, so at the shipping gate of the last tier nothing
in the product checks a tolerated test again; only a grader outside the
product sees it. A tolerated replay shows that each id failed on the unchanged
code, that the candidate did not fail it markedly more often in the series,
and that the last play of the unchanged candidate was fully green; it does not
show that the candidate leaves the test's failure rate unchanged.

The rule's chances, as exact binomial sums for one replayed id whose test
fails with chance p on a base play and q on a candidate play, independently
(the rule before this series: up to ten base plays stopping at the first
failure, then one candidate play that must not fail the id). Each cell reads:
tolerated under this rule / under the earlier rule (discrimination ratio under
this rule / under the earlier rule), where the discrimination ratio is the
chance of tolerating a red of the repository's own flake (q = p) over the
chance of tolerating a red the candidate made more likely (q > p): a higher
ratio means a tolerated red is less likely to be candidate-made. At q = 1 both
rules tolerate with chance 0. A dash marks a candidate rate of 1 or more, or
not above p.

By multiples of the base rate:

| p | q = p | q = 1.5p | q = 2p | q = 3p | q = 4p | q = 8p |
|---|---|---|---|---|---|---|
| 0.004 | 0.077 / 0.039 | 0.077 / 0.039 (1.002 / 1.002) | 0.076 / 0.039 (1.004 / 1.004) | 0.076 / 0.039 (1.008 / 1.008) | 0.076 / 0.039 (1.012 / 1.012) | 0.074 / 0.038 (1.030 / 1.029) |
| 0.01 | 0.180 / 0.095 | 0.179 / 0.094 (1.005 / 1.005) | 0.178 / 0.094 (1.010 / 1.010) | 0.176 / 0.093 (1.021 / 1.021) | 0.174 / 0.092 (1.034 / 1.031) | 0.163 / 0.088 (1.104 / 1.076) |
| 0.02 | 0.326 / 0.179 | 0.322 / 0.177 (1.011 / 1.010) | 0.318 / 0.176 (1.023 / 1.021) | 0.310 / 0.172 (1.052 / 1.043) | 0.298 / 0.168 (1.091 / 1.065) | 0.228 / 0.154 (1.431 / 1.167) |
| 0.0333 | 0.475 / 0.278 | 0.465 / 0.273 (1.021 / 1.018) | 0.454 / 0.268 (1.047 / 1.036) | 0.423 / 0.259 (1.123 / 1.074) | 0.381 / 0.249 (1.246 / 1.115) | 0.173 / 0.211 (2.748 / 1.318) |
| 0.05 | 0.607 / 0.381 | 0.584 / 0.371 (1.040 / 1.027) | 0.554 / 0.361 (1.096 / 1.056) | 0.473 / 0.341 (1.285 / 1.118) | 0.372 / 0.321 (1.630 / 1.188) | 0.065 / 0.241 (9.41 / 1.583) |
| 0.0705 | 0.706 / 0.482 | 0.658 / 0.464 (1.073 / 1.039) | 0.595 / 0.445 (1.188 / 1.082) | 0.436 / 0.409 (1.620 / 1.179) | 0.276 / 0.372 (2.557 / 1.295) | 0.009 / 0.226 (75.4 / 2.132) |
| 0.10 | 0.768 / 0.586 | 0.675 / 0.554 (1.139 / 1.059) | 0.558 / 0.521 (1.378 / 1.125) | 0.313 / 0.456 (2.452 / 1.286) | 0.135 / 0.391 (5.693 / 1.500) | 0.000 / 0.130 (very large / 4.500) |
| 0.109 | 0.775 / 0.610 | 0.667 / 0.573 (1.162 / 1.065) | 0.535 / 0.535 (1.448 / 1.139) | 0.275 / 0.461 (2.816 / 1.324) | 0.104 / 0.386 (7.479 / 1.580) | 0.000 / 0.088 (very large / 6.961) |
| 0.15 | 0.765 / 0.683 | 0.599 / 0.622 (1.278 / 1.097) | 0.417 / 0.562 (1.836 / 1.214) | 0.137 / 0.442 (5.590 / 1.545) | 0.024 / 0.321 (32.2 / 2.125) | — |
| 0.20 | 0.716 / 0.714 | 0.499 / 0.625 (1.435 / 1.143) | 0.288 / 0.536 (2.488 / 1.333) | 0.046 / 0.357 (15.6 / 2.000) | 0.001 / 0.179 (516 / 4.000) | — |
| 0.266 | 0.645 / 0.701 | 0.384 / 0.574 (1.681 / 1.221) | 0.163 / 0.447 (3.966 / 1.568) | 0.005 / 0.193 (130 / 3.634) | — | — |

At fixed candidate rates:

| p | q = 0.08 | q = 0.13 | q = 0.18 | q = 0.24 | q = 0.30 | q = 0.50 |
|---|---|---|---|---|---|---|
| 0.004 | 0.069 / 0.036 (1.112 / 1.083) | 0.059 / 0.034 (1.293 / 1.145) | 0.046 / 0.032 (1.650 / 1.215) | 0.031 / 0.030 (2.512 / 1.311) | 0.018 / 0.028 (4.384 / 1.423) | 0.001 / 0.020 (79.6 / 1.992) |
| 0.01 | 0.163 / 0.088 (1.104 / 1.076) | 0.141 / 0.083 (1.280 / 1.138) | 0.111 / 0.078 (1.626 / 1.207) | 0.073 / 0.073 (2.454 / 1.303) | 0.043 / 0.067 (4.235 / 1.414) | 0.003 / 0.048 (72.1 / 1.980) |
| 0.02 | 0.298 / 0.168 (1.091 / 1.065) | 0.259 / 0.159 (1.260 / 1.126) | 0.205 / 0.150 (1.587 / 1.195) | 0.138 / 0.139 (2.360 / 1.289) | 0.082 / 0.128 (3.995 / 1.400) | 0.005 / 0.091 (61.2 / 1.960) |
| 0.0333 | 0.443 / 0.264 (1.073 / 1.051) | 0.386 / 0.250 (1.231 / 1.111) | 0.310 / 0.236 (1.534 / 1.179) | 0.212 / 0.218 (2.238 / 1.272) | 0.129 / 0.201 (3.691 / 1.381) | 0.010 / 0.144 (49.2 / 1.933) |
| 0.05 | 0.579 / 0.369 (1.049 / 1.033) | 0.508 / 0.349 (1.195 / 1.092) | 0.414 / 0.329 (1.468 / 1.159) | 0.291 / 0.305 (2.089 / 1.250) | 0.182 / 0.281 (3.337 / 1.357) | 0.016 / 0.201 (37.6 / 1.900) |
| 0.0705 | 0.695 / 0.477 (1.016 / 1.010) | 0.616 / 0.451 (1.146 / 1.068) | 0.510 / 0.425 (1.385 / 1.134) | 0.369 / 0.394 (1.914 / 1.223) | 0.240 / 0.363 (2.941 / 1.328) | 0.026 / 0.259 (27.3 / 1.859) |
| 0.10 | — | 0.716 / 0.567 (1.073 / 1.034) | 0.606 / 0.534 (1.267 / 1.098) | 0.457 / 0.495 (1.682 / 1.184) | 0.313 / 0.456 (2.452 / 1.286) | 0.043 / 0.326 (17.7 / 1.800) |
| 0.109 | — | 0.737 / 0.596 (1.051 / 1.024) | 0.629 / 0.561 (1.232 / 1.087) | 0.479 / 0.520 (1.617 / 1.172) | 0.334 / 0.479 (2.322 / 1.273) | 0.050 / 0.342 (15.6 / 1.782) |
| 0.15 | — | — | 0.703 / 0.659 (1.088 / 1.037) | 0.562 / 0.610 (1.360 / 1.118) | 0.417 / 0.562 (1.836 / 1.214) | 0.083 / 0.402 (9.24 / 1.700) |
| 0.20 | — | — | — | 0.633 / 0.678 (1.132 / 1.053) | 0.499 / 0.625 (1.435 / 1.143) | 0.132 / 0.446 (5.41 / 1.600) |
| 0.266 | — | — | — | — | 0.580 / 0.668 (1.112 / 1.049) | 0.208 / 0.477 (3.109 / 1.468) |

Where this rule tolerates a candidate-made increase more often than the
earlier rule: at every base rate below about 0.20 (0.2016), for candidate rates
above p up to the crossover in the table below; above 0.2016 it tolerates every
q at or above p at most as often as the earlier rule. A doubled candidate rate
is tolerated more often than before below a base rate of 0.109 (at 0.109 both
give 0.535).

| p | 0.004 | 0.01 | 0.02 | 0.0333 | 0.05 | 0.0705 | 0.10 | 0.109 | 0.15 | 0.18 | 0.20 | above 0.2016 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q crossover | 0.243 | 0.242 | 0.239 | 0.235 | 0.231 | 0.226 | 0.220 | 0.218 | 0.210 | 0.205 | 0.202 | none |

Strong candidate-made rates (0.30 and 0.50 above) are tolerated less often
than before at every base rate. The discrimination ratio is at or above the
earlier rule's in every cell computed (for one, two and three replayed ids),
so at any prior a red tolerated by this rule is never more likely to be
candidate-made than one tolerated before; what rises at low base rates is how
often a red is tolerated. A true repository flake is tolerated more often than
before below a base rate of about 0.20 (for example 0.765 against 0.683 at
0.15, and 0.475 against 0.278 at 0.0333) and less often above it (0.645
against 0.701 at 0.266), where the flag's false alarm costs more than the
extra base plays gain. No rule of this paired form that keeps any rescue
tolerates a candidate-made increase at most as often as the earlier rule at
every base rate. With three or more new failures, or failures of other ids in
the candidate plays, the chances are lower: other ids are never tested for an
excess, and a play whose preexisting failures or other ids change stops the
series.

Every decision that reached the planning of its first pair is recorded in
`summary.json` under `phase_5_flaky_gate_replay` (schema
`crucible.tier.flaky-gate-replay.v3`): the ids, the earlier and red plays with
their log names and digests, every pair (the base call's record, status and
finds, the candidate play's values, cache hit and validity word), per id the
base failures, the candidate failures, the pair, fingerprint and output digest
of its first base failure and its flag, the window and the seconds used, the
last candidate play and the workspace proof. A decision refused before that
point writes no gate record; one refused there because an id has too few base
plays left is recorded as `no_base_evidence` without a call. After each
finished pair (its candidate play and workspace proof) the tier appends one
JSON line to `flaky_gate_replay_progress.jsonl` in its run directory (schema
`crucible.tier.flaky-gate-replay-progress.v1`): the pair, the base call's
status word, the candidate play's word, per position (no id text) the counts
so far and the pair of the first base failure, and the window, seconds used
and longest pair. It holds counts, seconds and closed words only; a fault in
writing it is counted (`progress_faults`) and changes no decision, and nothing
in the product reads it.

With the switch on, every shipping play that is not green also writes a
structured stop note under `phase_5_shipping_stop_note` (schema
`crucible.tier.shipping-stop-note.v1`): whether the play was red or unusable,
its classification and counts, the state before the decision, the admission's
word (`admitted`, or one word of a fixed set; any other is written
`unlisted`), whether the earlier play was green and the candidate equal to it,
the decision's status and reason, the stopping play's validity word, the pairs,
the per-position counts and flags, the plays that failed other ids, the
window and seconds used, the progress faults and whether the red play was
tolerated. It holds no test name, id, digest of an id, path or output text,
decides nothing and is read by nothing in the product; a fault in building it
writes a minimal note with `note_fault` set and leaves the tier's outcome
exactly as without the note. With the switch off nothing is written.

`run_tier(flaky_evidence=...)` lets a caller that runs several tiers of one run
share one in-memory evidence record, which then counts the base plays of every
tier call against the 20 per id; without it each tier call keeps its own. The
Architect passes none, so each tier call of a run keeps its own evidence
record. The switch and the series' modules are bound into the DeepSWE run
checkpoint, so a run started before they changed is not resumed after it.

The post-attack final gate can run the same replay under a second switch,
`FLAKY_FINAL_GATE_REPLAY_ENABLED`, which ships off. It acts only while both
switches are on, so turning the first one off stops every replay. Off, the
tier takes no capture, computes no key, counts nothing, passes the attack
phase nothing new and writes no record of this step, and every verdict is as
before. On, a red final play that is a comparable regression may be replayed
only when records the tier wrote before the decision show all of these, else
it fails exactly as before (`final_build_verify_failed`, same message and
restores) with one refusal word in `phase_5_final_gate_stop_note`: no
obligation re-proof was required (`obligations_required`); the call produced
its own candidate, that is the lineage held no Implementation of the tier's
slices and no unreadable record when the call started, and the candidate
differs from the one captured before the call's first writer
(`candidate_carried`, record `phase_1_call_origin`); the attack phase ended
with return code 0 and the typed status `no_attacks`, and its settlement play
was green and noted its binding key (`no_earlier_play`, record
`phase_3_settlement_play`); the phase wrote nothing by its round records, no
seed was deferred to it, and no generated test file exists (`attack_phase_wrote`);
the tier candidate before and after the phase is the same
(`attack_phase_bytes_differ`); the candidate digest kept before the final play
equals it (`final_digest_missing`, `final_digest_differs`, record
`phase_5_final_gate_candidate`); no implementer ran and no review retried,
reconciled or fell back between the two plays (`writer_between`); the tier's
write surface is not empty (`empty_tier_scope`); both plays have the same
binding key, that is the same gate, runner, parameters, declared surface,
accepted reference and plan build settings (`command_differs`). Then the
shipping gate's rules apply from the selection of the red play's own ids on,
with the same constants, window, pairs and evidence record; the earlier play
is the settlement play. A tolerated final play is never the earlier play of a
later replay: the tier call keeps at most one tolerance (`tolerated_already`),
and with the switch on the shipping gate also refuses a candidate an earlier
tier call may have seen (`candidate_carried`). Its gate record and progress
lines carry `gate: final`.

What stays open, in plain words. The bytes the settlement play ran are
bracketed by tier captures before and after the attack phase, not captured at
that play's own moment; a write made and undone between them by a writer the
phase's records do not show is not excluded. Bytes that an unrelated lineage
produced byte for byte, and tolerated there, can be tolerated once more here;
the shipping replay carries the same residual today. One test id can be
tolerated once per tier in one walk, each time on a new candidate (the
tier-scope candidate), as the shipping replay can today; that is within one
tolerance per candidate. Two capture points are new, both only with the switch
on: the candidate before the call's first writer and the delta over the
post-attack scope before the final play; a fault in either leaves no digest and
only refuses. Before the switch is ever turned on, a trace of the dev_verify
runner's baseline identity across its lanes is required, without any model
call.

A DeepSWE Go development gate also requires that every top-level
`func TestXxx` a declared `_test.go` file adds over the clean base ran: a
`pass` or `fail` record of it in its package, from a build the gate ran that
compiled the file (a skip is not a run). A test that did not run, or a
declared test file that is absent or cannot be read, fails the gate
(`dev_verify_failed`) with a message that names the builds the gate ran and
the plan's recorded build settings; a toolchain or clean-base anomaly is
`dev_verify_unavailable`. When the accepted plan records `build_settings`,
each development gate runs its own command unchanged and then the
runner-owned Go form once more per setting (`-tags`), each build compared
with the clean base's run of the same command, and a breach round observes
each attack under every build that compiles the attack file; an attack file
the default build compiles must be compiled by every such build, and one no
build compiles is a channel failure. A clean base that gives no valid
outcome under a recorded setting makes the gate unavailable, so the slice
halts inconclusive rather than failing or passing. All builds share the
gate's one runner deadline. A plan without settings runs the same commands
as before.

The added Go test files of a DeepSWE candidate may not depend on each other.
A Go development gate whose surface declares a `_test.go` file lists the
candidate's new test files (untracked or added to the index, read only, and
declared files the clean base does not have). In every directory holding two
or more of them, it scans every `.go` file whatever its build constraints,
and each added file the surface declares may not use top-level names that
only other added test files declare: by bare name, as an unexported method
those files add to a package type, or, from an external test package,
through the import of the package under test or a dot import. An exported
method is never counted, so a call of another type's method of the same
name cannot fire. A dependency fails the gate
(`dev_verify_failed`) with a message that names the file and the names; an
added test file that cannot be read, or that is not Go when the gate's own
run already failed, fails it the same way. A listing, transfer, toolchain or
clean-base anomaly, or a scan failure on a gate whose run passed, is
`dev_verify_unavailable`. A gate whose command timed out skips the check and
stays a timeout. The DeepSWE option `--go-test-file-deps off` turns the
check off; with fewer than two added test files in a directory nothing is
read and the record is unchanged.

A DeepSWE declared existing test file of a Python, JavaScript, TypeScript or
Rust gate is played on the clean base and the candidate's play is compared
with that play. When the clean base's play gives an outcome the parse finds
invalid, the gate plays the clean base once more, but only while the
remaining deadline covers twice the first play's wall time. A valid second
play is compared as usual. Otherwise the candidate's valid play is judged
alone against the floor of the invalid plays: it must run at least the
highest test count they parsed, have no more skipped or non-passing tests
than the lowest of theirs, and fail no test, since no failure is forgiven
without a valid clean-base play; it must also have been played with the
focused command the clean base derives for itself. A floor that is met
passes the file, and a floor that is missed is the candidate's
`dev_verify_failed`, which the model may retry. A clean-base fact that leaves
the file without a usable comparison makes the gate `dev_verify_unavailable`,
so the slice halts inconclusive and no model retry is spent on it: the clean
base's plays parsed no test count, a play was cut off by the gate's deadline,
the focused command derived on the clean base differs from the one played,
the baseline cache failed or held an outcome this play did not produce, the
accepted predecessor's focused command for the file changed, or the file's
clean-base path could not be read. A deadline that runs out during these
plays ends the probes as a timeout. The gate output writes a
`clean_base=unusable` record of both plays and the floor, a note that names
the clean base, and for an unavailable file `status=clean_base_unavailable`
with its kind. A candidate's own invalid play, including one that left
processes behind, stays `dev_verify_failed`, with one exception, the
base-leftover rule, which is on. It was switched on after a model-free replay
of kept plays in the real container showed the supervisor's census reading no
live leftover on any measured play, refusing every injected case, and leaving
the deadline verdict and its time unchanged. Under it, a candidate's play of a declared
file that exists at the clean base, with no accepted predecessor outcome,
that ended under the exec supervisor's own leftover verdict is judged on its
results against the floor when the supervisor's census of the play shows a
normal exit at status 0 and no live leftover, the output parses completely
with no failure under that status, the deadline covers twice the play's time,
both clean-base plays are produced by this gate (never from the cache) under
the same verdict with parsed counts, not cut off, with the same focused
command and no live leftover, and the candidate's play left no more
already-exited processes than the larger count of the two clean-base plays.
The guarantee is no live leftover and no more leftovers than the clean base
leaves. The residual it accepts by decision is an already-exited leftover of
the candidate's own within that count, on a declared file that exists at the
clean base. Every judgment or refusal writes one
`path=<file> base_leftovers=<judged|refused> refusal=<reason>` record line
(the census, both clean-base plays, the floor, the comparison, the guarantee
and the residual) and a note. Every unmet condition leaves the play the
candidate's `dev_verify_failed`, as before, never `dev_verify_unavailable`,
with one exception: a gate deadline that runs out during one of the rule's
own clean-base plays. When that play is the gate's last step that needs the
deadline, the rule refuses the cut-off play and the gate ends with the
timeout's status, still `dev_verify_failed`. Otherwise (another declared file
after it, the removal of paths the gate creates on the clean base, a later
gate step) that step cannot run, and the probes end as a timeout,
unavailable, as for any clean-base play the deadline ends. The rule plays the
clean base only while the deadline covers twice the candidate's play, and a
second time only while it covers twice the first clean-base play. These
bounds are against the time left, not against the steps after the plays: a
clean-base play that ends in time can still leave a later step too little
time, and the probes then end as a timeout, unavailable. A judged file
enters the tier's checkpoint with its outcome under status 0, so a later tier
plays it on the accepted-predecessor path. The rule's accepted-path
extension is on. It has its own switch, active only together with the
rule's, and was switched on after a model-free replay of kept plays in the
real container judged every measured repeat of a judged file's leaking play
on that path and refused every injected case. With it off the rule does not
apply there, and a version that still ends under the leftover verdict fails
there as before, except that a marked entry (below) read with the extension
off, as when it is switched off between tiers of one run, is refused by the
strict outcome decoder as by code from before the extension: the probes end
unavailable, an infrastructure outcome, not model feedback. With it on, a
judged file's reference entry carries one more key in its outcome,
`judged_under`, whose only value is `clean_base_leftover_floor_match`; a
later tier's play of that file with the same focused command that ends
under the leftover verdict with an invalid parse is judged under every
condition above, with two fresh clean-base plays in that gate, and the
outcome re-parsed under status 0 must also meet the accepted-predecessor
comparison with the judged version (no fewer tests, no more skipped or
non-passing ones), else the refusal `accepted_not_met`. A judged play reports
`status=accepted_base_leftover_match` and `baseline=accepted_base_leftovers`
and is marked again; its record line ends in `path_kind=accepted` and counts
`dev_verify_declared_test_base_leftover_accepted_plays`. Every refusal keeps
the status and return code the play has with the extension off. The fresh
clean-base plays run in the same clean-base container as every earlier
tier's, which the gate attests only in part (image, HEAD and a clean `/app`
worktree), an assumption the extension inherits from the rule. A
malformed mark ends the probes unavailable. Its remaining limit: a file
judged in one tier whose play is valid in a later tier enters that tier's
reference unmarked, so if a still later tier's play of it leaves the
leftovers again, it fails there as before. A clean-base checkout that a play
left unrestored ends the probes unavailable as before. Go keeps the rule
above; a declared non-Go file is judged on its own valid play only against
the counts of the clean base's invalid plays, because the probe already
judges a file absent at the base on the candidate alone. The main suite's
clean-base comparison keeps its unavailable answer; only a declared file's
focused probe gets the second play and the floor, because only that probe
already has a candidate-alone rule.

Three statuses record work that nothing judged. `outcome.json` classifies
them as `inconclusive`, never as a permanent failure, and none of them
continues the run, retries, or lands anything:

- `slice_inconclusive`: the slice's smoke check could not run to a verdict
  (`smoke_unavailable`), its build/verify gate could not run
  (`dev_verify_unavailable`), or its working-tree delta could not be captured
  (`hard_fail_capture`). The row in `phase_1_slices` keeps that classification,
  and `smoke_infrastructure_failure` reports the smoke flag. Such a slice is
  never handed to Breach. The status requires the slice transaction to have
  been restored (`rollback_applied`); otherwise the tier reports
  `slice_failed`. An uncaptured delta with writes outside the slice scope also
  stays `slice_failed`.
- A breach that proposes deferring a failed attack (see
  [breach.md](breach.md)) normally ends the tier `breach_failed`. Only when
  Architect passed this tier its deferral ledger, and the tier owes no attack
  itself, is the proposal checked: the child ended `incomplete` with exit 3
  and no accounting debt, no broken seed was deferred to it, the last round
  is the blocked Defender round carrying the proposal, every round admitted
  at most one attack and each admitted (candidate-classified and entailed)
  record names the proposed attack, the source is this tier, the TierDAG
  digest is current, and the destination recomputes from the stored named
  paths. Then the record is written `pending` to the ledger
  (`<spec>/attack_deferrals/ledger.v1.json`) and the tier continues on its
  own gated bytes (the breach restored everything) to its reviews and final
  gate; the summary adds `attack_deferral` and
  `phase_3_breach.attack_deferral`. A refused proposal adds
  `attack_deferral_refused` and halts as before. A tier given owed attacks
  without an enabled breach with attack authority and a ledger ends
  `setup_error` (`owed_attacks_without_breach_authority`). An implementer
  of a slice that may write a path an owed attack needs gets the attack and
  its exact requirement texts appended to its intent; the plan directive is
  unchanged. Before its reviews such a tier requires its breach to report
  every owed attack `observed`, or ends `breach_inconclusive`
  (`owed_attack_unobserved`), and then writes the records `observed`.
- A tier completes marked not attacked when its breach ended
  `inconclusive_breaker` (exit 3, typed `inconclusive`) only because the
  round-0 Breaker reply and its one re-ask were both cut at the output limit
  with no visible text: the single round carries the exact
  `breaker_cut_without_text` record (see [breach.md](breach.md)), it admitted
  nothing and has an empty attack ledger, the breach reports no owed,
  deferred, admitted-not-observed or re-asked attack and no transport-failed
  round, and the tier has no breach accounting debt, owes no attack, deferred
  no broken seed to its breach and accepted no deferral. The tier then writes
  `attack_phase: not_attacked`, `phase_3_breach.not_attacked`
  (`crucible.tier.not-attacked.v1`) and `phase_3_breach.reason:
  not_attacked` to its summary at once, writes the event
  `{"phase": 3, "attack_phase": "not_attacked"}`, and continues to its
  reviews and final gate on its gated pre-breach bytes. Its own status stays
  the one those reach (`complete` when they pass); the Architect never
  reports such a run `complete` (see [architect.md](architect.md)). Every
  other breach without a ruling, a cut with visible text, a cut in a later
  round, an unreadable length, and an admitted or owed attack halt as below.
  Nothing is deferred to a later tier.
- A tier also completes marked not attacked when its breach ended
  `not_attacked_safety_exempt` (exit 3, typed `inconclusive`; see
  [breach.md](breach.md)): one round, every ledger row marked and not
  observed in both phases, the no-change Defender with no file, records that
  name exactly the marked rows with a consistent count and severity tally,
  and no owed, deferred, absent, re-asked or transport-failed attack, no
  admitted attack proved passing, no breach accounting debt, no broken seed
  deferred to the breach and no accepted deferral. The mark is the same, its
  record `phase_3_breach.not_attacked` is
  `crucible.tier.not-attacked-safety-exempt.v1` with cause
  `all_admitted_safety_exempt`, the Judge decision, the count and severities
  of the exempt attacks and, per attack, its id, severity and bound
  requirements; the summary adds `safety_exempt_not_attacked_count` and
  `safety_exempt_not_attacked_severities` and the event carries the cause.
  The tier continues on its gated pre-breach bytes. Its `tier_completeness`
  review input, in every form and on every re-ask, gets a program-written
  section `ADMITTED ATTACKS NOT EXECUTED (SAFETY SKIP)` listing those ids,
  severities and bound requirements; the review is not required to address
  it and its rubric does not judge correctness. Without this cause the input
  is unchanged.
- `breach_inconclusive`: the breach child ended with an inconclusive,
  retryable, or cancelled outcome and its loop reached no ruling. The child's
  own status stays in `phase_3_breach.status`. This includes a deferred
  benchmark seed whose repair loop was lost; the seed is restored and its
  gate result stays in `phase_1_slices`. It also includes a breach round
  gate or the final shipping gate that could not run
  (`inconclusive_gate_unavailable`), also when Breach left a deferred seed
  unrepaired and its final shipping gate could not run. Two
  inconclusive child statuses record a deterministic refusal, not a lost
  ruling, and keep `breach_failed`: `inconclusive_post_strip_verify` (Breach
  accepted the candidate and the final shipping gate ran and did not pass
  it) and `inconclusive_workspace_mismatch` (the candidate was absent from
  the workspace). A gate that changed source or Git state or wrote outside
  the transaction scope ends with one of these two statuses whether or not
  it could run. A rewrite of a tracked path the entry check recorded, with
  the same bytes or symlink target, kind, permission bits, xattrs and a
  single link, is not a write outside the scope (see
  [deepswe.md](deepswe.md)). Any other failed breach child keeps `breach_failed` as well
  (`breach_reject` for `reject`); `outcome.json` classifies both as
  `permanent_failure`. A benchmark Rust tier, one with an authoring
  container, also ends `breach_inconclusive`, before
  any adversarial call and without a breach child, when the tier cannot
  prove each touched Cargo package: the diff touches more than four
  packages, a package cannot be proven, a package is not a member of the
  locked workspace, a touched Rust or manifest path belongs to no package,
  the generated test target of one of several touched packages cannot be
  proven (also when a 2015-edition package declares `[[test]]` targets
  without `autotests`, so Cargo would not discover the generated file), a
  generated file a plan slice owns would have to ship from a directory that
  did not exist, or held only ignored files, before the phase while another
  generated file is restored, or the
  `cargo metadata` query fails or times out. Then
  `phase_3_breach` is `{status: not_started, reason: crate_unprovable,
  message}`, the message carries the exact refusal, and the slices' bytes
  stay in the checkout. When the proof succeeds and the Spec names no
  crate, the tier's final and shipping gates after the adversarial phase
  run with `-p` and the proven package (for a diff over several packages,
  one `-p` per proven package), the scope of the breach child's own gates,
  so no tier gate after that phase rebuilds the package's workspace
  dependents. A refusal of the package's test target, of the
  Spec's `crate` or of an operator's `--breach-tests` path is not that proof
  and still raises out of the tier; for a diff over several packages the
  same test-target refusals end the phase this way instead, naming the
  package. A diff over several packages is refused this way, with a message
  that names the packages it spans, when the Spec sets `crate` or
  `cargo_features` or an operator passes `--breach-tests`. The crate
  proof's own refusal still raises out of a tier without an authoring
  container. A DeepSWE JavaScript tier whose
  clean preflight parser is lib0 ends the same way, before any adversarial
  call, when the attack file cannot be placed from the clean base (the clean
  base gives no single place, or a placement command could not run): then
  `phase_3_breach` is `{status: not_started, reason:
  lib0_placement_unavailable, message}`. A DeepSWE Go tier whose gate is a
  runner-owned Go form ends the same way, before any adversarial call, when
  the predicted attack file lies in a package the form excludes: then
  `phase_3_breach` is `{status: not_started, reason: go_excluded_package,
  message}`, and the slices' bytes stay in the checkout.
- `review_inconclusive` (exit `3`): a gating reviewer returned no verdict and
  no gating reviewer ruled against the candidate under review.
  `phase_4_review_inconclusive` names the rubric and the cause (`protocol`,
  `infrastructure`, or `budget`). The key can remain in a summary whose
  status is `incomplete_accounting` or `budget_exhausted`. A ruling against
  the candidate keeps `review_failed`, whether it came from another gating
  rubric of the same pass or from an earlier pass whose feedback retry left
  the candidate unchanged.

A cancelled implementer ends the tier `cancelled` (`outcome.json` class
`cancelled`) when the slice transaction was restored and the cancelled call
wrote nothing outside the slice scope; otherwise the tier reports
`slice_failed`. A same-content rewrite of a tracked path the entry check
recorded, which the slice journal accepts, does not count as a write outside
the slice scope. Later slices are not attempted. All four statuses apply when
accounting is complete: unknown usage on the failed call ends the tier
`incomplete_accounting` first, and spend over the budget ends it
`budget_exhausted`.
