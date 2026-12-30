<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `plan` — Derive and adjudicate an executable plan

Plan derives independent proposals from one promoted goal, evaluates their
complete DAGs through deterministic checks and separate Critic/Judge sessions,
and compares their evidence before publishing one executable DAG.

```bash
uv run crucible plan --spec /path/to/corpus --cwd /path/to/context-root \
  --planner-count 3 --enable-source-tools --budget-usd 10
```

When `project_context.submodule_path` is set, `--cwd` is the outer context root;
source tools and validators compose the declared submodule once. Scope paths in
every model-authored plan (a single-track Planner reply, each independent
draft, a proposed synthesis) are canonicalized against that resolved project
root, never the process working directory; the scope paths of a
`--review-candidate` file are not rewritten. Source access
is explicit and read-only. Standalone Plan attaches the source tools
directly when enabled. [Architect](architect.md) can additionally enforce
source-call, payload-byte and repeated-read limits for each planner.

Plan defaults to three concurrent planners. Using two to eight planners
requires a positive, finite `--budget-usd` shared across the run. Each
planner gets the same goal and its own backend, conversation, debug directory
and optional tools. When enabled, source tools read
one frozen copy of the project's tracked and nonignored untracked files;
symbolic links and submodule entries are left out without being followed, a
file over two MiB is left out unread, and
Corpus state, sibling proposals, instructions, secrets, and control files are
excluded by the existing source policy. Snapshot capture preserves current
source bytes and modes, including local edits, with limits of 128 MiB total
and 20,000 files. Read-only citations must match admitted
snapshot bytes and are independently checked against the original project.

Each draft receives one fixed-candidate adjudication; a draft or merged plan
revised at the end (below) receives one more. A malformed draft,
including one with a scope path that is empty after canonicalization, or a
deterministically invalid draft stays diagnostic; valid siblings can continue.

On the OpenAI-compatible adapter, a schema-bound call whose tool loop ends
naturally makes one more no-tools call that returns the schema-bound answer,
because some gateways drop tool calls when tools and a strict response format
are sent together. A competition draft, and no other call, opts out of that
call when the text the planner ended with already decodes with the
competition's own draft decoder; the draft is then that text. It also opts out
when that text is exactly one whole json fence (only spaces, tabs, carriage
returns and line feeds outside it, the tag `json` in lower case, optional
spaces and a newline after it, the body, a newline, the closing fence; no body
line beginning with a fence) whose
body that same strict decoder accepts; the draft is then the body. Prose
outside the fence, two fences, an untagged, upper-case-tagged or one-line
fence, and a cut fence are not unwrapped, whatever the reply's finish reason
(a reply without one counts as a natural stop). The forced reply, the
correction, a synthesis and `--review-candidate` are decoded strictly as
before; a fenced text is refused there. This covers every OpenAI-compatible
competition draft, benchmark or not; other routes never consult it.
When the planner's reply was cut at its output limit, the forced call still
runs, and the call ends with the max-turns signal as before unless the forced
reply finished with a reported reason other than that limit, kept within the
call's budget, and that same strict decoder accepts it as written (no fence is
unwrapped); the draft is then that reply, and it is noted, reviewed, compared
and corrected like any other draft. When the decoder refuses that finished
reply with its own error, the draft is asked once more, at most once per
draft over all its adapter attempts: the forced request's messages, the
forced reply as the assistant's turn, and one fixed user turn naming the
decoder's error message (up to 1,000 characters; any other exception of the
check is never named and the draft fails as before), with the same response
schema, output limit, retries and no tools. The re-ask is sent only while the
call's wall has not run out and the cost of a full-size reply (the forced
call's input and output tokens, the added turn's characters and 64 tokens of
framing as input, the output limit as output) fits the call's remaining
budget; otherwise nothing is sent and the draft fails as before. Its reply is
the draft only when it finished with a reported reason other than the output
limit, the booked cost stays within the call's budget, and the same strict
decoder accepts it as written; nothing is unwrapped, joined to an earlier
text or repaired. A transport fault, a stop or a substituted model of the
re-ask ends the call as the forced call's would: a re-ask that ends because
its HTTP 429 wait allowance is spent, with nothing else of the call unknown,
is booked as a forced request in that case is, complete with the re-ask as a
typed zero, so the draft is a lost call and the competition is not stopped on
accounting and goes on with any other drafts. Every other such draft, and one
whose re-ask reply came without usage or needed a retried attempt, lacks
complete accounting, and the competition then stops as it does for any such
draft, where without the re-ask the draft alone would have failed. The re-ask
adds
up to one output limit to the planner role's cumulative output allowance,
which a later correction or revision then finds spent sooner. A forced reply
that is cut again, fenced or refused by the decoder (after the re-ask, when
one was sent) still ends with the max-turns signal; an end at the turn limit,
a tool limit or the budget, and every other role, keep their ending as
before. By default planning never goes on after a cut reply: the re-ask asks
for the whole plan again after a finished reply. A benchmark run that turns
on its planner output-limit continuation setting (off by default; see the
DeepSWE reference) lets each competition draft call go on after a reply cut
without a tool call, up to the adapter's bound of three consecutive cut
replies; the reply that reaches the bound ends the call with this forced
reply and these rules, and the planner role's cumulative output and
wall-second allowances are then derived from that bound.
Whenever the ended-with text is not taken, the forced call runs unchanged, and
its record keeps the slice ids of the text the planner ended with and of the
forced reply, the reference ids the ended-with text declared, and the slice
ids the reply lost. The record covers every adapter attempt of the draft, a
retried one included; a lost id that the reviewed plan still holds is not
noted. A text holding more than one plan object records `null` ids. Such a
draft is also checked, as a record only, for an intent word that is not a
slice of the plan and is either a slice id of the text the planner ended with
or only shaped like the plan's slice ids (a shape match may be an ordinary
word), and for a reference id its own slice does not declare (declared on
another slice, or by the text the planner ended with). A lost slice id and
each such intent word are Medium notes: they never block or correct a draft,
and they reach that draft's Critic and Judge in the `planner_draft_notes`
review-context field, which is present only when there is a note. A draft on
any other route is neither recorded nor noted, so its reviewer prompts are
unchanged, unless it was corrected (see below).

The separate comparison reviewer can choose an accepted candidate by exact
id/digest, abstain, or propose a full synthesis. Its evidence must ground the
root Spec, every compared DAG, and each draft's final Critic and Judge record,
each by a cited span wholly inside that field. It is offered JSON-path evidence
only, never source anchors; a reply that cites an anchor is refused and retried
within the comparison's bounded retries, never dropped. A deterministic
validator verdict with a Low finding enters the comparison packet as a
`validator_summary` in its review entry, under the same record ref: its
decision, coverage, finding counts by category and by severity, and every
finding at Medium or above, whole and in order; the stored record and the
acceptance checks keep the full verdict. A synthesis must pass
fresh Critic, Judge, and deterministic gates. Only a draft whose latest Critic and
latest Judge verdicts (after its correction, when it had one) are both
rulings enters the comparison: complete coverage, and not a review
infrastructure, protocol or budget failure. A draft whose Critic or Judge gave
no ruling, or was never asked after its review stopped while nothing had
ruled against it, is left out: its row keeps its status and records
`excluded_from_comparison` (`reason` `no_ruling`, the `role`, the `loss`,
`ruled_against`, and the `verdict_ref` when a verdict exists), the report
lists it under `left_out`, and so does `comparison.left_out` when the
comparison ran. Both lists are written only when a draft was left out; on a
report written before this rule their absence proves nothing, since a draft
whose Critic was lost was left out without a record then. A left-out draft is
never selected or merged into a synthesis, and never corrected or revised
after it is left out (a corrected draft is left out when its corrected review
gave no ruling); the comparison
is asked over the other drafts, and a plan published beside a left-out draft
stands on its own complete Critic and Judge reviews and the comparison's
verdict. A draft that a reviewer ruled against before the other was asked
(also when the review's budget then stopped it), and a draft no reviewer
answered, are not compared and not marked. Every
other fault of a compared draft's review evidence (a review of another plan,
accounting debt, incomplete execution, acceptance without current pass gates,
a missing record) still refuses the whole comparison. The source Spec is unchanged; only the
publication owner advances it after checking the original source identity
under the Corpus lock. A source or concurrent Spec change blocks publication.

Parallel planning requires a positive finite total budget. It reserves 30%
for all concurrent drafts, 30% for all candidate reviews, 10% for comparison,
and 30% for fresh synthesis review. With draft corrections allowed (the
default, see below), 2.5% per draft is reserved for that draft's one
correction and taken from the synthesis-review share, which keeps the rest
(22.5% with three planners); the shares still sum to the whole budget and are
fixed before drafting. `budget_shares` in `plan_competition.json` then records
`draft_correction_each` and the total `draft_corrections`. A revision after
the comparison is paid from what the synthesis-review share has left after the
comparison. Unused shares are not additional spending
authority. Failed and discarded attempts count toward the same total. Provider
limits can be post-hoc: these are disjoint workflow allowances, not a provider
hard-stop guarantee. An overrun, missing pricing, or incomplete execution
evidence stops later calls and approval, except an overrun of a draft
correction, which ends that draft only; an overrun of a synthesis correction
ends the competition `budget_exhausted`; an overrun of a plan revision or of
its review ends the competition `budget_exhausted`. Cancellation closes and
joins leases before a terminal is published. The configured
route/model/effort is preserved.

A draft whose every blocking finding comes from the candidate validator or
Assay's pre-review gates gets one guarded correction. A draft is eligible by
the status of Assay's fixed-candidate review of it,
`candidate_validation_rejected`; its row may still show `validate_blocked`,
because the competition's full rule-set check runs after that review.
`--max-validate-replan-attempts 0` turns this off, and the competition, its
shares and `plan_competition.json` are then exactly as they are without
corrections; the stated rule text and, on the OpenAI-compatible route, the
draft record (`finalization`, `draft_notes`) and its reviewer notes still
apply. A draft that did not decode and a missing draft are never corrected,
and nothing here changes `--review-candidate` or single-track planning. A
Judge synthesis rejected only by those deterministic gates gets the same one
guarded correction, described after the correction statuses below. The
correction is one
call without tools on a fresh exclusive text lease of the planner route,
opened in the project root as the reviewers' leases are, not the draft's lease
on its source snapshot. It is sent
the planner system prompt, the draft's own canonical plan and its own findings
with their suggested actions, and nothing of any other draft or of the draft
notes. Assay's renderer merges findings that repeat one key (criterion,
category, evidence source, kind and location, suggested action, normalised as
Assay's renderer does: letter case and runs of whitespace are ignored and
character spans in a location are not compared), so each finding's suggested
action names what it is about: a located read-only reference finding names its
reference id, slice and path, a candidate-wide one its error, a scope finding
its path, and a write path that escapes the project root or a `creates_paths`
entry that names a directory its path. Findings that still share a key (those
that differ only in what the renderer ignores, or two findings of a rule that
gives one location and a fixed action, such as two shared paths of one tier or
one path created twice) are merged; the row then lists each finding the prompt
left out under
`findings_left_out`. Its system prompt is the planner system prompt rendered for a call
without tools, so where the draft's prompt listed its source tools this one says
that no tools are attached; it is otherwise the same. The planner guidance of
that call frames the plan and the findings as
data, not instructions, and states what Assay's correction guard admits: no
tier or slice is added, removed, moved or renamed; only the slices the
findings are located on change, and only the fields they name; a write scope
gains only a path a finding names; removing a mention is preferred to
widening the scope; and a dropped reference's id leaves the intent too. It
also says that the request's later wording (revise the plan in place; the
findings listed as Critic findings) widens none of this and that those
findings are deterministic data. The
guard decides from each finding's category, evidence kind and exact location,
so a finding it cannot place on one slice grants nothing; when the findings
grant nothing at all, no call is made and the row records `no_grant`. A reply
the guard admits is reviewed again as a new fixed candidate,
`<draft>_corrected`: first the runner reference repair, the snapshot check,
the candidate validator and the gates; if those pass, the Critic and the
Judge; then the full rule set on the resulting candidate. The recheck's Critic
and Judge are paid like any candidate review, from a fresh per-draft cap of
the candidate-review share (that share divided by the number of planners,
limited by what is left of the budget), not from the correction share, so a
corrected draft draws a second candidate-review cap. If no review budget is
left, or the recheck overruns, lacks complete accounting or is cancelled, the
whole competition stops, as it does for any candidate review. When the recheck
yields a candidate, the rule-set verdict of
that recheck names the first validation verdict under its
`pre_correction_validation` artifact. A recheck refused before it yields a
candidate writes no such verdict; the row keeps the references of both runs in
every case (`pre_correction_verdict_refs` and the row's `verdict_refs`). An admitted
reply that changes no field is recorded `unchanged` and is not counted as
admitted; its recheck fails as the draft did.
A guard rejection, an unreadable or missing reply, an overrun of the draft's
correction share or a second failure ends that draft only, and there is never
a second correction; incomplete accounting of the call stops the competition
as any incomplete call does. The row's `correction.status` is one of
`no_grant`; `budget_exhausted` (no share was left, with cost zero and no call,
or a paid call overran the draft's share and its reply was discarded, with a
cost above zero); `no_reply` (the call returned a result that reports a
backend failure, not a reply); `invalid_reply` (the reply did not decode; a
`reason` is recorded); `guard_rejected`;
`corrected`; `unchanged`; `accounting_incomplete` (the call raised, its
execution evidence or receipts were incomplete, or its lease failed cleanup
after the call); `cancelled` (the competition was cancelled as the correction
lease opened, after it opened and before the call was sent, during the call,
or while its reply was handled); and `error` (anything else raised: opening
the lease, rendering the prompt, or handling the reply). A `budget_exhausted`
draft correction ends that
draft only. For `accounting_incomplete` and `cancelled` the whole competition
stops with its own status (`budget_accounting_incomplete`, `cancelled` or
`cleanup_failed`); when both apply the row reads `cancelled` while the
competition's status names the incomplete accounting or the cleanup failure.
For `error` the exception is raised to the caller. The progress file is
still written, with the status `plan_competition_inconclusive` (or
`cleanup_failed` when the correction lease also failed cleanup); in this case
that status is not a ruling. A row whose call returned records that call's
cost, also when its lease then failed cleanup. A reply that came back under
cancellation is handled as any reply up to its end: one within its share,
with complete accounting and no backend failure, is decoded and guarded, its
delta and reply are kept and an admitted change is counted in
`corrections_admitted`; the row reads `cancelled` in every case and no
recheck runs. The draft's row in `plan_competition.json` records the findings
sent (exactly the findings the rendered prompt carries; empty when the
correction call was not entered), any
`findings_left_out`, the pre-correction candidate and verdicts, the
reply, the guard's findings, the changed fields, the cost and the notes the
corrected draft's reviewers received (`correction_count` counts the correction
calls entered, the synthesis correction call included: a cancellation seen as
the lease opens or just before the call
is not counted, while a call that the transport then withholds is, and
`corrections_admitted` the admitted replies that changed a field and whose
handling completed, including one that came back under cancellation; a reply
whose handling raised reads `error` and is not counted); the row's own
`draft_notes`
belong to the pre-correction draft. The corrected
draft's Critic and Judge receive, as recorded notes, the first validation
verdict's ref, the pre-correction candidate's ref, the cost, the findings sent
and every changed field before and after, and an intent of the corrected draft
that names a reference id its own slice no longer declares, but that the draft
declared before its correction, is noted on every route; on a route without
the draft opt-in that is its only intent note. Plain `plan` and `architect`
runs and SWE-bench and DeepSWE competitions with more than one planner can
make up to one paid call more per draft unless the allowance is 0 (SWE-bench
and DeepSWE have no switch for it). When no plan was accepted, such a
competition can also make one revision call and one review per sent-back
draft, or one revision call and one review for the merged plan (see the plan
revision below).

A Judge synthesis whose fixed-candidate review was rejected only by those
deterministic gates, before any reviewer call, gets the same one guarded
correction: one no-tools call on a fresh exclusive lease of the planner route,
with the same prompt renderer, grant table, guard and whole recheck as a
draft; its guidance says "an earlier plan" instead of "your own earlier plan".
It is capped as a draft correction and paid from what is left of the
synthesis-review share: each of the synthesis's review calls and its
correction call is capped at what that share has left. It is recorded under `synthesis.correction` with the
same statuses, its lease is labelled `synthesis_correction` and its recheck
`synthesis_corrected`; after a recheck, the synthesis record's status,
acceptance, candidate and verdicts are those of the recheck. A synthesis
correction that ends `budget_exhausted` ends the competition
`budget_exhausted`, and one that ends `accounting_incomplete` ends it
`budget_accounting_incomplete`; on the synthesis a typed budget denial of the
call reads `budget_exhausted`, not `no_reply`. `no_grant`, `guard_rejected`,
`invalid_reply` and `no_reply` keep the rejection's status, with a reason that
names how the correction ended, unless a plan revision after it (below) is
accepted; a revision that publishes nothing adds how it ended to that reason.
There is never a second correction.

A competition that would otherwise end with no plan because the reviewers sent
every plan back gets a plan revision: the planner route revises a sent-back
plan once, and the revised plan gets a whole fresh fixed-candidate review. It
runs only after the comparison call was made and no typed stop fired. When the
merged plan's review (of the corrected plan, when it was corrected) ended
`candidate_revision_required`, the merged plan is revised. Otherwise, when no
draft was accepted and a ruling ended the run (the comparison answered, or
every compared draft was refused, and a merged plan, if one was reviewed, was
rejected by its reviewers or a deterministic gate), the drafts whose review
ended `candidate_revision_required` are revised one after another, lightest
findings first, until a revised draft is accepted. A draft's weight is the sum
of the plan policy's Judge veto severity weights over the findings of its last
Critic and Judge verdicts, a severity the policy does not weigh counting 1.0;
a tie keeps the order of the requests. No revision
runs for a sent-back draft beside an accepted one, after a typed stop, or when
a lost call names the run (the comparison's), and a merged plan whose revision
fails does not pass on to the drafts. A draft left out of the comparison
without a review ruling does not stop the revision of the drafts that were
compared, and is never revised itself. A revision is one call without tools on a fresh
exclusive text lease of the planner route, labelled `<id>_revision`
(`synthesis_revision`, `plan_<n>_revision`). Through the same prompt renderer
as a correction it is sent the canonical plan the reviewers saw and every
finding of that plan's last Critic and Judge verdicts, the Critic's first, all
under the renderer's Critic findings header; its guidance frames the plan and
the findings as data and allows any change to tiers, slices and dependencies
that a finding requires. No call is made when those verdicts hold no finding.
The revised plan is reviewed as a new fixed candidate, `<id>_revised`: fresh
Critic and Judge sessions that see nothing of the first review or of the
revision, with no notes, then the full rule set, whose verdict names the
sent-back candidate under its `pre_revision_candidate` artifact. A revised
plan is never revised or corrected again, also when a deterministic gate
rejects it. Each revision call and each revised review is paid from what the
synthesis-review share has left after the comparison: the call is capped at
the smaller of a draft's share (the drafts' share divided by the number of
planners) and that remainder, and the review at the smaller of a
candidate-review cap and that remainder. A later draft is revised only while
the remainder is above zero and holds what each earlier revision cost (its
call and its review); otherwise it and the drafts after it are recorded
`skipped`, and the reason gives the remainder or says that nothing is left.
An accepted revised plan is
published with the reason "independent plans compared; a revised candidate
passed all gates"; a revised draft is published as the selected candidate
without a second comparison. A revised merged plan that its reviewers or a
gate refuse again gives the run its own status, with "(after the synthesis's
one revision)" appended to its reason. When no revised draft is accepted, the
run keeps the status it had, unless a draft left out of the comparison
without a review ruling, and with no ruling against it, names the run (below),
and "; revisions ended: " with how each draft's revision ended is appended to
its reason. A revision that ends with no review
(no finding to send, no budget left, a missing, unreadable or unchanged reply,
or a typed budget denial) keeps the sent-back plan's ruling and names how it
ended in the reason. Three rules differ from the synthesis correction. A typed
budget denial of the revision call reads `budget_exhausted` on the entry and
keeps the ruling; it does not end the competition `budget_exhausted`. A
revised plan's review that ends without a ruling (a lost or inconclusive
Critic or Judge, or the review's own budget stop) keeps the sent-back plan's
ruling in both cases; for the merged plan the reason then ends "; its
revision's review ended" and that review's status. A cancel request ends the
competition `cancelled` with "cancelled before the plan revision call" when it
is seen as the revision lease opens or before its call; with "cancelled during
the plan revision" when it is seen during or right after the call, while its
reply is handled, or before the review starts, whatever the reply was; with
"cancelled before constructing another reviewer" when it is seen as a revised
reviewer's lease opens; and with "cancelled during the revised candidate's
review" when it is seen during that review. A revision call that raised, or a
revision call or revised review with incomplete accounting, ends the
competition `budget_accounting_incomplete`, also when a cancel request was
seen (the entry then reads `cancelled`). Rows stay one per draft and are
updated in place: after a revised review, the row's status, acceptance,
candidate, verdicts, reason, digest and reference repairs are those of the
revised plan. The row's (or `synthesis`'s) `revision` entry records the
trigger, the weight, the pre-revision candidate, digest, status, reason,
verdicts and decisions, the findings sent and any `findings_left_out`, the
cap, the cost, the reply, the shape before and after, the review's label, cap
and cost, and the revised review's status and reason. Its `status` is one of
`skipped`, `no_findings`, `budget_exhausted`, `cancelled`,
`accounting_incomplete`, `no_reply`, `invalid_reply`, `unchanged`, `revised`
(while its review runs), `reviewed` and `error`. A top-level `revision` block
records the trigger, the order, the attempted and skipped ids, the accepted
id, the remainder at the start and the total cost. A revision is not a
correction: `budget_shares`, `correction_count` and `corrections_admitted` do
not change. `run_plan_competition` takes `max_plan_revisions` (0 or 1,
default 1); with 0 the competition, its shares and its record are as without
revisions. `plan`, `architect`, SWE-bench and DeepSWE have no switch for it,
and single-track planning and `--review-candidate` never revise.

A competition that ends without a plan reports why.
`plan_competition_inconclusive` is kept when a ruling ended the run: the
comparison reviewer selected nothing and every draft left out of the
comparison had a ruling against it, or every draft that came back was
refused by the decoder, a deterministic gate, or its own reviewers (after its
revision, when it had one). A Critic
`reject` is such a refusal even when that draft's Judge gave no verdict. The
status is also kept when the records do not prove that a lost call ended the
run, for example when every planner stopped on its turn limit or a content
rejection, or a draft's deterministic gate could not run. Otherwise the status
is the one single-track planning reports for the lost call:
`planner_infrastructure_failure` or `planner_protocol_failure` when no planner
returned a draft; `critic_infrastructure_failure`, `critic_protocol_failure`,
`judge_infrastructure_failure` or `judge_protocol_failure` when a draft
reviewer or the comparison reviewer gave no verdict while a draft had no
ruling against it; `budget_exhausted` when such a call stopped on its budget
instead; and `cancelled` when a cancel request arrived before the comparison
or before the review of a proposed synthesis; a cancel request seen around a
plan revision, from its lease to the end of its review, also ends the
competition `cancelled` (see the plan revision above). A draft left out of the
comparison without a review ruling, and with no ruling against it, names the
run with its loss in the same way when the comparison over the other drafts,
and any revision after it, produced no plan and no typed stop or lost
comparison call named the run; its reason is kept. Only a loss the outcome
table files as unjudged or as a budget stop names the run (a ruling with
incomplete coverage is recorded as `<role>_review_incomplete` and does not),
and none does while another draft's end is not proven by the records. When no draft was left to
compare, the run is named as before, by the first draft that was not
reviewed. Whenever a run without a plan left a draft out, its reason ends
"; left out of the comparison without a review ruling: " with each such draft
in request order and its loss, followed by "; ruled against by its Critic"
(or its Judge, or a deterministic gate) inside the parentheses when that is
so; this holds also when the comparison was not asked, after a typed stop and
on cancellation. An accepted plan's reason does not change. A lost draft is not
retried, and no plan is published in any of these cases. A synthesis rejected
by a deterministic gate before any reviewer call keeps that rejection's status
(`candidate_validation_rejected`, or `validate_blocked`), not
`budget_exhausted`, unless a revised draft is then accepted; when none is, the
reason gains how each revision ended.

These statuses name a lost call only when its backend reported complete usage
and pricing evidence. A lost call with incomplete usage, which the
OpenAI-compatible adapter returns for a connection or HTTP error, stays the
accounting terminal `budget_accounting_incomplete`, as it stays
`incomplete_accounting` with one planner.

The comparison's own record (`comparison.error` in `plan_competition.json`)
says `selector review failed` when the comparison review was lost or broke its
contract, and `selector accounting is incomplete` when it answered without
complete token or cost accounting; when both hold, the text names the review
failure. Known gap: a selector that fails this way
discards an accepted candidate too; the run then ends without a plan even
when one draft was accepted by its Critic and Judge. On the NVIDIA Inference
Hub routing files the Architect's plan Critic and Judge (the roles
`architect_critic` and `architect_judge`; the comparison runs as the Judge)
may write 32768 output tokens instead of the adapter's 16384; a call that uses
its whole limit is estimated at about 190 s on that route. A plain
`crucible plan`, whose reviewers are `plan_critic` and `plan_judge`, keeps
16384 there, as do planner calls, their forced finalization included; the
Claude and Codex routes set no output limit. The tool-less judging roles of
the build (the Breaker, the breach Judge and the tier review rubrics) have the
same 32768 there.

The status is not always the one single-track planning reports for the same
events. A run in which every planner stopped on its turn limit or a content
rejection keeps `plan_competition_inconclusive`, where one planner ends on
`hard_fail_max_turns` or `hard_fail_content_rejected`. Lost planner calls
beside such a stop are named by the lost call, where one planner ends on that
stop. Lost planner calls beside a refused draft keep
`plan_competition_inconclusive`, where one planner reports whichever came
last. A planner that stopped on its budget beside drafts that were all refused
keeps `plan_competition_inconclusive` too, where one planner reports
`budget_exhausted`. A Critic `reject` followed by a lost Judge is a refusal
here and the lost Judge with one planner.

`--planner-count 1` selects the bounded single-track refinement loop and
permits zero or one pre-review deterministic correction. Planner conversations,
cooperative planner control, and diagnostic validation overrides require this
mode. The low-level injected-backend `run_plan` API remains single-candidate;
workflow orchestration owns concurrency. Explicit
`--review-candidate` mode parses one fixed candidate and runs Critic/Judge
without acquiring a Planner backend. A changed fixed candidate needs a new
explicit input. Required source references and exact citation identities remain
mandatory even when generic validation is deliberately skipped.

## Planner control and session recovery

With `--planner-count 1`, `--enable-planner-control` checks the current
run's pause, steering and cancellation state at the start of each Planner
invocation. It does not interrupt an in-flight request or poll between
internal transport retries. Critic and Judge calls are outside this
checkpoint. A pause or cancellation ends this command with exit 3.

Use `--planner-session-id` for a named conversation on a route that
supports workflow-bound continuity. If the provider rejects reuse as stale,
the Planner can try a fresh session once when the matching trace and
accounting establish that the rejected attempt consumed nothing. With
control enabled, it checks again before retrying and applies the current
steering instruction.

The session store tracks operations and usage. It cannot restore a debate
from a committed provider result. Plan blocks replay of a committed
operation. For an unresolved operation, inspect `pending_operation` in the
run summary. Supply the three recovery options together only when external
evidence proves the named request was never accepted. [Recover Plan](recover_plan.md)
handles a separate case involving a completed, budget-stopped review.

## Publication and source references

An accepted result commits the DAG, review/validation refs, and plan-contract
provenance together. Rejection, inconclusive coverage, validation veto, stale
source identity, or failed final TOCTOU checks cannot leave an executable
candidate. Review response repair is separate from semantic plan rounds.

Runner reference repair is Crucible policy, not an Assay rule. Every
candidate (a single-track Planner reply, each independent draft, a proposed
synthesis, a `--review-candidate` file) passes through it after any caller
transform and the language projection, before the deterministic gates. A
requirement reference that fails the exact source check, but is one root span
(intent, constraint or done criterion) with only whole backtick pairs or whole
double-quote pairs inside single-backtick code spans dropped, is replaced by
that span. The match must be unique across all root sources. Backticks are
read as maximal runs: a fence or multi-backtick span (a run of two or more up
to the next run of exactly the same length) is opaque, nothing inside it is
repaired, and single-backtick pairing resumes after it. A placement that
overlaps an opaque span, or reaches an unclosed run, an escaped or unpaired
backtick or any text after one, counts as a match and is not repaired; a
backslash, a changed word or letter case, an addition, or a dropped quote
outside a code span is never repaired.
Only where that markup-only repair gives none, a second class is tried: a
reference that is one root span with only its quote runs substituted. Each
maximal run of the straight double or single quote, the backtick, the
typographic quotes U+2018, U+2019, U+201C and U+201D, or the double low-9
quotation mark U+201E must stand where the span has a non-empty run of those
characters, of any length or kind, and every other character must be equal
after whitespace collapse (Assay's `quote_class_requirement_repair`). A
dropped quote run is never mapped, the match must be unique across all root
sources, no single-backtick code span may be cut by the span's edges, a
placement that touches a fence or multi-backtick span or reaches backtick
markup the parser does not read fails closed, any backslash fails closed, and
a reference made only of quote characters never qualifies. A reference the
markup-only repair maps is never also given a quote-class repair.
Assay's exact check then runs unchanged on the result, so a reference that is
still not an excerpt fails as before. A candidate with nothing to repair is
unchanged and records nothing. Within Assay's `plan` a replacement hint still
does not make a reference valid; Assay offers the span and leaves applying it
to the consumer, and Crucible applies it for every run. Outside the benchmarks
this changes plain `plan` and `architect` runs: where a single-track Planner
was sent one paid hinted correction for such a slip, the reference is now
repaired and recorded without a correction call, and a fixed candidate or
competition draft with such a slip now reaches review instead of ending before
it.

Every Planner request states the blocking validation rules before product
guidance. A slice can name files in its write scope, including files beneath
its declared recursive directories. Directory scopes cover real
subdirectories. Name other slices by slice id and outside evidence by
`reference_id`. Read-only evidence must stay outside the slice's write scope.

For a slice with read-only evidence, use exact project-relative write paths.
Use forward slashes and omit empty, `.` and `..` components, repeated
separators and trailing slashes. A real package may share the checkout's
name. For a path beneath that package, its literal parent directory must
already exist so that the in-process writer and journal agree on its
location. Omit redundant checkout prefixes. Execution also checks the
selected writer. An isolated host writer that cannot distinguish the
package from the checkout refuses an ambiguous root at setup. For a
project-relative plan, Tier and Architect support a separate worktree.

The request also states the rules for existing write paths, new file
creation, disjoint sibling scopes, acyclic dependencies, verification mode
and the allowed edit area. Read-only references must be regular, unaliased
files outside version-control and credential directories. Agent
instructions, environment files, and paths containing `*`, `?`, `[`, `]`,
a backslash or a control character cannot serve as reference evidence.
The request describes a slice's `max_files` coverage as advisory. These
instructions leave the root Spec and its plan policy intact.

A plan may record `build_settings` beside `tiers`: the compile-time build
settings (Go build tags) under which the root intent requires new code to be
built. The `build_settings` rule admits a setting only when it is one tag
token (letters, digits, `_` and `.`, at most 64 characters, not starting
with `.`, and not a word the Go toolchain itself sets, such as an operating
system, an architecture, `cgo`, `ignore` or a release tag like `go1.21`)
that appears in the root intent as a whole token (a sentence's closing dot
does not join it to a longer token), each at most once and at most eight;
each refusal is a High finding at `tier_dag.build_settings[<i>]`. The
context-aware `build_settings_project` rule refuses recorded settings when
the project root holds neither `go.mod` nor `go.work`. A plan without
settings omits the key and keeps its review bytes and record hash. Because a
plan can be accepted without the full rule set (`--no-validate-gate`, an
architect run that skips validation), every development gate checks the
recorded settings against the root intent again and refuses an inadmissible
one before it runs.

A `scope_omits_referenced_path` finding names the offending path in its
`targets` when the intent spells it canonically, so a correction of that slice
may add exactly that path to its write scope; a non-canonical spelling (such as
`src//x.py` or `src/./x.py`) names no target and can only be removed from the
intent.

The read-only reference check reports every invalid declaration as its own
High finding, `read_only_source_invalid__<slice>__<reference_id>` at
`<tier>.<slice>.read_only_references` with the path in the excerpt and the
reference id, slice and path in its suggested action, so a correction knows
where each declaration is wrong; declarations are told apart
by location, and an id repeats when a slice id repeats across tiers. Each
candidate-wide error (too many references, no workspace, an unresolvable
workspace, one `reference_id` naming different evidence, or the aggregate
limit; and any error the fail-closed capture still raises when the collector
finds nothing) is one unlocated `read_only_source_invalid` finding, so two such errors give two findings with
that id. The aggregate limit applies to the record captured for review: every
excerpt JSON-escaped, with its path, digest, ids and line range, at most 128
KiB in all, which is how the Planner is told it. A declaration whose path the
source policy refuses is never opened; other declarations are still checked.
Review context capture is unchanged: it stops at the first error and no
reviewer sees partial evidence.

## Recording single-track Codex attempts

Add `--record-attempts` to a generated `--planner-count 1` run on Linux to
require evidence for every Planner, Critic and Judge call. The workflow
checks all three roles before the first dispatch. Each needs its own
confined `CodexBackend` on the `legacy_app_server` transport with enforcing
feature admission and a priced model. Use the standard `plan_critic` and
`plan_judge` rubrics. The Planner can use `--enable-source-tools` with its
usual read-only permissions. Fixed candidates, planner sessions, recovery,
cooperative control and skipped validation are unavailable in this mode.
The Spec must require a Judge. A zero budget is incompatible with
recording because a recorded run requires at least one dispatch.
The existing budget and correction rules still apply. Recording preserves
the requested turn count and the adapter's declared enforcement capability.
It cannot make an unsupported turn limit enforceable.

Add `--single-transport-attempt` to limit each recorded call to one
adapter dispatch, including the initial attempt. A transport failure in
any of the three roles stops the run before another call or Spec change,
even if a thread start was conclusively unbilled. Without this option the
adapter retains its ordinary retry policy. The manifest binds the selected
policy and accounting schema in both modes.

A dispatch can contain several priced responses. Each permitted correction,
review response repair or later semantic round still uses its existing
allowance. The same dispatch limit applies to every call in those paths.
The option grants no additional rounds or budget.

The private `attempt_receipts/` directory in the run holds a start and a
terminal for each adapter dispatch, followed by a logical result for the
call including retries. A start reserves one adapter attempt. It cannot
prove provider acceptance or count turns hidden inside the provider.
The receipts bind the run, base Spec, resolved routing, role, call and
attempt order to typed events, usage, pricing and the original SDK
diagnostics by digest. The workflow checks the full redacted diagnostic
against the dispatch inputs before truncation and matches the logical
reply and event sequence to the original attempts. Receipts omit
prompts, replies, tool arguments and raw diagnostic text. The SDK
diagnostics themselves remain separate.
`summary.json` reports counts, completeness, the digest of the last
receipt and any failure under `attempt_receipts`.

The ledger counts verified charges once per logical call. The
`recorded_accounting` summary gives the known subtotal (`known_usd`), the
whole-run upper bound when available (`upper_usd`) and a cost status of
`exact`, `lower_bound` or `unknown`. When cost is unknown, zero in a numeric
total means no charge has been established. Earlier known charges remain
in the subtotal if a later call is interrupted.

Each entry in `recorded_accounting.calls` also shows the budget exposure
(`observed_budget_usd`) and its scope. A missing cache-write split can
require a conservative budget debit. This amount can include charges in
the subtotal. Never add it to that subtotal. After an interruption the
captured responses may have a bound while the complete call has none.
Budget checks continue to use the conservative debit.

New recorded plans bind `decimal-rates-and-call-debits-v1` into the
recording policy digest. Codex prices integer response counts using
decimal rates and selects the tier for each response. To reproduce a
Codex charge, sum `ModelPricing.decimal_response_cost` for the responses
in a dispatch and convert the total to a float once. The general
`compute_cost` estimate uses binary rates and can differ at the last
digit. Each recorded budget check uses the
decimal spelling of the amounts it receives. The recording ledger sums
individual logical calls, including review repairs, and verifies the
planner's grouped report before publishing its own total. Serialized
amounts remain floats. A prior conversion to float can lose precision.

The next call receives at most the unused allowance. The planner or a
role can impose a smaller limit. A verified final approval can stand at
the exact ceiling. No further dispatch can start once the allowance is
spent. The provider can report a charge after the call that exceeds the
remaining budget. The ledger keeps that charge and blocks publication.
Earlier recordings retain their original arithmetic and policy digest.

A missing, altered, incomplete or unclosed record blocks
further calls and publication. After backend cleanup the workflow checks
the evidence again under the Corpus lock for every Spec transition,
including rejection and a final validation veto. It refuses to rebase
onto a newer Spec. An accepted plan also requires successful calls from
all three roles. Recording is off by default.

## Options

`uv run crucible plan --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--backend-config` | Explicit closed routing YAML override; roles and discovery are defined by the workflow. |
| `--budget-usd` | Cumulative budget across the run. Required for parallel planning. Also limits cumulative spend in a named Planner session. |
| `--critic-rubric` | Name of a bundled rubric (under crucible/rubrics/). |
| `--cwd` | Workspace root containing the Spec's optional project_context.submodule_path. Planner backends and source tools run from the resolved project root. Default: process cwd. |
| `--enable-planner-control` | Opt into cooperative checkpoints for a single Planner, including before an eligible fresh retry after stale reuse. |
| `--enable-source-tools` | Attach build_source_tools(ctx) — read_source / grep_symbol / find_callers — as an in-memory MCP server so the planner can ground its tier_dag against verified repo paths through a confined read-only MCP surface. Off by default to preserve the minimal no-tools planning shape. |
| `--judge-rubric` | Required independent judge rubric name (default: plan_judge). |
| `--max-turns` | Turn limit per Planner, Critic or Judge invocation. Defaults to 5. Also limits cumulative turns in a named Planner session. |
| `--max-validate-replan-attempts` | Allow 0 or 1 Planner-only deterministic correction (default: 1; fixed candidates use 0). With more than one planner it is the one guarded correction each failing draft may get. In single-track mode the correction does not repeat the full Critic/Judge cycle; a corrected competition draft is reviewed again in full. |
| `--no-validate-gate` | Skip generic deterministic candidate validation and TOCTOU rules, never read-only source identity checks; the Planner is still told every blocking rule, although of those only the read-only reference rule then runs. Default: validate each candidate before paid Critic/Judge review, then recheck once before publication. |
| `--planner-count` | Independent complete proposals, 1–8; default 3. Parallel generation requires a finite shared total budget. Fixed-candidate review defaults to 1 and rejects larger values. |
| `--planner-recovery-actor` | Auditable operator identity attached to a not-started recovery resolution. |
| `--planner-recovery-evidence` | SHA-256 digest of external evidence proving the exact pending operation was not accepted by the provider. |
| `--planner-recovery-operation` | Exact pending sha256 operation digest to resolve as not started. Requires the evidence and actor flags. |
| `--planner-session-id` | Enable an opt-in durable workflow-bound planner conversation under this explicit session name. The selected route must declare workflow_bound continuity. --max-turns and --budget-usd become cumulative ceilings for this planner session as well as their ordinary workflow limits. |
| `--planner-session-state-dir` | Durable planner-session store. Requires --planner-session-id. Default: <spec>/.crucible/planner-sessions. |
| `--record-attempts` | Require verified Codex attempt receipts for generated planning with --planner-count 1, standard plan roles and full validation. Supports read-only Planner source tools. |
| `--replace-plan-digest` | With --review-candidate only, replace this exact existing sha256 TierDAG after independent adjudication. Rejection retains the old DAG; publication requires the exact reviewed base Spec. |
| `--review-candidate` | Review this explicit TierDAG JSON without acquiring or invoking plan_planner. The fixed candidate receives one deterministic gate and one independent Critic/Judge adjudication; a non-pass requires a new invocation with corrected bytes. |
| `--single-transport-attempt` | With --record-attempts, limit each Planner, Critic and Judge call to one adapter dispatch. A transport failure stops planning. |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. Normal Corpus runs retain manifest, saga, summary, result, and outcome
files; events, traces, and domain artifacts are conditional. A competition also
retains `plan_competition.json`, content-addressed physical call receipts and
prompts, every candidate and review, the comparison packet/decision, synthesis
gates, source identity, policy, and implementation digests. A winner published
while an admitted recovered server error leaves `accounting_complete` false also
gets a `server_error_publication` block in `plan_competition.json` (`policy`,
`admitted_calls`, `lost_attempts`, `excess_usd`, `cost_upper_usd`, counted over
the admitted calls); no other report carries it. A draft's `raw_ref`
(an unwrapped natural end: its body, see below) and the comparison response
keep the model's text as written; candidate
artifacts, digests, reviews, the comparison packet, and the published DAG hold
the plan that was judged, with canonical scope paths. Losing drafts never
become canonical Spec versions. Each repaired candidate leaves one
`plan_reference_repairs` artifact: the policy name
(`runner_markup_only_reference_repair_v2`; a record named
`runner_markup_only_reference_repair` was made under the earlier rule, which
repaired nothing after the first fence or multi-backtick span of a source),
the candidate label, every substitution
(tier, slice and reference position, original, span, source id, offsets), the
candidate as it entered the repair (after any caller transform, the language
projection and, in a competition, canonical scope paths; recorded under
`raw_candidate_ref` as a `plan_candidates` artifact with its digest), and the
digest of the repaired candidate. A quote-class repair is recorded apart, in
one `plan_quote_class_reference_repairs` artifact per repaired candidate,
with its own policy name (`runner_quote_class_reference_repair_v1`) and the
same fields: every quote-class substitution with its original reference text,
the candidate as it entered the quote-class stage (after any markup-only
repair of the same candidate; with none, the same `raw_candidate_ref` as
above) with its digest, and the digest of the candidate after both stages; a
markup-only record of a candidate that has both classes holds the digest of
the markup-only stage. A draft's text as the model wrote it is its
row's `raw_ref`, except for an unwrapped natural end: its `raw_ref` is the
unwrapped body, and the text as written is kept as its own `plan_candidates`
artifact under the row's `finalization` (see below). The label is for reading only (a call without one numbers its
candidates from `candidate_1`; an Architect validation repair re-plan labels
both its reply and its one correction `validation_repair_<n>`); the record's
ref identifies it. Every slipped reference counts, also one whose repair
duplicates another reference of the same slice; that duplicate is not removed
and stays in the published plan. `summary.json` counts the markup-only
substitutions under `reference_repairs` and the quote-class ones under
`quote_class_reference_repairs` (each `count` and `records`), also on a
failure terminal;
`plan_competition.json` counts them per candidate
row (`reference_repairs` with `reference_repair_refs`, `quote_class_repairs`
with `quote_class_repair_refs`; zero for a draft that was not reviewed, and
for one whose review raised: its repair is then only in the run's totals and
the run summary), for a synthesis, and in `reference_repair_count` and
`quote_class_repair_count`. `unmapped_reference_findings` in
`plan_competition.json` counts, under `forced`, `correction` and `revision`,
the requirement-reference findings of Assay's exact check that are left
after both repair classes on a candidate whose text is a forced draft reply
(a draft whose adapter consulted the opt-in above and kept no natural end), a
draft or synthesis correction, or a revision, once per reference position;
the run summary carries the same three counts under
`unmapped_reference_findings` with one record per such candidate. They are
counts only; no check reads them. A draft row holds `finalization`
when its adapter consulted the opt-in above (`natural_end_kept`,
`natural_end_unwrapped`, and per forced call `natural_slice_ids`,
`natural_reference_ids`, `forced_slice_ids` and `lost_slice_ids`; an
unreadable text records `null` ids and no lost ids; an unwrapped natural end
adds `natural_end_chars_outside`, `natural_end_as_written_sha256`,
`natural_end_body_sha256` and `natural_end_as_written_ref`; a forced call
after a cut reply adds `after_output_cut`, `forced_finish_reason` and
`kept_after_cut`, and `keep_offered` false when the forced reply was not
offered to the keep: cut again, empty, without a finish reason or past the
budget; a refused offer adds `keep_refusal_kind` (`strict_json`,
`closed_schema`, `topology`, `scope_path`, `internal` for an exception that
is not the decoder's refusal, `other` for every other refusal) and, except
for `internal`, the length and digest of the decoder's message
(`keep_refusal_chars`, `keep_refusal_sha256`; never its text); a re-asked
call adds `reask_offered`, `reask_outcome` (`kept`, `refused`, `cut`,
`no_finish`, `no_text`, `not_sent_budget`, `not_sent_deadline`,
`not_sent_cancellation`, `transport_error`, `http_429_unserved` for a re-ask
booked as a typed zero, `stopped`, `identity_rejected`, `raised`),
`reask_finish_reason`, `kept_after_reask`, `reask_refusal_kind`
for a refused reply, and for a reply with text `reask_slice_ids` and
`reask_lost_slice_ids`, the slices of the cut text the reply lacks, which are
noted to the reviewers like lost slices; the record then also holds
`reask_offered_count`), and
`draft_notes` (id, category, location) when a decoded draft has notes. A
draft that failed holds `finalization` too when its forced reply after a cut
was not kept as written. `kept_after_cut_count` counts the drafts kept after
a cut reply and is present only in a run that has one;
`kept_after_reask_count` counts the drafts that succeeded with a reply kept
after a re-ask (`kept_after_cut` stays false for them), and `reask_count`
the drafts whose re-ask was sent, failed ones included; each is present only
when not zero. `draft_finalization` maps each draft whose forced reply after
a cut was not kept as written to its record, whatever the competition's
status; it is absent otherwise.
`natural_end_unwrap_count` counts the unwrapped drafts of the run, so per
route; it is 0 on a route that never consults the opt-in. Like
`forced_calls`, the unwrap keys cover every attempt of the draft: if the
adapter retried a whole draft call after an unwrap, they stay set even when a
later attempt was forced. The run summary (`summary.json`) carries no unwrap
count.
With DeepSWE's `--planner-source-limit-closing-reply on`, a draft whose source
call was denied at its source tool-call limit records
`source_limit_closing_replies`, one entry per closing reply: `outcome`
(`kept`, `refused`, `cut`, `no_text`, `no_finish_reason`, `past_budget`,
`not_sent_budget`, `request_failed`, `stopped`, `identity_rejected`),
`finish_reason`, `offered`, `kept`, and `refusal_kind` for a refused reply;
such a draft never sets the after-cut or re-ask keys. A kept draft's row
holds it in its `finalization`; the competition record holds
`planner_source_limit_closing_reply` with every draft's entries, kept or not.
Both are absent with the setting off.
Source: [workflows/plan.py](../../workflows/plan.py).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | `PlanOutcome.decision="accepted"`; the enabled validation gate passed and an executable DAG was persisted. |
| `1` | Validation blocked the plan, including a failed final recheck or a changed competition source before publication. |
| `2` | `PlanOutcome.decision="rejected"` or a handled setup failure. |
| `3` | Inconclusive planning, including exhausted budget or rounds, a missing DAG, incomplete coverage or `planner_infrastructure_failure`. Also covers `paused`, `cancelled`, `planner_session_blocked` and `concurrent_spec_change`. Inspect the summary before retrying. |
