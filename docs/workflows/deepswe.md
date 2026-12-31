<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `deepswe` — Run DeepSWE

DeepSWE selects tasks from a manifest. Its default implementation path runs
the isolated solution cascade. The `--single-call` comparison uses one
implementer invocation. The separate `--kept-suite-retry` path starts with
a retained candidate and may call the implementer once more. Both comparison
paths bypass planning and Breach.

The authoring environment uses public repository source and development
checks. Eligible candidates go to a separate verifier for private testing.
Its binary reward determines the benchmark result. Architect progress
remains diagnostic.

```bash
uv run crucible deepswe --spec /path/to/deepswe-corpus \
  --dataset /path/to/deep-swe/tasks/manifest.json --limit 1 --list

uv run crucible deepswe --spec /path/to/deepswe-corpus \
  --dataset /path/to/deep-swe/tasks/manifest.json --limit 1 --implement \
  --budget-usd 20 --budget-usd-per-instance 20
```

Listing opens no run. Dry-run shows selected work without a model cascade.
Implementation runs selected tasks serially with individual Corpora, isolated
workspaces, container identities, storage budgets, and child operations.
Repository, language, category, and task filters define the explicit cohort.

The cascade requests three independent concurrent plans by default. Each proposal
receives deterministic checks and adversarial review. Comparison may select a
plan or synthesize one that receives fresh acceptance gates. One unchanged task
budget covers every branch and subsequent implementation. Planning shares at
most 40%, with the implementation/verifier reserve of at least 50% and the 10%
contingency retained. A stricter remaining ledger allowance further limits
planning. Competing plans require a positive finite effective task cap before
container or provider setup.

The development roles' call, output-token and wall-second ceilings are
task-wide: one ledger serves every tier. Above the compact budget of 12 USD,
each role's call ceiling is what one tier can schedule (its review passes, its
breach rounds) times the plan policy's tier bound, or, for the implementer, its
per-slice figure times the slice bound. The output-token and wall-second
ceilings scale by the same tier or slice count. These ceilings change no USD
share, reserve or protected tail.

The planner's task-wide output-token ceiling is its call ceiling times the
per-reply output limit its route states for `architect_planner`
(`extra.max_tokens`, or `extra.max_response_tokens` on Kimi and DeepSeek
routes), counted as at least 16,384 per call: three planners get 163,840 when
the route states no planner limit or 16,384, and 327,680 at 32,768. It changes
no call count, per-reply limit, USD share or check before dispatch.

`--planner-output-limit-continuation on` (off by default) runs each
independent planner draft call inside the adapter's output-limit
continuation, as the single call and the cascade's writing roles already do:
a draft reply cut at its output limit without a tool call costs one turn, and
the draft goes on in the same conversation with its tools and a fixed nudge,
until the adapter's bound of three consecutive cut replies. The reply that
reaches the bound ends the call as before: the one forced closing reply, at
the same per-reply limit, and the same keep and re-ask rules. A draft that
then ends with text reaches the same strict decode as any other draft.
Corrections, revisions, the synthesis and every review are not opted in.
With the setting on, the planner's task-wide output-token ceiling becomes its
call ceiling times its per-reply limit times four (one plus the bound): three
planners get 655,360 at 16,384, room for every planner call to end in the
bound of cut replies and its forced closing reply. The planner role's
wall-second allowance, 3,600 s summed over its calls (the elapsed times of
drafts that run side by side are added), is multiplied by the same four, to
14,400 s, for the whole role. Cut replies separated by a tool call are bounded
only by the turn limit, so a later planner call can still be refused on its
output or wall-second allowance. The setting changes no per-reply limit, call
count, turn limit, USD share, review or check before review. It is bound in
the task
checkpoint, Architect's competition record `plan_competition.json` then names
it under `planner_output_limit_continuation` with each draft's count of
continuation requests, and with the setting off every request, record and
identity is as before. Only planner routes served by the tool-loop adapter
continue; on other backends the setting is recorded and raises only the
allowances.

`--planner-source-limit-closing-reply on` (off by default; it requires
`--planner-output-limit-continuation on`) changes how an independent planner
draft ends when one of its source tool calls is denied at the draft's source
tool-call limit. Without it the denial ends the draft at once. With it, on a
planner route served by the tool-loop adapter, the denied call and every
later call of the same reply get one fixed denial result after the real
results of the earlier calls, and none of them is dispatched; then, when the
call's budget and time allow it, exactly one request without tools asks for a
closing reply, with the draft's response schema, the same per-reply limit and
the same fixed nudge as the forced closing reply after cut replies.
That reply is offered to the same strict
decode as a draft's other forced replies only when it has text, a finish
reason other than the output limit, and the call is within its budget; a
reply the decode accepts as written is the draft's answer. No re-ask follows,
and any other ending, a refused request included, ends the draft as the
denial does. A refused request leaves the call's accounting incomplete, as a
refused forced reply does, and that can end the planning phase. Every other
denial (closed source authority, the result-byte limit, a tranche that is not
the last) ends as before. The draft's source budget contract then says that a
call denied at its source tool-call limit is not dispatched and that one
closing request without tools follows when the call's budget and time allow
it, and that any other denied call ends planning; on other backends the
contract and the ending are as before. No allowance, limit or
figure changes: the closing reply's output and seconds count toward the
planner role's sums, and a later planner call can still be refused on them.
The setting is refused with `--single-call` and bound in the task checkpoint;
`plan_competition.json` names it under `planner_source_limit_closing_reply`
with each draft's closing replies, and with the setting off every request and
record is as before (the source digests of the changed files move).

The serial task loop allows concurrent drafts within the active task.
The default is three. `--planner-count 1` explicitly selects the
single-track path and is required for `--diagnostic-cost-policy`; the same task
reserves still apply. Backend limit diagnostic mode alone does not select a
single planner.

Planner source dispatch and UTF-8 payload budgets apply per planner. The
defaults request 32 calls and 262,144 result bytes for each of the three
planners, each in its own ledger with its own grounding cache, so one draft
cannot spend another's calls or bytes; each draft's prompt states its own
budget. A draft lease has a 262,144-byte context, so its result bytes are
clamped to 245,760 to keep the 16 KiB tool-control allowance; the configured
budget event records the request and the clamp. Each competition ledger uses
one call tranche. Explicit single-track planning retains its 24/4/4 discovery
and correction tranches and bounded no-tool refinement. A positive implementer
read ceiling prevents indefinite source browsing without successful writes.

In a competition the budget events carry `source_ledger_scope: "per_planner"`,
one entry per draft ledger in `planner_ledgers` (creation order, not keyed to
a draft) and their sum in `planner_ledger_sum`. Their top-level counters
describe the parent ledger, which drafts do not use
(`top_level_counters_scope: "parent_ledger"`); read the spend from the sum.

Candidate capture validates source scope, patch size, and mutation settlement.
Pristine visible verification and hidden verification replay exact candidate
bytes independently. Private tests, hidden commands, evaluator mounts, and
truth artifacts stay outside authoring tools, prompts, and image context.

Before any model call the development gate runs once on the untouched
candidate and baseline checkouts, and both are restored. The paths that run
created are recorded where a later slice gate would charge them to its slice:
an untracked file Git does not ignore, and a new directory that Git does not
ignore or that is ignored below a directory the checkout already had. A new
top-level directory Git ignores as a whole, such as a cache that ignores
itself, and an ignored file are not recorded; a slice gate accepts them. A
tracked file or symlink that run rewrote with identical bytes (or symlink
target), kind, permission bits, xattrs and a single link is recorded too, and
every later gate accepts such a rewrite of a recorded path after checking its
content against its own baseline; an externally filtered path and a
`.gitattributes` file are never recorded. Two effects of that run are
restored without being recorded, and fail a slice whose gate repeats them: a
path added below a directory that was already untracked in the checkout, even
an empty one, and a changed, deleted, re-moded or hard-linked file the
checkout already had, tracked or untracked. The
task summary lists the candidate's record in
`dev_verify_preflight.gate_created_paths` (at most 256 of
`gate_created_path_count` paths). When `gate_created_paths_bound` is true,
the development verifier removes exactly those paths after each gate run in
which they were new, so they are not charged to a slice. A record that cannot
be bound exactly (more than 256 paths, more than 16,384 bytes of names, or a
name that is not a canonical UTF-8 path) is listed unbound, and the task stops
at the preflight before any model call: status `setup_failed`, `failure_phase`
`dev_verify_preflight`, `failure_kind` `gate_created_paths_unbindable`. The
cause is deterministic for the task, so a later run of the task repeats the
preflight and stops again. The same-content rewrites are listed in
`dev_verify_preflight.gate_rewritten_paths` (at most 256 of
`gate_rewritten_path_count` paths; the three fields appear only when the
candidate's record is not empty). Within the limits below every listed path
passed the content check; over them, the listing names every path whose
metadata alone qualified, unhashed, and the task stops. When
`gate_rewritten_paths_bound` is true, the record is bound into the task's
tier parameters, and the journals a later tier begins on the task's checkout
for its slices, gates, retries and adversarial phase hold it; the guards it
begins on other checkouts (initialized Git links, linked worktrees) and the
writer-frontier landing journals hold none. A record of more
than 256 paths, more than 16,384 bytes of names, more than 16 MiB of file
bytes, or a name that is not a canonical UTF-8 path stops the task the same
way with `failure_kind` `gate_rewritten_paths_unbindable`. Any other path a
gate run leaves outside the slice's scope, and a recorded path whose bytes,
target, kind, mode, xattrs or link count differ from the baseline, still
fails the slice.

Both plays of that entry check run the same commit before any model write,
so when they disagree on a few existing tests, a test that fails now and then
is the likely cause, not a regression. When the comparison finds the
candidate red on tests the clean base passed (the clean base green, or red
only on failures of its own), both plays are valid and complete with equal
tests run, the same parser and the same skipped and other non-passing counts,
and at most 3 test ids differ (3 units on a red clean base, below), the
entry check plays the unchanged candidate side again. The differing ids are the candidate's failures that the clean
base did not fail. The other way round (the clean base red, the candidate
green, or failing only clean-base failures) already passes the comparison and
is not re-played. A re-play is the same whole-suite command,
before the restore, inside the candidate's existing journal and without the
clean base: the clean-base cache is neither read nor written. Before each
re-play the paths the last play created are removed and the checkout is
proved as it was before the first play (the created-path listing, no
untracked residue in an initialized submodule, Git's status and every path
that was already dirty). The record of created paths bound for later gates
is then taken after the last play, as a green check of that play would bind.
At most 10 re-plays are made, each only while twice the longest play so far
plus 30 seconds remain of the entry check's own time limit, so a suite of
about five minutes whose first call took about eleven gets 5 to 6 re-plays,
not 10. The check passes
once every differing id has been seen passing on the candidate side and at
least one re-play matched: valid, complete, the same tests run and entirely
green on a green clean base, or failing only clean-base failures on a red one.
So a suite that fails beyond the clean base on every play never passes, even
when its failing ids change between plays; an id the clean base passed that
fails only in a re-play joins the differing ids, counts toward the 3 and must
itself be seen passing.

On a red clean base the bound counts units instead of ids: for `go test -json`
a top-level test and its failing sub-tests, as the runner records them
(`failing_parents`), are one unit, and every other parser counts each id as
one; at most 10 ids may differ in all, units are formed from the differing ids
only, and every id of a unit must itself be seen passing. On that path, and
for `go test -json` only, a play the supervisor ended with its
leftover-descendants verdict (descendants of the suite were left behind and
terminated) is read on its own valid red parse, for the first play and for
every re-play; the record counts such plays in `leftover_plays`. That verdict
hides the foreground command's own exit status (a signal or an exit code
other than 1), so on this path a red play whose own exit status is hidden this
way can now be tolerated when its parse matches the clean base's test counts.
This can never be a defect of a candidate: at the first check nothing has been
written by a model, and both sides are the same commit. A green clean base and
every other parser kind read such a play as before (it is not re-played), and
no later gate changes: a cascade still meets the same suite at its later gates
with no re-play.

The rule does not act when the task's spec records an
accepted plan's build settings, which the gate runs as extra builds that can
make a play red beyond its failing tests (the entry check runs no declared-test
checks). It refuses exactly as before (`dev_verify_failed`) in every other
case: an id never seen passing or no matching re-play within the bound,
more than 3 ids (on a red clean base more than 3 units or more than 10 ids),
unequal tests run or another count
difference, an invalid, incomplete or timed-out play, a checkout that cannot
be proved, or a re-play that could not run. Plays that agree cost nothing: no
re-play is made. Otherwise one to 10 more plays of the suite are made, up to
what the time rule allows.

The task summary records the rule's view in `dev_verify_preflight.entry_replay`
(schema `crucible.deepswe-entry-replay.v1`) whenever the first plays were a
valid one-sided red and the rule acted: `status` (`tolerated` or `refused`), `reason`, the bounds,
on a red clean base `max_raw_ids`, `units` and `leftover_plays`,
the differing ids, the ids seen passing, the number of matching
re-plays (`green_replays`: entirely green on a green clean base, failing only
clean-base failures on a red one), both sides of the first call (result,
tests run, failing ids) with its seconds, and every re-play's index, result,
tests run, failing ids and seconds. The preflight's KPI values add
`dev_verify_entry_replays` (re-plays made) and
`dev_verify_entry_replay_tolerated`; a tolerated check keeps the first call's
own values and return code with the classification `success`. The run
summary counts tolerated entry checks in `tasks_entry_check_tolerated`. The
recorded ids are read by nothing else: no later gate, comparison or replay
uses them, nor `units` or `leftover_plays`, and the runner's
`failing_parents` field is read only by the entry check; no gate on code a
model wrote changes. The cascade, `--single-call` and `--kept-suite-retry`
run the same entry check, so all three follow this rule.

For Go, the entry check's play is unavailable, not red, when the Go tool
could not fetch a module: a network-failure phrase and a remote-module phrase
both appear in the tool's own evidence. That evidence is the whole output
except a test's own output records: lines outside the `go test -json` stream
(a failed `go build ./...` step included), build-output and build-fail
records, and package-level records without a test all count. Phrases a test
printed inside its own output record are the test's output and do not count,
so such a play is judged on its results. A later
gate reads the signature the same way when the entry check proved it.

For a jest task with the adversarial phase on (not in `--single-call`), once
the entry check has passed (after any re-play), the workflow lists the test
files jest's configuration collects on the unchanged code (`jest --listTests`
in the probe's folder, its cache in a temporary folder outside the checkout,
at most 60 s, once, never inside a play) and records them in
`dev_verify_preflight.clean_listed_test_files`: `state` (`listed` or
`absent`), `absent_reason`, the exec's `returncode`, the folder, the paths
(repository-relative, shallowest first, at most 256 and 65,536 bytes;
`path_count` and `paths_truncated` say whether more were listed), the
listing's seconds and the container it ran in. A listed record is handed to
the tiers' attack placement. A listing whose exec the containment did not
attest as the command's own status (not started, timed out, signalled,
descendants left behind, no Docker, an unusable container), a host error
from the exec on, or a listing that changed the checkout (a new or removed
untracked file or ignored folder, or a tracked file rewritten with the same
bytes) stops the task with
`failure_phase` `dev_verify_preflight` and `failure_kind`
`dev_verify_unavailable`, without a model call; the entry check's
classification, values and `entry_replay` record are unchanged. Any other
absent listing (the command's own non-zero status, no listed path, a probe
profile with a setup step or another parser, a `bun` launcher) continues
without one.

The gate settings the first check and every later gate play come from the
visible repository only. The rule covers every setting of
`products/deepswe/dev_verify_overrides.py`: task and repository command
entries, Go forms (environment, build tags, skipped test names, excluded
packages) and probe profiles (working directory, executable, setup command).
Every entry states its visible ground in one comment line of the form
`# Ground: <kind>: <text>` directly above its key, where `<kind>` is
`repository-configuration` (the repository's own scripts, manifests or CI
configuration at the task's base commit name this command or setting),
`measured-unchanged` (a play of the gate on the unchanged repository showed
the behaviour the setting answers, with its count and date),
`public-description` (the public task description states it), or
`none-stated-yet` (no visible ground is stated yet; such entries may only
become fewer). Each selection, filter, environment setting and left-out test
in the entry is explained by that ground. Nothing is derived from a grader's
files, a grader's results, a solution, or where hidden tests live, and a
comment never states such facts. An entry does not list test files; the gate
runs the repository's own selection. Test fixtures, documents and role
instructions are not gate settings and are outside this rule. An offline test
checks the form only: one such line per entry, the exact number of
`none-stated-yet` entries, no listed code file, a `cd /app` head on every
command entry, and a closed list of words no comment of the module uses.

Before the first check's first play, in the cascade, `--single-call` and
`--kept-suite-retry` alike, the workflow reads the paths the task's gate
settings name and judges each against the populated candidate checkout on
the host. It reads the configured command (or, without one, the language
default), the task's probe profile (its folder, setup command and executable) and the
repository's Go form (from its fields: the root and its excluded package
folders, never its rendered text). In a command it follows `cd /app` and
`cd /app/<folder>` (that folder is read) and reads a word that holds a `/`
or ends with a code suffix (`.py`, `.js`, `.ts`, `.rs`, `.go` and their
kin): not an option, not a scoped package name (`@scope/name`), not a word
holding a variable, glob, pattern, `=`, `,`, quote, backquote or `:` (a
`path::name` test id reads its path), not a path outside
`/app`, and a trailing `/...` is dropped. Each path is judged by an `lstat`
of every component. A path judged absent, or a present non-folder where a
folder is read, stops the task with status `setup_failed`, `failure_phase`
`dev_verify_preflight`, `failure_kind` `gate_names_absent_path`, at zero
cost: no play, no provider or backend, no Architect operation id. A file
named inside a guarded form such as `$(test -f <file> && echo <file>)` is
read like any other. Not admissible for that reason, although they could be
legitimate: a file an earlier step of the same command generates, a path
the command creates, and a word with a `/` that is not a path (a pattern
or a module name) given as its own word. The
guard fails toward running: an unbalanced quote (`unparsable`), a
path-like word it cannot follow (`unfollowable`: after an unknown working
directory, or holding whitespace or a character it does not read), a
path behind an
intermediate symbolic link or an error other than a missing component
(`unjudged`), or any error of the guard itself (`internal_error`) leaves
the task running to the first check unchanged. Only then, or on a refusal,
does the task summary carry `gate_setting_paths` (schema
`crucible.deepswe-gate-setting-paths.v1`): `state` (`refused` or
`undecided`), `reason` (`absent`, `unparsable`, `unfollowable`, `unjudged`
or `internal_error`), `source` (`task_entry`, `repository_entry`,
`go_form` or `language_default`, plus `probe_profile`), `paths_read`,
`paths_absent`, `paths_unjudged` and `settings_module_sha256`, the SHA-256
of the settings module `products/deepswe/dev_verify_overrides.py` as the
checkpoint recipe digests it (the command's own digest is not written). No path and no digest of a path is
written: not in the summary,
the error, the log or any parameter. A task whose settings name no absent
path and are decided runs exactly as before. The guard cannot see a name
that is not a path (a test-name filter, a skipped test, an environment
setting, a package or feature selection), a path written as
`--option=value`, a narrow command that leaves visible tests out, or a
folder that container start-up creates before the check (the Rust
toolchain's `target` folder counts as present). Test fixtures, documents
and role instructions are outside the guard as they are outside the rule.

A slice's declared JavaScript or TypeScript test file is probed on its own
beside the full suite, except a type-test file (`*.test-d.ts` or
`*.test-d.tsx`), which the gate output names as `status=not_selected` without
probing it, as it names an in-crate Rust test module; an absent one still
fails the gate as any absent declared test file does.

Under Jest only, a declared weak-named file (no `.test`, `.spec`, `_test`
or `_tests` before its extension) is also named `status=not_selected`, with
its reason, when every condition holds: the file is present; its play's whole
output is exactly Jest's no-tests message for that path (`No tests found,
exiting with code 1` and the lines that follow it) with process status 1; a
declared test file of the same slice passed with tests in the same gate; and
that file imports the module by a static relative import in its header and
calls a name the import binds, the specifier naming the module exactly or by
its output extension (`.js` for `.ts`) while no other file of the same stem
exists (neither the specifier's own path, the bare stem, nor a sibling with
another JavaScript, TypeScript, JSON or native-addon extension). Such
a file is not counted as required or executed, its play's lines are dropped,
and the accepted reference does not bind it; a later gate plays it again and
judges it again.

The import is read only from the importer's header, its leading lines, by an
exact grammar: blank lines, whole-line `//` comments, block comments that
start a line and end with nothing after their `*/`, directive strings, and
import declarations of the forms `import name from './x'`,
`import { a, b as c } from './x'` and `import name, { a } from './x'` (the
braces may span lines that hold only names, `as` and commas), each followed
on its line by nothing but an optional `;` and an optional `//` comment.
Lines are split on line feeds only, and the header ends at the first other
line; an import anywhere else, also inside a comment, string or template, is
never read. A bound name, other than a `type` entry, must then be called in
the text after the header, which is masked (comments, strings, templates and
regular expressions blanked) for that search. A call is the name not after a
word character, `$` or `.`, not followed by a word character, then optional
space and `(`; a name after `function` is its declaration, not a call. No
other rule applies. No import is read from an
importer with a byte order mark, a carriage return not followed by a line
feed, U+2028 or U+2029 anywhere, an unclosed block comment, a hashbang or an
HTML-like comment in its header, or an attribute clause (`with {`) after a
header import; none counts from a type-only import or entry, a namespace or
side-effect import, a dynamic import, `import.meta`,
`import x = require(...)`, `import defer` or `import source`, a specifier with a
backslash, or a declaration with anything else on its line; and none counts
when the masked text cannot be settled or holds a module-mock call of Jest
(`mock`, `doMock`, `unstable_mockModule`, `setMock`) whose first argument
names the same module or cannot be read. The call is a check of the honest
case, not a proof that the module's tests ran; it does not catch a call in
dead code, a skipped block, a nested declaration that shadows the bound name,
a mapping in the runner's configuration that loads another file, only one of
several test-holding exports of the module being called, a call misread
inside deliberately constructed text, or a name of the import also used in
the same file as an object or class member, a type member, or a member call
split from its dot, while the import itself is not otherwise called
(TypeScript drops an import whose bound names are never used as values, so
in that case the module is not loaded).

In every other case the file fails as before: a strong-named file, an absent
file, a file Jest took with no tests, a crash, a configuration error, any
other output, and an importer without such an import. Vitest, Mocha,
node-tap and every other runner are unchanged.

A test that already fails on the clean base is forgiven at a gate only when
it fails again with the same id, status and failure fingerprint; any other
difference charges it as worsened. The fingerprint masks hexadecimal numbers,
durations, a Rust thread id and source positions: the line and column numbers
of a file reference with a source extension (`src/panel.js:12:5`), the line of
a Python frame (`File "...", line 12`) and the numbers of a Rust panic site.
Paths, functions and message text stay in it, except numbers in message text
that have the shape of one of these forms. The gutter line numbers of a Jest
or Vitest code frame are not masked.

A declared existing test file whose clean-base play was invalid gets a
`path=<file> clean_base=unusable` record line with each play's verdict class,
status and parsed test count, the floor used, and how the file was judged,
followed by a note that names the clean base. A file that the clean base
leaves without a usable comparison is reported as
`status=clean_base_unavailable` with its kind, beside the runner's unavailable
flags. The gate values carry `dev_verify_declared_test_baseline_files_unusable`,
`dev_verify_declared_test_baseline_second_plays`,
`dev_verify_declared_test_baseline_second_plays_valid`,
`dev_verify_declared_test_baseline_second_plays_skipped_deadline`,
`dev_verify_declared_test_baseline_floor_judged` and
`dev_verify_declared_test_baseline_files_unavailable`, each only when it is
not zero, so a gate whose every clean-base play is valid reports exactly the
values it reported before (see [Tier](tier.md)).

The base-leftover rule (see [Tier](tier.md); on) asks the exec supervisor for its plain
census on the candidate's play of a declared file with a clean base and no
accepted predecessor outcome, and on the two clean-base plays it makes. The
supervisor then writes, beside its completion attestation and in the same
root-only per-call directory, a census bound to the call's nonce and to the
attested outcome: the command's status as the supervisor reaped it in its
foreground loop (`late` otherwise), how many other children it reaped, and
whether a descendant was still there after the command ended. The host reads
it only for the leftover verdict; a census that is missing or malformed
refuses the rule and never changes the result or the container's state.
Every judgment or refusal writes a
`path=<file> base_leftovers=<judged|refused> refusal=<reason>` record line
with the census, each clean-base play's verdict class, status, test count,
leftover count and live bit, the floor, the comparison, the guarantee and the
accepted residual, followed by a note. A judged file reports
`status=clean_base_leftover_floor_match` and `baseline=base_leftovers`; a
refused one keeps its `status=structurally_invalid` line. The gate values
carry `dev_verify_declared_test_base_leftover_plays`, `..._judged`,
`..._refused`, `..._base_plays` and `..._refused_<reason>` (the
`dev_verify_declared_test_base_leftover_` keys), each only when it is not
zero. A `judged` line means the play's results were compared with the clean
base's floor and the census bounded what it left: no live process and no more
already-exited processes than the larger clean-base count. The rule accepts,
by decision, one residual: an already-exited leftover of the candidate's own
within that count, on a declared file that exists at the clean base. A
later tier plays a judged file on the accepted-predecessor path. The rule's
accepted-path extension (see [Tier](tier.md)) is on, with its own switch
that is active only together with the rule's; it was switched on after a
model-free replay of kept plays in the real container judged every measured
repeat of a judged file's leaking play on that path and refused every
injected case. With it off the rule does not apply there, so a version that
still ends under the leftover verdict fails there as before; a marked entry
read with the extension off (switched off between tiers of one run) ends the
probes unavailable, an infrastructure outcome, not model feedback. With it
on, a judged file's reference entry is marked (`judged_under`), the census
is also asked for on a later tier's play of a marked file whose accepted
focused command is unchanged (a changed command fails the accepted command
check with no census), and such a play that ends under the leftover verdict
is judged under the same conditions with two fresh clean-base plays of that
gate, then compared with the judged version as the accepted path compares
(refusal `accepted_not_met`); it reports
`status=accepted_base_leftover_match`, its record line ends in
`path_kind=accepted`, and every refusal keeps the
status and return code it has with the extension off. Those clean-base plays
run in the clean-base container that serves every tier, attested only in
part, as for the rule. Its remaining limit: a judged file whose play is
valid in a later tier is unmarked from there on, so a still later play that
leaves the leftovers again fails as before. The rule was switched on after a
model-free replay of kept plays in the real container: every measured play
read no live leftover in every repeat, also under added load; each injected
case (a live leftover, a count above the base's, a nonzero or signalled
foreground, a missing or corrupt census) was refused; the deadline verdict and
its time were unchanged; and the real-container tests of the census pass.

With the adversarial phase on, the tier's breach admission runs once more
after the preflight and before Architect, with the parameters and checkout
Architect passes to each tier; for JavaScript and TypeScript it reads the
parser kind the clean preflight recorded. A refusal stops the task before any
model call: status `setup_failed`, `failure_phase` `breach_admission`,
`failure_kind` `unsafe_breach_runner_parameters`. The task is not sent to
hidden verification and is not graded. For a JavaScript task whose clean
parser is lib0, the attack file is also placed from the clean base at this
point; a clean base that gives no single place is refused as above, while a
placement command that could not run (not started, no Docker client, or one of
the exec supervisor's own verdicts: a signalled command, a closed execution
window, descendants left behind, no usable containment) stops the task with
`failure_kind` `dev_verify_unavailable` in the same phase, without a model
call, ungraded, and is not a refusal. Each tier's prediction of the breach
target and each breach run read the placement again from the clean base. Any
other JavaScript or TypeScript attack file copies the folder and naming of an
existing test file: one in or below the folder of the diff's first source
file, else one the tier's gate ran in this run, else the shallowest in the
tree. When the tier's slices declare no test file and its gate ran none, the
test files that the slices of accepted earlier tiers declared, and whose
focused runs ran at least one test, take the place of the tier's own (one the
folder walk did not reach is still placed beside if it passes the walk's
folder filter), and the tier summary's `phase_3_attack_file_placement`
records how many seeds each source gave and why the file sits where it does;
a first tier uses the files the clean check's listing recorded (dropping
one under a nested package without a probe profile; a file of the
shallowest listed depth survives truncation unless that depth alone exceeds
the cap); without a listing, and on a host tier, it keeps the order above. When that choice
is neither near the source nor beside a file the gate ran or an accepted
earlier tier's file (for example because the repository's test files carry
no test-name suffix), the file goes beside the shallowest such file, named
like it (`breach` in place of its name before the first dot, keeping a `test_`,
`test-` or `test.` prefix and a test token that ends that part, such as
`-test`, `_spec` or `Test`), or under the alternative stem `breach_attack`
when a file of that name already exists; with no such file at all, including
on a resumed tier whose gate ran nothing in that process, the order above
holds. For mocha, node-tap and ava, which run an explicitly named file
whatever their configured patterns, a file the gate ran shows only that the
exact probe observes a file beside it.

A Go gate entry is a runner-owned form, not a command string: the runner
renders the gate from it, and the exact observation of an attack runs `go
list` and `go test` with the form's environment and build tags. With the
adversarial phase on, a Go gate entry that is a command string rather than the
rendering of a form is refused by the admission as above; a Go task without an
entry runs the language's default command. The Go attack file is placed beside
the first non-test `.go` file of the candidate's diff (the repository root
when there is none); when that directory is in a package the form excludes,
the tier ends `breach_inconclusive` before any adversarial call, with
`phase_3_breach` `{status: not_started, reason: go_excluded_package,
message}`.

A Rust candidate whose diff touches two to four Cargo packages of one
workspace gets one attack file per touched package,
`<package>/tests/breach_round.rs`, when the Spec sets no `crate` or
`cargo_features` and no operator passes `--breach-tests`. The Test Author is
told which file belongs to which package and writes each attack in the file of
the package it exercises. The gate builds and tests every touched package with
one `-p` each. The exact observation lists each generated target on its own
and runs each attack once in the target that defines it; the records name the
package and the file. Before the Defender, an attack file that does not
compile turns its attacks into `runner_error` records that name the file; the
first of them carries the compiler output, and the Test Author gets its one
bounded repair turn. A listing the container exec itself could not finish
fails the observation instead. After the Defender such a file fails the
observation as for one package. The tier's final and shipping gates after the
adversarial phase also run with one `-p` per touched package. A diff over
more than four packages ends the tier `breach_inconclusive` before any
adversarial call, with `phase_3_breach` `{status: not_started, reason:
crate_unprovable, message}`.

A Rust candidate in one Cargo package keeps its one attack file. Before the
Defender, when that file does not compile and no operator passes
`--breach-tests`, its attacks become `runner_error` records, the first carrying
the compiler output errors first, and the Test Author gets the same bounded
repair. This holds only when the package listing exits with Cargo's own
build-failure status and every compiler error is located in the generated
file: a Cargo summary naming another target, an error without its location
line, an error from a macro that is not a standard one, a compiler crash or
coloured output fails the observation as before. A repair and a missing-node
completion can both occur, so the round makes at most two bounded Test Author
calls before the Defender. An error for an interface the candidate does not
have is charged to the Test Author; the Defender is not asked for it. Every
listing after the Defender fails the observation as before.

A verifier result is a grade only when its reward artifact matches the private
tests snapshot. When that snapshot's `tests/config.json` declares a whitelist,
the grade is the DeepSWE 1.1 `reward.json`: exactly the contract fields, a
reward and ratios that follow from its own fail-to-pass and pass-to-pass
counts, and totals equal to the whitelist sizes. When the snapshot declares no
whitelist, the grade is the `reward.txt` token `0` or `1`, which carries no
counts. A missing artifact, a malformed one (`reward_invalid`), or one that
contradicts itself or the snapshot (`reward_mismatch`) leaves the task
`verification_failed` with no reward; it is never reported as reward 0. A
verifier command that ended at its time limit (exit code 124) is typed
`timeout` whatever the state of its reward artifact, and the reward fields
still record that state.

The [profile catalog](../../products/deepswe/backend_profile_catalog.yaml)
records exact selectable adapters, models, transports, and diagnostic status.
Use the matching suite routing file. Diagnostic writer opt-ins and incomplete
cost intervals remain non-rankable; a nominal provider response does not
qualify a route. DeepSeek templates require
[route binding](backend_config_bind_deepseek.md) before execution.

Before binding a DeepSeek profile, install its locked worker using independent
file copies so the worker's single-link runtime identity checks can succeed:

```bash
uv sync --project backends/deepseek_worker --frozen --reinstall --link-mode copy
```

Checkpoints bind dataset, task, candidate, recipe, route-source bytes, policy,
image, and budget identities. The dataset pins a few tasks by an abbreviated
base commit: the first workspace population resolves it once, from the image
checkout, to the full object id that every Git comparison then binds, while
the dataset pin remains the task identity of checkpoints and measurements.
Resume accepts only matching evidence. `--rerun`
explicitly replaces completed task attempts; repeatable `--rerun-status` filters
that selection. Count, planning share, execution fingerprint, and planning
source recipe also bind the accepted plan. A completed candidate or hidden
verification checkpoint mismatch requires explicit rerun selection; it never
automatically consumes hidden verification again. Once execution is authorized,
a retained DAG without the matching benchmark planning stamp is freshly
planned. A matching stamp permits normal plan reuse without planning calls;
`--replan` explicitly requests fresh planning. Benchmark policy does not admit
exact digest reacceptance.
Historical convergence receipts retain their original planning identity.
Skipping disk preflight does not disable per-task quotas.

Run artifacts include aggregate and per-task summaries, candidate and verifier
evidence, lifecycle records, cost completeness, and typed outcomes. Report
resolved/unresolved tasks, binary rewards, incomplete verification, failed
setup, cleanup, and budget terminals separately. A task is resolved only when
its verifier and cleanup contracts complete.

`summary.json` keeps unsolved, ungraded, and unreached tasks apart. Of the
`tasks_selected` tasks, `tasks_total` have a task summary, `tasks_unrecorded`
were handed to execution but ended without one (a lifecycle conflict or a
checkpoint or lease error, possibly after the cascade ran), and
`tasks_not_started` were never reached. The task status decides what is a
grade: `tasks_graded` are the `resolved` and `unresolved` summaries
(`tasks_resolved` plus `tasks_unresolved`; `tasks_graded_nonzero_exit` of
them, listed in `graded_nonzero_exit`, were graded by a verifier that exited
with code 1, and the headline counts them like any other grade),
`tasks_lease_busy` belong to
another process, and `tasks_ungraded` are the rest, executed or resumed with
any other status. `tasks_rerun_by_default` counts results a plain re-run does
not reuse; it is the lifecycle status policy, not a claim that the failure was
transient. `tasks_by_status` lists every task status.

When the Architect run names tiers completed without an attack phase
(`unattacked_tiers`, see [architect.md](architect.md)), the task row adds
`unattacked_tiers`, `unattacked_tier_count` and `attack_phase_coverage`:
`mixed` when at least one tier's attack phase reached a ruling
(`phase_3_breach_status` `no_attacks` or `proceed`), else `none`. Its
`cascade_status` and `authoring_status` are then `not_attacked` (`none`) or
`partly_attacked` (`mixed`), never `passed`; a malformed list writes only
`unattacked_tiers_malformed: true` and `failed`. The row's `failure_phase` is
`architect` and its `failure_kind` the Architect's word: `tiers_not_attacked`
when nothing else failed, or the other failure (for example
`partial_failed`). Each tier in `architect_tiers` shows the breach status
`inconclusive_breaker` with reason `not_attacked`, and
`graded_by_architect_outcome` counts the row under `other_or_unknown` with
the recorded status `tiers_not_attacked` when that is the Architect's word.
The lifecycle record copies the three keys and is refused at load when they
are inconsistent or its `authoring_status` is not `not_attacked`,
`partly_attacked` or `error`. When any row names such a tier, `summary.json`
adds `tasks_not_attacked`, `tasks_partly_attacked`,
`tasks_resolved_not_attacked` and `tasks_resolved_attacked` (resolved rows
naming no unattacked tier). `tasks_resolved` stays the verifier's count over
every graded task and is not a cascade result: such runs are their own class
and are never pooled with attacked runs. A sweep without such a row writes
none of these keys. When a tier was marked because every admitted attack of
its round was skipped for safety, the row also carries
`safety_exempt_not_attacked_count` and
`safety_exempt_not_attacked_severities` (both or neither, beside the three
keys above; a lifecycle record is refused at load otherwise), and
`summary.json` adds `tasks_not_attacked_safety_exempt` and
`safety_exempt_not_attacked_total`.

The headline is `tasks_resolved` over `headline_denominator`: `tasks_selected`
less `tasks_setup_refused`, the typed refusals raised before Architect started,
which `setup_refusals` lists: status `setup_failed` with `failure_kind`
`unsafe_breach_runner_parameters` (breach admission),
`gate_created_paths_unbindable`, `gate_rewritten_paths_unbindable` or
`gate_names_absent_path` (preflight). A gate or toolchain that could not
run or failed is not a refusal. Every other selected task stays in the
denominator, and each one that is not resolved counts as not resolved:
unresolved, ungraded, lease-busy, unrecorded and not-started tasks alike. The
denominator is `tasks_graded`, plus the `verification_failed` and
`verification_incomplete` tasks (the hidden verifier's invocation was
recorded, even where its container never started), plus the task summaries
`pre_oracle_failures` lists (the other tasks that ended before that; a refusal
is listed under `setup_refusals` only), plus `tasks_lease_busy`,
`tasks_unrecorded` and `tasks_not_started`. A task can end unrecorded after
the hidden verifier graded it: the run halts there and counts it as not
resolved, and a later run reuses the grade, so compare finished runs. The
summary computes no rate. `tasks_ok`, `tasks_failed` and `tasks_total` keep
their meaning (they count the task summaries, a refusal and a lease-busy task
as failed) and are not the headline. A breach-admission refusal exists only
with the adversarial phase on, so the same selection can have a smaller
denominator with the phase on than with it off; compare such runs over the
tasks both kept, or report both denominators.

Resolved is the hidden verifier's grade alone. A resolved candidate may have
been rejected by a tier, never judged by the adversarial phase, or cut by
budget. `graded_by_architect_outcome` says which: it counts the graded tasks by
the Architect detail status they recorded, one row each for `complete` (no
tier failed and the walk was not stopped; a tier the adversarial phase skipped
does not fail), `inconclusive_tier_failure`, `retryable_tier_failure`,
`cancelled`, `budget_exhausted`, `budget_accounting_incomplete`,
`partial_stopped` and `partial_failed`, and `other_or_unknown` for any other
status or none: `checkpoint_failed`, `pending_attack_unobserved`, `tiers_not_attacked`, the outcome's own `cost_incomplete`,
`contract_error` and `process_lost`, and `unknown` for a missing status
(`recorded_statuses` names them). The rows sum to `tasks_graded`. Each row
gives `resolved` and `unresolved`, `tiers_executed` against `tiers_planned`
over the tasks that recorded both (`tasks_without_tier_counts` counts the
rest), and two breach breakdowns keyed by recorded tier status
(`breach_reject` apart from `breach_failed` and `breach_inconclusive`), then
by `phase_3_breach` status with its recorded reason after a slash, else
`unknown`; a key splits at its first slash. `last_tier_breach_reasons` counts
each task's last recorded tier and sums to the row; `tier_breach_reasons`
counts every tier the task recorded, so an earlier tier the adversarial phase
did not judge, such as `skipped_empty_union_diff`, stays visible. The recorded
tiers are the entries of Architect's tier results, a tier it skipped as
`already_landed` included, so their number need not equal `tiers_executed`. A
Go tier whose attack file falls in an excluded package is recorded as
`breach_inconclusive` with `not_started/go_excluded_package`, not as judged.
A task summary whose Architect run summary was read carries these tiers as
`architect_tiers`, beside `architect_tier_count`; other task summaries have
neither key. When the Architect run deferred a failed attack to a later tier, the task
summary and its lifecycle row also carry `attack_deferrals_count` and
`attack_deferrals_unobserved` (both or neither); other rows are unchanged. A task reused from a checkpoint is recounted from its lifecycle
record, which carries its detail status and tiers executed but neither its
planned tiers nor its tier records. It keeps its row and counts under
`tasks_without_tier_counts`, so its tiers executed are not in
`tiers_executed`; its last tier counts as unknown and it adds no tier to
`tier_breach_reasons`. Its tier records are in the `tasks` entry of the
`summary.json` of the run that executed it (`architect_tier_count`,
`architect_tiers`), where that run recorded the task and wrote these fields;
`resumed` marks the reused rows in a later run's summary, and a report takes
their breakdown from the executing run.
A task whose adversarial phase took its one transport re-ask of the Test
Author (see [breach](breach.md)) carries `breach_transport_reask_count` and
`breach_transport_reasks` in its task summary and lifecycle row: one entry per
recorded re-ask, in tier order, with `tier_id`, `round`, `role`, `cause`,
`failed_implementation_ref`, `reask_transport_failed` and `reask_completed`.
Only an entry with `reask_completed: true` was rescued by the re-ask. The
lifecycle validator requires both keys or neither, a count above zero equal
to the number of entries, and an object per entry. Other tasks have neither
key, and their rows are unchanged.
`include_breach` says whether the adversarial phase was on; the table and each
of its rows repeat it, so a run with the phase off is never pooled with one
that had it on. With the phase off no tier records a breach, so `unknown` in
the breach breakdowns then means that the phase did not run.

A DeepSWE 1.1 task summary reports the `reward_counts` of its valid reward
artifact: fail-to-pass and pass-to-pass passed and total, and whether the
grader could not apply the patch. A valid artifact alone is not a grade. A
verifier that timed out, failed the candidate patch proof, or exited non-zero
leaves the task `verification_failed`, with one exception: a valid
`reward.json` bound to the whitelist, with no failed patch application, written
during this invocation (the workflow removes any reward artifact before it
starts the verifier), from a verifier that exited with code 1. That result is a
grade. Its task status is `resolved` or `unresolved`, its `verifier_status` is
`resolved_nonzero_exit` or `unresolved_nonzero_exit`, and `summary.json`
counts it in `tasks_graded_nonzero_exit` and lists it in `graded_nonzero_exit`
with its exit code. A `reward.txt` token, any other non-zero exit code, and
every reward that is missing, invalid or mismatched stay ungraded. An ungraded
task's summary and lifecycle record still show the `reward` and
`reward_counts` the artifact held. The run-level `reward_counts` sums the
per-test counts of graded tasks only: `tasks_counted` of them carry counts and
`tasks_apply_failed` of those report a patch that did not apply. These counts
do not change the exit status.

With `--single-call` (the single-call comparison; see
[Running the benchmark suites](../BENCHMARKS.md)), each task summary and
lifecycle record carries `execution_mode: "single_call"`. The task summary adds
`single_call_operation_id`, `single_call_run_id`, `single_call_run_dir`,
`single_call_terminal_class`, `single_call_classification`,
`single_call_write_roots`, `single_call_write_roots_dropped`,
`single_call_costs` (with physical pricing only) and its one-role
`development_budget`; the lifecycle record adds the operation id,
classification and terminal class. Per-task Corpora live under
`<spec>/single_call_instances/<task_id>/corpus/` instead of `instances/`; a
`single_call_started.json` marker next to the Corpus is written and fsynced
before the call. Submodules are listed in `single_call_write_roots_dropped`
and are not written; a directory that holds one contributes its other tracked
entries as roots. `summary.json` omits `planner_count` and
`graded_by_architect_outcome` in this mode and adds `execution_mode`,
`single_call_policy` and
`graded_by_single_call_classification`, which counts graded tasks by the
recorded classification of their call and sums to `tasks_graded`.
`include_breach` is false. Policy change: the one call opts in to going on
after a reply cut at the reply limit without a tool call (OpenAI-compatible
backend: one turn per cut reply, at most two consecutive cut replies survived,
the third ends the call with the max-turns signal), as do the cascade's calls
that write files and no other call; see
[Running the benchmark suites](../BENCHMARKS.md). Policy change: at the limit
of 96 consecutive reads without a successful write the one call gets one
write-only turn instead of ending, on the OpenAI-compatible backend only
(`single_call_policy.read_limit_write_turn` names the rule and that backend;
from rule version 2 a reply of that turn cut at the output limit with no tool
call gets the one write-only request that follows a cut, reads still refused,
at most one per call, and a reply that ends by itself still ends the call);
single calls on every other backend keep the stop at that limit. Policy
change: the cascade's first implementer call of each slice now gets the same
turn on the same backend, once, only when it has made no accepted write in
the call, and every other cascade call keeps the stop
(`cascade_policy.read_limit_write_turn` in a cascade sweep's `summary.json`
names that rule and its backend). Policy change: each review-feedback retry
call of the cascade now gets the same turn on the same backend, once, only
when it has made no accepted write in that call
(`implementer_retry_read_limit_write_turn`; its record is kept in the tier
summary's `retry_read_limit_write_turns`, and
`cascade_policy.retry_read_limit_write_turn` names that rule and its
backend); the build-feedback retry and every other cascade call keep the
stop. A settled failure after the
call is recorded with
`status_policy: "permanent"`, so a resume against the required
`--lifecycle-out` file keeps it instead of calling again. A row that cannot
prove no call was made, a started-call marker with no recorded result, or a
changed `--budget-usd-per-instance` halts the resume with
`lifecycle_identity_conflict`. Only `--rerun` or `--rerun-status` authorizes a
new invocation; `--task-id <task> --rerun` limits it to the halted task.

With `--kept-suite-retry DIR` (see
[Running the benchmark suites](../BENCHMARKS.md)), each task summary and
lifecycle record carries `execution_mode: "kept_suite"`. Per-task Corpora live
under `<spec>/kept_suite_instances/<task_id>/corpus/`, and a
`kept_suite_retry_started.json` marker next to the Corpus is written and
fsynced before the one further call, never earlier. The task summary adds the
`kept_suite_*` fields: the kept record's digests and the kept call's cost and
policy (never overwritten), whether the kept call's read-limit write-turn rule
differs from this run's, a digest of this run's implementer route, the ids
of the seed render and play containers while they may be running, the seed
record (apply and replay status, whether the render matched, seconds) and the
play record (verdict, class, exit code, the comparison values only, seconds),
counts of failing ids read, admitted and dropped (never the ids), the verdict,
the end (`null` for a row that stopped in the shared set-up or on an
unexpected error), `kept_suite_calls_new` (0 or 1; `null` only on a row whose
exception escaped the task), the remaining budget, the write roots, and the
further call's operation id, run id, run directory, terminal class,
classification and costs (with physical pricing only). The lifecycle
record adds the operation id, verdict, end, call count, kept candidate digest,
kept cost and upper bound, source summary digest, classification and terminal
class, then `kept_suite_kept_cost_incomplete`,
`kept_suite_implementer_route_sha256` and
`kept_suite_read_limit_write_turn_differs`. The lifecycle validator refuses a
row whose end names a made further call without its operation id, or an end
that names no made call with one. A settled failure after the further call is
recorded with `status_policy: "permanent"`, so a resume keeps it instead of
calling again.
`include_breach` is false. The development runner's failing ids are read for
the further call's intent in this mode, besides their other uses.

The development runner has a second mode, base evidence, that only the tier's
shipping-gate flaky replay uses, and only with that replay's switch on (it is
on; see `docs/workflows/tier.md`), so it runs only after a red shipping play
of the replay's eligible kind; no other gate asks for it. It runs only when the workflow itself adds the
`dev_verify_flaky_base_evidence_request` parameter (one to three test ids, each
with a budget of exactly one play, so a call plays the base once; the tier
pairs every call with a play of the candidate and makes more calls for more
plays); that key is a workflow-owned control,
refused in the canonical Spec at every level, in every slice and language
overlay, in untrusted extra parameters and in an ordinary development gate;
inside the runtime metadata it is ignored, since the runner reads it only from
its top-level parameters. The mode plays the gate's own suite command on the
clean-base container and never on the candidate: before each play the
clean-base probe of the baseline producer (image label, commit, an empty
status), after it the producer's removal of gate-created paths, then the gate's
parser. A requested id is found when the call's one play counts and fails it;
a play counts
only with process status 0 or 1, a structurally valid parse with a complete
failure set and tests run, and the parser of the clean preflight and of the
call's first counted play (with one play per call, the tier compares the
parser kinds of its calls). A play that did not run, ended with another status
(a timeout or the exec supervisor's leftover verdict among them), parsed
invalid or incomplete, used another parser or left residue is no evidence and
no failure of any id; one that did not run or left residue ends the call. The
baseline cache is neither read nor written. After the last play the clean base
is probed once more; the record says whether it was left clean (`clean_after`), and when it was not,
the call is `base_unavailable` and none of its findings count. A later gate
that probes the same clean base, on a baseline cache miss or for a declared
test file, then reports it unavailable. The record (`flaky_base_evidence`,
schema `crucible.runner-flaky-base-evidence.v2`, holding at most one play)
lists its play with its
index, process status, whether and why it counted, parser, counts, output
digest, wall time and failing ids, also of a play that did not count; the
failing ids are observations, never evidence for another id, and at most the
first 20 per play are kept, each shortened to 300 characters, with
`failing_ids_truncated` set when any was left out or changed. Per id it lists
the budget asked for (one), the plays charged (a play that ended in an
exception still charged), and `found` with the failing play's index, failure
fingerprint and output digest, or why not. A request with any other budget is
refused. Each call gets its own window, which the tier sets inside the
series' window (see `docs/workflows/tier.md`). A call that
reaches the end of its window reports `deadline` and no evidence. A call ended
from outside in the middle of its plays (the outer limit on the runner process,
or the harness ending the task) leaves no record and no evidence; the clean
base may then hold what the interrupted play created, which the next probe of
it finds. A payload of this mode carries no test counts and is never the
classification `success` of a gate.

## Options

`uv run crucible deepswe --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--backend-config` | Explicit closed routing YAML override; roles and discovery are defined by the workflow. |
| `--backend-limit-deadline-seconds` | Finite positive monotonic deadline for each provider invocation; pair with limit mode. |
| `--backend-limit-mode` | Explicit strict or diagnostic provider-limit admission; pair with the invocation deadline. |
| `--budget-usd` | Aggregate spending limit for all selected tasks. Each new task receives at most the remaining allowance. |
| `--budget-usd-per-instance` | Per-task cap, reduced if the aggregate allowance is lower. The cascade reserves up to 40% for planning, at least 50% for implementation and verification, and 10% for contingency. Both comparison paths require a positive per-task cap. |
| `--category` | Whitelist by category (feature_request / bugfix / enhancement); repeatable. |
| `--dataset` | Path to the deep-swe clone's tasks/manifest.json. Fetch out-of-band: `git clone https://github.com/datacurve-ai/deep-swe.git`. |
| `--diagnostic-cost-policy` | Explicit diagnostic-only conservative cost interval policy; requires `--planner-count 1` and results remain non-promotable. |
| `--dry-run` | Print the selected task plan without running the cascade. |
| `--go-test-file-deps` | `on` (default) or `off`: whether each Go development gate checks that every added test file its surface declares builds without the other test files the cascade added. `off` is bound in the task checkpoint. |
| `--implement` | Process tasks serially using the cascade by default or one of the two comparison paths. |
| `--kept-suite-retry` | With `--implement`: start each task from a kept single-call candidate in `DIR/<task_id>/`, play the visible development suite once on it in a separate checkout, and make at most one further implementer invocation when new or worsened failures show; graded by the cascade's capture, replay and hidden verifier. Requires `--budget-usd-per-instance` and `--lifecycle-out`; refuses `--single-call`, planner, replan and diagnostic options; forces breach off. |
| `--language` | Whitelist by language (typescript / python / go / rust / javascript); case-insensitive; repeatable. |
| `--lifecycle-out` | If set, checkpoint one durable lifecycle record per task (`{task_id, ext_id, status, rc, wall_seconds, ...}`) in JSONL format. Repeated runs repair a torn tail, skip already-recorded task identities, and never add duplicate rows. This is a LIFECYCLE report, not a leaderboard predictions JSONL — model.patch capture from /logs/artifacts/model.patch is a separate concern not exposed by this flag. |
| `--limit` | Cap the post-filter task count (default: no cap). |
| `--list` | Print the filtered task list (task_id\trepo\tlanguage\tcategory) and exit. No cascade work. |
| `--max-patch-bytes` | Absolute candidate/model.patch byte cap (default: 64 MiB; bounded above by 512 MiB). |
| `--max-turns` | Turn limit per planner or implementer invocation, including any comparison or retry invocation. Defaults to 90. |
| `--no-include-breach` | Disable the breach loop for this run. Default ON via DEEPSWE_BREACH_POLICY.enabled=True. |
| `--planner-count` | Independent complete proposals per task, 1–8; default 3 sharing one task's planning allowance. Explicit 1 selects the single-track path. |
| `--planner-output-limit-continuation` | `off` (default) or `on`: whether each independent planner draft call goes on after a reply cut at its output limit without a tool call, up to the adapter's bound of consecutive cut replies, with the planner role's cumulative output and wall-second allowances derived from it. `on` requires `--planner-count` 2 or more, is refused with `--single-call`, and is bound in the task checkpoint. |
| `--planner-source-limit-closing-reply` | `off` (default) or `on`: whether an independent planner draft whose source tool call is denied at its source tool-call limit gets, when the call's budget and time allow it, one closing request without tools, whose reply is kept only when the strict plan decode accepts it as written. `on` requires `--planner-output-limit-continuation on`, is refused with `--single-call`, moves no allowance, and is bound in the task checkpoint. |
| `--planner-tool-call-limit` | Maximum source-tool dispatches per planner. Defaults to 32. |
| `--planner-tool-result-bytes` | Cumulative successful source-tool payload per planner in UTF-8 bytes, excluding control and error annotations. Defaults to 262,144. With multiple planners the effective cap is at most 245,760 per draft. |
| `--replan` | Explicitly regenerate each task's DAG with the selected planner count and DeepSWE rubric. A changed benchmark planning identity already forces fresh planning during an authorized attempt. |
| `--repo` | Whitelist by repo (owner/name short form, e.g. ``abs-lang/abs``); repeatable. |
| `--rerun` | Re-execute every selected task even when its canonical checkpoint is reusable. |
| `--rerun-status` | Re-execute checkpoints with this status; repeatable. Pre-oracle infrastructure statuses retry by default; hidden oracle statuses require this flag or --rerun. |
| `--single-call` | With `--implement`: one implementer invocation per task, graded by the cascade's capture, replay and hidden verifier. Requires `--budget-usd-per-instance` and `--lifecycle-out`; refuses planner, replan and diagnostic options; forces breach off. |
| `--skip-disk-check` | Skip the free-disk floor check. Equivalent to setting CRUCIBLE_DEEPSWE_SKIP_DISK_CHECK=1. |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |
| `--task-id` | Whitelist by task_id; repeatable. Empty (default) = no task-id filter. |

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. Normal Corpus runs retain manifest, saga, summary, result, and outcome
files; events, traces, and domain artifacts are conditional. Source:
[workflows/deepswe.py](../../workflows/deepswe.py).

## Exit status

| Code | Meaning |
|---|---|
| `0` | Listing or dry-run succeeded, or every implemented task resolved and cleanup completed. |
| `1` | Dataset content/filter failure, empty implement selection, any non-resolved task, incomplete cost, cleanup failure, lifecycle/lease conflict, or budget halt. |
| `2` | Missing dataset, invalid routing or CLI input, missing mode, unavailable Docker, or container/disk preflight failure. |

`result.json`/`outcome.json` distinguish ordinary permanent `tasks_failed`
from `retryable_tasks_failed` and `inconclusive_tasks_failed`; all three use
exit code `1`. `retryable_tasks_failed` means every failed task stopped before
the hidden oracle with a retryable Architect terminal.
`inconclusive_tasks_failed` means no failed task was judged: each one either
stopped before Architect was started (`setup_failed` or
`toolchain_unavailable`, including a development-verifier preflight that was
red or could not run), or stopped before the hidden oracle with an Architect
terminal that is not a ruling on its work (inconclusive, retryable, or
cancelled). Both need complete cost accounting and cleanup for every failed
task, and one judged task keeps `tasks_failed`. The status is a label for the
run: it changes no task status, checkpoint, or rerun rule, and it is not a
claim that another attempt would succeed.
