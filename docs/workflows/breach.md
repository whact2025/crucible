<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `breach` — Adversarially challenge a candidate

Apply the candidate to the checkout before running Breach. The supplied
patch identifies the paths to examine. Each round evaluates the current
changes on those paths, which can differ from the supplied bytes. If no
candidate changes are present, the result is `inconclusive_workspace_mismatch`.

```bash
uv run crucible breach --spec /path/to/corpus --diff /path/to/candidate.patch \
  --cwd /path/to/repository --budget-usd 10
```

The Breaker proposes declarative attacks. The test author uses the Defender
backend with write access restricted to designated test files. Deterministic
code runs the attacks before and after any repair. If a repair is needed,
the Defender can edit only the allowed production scope. The Judge assesses
the evidence and target closure. Success also requires the final shipping
build and verification.

Missing observations normally block acceptance. The
[documented exception](#admitted-not-observed) permits certain safety skips
and records the result as `partially_observed`. A `proceed` result alone
does not prove that every admitted attack ran.

The Defender's pre-fix results, and its no-progress and still-failing repair
feedback, list the failing test ids the gate runner parsed (bounded as for
Tier's build-feedback retries) under `failing_tests`, ahead of the runner
records; the new-failure repair feedback (below) lists only its own ids, under
`new_failing_tests`. The Judge's evidence does not change, except for the one
key `defender_repair`, present only when the new-failure turn ran.

In container mode a round has one Defender recovery turn, shared by its kinds
and never given twice: an empty edit, then after the post-fix play a build
break, no progress (every attack's status and failure signature unchanged),
an admitted attack whose exact pre-fix and post-fix rows are both `failed` (a
partial fix), or, last, a new failure outside the admitted attacks (below).
The still-failing turn's feedback lists only those attacks
(event `defender_still_failing_repair` and round key
`defender_still_failing_attack_ids`, both present only when it ran). Every
admitted attack is played again after any recovery turn, under the same test
deny scope, frozen-bytes check and gate; the ledger, observation gate and
Judge then run once on that play. The still-failing and new-failure turns can
end the phase through the same exits as the existing recovery turn: an
accounting or budget stop, a blocked or terminal Defender, a transport
failure, a replay that cannot be observed, a gate error, or changed frozen
test bytes. So a round that would otherwise go on to the Judge and a later
round can now end the phase there, fail-closed. Nothing is carried into the
next round.

The new-failure turn is taken only where no other kind applies, after a
Defender turn that made a fix (not the no-change record of a round whose
attacks all passed before the fix, not an authority rejection, not an empty
edit), and only when code reads from the post-fix play that every admitted
attack row is exactly `passed`, the play is a failed, classified run without
an observation failure, it is not the lib0 lane, the runner compared it with a
valid clean base (failure set complete, base attempted and available,
candidate comparable, no worsened base failure, no build-setting variant, at
least one new failure), and its exported failing ids are exactly the first
new ones, unaltered. The ids it names are those ids minus the admitted
attacks' tests and the attack files' tests; with none left, or any fact
missing, the round goes on exactly as before. Its feedback lists only those
ids under `new_failing_tests` and forbids any test edit. Event
`defender_new_failure_repair` names them; after the replay, event
`defender_new_failure_repair_result` gives the result. The typed record
`crucible.breach.defender-new-failure-repair.v1` (round key
`defender_new_failure_repair`, and the same record under the Judge's
`defender_repair` key) holds the ids before, the ids after (`null` unless
the replay carries every fact above), whether the turn was rejected, and the
result: `passed`, `attack_not_passed`, `new_failures_remain`, `failed_other`,
`replay_gate_error`, `replay_observation_failure`, `replay_unavailable`, or
`not_replayed` when the turn ended before its replay. The key and both events
exist only when the turn ran. The observation gate, the final shipping gate
and the rollback decide as before.

No Defender turn (the main turn, the empty-edit turn or a recovery turn) may
change a test. After the turn's other authority checks pass, code reads the
paths of the Defender's write scope that this turn itself changed (against the
turn's own pre-turn snapshot, never the cumulative modified-file list) and
rejects the turn when one of them is a path the tier's test classifier names
in that scope, a declared test file the pre-fix gate ran, or an attack test
file, or when a changed Rust file's test items (items under a `#[test]`,
`#[<path>::test]` or `cfg` attribute that implies a test build, or a whole
file under an inner one) differ from their state before the turn. A file that
cannot be read as text on either side, or a classifier that fails, counts as
a change. A rejected turn is restored whole, writes
`defender_authority_scope_rejected` with `defender_test_file_edit:<path>`,
`defender_test_item_edit:<path>` or `defender_test_guard_unavailable`
violations, and is classified `hard_fail_authority_scope`, as for any other
authority rejection; a turn that changes no test is untouched. When the
round's recovery turn (build break, no progress or still failing) follows a
turn classified `hard_fail_authority_scope`, its feedback does not claim the
prior edits remain applied: under the kind's heading followed by `AFTER A
REJECTED TURN`, it says the prior turn was rejected and restored whole so
none of its edits are applied, lists the rejection's violation codes (a test
guard code with its path when the turn's restore names that path, any other
violation as its code word only), says a test item inside a production file
counts as a test, and asks for the production repair again without creating,
editing or adding any test; the kind's diagnostics follow as before, and its
event carries `prior_turn_rejected: true`. The kind, the one recovery turn
and the gates are unchanged; the empty-edit and new-failure turns never
follow such a turn. The pinned list
of languages with inline test items is Rust only. For a directory in the scope,
the test paths named above that lie beneath it are checked one by one; the
Rust test items of files beneath a directory scope are not read.

A Defender that ends with the terminal `BLOCKED` report, made no change (its
own call observed an empty diff: no file it wrote, no scope escape, no
authority-scope rejection, no transport failure) and faced at least one admitted attack whose pre-fix result is
`failed` is asked once, in a separate typed call on its own route as a text
session without tools (rubric `breach_defender_block_reason`), whether it
could not fix each failed attack (`cannot_fix`) or disputes it
(`disputes_attack`). The call is shown only the Defender's exact directive,
its own final report and the failed attack ids. A dispute counts only with an
exact excerpt of the report; every other answer, a transport failure, a
missing backend, a spent budget or an input above the review chunk size is
recorded as `cannot_fix`. The record is kept on the round
(`defender_block_reason`, present only when the call was made) and on the
persisted Defender record under the artifact key
`breach_defender_block_reason`; its cost is booked to the Defender's role.
The record is not read for control: the round still ends `incomplete` with no
Judge call, or `incomplete_accounting` when the call's own usage is
incomplete. Adding the rubric changes the rubric-set fingerprint and the
manifest digest of every run's provenance, so a checkpoint taken before it
does not resume under it.

### Deferring a failed attack to the tier that owns its files

Only when Tier runs Breach for Architect (an in-process setting; no flag,
packet field or standalone run sets it), the blocked Defender above may
propose that its attack is owed to a later tier. All of these must hold: the
authority is a canonical tier with a TierDAG; the reason call was eligible
(terminal `BLOCKED`, empty observed diff, no escape, no transport failure,
an admitted attack `failed` before the fix); the round's reason call left no
accounting debt; the breach owes no attack itself; exactly one attack was
admitted over all rounds and it is the failed one; and a strict dependency
descendant of this tier has a plan path (`files_in_scope` or `creates_paths`)
named by the Defender's final report or by the generated attack test. Tokens
that name a generated breach test file, a path below one, or its base name
never count; a bare file name counts only when exactly one plan path has it.
The destination is the first such descendant in topological order. The
recorded reason kind is copied, not read: until a route for a disputed
attack exists, any reason defers. The empty-diff retry and the progress
recovery sites keep today's halt.

The breach still ends exactly as before: `incomplete`, exit 3, the whole
breach restored (generated test file and earlier rounds' ungated edits
included), lifecycle `abandoned`. The round and the summary add an
`attack_deferral` record (`crucible.attack-deferral.v1`: attack, source and
destination tier, round, named plan paths and which text named them, the
reason kinds, the TierDAG digest, the finding with its attack spec, the
admission record, sha256 of the texts used, status `proposed`) and the event
`attack_deferral_proposed`. A proposal whose round does not end the run is
reported as `attack_deferral_discarded` instead.

A terminal Defender round that reaches the deferral and makes no proposal,
with the capability or without it, records why (not every terminal round
does: a round that ends on accounting debt before the deferral, on a closed
budget or on an incomplete terminal records none): the round adds
`attack_deferral_declined` and the event `attack_deferral_declined` carries
the same `reason`, one code of a closed list (`not_enabled`,
`not_canonical_tier`, `no_tier_dag`, `no_blocked_unchanged_failure`,
`dispute_takes_judge_route`, `tier_owes_attacks`, `multiple_failed_attacks`,
`other_admitted_attack`, `finding_or_admission_missing`,
`reason_record_missing`, `last_tier`, `no_named_later_path`,
`invalid_record`). A terminal reply inside the
empty-diff retry or the progress recovery records `terminal_in_recovery`.
The reason is recorded only: the round halts exactly as without it, and a
round that reaches none of these sites carries neither the key nor the event.

A tier that receives owed attacks passes them in its authority packet
(`owed_attacks`, present only when non-empty; every other packet keeps its
bytes and digest). Breach checks each against the current plan (same TierDAG
digest, an ancestor source, the destination recomputed from the stored named
paths) or ends `setup_error`. Owed attacks join every round's admitted set:
a Breaker `pass` or an empty admission no longer ends `no_attacks` while one
is owed; a Breaker finding that repeats an owed attack exactly is dropped and
any other reuse of its id ends `inconclusive_breaker`. They are authored,
observed, gated and judged like any admitted attack, never get a `SAFETY:`
exemption, and an owed attack without an observation row ends
`inconclusive_judge`. The summary lists `owed_attacks` with status `observed`
only when the run ends `proceed`, accepted, and the accepting round observed
the attack `passed` after the fix; otherwise `unobserved`. Such a breach never
proposes a deferral.

### Admitted, not observed

This reverses, for one case only, the rule that every admitted attack needs
a named, passing post-fix observation before a round can be accepted (which
also halted a last tier on an attack the lane could not run). The case: the
lane skipped the attack's test with a typed `SAFETY:` reason, before and after
the fix. Code decides it per lane and returns today's path on any doubt: the
runner's exact observer recorded one `not_observed` record for the canonical
test id in each phase, its line has the lane's skip or ignore shape, the
canonical node occurs exactly once in exactly one generated file and carries
the lane's unconditional skip form with a reason starting `SAFETY:`, and the
admission bound the attack to at least one requirement. In the python lane
the runner line is the node id and in the mocha lane it is the reporter's
record; both have one shape for a passed, a failed and a skipped test, so
there the exemption rests on the runner's `not_observed` status and the node
form alone. Code checks the form of the reason, never that it is true, and
cannot tell a safety-rule reason from a runtime limitation; the text is kept
verbatim (capped) as untrusted. Expected-failure marks, a skip without the
reason, a conditional or aliased skip, a line that is not the lane's skip
line, a runner error, a missing node and a node found more than once all keep
today's path.

- When no admitted attack failed before the fix (each passed or is such a
  row), no Defender model is dispatched: the deterministic no-change Defender
  is recorded with reason `no_admitted_attack_failed_pre_fix` and
  classification `success_pre_fix_no_attack_failed`. Any `failed`,
  `runner_error` or other `not_observed` row dispatches the Defender as
  before; an attack that failed and cannot be fixed still ends the breach and
  halts the tier, in the last tier too (except the deferral above).
- The row carries an `admitted_not_observed` marker in the Judge's ledger. The
  Judge still runs and must pass. The observation gate drops only marked rows
  from its blockers: a `failed` row still forces `revise`, every other
  missing observation still forces `inconclusive`.
- Only an accepted result is settled this way, and only from the round whose
  Judge pass accepted it; a marked row of an earlier round gets no record.
  Settlement records each marked row as a typed
  `crucible.breach.admitted-not-observed.v1` record (attack, tier, bound
  requirements, reason kind `safety_skip`, reason text, lane, file, runner
  lines), runs the dismissed strip, then strips every marked node still
  present, then checks that none is left. A failed strip or check restores
  the workspace once and ends `inconclusive_post_strip_verify` without
  running the final shipping gate, which is otherwise unchanged and still
  must pass.
- The strip removes the node, not what only it used: python re-renders the
  module (imports stay); rust removes the `fn` with its attributes (an unused
  import is a warning); go removes the `func` only, so an import used only by
  the stripped body no longer compiles and the final shipping gate refuses
  (restored); JavaScript and TypeScript remove the `.skip` call and its
  `// SAFETY:` comment block (a type check that rejects unused locals refuses
  the same way); lib0 removes the export and its comment block. A generated
  file left with no test can fail the final shipping gate the same way.
- The summary adds `admitted_not_observed` (the records),
  `admitted_not_observed_count`, `adversarial_observation:
  "partially_observed"`, `stripped_admitted_not_observed_tests` and, when
  every admitted attack of the accepting round was such a row (possible only
  after an earlier round of the phase executed an attack),
  `all_admitted_not_observed: true`. The status stays `proceed`. Tier
  validates the records (fail closed, `admitted_not_observed_contract`) and
  carries the count into its summary; Architect totals it; the DeepSWE task
  summary, lifecycle row and outer summary carry it. A fully observed run
  writes none of these keys.
- A round in which every admitted attack is such a row and none ran is not
  attacked. When the phase has that one round only (round 0), every ledger
  row is marked and not observed in both phases, no row of the phase has a
  `passed` or `failed` result and no absence row exists, no round
  transport-failed or took the transport re-ask, no accounting debt, owed
  attack or deferral proposal exists, the round was not skipped, its
  observation did not fail and the no-change Defender changed no file, the
  breach ends `not_attacked_safety_exempt` (exit `3`, lifecycle `abandoned`,
  typed `inconclusive`) on a Judge `pass`, and on a Judge `inconclusive`
  that is not a transport or fallback verdict, has at least one finding and
  no elided input, and whose every finding is model-written, on criterion
  `attack_execution`, with targets that each resolve (as a full Breaker
  target reference or a raw id) to an exempt attack. Nothing is accepted:
  the workspace is restored to its pre-breach bytes, there is no strip and
  no final shipping gate. The summary adds `safety_exempt_not_attacked`
  (records of `crucible.breach.safety-exempt-not-attacked.v1`, the fields
  above plus the attack's `severity`, `stripped: false`),
  `safety_exempt_not_attacked_count`,
  `safety_exempt_not_attacked_severities` and
  `safety_exempt_judge_decision`, and the event
  `{"status": "not_attacked_safety_exempt", ...}`; none of the
  `admitted_not_observed` keys. A Judge `pass` on such a round that any of
  these conditions refuses ends `inconclusive_judge` with the event
  `all_exempt_pass_refused` naming the refusing condition, never `proceed`;
  a refused `inconclusive` keeps `inconclusive_judge`; `revise` and `reject`
  keep their paths. A round with an executed attack beside such a row keeps
  today's path. A Tier may then complete marked not attacked (see
  [tier.md](tier.md)).

The Test Author's prompt still says such a finding remains in scope as
inconclusive evidence; that remains true up to the Judge, which sees the
marked row, and the prompt text is unchanged.

### Attack on code the tier has not built

One lane only: one generated Rust file under the DeepSWE dev-verify runner in
a task container (the lane whose pre-fix listing already turns a file that
alone did not compile into repairable records). Host Rust, Rust over several
packages, Go, JavaScript, TypeScript, lib0 and Python keep today's path; in
Python a missing name is already a runtime failure. In this lane the Test
Author's directive adds an absence form: an attack that needs a public item
its bound requirement names and the repository lacks is written as an
executable `#[test] fn <test_id>()` whose `use` of the item sits inside the
body, with one line `// CRUCIBLE-ABSENT: <name>, <name>` at column 0 directly
above its `#[test]` (at most 16 names; exactly one `#[test]` attribute, no
`#[ignore]`). A marker above an earlier round's or tier's `#[test] fn` is
ignored; any other malformed or stray marker refuses the form for the file.

Code, never a model, decides the absence. When the file holds such a node the
pre-fix play also asks the runner (key `breach_rust_absence_probe`, refused
from every Spec, metadata and runner layer like the other workflow-owned Rust
keys) to compile the package once more with `--message-format=json` after the
listing failed only on that file, and to return the bounded error record
(`crucible.breach.rust-absence-diagnostics.v1`). The node is proven only when
the record is complete; every error is an unresolved-name error (`E0412`,
`E0422`, `E0425`, `E0432`, `E0433`, `E0599`) in that file, inside exactly one
node, naming only listed names, with no compiler note that an existing item is
similar, private, unimported or configured out; every listed name is reported;
no `.rs` file of the repository (outside `target`, `.git` and the generated
file) contains the name, comments included (over 20,000 files or 128 MiB the
proof is refused); and the attack's bound requirement text, from its one
admitted authority record, names every listed name. Text the Breaker wrote
never counts. Any doubt refuses (event `absent_code_refused` with a closed
reason code; the repair turn sees `absence_form_refused`), and the rows keep
today's path: one repair turn, then `test_author_repair_exhausted`.

A proven node is held out: the generated file without it is written, the
pre-fix gate plays again (`<pre-fix slice>_absent_held_out`) for the other
attacks and the suite (with no other attack, a plain suite play under the key
`breach_rust_held_out_suite`, which keeps the single-thread command), and the
frozen bytes are written back and checked by sha256, also after an abort; a
failed write or check ends `incomplete` with skip reason
`absence_frozen_bytes_changed`. That second play is the round's pre-fix
outcome. The attack's pre-fix row is `failed` with evidence source
`absence_probe` and a `crucible.breach.absent-code.v1` record (names, node and
file sha256, the two plays, the counted errors, bound requirements); it is
never exempt and never an authoring blocker. The Defender model is dispatched
as for any failed row, its directive names the attack, file and names, and the
same sha256 is checked before every post-fix play of the round. The post-fix
play runs every admitted attack on those bytes under the unchanged gate and
Judge rubric: a test that still does not compile is a build-break recovery
then `incomplete`; one that compiles and fails is a no-progress or
still-failing recovery and a forced `revise`. A blocked Defender with nothing
changed reaches the reason call and the deferral above through the same failed
row. A sibling that needs the repair turn drops the proof; the next play
probes again, before any Defender call.

In the same lane a `SAFETY:` skip whose node mentions, only in its comments or
literals, a compound identifier that no code token of the file uses, that the
bound requirement text names and that no repository source contains is not a
SAFETY case: the row goes to the repair turn with `safety_form_refused`
(event `safety_form_refused`); kept, it ends `test_author_repair_exhausted`.
A row that cannot be checked keeps the SAFETY path (event
`safety_refusal_skipped`). A SAFETY node that names no such identifier keeps
the path above. The round and the summary add `absent_code_attacks` (and
`absent_code_count`) only when a node was proven. A compile probe that hits
the gate's deadline ends the play as an unavailable gate. The DeepSWE recipe
binds the module (`absent_code_protocol`).

A mutation journal encloses repair. Failure restores the workspace only after
writer settlement is proven; unresolved cleanup remains an exact blocking
terminal. The workflow owns attack authoring and execution through language-aware
runners and observation contracts. Models receive source and scoped write
tools; deterministic workflow code owns the verification commands.

A tier whose post-attack final-gate replay is switched on passes Breach an
in-process sink (no command-line flag sets it). After a green final shipping
play the run notes there, and in its summary as `settlement_play_note`, that
play's binding key, classification, return code and test count, and its
writer-free facts: the final status, per round whether the Test Author or the
Defender ran and what they changed, the stripped tests, the admitted but not
observed attacks, and whether a generated test file exists. The note takes no
capture and changes no verdict or restore; a fault leaves no note.

A gate that could not run judged nothing. When a round's pre-fix or post-fix
gate, or the final shipping gate, reports that it produced no evidence (the
`dev_verify` runner's unavailable flag; round gates also: an
exact-observation failure of kind `infrastructure`), the loop ends
`inconclusive_gate_unavailable`: no
Test Author repair turn, Defender recovery turn, or Judge call follows, and
the workspace is restored as for every non-accepted end. The kind is the
runner's own statement, with one exception: a gate command that timed out is
not such a gate. The runner has one window for the command and the observers,
so the `infrastructure` failure that follows the timeout keeps `incomplete`
unless the runner also set its flag, as Tier files the same timeout as a
failed gate. An exact-observation failure of kind `channel` or `configuration`
without that flag keeps `incomplete` too, because the candidate or the
generated test can cause it. One post-fix case is attributed to the Defender:
when the pre-fix gate parsed a complete run and the post-fix gate's own
command did not, a `channel` failure sends the Defender its single recovery
turn with the gate's compiler output, if that turn (shared with the
empty-edit, no-progress, still-failing and new-failure repairs) is still
unspent and budget remains.
Otherwise the round ends `incomplete` as before. After the turn, the round
ends as an observation failure only if its gate still cannot be observed.
A gate that changed source or Git state keeps its
integrity status whether or not it could run.

A captured Corpus diff can be selected with `--diff-hash` instead of a file.
Budget is cumulative across attack/repair/review work. Response-repair bounds
are distinct from semantic adversarial rounds. See [rubric contracts](../../rubrics/README.md).

## Options

`uv run crucible breach --help` reports accepted values, defaults, mutual
exclusions, and the precise invocation scope.

| Option | Purpose |
|---|---|
| `--authority-digest` | Exact sha256:<hex> digest returned by encode_breach_authority(). The workflow rejects a missing pair, byte mismatch, issue mismatch, or uncovered diff path before acquiring a backend. |
| `--authority-file` | Path to a crucible.breach-authority.v2/v3 JSON packet. Parent tiers should produce it with encode_breach_authority() and must also pass --authority-digest. |
| `--backend-config` | Explicit closed routing YAML override; roles and discovery are defined by the workflow. |
| `--backend-limit-deadline-seconds` | Finite positive monotonic deadline for each provider invocation; pair with limit mode. |
| `--backend-limit-mode` | Explicit strict or diagnostic provider-limit admission; pair with the invocation deadline. |
| `--breach-tests` | Path (absolute, or relative to --cwd) for the test author's generated attacks. Default: tests/test_breach.py relative to cwd. For Rust the default is `<package>/tests/breach_round.rs`; a DeepSWE Rust diff over two to four packages gets one such file per touched package. An override names one file and requires a one-package diff. |
| `--breaker-rubric` | Rubric name (under crucible/rubrics/) for the Breaker phase. Default: ``impl_breaker``. SWE-bench dispatch passes ``swebench_impl_breaker`` to get the alternative-interpretation attack-generator specialized for GitHub-issue ambiguity. |
| `--budget-usd` | Cumulative spending limit across all rounds, including attack, repair and review calls. |
| `--build-timeout-s` | Per-round build-phase subprocess timeout in seconds. Default matches _build_verify.DEFAULT_BUILD_TIMEOUT_S (60 min). Forwarded from tier when invoked as a sub-workflow. |
| `--cwd` | Working directory for build/verify subprocesses (default: process cwd). Must be the target repo root for the implementation under test. |
| `--deepswe-metadata-file` | Path to a JSON file holding the per-instance DeepSWE metadata (container_id, logs_dir, task_id, ext_id). When set, breach runs in CONTAINER MODE: the Defender receives only path-confined source/write tools and adapter-native shells are disabled, so it cannot reach the host-side tasks/<id>/tests clone. Each round's _build_verify.build_and_verify runs with gate='dev_verify' + extra_parameters={deepswe_metadata: ...} so the project-native test runner gates the round inside the authoring container — picking up the Defender's freshly-written adversarial tests via the project's own test discovery. |
| `--diagnostic-cost-policy` | Explicit diagnostic-only conservative cost interval policy; results remain non-promotable. |
| `--diff` | Path to a unified diff file to breach-test. |
| `--diff-base-treeish` | Exact full Git object ID against which the diff was captured. Required for an unbound --diff-hash; a standalone --diff path defaults to the current locked HEAD. |
| `--diff-hash` | `sha256:<hex>` corpus key for an existing diff artifact (typically Implementation.diff_ref). |
| `--observation-tier` | Select a tier from the canonical plan for a standalone native diff. Its directives must cover the diff and support the requested observations. A child that carries a scoped authority packet takes its selection from that packet. |
| `--implementer-read-call-limit` | Maximum consecutive source-tool reads per test-author or Defender invocation without a successful write (default: 96). |
| `--issue-text` | Original issue / intent text threaded into the Breaker rubric via the ``{spec_intent}`` placeholder. SWE-bench dispatch fills this from the per-instance ``problem_statement`` so the Breaker can attack alternative interpretations of the issue rather than only the diff. |
| `--judge-rubric` | Rubric name for the Judge phase. Default: ``breach_judge``. |
| `--max-rounds` | Maximum Breaker/Defender/Judge cycles (default: 5). |
| `--max-turns` | Turn limit per model invocation, default 20. Some repair calls have a smaller cap. |
| `--persistence-veto-threshold` | An attack that survives N rounds halts with a reject verdict (default: 3). |
| `--response-retry-budget` | Allow zero to eight response repairs per Breaker, admission, entailment or Judge review. Defaults to eight. All chunks and the reducer share the review's allowance. |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |
| `--swebench-metadata-file` | Path to public SWE-bench authoring metadata (instance_id, repo, version, container_id). Hidden test_patch/FAIL_TO_PASS/PASS_TO_PASS fields are rejected. The Defender receives path-confined edit tools and each round executes project-visible tests in the container. |
| `--verify-timeout-s` | Per-round verification subprocess timeout in seconds (default: 3600). Forwarded from Tier when composed. |

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. Normal Corpus runs retain manifest, saga, summary, result, and outcome
files; events, traces, and domain artifacts are conditional. Source:
[workflows/breach.py](../../workflows/breach.py).

The entailment review's first attempt is judged exactly as before. Only a
retry whose previous reply was refused because an artifact excerpt of a
finding was not verbatim, at a `requirement:<slice_id>:<index>` or
`attack:<attack_id>:oracle` location (its own attack), may cite those two
location kinds by location: the retry prompt says so, and the review then sets
each such excerpt to the exact packet bytes bound to that location for that
attack before every validator runs unchanged. A location enters that catalog
only when the packet shows it once for the attack, the structural record binds
it once, and, for a clause, the authority's active clause at that index is the
shown clause. A malformed, unbound or other attack's location, a location
cited twice in one finding, a repeated finding id, an empty excerpt, a
verbatim quote of other packet text, and an unescaped quote of another oracle
or root clause the packet shows (the catalog carries their decoded text) are
not replaced and are judged as before.
Each replacement in the accepted reply is recorded in the round's
`authority_repairs` as `bound_location_citation_excerpt`, with the location,
the digests of both texts, the authority digest and a digest of the active
clause view; a refused reply records none. The retry budget and exhaustion
are unchanged.

A semantic-inconclusive entailment answer fails the whole round closed, with
one exception. When the entailment review spends every bounded re-ask
(`retries_exhausted`, with no budget, Assay, transport or output-limit ending)
and the last attempt's whole contract-error list is exactly the
semantic-inconclusive clause for points the program itself routed to the
exact-root recheck (`exact_root_recheck_routed`, from an additive,
unsupported or directive-conflict relation), each such point falls back alone
to its recorded filtered relation. It is never admitted or run and never
recorded as not entailed: its record keeps its original relation as the
classification, with `routed_recheck_fallback:
routed_recheck_inconclusive_fallback` and the count of asks in
`entailment_asks`, and `authority_repairs` records
`fall_back_routed_recheck_inconclusive`. The other points' rulings from that
same last attempt pass the unchanged entailment validation over the remaining
points; nothing else is relaxed. The persisted entailment verdict stays the
contract-failure verdict, and no refused finding reaches the Test Author, the
Defender or the Judge. The round record and the breach summary then carry
`routed_recheck_fallback` with `admission_status: partially_admitted` and
`fallback_count`; such a round is never fully attacked, and its points left
unruled were never run. A round where every point falls back or is filtered
ends `no_attacks` as an all-filtered round does, with that marker; the breach
status words are unchanged. Every other inconclusive answer (including one on
a point the authority ruled compatible, or on a point routed because the whole
authority reply was inconclusive), any other contract error, and a structural
error with nothing admitted keep the whole-round fail-closed ending.

When the attack-authority or entailment review ends because its reply was cut
at the output limit again after its one re-ask, the round is skipped as
`round_skipped_authority_inconclusive` with `round_cause: output_limit` and an
error that names the output limit (`finish_reason=length`). That round is not
counted as a transport failure, so the breach ends `inconclusive_authority`
(exit `3`, lifecycle `abandoned`), not `inconclusive_transport_failed`. A
Breaker reply cut again after its re-ask skips the round as
`round_skipped_breaker_inconclusive` with `skip_reason: breaker_inconclusive`,
`round_cause: output_limit` and the same kind of error; the breach ends
`inconclusive_breaker` (exit `3`, lifecycle `abandoned`), not
`inconclusive_transport_failed`. When that cut happens in round 0, nothing is
owed to the phase, no transport re-ask was taken, and the call telemetry
records exactly two attempts whose last assistant message each has a recorded
length of zero (a reply whose visible length cannot be read records no
assistant message, and then no length), the round also carries
`breaker_cut_without_text` (`crucible.breach.breaker-cut-without-text.v1`:
`round 0`, `role impl_breaker`, `calls 2`, `visible_chars [0, 0]`,
`terminal_reason output_length_exhausted`) and its event carries
`visible_chars`. Nothing else about the breach changes; a Tier may then
complete marked not attacked (see [tier.md](tier.md)). No other round records
the key. The event is reachable on every backend that takes the output-limit
re-ask: the OpenAI-compatible backend and the `local` backend built on it.

Policy change: the roles that write files, the Test Author (with its bounded
completion and its repair turn) and the Defender, go on after a reply cut at
the output limit on the OpenAI-compatible backend instead of ending at the
first cut. Before a write the call keeps today's two one-use forced-write
recoveries, and a forced turn cut again after both ends it; after a write, the
third consecutive cut reply without a tool call ends it; over the whole call
the turn limit and the budget checks apply. Every limit ends the call as
`hard_fail_max_turns` (or the budget terminal), an incomplete terminal whose
writes are restored as before. A test file written in a forced turn counts only
when the call then ends normally and passes the round's gates: a runner or
collection error is not attack evidence, gets the one repair turn and then
fails closed. The Breaker, attack-authority, entailment and Judge calls are
unchanged.

### Transport re-ask of the Test Author

A Test Author call (the round's first call, a missing-file completion or a
repair) that ends on a transport failure is asked once more, once per attack
phase, with the same directive and turn limit, on a fresh provider session,
inside the same round: the Breaker is not asked again and the round's
admitted attacks (attacks owed by an earlier tier included) and their rulings
stay as they are. The round's `test_author_attempts` counts the re-ask as one
more attempt. The rule, in words: a
5xx is re-asked once, also a 503 whose detail says that authorization is
unavailable (a server status, not a refusal); so is a transport failure with
no status. Never re-asked: an `unauthorized` error code; a 401 or 403,
structured or in a status form of the failure text (`unexpected status`,
`http_status=`, `status`, `error code:`); a message that begins with the name
of a terminal exception class of the backends; the session backends' sign-in
messages and an API error whose category was not confirmed; a content-policy
rejection; cancellation and interruption; an indeterminate tool mutation;
budget and turn limits; a forbidden delegation; a terminal `BLOCKED` or
incomplete completion report; a missing or unreadable error. The backends
are unchanged: they do not retry such a failure themselves, and no booking is
added. A call of the OpenAI-compatible backend that ended because its 429
wait allowance was spent ends on a transport failure with status 429 and, when
nothing else of the call is unknown, complete usage (see
[BENCHMARKS](../BENCHMARKS.md)); it is re-asked once with the cause
`http_status:429`.

The re-ask is made only when the failed call's usage is complete and the run
has no accounting debt (otherwise the phase ends `incomplete_accounting` as
before); when the call wrote no file outside its scope and its local writes
were restored to the call's own baseline by its checkpoint (for the round's
first call that baseline is the round's start; for a completion or repair it
keeps the tests written before it); and when the remaining budget is
unlimited or at least the failed call's booked cost, and, under a
development budget ledger, the ledger's dispatch preview for the route is
positive and at least that cost. Otherwise the phase ends exactly as before.
Both calls are booked by the existing rules. The round's transport flag,
saved before the failed call, is restored only when the re-ask did not fail
on transport; a second transport failure ends the round `incomplete` and the
breach `inconclusive_transport_failed`, as before.

The round records the re-ask as `transport_reask`
(`crucible.breach.transport-reask.v1`: `round`, `role`, `reask_count`,
`failed_slice_id`, `failed_implementation_ref` (the failed call's persisted
record, also listed in `implementation_refs`), `failed_classification`,
`failed_cost_usd`, `cause` (`http_status:NNN`, `message_status:NNN` or
`no_status`), `restored_paths`, then `reask_classification`,
`reask_transport_failed` and `reask_completed`). `reask_completed` is true
only when the re-ask ended in no incomplete terminal class with a clear
completion report: only such a result is "rescued by one re-ask". The summary
adds `transport_reask_count` and `transport_reasks`; the events add
`transport_reask` before the call and `transport_reask_result` after it. A
phase without a re-ask writes none of these keys or events. The summaries of
`concurrent_spec_change` and of a workspace mismatch at the end, which carry
no `rounds`, carry no re-ask keys either; the re-ask then shows in the events
only. Tier copies the rounds into `phase_3_breach.rounds`, and the DeepSWE
task summary and lifecycle row carry the re-asks (see
[deepswe](deepswe.md)).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Breaker found no attacks, or Judge emitted `decision=pass` and every required attack had a named, passing post-fix observation or was admitted, not observed (a typed `SAFETY:` skip in both phases, recorded and stripped; see above); in either case the final shipping build+verify also passed. |
| `1` | `revise` remained at max rounds, the persistence-veto threshold was reached, or cumulative budget was exhausted; workspace restored. |
| `2` | Judge emitted `decision=reject`, or setup/authority/runner preflight failed before a complete adversarial result; workspace restored when a transaction had begun. |
| `3` | Breaker/Judge emitted `inconclusive`, a required post-fix observation was missing/errored, a schema/transport failure prevented adjudication, a positively quiesced mutation terminal prevented adjudication, a round gate or the final shipping build+verify could not run (`inconclusive_gate_unavailable`), the final shipping build+verify did not pass (`inconclusive_post_strip_verify`), or setup never produced a complete review; workspace restored. Unresolved cleanup raises the exact mutation terminal instead of returning a code. |
