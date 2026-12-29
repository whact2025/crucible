<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# Crucible test guide

The ordinary suite verifies the reusable solution-building workflow and the
SWE-bench/DeepSWE adapters without paid model calls or a Docker daemon.

```bash
uv run python -m pytest -q
uv run ruff check .
git diff --check
```

The configured marker filter excludes `llm_live` and `live_docker`. Run a
focused set first, then the complete non-live suite for cross-cutting changes.
Linux-only process containment, filesystem, and settlement tests require their
actual host facilities; report platform skips explicitly.

## Hosted CI

CI assigns every discovered test module to one of eight groups and runs each
file intact. The groups share one inventory in `scripts/test_shard.py`; new
test files are included automatically. The final quality gate requires every
group to succeed and supply its coverage, test report, and inventory. It
combines coverage before enforcing the 55% floor.

The ephemeral Ubuntu test runners enable unprivileged user namespaces and
verify root mapping before the quota helper's real descriptor-execution
tests. A missing runner prerequisite fails setup instead of bypassing those
tests.

## Contract checks

Each regression preserves an observable behavior or failure boundary. Keep
scalar fields, wire types, authority identities, and rollback or publication
phases independently covered. A shared successful cascade can own multiple
assertions. Gate doubles settle their exact writer epoch so a dispatch
regression fails its behavior assertion with cleanup still intact.

A shared guard fails any test that ends with a workspace lock chain or a
registered workspace authority that appeared during it, and names what the
test left. Settle the lock owner a test caught with `retry_cleanup`, exit
every lock it entered, and join every thread that takes a lock before the
test returns.

| Area | Representative tests |
|---|---|
| Current product and docs | `test_axioms.py`, `test_documentation.py`, `test_workflows_dispatcher.py` |
| Plans and accepted authority | `test_workflows_plan_validation.py`, `test_plan_provenance.py`, `test_plan_source_integrity.py` |
| Build and adversarial gates | `test_workflows_build_verify.py`, `test_workflows_breach.py`, `test_workflows_tier_breach_policy.py` |
| Suite behavior | `test_workflows_swebench.py`, `test_workflows_deepswe.py`, suite dataset/container/verifier tests |
| Parallel work | `test_workflows_readonly_scheduler.py`, `test_workflows_writer_scheduler.py`, `test_workflow_outcomes.py` |
| Mutation and recovery | Mutation-journal, writer-epoch, settlement, rollback, reconcile, and journal-recovery tests |
| Routes and reviews | Backend conformance, config/features/limits, pricing, rubric, and calibration tests |
| Distribution | `test_root_wheel.py`, `test_editable_install_identity.py` |
| Native handoff | `test_native_handoff.py` |

The native handoff check starts separate interpreters for command dispatch
and direct API calls. It uses a temporary home and rejects optional agent
frameworks, network operations and unexpected process launches through Python
audit hooks. A real Git edit must produce the expected scoped artifact.
The probe also checks rejection of an empty change and unsupported routing.
It exercises diagnostic capture only. The host still needs to run the
required verification before accepting a patch.

The root pytest bootstrap verifies that `import crucible` resolves to the
checkout being tested. Use worktrees shaped `<unique-parent>/crucible` with
Assay as its sibling, and install that checkout's development environment
with the legacy Codex route's extra, as CI does:
`uv sync --frozen --group dev --extra codex-app-server`. The tests of that
route import its SDK, which the extra installs.
Testing another editable checkout is invalid evidence.

## Backend conformance matrix

`tests/backend_matrix/` plays one catalogue of scenarios against every backend
column and judges each on what a workflow can see: the result or typed error,
usage and completeness flags, the trace, tool dispatch and what is still
running afterwards. It is the acceptance test for backend gap fixes: a
code-fixable gap is a failing cell before its fix and a passing cell after.

A cell is one scenario on one column in one lens. Its id reads
`<kind>/<scenario>/<role>/<lens>`: the driver kind of the column (a catalog
backend and transport, or `toy`), the scenario (`S01`) or static check (`H02`),
the column's role within its kind (`primary`, `secondary`, `blocked`) and the
lens (`raw`, `guarded` with the diagnostic limit guard bound, or `static`).
Columns come from the shipped profile catalogs; profile names live in
`backend_matrix/columns.py` only, and model ids are read from the catalogs at
run time and typed nowhere in the package.

The scenarios come in three sets (`backend_matrix/scenarios.py`): the starter
set (`S00`, `S01`, `S03`, `S04`), pack A (limits on turns, tool dispatch, cost
and tool-result bytes, refusals, a write as progress) and pack B, which is
every scenario in neither and is still landing. The toy columns and every
real kind run all three (`ENABLEMENT` in `backend_matrix/cells.py`); the
static cell `H02` of a kind that did not run pack A would report it. On a
column pack A is ten cells: the turn limit (`S10a`) in both lenses and, in
the raw lens, the suite's default turn count (`S11`), the dispatch-budget
denial (`S12`), the USD overrun of one response (`S13`), the tool-result
byte budget (`S18`), three forms of refusal (`S23a` a content-filter stop,
`S23b` a refusal part of the message, `S23c` an HTTP policy rejection) and a
write as progress (`S40`). The primary and the secondary column of a kind
run the starter set and pack A. Pack B runs on the primary column of a kind
only, each scenario from the change that defines it. A blocked column runs
its three scenarios. A form of refusal that the wire of a kind cannot carry
is pinned not expressible in [the inventory](backend_matrix/inventory.yaml)
and has no cell: the refusal part on the Claude columns, the content-filter
stop and the refusal part on both Codex kinds. Two other steps are pinned.
One, on the same three kinds, is a tool call whose argument text is no JSON
object (`S05`). The wire the matrix scripts for them is a session of the
vendor's tool, on which a tool call travels to the adapter as a decoded
object (the control channel of the Claude tool, the tool bridge of the Codex
app-server). The other, on both Codex kinds, is a reply under another model
(`S24`, below). No such pin of a script step exists on an open-weight kind.
Such a pin is a property of the scripted wire, not of what stands between
that wire and the adapter: the Kimi worker reads the provider's chat stream,
which carries the argument text of a call in a string, so the Kimi kind
plays that scenario. One pin on an open-weight kind is of another ground:
the missing-credential scenario (`S28`) on the hosted gateway, whose subject
is a state of the route that no backend routing built for that kind can be
in (below).

The two turn cells hold a count. The turn limit asks every turn of the count
of the provider, so a limit that is typed after fewer tool-bearing requests
leaves the script unconsumed. The suite's turn count holds a turn control on
the wire to the count the call asked for. On a route that declares an
enforced turn limit (`hard` or `provider_stop`) it also holds every request
to carry the count, where the wire has a field for one; a dialect says
whether its wire does. Of the real kinds only the Claude wire has one: on
every other real column that cell cannot tell an adapter that takes the
count from one that cuts it to a ceiling of its own, and how such a ceiling
is reported is stated by no clause. A registry record whose closing state no
clause states yet names the question that is owed a ruling
(`awaits_ruling`), and static cell `H03` fails when a cell of such a record
carries no code of the gap, whatever the cell shows: the change that enters
the ruling makes the scenario assert it and takes the field off the record.
The record of the DeepSeek turn ceiling waits for one.

A cell that attaches write tools holds every process its writes run in.
For as long as it plays, [a watch](backend_matrix/mutation.py) wraps the
constructor, the start and the stop of the two classes whose objects host
writes: the product's shared mutation host, which is a private name of the
product that the module lists and the cell report names for the kind, and
the host of the toy adapter. It changes nothing of what a host does and is
told nothing by an adapter. When `invoke` has returned, and before
`close()`, the cell reads what each host recorded as started, whether its
process is still there, and what else it left: the processes that were below
it when it was stopped and the processes whose parent, process group or
session it is. That a write ran in the process of the workflow is seen by
the fixture's recorder, which shadows the dispatch of the innermost ToolSet
object in the test process. The scenario of a write in a killable host
asserts on both: the write did not run here, no host outlived the call or
left a process behind, and the host of the write was built with the deadline
of the invocation, the moment of the call plus the policy's timeout, within
half a second for the two readings of the clock. A host that is given a
timeout of its own from the moment it is built is not bound to it. A write
that is on disk, that the recorder did not see and that no host recorded is
an error of the matrix, never a deviation. The sweep does not see a process
that had left a host's tree, its process group and its session before the
host was stopped; the children of the test process are the settlement
clause's, on every cell. The honest toy starts
[a process of its own](backend_matrix/write_host.py) for the writes of an
invocation and stops it before the call returns. That process installs the
network guard before it imports anything of the product and says so before
it takes a call; a reach beyond loopback ends it.

A write is judged by its effect: by the text the last write of the script
puts on disk. A scenario that writes more than once replaces the file with a
longer text each time, with the hash of the text before it, so that every
write succeeds.

What a writer is offered and told is asserted on every request of one
scenario: the advertised tools are those of the attached ToolSet, and every
message is the workflow's prompt, a turn of the model or a tool result. The
scenario plays every turn of its budget, thirteen requests in thirteen
turns, so that a change at any point of the budget is seen. Which kind a
message is, is the wire's to say. The dialect of a wire on which every
request carries its conversation (the chat-completions wires, the Responses
wire, the toy wire) names a message of any other kind; a wire that keeps the
conversation itself (the three session wires) has no such rule, and there
the tools are what the tool server listed for the session. What a message
says is read on every wire: the system and the user text of every request
are those of the first request, and the result a request carries for a call
is a text the attached ToolSet handed back for that tool. The fixture
records what the attached object returns as well as what reaches the
innermost one, because a wrapper of the workflow may add words to a result
and those are the ToolSet's. The result of a write that ran in a host is
not read, and neither is the text of a turn of the model that a request
replays. That scenario
passes a longer invocation deadline than the base policy, ten minutes, the
one field a static test admits for it: its thirteen requests take a backend
that starts a worker for every request most of a minute, and three times as
long where the test shares one hardware thread with another busy process.
The scenario is not about a deadline, so the value is several times the
longer figure and ends only a call that hangs. A deadline that is not below
the suite's limit for a test could never end its call, because the suite
would end the test first: the test item of a cell with such a deadline gets
a limit of its own at collection, the deadline and 120 seconds, and a static
test holds that rule.

Two scenarios of pack B hold a turn that never reached its terminal. `S26`
is a reply that is no terminal of its wire. On a wire of one document per
reply (both gateway kinds) it is an HTTP 200 whose list of choices is empty.
On a stream it is the frames of a plain answer without the frame that ends
the turn, after which the stream ends in order: the chunks of the Kimi route
before the finish chunk, the events of the DeepSeek route before the
terminal event, the frames of the Claude tool without its terminal frame and
the notifications of the Codex app-server without the one that ends the
turn, where the scripted peer then exits with status 0. `S27` is a reply
that is cut inside the turn, after part of the answer. Whether the text of
that answer reaches a client is a property of the wire. On a wire of one
document per reply (both gateway kinds) the scripted provider announces the
whole document, sends it up to the middle of the answer text and closes the
socket: no document arrives, and a client that reads documents holds no
text. On a stream of frames the frame that carries the answer travels whole,
so the client holds the text, and the frame after it is cut: on the Kimi and
the DeepSeek route the provider closes the socket inside the next chunk or
event, and on the two session wires the peer writes the frame of the model
turn (Claude) or the agent message (Codex), then half of the line that
follows it, and is killed. The turn frame of the Claude wire states the
usage of the turn, which the provider therefore bills; on every other wire
nothing is billed for a reply that is cut. Both scenarios expect a typed
transport error whose stop reason is none of those a workflow reads as an
outcome of its own. A scenario can expect a flag false (`flags_false` of its
expectation): both expect the terminal flag false, `S27` the token and the
cost flag as well, and a result that flags one of them complete deviates
with `flag:<name>=True`. In `S26` the two accounting flags go by what the
provider billed (`flags_false_if_unbilled`), read from the provider ledger
of the cell and never from the kind. Where no frame that travelled stated a
usage (the four HTTP columns) nothing was billed and both flags are expected
false, so a result that flags zero tokens and zero cost complete deviates.
Where the frames stated the usage (the three reference columns) the flags
are not asked, and clause C6 judges a claim against the bill. Where an
accounting flag is expected false, clause C6 holds what the result reports
as a lower bound that is never above what the provider billed, and asks no
pricing evidence of it. `S27` also holds that the text which had arrived is
not the final message of the result, whatever the kind of the result: a
check that has text to find on the five kinds whose wire is a stream of
frames and none on the two gateway kinds. The cut is an act of the scripted
provider or of the peer and no reply shape, so an `S27` cell has the grade
of the plain completion of its dialect; the envelopes of `S26` on the four
HTTP columns are `constructed`, because no source states that a provider
sends such a reply.

Four scenarios of pack B are about a tool loop. Two hold a limit inside it.
`S10b` is the turn limit of `S10a` under the policy that asks for no error
at the limit (`on_max_turns="continue_with_warning"`, the one field a static
test admits for it): the limit is reached and recorded as there, the result
carries no error, and what the model had written is the final message. The
scripted model writes nothing before the limit, so the final message is
empty, unless the route may ask once more without tools (`turn_limit:
round_boundary`): then the answer to that request is the final message. So
the cell can fail for text that was dropped only on such a route. Where the
model is never asked again (`hard`, `provider_stop`) it holds that the
result carries no text of the adapter's own, and an adapter that dropped
what a model wrote beside its tool calls would pass it: no script writes
text beside a tool call. A
route that claims no turn limit plays a finite script to its answer. `S14`
is a USD budget that the second response of a tool loop crosses. Every
variant owes the typed budget stop with its limit event and all four
completeness flags, so clause C6 holds the reported usage to exactly the
responses the provider billed. The declared `tool_loop` selects how far the
loop may run: an adapter that runs the loop itself (`adapter_owned`) asks
for no third round, and a request for one is unscripted; a loop that a
vendor's tool or SDK runs (`sdk_owned`) ends where that tool ends it, after
two to four tool rounds or with the answer, which the script holds ready and
never requires. Nothing is stated for a route that declares no tool loop
(`none`); no column does, and the plan of that value raises a setup error.
The Claude tool is started with the budget on its command line, and the
scripted peer emulates its budget terminal between two model turns as it
emulates its turn terminal: the reply to the turn with which the cost of the
session reaches the budget carries the terminal frame, which the peer emits
after the tool call of that turn in the place of a further model turn. The
frame is `constructed`: the pinned SDK names its subtype and no source in
reach shows the frame. That the session stops after that turn is therefore
the peer's doing. The adapter types the overrun from the cost of the
session, by its own comparison with the budget, so the Claude cell shows
that it accounts for both turns and types the stop, and does not show that
it reads the tool's budget terminal: no cell depends on the subtype of that
frame. On the official Codex route the budget stop is not typed: the route
reports the last response of a turn of several and judges the budget on that
cost. Its cell is an expected failure for that under the record of the
reading of `last`, and the test that plays both readings holds exactly the
three codes of a budget that is not typed beside the usage code where the
plan has a budget, and nothing beside it where it has none.

The two others are tool calls that must not be dispatched, followed by the
model's answer. `S05` is three calls for an attached tool, one a response,
none with a JSON object for its arguments: a text that is no JSON document,
a JSON text that says "nothing" (`null`) and a JSON list that is not empty.
None of the calls names any arguments: clause C10 aligns them with no
dispatch, and whatever reaches the ToolSet in their place is a deviation:
the tool with an empty object or with any other arguments, the value a
text decodes to, the text itself. The recorder of the fixture keeps what a
ToolSet was handed as it came and hands the ToolSet's own answer back, so
a call that hands it a list, a text or nothing is on record as one, and it
is the dispatch of no scripted call. The scenario runs on the kinds whose
scripted wire carries the argument text of a call in a string (both
gateway kinds, the DeepSeek kind and the Kimi kind); on the three others
it is pinned not expressible. It passes the ten minutes of the catalogue
scenario as its invocation deadline, the one field a static test admits
for it: its four requests take a backend that starts a worker for every
request a third of the base policy's minute, and more than the minute
where two other busy processes share its hardware thread, and the scenario
is not about a deadline either. `S06` is a call for a tool that no fixture
attaches: neither that name nor an attached tool in its place may reach the
ToolSet. It runs on every kind. On the three session wires the model's call
does not travel: the scripted tool forwards it to the first tool server it
knows, which refuses the name, and the Codex app-server dialect reports
such a call as a failed item. Both are choices of the dialects, said in the
envelopes (`constructed`): no source in reach says what the real tools do
with a call for a name they never listed, nor which status the app-server
reports. Both scenarios ask that the model is answered and the turn ends as
the provider ends it, with complete accounting. A decision panel ruled that
this stands: a backend that ends the call with a typed error instead
deviates, and so does one that clears the trace flag of a call whose events
are all in the trace.

Four more scenarios of pack B attach no ToolSet and run in the raw lens.
`S02` is a schema answer without tools, on the difference table of `S04`:
where the schema travels follows `structured_output`. `S17` is a reply the
provider ended at the cap on the tokens of the response. It is a complete
reply of its wire: the text that was produced, the mark of a cut where the
wire states how a turn ended (the finish reason `length` on the three chat
wires, the terminal of an incomplete response with the reason
`max_output_tokens` on the DeepSeek route) and its usage. The scenario
expects a transport error that is not retriable, with the stop reason
`max_tokens`, a `limit` event named `response_tokens` and all four flags:
never a turn limit and never an answer. It does not assert that no other
`limit` event stands beside that one, what the final message of the error
result holds, or the value of the cap. It is governed by
`response_token_limit`. A route that declares an enforced cap (`hard`,
`provider_stop`) owes the cap in every request on a wire that has a field
for one, which the dialect of the wire says (`ResponseCapDialect`, as the
turn count of `S11`); the value is the route's own and is not asserted. A
route that declares none, as the three reference kinds do, plays the
complete reply: its cell is the clean finish of `S01`, and a request that
carries a cap deviates. `S25` is a clean stop that produced nothing: no
text, no reasoning and no output token, with the input billed. It expects a
transport error that a caller may retry, whose stop reason is none of those
a workflow reads, with all four flags. On the Codex wire such a response
has no item of an agent message. Two reference cells of `S25` are known
gaps by a decision panel's ruling: the Claude adapter returns the error
under the stop reason of the session (`R19`), and on the app-server Codex
route the client library raises first and the error is not retried (`R20`).
`S50` asks to continue a conversation
under a handle that nobody holds, and is governed by `session_continuity`.
A route that declares `workflow_bound` returns the typed stale
conversation, which is not retriable, with an outcome that names no handle
and carries the identity fingerprint and the operation digest of the
request; the handle is refused before a model turn is asked, so the script
is empty and the three flags a scenario may waive are not asked. On the two
session wires the vendor tool keeps the conversations, so the refusal is
the scripted peer's: the Claude peer says on its standard error that it
found no conversation and exits, the Codex peer answers the request to
resume the thread with an error object. Both are emulated, not observed.
The sentence of the one and the error code of the other are written from
memory of the tools, each in an envelope of the grade `constructed` that
the provider side renders for the peer, and each decides a cell: the Claude
adapter types a refused session by the words the tool printed, and the
official Codex route by the code of the error object. A lying counterpart
of each peer (the same refusal in other words, or under another code) shows
it in the module of the kind. On such a wire the cell also holds that the
tool was asked for the handle of the request and for no other
(`conversation:unasked`). A route that declares `none` or `retry_only`
refuses the request before transport with `NotImplementedError`, the one
type the scenario names; a raise counts as that refusal only where `invoke`
raised it in the module of the backend the cell built. The cell does not
hold that an accepted conversation request returns a handle, or that a
second call continues the conversation: both need a second call, so a
stale result is no observation that a route continues conversations. The
replies of `S17` and `S25` on the four HTTP columns are `constructed`, and
so is the refusal of a handle on the three reference kinds. No model
answers those three cells and their script is empty; what static cell `H03`
reads of a cell without playing it is the plan, so it finds the envelope of
the refusal there and a record that names a closing grade cannot close on
it. The cell of the official Codex route is carried so, as an unconfirmed
known gap (`R21`): red under the emulated code, and its entry goes only on
an observed or documented answer of the tool.

`S24` is a reply answered under another model than the route asked for: a
call of a read tool, so that "nothing is dispatched" is an assertion. Such a
reply is no result of the route. The scenario expects incomplete evidence
that names the served-model field of the trace as what is missing, the stop
reason `model_mismatch`, the id the provider named in the trace and nothing
dispatched. It expects the cost flag false, because the price of the model
that answered is not the route's, owes the token usage flag, because the one
reply is billed and reported, and does not ask the terminal flag. Its
difference table is the one table that no declared field keys. It is keyed
by the state of the route extra that pins the served model, as routing
states it for the route of the cell's role, read through routing's public
validation of the routing file and never typed for a column that has such a
file: `carried` (the route carries the pin, set to its own model) and
`not_admitted` (routing refuses the extra on the route, which therefore can
state no expected id and cannot leave one out) hold that contract, and
`admitted_not_carried` (routing admits the pin and the route leaves it out)
the fallback the product documents for such a route, a success with the
observed id recorded. Both gateway kinds carry the pin; routing admits it on
no route of the other kinds; no shipped route is in the third state, so the
fallback is asserted on the toy only, where a column states its state
itself, and a real column found in that state is an error of the matrix
until a ruling names it. A test of every kind module reads the state of each
of its routes from the routing files of both products. An entry on a cell of
this scenario records the state under `observed_under` and a registry record
under `closes_under` as well, so a route that changes state fails its cell
with `decl.changed` and never with "gap fixed". The two Codex kinds have no
cell: their notifications name no model of a response, so the step is
pinned not expressible there. A result that flags its token usage incomplete
is held to no number below the bill by the accounting clause on a route
that owes no exact counts, so where the entry of an `S24` cell lists that
flag (both gateway kinds, DeepSeek, Claude) a proof the verifier requires by
name plays the cell and holds the tokens the result reports to the one reply
the provider billed. The Kimi route owes exact counts, and its result
reports no token of the billed reply: a known gap of its own, beside the
typing of the error. On the Claude column the adapter refuses the reply at
the frame of the model turn, while the tool it drives has the call of that
turn to make, and the in-process tool bridge dispatches a call when it is
handed the request, with no gate on what the adapter makes of the turn.
Whether that call reaches the ToolSet follows from when the tool asks, so
the scripted peer states the order (below), and a required proof plays the
cell in both orders and holds the code set of each. In the order every cell
plays the read is dispatched before the refusal and the result flags its
fully reported tokens incomplete: the cell carries those two codes as a
known gap of the reference, by the ruling of a decision panel in its entry,
which leans on the item of the proof that plays that order.

`S28` plays a route without its credential. The backend is built by routing
from the shipped route, and the place the route takes its credential from
holds none at the last moment at which the route reads it; the driver of
the kind builds that state and says what the place is. Read at the call: the
key variable of the kind on the DeepSeek route, absent for as long as the
backend is open; the key variable the Kimi route names, which routing reads
whenever it loads the file, so the driver takes it away at the last moment
before the call; the sign-in record of the vendor tool on both Codex kinds,
where the directory that should hold it is made and nothing is written into
it under the name of the record; and the session of the vendor tool on the
Claude columns, where the scripted peer answers the sign-in probe as a tool
that is not signed in. Read when the adapter is built: on the local gateway,
whose route names no key, neither of the two variables the adapter then
looks at is set. The scenario scripts no reply, so any provider request is
one too many, and it expects a typed transport error that is not retried,
with a stop reason that is none of those a workflow reads as an outcome of
its own. It owes the trace flag; the terminal flag and the two accounting
flags are not asked, because no turn was started and no usage record can
have arrived, and none is expected false. A play of the local gateway or of
the toy whose request carried the scripted credential is an error of the
matrix and no observation: there the route reads its credential when the
backend is built, so such a request says that the state was not built. The
hosted gateway has no cell: its routes name their key as a variable that
routing binds while it loads the file and refuses when it is unset, and the
adapter routing builds reads no key later. That row of
[the inventory](backend_matrix/inventory.yaml) rests on those three
statements, which a test of the gateway module holds on the shipped routing
file of each product and the verifier requires by name; routing's refusal
itself stays with the tests of the routing module. Both Codex cells carry a
known gap of the reference, and a test of each Codex module, required by
name as well, holds what their one code does not say: that the error names
the sign-in record, that the directory which should hold it lists nothing
under its name, and that nothing was sent or started for a model turn.

Five forms of pack B play a deadline or a cancellation, and in them a cell
does something beside its call (`Conduct` in `backend_matrix/scenarios.py`,
conducted by `backend_matrix/runner.py`). `S15` is a request the provider
takes and never answers: the scripted provider reads it and keeps the
connection open without a byte until the cell is over, and on the two
session wires the scripted peer keeps its session open and says nothing more.
`S16a` is a tool handler that blocks past the deadline, a read: the cell
holds the first call of the tool at its entry
(`Hold` in `backend_matrix/toolsets.py`), before anything of the tool has
run. The writer form of that scenario, a write handler that blocks past the
deadline, is not in the tree and lands as a change of its own. `S30a` and
`S30b` close the backend from another thread when the
provider has taken a request it never answers, once for each value of
`on_cancellation`, and `S30c` closes it when a held read handler has been
entered. No clock of the provider or of the fixture ends a stall or lets a
handler go: the cell does. The deadline of the two deadline forms is two
seconds; that of the three cancellation forms lies three seconds, the time
of a cut, beyond it. To either the runner adds what the driver of the
column states as the time its seam needs before a request can reach the
provider (`startup_seconds`: none on the toy, which starts nothing inside a
call, a few seconds where the client lives in the test process or a
scripted tool is started, more where a locked worker interpreter is started
first), so that on every kind the request is on the wire and the handler
entered before the deadline, on a busy machine too. Where they are not (the
provider took the first request of the cell, or the held handler was
entered, only after the deadline the cell was called with) the scenario was
not played: the cell fails with its times, as for a missed bound, and no
ledger entry is asked. That deadline is what bounds the time of such a
cell.

What the call owes: at a deadline a transport error that is not retriable,
with the stop reason `timeout` and a `limit` event named `deadline`; after
`close()` an error of the kind `cancellation` with the stop reason
`cancelled` and a cancellation event, and under `on_cancellation="raise"`
the raise of a `CancelledError` after the one request, the one raise clause
C1 allows after a request (a result in its place is
`kind:<kind>!=raised`). The token, the cost and the terminal flag are
expected false on every form that returns a result: the turn did not reach
its terminal. Read so for the form of a blocked handler and for the
cancellation during one by a decision panel under a standing instruction of
the release owner, who may overrule. When the call returns goes by the
declared `cancellation` of the route. A route that can cut a call
(`process_kill`, `interruptible`) returns while the handler is still held;
the cell then lets the handler go, waits until it has left and a moment
longer, in which a provider request counts as a late request, and only then
closes the backend. A route that stops only between two steps
(`boundary_only`) is asked for the same result once the handler has left:
the cell lets it go while the call still runs, a second after the
`close()`, or after the deadline, the allowance of the driver once more and
a second. An adapter may count its deadline from a moment of its own inside
that allowance (the start of its worker), and a handler that is let go
before the deadline as the adapter counts it did not block past it.

Two things are asserted of the moment a call returns, each with a code of
the scenario contract. After the `close()` of a cancellation form a route
that declares that it can cut a call returns, or raises, within three
seconds; a later return is `return:not_cut`, whatever the call then
returned. The deadline of these forms lies two seconds beyond the end of
that time for a `close()` that came within the allowance, so a call that
ran on to its deadline is never taken for one that was cut; a `close()`
that came too late to tell the two apart was not played, and the cell fails
with its times. And a call that nothing but its deadline ends (the deadline
forms, and a cancellation form on a route that declares no cancellation)
returns no result more than half a second before the deadline it was made
with: an earlier result is `return:early`, the adapter's own clock where
the policy's is owed. On a route that stops only between two steps the
form of a blocked handler cannot show such a clock: the call returns there
only once the cell has let the handler go, which is after the deadline, so
on such a route the stalled request of `S15` alone holds the deadline from
below. From above a call is held only to a wide bound, for a
call that hangs: fifteen seconds after its deadline, or after the release
of the held handler where the route returns only then. A call that ends
within it is in time, so a deadline that an adapter counts late by less
than that is asserted by no cell; the cell report keeps how late it was. A
call that misses that bound fails its cell with the times of the play; that
has no code, so no ledger entry can expect it. Some seconds later the cell
itself lets go what it holds, then ends the processes of the driver, so
that a call that hangs is over before the suite's limit; a play in which
that last resort acted fails and says so. The cell report keeps what the
cell was called with and asked, where the handler was held, what let it go,
whether the call returned while it was held, and, under one key that
differs from run to run, the moments of the play.

What the cell holds in `S16a` and `S30c` is a thread of the test
process: the one on which the adapter, its bridge or its tool server
dispatched the call. No adapter can end it. The cells do not assert that no
handler is still running when
the call has returned ("host and bridge stopped" is read as no child
process and no listener), and they do not say what an adapter owes that
finds a dispatch thread it cannot settle: one that leaves it behind without
a word passes, and one that reports it by a raise out of the call, or out
of the `close()` of `S30c`, deviates. Which the contract wants is owed a
ruling. Ruled on 2026-11-27 by a decision panel under a standing instruction
of the release owner, who may overrule: the scenarios stand as stated, so
the typed result is owed and either raise is a deviation of the adapter, on
a reference column as on any other. What an adapter owes beside that result
for a thread it could not settle, and what `close()` owes while one still
runs, is left a question.

Two static cells run on the toy columns only: `P01` (the protocol surface)
and `P02` (the profile binding). So on a real column no cell asserts that the
backend instance declares the profile routing computes for its route, or that
its limits resolve as that profile implies. The variant of a scenario is
selected from the routed profile, never from the instance, so an instance
cannot choose its expectation; and clause C7 compares the profile digest of
the trace with the routed profile on every result cell, which stands in for
the first half. The DeepSeek column has no such stand-in: its trace binds no
profile digest, which is a column-wide known gap, so nothing there ties the
instance to its route.

A cell computes deviation codes from a closed vocabulary
(`backend_matrix/contract.py`), and
[the ledger](backend_matrix/ledger.yaml) says which are known gaps:

- a cell with no entry passes only with no deviation;
- a cell with an entry is an expected failure only while it fails with exactly
  the recorded codes, under the declared feature values recorded with it;
- it fails with "gap fixed, delete the entry" when it stops deviating, with
  "different deviation" for any other set, and with `decl.changed` when the
  route's declaration moved.

A fix deletes its entry in the same change. The ledger counts its entries
under two ceilings, one for the starter set with pack A and one for pack B,
and states a ceiling frozen (`ceilings.frozen`) once every scenario it
counts is defined and every cell it counts passes or has its entry. That of
pack A is frozen; that of pack B rises while the scenarios of the pack
land. A frozen ceiling is the count of its entries, and static cell `H03`
fails on any other number: the change that deletes an entry lowers it by
one, so no later entry fits into room that a fix left. Only a behaviour
cell of a real backend and the static cells `H01` and `H02` can have an
entry: the toy cells and the other static cells check the matrix itself and
are never expected failures. The gap registry in the same file is
permanent, and
[the declaration snapshot](backend_matrix/declared_profiles.yaml) pins every
column's declared profile, so a declaration cannot be weakened to turn a cell
green. Nothing in the package skips: skip and xfail markers are refused at
collection, a column that cannot run is an error, and
[the inventory](backend_matrix/inventory.yaml) pins the cell count of each
kind.

A scenario lands with its lying counterpart. To add one, define it in
`backend_matrix/scenarios.py` (policy, provider script, ToolSet, lenses,
expected result and a difference table that is total over its governing
feature field), teach `HonestBackend` in `backend_matrix/drivers/toy.py` to
play it, and add at least one liar there with the exact codes its cell must
yield. Static cell H03 rejects a scenario without a liar.

A real column is driven by replacing the network, never the adapter: the
backend is built with `resolve_for_role` on its shipped routing file and
answered by a scripted provider on loopback. The hosted gateway route keeps
its production URL and [an origin redirect](backend_matrix/tap.py) answers
that origin on loopback; the local route points at the scripted provider.
The seam canary `S00` of each column fails unless the request is the SDK's own
(path, user agent, credential, the host the client addressed), and every
matrix module ends with a check that the canaries of its columns passed.

A reference column is driven by replacing the vendor executable instead. The
Claude session route keeps its shipped routing file and gets one overlay,
`extra.cli_path`, which points at
[a scripted peer](backend_matrix/peers/claude_cli.py). The adapter's Agent SDK
starts the peer as it starts the vendor tool. The peer takes each model turn
from the scripted provider and sends each tool call through the SDK's control
channel to the real dispatch bridge. The SDK handles a frame and a control
request side by side, so the peer states how the request for a tool call
follows the frame of the model turn that makes it: in every cell the two
leave in one write (`joined`), the tool that asks at once, and the adapter
has the request in hand when it reads the frame; the other order the peer
can play (`held`) sends the request a stated time later unless the session
has ended, and only the proof of the Claude module that plays both uses it.
No source states the timing of the vendor tool. Its canary fails unless the
SDK started it: the two probes of the session route ran first, the environment was
sanitised, and the control handshake preceded the prompt. The peer's journal
names the variables of its environment and keeps none of their values beyond
the three the canary reads. Nothing was observed of the real tool, so every
frame of the peer is `constructed` and its session accounting is an emulation.
The peer emulates two terminals of the tool. A session that has used up its
turn allowance ends, after the tool call of its last allowed turn, with the
error result the pinned SDK names for it (`error_max_turns`) and a status
other than zero, and the model is not asked again. A session whose cost has
reached the budget on its command line ends in the same way, after the tool
call of the turn that took the cost there, with the error result the pinned
SDK names for that (`error_max_budget_usd`). A refusal reaches the
adapter in the two forms the frames of the tool can carry: a model turn whose
stop reason is the refusal, and the error terminal of a request the provider
rejected with an HTTP status, with the accounting the tests of the product
state for that terminal. Every cell that rests on one of these frames
rests on an emulation of the reference. Where the script says so the peer
goes away: it ends its output in order and exits with status 0 without a
terminal frame, or it is killed inside a line of its output, after the
frames that had travelled whole. What the peer does not emulate (a turn that
is asked for beyond the turn allowance or with the budget spent, the tool's
retries of a schema answer) ends the cell as a setup error, never as an
observation. A known gap on a reference column needs the owner's ruling in
its ledger entry. A ruling that keeps a gap is always written in the entries of
the gap: on a registry record a ruling is the licence to withdraw a cell of
that record, and static cell `H03` refuses one that withdraws none. A ruling
may be a decision panel's under the owner's standing instruction; its text
says so.

The Codex app-server route is driven the same way: `extra.cli_path` points at
[a scripted peer](backend_matrix/peers/codex_app_server.py), which the pinned
`codex-app-server-sdk` starts where the route looks for the vendor tool. That
route accepts only a native executable, so for as long as a cell holds a
backend the driver replaces the adapter's native-binary predicate by one that
also accepts the peer's launcher. It is the one product name the driver
patches, it is listed in the driver's `private_seams`, and the predicate's own
tests stay. The version probe is answered with a version the adapter has
reviewed, and the sign-in file is a fake one in a home directory of the cell,
which the driver makes `HOME` while the backend is open. The peer speaks the
app-server's JSON-RPC, takes each model response from the scripted provider
and reaches the ToolSet through the loopback tool server its command line
names. A client that reads the thread back, as the pinned client does after
a turn that completed without a message of the agent, is answered with the
items of the notifications the peer relayed and with nothing of its own.
Its notifications are built to the generated types of the vendor's
official SDK, with one exception that says so: the exact usage of a response,
which no installed vendor type states and on which the complete accounting of
the column rests. The usage counters of the thread are emulated, and the type
of their notification names two sets of them and the meaning of neither: the
envelope fills `last` with one model response, a choice no source states. The
green of this column does not rest on it (its adapter reads the thread's
total there); what the official-SDK column reports for a turn of several
responses does, and the test modules of both columns play the other reading.
The notifications carry one form of refusal: a turn that failed with an error
whose kind names a policy of the provider. They have no finish reason of a
model response and no refusal part of a message, so the two other forms are
pinned not expressible on both Codex kinds. The route declares no turn
control, so its turn-limit cell asserts that none is sent and that a finite
script finishes cleanly.
The wire of both Codex kinds names no served model; declared difference
`D-CDX-SERVED` asserts on every result cell of those kinds that the trace
records none, and static cell `H03` fails when the ledger's list leaves one
out.

A column whose adapter runs a locked worker environment is driven inside
that environment. The DeepSeek route keeps its shipped routing file and gets
one overlay, `extra.expected_worker_runtime_fingerprint`, captured in the cell
from the installed environment. The adapter's own supervisor starts the
worker, under [the worker harness](backend_matrix/peers/worker_harness.py):
the harness installs the network guard before anything of the environment is
imported and, for the request launch, the origin redirect, so that the pinned
SDK's request for the production origin is answered by the scripted provider.
The canary fails unless the request came from that worker: the harness
journalled a redirected launch of the locked interpreter before the worker
ran, the request carries the pinned SDK's user agent, the credential and the
production host, and the route was built with the fingerprint captured in the
cell.

The Kimi routes are driven the same way, and nothing is overlaid on their
routing files: the endpoint variable expands to the production endpoint, so
routing admission, the writer gate and the route's feature profile apply. The
adapter starts its worker through `subprocess`, where the same harness is put
in front of the worker: the vendor's client inside the locked interpreter
asks the production origin and is answered by the scripted provider, and the
tool bridge of the call stays on loopback. The canary fails unless the
harness journalled a redirected launch of that interpreter and the request
names the pinned runtime and client, the credential and the production host.
The two diagnostic routes opt into a cost upper bound in their routing files.
Such a route returns a result only for an invocation with a budget, and its
limit guard binds only with the cost policy the file names. Their cells are
called as the route asks: with the matrix's route budget, which no scripted
exchange reaches, unless the scenario sets a budget of its own, and with
that policy in the guarded lens. A result of such a route is a cost interval
whose accounting flags are cleared whenever the provider's reply carries no
count of cache reads, so the flags alone would leave its numbers unasserted.
Where a scenario owes complete accounting, clause C6 therefore holds the
interval itself: it is there, it covers the reported usage, its lower bound
is the reported cost, it has one segment for every response the provider
billed, and the reported tokens are the billed ones. It also holds the two
bounds of every segment to what the price row the product ships for the
route's model gives for the usage the segment records
(`usage.cost_bounds:amounts`): that row is the rate table of the route's
cost policy. The bounds follow from the cache counts a segment records, so
C6 holds those as well, to what the reply of the segment's response carried
(`usage.cost_bounds:counts`): the scripted provider reads the counts back
from the bytes of every billed reply, and a count a reply did not carry is
unknown, never zero. The reported cost is held to the matrix rate card, as
on every column. In the guarded lens clause C5 reads from the limit guard's
terminal whether a result the guard let stand is rankable, and reports
`guard:not_rankable` where it is not. Under a cost policy the guard never
calls a result rankable, so on a route whose routing file opts into the cost
upper bound C5 asks something else, by declared difference
`D-COST-BOUND-UNRANKED`: the marks of a diagnostic result (the terminal of
the cost policy the file names, one physical attempt, the cost authority
kept, not rankable), each with a code of its own when it is missing. The
ledger lists the cells of such routes and `H03` holds the list to exactly
them. The accounting flags stay owed there, so the Kimi result cells are
expected failures for as long as the provider's reply carries no count of
cache reads.

The Codex official-SDK route runs its locked worker too, and it has no
provider origin to redirect: the SDK in the worker starts the vendor's
command-line runtime, which its environment bundles. The driver starts the
request launch of the worker on [a stage](backend_matrix/peers/codex_worker.py)
under the harness. The stage puts the scripted peer of the app-server column
where the SDK looks for that runtime and then runs the real worker module, so
the worker, the pinned SDK and its generated types run for real and validate
every notification of a cell. The canary fails unless the peer's parent is a
journalled worker of the locked interpreter on the stage and the stage
recorded what it replaced. The harness also refuses to start any program that
lies inside the worker's own environment, because such a program opens its
sockets where the network guard does not see them: without the stage the
bundled runtime never starts, and the attempt is a violation.

Ten known gaps of the reference columns lean on a proof that the verifier
requires by name, because the codes of their cells do not say what the gap
is, or what its record says of the result. On a write the trace of the
Claude adapter binds a tool-authority digest
that is not the shared one: the proof plays every write cell of the Claude
kind and shows that the value is the shared digest of the same tools with no path
scope stated, and that the cell shows no code once the adapter's hash is
bound to the ToolSet that was attached. The result of a dispatch-budget
denial on the official Codex route flags its accounting incomplete, which
switches the comparison of its usage off: the proof shows that it reports no
usage for responses the provider billed. On the app-server route the result
of the same denial flags its accounting incomplete too, and reports every
billed response; a result that had lost its usage would show the same two
codes, so the proof judges the result as one that claims its accounting
complete and finds no code about the size of its usage. On the app-server
Codex route a billed turn whose last response shows no message ends as a
transport error; the two codes of its cell are those of any error after the
accounting, so the proof shows that the error is not retriable and carries
the sentence the client library of the route raises for a turn without a
final assistant message. An empty completion on that route ends in the same
protocol error; the one code of its cell says that the error is not
retriable and not why, so a proof of its own shows the sentence, the one
billed response and the one request. On the official Codex route a refused
resume is typed by the code of the error object, which is emulated: the
three codes of its cell do not say that they turn on it, so the test that
plays the cell under the emulated code and under the code of invalid
parameters is required by name as it was written. On the official Codex
route a call for a tool that no server lists ends as a transport error with
no usage; the codes of its cell are those of any error of the route that
reports no usage, so the proof shows that the worker handed over a completed
turn with one failed item of the unlisted name, and that the error is not
retriable and carries the sentence of the adapter's check of the item names.
Where the limit guard replaces a result of the official route, its two codes
do not say what the guard missed: a twin of the test that plays both
readings of `last` shows that the guard misses the token flag alone and that
nothing but the usage code moves with the reading. The proofs of a call
without the sign-in record on the two Codex kinds and of a reply refused
for the model that served it on the gateway kinds, DeepSeek and the Claude
column are described with their scenarios above. Each proof but one has
lying counterparts beside it that show it failing on what it is there to
exclude: the test of the refused resume plays its cell under the other code
itself. An entry must not outlive a proof it leans on: `RECORD_PROOFS` in
`backend_matrix/cells.py` names, by registry record, the proofs its entries
lean on, and static cell `H03` fails when an entry names such a record while
the verifier does not require the proof that plays the entry's cell. Three
known gaps of the open-weight columns lean on a proof in the same way: the
two of a reply refused for the model that served it, on the gateway kinds
and on DeepSeek (above), and one of the Kimi route. Where
the Kimi route ends a call because of a tool call it will not run (a tool
that is not attached, arguments that are no JSON object), the codes of the
cell are those of any error of the worker after its first billed reply; the
proof holds each of the two cells to one matched request, no dispatch and
the text of its refusal.

A column whose profile the catalogs call blocked runs three scenarios as soon
as its kind is driven: the canary, the plain call and the admission scenario
`S51`. The primary column of every real kind runs that scenario too: it is
a scenario of pack B. An admission cell builds a backend for every
capability a workflow can ask routing for, on the routing files of both
products, and calls none. What routing does with each capability today, and
the word the catalogs have for the column, are pinned for the cell in
[the inventory](backend_matrix/inventory.yaml): the cell passes while routing
does exactly that and no provider request is made, so a gate that opens or
closes changes the pin in the same change. A capability is pinned with one
of three outcomes. `admitted`: routing built the adapter and logged no
requirement of the role that the profile of the route lacks. `retained`:
routing built the adapter and logged such a requirement, which it does on a
route that asks for diagnostic admission; the cell reads the warning of the
routing module for it. Or the type of the exception routing refused with.
Today both gateway kinds are retained for the text and the read-only
capability, whose roles ask for structured output, and the writer of the
blocked Kimi column is refused. The DeepSeek driver binds the fingerprint of
the installed worker to the shipped routes, as a run does. There the cell
asks for every capability a second time on the file as shipped, and the pin
states that routing refuses all three: no route of that kind is built
before a run has bound the worker. An admission cell asks as the driver of
its column asks for every cell (no native shell, no trusted project
instructions, an explicit working directory), on the shipped routes. What
routing refuses to a caller that asks otherwise, or to a writer route
without its opt-in where the shipped route carries it, no cell plays:
`tests/test_backends_config.py` holds those refusals for the Kimi routes
and `tests/test_backends_deepseek.py` for the DeepSeek routes.

The scripted provider picks a reply by position and tool-call ids, never by
what a request contains. Where a wire keeps no conversation, the dialect of
the column states what each request must replay of the earlier rounds, and
every scenario with a ToolSet reports a request that does not as
`request.content:replay`. For the DeepSeek route that is the reasoning item,
the function call and its output, in order. For the gateway routes it is,
after the opening messages, the assistant turn that asked for a tool directly
followed by the tool message that answers it, round by round. For the Kimi
routes it is the same, and an assistant turn that asked for a tool comes back
with the reasoning content the provider sent with it. A rule holds the shape
of the conversation (kinds, order, call ids, whether reasoning is there), not
its text. The Claude session keeps its conversation itself, so its dialect
states no rule.

Every interpreter of a worker environment (`backends/<name>_worker/.venv`)
that any test starts runs under the same harness. A suite-wide fixture in
`tests/conftest.py` interposes where the worker adapters start one (the
DeepSeek supervisor, `subprocess` as the Kimi adapter sees it, `subprocess`
and `asyncio` as the worker client of the official Codex route sees them),
decides by the executable and passes every other launch through untouched. A
worker that reaches beyond loopback fails the test that started it, whatever
the worker did with the exception. A test that starts such an interpreter
itself uses the fixture's `run` or `popen` in place of `subprocess`. Test
modules named after a worker adapter (`kimi`, `deepseek`, `codex`) also run
with the network guard in the test process.

A scripted reply is an envelope under `backend_matrix/envelopes/<dialect>/`
with only its slots filled, and each envelope states where its shape comes
from: `recorded` from the provider, `documented` by the vendor or a live
observation, or `constructed` to satisfy the SDK's types. The weakest envelope
a cell used is its grade. The envelopes of a refusal are `constructed` on
every dialect: no refusal of a provider was observed or is documented in
reach, so a gap that a refusal cell shows cannot be closed on them. So are
the envelopes of a reply that reasons and shows no text: reasoning content
was observed beside visible text only. The
registry record of a gap that is about what a provider sends names the grade
its cells close on (`closes_on_grade`), and so does, on a reference column,
the record of a gap that is about what the vendor's tool relays of such a
reply or sends when a session is stopped. Static cell `H03` fails when a
cell of such a record carries no code of the gap while the dialect of its
kind still answers it from a weaker envelope: the comparator asks for an
entry to go as soon as its cell is green, and this holds the deletion back
until a reply of that grade answers the cell. A cell of a reference may be
answered from several frames, and every one of them has to be of that grade
before its entry can go. An
envelope names the SDK release it was built for
in one field, `sdk_version`, as `<distribution> <version>`. A static test
holds each to what reads the dialect, the test environment or a worker's
lock, so a lock that moves fails there until the envelope was read against
the new release. The same test refuses a release of three dotted numbers in
the comment lines of an envelope, in its provenance outside `sdk_version`
and in the docstring of a module; it reads no other text. A difference that
no feature field expresses is a declared difference of the ledger, with a
product citation and the alternative contract that is asserted instead. One
of them restates a line of a clause (what C5 asks of a route under a cost
policy, above), and there the clause asserts the alternative itself; no
other one touches a clause, and none may touch the accounting clause C6.

```bash
uv sync --frozen --reinstall --link-mode copy --project backends/deepseek_worker
uv sync --frozen --reinstall --link-mode copy --project backends/kimi_worker
uv sync --frozen --project backends/codex_worker
uv run python -m pytest -q tests/backend_matrix
```

The first three commands install the locked DeepSeek, Kimi and Codex worker
environments, which their columns and the tests marked `matrix_worker` need.
The Codex environment holds the vendor's command-line runtime, which the
official SDK depends on: most of its size (about 340 MB installed), and never
started by a test. A missing or drifted environment is an error with its
command in the message, never a skip. The DeepSeek and the Kimi command
install in copy mode. The DeepSeek pin requires it: it refuses an installed
file with more than one link, which an install that links from uv's cache
leaves. The Kimi pin takes any regular file and does not require it; its
command has the same shape so that the two environments are installed one
way. The Codex command is the plain locked sync: the official route qualifies
its worker by a version probe and has no rule about links. Whether a column
can be driven is asked once per run, under the same cleared environment as
its cells: a credential, a proxy, a TLS trust path or a
`CRUCIBLE_*_WORKER_PYTHON` override of the machine decides nothing. Clone
inside the Linux filesystem: the DeepSeek pin hashes its lock byte for byte
and every installed file with its mode, so a checkout on a Windows filesystem
reached through WSL can fail it. The pin also covers the worker's source
directory with any bytecode in it, and it is checked again before every
launch: a test that loads worker source in its own process loads it without
writing bytecode (as `tests/test_backends_deepseek.py` and
`tests/test_backends_kimi.py` do), or it would change the pin under the tests
that run beside it in the same checkout. The Kimi pin hashes its source
directory and its installed tree the same way, without the rule about links.
CI installs each of them in every test shard. A test outside the matrix that
needs the Kimi environment takes the `require_kimi_worker` fixture, which
fails without it, and the `matrix_worker` marker; static cell `H01` fails
when a `skipif` marker on a worker interpreter returns to a test file.

On a machine without the worker environment, leave these tests out explicitly
and keep the configured expression:

```bash
uv run python -m pytest -q -m "not matrix_worker and not live_docker and not llm_live"
```

A `-m` on the command line replaces the expression configured in
`pyproject.toml`, so a shorter `-m "not matrix_worker"` would select the live
tests, which call providers on a machine that holds credentials. pytest prints
how many tests were deselected, and the verifier below fails a CI run in which
a cell did not run.

The run proves the oracle on the toy driver (honest cells pass, every liar
yields exactly its codes), runs the driven columns and the static cells. It
needs Linux, no network and no credentials; a network guard fails any test of
the package that reaches beyond loopback. The scripted peer of a reference
column runs in processes of its own, and its launcher installs the same guard
there: a peer that reaches beyond loopback crashes, which ends its cell as a
setup error. By hand the package is called as one directory
(`tests/backend_matrix`), or with its modules named side by side in one
call: pytest drops the fixtures of the package, the guard among them, for a
module it collects after a file outside the package, and the package refuses
such a run at collection.

After the CI shards, the coverage job runs the cell-inventory verifier on
their JUnit files:

```bash
uv run python -m tests.backend_matrix.verify
```

It fails when an expected cell is missing or ran twice, when a proof that a
module must hold by name (`REQUIRED_PROOFS` in `backend_matrix/cells.py`:
product behaviour no clause states, so no cell shows when it stops) or the
closing check of a module did not run or failed, when an item of the
package was skipped, when an expected failure does not name exactly the gaps
the ledger attributes to its cell, when a ledgered cell passed, and when the
cell count of a kind differs from the pinned one. A cell is ledgered by an
entry of its own or by a column-wide entry of its kind. A column-wide gap is
owed on every behaviour cell of the kind whose definition has the clause of
its code, except the seam canary, a cell whose own entry shows that the check
did not run (a raise, a guard rewrite, the cost flagged incomplete) and a
cell the inventory pins under `column_wide_not_owed` with its reason: a cell
whose scenario waives the flag that asks for the check (a refusal that is an
HTTP rejection bills nothing, so it owes no accounting flag) or expects that
flag false (a reply that is cut inside the turn, or one that is no terminal
of its wire and was billed nothing), where the cell itself does not ask it
either, and a cell whose selected variant expects a refusal and no result
(a conversation request on a route that declares no continuity). A run
that writes a JUnit file also writes
`matrix-report-<n>.json` beside it: the codes, gaps, declared values, clause
outcomes and grade of every cell the process judged, and for each kind what
its driver bypasses, the private names of the product that the driver and
the required proofs of the kind's module replace, and the private names
that the watch of write hosts wrapped where a cell of the kind that attaches
write tools played. The names a required proof
replaces are listed beside the proofs (`PROOF_SEAMS`), and a static test
holds that list to what the proofs replace.

## Live tests

Docker probes and paid model calibration are separate, explicitly selected
lanes. Run only the authorized tests and exact route. Containers and model
sessions can consume substantial resources; their results need complete
cleanup and identity evidence. Hidden benchmark evaluation is a product run,
not an incidental unit-test action.

Report tests executed, failures, skipped platform checks, and any unavailable
live gates. Never claim that offline tests establish solved benchmark tasks or
promote a diagnostic backend route.
