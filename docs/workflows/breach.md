<!--
SPDX-FileCopyrightText: 2026 Whact Inc.
SPDX-License-Identifier: MIT
-->

# `breach` — Adversarially challenge a candidate

Breach runs bounded Breaker, test-author, Defender, and Judge stages over an
explicit candidate diff. It separates generated attack specifications from
source-grounded evidence and executable observations.

```bash
uv run crucible breach --spec /path/to/corpus --diff /path/to/candidate.patch \
  --cwd /path/to/repository --budget-usd 10
```

The Breaker proposes declarative attacks. An isolated author creates test code;
deterministic code executes the pre-fix attack. The Defender changes only
production scope, then deterministic code reruns named observations. The Judge
adjudicates evidence and target closure. Success additionally requires final
shipping build/verification. Missing observations, schema failures, persistent
blocking attacks, or non-pass adjudication cannot count as success.
The Defender's pre-fix results, and its no-progress repair feedback, list the
failing test ids the gate runner parsed (bounded as for Tier's build-feedback
retries) under `failing_tests`, ahead of the runner records. The Judge's
evidence does not change.

A mutation journal encloses repair. Failure restores the workspace only after
writer settlement is proven; unresolved cleanup remains an exact blocking
terminal. The workflow owns attack authoring and execution through language-aware
runners and observation contracts. Models receive source and scoped write
tools; deterministic workflow code owns the verification commands.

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
empty-edit and no-progress repairs) is still unspent and budget remains.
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
| `--breach-tests` | Path (absolute, or relative to --cwd) for the breach test file the Defender writes attack tests to. Default: tests/test_breach.py relative to cwd. For Rust the default is `<package>/tests/breach_round.rs`; a DeepSWE Rust diff over two to four packages gets one such file per touched package. An override names one file and requires a one-package diff. |
| `--breaker-rubric` | Rubric name (under crucible/rubrics/) for the Breaker phase. Default: ``impl_breaker``. SWE-bench dispatch passes ``swebench_impl_breaker`` to get the alternative-interpretation attack-generator specialized for GitHub-issue ambiguity. |
| `--budget-usd` | USD ceiling; consult this workflow’s per-call or cumulative budget semantics. |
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
| `--max-turns` | Maximum conversational turns in the scope reported by this command’s --help. |
| `--persistence-veto-threshold` | An attack that survives N rounds halts with a reject verdict (default: 3). |
| `--response-retry-budget` | Response retry budget. See parser help for accepted values and defaults. |
| `--spec` | Required Corpus directory; canonical version manifests live under versions/. |
| `--swebench-metadata-file` | Path to public SWE-bench authoring metadata (instance_id, repo, version, container_id). Hidden test_patch/FAIL_TO_PASS/PASS_TO_PASS fields are rejected. The Defender receives path-confined edit tools and each round executes project-visible tests in the container. |
| `--verify-timeout-s` | Per-round verification subprocess timeout in seconds (default: 3600). Forwarded from Tier when composed. |

## Evidence

Read the workflow’s typed terminal output and retained records before claiming
success. Normal Corpus runs retain manifest, saga, summary, result, and outcome
files; events, traces, and domain artifacts are conditional. Source:
[workflows/breach.py](../../workflows/breach.py).

## Exit codes

| Code | Meaning |
|---|---|
| `0` | Breaker found no attacks, or Judge emitted `decision=pass` and every required attack had a named, passing post-fix observation; in either case the final shipping build+verify also passed. |
| `1` | `revise` remained at max rounds, the persistence-veto threshold was reached, or cumulative budget was exhausted; workspace restored. |
| `2` | Judge emitted `decision=reject`, or setup/authority/runner preflight failed before a complete adversarial result; workspace restored when a transaction had begun. |
| `3` | Breaker/Judge emitted `inconclusive`, a required post-fix observation was missing/errored, a schema/transport failure prevented adjudication, a positively quiesced mutation terminal prevented adjudication, a round gate or the final shipping build+verify could not run (`inconclusive_gate_unavailable`), the final shipping build+verify did not pass (`inconclusive_post_strip_verify`), or setup never produced a complete review; workspace restored. Unresolved cleanup raises the exact mutation terminal instead of returning a code. |
